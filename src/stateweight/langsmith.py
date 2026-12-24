"""Weigh a graph from its LangSmith traces instead of running it.

A trace holds the state each step received, what it returned, and the prompts it sent. It does
not hold which keys a step looked at, so that part is worked out from the project's code.

Reading is all this does: it looks up one project by name and queries its runs. Traces can hold
real people's messages, so values are measured in memory and dropped. What is saved is what any
report holds, key names, step names, sizes and counts, and conversations become "chat 1", "chat 2".
"""
from __future__ import annotations

import datetime
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from .prompts import cache_use, _tools, measure, text_of
from .recorder import START, Event, Scale, Turn, Watch, Weight, Write, is_reducer

ENDPOINT = "https://api.smith.langchain.com"
REGIONS = [{"name": f"{label}", "api": f"https://{at}api.smith.langchain.com", "site": f"https://{at}smith.langchain.com"}
           for label, at in (("US", ""), ("Europe", "eu."), ("Asia Pacific", "apac."), ("US, on AWS", "aws."), ("US, on Azure", "azure."))]
FIELDS = ["ID", "NAME", "RUN_TYPE", "STATUS", "ERROR", "TRACE_ID", "DOTTED_ORDER", "START_TIME", "EXTRA", "INPUTS", "OUTPUTS",
          "END_TIME", "PROMPT_TOKENS", "COMPLETION_TOKENS", "PROMPT_TOKEN_DETAILS", "TOTAL_COST", "PROMPT_COST", "COMPLETION_COST"]
UUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
SAID = ("system", "instructions", "messages", "input", "contents", "prompt", "prompts")


class LangSmithError(ValueError):
    pass


# --------------------------------------------------------------------------
# The API
# --------------------------------------------------------------------------
class Api:
    """The two requests this needs. The current query endpoint, or the older one on servers without it."""

    def __init__(self, key: str, endpoint: str = ENDPOINT, workspace: str | None = None, *, tries: int = 6) -> None:
        import httpx

        self.base = re.sub(r"(/api)?(/v\d)?$", "", endpoint.strip().rstrip("/"))
        where = urlsplit(self.base)
        self.host = where.hostname
        if where.scheme != "https" and where.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise LangSmithError(f"{endpoint} isn't an https address, so your key won't be sent there")
        headers = {"x-api-key": key.strip(), **({"X-Tenant-Id": workspace} if workspace else {})}
        self.http, self.tries, self.old = httpx.Client(headers=headers, timeout=60), tries, False  # httpx follows no redirects: the key stays on this host

    @staticmethod
    def host_of(endpoint: str) -> str | None:
        return urlsplit(endpoint.strip()).hostname

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> "Api":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _send(self, method: str, path: str, **kw) -> Any:
        import httpx

        for attempt in range(self.tries):
            try:
                reply = self.http.request(method, self.base + path, **kw)
            except httpx.TransportError as err:
                if attempt == self.tries - 1:
                    raise LangSmithError(f"can't reach {urlsplit(self.base).hostname}: {type(err).__name__}") from None
                time.sleep(2 ** attempt)
                continue
            if reply.status_code != 429 and reply.status_code < 500:
                return reply
            after = reply.headers.get("retry-after", "")
            time.sleep(min(float(after), 60) if after.isdigit() else 2 ** attempt)
        raise LangSmithError(f"LangSmith keeps answering {reply.status_code}. Try again later, or ask for fewer --turns")

    def _json(self, reply: Any, doing: str) -> Any:
        if reply.status_code in (401, 403):
            raise LangSmithError(f"LangSmith refused the key ({reply.status_code}). Is it for this region (LANGSMITH_ENDPOINT)? "
                                 "A key for several workspaces also needs LANGSMITH_WORKSPACE_ID")
        if reply.status_code >= 300:
            raise LangSmithError(f"LangSmith answered {reply.status_code} while {doing}")
        try:
            return reply.json()
        except ValueError:
            raise LangSmithError(f"{urlsplit(self.base).hostname} didn't answer like LangSmith while {doing}") from None

    def use(self, workspace: str | None) -> None:
        self.http.headers.pop("X-Tenant-Id", None)
        if workspace:
            self.http.headers["X-Tenant-Id"] = workspace

    def workspaces(self) -> list[dict]:
        """The workspaces this key can open: [{"id", "name"}]. Empty when the server won't say."""
        for path in ("/api/v2/workspaces", "/api/v1/workspaces"):
            reply = self._send("GET", path)
            if reply.status_code >= 300:
                continue
            found = self._json(reply, "listing workspaces")
            rows = found.get("items") if isinstance(found, dict) else found
            if isinstance(rows, list):
                return [{"id": str(w["id"]), "name": str(w.get("display_name") or w.get("name") or w["id"])} for w in rows if isinstance(w, dict) and w.get("id")]
        return []

    def projects(self, most: int = 200) -> list[dict]:
        """[{"name", "last", "runs"}], the most recently used first. Datasets' experiments are left out."""
        out: list[dict] = []
        while len(out) < most:
            page = self._json(self._send("GET", "/api/v1/sessions", params={"limit": 100, "offset": len(out), "reference_free": "true", "include_stats": "true"}),
                              "listing projects")
            if not isinstance(page, list):
                break
            out += [{"name": str(p.get("name")), "last": p.get("last_run_start_time"), "runs": p.get("run_count")} for p in page]
            if len(page) < 100:
                break
        return sorted(out, key=lambda p: str(p["last"] or ""), reverse=True)

    def project(self, name: str) -> str:
        found = self._json(self._send("GET", "/api/v1/sessions", params={"name": name, "limit": 1}), "looking up the project")
        match = next((p for p in found if p.get("name") == name), None) if isinstance(found, list) else None
        if not match:
            others = self._json(self._send("GET", "/api/v1/sessions", params={"limit": 20}), "listing projects")
            names = ", ".join(str(p.get("name")) for p in others) if isinstance(others, list) else ""
            raise LangSmithError(f"there's no project called {name!r} for this key" + (f". It can see: {names}" if names else ""))
        return match["id"]

    def runs(self, project: str, since: datetime.datetime, *, trace: str | None = None, roots: bool = False, fields: list[str] = FIELDS) -> Iterator[dict]:
        cursor = None
        while True:
            if not self.old:
                body = {"project_ids": [project], "min_start_time": since.isoformat(), "selects": fields, "page_size": 100,
                        **({"trace_id": trace} if trace else {}), **({"is_root": True} if roots else {}), **({"cursor": cursor} if cursor else {})}
                reply = self._send("POST", "/api/v2/runs/query", json=body)
                if reply.status_code in (404, 405, 501) and cursor is None:
                    self.old = True
                    continue
                page = self._json(reply, "reading traces")
                rows, cursor = page.get("items") or [], page.get("next_cursor")
            else:
                body = {"session": [project], "start_time": since.isoformat(), "select": [f.lower() for f in fields], "limit": 100,
                        **({"trace": trace} if trace else {}), **({"is_root": True} if roots else {}), **({"cursor": cursor} if cursor else {})}
                page = self._json(self._send("POST", "/api/v1/runs/query", json=body), "reading traces")
                rows, cursor = page.get("runs") or [], (page.get("cursors") or {}).get("next")
            yield from rows
            if not cursor or not rows:
                return


def download(api: Api, project: str, since: datetime.datetime, turns: int, say: Callable[[int, int], None] = lambda looked, got: None) -> Iterator[list[dict]]:
    """The runs of the newest traces that hold a finished graph run, one trace at a time, until there are ``turns`` of them."""
    id, got, looked = api.project(project), 0, 0
    for root in api.runs(id, since, roots=True, fields=["ID", "TRACE_ID", "START_TIME"]):
        trace = list(api.runs(id, since, trace=str(root.get("trace_id") or root["id"])))
        looked += 1
        found = len(graph_runs(trace))
        if found:
            got += found
            yield trace
        say(looked, got)
        if got >= turns or looked >= turns * 5:
            return


# --------------------------------------------------------------------------
# Traces into turns
# --------------------------------------------------------------------------
def _meta(run: dict) -> dict:
    return (run.get("extra") or {}).get("metadata") or run.get("metadata") or {}


def _above(run: dict) -> list[str]:
    """Ids of the runs this one is inside, outermost first."""
    return [i.lower() for i in UUID.findall(run.get("dotted_order") or "")][:-1]


def _failed(run: dict) -> bool:
    if str(run.get("status")).lower() != "error" and not run.get("error"):
        return False
    return "GraphInterrupt" not in str(run.get("error"))[:300]  # waiting for a person isn't failing


def graph_runs(trace: list[dict]) -> list[tuple[dict, list[dict]]]:
    """(graph run, its step runs) for every finished graph run in a trace. Subgraphs belong to their step."""
    by_id = {str(r["id"]).lower(): r for r in trace}
    steps: dict[str, list[dict]] = defaultdict(list)
    for run in trace:
        node, above = _meta(run).get("langgraph_node"), _above(run)
        parent = by_id.get(above[-1]) if above else None
        if node and run.get("name") == node and parent is not None and not _meta(parent).get("langgraph_node"):
            steps[above[-1]].append(run)
    return [(by_id[i], sorted(rows, key=lambda r: (_meta(r).get("langgraph_step") or 0, str(r.get("dotted_order")))))
            for i, rows in steps.items() if by_id[i].get("outputs") or _failed(by_id[i])]


def _value(value: Any) -> Any:
    """Trace JSON as the plain data it stands for: a LangChain message arrives wrapped in its constructor."""
    if isinstance(value, dict):
        if value.get("lc") == 1 and isinstance(value.get("kwargs"), dict):
            return _value(value["kwargs"])
        return {k: _value(v) for k, v in value.items()}
    return [_value(v) for v in value] if isinstance(value, list) else value


def _sent(run: dict) -> list:
    """The messages of a model call, for their order and where each one ends."""
    sent = _value(run.get("inputs") or {})
    return [{"role": "system", "content": sent[k]} if k in ("system", "instructions") else sent[k] for k in SAID if isinstance(sent, dict) and sent.get(k)]


def _said(run: dict) -> str:
    sent = _value(run.get("inputs") or {})
    keep = ("content", "tool_calls", "text", "parts", "name", "args", "function", "arguments", "input")

    def only(v: Any) -> Any:  # a message's text, not its ids and provider details
        if isinstance(v, list):
            return [only(x) for x in v]
        return {k: only(x) for k, x in v.items() if k in keep} if isinstance(v, dict) and ("content" in v or "parts" in v) else v
    return text_of([only(sent[k]) for k in SAID if sent.get(k)])


class Traces:
    """Turns read from traces, in the shape ``analyze`` expects from a recorder."""

    def __init__(self, traces: list[list[dict]], *, name: str, outputs: tuple[str, ...] | list[str] = (), root: str | Path | None = None,
                 graph: str | None = None) -> None:
        found = [(run, steps, trace) for trace in traces for run, steps in graph_runs(trace)]
        code, reads = None, {}
        if root:
            from . import static

            src = static.Source(root)
            graphs = static.graphs(src)
            seen = Counter(s["name"] for _, steps, _ in found for s in steps)
            if graphs and seen:
                code = max(graphs, key=lambda g: sum(n for s, n in seen.items() if s in g["nodes"]))
                if not any(s in code["nodes"] for s in seen):  # its steps are added in a way this can't follow: go by the state's keys
                    held = {k for _, steps, _ in found for s in steps if isinstance(s.get("inputs"), dict) for k in s["inputs"]}
                    code = max(graphs, key=lambda g: len(held & g["keys"].keys()))
                    if len(held & code["keys"].keys()) < .6 * len(held) or not held:
                        code = None
            if code:
                for step in seen.keys() - code["nodes"].keys():
                    if function := src.pick(src.functions.get(step, []), code["file"]):
                        code["nodes"][step] = function
                reads = static.reads(src, code)
        kept = [f for f in found if (f[0].get("name") == graph if graph else not code or any(s["name"] in code["nodes"] for s in f[1]))]
        if not graph and not code and kept:  # nothing to tell graphs apart by but their name: take the usual one
            usual = Counter(f[0].get("name") for f in kept).most_common(1)[0][0]
            kept = [f for f in kept if f[0].get("name") == usual]
        if not kept:
            raise LangSmithError(f"no finished LangGraph run{f' called {graph!r}' if graph else ''} in those traces")
        if not any(isinstance(s.get("inputs"), dict) and s["inputs"] for _, steps, _ in kept for s in steps):
            raise LangSmithError("the traces don't hold what the steps received. Is LANGSMITH_HIDE_INPUTS on, or does the key lack access to inputs?")
        self.skipped = len(found) - len(kept)
        self.facts = _facts(kept, code)
        if code:
            self.facts["silent"] = [n for n in static.providers(src, code) if n in {s["name"] for _, steps, _ in kept for s in steps}
                                    and not any(_is_llm(r) and str(s["id"]).lower() in _above(r) for _, steps, trace in kept for s in steps if s["name"] == n for r in trace)]
        fields = code["keys"] if code else {}
        self.keys = list(fields) or sorted({k for run, steps, _ in kept for s in [run, *steps] for k in (s.get("inputs") or {}) if isinstance(s.get("inputs"), dict)})
        kinds = {k: "BinaryOperatorAggregate" if fields.get(k, {}).get("reducer") else "LastValue" for k in self.keys}
        nodes = list(code["nodes"]) if code else []
        nodes += [n for n in dict.fromkeys(s["name"] for _, steps, _ in kept for s in steps) if n not in nodes]
        saver = static.saver_of(src, code) if code else None
        self.graph = SimpleNamespace(nodes=dict.fromkeys(nodes), channels={k: type(v, (), {})() for k, v in kinds.items()},
                                     checkpointer=type(saver, (), {})() if saver else None)
        self.name, self.outputs, self.reads, self.kinds = name, tuple(outputs), reads, kinds
        self.by_attribute = bool(code and code["attributes"])
        self.unwatched = {n for n in nodes if n not in reads}
        self.sources = {n: {"file": str(src.root / f[0]), "line": f[1].lineno, "function": f[1].name} for n, f in code["nodes"].items() if f} if code else {}
        self.source = {"kind": "langsmith", "project": name, "code": bool(code), "first": self.facts["first"], "last": self.facts["last"]}
        self._scale = Scale()
        self._held: dict[str, dict[str, Weight]] = {}
        self.turns: list[Turn] = []
        chats: dict[str, str] = {}
        for run, steps, trace in sorted(kept, key=lambda f: str(f[0].get("start_time") or f[0].get("dotted_order"))):
            thread = _thread(run, trace) or str(run["id"])
            chat = chats.setdefault(thread, f"chat {len(chats) + 1}")
            self.turns.append(self._turn(chat, run, steps, trace))

    # -- one graph run -----------------------------------------------------
    def _weights(self, state: Any) -> dict[str, Weight]:
        return {k: self._scale.weigh(_value(v)) for k, v in state.items() if k in self.kinds} if isinstance(state, dict) else {}

    def _turn(self, chat: str, run: dict, steps: list[dict], trace: list[dict]) -> Turn:
        turn, held = Turn(len(self.turns) + 1, chat), self._held.setdefault(chat, {})
        given = self._weights(run.get("inputs"))
        received = [self._weights(s.get("inputs")) for s in steps]
        kept = received and any(not is_reducer(self.kinds[k]) for k in received[0].keys() - given.keys())
        if not kept and not self.graph.checkpointer:
            held.clear()  # nothing came back from the turn before, so this graph doesn't save its state
        start = Event(START, "input", -1, {k: w.size for k, w in held.items()}, Watch())
        numbers = [int(_meta(s).get("langgraph_step") or i) for i, s in enumerate(steps)]
        end = self._weights(run.get("outputs"))

        def after(step: int, key: str, fallback: Weight) -> Weight:
            """What the key held once this step was over: what the next step was given, or how the run ended."""
            later = min((n for n, r in zip(numbers, received) if n > step and key in r), default=None)
            return next((r[key] for n, r in zip(numbers, received) if n == later and key in r), None) or end.get(key) or fallback

        def write(event: Event, key: str, update: Weight, before: Weight | None) -> None:
            merged = after(event.step, key, update) if is_reducer(self.kinds[key]) else update
            event.writes[key] = Write(merged.size, merged.size, before is not None and before.digest == merged.digest)
            held[key] = merged

        for key, w in given.items():
            write(start, key, w, held.get(key))
        turn.events.append(start)
        for step, number, state in zip(steps, numbers, received):
            node = step["name"]
            known = self.reads.get(node)
            watch, routed = Watch(), Watch()
            watch.opaque = known is None
            if known:
                watch.reads, watch.whole = known["reads"] & state.keys(), known["whole"]
            held.update(state)
            event = Event(node, "node", number, {k: w.size for k, w in held.items()}, watch, failed=_failed(step))
            result = step.get("outputs")
            if isinstance(result, dict) and set(result) == {"output"} and "output" not in self.kinds:
                result = result["output"]
            for part in result if isinstance(result, list) else [result]:
                if isinstance(part, dict) and "goto" in part and "update" in part:
                    part = part["update"]  # a Command
                for key, w in self._weights(part).items():
                    write(event, key, w, state.get(key))
            event.prompts = self._prompts(step, trace, watch)
            event.seconds, event.unexplained = _time(step, trace)
            turn.events.append(event)
            routed.reads = known["routes"] & held.keys() if known else set()  # it also sees what the step just saved
            if routed.reads:
                turn.events.append(Event(node, "router", number, {}, routed))
        held.update(end)
        turn.final, turn.done = dict(held), True
        return turn

    def _prompts(self, step: dict, trace: list[dict], watch: Watch) -> list:
        mine = str(step["id"]).lower()
        state = {k: _value(v) for k, v in (step.get("inputs") or {}).items() if k in self.kinds and (watch.opaque or watch.whole or k in watch.reads)}
        out = []
        for run in trace:
            if _is_llm(run) and mine in _above(run):
                extra = run.get("extra") or {}
                tools = (extra.get("invocation_params") or {}).get("tools") or (run.get("inputs") or {}).get("tools")
                prompt = measure("langchain", _said(run), _tools(tools), state, sent=_sent(run))
                prompt.tokens, prompt.out = run.get("prompt_tokens") or None, run.get("completion_tokens")
                prompt.cached, prompt.stored = cache_use(run.get("prompt_token_details"))
                prompt.cost, prompt.cost_in, prompt.cost_out = (_dollars(run.get(k)) for k in ("total_cost", "prompt_cost", "completion_cost"))
                prompt.model, prompt.seconds = _model(run), _seconds(run)
                prompt.began, prompt.ended = _span(run) or (None, None)
                out.append(prompt)
        return out


# --------------------------------------------------------------------------
# What the traces say about themselves
# --------------------------------------------------------------------------
def _is_llm(run: dict) -> bool:
    return str(run.get("run_type")).lower() == "llm"


def _model(run: dict) -> str:
    asked = (run.get("extra") or {}).get("invocation_params") or {}
    return str(_meta(run).get("ls_model_name") or asked.get("model") or asked.get("model_name") or "")


def _dollars(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None  # the older API sends decimals as text
    except (TypeError, ValueError):
        return None


def _span(run: dict) -> tuple[float, float] | None:
    try:
        a, b = (datetime.datetime.fromisoformat(str(run[k]).replace("Z", "+00:00")).replace(tzinfo=datetime.timezone.utc).timestamp() for k in ("start_time", "end_time"))
    except (KeyError, ValueError):
        return None
    return (a, b) if b >= a else None


def _seconds(run: dict) -> float | None:
    span = _span(run)
    return span[1] - span[0] if span else None


def _time(step: dict, trace: list[dict]) -> tuple[float | None, float | None]:
    """(how long a step took, how much of it no run inside accounts for)."""
    span, mine = _span(step), str(step["id"]).lower()
    if not span:
        return None, None
    covered, at = 0.0, span[0]
    for a, b in sorted(s for s in (_span(r) for r in trace if _above(r)[-1:] == [mine]) if s):
        covered += max(0.0, min(b, span[1]) - max(a, at))
        at = max(at, b)
    return span[1] - span[0], max(0.0, span[1] - span[0] - covered)


def _facts(kept: list, code: dict | None) -> dict:
    steps = [s for _, mine, _ in kept for s in mine]
    calls, outside, seen = [], {"calls": 0, "cost": 0.0}, set()
    for run, mine, trace in kept:
        inside = {str(s["id"]).lower() for s in mine}
        for r in trace:
            if _is_llm(r) and r["id"] not in seen:
                if inside & set(_above(r)):
                    seen.add(r["id"])
                    calls.append(r)
    for _, _, trace in kept:
        for r in trace:
            if _is_llm(r) and r["id"] not in seen and not any(_meta(x).get("langgraph_node") for x in trace if str(x["id"]).lower() in _above(r)):
                seen.add(r["id"])
                outside["calls"] += 1
                outside["cost"] = round(outside["cost"] + (_dollars(r.get("total_cost")) or 0), 8)
    days = sorted(str(run.get("start_time"))[:10] for run, _, _ in kept if run.get("start_time"))
    return {
        "steps": len(steps), "with_inputs": sum(bool(s.get("inputs")) for s in steps),
        "with_outputs": sum(s.get("outputs") is not None or _failed(s) for s in steps),
        "threaded": sum(_thread(run, trace) is not None for run, _, trace in kept),
        "model_calls": len(calls), "with_model": sum(bool(_model(r)) for r in calls), "outside": outside,
        "unknown_steps": sorted({s["name"] for s in steps} - set(code["nodes"])) if code else [],
        "first": days[0] if days else None, "last": days[-1] if days else None,
    }


def _thread(run: dict, trace: list[dict]) -> str | None:
    top = next((r for r in trace if not _above(r)), run)
    return next((str(m[k]) for m in (_meta(run), _meta(top)) for k in ("thread_id", "session_id", "conversation_id") if m.get(k)), None)


def when(text: str) -> datetime.datetime:
    """``7d``, ``12h`` or a date like 2026-12-01."""
    now = datetime.datetime.now(datetime.timezone.utc)
    if m := re.fullmatch(r"(\d+)\s*([hdw])", text.strip().lower()):
        return now - datetime.timedelta(hours=int(m[1]) * {"h": 1, "d": 24, "w": 168}[m[2]])
    try:
        day = datetime.datetime.fromisoformat(text)
    except ValueError:
        raise LangSmithError(f"{text!r} isn't a time: write 7d, 12h or 2026-12-01") from None
    return day if day.tzinfo else day.replace(tzinfo=datetime.timezone.utc)
