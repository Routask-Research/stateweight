"""Turn what the recorder saw into a profile: sizes, who reads what, and what is wasted."""
from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import caching, fixes
from .enough import assess
from .evidence import told_apart
from .prompts import CHARS_PER_TOKEN
from .recorder import BIG_TEXT, END, START, Event, Recorder, Turn, _field_names, is_reducer
from .scan import scan

VERSION = 1
SMALL = 200          # bytes: below this a finding isn't worth a card of its own
MAX_TRACED = 40      # turns kept step by step for the Trace view

# What each saver writes at every step. "changed": only keys a node wrote. "full": the whole state.
SAVERS = {"InMemorySaver": "changed", "MemorySaver": "changed", "PostgresSaver": "changed",
          "AsyncPostgresSaver": "changed", "SqliteSaver": "full", "AsyncSqliteSaver": "full",
          "ShallowPostgresSaver": "changed", "AsyncShallowPostgresSaver": "changed"}


def analyze(rec: Recorder, root: str | os.PathLike | None = None) -> dict:
    turns = [t for t in rec.turns if t.done and len(t.events) > 1]
    if not turns:
        raise ValueError("nothing was recorded: run the graph at least once before asking for a profile")
    code = scan(root) if root else None
    saver = _saver(rec)
    keys = _keys(rec, turns, code, saver)
    nodes = _nodes(rec, turns, keys, root)
    average = sum(k["size"] for k in keys.values())
    waste = sum(k["waste"] for k in keys.values())
    data = {
        "version": VERSION,
        "project": {"name": rec.name, "summary": ""},
        "langgraph": None if hasattr(rec, "source") else _version("langgraph"),
        "saver": saver,
        "runs": {"turns": len(turns), "conversations": len({t.conversation for t in turns}),
                 "steps": sum(1 for t in turns for e in t.events if e.role == "node"),
                 "nodes_ran": len(nodes), "nodes_total": len([n for n in rec.graph.nodes if n != START]),
                 "failed": sum(any(e.failed for e in t.events) for t in turns),
                 "searched_code": bool(code), "files": code["files"] if code else 0},
        "state": {"size": round(average), "max": max(sum(w.size for w in t.final.values()) for t in turns),
                  "waste": round(waste)},
        "source": getattr(rec, "source", None) or {"kind": "run"},
        "unreached": [n for n in rec.graph.nodes if n != START and n not in {x["id"] for x in nodes}],
        "storage": _storage(turns, saver),
        "keys": sorted(keys.values(), key=lambda k: -k["size"]),
        "nodes": nodes,
        "prompts": _prompts(turns),
        "cost": _cost(turns),
        "replay": _replay(turns),
        "edges": _edges(rec, turns),
        "trace": [_trace(t) for t in turns[:MAX_TRACED]],
        "overlaps": _overlaps(rec, turns, keys),
        "copies": code["copies"][:20] if code else [],
    }
    data["enough"] = assess(data, getattr(rec, "facts", None))
    data["findings"] = fixes.findings(data)
    copied = {k["name"]: k["waste"] / max(k["size"], 1) for k in data["keys"]}  # already counted as waste: don't count it twice
    data["state"]["repeated"] = round(sum(f["saves"] * (1 - copied[f["keys"][0]]) for f in data["findings"] if f["kind"] == "repeat"))
    data["state"]["waste_share"] = round(fixes.waste_of(data["state"])[2], 4)
    data["hypotheticals"] = fixes.hypotheticals(data)
    return data


def _version(package: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return "?"


def _saver(rec: Recorder) -> dict:
    saver = getattr(rec.graph, "checkpointer", None)
    if saver is None or saver is False:
        return {"name": None, "writes": None}
    name = type(saver).__name__
    return {"name": name, "writes": SAVERS.get(name, "changed"), "known": name in SAVERS}


# --------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------
def _keys(rec: Recorder, turns: list[Turn], code: dict | None, saver: dict) -> dict[str, dict]:
    readers: dict[str, Counter] = defaultdict(Counter)
    writers: dict[str, Counter] = defaultdict(Counter)
    rewrites: dict[str, dict] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    blind: set[str] = set()     # nodes that touched the whole state, or couldn't be watched
    for turn in turns:
        for e in turn.events:
            for key in e.watch.reads:
                readers[key][e.node] += 1
            if e.watch.whole or e.watch.opaque:
                blind.add(e.node)
            for key, w in e.writes.items():
                writers[key][e.node] += not w.same  # saving it again unchanged isn't producing it
                if w.same and w.stored and not (e.role == "input" and not saver["name"]):
                    rewrites[key][e.node][0] += 1
                    rewrites[key][e.node][1] += w.stored

    schema = getattr(getattr(rec.graph, "builder", None), "state_schema", None)
    by_attribute = rec.by_attribute if hasattr(rec, "source") else bool(schema and _field_names(schema))
    stored = _stored_by_key(turns)
    out = {}
    for key in rec.keys:
        sizes = [t.final[key].size for t in turns if key in t.final]
        if not sizes:
            continue
        size = sum(sizes) / len(turns)
        channel = type(rec.graph.channels[key]).__name__
        in_code = _in_code(key, code, by_attribute)
        if key in rec.outputs:
            status = "output"
        elif readers[key]:
            status = "read"
        elif in_code:
            status = "idle"
        elif code:
            status = "dead"
        else:
            status = "unknown" if blind else "idle"
        same, copy, copied, versions = _shared(key, turns)
        shared = same > 1 and status != "dead" and not is_reducer(channel)
        out[key] = {
            "name": key, "label": key.replace("_", " ").strip().capitalize(), "summary": "",
            "channel": channel, "size": round(size), "max": max(sizes), "status": status,
            "sure": status != "dead" or not blind, "blind": sorted(blind) if status in ("dead", "unknown") else [],
            "read_by": [n for n, _ in readers[key].most_common()], "written_by": [n for n, c in writers[key].most_common() if c],
            "in_code": in_code[:8], "shared": shared, "same_in": same, "copy": copy, "versions": versions, "conversations": len({t.conversation for t in turns}),
            "rewrites": {n: {"times": c, "bytes": b} for n, (c, b) in rewrites[key].items()},
            "growth": _growth(key, turns),
            "waste": round(size if status == "dead" else copied if shared else 0),
            "repeats": _repeats(rec, key, turns),
            "stored_per_turn": round(stored[key] / len(turns)),
            "resaved_per_turn": round(sum(b for _, b in rewrites[key].values()) / len(turns)),
            "items": next((t.final[key].items for t in reversed(turns) if key in t.final), None),
        }
    return out


def _in_code(key: str, code: dict | None, by_attribute: bool) -> list[dict]:
    if not code:
        return []
    return code["reads"].get(key, []) + (code["attributes"].get(key, []) if by_attribute else [])


def _shared(key: str, turns: list[Turn]) -> tuple[int, int, float, int]:
    """(the most conversations holding one value, that value's size, bytes per turn that are such a copy, different values seen).

    Values too small to matter don't count: a key that is empty everywhere isn't a copy of anything."""
    holders: dict[bytes, set[str]] = defaultdict(set)
    sizes: dict[bytes, int] = {}
    for t in turns:
        w = t.final.get(key)
        if w and w.size >= SMALL:
            holders[w.digest].add(t.conversation)
            sizes[w.digest] = w.size
    if not holders:
        return 0, 0, 0, 0
    most = max(holders, key=lambda d: (len(holders[d]), sizes[d]))
    copied = sum(t.final[key].size for t in turns if key in t.final and len(holders.get(t.final[key].digest, ())) > 1)
    return len(holders[most]), sizes[most], copied / len(turns), len(holders)


def _repeats(rec: Recorder, key: str, turns: list[Turn]) -> float:
    """The share of a key that is a second copy of text it already holds. Only for keys that steps
    add to: one that's loaded once and repeats itself is just a repetitive document."""
    changes = sum(not e.writes[key].same for t in turns for e in t.events if e.role == "node" and key in e.writes)
    if changes < 2 * len(turns):
        return 0.0
    shares = [rec._scale.phrases.get(t.final[key].digest, (None, 0.0))[1] for t in turns if key in t.final]
    return round(sum(shares) / len(shares), 3) if shares else 0.0


def _growth(key: str, turns: list[Turn]) -> list[int]:
    """The key's size after each turn, for the conversation where it kept growing the longest."""
    series: dict[str, list[int]] = defaultdict(list)
    for t in turns:
        if key in t.final:
            series[t.conversation].append(t.final[key].size)
    for sizes in series.values():
        third = len(sizes) // 3
        if third >= 2 and sum(sizes[-third:]) <= 1.15 * sum(sizes[third:2 * third]):
            return []  # a longer conversation shows it levels off: something limits it
    grew = [s for s in series.values() if len(s) >= 3 and all(b > a for a, b in zip(s, s[1:]))
            and s[-1] - s[0] >= SMALL and s[-1] >= 1.5 * s[0]]
    return max(grew, key=len) if grew else []


def _stored_by_key(turns: list[Turn]) -> Counter:
    total: Counter = Counter()
    for t in turns:
        seen: dict[tuple[int, str], int] = {}
        for e in t.events:
            for key, w in e.writes.items():
                seen[(e.step, key)] = max(w.stored, seen.get((e.step, key), 0))  # one version per step
        for (_, key), size in seen.items():
            total[key] += size
    return total


def _storage(turns: list[Turn], saver: dict) -> dict:
    changed = sum(_stored_by_key(turns).values())
    full = 0
    for t in turns:
        steps: dict[int, int] = {}
        for e in t.events:
            if e.role == "node":
                steps[e.step] = max(steps.get(e.step, 0), sum(e.carried.values()))
        full += sum(steps.values()) + sum(w.size for w in t.final.values())
    return {"changed_per_turn": round(changed / len(turns)), "full_per_turn": round(full / len(turns)),
            "steps_per_turn": round(sum(len({e.step for e in t.events}) for t in turns) / len(turns), 1)}


# --------------------------------------------------------------------------
# What the model is sent
# --------------------------------------------------------------------------
def _prompts(turns: list[Turn]) -> dict | None:
    """Tokens sent to models, by step and by the state key they came from. Tokens are the
    provider's own count where a reply carried one, and characters / 4 otherwise."""
    sites: dict[str, list[tuple[Turn, Any]]] = defaultdict(list)
    for t in turns:
        for e in t.events:
            for p in told_apart(e.prompts):
                sites[e.node].append((t, p))
    if not sites:
        return None
    size = lambda p: p.tokens if p.tokens else p.chars / CHARS_PER_TOKEN  # noqa: E731
    total = sum(size(p) for calls in sites.values() for _, p in calls)
    keys: dict[str, dict] = {}
    out = []
    for node, calls in sites.items():
        rows = []
        for key in {k for _, p in calls for k in p.keys}:
            tokens = [(t, size(p) * p.keys[key] / max(p.chars, 1), p.seen[key]) for t, p in calls if key in p.keys]
            common = Counter(d for _, _, d in tokens).most_common(1)[0][1]
            series: dict[str, list[float]] = defaultdict(list)
            for t, n, _ in tokens:
                series[t.conversation].append(n)
            grows = any(len(s) >= 3 and all(b > a for a, b in zip(s, s[1:])) and s[-1] >= 1.5 * s[0] for s in series.values())
            row = {"name": key, "tokens": round(sum(n for _, n, _ in tokens) / len(calls)), "in_calls": len(tokens),
                   "same": len(calls) >= 3 and len(series) > 1 and common >= .8 * len(calls), "grows": grows}
            rows.append(row)
            k = keys.setdefault(key, {"name": key, "sum": 0.0, "same": True, "grows": False, "nodes": [], "sent": defaultdict(list)})
            for t, n, digest in tokens:
                k["sent"][id(t), digest].append(n)
            k["sum"] += sum(n for _, n, _ in tokens)
            k["same"] &= row["same"]
            k["grows"] |= grows
            k["nodes"].append(node)
        rows.sort(key=lambda r: -r["tokens"])
        average = sum(size(p) for _, p in calls) / len(calls)
        tools = sum(size(p) * p.tools / max(p.chars, 1) for _, p in calls) / len(calls)
        out.append({"node": node, "calls": len(calls), "tokens": round(average), "tools": round(tools), "keys": rows,
                    "rest": max(0, round(average - tools - sum(r["tokens"] for r in rows)))})
    out.sort(key=lambda s: -s["tokens"] * s["calls"])
    listed = [{"name": k["name"], "per_turn": round(k["sum"] / len(turns)), "share": round(k["sum"] / max(total, 1), 4), "same": k["same"],
               "resent": round(sum(sum(n) - max(n) for n in k["sent"].values()) / len(turns)), "most": max(map(len, k["sent"].values())),
               "grows": k["grows"], "nodes": k["nodes"]} for k in sorted(keys.values(), key=lambda k: -k["sum"])]
    return {"per_turn": round(total / len(turns)), "calls": sum(s["calls"] for s in out), "sites": out, "keys": listed,
            "rest_share": round(max(0, 1 - sum(k["share"] for k in listed)), 4),
            "counted": all(p.tokens for calls in sites.values() for _, p in calls)}


def _cost(turns: list[Turn]) -> dict | None:
    """What the model calls cost: tokens in and out, dollars where LangSmith had a price, and time.

    A price is never made up. Calls without one are kept apart, so that money.py can price them from the providers' lists or what the user types."""
    def blank() -> dict:
        return {"calls": 0, "in": 0, "out": 0, "cached": 0, "stored": 0, "cost": 0.0, "cost_in": 0.0, "cost_out": 0.0, "seconds": 0.0,
                "by": {}, "unpriced": {"calls": 0, "in": 0, "out": 0, "by": {}}}

    def add(row: dict, p: Any) -> None:
        sent, wrote = round(p.tokens or p.chars / CHARS_PER_TOKEN), p.out or 0

        def tally(by: dict) -> None:
            mine = by.setdefault(p.model or "unknown", {"in": 0, "out": 0, "cached": 0, "stored": 0, "longest": 0})
            for k, v in (("in", sent), ("out", wrote), ("cached", p.cached or 0), ("stored", p.stored or 0)):
                mine[k] += v
            mine["longest"] = max(mine["longest"], sent)  # some providers charge more for long prompts

        tally(row["by"])
        row["calls"] += 1
        row["in"] += sent
        row["out"] += wrote
        row["cached"] += p.cached or 0
        row["stored"] += p.stored or 0
        row["seconds"] += p.seconds or 0
        if p.cost:
            row["cost"] += p.cost
            row["cost_in"] += p.cost_in or 0
            row["cost_out"] += p.cost_out or 0
        else:
            row["unpriced"]["calls"] += 1
            row["unpriced"]["in"] += sent
            row["unpriced"]["out"] += wrote
            tally(row["unpriced"]["by"])

    total, nodes, models, chats = blank(), {}, {}, {}
    per_turn, runs, repeated, counted, split = [], Counter(), Counter(), 0, True
    for t in turns:
        mine = blank()
        chat = chats.setdefault(t.conversation, {**blank(), "name": t.conversation, "turns": 0})
        chat["turns"] += 1
        for e in t.events:
            if e.role != "node":
                continue
            calls = told_apart(e.prompts)
            runs[e.node] += 1
            repeated[e.node] += sum(not p.tools for p in calls) > 1  # looping over tools takes several calls by design
            for p in calls:
                for row in (total, mine, chat, nodes.setdefault(e.node, {**blank(), "node": e.node}),
                            models.setdefault(p.model or "unknown", {**blank(), "model": p.model or "unknown"})):
                    add(row, p)
                counted += bool(p.tokens)
                split &= not p.cost or p.cost_in is not None and p.cost_out is not None
        per_turn.append(mine)
    if not total["calls"]:
        return None
    for n, row in nodes.items():
        row.update(runs=runs[n], repeated=repeated[n] if row["calls"] <= 3 * runs[n] else 0)  # many calls a run: it works through a list, there is nothing to merge

    def tidy(row: dict) -> dict:
        return {**row, **{k: round(row[k], 8) for k in ("cost", "cost_in", "cost_out")}, "seconds": round(row["seconds"], 2)}

    weight = lambda r: (r["cost"], r["in"] + 4 * r["out"])  # noqa: E731  (only an order; the page sorts again once prices are known)
    return {**tidy(total), "turns": len(turns), "conversations": len(chats), "counted": counted, "priced": total["calls"] - total["unpriced"]["calls"],
            "split": split, "nodes": [tidy(r) for r in sorted(nodes.values(), key=weight, reverse=True)],
            "models": [tidy(r) for r in sorted(models.values(), key=weight, reverse=True)],
            "chats": [tidy(r) for r in sorted(chats.values(), key=weight, reverse=True)[:60]],
            "per_turn": [{"cost": round(r["cost"], 8), "in": r["in"], "out": r["out"], "unpriced": r["unpriced"]} for r in per_turn[:400]]}


def _replay(turns: list[Turn]) -> dict | None:
    """Every model call in order, as its shape: what ``stateweight simulate`` replays. Lengths and repeats, no text."""
    calls = [(n, e.node, p) for n, t in enumerate(turns) for e in t.events if e.role == "node" for p in told_apart(e.prompts) if p.parts]
    if not calls:
        return None
    first = min((p.began for _, _, p in calls if p.began is not None), default=0)
    since = lambda at: None if at is None else round(at - first, 3)  # noqa: E731
    return caching.shape({"node": node, "turn": n, "model": p.model, "at": since(p.began), "seconds": round(p.ended - p.began, 3) if p.began is not None and p.ended else None,
                          "in": round(p.tokens or p.chars / CHARS_PER_TOKEN), "out": p.out or 0, "cached": p.cached, "stored": p.stored, "counted": bool(p.tokens),
                          "parts": p.parts} for n, node, p in calls)


# --------------------------------------------------------------------------
# Nodes, edges, trace
# --------------------------------------------------------------------------
def _nodes(rec: Recorder, turns: list[Turn], keys: dict[str, dict], root: Any) -> list[dict]:
    events: dict[str, list[Event]] = defaultdict(list)
    routers: dict[str, list[Event]] = defaultdict(list)
    for t in turns:
        for e in t.events:
            (routers if e.role == "router" else events)[e.node].append(e)
    out = []
    for name, evs in events.items():
        if name == START:
            continue
        carried = _mean([e.carried for e in evs])
        reads = Counter(k for e in evs for k in e.watch.reads)
        routed = Counter(k for e in routers[name] for k in e.watch.reads)
        writes: dict[str, list] = defaultdict(lambda: [0, 0, 0])
        for e in evs:
            for k, w in e.writes.items():
                writes[k][0] += 1
                writes[k][1] += w.size
                writes[k][2] += w.same
        wasted = {k: round(v) for k, v in carried.items()
                  if k in keys and (keys[k]["status"] == "dead" or keys[k]["shared"] and k not in reads)}
        opaque = name in rec.unwatched or any(e.watch.opaque for e in evs)
        if opaque:  # what it reads is unknown, so only what nobody at all reads can be called waste here
            wasted = {k: v for k, v in wasted.items() if keys[k]["status"] == "dead"}
        out.append({
            "id": name, "label": name.replace("_", " ").strip().capitalize(), "summary": "", "runs": len(evs),
            "source": _where(rec.sources.get(name), root), "carried": {k: round(v) for k, v in carried.items()},
            "size": round(sum(carried.values())), "reads": sorted(reads), "routes_on": sorted(routed),
            "writes": {k: {"times": n, "size": round(s / n), "same": same} for k, (n, s, same) in writes.items()},
            "resaves": sum(w.stored for e in evs for w in e.writes.values() if w.same),
            "wasted": wasted, "whole": any(e.watch.whole for e in evs),
            "opaque": opaque, "again": _again(evs),
            "failed": sum(e.failed for e in evs),
            "seconds": _average([e.seconds for e in evs]), "unexplained": _average([e.unexplained for e in evs]),
        })
    return out


def _again(evs: list[Event]) -> dict:
    """Runs of a step that gave back only what the state already held, without asking a model."""
    same = [e for e in evs if e.writes and not e.prompts and not e.failed and all(w.same for w in e.writes.values())
            and any(w.size > 8 for w in e.writes.values())]
    return {"times": len(same), "seconds": _average([e.seconds for e in same])}


def _overlaps(rec: Recorder, turns: list[Turn], keys: dict[str, dict]) -> list[dict]:
    """Pairs of big keys that hold mostly the same text, perhaps in two formats. Not the graph's
    results: a finished report holds the pieces it was made from."""
    last = {t.conversation: t.final for t in turns}
    big = [k for k, v in keys.items() if v["size"] >= BIG_TEXT and v["status"] not in ("dead", "output")]
    out = []
    for i, a in enumerate(big):
        for b in big[i + 1:]:
            shares = []
            for state in last.values():
                one, two = (rec._scale.phrases.get(state[k].digest, (None,))[0] if k in state else None for k in (a, b))
                if one and two and min(len(one), len(two)) >= 40:
                    shares.append(len(one & two) / min(len(one), len(two)))
            if len(shares) >= len(last) / 2 and sum(shares) / len(shares) >= .6:
                small, large = sorted((a, b), key=lambda k: keys[k]["size"])
                out.append({"small": small, "large": large, "share": round(sum(shares) / len(shares), 3)})
    return out


def _average(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(sum(known) / len(known), 3) if known else None


def _mean(rows: list[dict[str, int]]) -> dict[str, float]:
    total: Counter = Counter()
    for row in rows:
        total.update(row)
    return {k: v / len(rows) for k, v in total.items()}


def _where(source: dict | None, root: Any) -> dict:
    if not source or not source.get("file"):
        return {}
    path = Path(source["file"])
    try:
        shown = path.resolve().relative_to(Path(root or ".").resolve()).as_posix()
    except ValueError:
        shown = path.name  # outside the project: don't leak the machine's folders
    return {"file": shown, "line": source["line"], "function": source["function"]}


def _edges(rec: Recorder, turns: list[Turn]) -> list[dict]:
    try:
        drawn = {(e.source, e.target) for e in rec.graph.get_graph().edges}
    except Exception:
        drawn = set()
    count: Counter = Counter()
    for t in turns:
        before = {START}
        for step in _steps(t):
            now = {e.node for e in step}
            for target in now:
                known = [s for s in before if (s, target) in drawn] or list(before)
                count.update((s, target) for s in known)
            before = now
        count.update((s, END) for s in before)
    return [{"from": a, "to": b, "times": n} for (a, b), n in count.items()]


def _steps(turn: Turn) -> list[list[Event]]:
    by_step: dict[int, list[Event]] = defaultdict(list)
    for e in turn.events:
        if e.role == "node":
            by_step[e.step].append(e)
    return [by_step[s] for s in sorted(by_step)]


def _trace(turn: Turn) -> dict:
    routed = defaultdict(set)
    for e in turn.events:
        if e.role == "router":
            routed[e.node] |= e.watch.reads
    start = next(e for e in turn.events if e.role == "input")
    return {
        "turn": turn.id, "conversation": turn.conversation,
        "input": {k: {"size": w.size, "same": w.same} for k, w in start.writes.items()},
        "steps": [{"node": e.node, "step": e.step, "carried": e.carried, "reads": sorted(e.watch.reads),
                   "routes_on": sorted(routed[e.node]), "whole": e.watch.whole, "failed": e.failed,
                   "writes": {k: {"size": w.size, "same": w.same} for k, w in e.writes.items()}}
                  for step in _steps(turn) for e in step],
        "final": {k: w.size for k, w in turn.final.items()},
    }
