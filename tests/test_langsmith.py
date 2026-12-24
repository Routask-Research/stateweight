"""LangSmith traces, end to end: real LangGraph runs, served back by a small fake LangSmith."""
import json
import operator
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Annotated, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.graph import END, START, StateGraph
from langsmith._internal._serde import dumps_json

from stateweight import weigh
from stateweight.__main__ import _settings, main
from stateweight.analyze import analyze
from stateweight.langsmith import Api, LangSmithError, Traces, when

SECRET = "my phone is 555-0100 and my name is Rosalind"
CODE = '''
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    question: str
    book: str
    debug: str
    lines: Annotated[list, operator.add]
    answer: str

def load(state):
    return {"book": "All about returns and refunds at the shop. " * 100, "debug": "x" * 900}

def answer(state):
    model.invoke("Use this book. " + state["book"] + part(state))
    return {**state, "answer": "ok", "lines": ["one more line for the log"]}

def part(s):
    return s.get("question", "")

def pick(state):
    return "end" if state["answer"] else "load"

def build(router=pick):
    g = StateGraph(State)
    g.add_node("load", load)
    g.add_node("answer", {}.get("answer", answer))
    g.add_node("never", part)
    g.add_edge(START, "load"); g.add_edge("load", "answer"); g.add_edge("never", END)
    g.add_conditional_edges("answer", router, {"end": END, "load": "load", "never": "never"})
    return g.compile()
'''


class Client:
    """Stands in for LangSmith's client: keeps the runs LangChain's tracer would upload."""

    def __init__(self):
        self.runs = {}

    def create_run(self, **run):
        self.runs[str(run["id"])] = _sent(run)

    def update_run(self, run_id=None, **run):
        self.runs[str(run_id)].update({k: v for k, v in _sent(run).items() if v is not None})

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


def _billed(usage, old):
    if not usage:
        return {}
    a, b = usage["input_tokens"], usage["output_tokens"]
    cost = [a * 2 / 1e6 + b * 8 / 1e6, a * 2 / 1e6, b * 8 / 1e6]
    details = {"cache_read": 100, "cache_creation": 600}
    return {"prompt_tokens": a, "completion_tokens": b, "prompt_token_details": details if old else {"raw": details},
            **dict(zip(("total_cost", "prompt_cost", "completion_cost"), map(str, cost) if old else cost))}  # the older API sends decimals as text


def _sent(run):
    return json.loads(dumps_json(run))  # what LangSmith's own client would put on the wire


@pytest.fixture
def shop(tmp_path):
    """A project, its graph, the traces of 4 turns in 2 conversations, and what a live measurement says."""
    root = tmp_path / "shop"
    root.mkdir()
    (root / "graph.py").write_text(CODE)
    space = {"model": GenericFakeChatModel(messages=iter(AIMessage("sure", usage_metadata={"input_tokens": 1000, "output_tokens": 1, "total_tokens": 1001})
                                                         for _ in range(99)))}
    exec(compile(CODE, str(root / "graph.py"), "exec"), space)
    chats = [("ana +57300", f"{SECRET} 1"), ("ana +57300", "two?"), ("ben +57301", "three?"), ("ben +57301", "four?")]
    client = Client()
    app = space["build"]()
    for who, text in chats:
        app.invoke({"question": text}, {"configurable": {"thread_id": who}, "run_name": "graph", "metadata": {"thread_id": who},
                                        "callbacks": [LangChainTracer(client=client)]})
    with weigh(space["build"](), name="shop") as live:
        for who, text in chats:
            live.invoke({"question": text}, {"configurable": {"thread_id": who}})
        measured = live.profile(root)
    return root, client, measured


class Server:
    """Two workspaces, w1 (with shop-dev) and w2 (empty), and a price of $2 in and $8 out per million tokens."""

    def __init__(self, client, *, old=False, busy=0):
        self.asked, self.old, self.busy, self.keys = [], old, busy, []
        rows = []
        for run in client.runs.values():
            usage = [g["message"]["kwargs"].get("usage_metadata") for batch in ((run.get("outputs") or {}).get("generations") or []) if isinstance(batch, list) for g in batch if "message" in g]
            rows.append({**run, "status": "error" if run.get("error") else "success", **_billed(usage[0] if usage else None, old)})
        rows.sort(key=lambda r: r["start_time"], reverse=True)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, data):
                body = json.dumps(data).encode()
                self.send_response(code)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                outer.asked.append(("GET", self.path))
                outer.keys.append(self.headers.get("x-api-key"))
                if self.headers.get("x-api-key") != "good-key":
                    return self.send(403, {})
                if self.path == "/api/v2/workspaces":
                    return self.send(404, {}) if old else self.send(200, {"items": [{"id": "w1", "display_name": "Dev"}, {"id": "w2", "display_name": "Empty"}], "next_cursor": None})
                if self.path == "/api/v1/workspaces":
                    return self.send(200, [{"id": "w1", "display_name": "Dev"}])
                everything = [{"id": str(uuid.UUID(int=7)), "name": "shop-dev", "last_run_start_time": rows[0]["start_time"], "run_count": len(rows)}] if self.headers.get("X-Tenant-Id") != "w2" else []
                self.send(200, everything if "name=shop-dev" in self.path or "name=" not in self.path else [])

            def do_POST(self):
                asked = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.asked.append(("POST", self.path, asked))
                if outer.busy:
                    outer.busy -= 1
                    return self.send(429, {})
                new = self.path == "/api/v2/runs/query"
                if new and outer.old:
                    return self.send(404, {})
                trace, fields = asked.get("trace_id" if new else "trace"), [f.lower() for f in asked["selects" if new else "select"]]
                found = [r for r in rows if (not trace or r["trace_id"] == trace) and (not asked.get("is_root") or "." not in r["dotted_order"])]
                at = int(asked.get("cursor") or 0)
                page, more = [{k: r.get(k) for k in fields} for r in found[at:at + 3]], str(at + 3) if at + 3 < len(found) else None  # short pages
                self.send(200, {"items": page, "next_cursor": more} if new else {"runs": page, "cursors": {"next": more}})

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"


@pytest.fixture
def serve(monkeypatch):
    started = []

    def start(client, **how):
        started.append(Server(client, **how))
        for name in ("LANGSMITH_WORKSPACE_ID", "LANGCHAIN_API_KEY", "LANGCHAIN_ENDPOINT"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("LANGSMITH_ENDPOINT", started[-1].url)
        monkeypatch.setenv("LANGSMITH_API_KEY", "good-key")
        monkeypatch.setattr("time.sleep", lambda s: None)
        return started[-1]
    yield start
    for s in started:
        s.http.shutdown()
        s.http.server_close()


def read(root, tmp_path, *more):
    out = tmp_path / "report"
    code = main(["langsmith", "shop-dev", "--root", str(root), "--folder", str(out), *more])
    return code, json.loads((out / "profile.json").read_text(encoding="utf-8")) if (out / "profile.json").exists() else None


@pytest.mark.parametrize("old", [False, True])
def test_traces_say_what_a_live_run_says(shop, serve, tmp_path, old):
    root, client, live = shop
    server = serve(client, old=old)
    code, data = read(root, tmp_path)
    assert code == 0
    assert data["runs"] | {"files": 0} == live["runs"] | {"files": 0}
    a, b = ({k["name"]: k for k in d["keys"]} for d in (data, live))
    assert a.keys() == b.keys()
    for name in a:
        for field in ("size", "status", "read_by", "written_by", "same_in", "shared", "rewrites", "channel", "stored_per_turn"):
            assert a[name][field] == b[name][field], (name, field)
    assert data["storage"] == live["storage"] and data["state"] == live["state"]
    assert [f["id"] for f in data["findings"]] == [f["id"] for f in live["findings"]]
    assert [{k: n[k] for k in ("id", "reads", "routes_on", "writes", "carried", "source")} for n in data["nodes"]] \
        == [{k: n[k] for k in ("id", "reads", "routes_on", "writes", "carried", "source")} for n in live["nodes"]]
    assert data["unreached"] == ["never"]
    cost = data["cost"]
    assert (cost["calls"], cost["in"], cost["out"], cost["cached"], cost["stored"], cost["priced"]) == (4, 4000, 4, 400, 2400, 4) and live["cost"]["priced"] == 0
    assert cost["cost"] == pytest.approx(4 * (.002 + 8e-6)) and cost["cost_in"] == pytest.approx(.008) and cost["split"]
    assert [n["node"] for n in cost["nodes"]] == ["answer"] and (live["cost"]["in"], live["cost"]["out"]) == (4000, 4)
    assert all(n["seconds"] >= n["unexplained"] >= 0 for n in data["nodes"])
    assert data["prompts"]["per_turn"] == 1000 and data["prompts"]["counted"]
    book = next(k for k in data["prompts"]["keys"] if k["name"] == "book")
    assert book["share"] == pytest.approx(next(k for k in live["prompts"]["keys"] if k["name"] == "book")["share"], abs=.01)
    paths = {a[1].split("?")[0] for a in server.asked}
    assert paths == {"/api/v1/sessions", "/api/v2/runs/query"} | ({"/api/v1/runs/query"} if old else set())  # nothing that writes


def test_a_graph_that_saves_its_state_reads_the_same_too(tmp_path):
    """Second turns start from what was saved, subgraphs belong to their step, and Commands are unwrapped."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    class State(TypedDict):
        text: str
        kept: str
        log: Annotated[list, operator.add]

    inner = StateGraph(State)
    inner.add_node("deep", lambda s: {"log": ["from inside"]})
    inner.add_edge(START, "deep")

    def first(state) -> Command:
        return Command(goto="sub", update={"kept": "k" * 500, "log": [state["text"]]})

    def build():
        g = StateGraph(State)
        g.add_node("first", first, destinations=("sub",))
        g.add_node("sub", inner.compile())
        g.add_edge(START, "first")
        return g.compile(checkpointer=InMemorySaver())

    client, app = Client(), build()
    with weigh(build(), name="x") as live:
        for text in ("a", "b", "c"):
            app.invoke({"text": text}, {"configurable": {"thread_id": "t"}, "metadata": {"thread_id": "t"}, "callbacks": [LangChainTracer(client=client)]})
            live.invoke({"text": text}, {"configurable": {"thread_id": "t"}})
        b = live.profile()
    traces = {}
    for run in client.runs.values():
        traces.setdefault(run["trace_id"], []).append(run)
    a = analyze(Traces(list(traces.values()), name="x"))
    assert a["state"]["size"] == b["state"]["size"] and a["runs"]["steps"] == b["runs"]["steps"] == 6
    sizes = lambda d: {k["name"]: (k["size"], k["max"]) for k in d["keys"]}  # noqa: E731
    assert sizes(a) == sizes(b)
    assert {n["id"]: n["carried"] for n in a["nodes"]} == {n["id"]: n["carried"] for n in b["nodes"]}
    kept = lambda d: next(k["rewrites"] for k in d["keys"] if k["name"] == "kept")  # noqa: E731
    assert kept(a)["first"] == kept(b)["first"]


def test_no_value_reaches_the_report(shop, serve, tmp_path, capsys):
    root, client, _ = shop
    assert SECRET in json.dumps(client.runs)  # it is in the traces
    serve(client)
    read(root, tmp_path)
    everything = capsys.readouterr().out + "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "report").iterdir())
    for private in ("Rosalind", "555-0100", "ana +57300", "+57301", "All about returns", "good-key"):
        assert private not in everything
    assert "chat 1" in everything and "chat 2" in everything


def test_it_stops_at_the_number_of_turns_asked_for(shop, serve, tmp_path):
    root, client, _ = shop
    server = serve(client, busy=2)  # and waits when told to slow down
    assert read(root, tmp_path, "--turns", "2")[1]["runs"]["turns"] == 2
    assert len({a[2]["trace_id"] for a in server.asked if len(a) == 3 and "trace_id" in a[2]}) == 2


def test_without_the_code_nothing_is_called_unused(shop, serve, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    serve(shop[1])
    data = read(empty, tmp_path)[1]
    assert {k["status"] for k in data["keys"]} == {"unknown"} and not any(f["id"].startswith("dead") for f in data["findings"])


@pytest.mark.parametrize("change, says", [
    ({"LANGSMITH_API_KEY": "bad"}, "refused the key"), ({"LANGSMITH_API_KEY": ""}, "LANGSMITH_API_KEY"),
    ({"LANGSMITH_ENDPOINT": "http://smith.example.com"}, "won't be sent"),
])
def test_what_goes_wrong_is_said_plainly(shop, serve, tmp_path, monkeypatch, capsys, change, says):
    serve(shop[1])
    for name, value in change.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert read(shop[0], tmp_path)[0] == 2
    assert says in capsys.readouterr().err


def test_a_wrong_project_names_the_right_ones(shop, serve, tmp_path, capsys):
    serve(shop[1])
    assert main(["langsmith", "shop", "--root", str(shop[0]), "--folder", str(tmp_path / "r")]) == 2
    assert "It can see: shop-dev" in capsys.readouterr().err


def test_hidden_inputs_are_noticed(shop, serve, tmp_path, capsys):
    for run in shop[1].runs.values():
        run["inputs"] = {}
    serve(shop[1])
    assert read(shop[0], tmp_path)[0] == 2
    assert "don't hold what the steps received" in capsys.readouterr().err


def test_an_env_file_gives_only_the_langsmith_settings(tmp_path, monkeypatch):
    for name in ("LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "e").write_text('DATABASE_URL=postgres://secret\nexport LANGSMITH_API_KEY="k#1" # mine\nLANGSMITH_PROJECT=dev # x\nMY_LANGSMITH_=no\n')
    found = _settings(str(tmp_path / "e"))
    assert (found["LANGSMITH_API_KEY"], found["LANGSMITH_PROJECT"]) == ("k#1", "dev")
    assert "DATABASE_URL" not in found and "MY_LANGSMITH_" not in found


def test_times_and_addresses():
    assert (when("2h") - when("1d")).total_seconds() == pytest.approx(22 * 3600, abs=5)
    assert when("2026-12-01").isoformat() == "2026-12-01T00:00:00+00:00"
    with pytest.raises(LangSmithError):
        when("soon")
    for given in ("https://eu.api.smith.langchain.com", "https://eu.api.smith.langchain.com/", "https://eu.api.smith.langchain.com/api/v1"):
        assert Api("k", given).base == "https://eu.api.smith.langchain.com"
