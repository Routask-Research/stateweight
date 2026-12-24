"""The data check: what it says is missing has to be missing, and it must stay quiet otherwise."""
import datetime
import uuid

import pytest

from stateweight.analyze import analyze
from stateweight.enough import assess
from stateweight.langsmith import Traces, _time

T0 = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc)


def trace(thread="t", *, nodes=("plan", "reply"), calls=1, tokens=True, price=True, model="m-1", inputs=True, gap=0.0, outside=False):
    """One graph run as LangSmith would return it."""
    top = str(uuid.uuid4())
    rows, at = [], [T0]

    def run(name, type, parents, seconds, **more):
        id = top if not parents else str(uuid.uuid4())
        rows.append({"id": id, "trace_id": top, "name": name, "run_type": type, "status": "success", "start_time": at[0].isoformat(),
                     "end_time": (at[0] + datetime.timedelta(seconds=seconds)).isoformat(),
                     "dotted_order": ".".join(f"20261201T000000000000Z{i}" for i in [*parents, id]), "extra": {"metadata": {}}, "inputs": {}, "outputs": {}, **more})
        return id

    state = {"text": "hello there my friend", "plan": "p" * 300}
    run("graph", "chain", [], 9, inputs=state, outputs=state, extra={"metadata": {"thread_id": thread} if thread else {}})
    for step, name in enumerate(nodes, 1):
        id = run(name, "chain", [top], calls + gap, inputs=state if inputs else {}, outputs={"plan": f"{step}" * 300},
                 extra={"metadata": {"langgraph_node": name, "langgraph_step": step}})
        for _ in range(calls):
            run("llm", "llm", [top, id], 1, inputs={"messages": [{"role": "user", "content": "say something nice"}]}, prompt_tokens=100 if tokens else None,
                completion_tokens=10 if tokens else None, total_cost=.001 if price else None, prompt_cost=.0008 if price else None, completion_cost=.0002 if price else None,
                extra={"metadata": {"ls_model_name": model} if model else {}})
            at[0] += datetime.timedelta(seconds=1)
        at[0] += datetime.timedelta(seconds=gap)
    if outside:
        run("llm", "llm", [top], 1, total_cost=.5, extra={"metadata": {"ls_model_name": model}})
    return rows


CODE = '''
from langgraph.graph import StateGraph
class S(TypedDict):
    text: str
    plan: str
def plan(state): return {"plan": state["text"]}
def reply(state): return {"plan": state["plan"]}
g = StateGraph(S)
g.add_node("plan", plan)
g.add_node("reply", reply)
'''


def checks(tmp_path, traces, code=CODE):
    (tmp_path / "g.py").write_text(code)
    found = Traces(traces, name="x", root=tmp_path)
    data = analyze(found, tmp_path)
    return data, {c["id"]: c for c in data["enough"]["checks"]}


def plenty(n=30, **how):
    return [trace(f"t{i % 6}", **how) for i in range(n)]


def test_good_traces_need_nothing(tmp_path):
    data, found = checks(tmp_path, plenty())
    assert data["enough"]["verdict"] == "yes", [c for c in found.values() if c["level"] != "good"]
    assert all(not c["steps"] and not c["snippet"] for c in found.values())


@pytest.mark.parametrize("how, id, level", [
    ({"tokens": False, "price": False}, "tokens", "bad"), ({"price": False}, "prices", "warn"), ({"price": False, "model": ""}, "prices", "warn"),
    ({"gap": 2}, "time", "warn"), ({"outside": True}, "outside", "warn"), ({"nodes": ("plan",)}, "coverage", "warn"), ({"nodes": ("plan", "old_step", "reply")}, "version", "warn"),
])
def test_each_gap_is_named_with_what_to_do(tmp_path, how, id, level):
    data, found = checks(tmp_path, plenty(**how))
    assert found[id]["level"] == level and found[id]["steps"] and data["enough"]["verdict"] == "partly"


def test_what_makes_it_not_enough(tmp_path):
    assert checks(tmp_path, [trace()])[0]["enough"]["verdict"] == "no"
    half = [trace(f"t{i}", inputs=i == 0) for i in range(30)]
    data, found = checks(tmp_path, half)
    assert found["state"]["level"] == "bad" and data["enough"]["verdict"] == "no"


def test_turns_without_a_thread_are_noticed(tmp_path):
    found = checks(tmp_path, [trace(None) for _ in range(30)])[1]
    assert found["threads"]["level"] == "bad" and "thread_id" in found["threads"]["snippet"]


def test_a_provider_called_directly_is_noticed(tmp_path):
    direct = CODE.replace('def reply(state): return {"plan": state["plan"]}', 'def reply(state): return {"plan": talk(state["plan"])}\ndef talk(x): return client.chat.completions.create(messages=[x])')
    silent = plenty()
    for t in silent:
        steps = {r["id"] for r in t if r["name"] == "reply"}
        t[:] = [r for r in t if not (r["run_type"] == "llm" and any(s in r["dotted_order"] for s in steps))]
    found = checks(tmp_path, silent, direct)[1]
    assert found["calls"]["level"] == "warn" and "`reply`" in found["calls"]["detail"] and "wrap_openai" in found["calls"]["snippet"]
    assert "calls" not in checks(tmp_path, plenty(), direct)[1]  # traced after all


def test_asking_twice_is_a_finding(tmp_path):
    data = checks(tmp_path, plenty(calls=2))[0]
    assert {f["id"] for f in data["findings"] if f["kind"] == "calls"} == {"calls:plan", "calls:reply"}
    assert data["cost"]["nodes"][0]["repeated"] == 30
    assert not any(f["kind"] == "calls" for f in checks(tmp_path, plenty())[0]["findings"])


def test_time_that_overlaps_is_counted_once():
    def run(id, up, a, b):
        ids = {"s": "00000000-0000-0000-0000-000000000001", "a": "00000000-0000-0000-0000-000000000002", "b": "00000000-0000-0000-0000-000000000003"}
        return {"id": ids[id], "dotted_order": ".".join("x" + ids[i] for i in [*up, id]), "start_time": f"2026-12-01T00:00:{a:02}", "end_time": f"2026-12-01T00:00:{b:02}+00:00"}
    step = run("s", [], 0, 10)
    assert _time(step, [step, run("a", ["s"], 1, 5), run("b", ["s"], 3, 7)]) == (10, 4)
    assert _time({**step, "end_time": None}, []) == (None, None)


def test_a_live_run_is_checked_too(tmp_path):
    from test_recorder import S, chain

    from stateweight import weigh
    with weigh(chain(S, a=lambda s: {"out": s["q"]}).compile()) as app:
        app.invoke({"q": "x"})
        found = app.profile()["enough"]
    assert found["verdict"] == "no" and {"volume", "coverage", "calls"} == {c["id"] for c in found["checks"]}
    assert assess  # the same function serves both
