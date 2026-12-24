"""The recorder must see what happens and change nothing."""
import asyncio
import operator
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

import bookshop
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send
from pydantic import BaseModel

from stateweight import weigh

BIG = "x" * 1000


class S(TypedDict, total=False):
    q: str
    kb: str
    log: Annotated[list, operator.add]
    out: str


def chain(state, **nodes):
    g = StateGraph(state)
    names = list(nodes)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    for a, b in zip([START, *names], [*names, END]):
        g.add_edge(a, b)
    return g


def key(p, name):
    return next(k for k in p["keys"] if k["name"] == name)


def node(p, name):
    return next(n for n in p["nodes"] if n["id"] == name)


def stored(saver):
    out = {}
    for (_, _, channel, _), (_, blob) in saver.blobs.items():
        if not channel.startswith(("__", "branch:")):
            out[channel] = out.get(channel, 0) + len(blob or b"")
    return out


def test_same_results_and_same_storage_as_without_it():
    plain, watched = InMemorySaver(), InMemorySaver()
    a = bookshop.build(plain)
    bookshop.run(a)
    with weigh(bookshop.build(watched)) as b:
        bookshop.run(b)
        profile = b.profile()
    config = {"configurable": {"thread_id": "ana"}}
    assert a.get_state(config).values == b.graph.get_state(config).values
    assert stored(plain) == stored(watched)
    # what it says is stored is what LangGraph really stored (rounded per turn, and to a byte per appended message)
    assert abs(profile["storage"]["changed_per_turn"] * 10 - sum(stored(plain).values())) <= 15


def test_restore_leaves_no_trace():
    app = bookshop.build()
    before = {n: app.nodes[n].bound.func for n in app.nodes if n != START}
    weigh(app).restore()
    assert before == {n: app.nodes[n].bound.func for n in app.nodes if n != START}
    assert "stream" not in vars(app) and "astream" not in vars(app)
    with weigh(app), pytest.raises(RuntimeError, match="already"):
        weigh(app)


def test_reads_copies_and_routers():
    g = StateGraph(S)
    g.add_node("load", lambda s: {"kb": BIG})
    g.add_node("copy", lambda s: {**s, "out": "a"})
    g.add_node("use", lambda s: {"out": s["kb"][:2]})
    g.add_edge(START, "load")
    g.add_conditional_edges("load", lambda s: "copy" if s.get("q") else "use", ["copy", "use"])
    g.add_edge("copy", "use")
    g.add_edge("use", END)
    with weigh(g) as app:
        app.invoke({"q": "hi"})
        p = app.profile()
    assert node(p, "load")["routes_on"] == ["q"]
    assert node(p, "copy")["reads"] == [] and node(p, "copy")["whole"]
    assert node(p, "use")["reads"] == ["kb"]
    assert key(p, "kb")["written_by"] == ["load"] and list(key(p, "kb")["rewrites"]) == ["copy"]


def test_reading_after_a_copy_still_counts():
    def both(s):
        copy = {**s}
        return {"out": s["kb"][:1] + copy["q"]}

    with weigh(chain(S, both=both)) as app:
        app.invoke({"q": "a", "kb": BIG})
        assert node(app.profile(), "both")["reads"] == ["kb"]


class Model(BaseModel):
    q: str = ""
    kb: str = ""
    out: str = ""


@dataclass
class Data:
    q: str = ""
    kb: str = ""
    out: str = ""
    seen: list = field(default_factory=list)


@pytest.mark.parametrize("schema", [Model, Data])
def test_object_state(schema):
    types = []

    def load(s):
        types.append(isinstance(s, schema))
        return {"kb": BIG}

    def use(s):
        return {"out": s.kb[:2]}

    with weigh(chain(schema, load=load, use=use)) as app:
        assert app.invoke(schema(q="hi"))["out"] == "xx"
        p = app.profile()
    assert types == [True] and node(p, "use")["reads"] == ["kb"] and node(p, "load")["reads"] == []


def test_async_and_streaming():
    async def load(s):
        return {"kb": BIG}

    async def use(s):
        return {"out": s["kb"][:2]}

    async def go(app):
        assert (await app.ainvoke({"q": "a"}))["out"] == "xx"
        return [c async for c in app.astream({"q": "b"}, stream_mode="updates")]

    with weigh(chain(S, load=load, use=use)) as app:
        chunks = asyncio.run(go(app))
        p = app.profile()
    assert [list(c) for c in chunks] == [["load"], ["use"]]
    assert p["runs"]["turns"] == 2 and node(p, "use")["reads"] == ["kb"]


def test_concurrent_conversations_stay_apart():
    async def slow(s):
        await asyncio.sleep(.01)
        return {"out": s["q"], "kb": s["q"] * 500}

    async def go(app):
        await asyncio.gather(*(app.ainvoke({"q": str(i)}, {"configurable": {"thread_id": f"t{i}"}}) for i in range(5)))

    with weigh(chain(S, slow=slow).compile(checkpointer=InMemorySaver())) as app:
        asyncio.run(go(app))
        p = app.profile()
    assert p["runs"]["conversations"] == 5 and not key(p, "kb")["shared"]


def test_command_and_send():
    g = StateGraph(S)
    g.add_node("start", lambda s: Command(update={"kb": BIG}, goto=[Send("work", {"q": "1"}), Send("work", {"q": "2"})]))
    g.add_node("work", lambda s: {"log": [s["q"]]})
    g.add_edge(START, "start")
    g.add_edge("work", END)
    with weigh(g) as app:
        assert sorted(app.invoke({"q": "a"})["log"]) == ["1", "2"]
        p = app.profile()
    assert key(p, "kb")["written_by"] == ["start"] and node(p, "work")["runs"] == 2


def test_forwarding_the_state_itself():
    """A node that returns or sends on the state it was given must not leak the watcher."""
    seen = []
    g = StateGraph(S)
    g.add_node("a", lambda s: s)
    g.add_node("b", lambda s: seen.append(type(s["log"][0])) or {})
    g.add_edge(START, "a")
    g.add_conditional_edges("a", lambda s: [Send("b", s)], ["b"])
    with weigh(g) as app:
        app.invoke({"q": "a", "log": [{"x": 1}]})
    assert seen == [dict]


def test_subgraph_is_reported_as_unseen():
    inner = chain(S, deep=lambda s: {"out": s["kb"][:1]}).compile()
    with weigh(chain(S, load=lambda s: {"kb": BIG}, inner=inner)) as app:
        assert app.invoke({"q": "a"})["out"] == "x"
        p = app.profile()
    assert node(p, "inner")["opaque"] and key(p, "kb")["status"] == "unknown"


def test_a_failing_node_still_fails_and_is_noted():
    def boom(s):
        raise KeyError("nope")

    with weigh(chain(S, load=lambda s: {"kb": BIG}, boom=boom)) as app:
        with pytest.raises(KeyError):
            app.invoke({"q": "a"})
        assert app.profile()["runs"]["failed"] == 1


def test_no_values_in_the_profile(tmp_path):
    secret = "SECRET-4111-1111"
    with weigh(chain(S, load=lambda s: {"kb": secret * 90}, use=lambda s: {"out": s["kb"][:20]})) as app:
        app.invoke({"q": secret})
        page = app.report(tmp_path / "r")
    for f in page.parent.iterdir():
        assert "SECRET" not in f.read_text(encoding="utf-8")
