"""Every LangGraph feature the fixes recommend, checked against the real library."""
import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

import pytest
from langgraph.channels import UntrackedValue
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from test_recorder import stored

ONE = {"configurable": {"thread_id": "1"}}
KB = "k" * 5000


def graph(state, saver, *nodes, **options):
    g = StateGraph(state, **options)
    for n in nodes:
        g.add_node(n.__name__, n)
    names = [n.__name__ for n in nodes]
    for a, b in zip([START, *names], [*names, END]):
        g.add_edge(a, b)
    return g.compile(checkpointer=saver)


def test_runtime_context_is_never_stored():
    @dataclass
    class Ctx:
        kb: str

    class S(TypedDict, total=False):
        a: str

    def answer(state, runtime: Runtime[Ctx]):
        return {"a": runtime.context.kb[:3]}

    saver = InMemorySaver()
    assert graph(S, saver, answer, context_schema=Ctx).invoke({"a": ""}, ONE, context=Ctx(KB))["a"] == "kkk"
    assert sum(stored(saver).values()) < 20


def test_untracked_value_is_never_stored():
    class S(TypedDict, total=False):
        kb: Annotated[str, UntrackedValue]
        a: str

    def load(state):
        return {"kb": KB}

    def answer(state):
        return {"a": state["kb"][:3]}

    saver = InMemorySaver()
    assert graph(S, saver, load, answer).invoke({"a": ""}, ONE)["a"] == "kkk"
    assert sum(stored(saver).values()) < 20


def test_private_state_is_stored_so_it_does_not_help():
    class S(TypedDict, total=False):
        a: str

    class Private(TypedDict):
        kb: str

    def load(state: S) -> Private:
        return {"kb": KB}

    def answer(state: Private):
        return {"a": state["kb"][:3]}

    saver = InMemorySaver()
    graph(S, saver, load, answer).invoke({"a": ""}, ONE)
    assert stored(saver)["kb"] > 5000


def test_removing_old_messages():
    from langchain_core.messages import HumanMessage, RemoveMessage
    from langgraph.graph.message import add_messages

    class S(TypedDict):
        messages: Annotated[list, add_messages]

    def trim(state):
        return {"messages": [RemoveMessage(id=m.id) for m in state["messages"][:-12]]}

    out = graph(S, None, trim).invoke({"messages": [HumanMessage(str(i)) for i in range(20)]})
    assert [m.content for m in out["messages"]] == [str(i) for i in range(8, 20)]


def test_delta_channel_stores_changes_not_the_whole_list():
    delta = pytest.importorskip("langgraph.channels", reason="langgraph 1.2+")
    if not hasattr(delta, "DeltaChannel"):
        pytest.skip("langgraph 1.2+")

    def size(channel):
        S = TypedDict("S", {"log": Annotated[list, channel]})

        def say(state):
            return {"log": ["b" * 200]}

        saver = InMemorySaver()
        app = graph(S, saver, say)
        for _ in range(20):
            out = app.invoke({"log": ["u" * 200]}, ONE)
        assert len(out["log"]) == 40
        return stored(saver).get("log", 0)

    grown = size(operator.add)
    assert grown > 150_000 and size(delta.DeltaChannel(lambda old, new: old + [x for part in new for x in part])) < grown / 10


def test_untracked_value_is_gone_after_an_interrupt():
    from langgraph.types import Command, interrupt

    class S(TypedDict, total=False):
        kb: Annotated[str, UntrackedValue]
        a: str

    def load(state):
        return {"kb": KB}

    def approve(state):
        ok = interrupt("ok?")
        return {"a": f"{ok} {'kb' in state}"}

    app = graph(S, InMemorySaver(), load, approve)
    app.invoke({"a": ""}, ONE)
    assert app.invoke(Command(resume="yes"), ONE)["a"] == "yes False"


def test_send_payloads_are_saved():
    from langgraph.types import Send

    class S(TypedDict, total=False):
        a: Annotated[list, operator.add]

    g = StateGraph(S)
    g.add_node("plan", lambda s: {})
    g.add_node("work", lambda s: {"a": [len(s["doc"])]})
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", lambda s: [Send("work", {"doc": KB})], ["work"])
    saver = InMemorySaver()
    assert g.compile(checkpointer=saver).invoke({"a": []}, ONE)["a"] == [5000]
    saved = repr(dict(saver.writes)) + repr(dict(saver.storage)) + repr(dict(saver.blobs))
    assert KB in saved


def test_keys_shared_with_a_subgraph_are_saved_in_both():
    class S(TypedDict, total=False):
        kb: str
        a: str

    def inner(state):
        return {"a": state["kb"][:2]}

    g = StateGraph(S)
    g.add_node("inner", graph(S, None, inner))
    g.add_edge(START, "inner")
    saver = InMemorySaver()
    g.compile(checkpointer=saver).invoke({"kb": KB}, ONE)
    copies = [k for k, (_, blob) in saver.blobs.items() if k[2] == "kb" and len(blob or b"") > 5000]
    assert len({namespace for _, namespace, _, _ in copies}) == 2


def test_returning_the_whole_state_repeats_a_list_with_a_reducer():
    class S(TypedDict, total=False):
        log: Annotated[list, operator.add]
        a: str

    def done(state):
        return {**state, "a": "x"}

    assert graph(S, None, done).invoke({"log": ["one"]})["log"] == ["one", "one"]
