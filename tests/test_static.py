"""Source-only checks. A false alarm is worse than a miss, so most of these are about staying quiet."""
import textwrap

from stateweight.static import check

BASE = '''
from langgraph.graph import StateGraph, MessagesState
class Base(TypedDict):
    question: str
class State(Base):
    messages: Annotated[list, add_messages]
    draft: str
    debug: dict
    answer: str
def one(state: State):
    return {"draft": state["question"], "debug": {"a": 1}}
def two(state):
    state["answer"] = state["draft"]
    return state
async def three(state):
    new = {**state, "answer": "x"}
    return new
def build():
    g = StateGraph(State)
    g.add_node("one", one)
    g.add_node(two)
    g.add_node("three", three)
    return g.compile(checkpointer=InMemorySaver())
'''


def look(tmp_path, code=BASE, **files):
    (tmp_path / "app.py").write_text(textwrap.dedent(code))
    for name, text in files.items():
        (tmp_path / name.replace("__", ".")).write_text(text)
    return check(tmp_path)


def test_it_finds_the_three_habits(tmp_path):
    row, = look(tmp_path)
    assert (row["nodes"], row["found"], row["keys"]) == (3, 3, 5)  # question comes from the base class
    assert sorted(row["unread"]) == ["answer", "debug"]
    assert [(h["node"], h["how"]) for h in row["handed_back"]] == [("two", "state"), ("three", "new")]
    assert row["untrimmed"] == "messages" and row["savers"] == ["InMemorySaver"]


def test_any_sign_of_a_reader_keeps_a_key_quiet(tmp_path):
    for i, (name, text) in enumerate({
        "a__py": "print(result['debug'])", "b__py": "x = out.debug", "c__py": "KEYS = ['debug']", "d__py": "P = 'Look at {debug} first'",
        "e__ts": "const d = reply.debug", "f__py": "def show(debug): ...\nshow(**state)", "g__md": "Use {debug} here",
    }.items()):
        folder = tmp_path / str(i)
        folder.mkdir()
        assert list(look(folder, **{name: text})[0]["unread"]) == ["answer"], name


def test_prose_tests_and_writes_are_not_readers(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("assert r['debug']")
    row, = look(tmp_path, a__md="The debug key", b__py="other = {'debug': 2}\nother['debug'] = 3")
    assert "debug" in row["unread"]


def test_trimming_anywhere_and_partial_updates_are_fine(tmp_path):
    row, = look(tmp_path, BASE.replace("return state\n", "return {'answer': state['draft']}\n").replace("return new", "return {'answer': new['draft']}"),
                a__py="from langchain_core.messages import trim_messages")
    assert row["handed_back"] == [] and row["untrimmed"] is None


def test_code_that_doesnt_parse_is_skipped(tmp_path):
    assert len(look(tmp_path, bad__py="def (:")) == 1


def test_a_list_appended_to_itself_is_named(tmp_path):
    code = BASE.replace("draft: str", "draft: str\n    log: Annotated[list, operator.add]\n    seen: Annotated[list[str], add]")
    row, = look(tmp_path, code.replace('"answer": "x"}', '"answer": "x", "log": ["one"]}'))
    assert {h["node"]: h["doubles"] for h in row["handed_back"]} == {"two": ["log", "seen"], "three": ["seen"]}  # add_messages matches ids, so it's safe


def test_langgraph_really_does_that():
    import operator
    from typing import Annotated, TypedDict

    from langgraph.graph import StateGraph

    class S(TypedDict, total=False):
        log: Annotated[list, operator.add]
        done: bool

    g = StateGraph(S)
    g.add_node("finish", lambda state: {**state, "done": True})
    g.set_entry_point("finish")
    assert g.compile().invoke({"log": ["one", "two"]})["log"] == ["one", "two", "one", "two"]


def test_steps_added_in_a_loop_are_found(tmp_path):
    from stateweight.static import Source, graphs
    start = BASE[:BASE.index("def build")]
    for i, loop in enumerate(("for n in (one, two):\n    g.add_node(n.__name__, n)", "for n in [one, two]:\n    g.add_node(n)",
                              "for k, n in {'one': one, 'two': two}.items():\n    g.add_node(k, n)", "for k, n in (('one', one), ('two', two)):\n    g.add_node(k, n)")):
        (tmp_path / str(i)).mkdir()
        (tmp_path / str(i) / "app.py").write_text(f"{start}\ng = StateGraph(State)\n{loop}\ng.add_node('three', three)\n")
        found, = graphs(Source(tmp_path / str(i)))
        assert {k: v[1].name for k, v in found["nodes"].items()} == {"one": "one", "two": "two", "three": "three"}, loop


DOUBLING = '''
import operator
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph
class State(TypedDict, total=False):
    log: Annotated[list, operator.add]
    done: bool
def finish(state):
    return {**state, "done": True}
def build():
    g = StateGraph(State)
    g.add_node("finish", finish)
    g.add_edge(START, "finish")
    g.add_edge("finish", END)
    return g.compile()
'''


def test_scan_puts_lists_that_double_first_and_says_how_to_fix_them(tmp_path, capsys):
    from stateweight.__main__ import main

    (tmp_path / "app.py").write_text(DOUBLING)
    assert main(["scan", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "LISTS THAT DOUBLE THEMSELVES" in said and said.index("DOUBLE") < said.index("WORTH A LOOK")
    assert "app.py:9  log" in said and "return only the keys finish changes" in said
    (tmp_path / "app.py").write_text(DOUBLING.replace('{**state, "done": True}', '{"done": True}'))
    main(["scan", str(tmp_path)])
    assert "DOUBLE" not in capsys.readouterr().out


def test_langgraph_really_doubles_such_a_list(tmp_path):
    for code, items in ((DOUBLING, 6), (DOUBLING.replace('{**state, "done": True}', '{"done": True}'), 3)):
        space = {}
        exec(code, space)
        assert len(space["build"]().invoke({"log": ["a", "b", "c"]})["log"]) == items
