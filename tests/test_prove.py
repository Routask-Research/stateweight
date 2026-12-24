"""A proof has to catch every kind of change, and admit what it can't show."""
import subprocess
import sys
import textwrap
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest

from stateweight import fix as fixing
from stateweight.__main__ import main
from stateweight.prove import TEMPLATE, CantProve, prove

GRAPH = '''
import operator
from typing import Annotated, TypedDict
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

DOC = "Returns are accepted for thirty days with a receipt from any of our shops. " * 40

class State(TypedDict, total=False):
    messages: Annotated[list, operator.add]
    doc: str
    debug: dict
    answer: str

def load(state):
    return {"doc": DOC, "debug": {"raw": "x" * 5000}}

def answer(state):
    prompt = [("system", state["doc"]), ("user", state["messages"][-1])]
    said = GenericFakeChatModel(messages=iter(["Sure: " + state["messages"][-1]])).invoke(prompt).content
    return {"answer": said, "messages": [said]}

g = StateGraph(State)
g.add_node("load", load)
g.add_node("answer", answer)
g.add_edge(START, "load")
g.add_edge("load", "answer")
g.add_edge("answer", END)
graph = g.compile(checkpointer=InMemorySaver())
'''
MEASURE = '''
from stateweight import weigh
from bot import graph
with weigh(graph, outputs=["answer"]) as app:
    for who in ("ana", "ben"):
        for text in ("Can I return a gift?", "Thanks", "Bye"):
            app.invoke({"messages": [text]}, {"configurable": {"thread_id": who}})
    app.report("stateweight-report", root=".")
'''
NO_DEBUG = ('"doc": DOC, "debug": {"raw": "x" * 5000}', '"doc": DOC')


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "shop"
    (root / "stateweight-report").mkdir(parents=True)
    (root / "bot.py").write_text(GRAPH)
    (root / ".gitignore").write_text("stateweight-report/\n__pycache__/\n")
    (root / "stateweight-report" / "measure.py").write_text(MEASURE)
    for args in (["init", "-q", "-b", "main"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "start"],
                 ["config", "user.name", "t"], ["config", "user.email", "t@example.com"]):
        subprocess.run(["git", "-C", str(root), *args], check=True)
    return root


def change(root: Path, *edits: tuple[str, str], file="bot.py") -> None:
    text = (root / file).read_text()
    for old, new in edits:
        assert old in text
        text = text.replace(old, new)
    (root / file).write_text(text)


def verdict(root: Path) -> dict:
    return prove(root, root / "stateweight-report")


def test_a_fix_that_changes_nothing_else_is_proved(project, capsys, monkeypatch):
    change(project, NO_DEBUG)
    monkeypatch.chdir(project)
    assert main(["prove"]) == 0
    said = capsys.readouterr().out
    assert "PROVED  6 of 6 turns identical: same answers, same way through the graph, same 6 prompts to the model." in said
    assert "No longer in the state: debug." in said
    assert (project / "stateweight-report" / "index.html").exists()
    assert not subprocess.run(["git", "worktree", "list", "--porcelain"], capture_output=True, text=True).stdout.count("worktree ") > 1


@pytest.mark.parametrize("edit, says", [
    (('"Sure: "', '"Ok: "'), "`answer` and `messages` ended up different"),
    (('state["doc"])', 'state["doc"][:500])'), "the model was sent something different"),
    (('g.add_edge("load", "answer")', 'g.add_node("extra", lambda s: {})\ng.add_edge("load", "extra")\ng.add_edge("extra", "answer")'), "another way through the graph"),
    (('return {"doc": DOC', 'raise RuntimeError("boom")\n    return {"doc": DOC'), "boom"),
    (('"answer": said, ', ''), "`answer` should be returned to the caller, but is gone"),
])
def test_a_change_in_behaviour_is_caught(project, edit, says):
    change(project, edit)
    found = verdict(project)
    assert not found["proved"] and says in "; ".join(found["problems"])


def test_a_missing_script_is_explained_with_a_template(project, capsys, monkeypatch):
    monkeypatch.chdir(project)
    folder = project / "stateweight-report"
    (folder / "measure.py").unlink()
    (folder / "profile.json").write_text('{"source": {"kind": "run"}}')
    for command in ("prove", "fix"):
        assert main([command]) == 2
        said = capsys.readouterr().err
        assert f"there's no measure.py in {folder.resolve()}" in said and "Measure a graph first" not in said
        assert "with weigh(graph, outputs=" in said
    compile(TEMPLATE, "measure.py", "exec")
    (folder / "profile.json").write_text('{"source": {"kind": "langsmith"}}')
    for command in ("prove", "fix"):
        assert main([command]) == 2
        said = capsys.readouterr().err
        assert "read from LangSmith traces" in said and "nothing here to replay" in said and "with weigh(" not in said


def test_what_varies_by_itself_is_left_out_and_named(project):
    change(project, ('"debug": {"raw"', '"debug": {"at": __import__("time").time_ns(), "raw"'))
    subprocess.run(["git", "-C", str(project), "commit", "-qam", "a clock"], check=True)
    change(project, ("DOC = ", "# a comment\nDOC = "))
    found = verdict(project)
    assert found["proved"] and found["varies"] == ["debug"]


def test_a_prompt_that_varies_by_itself_cant_be_compared(project):
    change(project, ('("system", state["doc"])', '("system", state["doc"] + str(__import__("time").time_ns()))'))
    subprocess.run(["git", "-C", str(project), "commit", "-qam", "a clock"], check=True)
    with pytest.raises(CantProve, match="different prompt each time"):
        verdict(project)


def test_an_installed_copy_is_not_mistaken_for_the_version_under_test(project, tmp_path):
    other = tmp_path / "installed"
    other.mkdir()
    (other / "bot.py").write_text(GRAPH)
    (project / "stateweight-report" / "measure.py").write_text(f"import sys\nsys.path.insert(0, {str(other)!r})\n" + MEASURE)
    with pytest.raises(CantProve, match="not from the version being tested"):
        verdict(project)


class Provider(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        Provider.calls += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        body = f'{{"choices": [{{"message": {{"content": "reply {Provider.calls}"}}}}], "usage": {{"prompt_tokens": 777}}}}'.encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def provider():
    server = HTTPServer(("127.0.0.1", 0), Provider)
    Provider.calls = 0
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    server.shutdown()


HTTP = ('GenericFakeChatModel(messages=iter(["Sure: " + state["messages"][-1]])).invoke(prompt).content',
        '__import__("httpx").post(URL, json={"messages": [{"role": r, "content": c} for r, c in prompt]}).json()["choices"][0]["message"]["content"]')


def test_a_real_model_is_asked_once_and_replayed_after(project, provider):
    """The provider answers differently every time, so only a replay can make two runs match."""
    change(project, HTTP, ("DOC = ", f"URL = {provider!r}\nDOC = "))
    subprocess.run(["git", "-C", str(project), "commit", "-qam", "a real model"], check=True)
    change(project, NO_DEBUG)
    found = verdict(project)
    assert found["proved"] and found["prompts"] == 6 and Provider.calls == 6
    assert found["after"]["prompts"]["counted"] and found["after"]["prompts"]["per_turn"] == 777


def test_a_replay_never_sends_a_request(project, provider):
    change(project, HTTP, ("DOC = ", f"URL = {provider!r}\nDOC = "))
    subprocess.run(["git", "-C", str(project), "commit", "-qam", "a real model"], check=True)
    change(project, ('state["doc"])', '"Be brief. " + state["doc"])'))
    found = verdict(project)
    assert not found["proved"] and Provider.calls == 6
    assert any("never made this request" in p for p in found["problems"])


def test_a_replay_cannot_reach_the_network(project):
    change(project, ("def load(state):\n", "def load(state):\n    import socket; socket.create_connection(('example.com', 80), 2)\n"))
    found = verdict(project)
    assert not found["proved"] and "can't reach the network (example.com)" in "; ".join(found["problems"])


# --------------------------------------------------------------------------
# fix, with a stand-in for Claude Code
# --------------------------------------------------------------------------
@pytest.fixture
def claude(monkeypatch):
    """Each edit in the list is what "Claude" does on one attempt."""
    edits, asked = [], []

    def edit(binary, tree, prompt, session, model):
        asked.append(prompt)
        step = edits.pop(0)
        if step:
            change(tree, step)
        return "Removed it." if step else "The caller needs it.", "0" * 36

    monkeypatch.setattr(fixing, "edit", edit)
    edit.edits, edit.asked = edits, asked
    return edit


def run_fix(root, *ids, **kw):
    return fixing.fix(root, root / "stateweight-report", list(ids), claude="claude", say=lambda t: None, **kw)


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout


def test_fix_commits_a_proved_edit_on_its_own_branch(project, claude):
    claude.edits[:] = [NO_DEBUG]
    found = run_fix(project, "dead:debug")
    assert found["proved"] and found["branch"] == "stateweight/fix-1" and len(found["fixes"]) == 1
    assert "6 identical" in git(project, "log", "-1", "--format=%B", "stateweight/fix-1")
    assert git(project, "diff", "--stat", "HEAD...stateweight/fix-1").count("bot.py") == 1
    assert git(project, "status", "--porcelain") == "" and '"debug"' in (project / "bot.py").read_text()
    assert found["after"]["state"]["size"] < found["before"]["state"]["size"]


def test_fix_undoes_an_edit_that_changes_answers_and_tries_again(project, claude):
    claude.edits[:] = [('"doc": DOC, "debug": {"raw": "x" * 5000}', '"doc": DOC[:900]'), NO_DEBUG]
    found = run_fix(project, "dead:debug")
    assert len(found["fixes"]) == 1 and "the model was sent something different" in claude.asked[1]


def test_fix_keeps_nothing_it_cant_prove(project, claude):
    claude.edits[:] = [('"Sure: "', '"Ok: "')] * 2
    found = run_fix(project, "dead:debug")
    assert not found["fixes"] and found["branch"] is None and git(project, "branch", "--list", "stateweight/*") == ""


def test_fix_takes_no_for_an_answer(project, claude):
    claude.edits[:] = [None]
    found = run_fix(project, "dead:debug")
    assert not found["fixes"] and "The caller needs it." in found["failed"][0]["why"]


def test_an_edit_that_doesnt_help_is_not_a_fix(project, claude):
    claude.edits[:] = [("DOC = ", "# tidy\nDOC = ")] * 2
    found = run_fix(project, "dead:debug")
    assert not found["fixes"] and "the problem is still there" in found["failed"][0]["why"]


def test_fix_runs_the_projects_own_tests(project, claude):
    (project / "tests").mkdir()
    (project / "tests" / "check.py").write_text("import sys; sys.path.insert(0, '.')\nimport bot\nassert 'debug' in bot.load({})\n")
    git(project, "add", ".")
    git(project, "commit", "-qm", "a test that wants debug")
    claude.edits[:] = [NO_DEBUG, NO_DEBUG]
    found = run_fix(project, "dead:debug", tests=f'"{sys.executable}" tests/check.py')
    assert not found["fixes"] and "tests fail" in found["failed"][0]["why"]


def test_fix_wants_a_clean_tree_and_a_fixable_finding(project, claude):
    with pytest.raises(CantProve, match="there's no dead:nope here"):
        run_fix(project, "dead:nope")
    with pytest.raises(CantProve, match="changes what the model sees"):
        run_fix(project, "prompt:doc")
    change(project, NO_DEBUG)
    with pytest.raises(CantProve, match="commit or stash"):
        run_fix(project, "dead:debug")


REPEATS = '''
import operator
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph

def says(topic, n):
    return " ".join(f"{topic}{n}w{i}" for i in range(250))

class State(TypedDict, total=False):
    topic: str
    debate: dict
    answer: str

def talk(who):
    def step(state):
        d = state.get("debate") or {"all": "", "bull": "", "bear": ""}
        said = says(state["topic"], d["all"].count("|")) + "|"
        return {"debate": {**d, "all": d["all"] + said, who: d[who] + said}}
    return step

def judge(state):
    return {"answer": state["debate"]["all"][-40:]}

g = StateGraph(State)
for name, step in (("bull", talk("bull")), ("bear", talk("bear")), ("judge", judge)):
    g.add_node(name, step)
g.add_edge(START, "bull")
g.add_edge("bull", "bear")
g.add_edge("bear", "judge")
g.add_edge("judge", END)
graph = g.compile()
'''
ONE_LIST = (REPEATS[REPEATS.index("    debate: dict"):REPEATS.index("g = StateGraph")], '''    turns: Annotated[list, operator.add]
    answer: str

def talk(who):
    return lambda state: {"turns": [{"by": who, "text": says(state["topic"], len(state.get("turns") or [])) + "|"}]}

def judge(state):
    return {"answer": "".join(t["text"] for t in state["turns"])[-40:]}

''')


@pytest.fixture
def debate(project):
    """A graph whose only problem is a key that holds its text twice."""
    (project / "bot.py").write_text(REPEATS)
    (project / "stateweight-report" / "measure.py").write_text('''
from stateweight import weigh
from bot import graph
with weigh(graph, outputs=["answer"]) as app:
    for topic in ("tea", "rail", "wool"):
        app.invoke({"topic": topic})
    app.report("stateweight-report", root=".")
''')
    git(project, "commit", "-qam", "a debate")
    return project


def test_fix_takes_on_repeated_text(debate, claude, capsys, monkeypatch):
    claude.edits[:] = [ONE_LIST]
    monkeypatch.chdir(debate)
    monkeypatch.setattr(fixing.shutil, "which", lambda name: "claude")
    assert main(["fix"]) == 0
    said = capsys.readouterr().out
    assert "[repeat:debate]" in said and "Kept: 3 of 3 turns identical" in said and "needs fixing" not in said
    assert "repeated inside a key" in said and "holds the same text more than once" in claude.asked[0]
    assert "don't reshape `debate` in place" in claude.asked[0]  # or a good edit is undone: keys are compared by name
    assert "No longer in the state: debate." in said and "New in the state: turns." in said


def test_fix_says_what_it_skipped_and_why(project, claude, capsys, monkeypatch):
    """The only finding is one that fix can't prove. It must be named, not denied."""
    (project / "bot.py").write_text('''
import operator
from typing import Annotated, TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

class State(TypedDict, total=False):
    log: Annotated[list, operator.add]
    answer: str

g = StateGraph(State)
g.add_node("say", lambda state: {"log": ["y" * 100], "answer": str(len(state["log"]))})
g.add_edge(START, "say")
g.add_edge("say", END)
graph = g.compile(checkpointer=InMemorySaver())
''')
    (project / "stateweight-report" / "measure.py").write_text(MEASURE.replace("messages", "log").replace('"Bye"', '"Bye", "Really", "Go"'))
    git(project, "commit", "-qam", "a log")
    monkeypatch.chdir(project)
    monkeypatch.setattr(fixing.shutil, "which", lambda name: "claude")
    assert main(["fix"]) == 0
    said = capsys.readouterr().out
    assert "Skipped, still open:\n  [growth:log] log grows every turn\n    trimming it changes what the graph remembers" in said
    assert "Nothing was changed." in said and "needs fixing" not in said and not claude.asked


def test_fix_has_nothing_to_do_only_when_nothing_is_open(debate, claude, capsys, monkeypatch):
    change(debate, ONE_LIST)
    git(debate, "commit", "-qam", "one list")
    monkeypatch.chdir(debate)
    monkeypatch.setattr(fixing.shutil, "which", lambda name: "claude")
    assert main(["fix"]) == 0
    said = capsys.readouterr().out
    assert "There's nothing here that needs fixing." in said and "Skipped" not in said


def test_every_kind_of_finding_has_a_reason():
    small = {"id": "repeat:x", "kind": "repeat"}
    assert "stateweight fix repeat:x" in fixing.why_not(small)
    assert "time" in fixing.why_not({"id": "again:x", "kind": "again"}) and "model sees" not in fixing.why_not({"id": "growth:x", "kind": "growth"})


def test_the_editor_gets_no_shell(monkeypatch, tmp_path):
    seen = {}

    def run(args, **kw):
        seen["args"] = args
        return subprocess.CompletedProcess(args, 0, '{"result": "done", "session_id": "x"}', "")

    monkeypatch.setattr(fixing.subprocess, "run", run)
    assert fixing.edit("claude", tmp_path, "fix it", None, None) == ("done", "x")
    assert seen["args"][seen["args"].index("--tools") + 1] == "Read,Grep,Glob,Edit,Write"
    assert textwrap.dedent("fix it") not in seen["args"]  # the prompt goes through stdin
