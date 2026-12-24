"""Findings must be right, and must never call a key unused when it might be used."""
import json
import os
from pathlib import Path
from typing import TypedDict

import bookshop
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from test_recorder import BIG, S, chain, key

from stateweight import weigh
from stateweight.__main__ import main
from stateweight.check import problems, size_of
from stateweight.report import html, with_notes, write
from stateweight.scan import scan

EXAMPLES = Path(bookshop.__file__).parent


@pytest.fixture(scope="module")
def profile():
    with weigh(bookshop.build(), outputs=["answer", "handled"]) as app:
        bookshop.run(app)
        return app.profile(root=EXAMPLES)


def test_the_bookshop_findings(profile):
    ids = [f["id"] for f in profile["findings"]]
    assert ids[:5] == ["resave:wrap_up", "resave:load_shop", "duplicate:handbook", "duplicate:catalog", "dead:search_debug"]
    status = {k["name"]: k["status"] for k in profile["keys"]}
    assert status["search_debug"] == "dead" and status["customer"] == "read" and status["answer"] == "output"
    assert not key(profile, "customer")["shared"]
    assert .8 < profile["state"]["waste_share"] < .9


def test_unread_is_not_called_dead_without_reading_the_code():
    with weigh(chain(S, load=lambda s: {"kb": BIG})) as app:
        app.invoke({"q": "a"})
        p = app.profile()
    assert key(p, "kb")["status"] == "idle" and p["state"]["waste"] == 0


def test_a_reader_on_another_path_keeps_a_key_alive(tmp_path):
    (tmp_path / "other.py").write_text("def rare(state):\n    return state.get('kb')\n")
    with weigh(chain(S, load=lambda s: {"kb": BIG})) as app:
        app.invoke({"q": "a"})
        alive, _ = app.profile(root=tmp_path), (tmp_path / "other.py").write_text("x = 1\n")
        dead = app.profile(root=tmp_path)
    assert key(alive, "kb")["status"] == "idle" and key(alive, "kb")["in_code"] == [{"file": "other.py", "line": 2}]
    assert key(dead, "kb")["status"] == "dead"


def test_a_reader_only_in_tests_does_not_count(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("assert result['kb']\n")
    assert "kb" not in scan(tmp_path)["reads"]


def test_one_conversation_is_never_a_duplicate():
    with weigh(chain(S, load=lambda s: {"kb": BIG}, use=lambda s: {"out": s["kb"][:1]})) as app:
        app.invoke({"q": "a"})
        assert app.profile()["findings"] == []


def test_growth_is_found():
    app = weigh(chain(S, say=lambda s: {"log": ["y" * 100], "out": str(len(s["log"]))}).compile(checkpointer=InMemorySaver()))
    for _ in range(6):
        app.invoke({"log": ["z" * 100]}, {"configurable": {"thread_id": "1"}})
    p = app.profile()
    assert "growth:log" in [f["id"] for f in p["findings"]] and len(key(p, "log")["growth"]) == 6


def test_budgets(profile):
    assert problems(profile, state="100KB", waste="90%") == []
    assert len(problems(profile, state="10KB", waste=.1, keys={"handbook": "4KB"})) == 3
    assert size_of("1.5kb") == 1536 and size_of(10) == 10
    with pytest.raises(ValueError):
        size_of("big")


def test_notes_are_merged_and_checked(profile):
    data, wrong = with_notes(profile, {
        "project": {"summary": "Helps readers"}, "keys": {"handbook": {"summary": "Policies"}, "nope": {}},
        "findings": {"dead:search_debug": {"note": "Left from debugging", "severity": "none"}},
        "hypotheticals": [{"question": "What if?", "answer": "Then.", "keys": ["catalog"]}, {"question": "?"}]})
    assert len(wrong) == 2 and data["project"]["summary"] == "Helps readers"
    finding = next(f for f in data["findings"] if f["id"] == "dead:search_debug")
    assert finding["note"] and finding["severity"] == "medium"
    assert data["hypotheticals"][-1]["source"] == "agent" and "note" not in profile["project"]


def test_the_page_cannot_be_broken_by_names(profile):
    data = json.loads(json.dumps(profile))
    data["project"]["name"] = "</script><script>alert(1)</script>"
    page = html(data)
    assert "alert(1)" in page and "<script>alert(1)" not in page
    assert "http://" not in page.replace("http://www.w3.org", "") or "src=\"http" not in page


def test_second_run_is_compared_with_the_first(profile, tmp_path, capsys):
    write(profile, tmp_path / "r")
    better = json.loads(json.dumps(profile))
    better["state"].update(size=4000, waste=0, waste_share=0)
    write(better, tmp_path / "r")
    assert '"before":{"size":' in (tmp_path / "r" / "index.html").read_text(encoding="utf-8")
    assert main(["compare", str(tmp_path / "r")]) == 0 and "85% -> 0%" in capsys.readouterr().out


def test_command_line(profile, tmp_path, capsys):
    folder = str(tmp_path / "r")
    write(profile, folder)
    assert main(["show", folder]) == 0 and main(["build", folder]) == 0
    assert main(["check", folder, "--state", "100KB"]) == 0
    assert main(["check", folder, "--waste", "10%", "--key", "handbook=1KB"]) == 1
    assert main(["show", str(tmp_path / "missing")]) == 2
    assert main(["scan", str(EXAMPLES)]) == 0 and "bookshop.py" in capsys.readouterr().out


def test_a_budget_for_a_key_that_isnt_there_fails(profile, tmp_path, capsys):
    folder = str(tmp_path / "r")
    write(profile, folder)
    assert main(["check", folder, "--key", "typo=1KB"]) == 2
    said = capsys.readouterr()
    assert "--key typo=1KB: there's no key 'typo' in this measurement. It has " in said.err and "handbook" in said.err and "within" not in said.out
    for text in ("typo", "handbook=", "=1KB"):
        assert main(["check", folder, "--key", text]) == 2
        assert f"--key {text} needs a name and a size, like --key " in capsys.readouterr().err
    assert main(["check", folder, "--key", "handbook=100KB"]) == 0


def test_the_example_says_where_the_map_is(tmp_path):
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": str(EXAMPLES.parent / "src"), "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run([sys.executable, str(EXAMPLES / "bookshop.py")], cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    assert f"Map: {(tmp_path / 'stateweight-report' / 'index.html').resolve()}" in done.stdout and "stateweight open" in done.stdout


def test_the_maps_script_parses(tmp_path):
    """A stray quote in the page leaves an empty map, and nothing else here would notice."""
    import re
    import shutil
    import subprocess
    from importlib import resources

    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    page = resources.files("stateweight").joinpath("assets/viewer.html").read_text(encoding="utf-8")
    code = max(re.findall(r"<script>(.*?)</script>", page, re.S), key=len)
    (tmp_path / "map.js").write_text(code, encoding="utf-8")
    done = subprocess.run([node, "--check", str(tmp_path / "map.js")], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr


def test_empty_at_the_end_is_not_the_same_value_everywhere():
    """Seen on a real bot: a list each conversation fills with its own data, then clears."""
    def work(state):
        return {"mine": [] if state["text"] == "done" else [state["text"]] * 200, "menu": "" if state["text"] == "done" else "the same menu " * 50}

    class T(TypedDict):
        text: str
        mine: list
        menu: str

    with weigh(chain(T, work=work).compile(checkpointer=InMemorySaver())) as app:
        for who in ("ana", "ben"):
            for text in (f"hello {who}", "done"):
                app.invoke({"text": text}, {"configurable": {"thread_id": who}})
        p = app.profile()
    mine, menu = key(p, "mine"), key(p, "menu")
    assert mine["size"] > 200 and not mine["shared"] and mine["waste"] == 0 and mine["same_in"] == 1
    assert menu["shared"] and menu["same_in"] == 2 and menu["copy"] > menu["size"]  # it was a copy, half of the time
    assert menu["waste"] == pytest.approx(menu["copy"] / 2, abs=2)


def test_a_list_that_is_capped_is_not_said_to_grow(tmp_path):
    keep = lambda s: {"log": (s["log"] + ["y" * 100])[-4:]}  # noqa: E731

    class Plain(TypedDict, total=False):
        log: list

    app = weigh(chain(Plain, say=keep).compile(checkpointer=InMemorySaver()))
    for thread, turns in (("short", 3), ("long", 12)):
        for i in range(turns):
            app.invoke({} if i else {"log": []}, {"configurable": {"thread_id": thread}})
    assert key(app.profile(), "log")["growth"] == []


def test_two_keys_with_the_same_text_are_found():
    words = " ".join(f"word{i}" for i in range(500))
    other = " ".join(f"thing{i}" for i in range(500))

    class Two(TypedDict, total=False):
        page: str
        parts: dict
        else_: str
        out: str

    app = weigh(chain(Two, load=lambda s: {"page": words, "parts": {"title": "Shop", "body": words}, "else_": other},
                      use=lambda s: {"out": s["page"][:1] + s["parts"]["body"][:1] + s["else_"][:1]}).compile())
    for i in range(3):
        app.invoke({}, {"configurable": {"thread_id": str(i)}})
    p = app.profile()
    assert [{o["small"], o["large"]} for o in p["overlaps"]] == [{"page", "parts"}]
    assert "word7" not in json.dumps(p) and any(f["kind"] == "overlap" for f in p["findings"])


def test_a_lookup_that_repeats_what_is_known(profile):
    from stateweight.fixes import findings

    data = json.loads(json.dumps(profile))
    node = data["nodes"][0]
    node["again"] = {"times": 9, "seconds": .9}
    found = [f for f in findings(data) if f["kind"] == "again"]
    assert [f["nodes"] for f in found] == [[node["id"]]] and "0.9 s" in found[0]["detail"]
    node["again"] = {"times": 9, "seconds": .01}
    assert not [f for f in findings(data) if f["kind"] == "again"]


def test_a_cache_nobody_reads(profile):
    from stateweight.fixes import findings
    from stateweight.prompts import cache_use

    data = json.loads(json.dumps(profile))
    row = {"node": data["nodes"][0]["id"], "runs": 9, "calls": 9, "repeated": 0, "in": 20000, "out": 90, "cached": 0, "stored": 18000, "seconds": 0}
    data["cost"] = {"in": 20000, "out": 90, "cached": 0, "stored": 18000, "nodes": [row]}
    assert "18,000" in next(f for f in findings(data) if f["kind"] == "cache")["detail"]
    row["cached"] = 9000  # reused often enough to pay for itself
    assert not [f for f in findings(data) if f["kind"] == "cache"]
    assert cache_use({"raw": {"priority_cache_read": 3, "cache_creation": 4}}) == (3, 4) and cache_use({"audio": 1}) == (None, None)


def test_a_key_that_repeats_itself_is_found():
    class Debate(TypedDict, total=False):
        debate: dict
        notes: str
        out: str

    says = [" ".join(f"w{i}x{j}" for j in range(300)) for i in range(4)]

    def talk(s):
        d = s.get("debate") or {"all": "", "mine": "", "last": ""}
        said = says[len(d["all"]) // len(says[0])]
        return {"debate": {"all": d["all"] + "\n" + said, "mine": d["mine"] + "\n" + said, "last": said}, "notes": " ".join(f"n{j}" for j in range(900))}

    app = weigh(chain(Debate, a=talk, b=talk, c=talk, end=lambda s: {"out": s["debate"]["last"][:1] + s["notes"][:1]}).compile())
    app.invoke({})
    p = app.profile()
    assert key(p, "debate")["repeats"] > .5 and key(p, "notes")["repeats"] == 0
    assert [f["keys"] for f in p["findings"] if f["kind"] == "repeat"] == [["debate"]]


def test_text_sent_again_within_a_run_is_found():
    from stateweight import prompt

    class Team(TypedDict, total=False):
        report: str
        said: str

    def member(s):
        prompt(f"You are {len(s.get('said', ''))}. {s['report']}")
        return {"said": s.get("said", "") + "x"}

    app = weigh(chain(Team, a=member, b=member, c=member, d=member).compile())
    for i in range(2):  # another report each run, so it isn't "always the same"
        app.invoke({"report": " ".join(f"r{i}x{j}" for j in range(900))})
    p = app.profile()
    found = next(f for f in p["findings"] if f["kind"] == "resent")
    assert found["keys"] == ["report"] and "4 times each" in found["detail"]


def test_text_the_provider_already_caches_is_not_reported():
    from stateweight import fixes

    sent = {"per_turn": 10_000, "keys": [{"name": "report", "resent": 6000, "most": 5, "same": False, "nodes": ["a"]}],
            "sites": [{"node": "a", "tokens": 1500, "keys": [{"name": "report", "tokens": 1200}]}, {"node": "b", "tokens": 3000, "keys": []}]}
    data = {"prompts": sent, "keys": [], "nodes": [], "runs": {"turns": 2}, "saver": {"name": None}, "state": {"size": 1}}
    read = lambda a, b: {**data, "cost": {"turns": 2, "nodes": [{"node": "a", "cached": a}, {"node": "b", "cached": b}]}}  # noqa: E731
    assert fixes._resent(read(0, 0)) and not fixes._resent(read(9000, 0))
    assert fixes._resent(read(0, 9000))  # another step's cache says nothing about this text


def test_a_finished_report_is_not_called_a_copy_of_its_parts():
    class Report(TypedDict, total=False):
        parts: str
        report: str

    text = " ".join(f"w{j}" for j in range(900))
    app = weigh(chain(Report, a=lambda s: {"parts": text}, b=lambda s: {"report": "Intro. " + s["parts"]}).compile(), outputs=["report"])
    app.invoke({})
    assert not [f for f in app.profile()["findings"] if f["kind"] == "overlap"]


def test_text_sent_whole_counts_as_the_same_even_when_another_key_quotes_it():
    from stateweight.prompts import attribute

    report = " ".join(f"r{j}" for j in range(400))
    quote = "he said " + " ".join(f"r{j}" for j in range(100, 160)) + " and " + " ".join(f"q{j}" for j in range(900))
    alone = attribute(f"Role one. {report}", {"report": report})
    quoted = attribute(f"Role two. {report} History: {quote}", {"report": report, "history": quote})
    assert alone["report"][1] == quoted["report"][1]
    assert attribute(f"Role one. {report} more", {"report": report + " more words here now"})["report"][1] != alone["report"][1]


def test_tokens_without_a_price_are_kept_by_model():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    class Two(TypedDict, total=False):
        q: str

    def ask(model):
        reply = AIMessage("ok", usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}, response_metadata={"model_name": model})
        llm = GenericFakeChatModel(messages=iter([reply]))
        return lambda s: llm.invoke("hello there") and {"q": "x"}

    app = weigh(chain(Two, a=ask("small"), b=ask("large")).compile())
    app.invoke({})
    by = app.profile()["cost"]["unpriced"]["by"]
    assert sum(m["in"] for m in by.values()) == app.profile()["cost"]["unpriced"]["in"] and set(by) == {"small", "large"}


def test_a_step_that_works_through_a_list_is_not_told_to_merge_its_calls():
    from stateweight import prompt

    class Job(TypedDict, total=False):
        out: str

    def asks(times):
        def step(s):
            for i in range(times):
                prompt(f"question {i}")
            return {"out": "x"}
        return step

    app = weigh(chain(Job, two=asks(2), nine=asks(9)).compile())
    for _ in range(4):
        app.invoke({})
    assert [f["nodes"] for f in app.profile()["findings"] if f["kind"] == "calls"] == [["two"]]


ROUNDS = Path(__file__).parent.parent / "docs" / "case-studies" / "tradingagents" / "5-rounds.json"


def test_repeated_text_is_waste_everywhere(tmp_path, capsys):
    """The map said 47% while check, show and compare said 0%. This profile was saved with the old waste_share of 0."""
    data = json.loads(ROUNDS.read_text(encoding="utf-8"))
    assert data["state"]["waste_share"] == 0
    (tmp_path / "profile.json").write_text(json.dumps(data), encoding="utf-8")
    both = "0 B unread or copied, 120 KB repeated inside a key"
    assert main(["check", str(tmp_path), "--waste", "10%"]) == 1
    assert f"over budget: 47% of the state is wasted: {both} (budget 10%)" in capsys.readouterr().out
    assert main(["check", str(tmp_path), "--waste", "50%"]) == 0
    said = capsys.readouterr().out
    assert "within budget" in said and both in said
    assert main(["show", str(tmp_path)]) == 0 and f"47% wasted ({both})" in capsys.readouterr().out
    lean = json.loads(json.dumps(data))
    lean["state"].update(size=139925, repeated=0)
    (tmp_path / "previous.json").write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "profile.json").write_text(json.dumps(lean), encoding="utf-8")
    assert main(["compare", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "47% -> 0%" in said and "unread or copied       0 B -> 0 B" in said and "repeated inside a key  120 KB -> 0 B" in said

    from stateweight.prove import weights

    assert "Waste  47% -> 0%" in weights(data, lean) and "repeated inside a key  120 KB -> 0 B" in weights(data, lean)


def test_a_measurement_counts_repeated_text_once():
    class Debate(TypedDict, total=False):
        debate: dict
        out: str

    says = [" ".join(f"w{i}x{j}" for j in range(300)) for i in range(4)]

    def talk(s):
        d = s.get("debate") or {"all": "", "mine": ""}
        said = says[len(d["all"]) // len(says[0])]
        return {"debate": {"all": d["all"] + "\n" + said, "mine": d["mine"] + "\n" + said}}

    app = weigh(chain(Debate, a=talk, b=talk, c=talk, end=lambda s: {"out": s["debate"]["all"][:1]}).compile())
    app.invoke({})
    state = app.profile()["state"]
    assert state["waste"] == 0 and state["waste_share"] == pytest.approx(state["repeated"] / state["size"], abs=.001) and state["waste_share"] > .4
    with pytest.raises(AssertionError, match="repeated inside a key"):
        app.assert_under(waste=.1)
    app.invoke({})  # a second conversation holds the same debate: all of it is a copy now, so its repeats aren't extra
    state = app.profile()["state"]
    assert state["waste"] > 0 and state["repeated"] == 0 and state["waste_share"] <= 1


def test_a_budget_for_a_key_that_is_not_there_fails():
    class Mine(TypedDict, total=False):
        q: str
        rare: str

    app = weigh(chain(Mine, a=lambda s: {"q": s["q"] + "!"}).compile())
    app.invoke({"q": "x"})
    app.assert_under(q="1KB", rare="1KB")  # declared, but these runs never filled it
    with pytest.raises(AssertionError, match="there's no key 'typo' in this measurement. It has q"):
        app.assert_under(typo="1KB")


def test_prove_is_only_suggested_where_it_can_run(profile):
    from stateweight.fixes import findings

    data = json.loads(json.dumps(profile))
    assert all("stateweight prove" in f["prompt"] for f in findings(data))
    data["source"] = {"kind": "langsmith", "code": True}
    assert not [f for f in findings(data) if "stateweight prove" in f["prompt"]]
