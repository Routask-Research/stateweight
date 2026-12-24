"""Prices: what the calls were billed, by the provider's own rules, against the call logs of the case studies."""
import json
import re
from pathlib import Path

import pytest
from test_recorder import S, chain
from test_viewer import viewer  # noqa: F401  (the page does the same sums)

from stateweight import money, weigh
from stateweight.__main__ import main
from stateweight.fixes import findings, lighter
from stateweight.report import summary

CASES = Path(__file__).parent.parent / "docs" / "case-studies"
STUDIES = ["tradingagents/5-rounds", "tradingagents/1-round", "gpt-researcher/3-questions"]


def load(name):
    return json.loads((CASES / f"{name}.json").read_text(encoding="utf-8"))


def logged(name):
    return [json.loads(line) for line in (CASES / f"{name}-calls.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("name", STUDIES)
def test_the_total_is_what_the_call_log_says(name, viewer):  # noqa: F811
    """At 5 rounds the page said $114 per 1,000 turns and the log $132: cached tokens were billed as plain input."""
    data, calls = load(name), logged(name)
    total = sum(c["dollars"] for c in calls)
    cost = money.ready(data)["cost"]
    assert money.dollars(cost) == pytest.approx(total, abs=1e-6 * len(calls))  # the log rounds each call to a millionth
    for row in cost["models"]:
        assert money.dollars(row) == pytest.approx(sum(c["dollars"] for c in calls if c["model"] == row["model"]), abs=1e-6 * len(calls))
    for group in ("nodes", "chats"):
        assert sum(money.dollars(r) for r in cost[group]) == pytest.approx(total, rel=.01)
    assert f"${total / 3 * 1000:,.2f} per 1,000 turns" in summary(data)
    page = viewer("return [money(C), known(), D.findings.map((f) => [f.id, cutOf(f)]), ranked(D.findings).map((f) => f.id)];", data)
    assert page[0] == pytest.approx(money.dollars(cost)) and page[1] is True
    ours = money.ranked(money.ready(data))
    assert page[3] == [f["id"] for f, _ in ours]
    assert dict(map(tuple, page[2])) == pytest.approx({f["id"]: c for f, c in ours})


def test_findings_are_ranked_by_money():
    """The two storage findings came first, though fixing them doesn't change the bill."""
    ours = money.ranked(money.ready(load(STUDIES[0])))
    assert [f["id"] for f, _ in ours] == ["cache:unread", "resent:within-a-run", "repeat:investment_debate_state", "repeat:risk_debate_state"]
    assert ours[0][1] == pytest.approx(19.57, abs=.01) and ours[2][1] == ours[3][1] == 0
    surcharge = sum(c["written"] * .25 * {"gpt-6-luna": .1, "gpt-6-sol": 2}[c["model"]] for c in logged(STUDIES[0])) / 1e6 / 3 * 1000
    assert ours[0][1] == pytest.approx(surcharge, rel=.05)
    words = summary(load(STUDIES[0]))
    assert "hardly reused: cuts $19.57 per 1,000 turns" in words and words.index("hardly reused") < words.index("[high]")


def test_reading_and_writing_the_cache_have_their_own_prices():
    row = {"in": 1_000_000, "cached": 600_000, "stored": 300_000, "out": 100_000}
    assert money.priced({"gpt-6-sol": row}) == pytest.approx(.1 * 2 + .6 * .2 + .3 * 2.5 + .1 * 10)
    assert money.priced({"mine": row}) is None  # never guessed
    mine = {"in": 4, "out": 8}
    assert money.rates("mine", mine) == {"in": 4, "read": 4, "write": 5, "out": 8}  # an unknown discount isn't assumed
    assert money.priced({"mine": row}, {"mine": {**mine, "read": 0, "write": 6}}) == pytest.approx(.1 * 4 + .3 * 6 + .1 * 8)
    assert money.rates("gpt-6-sol", {"in": 1}) == {"in": 1, "read": pytest.approx(.1), "write": 1.25, "out": 10}  # a discount moves the cache rates with it
    assert money.priced({"mine": row}, {"mine": {"in": 4}}) is None and money.priced({"mine": {**row, "out": 0}}, {"mine": {"in": 4}})


@pytest.mark.parametrize("name, listed", [("gpt-6-luna", True), ("openai/gpt-6-luna", True), ("gpt-6-luna-2026-10-01", True), ("claude-opus-5-6", True), ("claude-haiku-4-5-20251001", True),
                                          ("gpt-6-luna-mini", False), ("azure/gpt-6-luna", False), ("eu.anthropic.claude-opus-5-6", False), ("unknown", False), ("", False)])
def test_only_the_model_itself_gets_its_list_price(name, listed):
    assert bool(money.listed(name)) == listed


@pytest.mark.parametrize("typed", [None, [], "3", {"in": "3"}, {"in": float("inf")}, {"in": float("nan")}, {"in": -1}, {"in": 0}, {"in": True}])
def test_junk_is_not_a_price(typed):
    assert money.clean(typed) == {}


def test_a_new_profile_keeps_cached_tokens_by_model():
    from stateweight.prompts import Prompt

    app = weigh(chain(S, a=lambda s: {"out": s["q"]}).compile())
    app.invoke({"q": "x"})
    event = next(e for t in app.turns for e in t.events if e.node == "a")
    event.prompts += [Prompt("langchain", 4, 0, {}, {}, model="gpt-6-sol", tokens=300_000, out=10, cached=1000, stored=2000), Prompt("langchain", 4, 0, {}, {}, model="gpt-6-luna", tokens=500, out=10)]
    cost = app.profile()["cost"]
    for by in (cost["unpriced"]["by"], cost["by"], cost["nodes"][0]["unpriced"]["by"]):
        assert by == {"gpt-6-sol": {"in": 300_000, "out": 10, "cached": 1000, "stored": 2000, "longest": 300_000}, "gpt-6-luna": {"in": 500, "out": 10, "cached": 0, "stored": 0, "longest": 500}}
    assert money.beyond(cost) == ["gpt-6-sol"] and "gpt-6-sol got prompts so long" in summary(app.profile())


def test_dollars_need_every_model_priced(viewer):  # noqa: F811
    """Research manager said "4% of all model tokens". It's 31% of the dollars."""
    data = json.loads(json.dumps(load(STUDIES[0])).replace("gpt-6-sol", "house-model"))
    assert "Cost:" not in summary(data) and "cuts" not in summary(data)
    probe = """pickNode('Research Manager'); const node = $('panel').innerHTML; reset(); view('cost'); drawPanel();
      return { node, cost: $('cost').innerHTML, panel: $('panel').innerHTML, dear: dearest(), order: ranked(D.findings).map((f) => f.id) };"""
    said = viewer(probe, data)
    assert "share of the bill is <b>unknown</b>" in said["node"] and "all model tokens" not in said["node"]
    shares = re.findall(r'class="v">[^<]*<small>(.*?)</small>', said["cost"])
    assert len(shares) > 10 and set(shares) == {"share unknown"}
    assert "What you pay for" not in said["cost"] and "cuts " not in said["panel"] and said["dear"] is None
    assert "isn’t on our price list" in said["panel"] and 'value="0.1"' in said["panel"]
    assert said["order"][0].startswith("repeat")  # as before, by storage
    typed = {"stateweight-prices": json.dumps({"house-model": {"in": "2", "out": "10", "read": "0.2"}})}
    said = viewer(probe, data, stored=typed)
    assert "31% of model spending" in said["node"] and "cuts $19.57 per 1,000 turns" in said["panel"] and said["order"][0] == "cache:unread"


def test_a_price_can_be_changed_and_taken_back(viewer):  # noqa: F811
    said = viewer("""const now = () => Math.round(money(C) / C.turns * 1e5) / 100, out = [now()];
      prices['gpt-6-sol'] = { write: '4' }; out.push(now(), boxValue('gpt-6-sol', 'write')); prices['gpt-6-sol'] = { write: '' }; out.push(now(), boxValue('gpt-6-sol', 'write')); return out;""")
    assert said == [131.89, pytest.approx(131.89 + 73775 * 1.5 / 1e6 / 3 * 1000, abs=.01), "4", 131.89, "2.5"]


def test_stored_and_cut_are_two_labels(viewer):  # noqa: F811
    cards = viewer("return Object.fromEntries(D.findings.map((f) => [f.id, findingCard(f)]));")
    assert "67.2 KB stored" in cards["repeat:investment_debate_state"] and "$0 off the model bill" in cards["repeat:investment_debate_state"]
    assert "cuts $19.57 per 1,000 turns" in cards["cache:unread"] and "cuts up to $14.58" in cards["resent:within-a-run"]
    assert not any("saves " in c.split("<details>")[0] for c in cards.values())


def test_every_kind_of_finding_has_an_answer_about_the_bill():
    data = load(STUDIES[2])
    ready = money.ready({**data, "findings": findings(data)})
    assert {f["kind"] for f in ready["findings"]} >= {"cache", "resent", "calls", "resave"}
    calls = next(f for f in ready["findings"] if f["kind"] == "calls")
    node = next(n for n in ready["cost"]["nodes"] if n["node"] == "browser")
    assert money.cut(calls, ready) == pytest.approx(money.dollars(node) / node["calls"] * node["repeated"] / 3 * 1000)
    growth = {**calls, "kind": "growth"}
    assert money.bill(growth, ready) is None and money.cut({**growth, "bill": None}, ready) is None


def test_langsmiths_own_price_is_kept():
    """A call LangSmith priced isn't priced again."""
    data = load(STUDIES[0])
    cost = data["cost"]
    for row in [cost, *cost["nodes"], *cost["models"], *cost["chats"]]:
        row.update(cost=row["in"] / 1e6, unpriced={"calls": 0, "in": 0, "out": 0, "by": {}})
    ready = money.ready(data)
    assert money.dollars(ready["cost"]) == cost["in"] / 1e6
    assert money.cut(ready["findings"][2], ready) is None  # an old profile doesn't say which model those steps used


def test_a_preview_says_what_a_fix_leaves_without_touching_anything(tmp_path, capsys, monkeypatch):
    data = load(STUDIES[0])
    left = {f["id"]: f["left"] for f in money.ready(data)["findings"]}
    size = {k["name"]: k["size"] for k in data["keys"]}
    saves = {f["id"]: f["saves"] for f in data["findings"]}
    assert abs(size["risk_debate_state"] * (1 - left["repeat:risk_debate_state"]["risk_debate_state"]) - saves["repeat:risk_debate_state"]) < 20
    assert left["cache:unread"] == left["resent:within-a-run"] == {}       # they change prompts, not the state
    assert lighter({"kind": "growth"}, data) is None                       # it depends on how much you'd keep
    assert lighter({"kind": "dead", "keys": ["a", "b"], "saves": 9, "saves_what": "of state per conversation"}, data) == {"a": 0, "b": 0}

    (tmp_path / "stateweight-report").mkdir()
    (tmp_path / "stateweight-report" / "profile.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("a dry run starts nothing"))
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("a dry run starts nothing"))
    before = sorted(p.name for p in tmp_path.rglob("*"))
    assert main(["fix", "--dry-run", "--root", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "Nothing was run or edited" in said and "$132 -> $112 per 1,000 turns" in said and "257 KB -> 204 KB" in said and "don't add them up" in said
    assert sorted(p.name for p in tmp_path.rglob("*")) == before
    assert main(["fix", "nope", "--dry-run", "--root", str(tmp_path)]) == 2
