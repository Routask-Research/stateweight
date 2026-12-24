"""Replaying recorded prompts against each provider's cache rules, without calling a model."""
import json
from pathlib import Path

import bookshop
import pytest

from stateweight import weigh
from stateweight.__main__ import main
from stateweight.caching import CACHED, describe, outline, rules, shape, simulate
from stateweight.money import dollars, ready
from stateweight.prompts import from_http
from stateweight.report import html
from stateweight.server import slim

CASES = Path(__file__).parent.parent / "docs" / "case-studies"
RULES = "\n".join(f"Rule {i}: staff check the receipt, note the date and offer option {i}." for i in range(120))  # about 2,000 tokens
LUNA, OPUS, OLD = "gpt-5.6-luna", "claude-opus-5-6", "gpt-4.1"


def said(*prompts, model=LUNA, at=None):
    """A profile whose calls sent these prompts, each a list of messages."""
    calls = []
    for i, sent in enumerate(prompts):
        parts = outline(sent)
        calls.append({"node": "answer", "turn": i, "model": model, "in": sum(n for p in parts for _, n in p["pieces"]) // 4, "out": 10, "cached": None,
                      "stored": None, "counted": True, "at": at[i] if at else None, "seconds": 0, "parts": parts})
    return {"runs": {"turns": len(prompts)}, "replay": shape(calls)}


def used(data, name="sent", **how):
    row = simulate(data, **how)["scenarios"][name]
    return row["read"], row["written"]


def test_openai_saves_up_to_the_end_of_the_message_so_one_long_message_is_never_read_back():
    one = said(*([("user", f"{RULES}\nQuestion {i}: {'why? ' * 20}")] for i in range(3)))
    read, written = used(one)
    assert read == 0 and written == simulate(one)["tokens"]
    two = said(*([("user", RULES), ("user", f"Question {i}: {'why? ' * 20}")] for i in range(3)))
    read, written = used(two)  # the lookup also finds where an earlier message ended, but nothing was saved there
    assert read == 0
    chat = said([("user", RULES)], [("user", RULES), ("ai", "Sure."), ("user", "And if it's damaged? " * 9)])
    read, written = used(chat)
    assert abs(read - len(RULES) / 4) < 3 and abs(written - len(RULES) / 4) < 60


def test_shared_text_first_is_written_once_and_read_after_that():
    data = said(*([("user", f"Question {i}: {'why? ' * 20}\n{RULES}")] for i in range(4)))
    read, written = used(data, "first")
    assert abs(written - len(RULES) / 4) < 60 and abs(read - 3 * len(RULES) / 4) < 180
    found = simulate(data)["scenarios"]
    assert found["first"]["dollars"] < found["off"]["dollars"] < found["sent"]["dollars"]


def test_a_growing_history_is_read_back_as_it_grows():
    lines = [f"Speaker {i} says: " + " ".join(f"point {i}.{j} is worth making again and again." for j in range(40)) for i in range(8)]
    data = said(*([("user", f"You are speaker {n}, so answer as speaker {n}.\n{RULES}\n" + "\n".join(lines[:n]))] for n in range(1, 9)))
    read, written = used(data, "first")
    assert read > .7 * simulate(data)["tokens"] and read + written <= simulate(data)["tokens"]


def test_anthropic_stores_only_what_is_marked():
    plain = [[("system", RULES), ("user", f"Question {i}")] for i in range(3)]
    assert used(said(*plain, model=OPUS)) == (0, 0)
    marked = [[{"role": "system", "content": [{"type": "text", "text": RULES, "cache_control": {"type": "ephemeral"}}]}, ("user", f"Question {i}")] for i in range(3)]
    read, written = used(said(*marked, model=OPUS))
    assert abs(written - len(RULES) / 4) < 3 and abs(read - len(RULES) / 2) < 6
    assert outline([*plain[0], CACHED])[-1]["mark"] and not outline(plain[0])[-1]["mark"]  # cache_control on the request itself


def test_what_is_stored_runs_out():
    marked = [[{"role": "system", "content": [{"type": "text", "text": RULES, "cache_control": {"type": "ephemeral"}}]}, ("user", f"Question {i}")] for i in range(3)]
    assert used(said(*marked, model=OPUS, at=[0, 200, 400]))[0] > 0       # each read keeps it for another five minutes
    assert used(said(*marked, model=OPUS, at=[0, 400, 800]))[0] == 0
    assert used(said(*marked, model=OPUS, at=[0, 1, 2]), apart=True)[0] == 0


def test_a_call_cant_read_what_is_still_being_written():
    data = said(*([("user", RULES)] for _ in range(2)), at=[0, 1])
    assert used(data)[0] > 0
    for c in data["replay"]["calls"]:
        c["seconds"] = 5
    assert used(data)[0] == 0


def test_older_openai_models_store_for_free_and_read_in_steps():
    data = said(*([("user", f"{RULES}\nQuestion {i}: {'why? ' * 20}")] for i in range(2)), model=OLD)
    read, written = used(data)
    assert written == 0 and read % 128 == 0 and len(RULES) / 4 - 128 <= read <= len(RULES) / 4
    assert used(data, "off") == (read, written)  # nothing to turn off


def test_short_prompts_are_not_cached():
    assert used(said(*([("user", RULES[:3000])] for _ in range(3)))) == (0, 0)
    assert [rules(m)["least"] for m in (LUNA, OPUS, "claude-sonnet-5", "claude-sonnet-4-5-20250929", "claude-opus-4-7", "claude-haiku-4-5")] == [1024, 512, 1024, 1024, 2048, 4096]


def test_a_model_without_known_rules_is_left_alone_and_named():
    data = said(*([("user", RULES)] for _ in range(2)), model="gemini-9")
    assert rules("gemini-9") is None and used(data) == used(data, "first") == (0, 0)
    words = describe(simulate(data))
    assert "No cache rules known for gemini-9" in words and "no price" in words
    assert simulate(data, model=LUNA)["scenarios"]["sent"]["dollars"]


@pytest.mark.parametrize("file, billed, off, first", [("tradingagents/5-rounds", 131.89, 114.46, 93.97), ("tradingagents/1-round", 41.78, 38.77, 35.55),
                                                      ("gpt-researcher/3-questions", 344.62, 314.59, 290.0)])
def test_the_case_studies_before_and_after(file, billed, off, first):
    data = json.loads((CASES / f"{file}.json").read_text(encoding="utf-8"))
    found = simulate(data)["scenarios"]
    assert [round(found[k]["dollars"], 2) for k in ("billed", "off", "first")] == [billed, off, first]
    assert abs(dollars(ready(data)["cost"]) / data["runs"]["turns"] * 1000 - billed) < .01      # the Cost page's own total
    assert abs(found["sent"]["dollars"] / found["billed"]["dollars"] - 1) < .04                 # the rules, against what OpenAI charged


def test_a_recording_keeps_lengths_and_repeats_but_no_text():
    with weigh(bookshop.build()) as app:
        for who in ("ana", "ben"):
            app.invoke({"messages": [{"role": "user", "content": "Where is my order?"}], "shop_id": "shop", "customer": bookshop.customer(who)}, {"configurable": {"thread_id": who}})
        data, again = app.profile(), app.profile()
    calls = data["replay"]["calls"]
    assert data["replay"] == again["replay"] and len(calls) == data["prompts"]["calls"]
    assert sum(c["in"] for c in calls) == data["cost"]["in"]
    text = json.dumps([[p for c in calls for p in c["parts"]], data["replay"]["sizes"]])
    assert "receipt" not in text and "order" not in text
    shared = [set(c["parts"][0][1:]) for c in calls if c["node"] == "answer"]
    assert len(set.intersection(*shared)) >= 1                                                  # the handbook, in both conversations
    assert '"replay"' not in html(data) and "replay" not in slim(data)


def test_marks_are_read_from_the_request_itself():
    body = {"model": OPUS, "system": [{"type": "text", "text": RULES, "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": "Hi"}]}
    parts = outline(from_http("/v1/messages", json.dumps(body).encode())[2])
    assert [(p["role"], p["mark"]) for p in parts] == [("system", True), ("user", False)]
    body = {"model": OPUS, "cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": "Hi"}]}
    assert outline(from_http("/v1/messages", json.dumps(body).encode())[2])[-1]["mark"]


def test_the_command(capsys, tmp_path):
    assert main(["simulate", str(CASES / "tradingagents" / "5-rounds.json")]) == 0
    said = capsys.readouterr().out
    assert "No model was called" in said and "As billed" in said and "$131.89" in said and "within 1.9% of the bill" in said
    old = json.loads((CASES / "tradingagents" / "5-rounds.json").read_text(encoding="utf-8"))
    del old["replay"]
    (tmp_path / "profile.json").write_text(json.dumps(old), encoding="utf-8")
    assert main(["simulate", str(tmp_path)]) == 2
    assert "Measure again" in capsys.readouterr().err
