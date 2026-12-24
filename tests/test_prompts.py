"""Where a prompt's text came from. Matching has to survive what code does to state."""
import asyncio
import json
from typing import Annotated, TypedDict

import bookshop
import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.graph.message import add_messages
from test_recorder import chain

import stateweight
from stateweight import weigh, wire
from stateweight.prompts import attribute, from_http, measure, text_of, tokens_in

DOC = "Returns are accepted for thirty days. Bring the receipt to any shop, and staff will check the date.\n\nGift cards never expire, but they can't be swapped for cash under any circumstances."
BOOKS = [{"id": i, "title": f"The Lantern Keeper, volume {i}", "price": 10 + i} for i in range(6)]


def share(text, state, key):
    p = measure("told", text, "", state)
    return p.keys.get(key, 0) / p.chars


def test_text_is_found_however_it_was_put_in():
    assert share(DOC, {"doc": DOC}, "doc") > .98
    assert share(DOC.split("\n\n")[1], {"doc": DOC}, "doc") > .95                       # one section
    assert share(DOC[20:120], {"doc": DOC}, "doc") > .8                                 # cut mid-word
    assert share(" ".join(DOC.split()), {"doc": DOC}, "doc") > .98                      # rewrapped
    assert share(json.dumps({"d": DOC}), {"doc": DOC}, "doc") > .9                      # as JSON
    assert share(json.dumps(BOOKS), {"books": BOOKS}, "books") > .85                    # small fields, JSON
    assert share("\n".join(f"- {b['title']}: ${b['price']}" for b in BOOKS), {"books": BOOKS}, "books") > .7
    spanish = "El niño pidió una devolución después de quince días, según el señor de la tienda."
    assert share(json.dumps(spanish), {"doc": spanish}, "doc") > .9                     # \u00f1 and friends


def test_text_from_elsewhere_is_not_claimed():
    assert attribute("You are a kind assistant. Answer briefly and never invent facts about orders.", {"doc": DOC, "books": BOOKS}) == {}
    assert attribute("yes", {"flag": "yes", "n": 3}) == {}  # one short word proves nothing
    found = attribute(f"Be brief and polite with everyone who writes to you today.\n{DOC}\nQuestion: what about vouchers?", {"doc": DOC})
    assert abs(found["doc"][0] - len(DOC)) < 5


def test_a_quoted_phrase_does_not_claim_a_whole_document():
    rules = "\n".join(f"Rule {i}: staff should check the receipt and note the date before they say yes." for i in range(200))
    said = "Yes, staff should check the receipt and note the date before they say yes."
    assert share(f"{rules}\n{said}", {"messages": [{"content": said}]}, "messages") < .02
    found = attribute(f"{rules}\n{said}", {"messages": [{"content": said}], "rules": rules})
    assert found["rules"][0] > .95 * len(rules)


class S(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    doc: str
    unread: str


def model():
    return GenericFakeChatModel(messages=iter(["Sure, no problem at all."] * 50))


def ask(state):
    return {"messages": [model().invoke([("system", "Be brief.\n" + state["doc"]), *state["messages"]])]}


async def aask(state):
    return {"messages": [await model().ainvoke([("system", "Be brief.\n" + state["doc"]), *state["messages"]])]}


@pytest.mark.parametrize("node", [ask, aask])
def test_langchain_models_are_noticed_sync_and_async(node):
    with weigh(chain(S, load=lambda s: {"doc": DOC, "unread": DOC}, answer=node)) as app:
        for who in "ab":
            for text in ("Can I bring back a gift I got last week?", "And what about the shipping costs then?"):
                inputs = {"messages": [("user", text)]}
                with app.conversation(who):
                    asyncio.run(app.ainvoke(inputs)) if node is aask else app.invoke(inputs)
        p = app.profile()["prompts"]
    site, = p["sites"]
    assert site["node"] == "answer" and site["calls"] == 4 and not p["counted"]
    names = {k["name"]: k for k in site["keys"]}
    assert names["doc"]["same"] and not names["messages"]["same"]
    assert "unread" not in names  # the same text, but this node never read that key
    assert p["keys"][0]["name"] == "doc" and p["keys"][0]["share"] > .6


def test_a_hand_written_fake_can_say_what_it_was_sent():
    def answer(state):
        stateweight.prompt([{"role": "user", "content": state["doc"]}])
        return {}

    stateweight.prompt("outside a graph this does nothing")
    with weigh(chain(S, load=lambda s: {"doc": DOC}, answer=answer)) as app:
        app.invoke({})
        assert app.profile()["prompts"]["keys"][0]["share"] > .95


def test_sdks_are_noticed_through_httpx_and_let_go_after(monkeypatch):
    wire._listeners.clear()  # recorders other tests never restored
    while wire._undo:
        wire._undo.pop()()
    sent = httpx.Client.send
    seen = []

    def answered(self, request, **kwargs):
        seen.append(request.url.path)
        return httpx.Response(200, json={"usage": {"input_tokens": 90, "cache_read_input_tokens": 10}}, request=request)

    monkeypatch.setattr(httpx.Client, "send", answered)

    def answer(state):
        with httpx.Client() as client:
            client.post("https://api.example.com/v1/messages", json={"system": state["doc"], "messages": [{"role": "user", "content": "hi"}]})
            client.post("https://api.example.com/v1/embeddings", json={"input": state["doc"]})
        return {}

    with weigh(chain(S, load=lambda s: {"doc": DOC}, answer=answer)) as app:
        app.invoke({})
        p = app.profile()["prompts"]
    assert p["calls"] == 1 and p["counted"] and p["per_turn"] == 100 and len(seen) == 2
    assert httpx.Client.send is answered and sent is not answered


def test_reading_provider_formats():
    assert from_http("/v1/chat/completions", b'{"messages":[{"role":"user","content":[{"type":"text","text":"hey"}]}]}')[0] == "hey"
    assert from_http("/v1beta/models/x:generateContent", b'{"contents":[{"parts":[{"text":"hey"}]}]}')[0] == "hey"
    assert from_http("/v1/orders", b'{"messages":["x"]}') is None and from_http("/v1/messages", b"not json") is None
    assert tokens_in({"prompt_tokens": 5}) == 5 and tokens_in(None) is None
    assert text_of([("user", "hi")]) == "user\nhi"


def test_no_model_calls_is_not_a_problem():
    with weigh(chain(S, load=lambda s: {"doc": DOC})) as app:
        app.invoke({})
        assert app.profile()["prompts"] is None


def test_the_bookshop_repeats_its_handbook():
    with weigh(bookshop.build(), outputs=["answer", "handled"]) as app:
        bookshop.run(app)
        p = app.profile()
    top = p["prompts"]["keys"][0]
    assert top["name"] == "handbook" and top["same"] and .9 < top["share"] < 1
    assert "prompt:handbook" in [f["id"] for f in p["findings"]]
