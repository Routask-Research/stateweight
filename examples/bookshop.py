"""A support agent for an invented bookshop, with the state problems real agents tend to have.

The model is a fake that gives canned replies, so it needs no key and no network. Run it with ``python examples/bookshop.py``.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    messages: Annotated[list, operator.add]
    shop_id: str
    customer: dict       # this customer's own history
    handbook: str        # the shop's whole policy handbook
    catalog: list        # every book, with blurbs
    search_debug: dict   # raw search response, left over from debugging
    intent: str
    order: dict
    answer: str
    handled: bool


class FakeModel(BaseChatModel):
    """Answers by looking at the prompt, the way a test double would."""

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        system, asked = messages[0].content, messages[-1].content.lower()
        if system.startswith("Sort"):
            text = "order" if "order" in asked else "book" if "book" in asked else "policy"
        else:
            facts = system.split("What we know:")[1].strip().splitlines()[0]
            text = f"Happy to help! {facts}" if facts != "nothing yet" else "Happy to help! " + system.split("rule 1: ")[1].split(".")[0].capitalize() + "."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])


MODEL = FakeModel()

TOPICS = ["Returns", "Shipping", "Gift cards", "Events", "Pre-orders", "Damaged books", "School orders", "Loyalty card"]
HANDBOOK = "\n\n".join(
    f"## {t}\n" + " ".join(f"{t} rule {i}: staff should check the receipt, note the date and offer option {i % 4 + 1}." for i in range(1, 19))
    for t in TOPICS)
CATALOG = [{"id": i, "title": f"The Lantern Keeper, volume {i}", "price": 12 + i % 9,
            "blurb": f"Volume {i} follows the keeper to harbour number {i * 7 % 31}, where the light has gone out again."} for i in range(60)]


def customer(name: str) -> dict:
    return {"name": name, "orders": [{"id": len(name) * 100 + i, "titles": [f"{name}'s order {i}, volume {i * j % 60}" for j in range(1, 5)],
                                      "note": f"Left at {name}'s door, parcel {i}"} for i in range(24)]}


def load_shop(state: State) -> dict:
    return {"handbook": HANDBOOK, "catalog": CATALOG}


def understand(state: State) -> dict:
    question = state["messages"][-1]["content"]
    said = MODEL.invoke([("system", "Sort the question into order, book or policy. Reply with one word."), ("user", question)])
    return {"intent": said.content}


def route(state: State) -> str:
    return {"order": "find_order", "book": "search_books"}.get(state["intent"], "answer")


def find_order(state: State) -> dict:
    return {"order": {"id": 1042, "status": "on its way", "items": ["The Lantern Keeper, volume 3"]}}


def search_books(state: State) -> dict:
    words = state["messages"][-1]["content"].lower().split()
    hits = [b for b in state["catalog"] if any(w in b["title"].lower() for w in words)]
    return {"search_debug": {"query": words, "scores": [{"id": b["id"], "score": b["id"] / 60, "source": b} for b in CATALOG[:40]]},
            "order": {"suggested": [b["title"] for b in hits[:3]]}}


def answer(state: State) -> dict:
    order, name = state.get("order") or {}, state["customer"]["name"].title()
    known = {"order": f"{name}, order {order.get('id')} is {order.get('status')}.",
             "book": f"{name}, you might like " + ", ".join(order.get("suggested") or ["our new arrivals"]) + "."}.get(state["intent"], "nothing yet")
    system = ("You work at a small bookshop. Be kind and brief, and only promise what the handbook allows.\n\n"
              f"{state['handbook']}\n\nWhat we know:\n{known}")
    text = MODEL.invoke([{"role": "system", "content": system}, *state["messages"]]).content
    return {"answer": text, "messages": [{"role": "assistant", "content": text}]}


def wrap_up(state: State) -> dict:
    return {**{k: v for k, v in state.items() if k != "messages"}, "handled": True}  # re-saves everything


def build(checkpointer=None):
    g = StateGraph(State)
    for node in (load_shop, understand, find_order, search_books, answer, wrap_up):
        g.add_node(node.__name__, node)
    g.add_edge(START, "load_shop")
    g.add_edge("load_shop", "understand")
    g.add_conditional_edges("understand", route, ["find_order", "search_books", "answer"])
    g.add_edge("find_order", "answer")
    g.add_edge("search_books", "answer")
    g.add_edge("answer", "wrap_up")
    g.add_edge("wrap_up", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver(), name="Bookshop helper")


CHATS = {
    "ana": ["Hi, can I return a gift?", "Where is my order?", "Any good book about harbours?", "And do you wrap presents?"],
    "ben": ["Where is my order?", "Thanks! What about damaged ones?", "Is volume 3 a good book?"],
    "chloe": ["Do you host events?", "Recommend a lantern book", "Can schools order in bulk?"],
}


def run(app) -> None:
    for name, chat in CHATS.items():
        for text in chat:
            app.invoke({"shop_id": "paper-lantern", "messages": [{"role": "user", "content": text}],
                        **({"customer": customer(name)} if text == chat[0] else {})},
                       {"configurable": {"thread_id": name}})


if __name__ == "__main__":
    from stateweight import weigh

    with weigh(build(), outputs=["answer", "handled"]) as app:
        run(app)
        at = app.report(root="examples")
    if at:  # nothing is written while stateweight replays this script
        print(f"\nMap: {at.resolve()}\nTo open it, with the Ask bar: stateweight open")
