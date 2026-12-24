"""Counts what each model call costs, keeps a record of it, and stops the test at the limit."""
import json, os, threading, time
from contextvars import ContextVar
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import register_configure_hook

# Dollars per million tokens: input, read from cache, output (OpenAI's model pages, 2026-12-23). Writing to the cache is 1.25x input.
PRICES = {"gpt-6-luna": (.10, .01, .50), "gpt-6-sol": (2.0, .20, 10.0)}
LIMIT = float(os.environ["SW_LIMIT"])


class Stop(BaseException):
    """Not an Exception, so that a project's own retry code can't swallow it."""


class Guard(BaseCallbackHandler):
    raise_error = run_inline = True

    def __init__(self) -> None:
        self.lock, self.open, self.calls, self.sent, self.dollars, self.label = threading.Lock(), {}, [], [], 0.0, ""

    def _start(self, text: int, run_id, kwargs) -> None:
        if self.dollars >= LIMIT:
            raise Stop(f"reached the limit of ${LIMIT:g}")
        meta = kwargs.get("metadata") or {}
        self.open[run_id] = (time.time(), text // 4, meta.get("langgraph_node"), meta.get("ls_model_name"))

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._start(sum(len(str(m.content)) for batch in messages for m in batch), run_id, kwargs)
        node = (kwargs.get("metadata") or {}).get("langgraph_node")  # the prompts, so results can be worked out again without paying again
        self.sent.append({"run": self.label, "step": node, "messages": [[m.type, str(m.content)] for batch in messages for m in batch]})

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._start(sum(map(len, prompts)), run_id, kwargs)

    def on_llm_end(self, response, *, run_id, **kwargs):
        began, guess, node, model = self.open.pop(run_id, (time.time(), 0, None, None))
        reply = response.generations[0][0]
        use = getattr(getattr(reply, "message", None), "usage_metadata", None) or {}
        details, more = use.get("input_token_details") or {}, use.get("output_token_details") or {}
        sent, wrote = use.get("input_tokens", guess), use.get("output_tokens", len(str(reply.text)) // 4)
        read = sum(v or 0 for k, v in details.items() if k.endswith("cache_read"))
        stored = sum(v or 0 for k, v in details.items() if k.endswith("cache_creation"))
        price = next((p for m, p in PRICES.items() if m in str(model)), PRICES["gpt-6-sol"])
        long = sent > 272_000
        cost = ((sent - read - stored) * price[0] + read * price[1] + stored * price[0] * 1.25) * (2 if long else 1) + wrote * price[2] * (1.5 if long else 1)
        with self.lock:
            self.dollars += cost / 1e6
            self.calls.append({"run": self.label, "step": node, "model": model, "in": sent, "cached": read, "written": stored, "out": wrote,
                               "thinking": more.get("reasoning", 0), "counted": bool(use), "dollars": round(cost / 1e6, 6), "seconds": round(time.time() - began, 2)})

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.open.pop(run_id, None)

    def save(self, folder: Path, status: dict) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in self.calls), encoding="utf-8")
        (folder / "prompts.jsonl").write_text("".join(json.dumps(c) + "\n" for c in self.sent), encoding="utf-8")
        (folder / "spend.json").write_text(json.dumps({"dollars": round(self.dollars, 4), "calls": len(self.calls), "limit": LIMIT, "runs": status}, indent=1), encoding="utf-8")


guard = Guard()
register_configure_hook(ContextVar("spend_guard", default=guard), inheritable=True)
