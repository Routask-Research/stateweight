"""Work out which state keys end up in the text a model is sent, and how much of it they are.

Code reshapes state on its way into a prompt: it slices, joins, dumps to JSON. So keys are
matched to the prompt by runs of words rather than exactly. What can't be matched (your
instructions, text a node made up) is reported as the rest, never guessed at.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import time
from typing import Any, Iterator

from .caching import CACHED, outline

RUN = 5            # this many words in a row, in the same order, is a match
GAP = 6            # words between two matches of the same key that still belong to it (JSON's own keys, say)
CHARS_PER_TOKEN = 4
WORD = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|[^\W_]+")
ENDPOINTS = re.compile(r"(/chat/completions|/messages|/responses|/completions|:(stream)?generateContent|/converse(-stream)?|/api/(chat|generate))$", re.I)
SKIPPED = {"role", "type", "id", "tool_call_id", "tool_use_id", "cache_control", "call_id", "status"}


@dataclasses.dataclass
class Prompt:
    via: str                       # "langchain" | "http" | "told"
    chars: int                     # everything sent, tool descriptions included
    tools: int                     # the part that is tool descriptions
    keys: dict[str, int]           # characters that came from each state key
    seen: dict[str, bytes]         # a digest of what was matched, to notice text that is always the same
    tokens: int | None = None      # input tokens as the provider counted them
    text: str = ""                 # only kept while proving a fix, in a temporary folder
    out: int | None = None         # tokens the model wrote back
    cached: int | None = None      # input tokens billed at the provider's cached rate
    stored: int | None = None      # input tokens billed for putting them in the provider's cache
    model: str = ""
    cost: float | None = None      # dollars, when LangSmith priced the call
    cost_in: float | None = None
    cost_out: float | None = None
    seconds: float | None = None
    parts: list[dict] = dataclasses.field(default_factory=list)  # its shape, for caching.py: digests and lengths
    began: float | None = None     # when it was sent and answered, on any clock
    ended: float | None = None


def text_of(content: Any) -> str:
    """The text in one message, a list of them, or a request body."""
    return "\n".join(_texts(content))


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in SKIPPED:
                yield from _texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item)
    elif hasattr(value, "content"):  # a LangChain message
        yield from _texts(value.content)
        for call in getattr(value, "tool_calls", None) or []:
            yield f"{call.get('name')} {json.dumps(call.get('args'), ensure_ascii=False, default=str)}"


def from_http(path: str, body: bytes) -> tuple[str, str, list] | None:
    """(text, tool descriptions, messages) if this request is a call to a model."""
    if not ENDPOINTS.search(path.rstrip("/")):
        return None
    try:
        sent = json.loads(body)
    except ValueError:
        return None
    if not isinstance(sent, dict):
        return None
    fixed = [sent[k] for k in ("system", "instructions", "systemInstruction", "system_instruction") if sent.get(k)]
    said = [sent[k] for k in ("messages", "input", "contents", "prompt") if sent.get(k)]
    if not fixed and not said:
        return None
    messages = [*({"role": "system", "content": f} for f in fixed), *said, *([CACHED] if sent.get("cache_control") else [])]
    return text_of([*fixed, *said]), _tools(sent.get("tools")), messages


def _tools(tools: Any) -> str:
    return json.dumps(tools, ensure_ascii=False, default=str) if tools else ""


def tokens_in(usage: Any) -> int | None:
    """Input tokens from a provider's usage block, whichever way it spells them."""
    if not isinstance(usage, dict):
        return None
    if isinstance(usage.get("prompt_tokens"), int):
        return usage["prompt_tokens"]
    if isinstance(usage.get("input_tokens"), int):  # Anthropic counts cached input apart
        return usage["input_tokens"] + (usage.get("cache_read_input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
    return None


def cache_use(details: Any) -> tuple[int | None, int | None]:
    """(read from the cache, written to it), from LangChain's or LangSmith's token details."""
    if not isinstance(details, dict):
        return None, None
    details = details.get("raw") if isinstance(details.get("raw"), dict) else details

    def total(*ends: str) -> int | None:  # a service tier puts its name in front: priority_cache_read
        found = [v for k, v in details.items() if k.endswith(ends) and isinstance(v, (int, float))]
        return int(sum(found)) if found else None
    return total("cache_read"), total("cache_creation", "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")


def note_usage(prompt: Prompt, usage: Any, model: Any = None) -> None:
    """Fill in what a reply said it used."""
    if not isinstance(usage, dict):
        return
    prompt.tokens = tokens_in(usage) or prompt.tokens
    written = usage.get("completion_tokens", usage.get("output_tokens"))
    prompt.out = written if isinstance(written, int) else prompt.out
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = usage.get("cache_read_input_tokens", details.get("cached_tokens") if isinstance(details, dict) else None)
    prompt.cached = cached if isinstance(cached, int) else prompt.cached
    stored = usage.get("cache_creation_input_tokens", details.get("cache_write_tokens") if isinstance(details, dict) else None)
    prompt.stored = stored if isinstance(stored, int) else prompt.stored
    prompt.model = model if isinstance(model, str) else prompt.model


def measure(via: str, text: str, tools: str, state: dict[str, Any], keep: bool = False, sent: Any = None) -> Prompt:
    found = attribute(text, state)
    return Prompt(via, len(_plain(text)) + len(tools), len(tools), {k: n for k, (n, _) in found.items()},
                  {k: d for k, (_, d) in found.items()}, text=f"{text}\n{tools}" if keep else "", parts=outline(text if sent is None else sent, tools))


def _plain(text: str) -> str:
    if "\\" in text:  # JSON inside the text: undo its escapes, or words next to them don't match
        text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text)
        text = re.sub(r"\\[nrt\"]", "  ", text)
    return text


def _words(text: str) -> list[str]:
    return [m[0].lower() for m in WORD.finditer(_plain(text))]


def attribute(text: str, state: dict[str, Any]) -> dict[str, tuple[int, bytes]]:
    """{key: (characters of ``text`` that came from it, digest of them)}"""
    text = _plain(text)
    spans = [(m[0].lower(), m.start(), m.end()) for m in WORD.finditer(text)]
    words = [s[0] for s in spans]
    runs: dict[tuple, list[int]] = {}
    for i in range(len(words)):
        for n in ((RUN,) if i + RUN <= len(words) else ()):
            runs.setdefault(tuple(words[i:i + n]), []).append(i)
    starts: dict[str, list[int]] = {}
    for i, w in enumerate(words):
        starts.setdefault(w, []).append(i)

    marks: dict[str, set[int]] = {}
    whole: dict[str, bytes] = {}  # keys sent (nearly) in full: known by their own text, not by which words another key claimed
    for key, value in state.items():
        mine: set[int] = set()
        holds, own = 0, hashlib.blake2b(digest_size=8)
        for leaf in _leaves(value):
            w = _words(leaf)
            holds += len(w)
            own.update(" ".join(w).encode("utf-8", "replace") + b"\0")
            if len(w) >= RUN:
                for j in range(len(w) - RUN + 1):
                    for i in runs.get(tuple(w[j:j + RUN]), ()):
                        mine.update(range(i, i + RUN))
            elif len(w) > 1 and len(leaf) >= 8:
                for i in starts.get(w[0], ()):
                    if words[i:i + len(w)] == w:
                        mine.update(range(i, i + len(w)))
        if mine:
            marks[key] = _at_most(mine, holds)
            if len(marks[key]) >= .9 * holds:
                whole[key] = own.digest()

    owner: list[str | None] = [None] * len(words)
    for key in sorted(marks, key=lambda k: -len(marks[k])):  # text two keys share goes to the one with more of it
        for i in marks[key]:
            owner[i] = owner[i] or key
    before: dict[str, int] = {}
    for i, key in enumerate(list(owner)):
        if key:
            gap = range(before.get(key, i) + 1, i)
            if 0 < len(gap) <= GAP and all(owner[g] is None for g in gap):
                for g in gap:
                    owner[g] = key
            before[key] = i

    out: dict[str, tuple[int, bytes]] = {}
    i = 0
    pieces: dict[str, list[str]] = {}
    while i < len(owner):
        j = i
        while j + 1 < len(owner) and owner[j + 1] == owner[i]:
            j += 1
        if owner[i]:
            pieces.setdefault(owner[i], []).append(text[spans[i][1]:spans[j][2]])
        i = j + 1
    for key, found in pieces.items():
        total = sum(map(len, found))
        main = [p for p in found if len(p) * 10 >= total]  # a stray phrase quoted elsewhere doesn't make it a different text
        out[key] = (total, whole.get(key) or hashlib.blake2b("\0".join(main).encode("utf-8", "replace"), digest_size=8).digest())
    return out


def _at_most(found: set[int], holds: int) -> set[int]:
    """The longest matches, up to as many words as the key holds. A phrase quoted in a message must
    not claim every place a document repeats it."""
    if len(found) <= holds:
        return found
    spans: list[list[int]] = []
    for i in sorted(found):
        if spans and spans[-1][-1] == i - 1:
            spans[-1].append(i)
        else:
            spans.append([i])
    kept: set[int] = set()
    for span in sorted(spans, key=len, reverse=True):
        kept.update(span[:holds - len(kept)])
        if len(kept) >= holds:
            break
    return kept


def _leaves(value: Any, depth: int = 0) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif depth > 12:
        return
    elif isinstance(value, dict):
        for item in dict.values(value):
            yield from _leaves(item, depth + 1)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _leaves(item, depth + 1)
    elif hasattr(value, "content"):
        yield from _texts(value)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            yield from _leaves(getattr(value, f.name, None), depth + 1)
    elif getattr(type(value), "model_fields", None):
        for name in type(value).model_fields:
            yield from _leaves(getattr(value, name, None), depth + 1)


def listener(told):
    """A LangChain callback that reports each prompt and, afterwards, the tokens it was billed as."""
    from langchain_core.callbacks import BaseCallbackHandler

    class Listener(BaseCallbackHandler):
        run_inline = True  # stay in the node's own context, also for async models

        def __init__(self) -> None:
            self.open: dict[Any, Prompt] = {}

        def _start(self, text: str, run_id: Any, extra: dict, sent: Any = None) -> None:
            asked = extra.get("invocation_params") or {}
            prompt = told("langchain", text, _tools(asked.get("tools")), [sent, CACHED] if sent and asked.get("cache_control") else sent)
            if prompt:
                self.open[run_id] = prompt

        def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
            self._start("\n".join(text_of(batch) for batch in messages), run_id, kwargs, messages)

        def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
            self._start("\n".join(prompts), run_id, kwargs)

        def on_llm_end(self, response, *, run_id, **kwargs):
            prompt = self.open.pop(run_id, None)
            if prompt:
                prompt.ended = time.monotonic()
                try:
                    message = response.generations[0][0].message
                    prompt.model = str(message.response_metadata.get("model_name") or "")
                    usage = message.usage_metadata
                    if usage:  # LangChain's input_tokens already includes cached input
                        prompt.tokens, prompt.out = usage["input_tokens"], usage["output_tokens"]
                        prompt.cached, prompt.stored = cache_use(usage.get("input_token_details"))
                except (AttributeError, IndexError, KeyError, TypeError):
                    pass

        def on_llm_error(self, error, *, run_id, **kwargs):
            self.open.pop(run_id, None)

    return Listener()
