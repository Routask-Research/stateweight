"""Record what a LangGraph graph does with its state while your own code runs it.

``weigh(graph)`` instruments a compiled graph in place: every node and router gets a state
that notes which keys are read, and every update is measured. Nothing about the graph's
behaviour changes, and ``restore()`` (or leaving the ``with`` block) removes it.

Values never leave this module. A profile holds key names, sizes and counts; values are
compared through a digest keyed with a random secret that is never written anywhere.
"""
from __future__ import annotations

import contextvars
import dataclasses
import functools
import hashlib
import inspect
import os
import zlib
import re
import threading
import time
import warnings
from typing import Any, Iterator

from . import wire
from .prompts import Prompt, from_http, listener, measure, note_usage, text_of

TURN_KEY = "stateweight_turn"
EVIDENCE = "STATEWEIGHT_EVIDENCE"
START, END = "__start__", "__end__"

_inside: contextvars.ContextVar[tuple | None] = contextvars.ContextVar("stateweight_inside", default=None)  # (recorder, event, state)
_conversation: contextvars.ContextVar[str | None] = contextvars.ContextVar("stateweight_conversation", default=None)


# --------------------------------------------------------------------------
# Measuring
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Weight:
    size: int
    digest: bytes
    items: int | None = None  # length, for lists


BIG_TEXT = 2000  # bytes


class Scale:
    """Sizes values the way LangGraph's own checkpointers serialize them."""

    def __init__(self) -> None:
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        self._serde = JsonPlusSerializer()
        self.phrases: dict[bytes, tuple[frozenset[int], float]] = {}  # of each big value, to notice text held twice
        self._secret = os.urandom(16)

    def weigh(self, value: Any) -> Weight:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kind, blob = self._serde.dumps_typed(value)
        except Exception:  # not serializable: a checkpointer would fail too, but keep measuring
            kind, blob = "repr", repr(value).encode("utf-8", "replace")
        digest = hashlib.blake2b(kind.encode() + b"\0" + blob, key=self._secret, digest_size=16).digest()
        if len(blob) >= BIG_TEXT and digest not in self.phrases:
            self.phrases[digest] = _phrases(value)
        return Weight(len(blob), digest, len(value) if isinstance(value, (list, tuple)) else None)


def _phrases(value: Any) -> tuple[frozenset[int], float]:
    """Every run of four words in a value, as checksums kept in memory only, and how much of the
    value is a second copy of a longer run (12 words, so that common phrases don't count)."""
    words = re.findall(r"\w+", text_of(value)[:400_000].lower())

    def runs(n: int) -> list[int]:
        return [zlib.crc32(" ".join(words[i:i + n]).encode()) for i in range(len(words) - n + 1)]
    long = runs(12)
    return frozenset(runs(4)), 1 - len(set(long)) / len(long) if long else 0.0


# --------------------------------------------------------------------------
# Watching reads
# --------------------------------------------------------------------------
class Watch:
    """What one node or router run looked at."""

    __slots__ = ("reads", "whole", "opaque", "on")

    def __init__(self) -> None:
        self.reads: set[str] = set()
        self.whole = False   # copied or iterated the whole state: later reads can't be seen
        self.opaque = False  # couldn't be watched at all (a subgraph, an unusual state type)
        self.on = True


class SpyState(dict):
    """A dict that notes which keys are read.

    ``{**state}`` looks like a read of every key. It isn't one, so it is recorded as a copy of
    the whole state: CPython asks for ``keys()`` first and then each item, and those item
    lookups (``_pending``) are not counted.
    """

    __slots__ = ("_watch", "_pending")

    def __init__(self, data: dict, watch: Watch) -> None:
        super().__init__(data)
        self._watch = watch
        self._pending: set = set()

    def _read(self, key: Any) -> None:
        if key in self._pending:
            self._pending.discard(key)
        elif self._watch.on and isinstance(key, str):
            self._watch.reads.add(key)

    def _all(self) -> None:
        if self._watch.on:
            self._watch.whole = True

    def __getitem__(self, key):
        self._read(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._read(key)
        return super().get(key, default)

    def __contains__(self, key):
        self._read(key)
        return super().__contains__(key)

    def pop(self, key, *default):
        self._read(key)
        return super().pop(key, *default)

    def setdefault(self, key, default=None):
        self._read(key)
        return super().setdefault(key, default)

    def __iter__(self):  # overriding this is also what sends {**state} through keys()
        self._all()
        return super().__iter__()

    def keys(self):
        self._all()
        self._pending = set(dict.keys(self))
        return super().keys()

    def items(self):
        self._all()
        return super().items()

    def values(self):
        self._all()
        return super().values()

    def copy(self):
        self._all()
        return dict(dict.items(self))

    def __or__(self, other):
        return self.copy() | other

    def __ror__(self, other):
        return other | self.copy()

    def __eq__(self, other):
        self._all()
        return super().__eq__(other)

    __hash__ = None

    def __repr__(self):
        self._all()
        return repr(dict(dict.items(self)))

    def __reduce__(self):
        return dict, (dict(dict.items(self)),)


_watched: dict[int, tuple[Watch, type]] = {}
_WHOLE = {"__dict__", "model_dump", "model_dump_json", "model_copy", "dict", "json", "copy", "__iter__"}


@functools.lru_cache(maxsize=None)
def _spy_class(cls: type) -> type:
    fields = frozenset(_field_names(cls))

    def __getattribute__(self, name):
        seen = _watched.get(id(self))
        if seen and seen[0].on:
            if name in fields:
                seen[0].reads.add(name)
            elif name in _WHOLE:
                seen[0].whole = True
        return cls.__getattribute__(self, name)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return type(cls)(cls.__name__, (cls,), {
            "__getattribute__": __getattribute__, "__module__": cls.__module__, "__qualname__": cls.__qualname__,
            "__slots__": ()})


def _field_names(cls: type) -> list[str]:
    if dataclasses.is_dataclass(cls):
        return [f.name for f in dataclasses.fields(cls)]
    return list(getattr(cls, "model_fields", None) or [])


def _spy(state: Any, watch: Watch) -> Any:
    if isinstance(state, dict):
        return SpyState(state, watch)
    cls = type(state)
    if _field_names(cls):
        try:
            object.__setattr__(state, "__class__", _spy_class(cls))
            _watched[id(state)] = (watch, cls)
            return state
        except Exception:
            pass
    watch.opaque = True
    return state


def _unspy(state: Any) -> None:
    seen = _watched.pop(id(state), None)
    if seen:
        object.__setattr__(state, "__class__", seen[1])


def _plain(value: Any) -> Any:
    """A node's result without any SpyState left in it (it may return or forward its state)."""
    from langgraph.types import Command, Send

    if isinstance(value, SpyState):
        return dict(dict.items(value))
    if isinstance(value, Send):
        return Send(value.node, _plain(value.arg)) if isinstance(value.arg, SpyState) else value
    if isinstance(value, Command):
        update, goto = _plain(value.update), _plain(value.goto)
        if update is value.update and goto is value.goto:
            return value
        return dataclasses.replace(value, update=update, goto=goto)
    if isinstance(value, (list, tuple)) and any(isinstance(v, (SpyState, Send, Command)) for v in value):
        fixed = [_plain(v) for v in value]
        if all(a is b for a, b in zip(fixed, value)):
            return value
        return type(value)(fixed) if type(value) in (list, tuple) else value
    return value


def _updates(result: Any) -> Iterator[tuple[str, Any]]:
    """(key, value) for everything a node's result writes to the state."""
    from langgraph.types import Command, Send

    if result is None or isinstance(result, (str, bytes, Send)):
        return
    if isinstance(result, dict):
        yield from dict.items(result)
    elif isinstance(result, Command):
        if result.graph is None:
            yield from _updates(result.update)
    elif isinstance(result, (list, tuple)):
        for item in result:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                yield item
            else:
                yield from _updates(item)
    else:
        for name in _field_names(type(result)):
            yield name, getattr(result, name)


# --------------------------------------------------------------------------
# What gets recorded
# --------------------------------------------------------------------------
@dataclasses.dataclass
class Write:
    size: int          # the value this update leaves in the state
    stored: int        # bytes a checkpointer that saves changed keys writes for it
    same: bool         # the key already held exactly this value


@dataclasses.dataclass
class Event:
    node: str
    role: str                  # "node" | "router" | "input"
    step: int
    carried: dict[str, int]    # every key in the state on the way in, with its size
    watch: Watch
    writes: dict[str, Write] = dataclasses.field(default_factory=dict)
    failed: bool = False
    prompts: list[Prompt] = dataclasses.field(default_factory=list)
    seconds: float | None = None       # only traces say how long a step took,
    unexplained: float | None = None   # and how much of that no logged call accounts for


@dataclasses.dataclass
class Turn:
    id: int
    conversation: str
    events: list[Event] = dataclasses.field(default_factory=list)
    final: dict[str, Weight] = dataclasses.field(default_factory=dict)
    done: bool = False


class Recorder:
    """Watches one compiled graph. Use it like the graph: ``invoke``, ``stream`` and the async
    versions all work, and so do calls your app makes to the graph object itself."""

    def __init__(self, graph: Any, *, outputs: tuple[str, ...] | list[str] = (), name: str | None = None) -> None:
        if hasattr(graph, "compile"):
            graph = graph.compile()
        if not hasattr(graph, "nodes") or not hasattr(graph, "astream"):
            raise TypeError("weigh() needs a LangGraph graph: a StateGraph or what .compile() returns")
        if "stream" in vars(graph) and getattr(graph.stream, "_stateweight", False):
            raise RuntimeError("this graph is already being weighed: call restore() on the first recorder")
        self.graph = graph
        self.name = name or (graph.name if getattr(graph, "name", None) not in (None, "LangGraph") else "") or "Your graph"
        self.outputs = tuple(outputs)
        self.turns: list[Turn] = []
        self.keys = [k for k in graph.channels if not k.startswith(("__", "branch:"))]
        self.sources: dict[str, dict] = {}
        self.unwatched: set[str] = set()
        self._scale = Scale()
        self._state: dict[str, dict[str, Weight]] = {}
        self._undo: list = []
        self._lock = threading.RLock()
        self._listener = listener(_saw)
        self._undo.append(wire.listen(_saw_request))
        self.evidence = None
        if os.environ.get(EVIDENCE):  # started by ``stateweight prove``
            from .evidence import Evidence

            self.evidence = Evidence(self, os.environ[EVIDENCE])
        self._patch()

    # -- using it ----------------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name == "graph":
            raise AttributeError(name)
        return getattr(self.graph, name)

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc) -> None:
        self.restore()

    def conversation(self, name: str):
        """Name the conversation the next calls belong to, for graphs run without a ``thread_id``."""
        return _Conversation(name)

    def restore(self) -> None:
        """Leave the graph exactly as it was."""
        while self._undo:
            self._undo.pop()()

    def profile(self, root: str | os.PathLike | None = None) -> dict:
        """Everything learned so far, as plain JSON-ready data. ``root`` is your project's folder:
        its code is searched for reads the run didn't reach."""
        from .analyze import analyze

        return analyze(self, root=root)

    def report(self, path: str | os.PathLike = "stateweight-report", root: str | os.PathLike | None = None):
        """Print the summary and write the map. Returns the path of ``index.html``."""
        from .report import summary, write

        data = self.profile(root=root)
        if self.evidence:  # a run being compared: it mustn't replace the user's report
            self.evidence.profile = data
            return None
        print(summary(data))
        return write(data, path)

    def assert_under(self, state: int | str | None = None, waste: float | None = None, **keys: int | str) -> None:
        """For tests: ``assert_under("10KB", waste=0.2, messages="4KB")``."""
        from .check import problems

        data = self.profile()
        held = {k["name"] for k in data["keys"]}
        keys = {k: v for k, v in keys.items() if k in held or k not in self.graph.channels}  # one the class declares may just have stayed empty
        found = problems(data, state=state, waste=waste, keys=keys)
        assert not found, "state is over budget:\n  - " + "\n  - ".join(found)

    # -- instrumenting -----------------------------------------------------
    def _patch(self) -> None:
        for name, node in self.graph.nodes.items():
            if name == START:
                continue
            self._patch_callable(name, "node", node.bound, set(node.channels) if isinstance(node.channels, list) else None)
        builder = getattr(self.graph, "builder", None)
        for source, branches in (getattr(builder, "branches", None) or {}).items():
            for branch in branches.values():
                self._patch_callable(source, "router", branch.path, None)
        self._patch_stream("stream")
        self._patch_stream("astream")

    def _patch_callable(self, name: str, role: str, runnable: Any, visible: set | None) -> None:
        fn, afn = getattr(runnable, "func", None), getattr(runnable, "afunc", None)
        if (fn is None and afn is None) or getattr(runnable, "explode_args", False):
            if role == "node":
                self.unwatched.add(name)
                self._patch_opaque(name, runnable, visible)
            return
        if role == "node":
            self.sources[name] = _source(fn or afn)
        saved = dict(func=fn, afunc=afn)

        def undo() -> None:
            runnable.func, runnable.afunc = saved["func"], saved["afunc"]

        self._undo.append(undo)
        if fn is not None:
            @functools.wraps(fn)
            def sync(state, *args, **kwargs):
                event, spied = self._enter(name, role, state, visible)
                inside = _inside.set((self, event, state) if event else None)
                try:
                    result = fn(spied, *args, **kwargs)
                except BaseException:
                    self._leave(event, state, None, failed=True)
                    raise
                finally:
                    _inside.reset(inside)
                return self._leave(event, state, result)

            runnable.func = sync
        if afn is not None:
            @functools.wraps(afn)
            async def async_(state, *args, **kwargs):
                event, spied = self._enter(name, role, state, visible)
                inside = _inside.set((self, event, state) if event else None)
                try:
                    result = await afn(spied, *args, **kwargs)
                except BaseException:
                    self._leave(event, state, None, failed=True)
                    raise
                finally:
                    _inside.reset(inside)
                return self._leave(event, state, result)

            runnable.afunc = async_

    def _patch_opaque(self, name: str, runnable: Any, visible: set | None) -> None:
        """A subgraph or another Runnable: measure what goes in and out, not what it reads."""
        def wrap(method: str, is_async: bool):
            original = getattr(runnable, method)

            if is_async:
                async def call(state, *args, **kwargs):
                    event, _ = self._enter(name, "node", state, visible, watch=False)
                    inside = _inside.set((self, event, state) if event else None)
                    try:
                        result = await original(state, *args, **kwargs)
                    finally:
                        _inside.reset(inside)
                    return self._leave(event, state, result)
            else:
                def call(state, *args, **kwargs):
                    event, _ = self._enter(name, "node", state, visible, watch=False)
                    inside = _inside.set((self, event, state) if event else None)
                    try:
                        result = original(state, *args, **kwargs)
                    finally:
                        _inside.reset(inside)
                    return self._leave(event, state, result)
            object.__setattr__(runnable, method, call)
            self._undo.append(lambda: vars(runnable).pop(method, None))

        for method, is_async in (("invoke", False), ("ainvoke", True)):
            try:
                wrap(method, is_async)
            except Exception:
                return

    def _patch_stream(self, method: str) -> None:
        graph, original = self.graph, getattr(self.graph, method)

        if method == "stream":
            def patched(input, config=None, **kwargs):
                config, turn = self._begin(input, config)
                seen = self.evidence.turn(turn, input) if self.evidence else None
                chunks = original(input, config, **kwargs)
                try:
                    for chunk in chunks:
                        if seen:
                            seen.chunk(chunk, kwargs.get("stream_mode"))
                        yield chunk
                except BaseException as err:
                    if seen:
                        seen.error(err)
                    raise
                finally:
                    chunks.close()
                    self._end(turn)
                    if seen:
                        seen.end(lambda: graph.get_state(config).values)
        else:
            async def patched(input, config=None, **kwargs):
                config, turn = self._begin(input, config)
                seen = self.evidence.turn(turn, input) if self.evidence else None
                try:
                    async for chunk in original(input, config, **kwargs):
                        if seen:
                            seen.chunk(chunk, kwargs.get("stream_mode"))
                        yield chunk
                except BaseException as err:
                    if seen:
                        seen.error(err)
                    raise
                finally:
                    self._end(turn)
                    if seen:
                        await seen.aend(graph, config)
        patched._stateweight = True
        object.__setattr__(graph, method, patched)
        self._undo.append(lambda: vars(graph).pop(method, None))

    # -- recording ---------------------------------------------------------
    def _begin(self, input: Any, config: dict | None) -> tuple[dict, Turn]:
        config = dict(config or {})
        thread = (config.get("configurable") or {}).get("thread_id")
        with self._lock:
            number = len(self.turns) + 1
            turn = Turn(number, str(thread or _conversation.get() or f"run {number}"))
            self.turns.append(turn)
            held = self._state.setdefault(turn.conversation, {})
            event = Event(START, "input", -1, {k: w.size for k, w in held.items()}, Watch())
            for key, value in _updates(input):
                if key in self.keys:
                    self._write(event, held, key, value, old=None, first=True)
            turn.events.append(event)
        config["metadata"] = {**(config.get("metadata") or {}), TURN_KEY: number}
        given = config.get("callbacks")
        if given is None or isinstance(given, list):
            config["callbacks"] = [*(given or []), self._listener]
        else:  # a callback manager
            config["callbacks"] = given.copy()
            config["callbacks"].add_handler(self._listener, inherit=True)
        return config, turn

    def _end(self, turn: Turn) -> None:
        with self._lock:
            turn.final = dict(self._state.get(turn.conversation, {}))
            turn.done = True

    def _enter(self, name: str, role: str, state: Any, visible: set | None, watch: bool = True) -> tuple[Event | None, Any]:
        meta = _metadata()
        seen = Watch()
        turn = self._turn(meta)
        if turn is None:
            return None, state
        pushed = (meta.get("langgraph_path") or ("",))[0] == "__pregel_push"  # a Send: its payload isn't the state
        with self._lock:
            held = self._state.setdefault(turn.conversation, {})
            if not pushed and role == "node":
                present = dict(dict.items(state)) if isinstance(state, dict) else {
                    k: getattr(state, k, None) for k in _field_names(type(state))}
                if visible is not None and set(self.keys) <= visible:
                    held.clear()  # this node sees every key, so what it got is the state
                for key, value in present.items():
                    if key in self.keys:
                        held[key] = self._scale.weigh(value)
            event = Event(name, role, int(meta.get("langgraph_step") or 0), {k: w.size for k, w in held.items()}, seen)
            turn.events.append(event)
        if not watch or pushed and not isinstance(state, dict):
            seen.opaque = True
            return event, state
        return event, _spy(state, seen)

    def _leave(self, event: Event | None, state: Any, result: Any, failed: bool = False) -> Any:
        if event is None:
            return result
        event.watch.on = False
        _unspy(state)
        event.failed = failed
        result = _plain(result)
        if failed or event.role == "router":
            return result
        turn = self._turn(_metadata())
        with self._lock:
            held = self._state.setdefault(turn.conversation, {}) if turn else {}
            for key, value in _updates(result):
                if key in self.keys:
                    old = dict.get(state, key) if isinstance(state, dict) else getattr(state, key, None)
                    self._write(event, held, key, value, old=old)
        return result

    def _write(self, event: Event, held: dict[str, Weight], key: str, value: Any, *, old: Any, first: bool = False) -> None:
        channel = self.graph.channels[key]
        kind = type(channel).__name__
        if type(value).__name__ == "Overwrite" and hasattr(value, "value"):
            value, kind = value.value, "LastValue"
        update, before = self._scale.weigh(value), held.get(key)
        if is_reducer(kind):
            merged = update if first and before is None else self._merge(channel, old, value, before, update)
            stored = update.size if kind == "DeltaChannel" else merged.size
            same = before is not None and merged.digest == before.digest
        else:
            merged, stored = update, 0 if kind == "UntrackedValue" else update.size
            same = before is not None and update.digest == before.digest
        held[key] = merged
        event.writes[key] = Write(merged.size, stored, same)

    def _merge(self, channel: Any, old: Any, value: Any, before: Weight | None, update: Weight) -> Weight:
        """What a reducer key holds after this update."""
        if old is not None:
            try:
                fresh = channel.from_checkpoint(old)
                fresh.update([value])
                return self._scale.weigh(fresh.get())
            except Exception:
                pass
        size = (before.size if before else 0) + update.size
        items = ((before.items or 0) if before else 0) + (update.items or 0)
        return Weight(size, os.urandom(16) if update.size > 1 else (before or update).digest, items or None)

    def _turn(self, meta: dict) -> Turn | None:
        number = meta.get(TURN_KEY)
        return self.turns[number - 1] if isinstance(number, int) and 0 < number <= len(self.turns) else None


class _Conversation:
    def __init__(self, name: str) -> None:
        self.name = str(name)

    def __enter__(self) -> None:
        self._token = _conversation.set(self.name)

    def __exit__(self, *exc) -> None:
        _conversation.reset(self._token)


def _saw(via: str, text: str, tools: str = "", sent: Any = None) -> Prompt | None:
    """A model is being called. Note which of the keys this node has read are in the prompt."""
    inside = _inside.get()
    if inside is None:
        return None
    rec, event, state = inside
    watch = event.watch
    on, watch.on = watch.on, False  # our own look at the state isn't the node reading it
    try:
        present = dict(dict.items(state)) if isinstance(state, dict) else {
            k: getattr(state, k, None) for k in _field_names(type(state))}
    finally:
        watch.on = on
    if not (watch.whole or watch.opaque):
        present = {k: v for k, v in present.items() if k in watch.reads}
    prompt = measure(via, text, tools, {k: v for k, v in present.items() if k in rec.keys}, keep=rec.evidence is not None, sent=sent)
    prompt.began = time.monotonic()
    with rec._lock:
        event.prompts.append(prompt)
    return prompt


def _saw_request(path: str, body: bytes):
    found = from_http(path, body)
    prompt = _saw("http", *found) if found else None
    if prompt is None:
        return None

    def reply(data: Any) -> None:
        prompt.ended = time.monotonic()
        if isinstance(data, dict):
            note_usage(prompt, data.get("usage"), data.get("model"))
    return reply


def prompt(messages: Any, tools: Any = None) -> None:
    """Tell stateweight what a model is being sent. Only a hand-written fake model needs this:
    LangChain models and SDKs that use httpx (OpenAI, Anthropic and others) are noticed on their own."""
    from .prompts import _tools

    _saw("told", text_of(messages), _tools(tools), messages)


def is_reducer(kind: str) -> bool:
    return kind in ("BinaryOperatorAggregate", "DeltaChannel", "Topic")


def _metadata() -> dict:
    try:
        from langgraph.config import get_config

        return get_config().get("metadata") or {}
    except Exception:
        return {}


def _source(fn: Any) -> dict:
    fn = inspect.unwrap(fn)
    while isinstance(fn, functools.partial):
        fn = fn.func
    if not inspect.isroutine(fn) and hasattr(type(fn), "__call__"):
        fn = type(fn).__call__
    try:
        return {"file": inspect.getsourcefile(fn), "line": inspect.getsourcelines(fn)[1], "function": fn.__name__}
    except (OSError, TypeError):
        return {}


def weigh(graph: Any, *, outputs: tuple[str, ...] | list[str] = (), name: str | None = None) -> Recorder:
    """Start weighing a graph's state. ``outputs`` are keys only the caller reads (an answer, say),
    so they aren't reported as unused."""
    return Recorder(graph, outputs=outputs, name=name)
