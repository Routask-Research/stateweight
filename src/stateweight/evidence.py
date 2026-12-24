"""What one run did, written down in enough detail to compare it with another run.

Unlike a report, this holds values: that's what has to be compared. It only exists while
``stateweight prove`` is working, in a temporary folder that is deleted afterwards.
"""
from __future__ import annotations

import atexit
import dataclasses
import enum
import json
import os
import re
from pathlib import Path
from typing import Any

from . import wire

ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def plain(value: Any, depth: int = 0) -> Any:
    """A JSON-ready copy that two runs can be compared by. Message ids are left out: LangGraph
    and LangChain make up new ones in every run."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value.value if isinstance(value, enum.Enum) else value
    if depth > 30:
        return "(too deep)"
    if hasattr(value, "content") and hasattr(value, "response_metadata"):  # a LangChain message
        out = {"type": value.type, "content": plain(value.content, depth + 1)}
        for name in ("name", "tool_calls", "tool_call_id"):
            if getattr(value, name, None):
                out[name] = plain(getattr(value, name), depth + 1)
        return out
    if isinstance(value, dict):
        return {str(k): plain(v, depth + 1) for k, v in dict.items(value)}
    if isinstance(value, (list, tuple)):
        return [plain(v, depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((plain(v, depth + 1) for v in value), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name, None), depth + 1) for f in dataclasses.fields(value)}
    if getattr(type(value), "model_fields", None):
        return {n: plain(getattr(value, n, None), depth + 1) for n in type(value).model_fields}
    return ADDRESS.sub("", repr(value))


class Evidence:
    def __init__(self, recorder: Any, path: str) -> None:
        self.recorder, self.path, self.turns, self.profile = recorder, Path(path), [], None
        wire.start_tape()
        atexit.register(self.save)

    def turn(self, turn: Any, input: Any) -> "Seen":
        seen = Seen(self.recorder, turn, input)
        self.turns.append(seen)
        return seen

    def save(self) -> None:
        turns = [s.told() for s in self.turns if len(s.turn.events) > 1 or s.failed]
        if not turns or self.path.exists():  # another graph in the same script already spoke
            return
        try:
            self.profile = self.profile or self.recorder.profile(root=os.getcwd())
        except ValueError:
            self.profile = None
        tape = wire.tape()
        if tape:
            tape.save()
        self.path.write_text(json.dumps({
            "turns": turns, "profile": self.profile, "outputs": list(self.recorder.outputs),
            "files": sorted({s["file"] for s in self.recorder.sources.values() if s.get("file")}),
            "missed": tape.missed if tape else [],
        }), encoding="utf-8")


class Seen:
    """One turn: what went in, the way it took, what the model was sent, and what came out."""

    def __init__(self, recorder: Any, turn: Any, input: Any) -> None:
        self.recorder, self.turn, self.input = recorder, turn, plain(input)
        self.final: Any = None
        self.failed = ""

    def chunk(self, chunk: Any, mode: Any) -> None:
        if isinstance(chunk, dict) and chunk.get("type") == "values" and "data" in chunk:
            self.final = chunk["data"]
        elif isinstance(mode, list) and isinstance(chunk, tuple) and len(chunk) > 1 and chunk[-2] == "values":
            if len(chunk) == 2 or not chunk[0]:  # not a subgraph's own values
                self.final = chunk[-1]
        elif mode == "values" and not isinstance(chunk, tuple):
            self.final = chunk

    def error(self, err: BaseException) -> None:
        if not isinstance(err, GeneratorExit):
            self.failed = f"{type(err).__name__}: {ADDRESS.sub('', str(err))[:300]}"

    def end(self, read_state: Any) -> None:
        if getattr(self.recorder.graph, "checkpointer", None):
            try:
                self.final = read_state()
            except Exception:
                pass
        self.final = plain(self.final) if self.final is not None else None

    async def aend(self, graph: Any, config: dict) -> None:
        state = None
        if getattr(graph, "checkpointer", None):
            try:
                state = (await graph.aget_state(config)).values
            except Exception:
                pass
        self.final = state if state is not None else self.final
        self.final = plain(self.final) if self.final is not None else None

    def told(self) -> dict:
        steps: dict[int, list[str]] = {}
        prompts = []
        for e in self.turn.events:
            if e.role == "node":
                steps.setdefault(e.step, []).append(e.node)
            prompts += [p.text for p in told_apart(e.prompts)]
        return {"conversation": self.turn.conversation, "input": self.input, "path": [sorted(steps[s]) for s in sorted(steps)],
                "prompts": sorted(prompts), "final": self.final, "failed": self.failed}


def told_apart(prompts: list) -> list:
    """LangChain sends its calls through httpx too: count each call once."""
    if any(p.via != "http" for p in prompts):
        return [p for p in prompts if p.via != "http"]
    return prompts
