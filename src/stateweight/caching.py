"""What a provider's prompt cache would do with the prompts that were recorded. No model is called.

A recording keeps the shape of each prompt and none of its text: numbered blocks with their lengths, where the same number
means the same text. That is all the cache rules look at, so the calls can be replayed as they were sent, without caching,
and with the text they share moved to the front.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Iterable, Iterator

from .money import plain_name, priced, usd

SOURCES = "OpenAI's and Anthropic's prompt caching guides, read on 24 December 2026"
PIECE = 40            # characters: shorter lines join the next one, so that a blank line isn't "the same text" everywhere
MOVES = 200           # characters: shorter blocks stay where they are, since nobody would move single phrases
MARKS = 4             # both providers write at most four entries for one request
ROLES = {"system": "system", "developer": "system", "human": "user", "user": "user", "tool": "tool", "function": "tool"}
CACHED = object()     # stands after the messages when the app asked for all of them to be cached (cache_control on the request itself)
_SALT = os.urandom(16)  # a digest only has to match within this process


# --------------------------------------------------------------------------
# Keeping the shape of a prompt
# --------------------------------------------------------------------------
def outline(sent: Any, tools: str = "") -> list[dict]:
    """Each content block of a prompt as {role, end, mark, pieces}. ``end``: it closes its message. ``mark``: the app asked for it to be cached."""
    out = [_part("tools", tools, True, False)] if tools else []
    for role, content, extra in _messages(sent):
        if content is CACHED:
            out[-1:] = [{**p, "mark": True} for p in out[-1:]]
            continue
        blocks = [*_blocks(content), *((t, False) for t in extra)]
        blocks = [(t, m) for t, m in blocks if t or m]
        out += [_part(role, text, i == len(blocks) - 1, mark) for i, (text, mark) in enumerate(blocks)]
    return out


def _messages(sent: Any) -> Iterator[tuple[str, Any, list[str]]]:
    import json

    for m in sent if isinstance(sent, (list, tuple)) else [sent]:
        if isinstance(m, (list, tuple)) and not (len(m) == 2 and isinstance(m[0], str) and m[0] in ROLES):
            yield from _messages(m)
        elif isinstance(m, (list, tuple)):
            yield ROLES[m[0]], m[1], []
        elif isinstance(m, dict):
            role = str(m.get("role") or m.get("type") or "user")
            calls = [json.dumps(m[k], ensure_ascii=False, default=str) for k in ("tool_calls", "function_call") if m.get(k)]
            yield ROLES.get(role, "user" if role == "text" else "model"), m.get("content", m.get("parts", m if role == "text" else m.get("output"))), calls
        elif m is CACHED:
            yield "", CACHED, []
        elif hasattr(m, "content"):  # a LangChain message
            yield ROLES.get(str(getattr(m, "type", "")), "model"), m.content, [
                json.dumps([c.get("name"), c.get("args")], ensure_ascii=False, default=str) for c in getattr(m, "tool_calls", None) or []]
        elif m:
            yield "user", str(m), []


def _blocks(content: Any) -> Iterator[tuple[str, bool]]:
    from .prompts import text_of

    for b in content if isinstance(content, (list, tuple)) else [content]:
        yield text_of(b), isinstance(b, dict) and bool(b.get("cache_control") or b.get("prompt_cache_breakpoint"))


def _part(role: str, text: str, end: bool, mark: bool) -> dict:
    # without the space after it: the last line of a history gets its line break only when the next one comes
    return {"role": role, "end": end, "mark": mark, "pieces": [(hashlib.blake2b(p.rstrip().encode("utf-8", "replace"), digest_size=12, key=_SALT).digest(), len(p)) for p in _pieces(text)]}


def _pieces(text: str) -> Iterator[str]:
    """Lines, and long lines by sentence. Cuts depend only on the text around them, so the same passage is cut the same way anywhere."""
    held = ""
    for line in re.findall(r"[^\n]*\n|[^\n]+$", text):
        for bit in [line] if len(line) <= 400 else re.findall(r".{40,400}?(?:[.!?;,}\]]\s+|$)|.{1,400}", line, re.S):
            held += bit
            if len(held) >= PIECE:
                yield held
                held = ""
    if held:
        yield held


def shape(calls: Iterable[dict]) -> dict:
    """The calls with their pieces joined into as few numbered blocks as possible: pieces that always come together are one block."""
    number: dict[bytes, int] = {}
    size: list[int] = []
    calls = [{**c, "parts": [{**p, "pieces": [_number(d, n, number, size) for d, n in p["pieces"]]} for p in c["parts"]]} for c in calls]
    after: dict[int, set] = {}
    before: dict[int, set] = {}
    for c in calls:
        for p in c["parts"]:
            row = [None, *p["pieces"], None]
            for a, b in zip(row, row[1:]):
                after.setdefault(a, set()).add(b)
                before.setdefault(b, set()).add(a)

    def joined(a: int | None, b: int | None) -> bool:
        return a is not None and b is not None and a != b and after[a] == {b} and before[b] == {a}

    blocks: dict[int, int] = {}
    sizes: list[int] = []
    for c in calls:
        for p in c["parts"]:
            heads = [b for a, b in zip([None, *p["pieces"]], p["pieces"]) if not joined(a, b)]
            for head in heads:
                if head not in blocks:
                    total, at = size[head], head
                    while len(after[at]) == 1 and joined(at, following := next(iter(after[at]))):
                        total, at = total + size[following], following
                    blocks[head] = len(sizes)
                    sizes.append(total)
            p["blocks"] = [blocks[h] for h in heads]
    flags = {"system": "s", "user": "u", "tool": "t", "model": "m", "tools": "d"}
    return {"sizes": sizes, "calls": [{**{k: v for k, v in c.items() if k != "parts"},
                                       "parts": [[flags[p["role"]] + "e" * p["end"] + "!" * p["mark"], *p["blocks"]] for p in c["parts"]]} for c in calls]}


def _number(digest: bytes, length: int, number: dict, size: list) -> int:
    if digest not in number:
        number[digest] = len(size)
        size.append(length)
    return number[digest]


# --------------------------------------------------------------------------
# The rules
# --------------------------------------------------------------------------
def rules(model: str) -> dict | None:
    """How a model's provider caches. None if stateweight doesn't know its rules: then nothing is claimed about it.

    ``ends``: writes up to the end of the latest user or tool message, by itself (OpenAI, GPT-5.6 and later). ``marks``: writes only where
    the app says so (Anthropic). ``auto``: reads whatever starts the same, and writing is free (OpenAI before that)."""
    name = plain_name(model)
    if m := re.match(r"gpt-(\d+)(?:\.(\d+))?(?![\d.])", name):
        version = int(m[1]), int(m[2] or 0)
        if version >= (5, 6):
            return {"how": "ends", "least": 1024, "lasts": 1800, "back": 20}
        return {"how": "auto", "least": 1024, "lasts": 1800, "step": 2048 if version == (5, 5) else 128}
    if re.match(r"o\d", name):
        return {"how": "auto", "least": 1024, "lasts": 1800, "step": 128}
    if name.startswith("claude-"):
        least = (4096 if re.search(r"opus-4-[56]|haiku-4-5", name) else 2048 if "opus-4-7" in name
                 else 1024 if name == "claude-sonnet-5" else 512 if re.search(r"(fable|opus|sonnet|haiku)-5(-\d)?$", name) else 1024)
        return {"how": "marks", "least": least, "lasts": 300, "back": 20}
    return None


class Cache:
    """What is stored, as paths through a tree of blocks. Two prompts that start the same share the path."""

    def __init__(self) -> None:
        self.paths: dict[tuple, int] = {}
        self.stored: dict[int, list[float]] = {}  # path: [readable from, until]

    def walk(self, start: int, blocks: Iterable[int]) -> int:
        for b in blocks:
            start = self.paths.setdefault((start, b), len(self.paths) + 1)
        return start

    def has(self, path: int, now: float) -> bool:
        return path in self.stored and self.stored[path][0] <= now <= self.stored[path][1]

    def keep(self, path: int, ready: float, until: float) -> None:
        known = self.stored.get(path)
        self.stored[path] = [min(known[0], ready), max(known[1], until)] if known and known[1] >= ready else [ready, until]


def _replay(call: dict, spans: list[dict], rule: dict, cache: Cache, root: int) -> tuple[float, float]:
    """(tokens read, tokens written) for one call. ``spans`` are its parts with where they end, in tokens."""
    at, path, place = 0.0, root, []
    for s in spans:
        path, at = cache.walk(path, s["blocks"]), at + s["tokens"]
        place.append((path, at))
    now, ready = call["now"], call["ready"]
    if rule["how"] == "auto":
        read, path, at = 0.0, root, 0.0
        steps = []
        for s in spans:
            for b, tokens in zip(s["blocks"], s["each"]):
                path, at = cache.walk(path, [b]), at + tokens
                steps.append((path, at))
        for path, at in steps:
            if not cache.has(path, now):
                break
            read = at
        for path, _ in steps:
            cache.keep(path, ready, ready + rule["lasts"])
        return (read // rule["step"] * rule["step"] if read >= rule["least"] else 0.0), 0.0
    marks = [i for i, s in enumerate(spans) if s["mark"]][:MARKS]
    look = {i - n for i in marks for n in range(rule["back"])} if rule["how"] == "marks" else set(marks)
    if rule["how"] == "ends" and not call.get("explicit"):
        ends = [i for i, s in enumerate(spans) if s["end"] and (s["role"] == "u" or s["role"] == "t" and (i + 1 == len(spans) or spans[i + 1]["role"] != "t"))]
        first = [i for i, s in enumerate(spans) if s["end"] and s["role"] == "s" and all(x["role"] in "sd" for x in spans[:i])]
        marks += (ends or first)[-1:]
        look |= {*ends[-rule["back"] - 1:], *first[-1:], *marks}
    look = {i for i in look if i >= 0 and place[i][1] >= rule["least"]}
    marks = [i for i in marks if place[i][1] >= rule["least"]]
    found = max((i for i in look if cache.has(place[i][0], now)), key=lambda i: place[i][1], default=None)
    read = place[found][1] if found is not None else 0.0
    if found is not None:
        cache.keep(place[found][0], now, now + rule["lasts"])
    for i in marks:
        cache.keep(place[i][0], ready, ready + rule["lasts"])
    return read, max([place[i][1] - read for i in marks], default=0.0) if marks else 0.0


# --------------------------------------------------------------------------
# The scenarios
# --------------------------------------------------------------------------
def _spans(call: dict, sizes: list[int]) -> list[dict]:
    chars = sum(sizes[b] for p in call["parts"] for b in p[1:]) or 1
    rate = call["in"] / chars
    return [{"role": p[0][0], "end": "e" in p[0], "mark": "!" in p[0], "blocks": p[1:], "each": (each := [sizes[b] * rate for b in p[1:]]), "tokens": sum(each)}
            for p in call["parts"]]


def _arrange(calls: list[dict], sizes: list[int]) -> list[list[tuple[int, int]]]:
    """For each call, the blocks to send first, with how many calls share each at that point.

    Like laying out folders: put first what is worth the most to share, split the calls into those that have it and those that don't, and go on in each."""
    holders: dict[int, int] = {}  # block: the calls that send it, as bits
    order: dict[int, int] = {}
    for i, c in enumerate(calls):
        for b in dict.fromkeys(b for p in c["parts"] if p[0][0] != "d" for b in p[1:]):
            if sizes[b] >= MOVES:
                holders[b] = holders.get(b, 0) | 1 << i
                order.setdefault(b, len(order))
    fronts: list[list[tuple[int, int]]] = [[] for _ in calls]
    groups: dict[Any, int] = {}
    for i, c in enumerate(calls):
        groups[c["group"]] = groups.get(c["group"], 0) | 1 << i
    todo = [(mine, [b for b in holders if (holders[b] & mine).bit_count() > 1]) for mine in groups.values()]
    while todo:
        mine, blocks = todo.pop()
        have: dict[int, list[int]] = {}
        for b in blocks:
            if (held := holders[b] & mine).bit_count() > 1:
                have.setdefault(held, []).append(b)
        if not have:
            continue
        best = max(have, key=lambda h: (h.bit_count() - 1) * sum(sizes[b] for b in have[h]))
        best = max((h for h in have if h & best == best), key=int.bit_count)  # what even more calls share goes before it: a history stays in order
        chosen = sorted(have.pop(best), key=order.get)
        for i in range(len(calls)):
            if best >> i & 1:
                fronts[i] += [(b, best.bit_count()) for b in chosen]
        left = [b for bs in have.values() for b in bs]
        todo += [(best, left), (mine & ~best, left)]
    return fronts


def _shared_first(calls: list[dict], sizes: list[int]) -> list[dict]:
    """The same calls with the text that several of them send moved to the front, and marked where it ends.

    Tool descriptions stay in front of it, where providers put them. Text a prompt repeats inside itself moves once."""
    out = []
    for c, front in zip(calls, _arrange(calls, sizes)):
        drops = [(front[i][1] - front[i + 1][1], i) for i in range(len(front) - 1) if front[i][1] > front[i + 1][1]]  # fewer calls share what follows
        marked = {*(i for _, i in sorted(drops, reverse=True)[:MARKS - 1]), len(front) - 1}
        left, rest = {b for b, _ in front}, []
        for p in c["parts"]:
            kept = [p[0].replace("!", "")]
            for b in p[1:]:
                if p[0][0] != "d" and b in left:
                    left.discard(b)
                else:
                    kept.append(b)
            rest.append(kept)
        out.append({**c, "explicit": True, "parts": [p for p in rest if p[0][0] == "d"] + [["se" + "!" * (i in marked), b] for i, (b, _) in enumerate(front)]
                    + [p for p in rest if p[0][0] != "d" and len(p) > 1]})
    return out


def _run(calls: list[dict], sizes: list[int], cached: bool = True) -> list[dict]:
    cache, done = Cache(), []
    for c in calls:
        rule = rules(c["model"])
        read = written = 0.0
        if rule and (cached or rule["how"] == "auto"):  # free caching has no reason to be turned off
            read, written = _replay(c, _spans(c, sizes), rule, cache, cache.walk(0, [("group", c["group"])]))
        done.append({"in": c["in"], "out": c["out"], "cached": min(read, c["in"]), "stored": min(written, c["in"] - min(read, c["in"]))})
    return done


def simulate(data: dict, typed: dict | None = None, model: str | None = None, apart: bool = False) -> dict:
    """Replay a profile's calls under four treatments of the cache. ``model`` prices them as if that model had answered every call.
    ``apart`` lets no turn use what another turn stored."""
    found = data.get("replay")
    if not found or not found["calls"]:
        raise ValueError("this measurement doesn't say in which order its prompts put their text. Measure again with this version of stateweight")
    sizes, calls = found["sizes"], []
    timed = all(c.get("at") is not None for c in found["calls"])
    for i, c in enumerate(sorted(found["calls"], key=lambda c: c["at"]) if timed else found["calls"]):
        now = c["at"] if timed else float(i) / 1000
        name = model or c["model"]
        calls.append({**c, "model": name, "group": (name, c["turn"] if apart else None), "now": now, "ready": now + (c.get("seconds") or 0) if timed else now})
    turns = data["runs"]["turns"]
    rows = {"sent": _run(calls, sizes), "off": _run(calls, sizes, cached=False), "first": _run(_shared_first(calls, sizes), sizes)}
    billed = all(c.get("cached") is not None or c.get("stored") is not None for c in calls) and not model
    if billed:
        rows = {"billed": [{"in": c["in"], "out": c["out"], "cached": c.get("cached") or 0, "stored": c.get("stored") or 0} for c in calls], **rows}

    def total(done: list[dict]) -> dict:
        by: dict[str, dict] = {}
        for c, d in zip(calls, done):
            mine = by.setdefault(c["model"], dict.fromkeys(d, 0))
            for k, v in d.items():
                mine[k] += v
        spent = priced(by, typed)
        return {"read": round(sum(d["cached"] for d in done)), "written": round(sum(d["stored"] for d in done)), "dollars": None if spent is None else spent / turns * 1000}

    steps: dict[str, dict] = {}
    now_is = rows["billed" if billed else "sent"]
    for c, was, new in zip(calls, now_is, rows["first"]):
        a, b = (priced({c["model"]: d}, typed) for d in (was, new))
        mine = steps.setdefault(c["node"], {"node": c["node"], "before": 0.0, "after": 0.0, "calls": 0})
        mine["calls"] += 1
        if a is not None and b is not None:
            mine["before"], mine["after"] = mine["before"] + a / turns * 1000, mine["after"] + b / turns * 1000
    return {"turns": turns, "calls": len(calls), "tokens": sum(c["in"] for c in calls), "counted": all(c.get("counted") for c in calls), "timed": timed, "apart": apart,
            "models": sorted({c["model"] or "unknown" for c in calls}), "unknown": sorted({c["model"] or "unknown" for c in calls if not rules(c["model"])}),
            "scenarios": {k: total(v) for k, v in rows.items()}, "steps": sorted(steps.values(), key=lambda s: s["after"] - s["before"])}


LABELS = {"billed": "As billed", "sent": "As sent, replayed", "off": "Without paid caching", "first": "Shared text first, at best"}


def describe(r: dict) -> str:
    s = r["scenarios"]
    base = s["billed" if "billed" in s else "sent"]
    lines = [f"Prompt caching, worked out from {r['calls']} recorded calls ({r['tokens']:,} tokens). No model was called.", "",
             f"  {'':<26}{'read back':>12}{'written':>12}{'per 1,000 turns':>18}"]
    for name, row in s.items():
        money = "no price" if row["dollars"] is None else f"${row['dollars']:,.2f}"
        change = f"{row['dollars'] / base['dollars'] - 1:+.0%}" if row is not base and base["dollars"] and row["dollars"] is not None else ""
        lines.append(f"  {LABELS[name]:<26}{row['read']:>12,}{row['written']:>12,}{money:>18}{change:>7}".rstrip())
    known = {k: v["dollars"] for k, v in s.items() if v["dollars"] is not None and k in ("off", "first")}
    if base["dollars"] and known:
        best = min(known, key=known.get)
        less = base["dollars"] - known[best]
        what = {"off": "turn paid caching off", "first": "put the shared text first, and mark where it ends"}[best]
        lines += ["", f"  Before {usd(base['dollars'])}, after {'at best ' if best == 'first' else ''}{usd(known[best])}: {what}, for {less / base['dollars']:.0%} less." if less >= base["dollars"] * .01
                  else "  Before and after are about the same: caching has nothing worth changing here."]
        if best == "first" and less >= base["dollars"] * .01:
            lines += [f"    {x['node']}: {usd(x['before'])} -> {usd(x['after'])}" for x in r["steps"][:5] if x["before"] - x["after"] >= .01 * less]
    if "billed" in s and base["dollars"] and s["sent"]["dollars"]:
        lines += ["", f"  Check: replaying the prompts as they were sent comes within {abs(s['sent']['dollars'] / base['dollars'] - 1):.1%} of the bill."]
    lines += ["", f"  An estimate, from {SOURCES}, at list prices.",
              "  \"At best\" knows every later call and marks up to four places. A simpler order gets part of it.",
              "  Moving text can change answers: compare them before you keep it."]
    if not r["counted"]:
        lines.append("  Tokens are estimated at 4 characters each, because some replies didn't say how many they used.")
    lines.append("  Each turn is on its own: none uses what another one stored." if r["apart"] else
                 "  Turns can use what earlier ones stored, " + ("if they came soon enough after them, as recorded." if r["timed"] else "as if they came right after each other.")
                 + " --apart shows each turn on its own.")
    if r["unknown"]:
        lines.append(f"  No cache rules known for {', '.join(r['unknown'])}: counted without caching. --model shows another model's.")
    return "\n".join(lines)
