"""What model calls cost: list prices, the prices the user typed, and what each finding would take off the bill.

The page does the same sums again (see ``rates`` in viewer.html), since prices can be typed there. tests/test_money.py holds the two together."""
from __future__ import annotations

import math
import re

from .fixes import lighter

# Dollars per million tokens: input, read from the cache, output, and the prompt length above which the provider charges more.
# Standard tier. Writing to the cache is 1.25x input on every model here that charges for it.
SOURCES = "OpenAI's and Anthropic's price pages, read on 24 December 2026"
WRITE = 1.25
_LONG = 272_000
LIST: dict[str, tuple[float, float | None, float, int | None]] = {
    # https://developers.openai.com/api/docs/pricing
    "gpt-6.3-astra": (8, .4, 40, _LONG), "gpt-6.2-astra": (8, .4, 40, _LONG), "gpt-6-astra": (10, 1, 50, _LONG),
    "gpt-6.2-sol": (2, .1, 10, _LONG), "gpt-6.1-sol": (2, .1, 10, _LONG), "gpt-6-sol": (2, .2, 10, _LONG),
    "gpt-6.1-terra": (1, .05, 5, _LONG), "gpt-6-luna": (.1, .01, .5, _LONG),
    "gpt-5.6-sol": (5, .5, 30, _LONG), "gpt-5.6-terra": (2, .2, 12, _LONG), "gpt-5.6-luna": (.2, .02, 1.2, _LONG),
    "gpt-5.5": (5, .5, 30, _LONG), "gpt-5.5-pro": (30, None, 180, _LONG), "gpt-5.4": (2.5, .25, 15, _LONG), "gpt-5.4-pro": (30, None, 180, _LONG),
    "gpt-5.4-mini": (.75, .075, 4.5, None), "gpt-5.4-nano": (.2, .02, 1.25, None), "gpt-5.2": (1.75, .175, 14, None), "gpt-5.2-pro": (21, None, 168, None),
    "gpt-5.1": (1.25, .125, 10, None), "gpt-4.1": (2, .5, 8, None), "gpt-4.1-mini": (.4, .1, 1.6, None), "gpt-4o": (2.5, 1.25, 10, None), "gpt-4o-mini": (.15, .075, .6, None),
    # https://platform.claude.com/docs/en/about-claude/pricing (the 5-minute cache; writing to the 1-hour one costs 2x input)
    "claude-fable-5-2": (8, .2, 40, None), "claude-fable-5-1": (10, .25, 50, None), "claude-fable-5": (10, 1, 50, None),
    "claude-opus-5-6": (4, .2, 20, None), "claude-opus-5-5": (4, .2, 20, None), "claude-opus-5": (5, .5, 25, None),
    "claude-opus-4-8": (5, .5, 25, None), "claude-opus-4-7": (5, .5, 25, None), "claude-opus-4-6": (5, .5, 25, None), "claude-opus-4-5": (5, .5, 25, None),
    "claude-sonnet-5-6": (2, .1, 10, None), "claude-sonnet-5-5": (2, .1, 10, None), "claude-sonnet-5": (2, .2, 10, None),
    "claude-sonnet-4-6": (3, .3, 15, None), "claude-sonnet-4-5": (3, .3, 15, None),
    "claude-haiku-5-5": (.1, .01, .5, 100_000), "claude-haiku-4-5": (1, .1, 5, None),
}
STORAGE = ("dead", "duplicate", "idle", "resave", "repeat", "overlap")  # their fixes leave the prompts as they are
_TOKENS = ("in", "out", "cached", "stored")


def plain_name(model: str) -> str:
    """A model's name without the provider in front or the date behind."""
    return re.sub(r"-(\d{4}-\d\d-\d\d|\d{8}|latest)$", "", re.sub(r"^(openai|anthropic)/", "", model.lower()))


def listed(model: str) -> dict | None:
    """The list price of a model, by its exact name. A provider in front and a date behind don't matter; anything else is another model."""
    name = plain_name(model)
    if name not in LIST:
        return None
    into, read, out, long = LIST[name]
    return {"in": into, "read": read, "out": out, "long": long}


def clean(typed: object) -> dict[str, float]:
    """The usable part of what was typed for one model. Zero is a price for the cache, but for the rest it means nothing was typed."""
    row = typed if isinstance(typed, dict) else {}
    return {way: row[way] for way in ("in", "read", "write", "out") if type(row.get(way)) in (int, float) and math.isfinite(row[way])
            and (row[way] > 0 or way in ("read", "write") and row[way] == 0)}


def rates(model: str, typed: object = None) -> dict | None:
    """Dollars per million tokens. What was typed wins over the list. Without either, there is no price: it's never guessed.

    A cache rate nobody gave follows from the input price: written at 1.25x; read at the list's own discount, or at the full price if that's unknown."""
    mine, known = clean(typed), listed(model) or {}
    into = mine.get("in") or known.get("in")
    if not into:
        return None
    read = into * known["read"] / known["in"] if known.get("read") else into
    return {"in": into, "read": mine.get("read", read), "write": mine.get("write", into * WRITE), "out": mine.get("out") or known.get("out")}


def has_price(model: str, tokens: dict, typed: object = None) -> bool:
    r = rates(model, typed)
    return bool(r) and (not tokens["out"] or bool(r["out"]))


def priced(by: dict, typed: dict | None = None) -> float | None:
    """Dollars for tokens by model, or None if one of the models has no price. ``in`` includes what was cached and stored."""
    total = 0.0
    for model, t in by.items():
        if not any(t.get(k) for k in _TOKENS):
            continue
        r = rates(model, (typed or {}).get(model))
        if not r or not has_price(model, t, (typed or {}).get(model)):
            return None
        read, write = t.get("cached") or 0, t.get("stored") or 0
        total += (t["in"] - read - write) * r["in"] + read * r["read"] + write * r["write"] + t["out"] * (r["out"] or 0)
    return total / 1e6


def dollars(row: dict, typed: dict | None = None) -> float | None:
    """What a row of ``cost`` comes to: LangSmith's own price where it had one, and ours for the rest."""
    if not row["unpriced"]["calls"]:
        return row["cost"]
    rest = priced(row["unpriced"].get("by") or {"unknown": row["unpriced"]}, typed)
    return None if rest is None else row["cost"] + rest


def filled(cost: dict) -> dict:
    """The same costs, with the cached tokens of each unpriced model. Profiles written by 0.3.0 and before only have them for the whole row.
    There they're shared out by how much each model used the cache overall: exact for the total and for a row with one model, close for the rest."""
    use = {r["model"]: {k: r.get(k, 0) / (r["in"] or 1) for k in ("cached", "stored")} for r in cost["models"]}

    def fill(row: dict) -> dict:
        by = row["unpriced"].get("by") or ({"unknown": row["unpriced"]} if row["unpriced"]["calls"] else {})
        out = {m: {"in": t["in"], "out": t["out"], **({"longest": t["longest"]} if t.get("longest") else {})} for m, t in by.items()}
        for k in ("cached", "stored"):
            likely = {m: t["in"] * use.get(m, {}).get(k, 0) for m, t in by.items()}
            here = row.get(k, 0) * row["unpriced"]["in"] / (row["in"] or 1)
            for m, t in by.items():
                out[m][k] = t[k] if k in t else min(t["in"], here * likely[m] / (sum(likely.values()) or 1))
        return {**row, "unpriced": {**row["unpriced"], "by": out}}

    return {**fill(cost), **{group: [fill(r) for r in cost[group]] for group in ("nodes", "models", "chats")}}


def _models(row: dict) -> dict | None:
    """Tokens by model of all of a step's calls, or None if the profile doesn't say."""
    return row.get("by") or (row["unpriced"]["by"] if row["unpriced"]["calls"] == row["calls"] else None)


def bill(f: dict, data: dict) -> dict | None:
    """What fixing a finding would take off the model bill in these runs, as tokens by model, so that any price can be put on it.

    None: it can't be worked out from the measurements. Nothing in it: the fix changes what's stored, not what the model is sent."""
    cost = data.get("cost")
    if not cost:
        return None
    if f["kind"] == "overlap" and set(f["keys"]) <= {k["name"] for k in (data.get("prompts") or {}).get("keys", [])}:
        return None  # both are sent, so keeping one would shorten prompts by an amount nobody measured
    if f["kind"] in STORAGE:
        return {"usd": 0, "by": {}}
    nodes, by, usd = {n["node"]: n for n in cost["nodes"]}, {}, 0.0

    def add(model: str, **tokens: float) -> None:
        mine = by.setdefault(model, dict.fromkeys(_TOKENS, 0))
        for k, v in tokens.items():
            mine[k] += v

    if f["kind"] == "calls":
        n = nodes[f["nodes"][0]]
        part = n["repeated"] / n["calls"]
        usd = n["cost"] * part
        for m, t in n["unpriced"]["by"].items():
            add(m, **{k: t[k] * part for k in _TOKENS})
    elif f["kind"] == "cache":  # stored and read tokens billed as plain input instead
        for n in (nodes[i] for i in f["nodes"] if i in nodes):
            if (models := _models(n)) is None:
                return None
            for m, t in models.items():
                add(m, cached=t["cached"], stored=t["stored"])
    elif f["kind"] in ("resent", "prompt"):  # text billed as these steps' prompts are now, read from the cache instead
        for k in (k for k in data["prompts"]["keys"] if k["name"] in f["keys"]):
            again = (k["per_turn"] if f["kind"] == "prompt" else k["resent"]) * cost["turns"]
            at = {s["node"]: sum(x["tokens"] for x in s["keys"] if x["name"] == k["name"]) * s["calls"] for s in data["prompts"]["sites"]}
            for node, sent in at.items():
                if not sent or node not in nodes:
                    continue
                if (models := _models(nodes[node])) is None:
                    return None
                part = again * sent / sum(at.values()) / (nodes[node]["in"] or 1)
                for m, t in models.items():
                    add(m, cached=(t["cached"] - t["in"]) * part, stored=t["stored"] * part)
    else:
        return None
    return {"usd": usd, "by": by, "most": f["kind"] != "cache"}


def cut(f: dict, data: dict, typed: dict | None = None) -> float | None:
    """Dollars a finding's fix takes off 1,000 turns, or None if that isn't known."""
    b = f.get("bill")
    if b is None or dollars(data["cost"], typed) is None:
        return None
    rest = priced(b["by"], typed)
    return None if rest is None else max(b["usd"] + rest, 0) / data["cost"]["turns"] * 1000


def ranked(data: dict, typed: dict | None = None) -> list[tuple[dict, float | None]]:
    """Findings with what each one cuts, the most money first. Without prices they stay in order of storage."""
    order = {"high": 0, "medium": 1, "low": 2}
    rows = [(f, cut(f, data, typed)) for f in data["findings"]]
    return sorted(rows, key=lambda r: (-round(r[1] or 0, 2), r[1] is not None, order[r[0]["severity"]], -r[0]["saves"]))


def ready(data: dict) -> dict:
    """A profile with what's needed to put dollars on it and to preview its fixes. Works for profiles saved by older versions too."""
    if data.get("findings"):
        data = {**data, "findings": [{**f, "left": lighter(f, data)} for f in data["findings"]]}
    if not data.get("cost"):
        return data
    cost = filled(data["cost"])
    cost["list"] = {m: p for m in {*cost["unpriced"]["by"], *(r["model"] for r in cost["models"])} if (p := listed(m))}
    cost["list_from"] = SOURCES
    out = {**data, "cost": cost}
    return {**out, "findings": [{**f, "bill": bill(f, out)} for f in data["findings"]]}


def beyond(cost: dict) -> list[str]:
    """Models that were sent prompts long enough to be billed at a higher rate, which isn't counted here."""
    return [m for m, t in cost["unpriced"]["by"].items() if (p := listed(m)) and p["long"] and t.get("longest", 0) > p["long"]]


def usd(x: float) -> str:
    return f"${x:,.0f}" if x >= 100 else f"${x:.2f}" if x >= .1 or not x else f"${x:.2g}"
