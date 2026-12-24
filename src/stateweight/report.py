"""Write the map and the terminal summary."""
from __future__ import annotations

import base64
import json
import os
from importlib import resources
from pathlib import Path

from .fixes import human, waste_of, waste_parts
from .money import SOURCES, beyond, dollars, ranked, ready, usd

NOTES = "notes.json"


def summary(data: dict, price: float | None = None) -> str:
    s, r = data["state"], data["runs"]
    share = waste_of(s)[2]
    lines = [f"{data['project']['name']}: {human(s['size'])} of state per conversation, {share:.0%} wasted" + (f" ({waste_parts(s)})" if share else ""),
             f"  measured over {r['turns']} turns in {r['conversations']} conversations, {r['nodes_ran']} of {r['nodes_total']} nodes"
             + (f"; {r['failed']} turns failed part-way" if r["failed"] else ""), ""]
    source = data.get("source") or {}
    if source.get("kind") == "langsmith":
        lines[1:2] = [lines[1].replace("measured over", "read from LangSmith:"),
                      "  sizes come from the traces; " + ("who reads each key is worked out from the code" if source["code"] else "who reads each key is unknown")]
    width = max(len(k["name"]) for k in data["keys"])
    top = max(k["size"] for k in data["keys"]) or 1
    words = {"dead": "nobody reads it", "idle": "not read in these runs", "unknown": "readers unknown", "output": "returned", "read": ""}
    for k in data["keys"][:15]:
        said = words[k["status"]] or ("same in every conversation" if k["shared"] and k["same_in"] == k["conversations"]
                                      else "shared by several conversations" if k["shared"] else "")
        lines.append(f"  {k['name']:<{width}}  {human(k['size']):>8}  {'#' * max(1, round(24 * k['size'] / top)):<24}  {said}".rstrip())
    if len(data["keys"]) > 15:
        lines.append(f"  and {len(data['keys']) - 15} smaller keys")
    sent = data.get("prompts")
    if sent:
        about = "" if sent["counted"] else "about "
        lines += ["", f"  Sent to the model: {about}{sent['per_turn']:,} tokens a turn, in {sent['calls']} calls"
                  + (f". At ${price:g} per million, ${sent['per_turn'] * price / 1000:,.2f} per 1,000 turns" if price else "")]
        for k in sent["keys"][:6]:
            lines.append(f"  {k['name']:<{width}}  {k['share']:>7.0%}   " + ("the same in every call" if k["same"] else "grows every turn" if k["grows"] else ""))
        lines.append(f"  {'(not from state)':<{width}}  {sent['rest_share']:>7.0%}   instructions, tool descriptions and text made on the way")
    data = ready(data)
    cost = data.get("cost")
    spent = dollars(cost) if cost else None
    if spent:
        dear = max(cost["nodes"], key=dollars)
        lines += ["", f"  Cost: ${spent / r['turns'] * 1000:,.2f} per 1,000 turns, ${spent / r['conversations'] * 1000:,.2f} per 1,000 conversations"
                  f"; {dollars(dear) / spent:.0%} of it in {dear['node']}"]
        if cost["unpriced"]["calls"]:
            lines.append(f"  at list prices ({SOURCES}), with cached tokens at their own rates")
        if long := beyond(cost):
            lines.append(f"  {', '.join(long)} got prompts so long that the provider charges more, which isn't counted here")
    if data["findings"]:
        lines.append("")
        for f, less in ranked(data):
            about = "up to " if less and f["bill"].get("most") else ""
            lines.append(f"  [{f['severity']}] {f['title'].replace('`', '')}" + (f": cuts {about}{usd(less)} per 1,000 turns" if less and less >= .005 else ""))
    if data.get("enough"):
        gaps = [c for c in data["enough"]["checks"] if c["level"] != "good"]
        lines += ["", f"  Is this enough? {data['enough']['words']}."] + [f"    {c['title'].replace('`', '')}" for c in gaps]
    return "\n".join(lines)


def with_notes(data: dict, notes: dict) -> tuple[dict, list[str]]:
    """Add what an agent (or you) wrote after reading the code. Returns the problems found too."""
    data, problems = json.loads(json.dumps(data)), []
    data["project"].update({k: str(v) for k, v in (notes.get("project") or {}).items() if k in ("name", "summary")})
    for group, field, allowed in (("keys", "name", ("label", "summary")), ("nodes", "id", ("label", "summary")),
                                  ("findings", "id", ("note",))):
        known = {x[field]: x for x in data[group]}
        for name, extra in (notes.get(group) or {}).items():
            if name not in known:
                problems.append(f"{group}: there's no {name!r} in this profile")
                continue
            known[name].update({k: str(v) for k, v in extra.items() if k in allowed})
    names = {k["name"] for k in data["keys"]}
    for h in notes.get("hypotheticals") or []:
        if not h.get("question") or not h.get("answer"):
            problems.append("hypotheticals: each one needs a question and an answer")
            continue
        unknown = [k for k in h.get("keys", []) if k not in names]
        if unknown:
            problems.append(f"hypotheticals: unknown keys {unknown}")
        data["hypotheticals"].append({"question": str(h["question"]), "answer": str(h["answer"]),
                                      "keys": [k for k in h.get("keys", []) if k in names], "source": "agent"})
    return data, problems


def write(data: dict, path: str | os.PathLike = "stateweight-report") -> Path:
    """Save a new measurement and its map. The measurement it replaces is kept to compare with."""
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".gitignore").write_text("*\n", encoding="utf-8")
    current = folder / "profile.json"
    if current.exists():
        current.replace(folder / "previous.json")
    current.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return build(folder)[0]


def record(after: dict, before: dict, proof: dict, path: str | os.PathLike) -> Path:
    """Save a proved (or disproved) change: the new measurement, the old one, and the verdict."""
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".gitignore").write_text("*\n", encoding="utf-8")
    (folder / "previous.json").write_text(json.dumps(before, indent=1), encoding="utf-8")
    (folder / "profile.json").write_text(json.dumps({**after, "proof": proof}, indent=1), encoding="utf-8")
    return build(folder)[0]


def build(path: str | os.PathLike = "stateweight-report") -> tuple[Path, list[str]]:
    """Redraw ``index.html`` from profile.json, notes.json and previous.json."""
    folder = Path(path)
    data = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
    problems: list[str] = []
    if (folder / NOTES).exists():
        data, problems = with_notes(data, json.loads((folder / NOTES).read_text(encoding="utf-8")))
    if (folder / "previous.json").exists():
        before = json.loads((folder / "previous.json").read_text(encoding="utf-8"))
        about = lambda d: (d["project"]["name"], (d.get("source") or {}).get("kind", "run"))  # noqa: E731
        if about(before) == about(data):  # another project's numbers aren't a before
            data["before"] = before["state"]
    out = folder / "index.html"
    out.write_text(html(data), encoding="utf-8")
    return out, problems


def start_page() -> str:
    """What `stateweight open` shows before anything was measured: the same look, and the Connect window."""
    page = html({})
    return page[:page.index("<body>")] + "<body class=\"start\">" + page[page.index("<!--CONNECT-->"):page.index("<!--/CONNECT-->")] + "</body></html>"


def html(data: dict) -> str:
    assets = resources.files("stateweight") / "assets"
    fonts = "".join(
        f'@font-face{{font-family:"{family}";font-weight:100 900;src:url(data:font/woff2;base64,'
        f"{base64.b64encode((assets / 'fonts' / file).read_bytes()).decode()}) format(\"woff2\")}}"
        for family, file in (("Inter", "inter-latin-wght-normal.woff2"), ("JetBrains Mono", "jetbrains-mono-latin-wght-normal.woff2")))
    page = (assets / "viewer.html").read_text(encoding="utf-8")
    data = {k: v for k, v in data.items() if k != "replay"}  # only the simulator needs it
    safe = json.dumps(ready(data), separators=(",", ":")).replace("<", "\\u003c")  # can't close the <script> tag
    return page.replace("/*FONTS*/", fonts, 1).replace("/*DATA*/", safe, 1)
