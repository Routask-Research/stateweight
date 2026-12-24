"""Budgets, for tests and CI."""
from __future__ import annotations

import re

from .fixes import human, waste_of, waste_parts

_UNITS = {"": 1, "B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}


def size_of(text: int | float | str) -> int:
    if isinstance(text, (int, float)):
        return int(text)
    match = re.fullmatch(r"\s*([\d.]+)\s*([KMG]?B?)\s*", text, re.IGNORECASE)
    if not match:
        raise ValueError(f"{text!r} isn't a size: write it like 10KB")
    unit = match[2].upper()
    return int(float(match[1]) * _UNITS[unit if unit.endswith("B") or not unit else unit + "B"])


def share_of(text: float | str) -> float:
    if isinstance(text, str):
        return float(text.strip().rstrip("%")) / 100 if text.strip().endswith("%") else float(text)
    return float(text)


def listed(known) -> str:
    known = list(known)
    return f"It has {', '.join(known[:12])}" + (f" and {len(known) - 12} more" if len(known) > 12 else "")


def problems(data: dict, *, state=None, waste=None, keys: dict | None = None) -> list[str]:
    out = []
    if state is not None and data["state"]["max"] > size_of(state):
        out.append(f"the state reached {human(data['state']['max'])} (budget {human(size_of(state))})")
    share = waste_of(data["state"])[2]
    if waste is not None and share > share_of(waste):
        out.append(f"{share:.0%} of the state is wasted: {waste_parts(data['state'])} (budget {share_of(waste):.0%})")
    sizes = {k["name"]: k["max"] for k in data["keys"]}
    for key, limit in (keys or {}).items():
        if key not in sizes:  # it would always pass
            out.append(f"there's no key {key!r} in this measurement. {listed(sizes)}")
        elif sizes[key] > size_of(limit):
            out.append(f"`{key}` reached {human(sizes[key])} (budget {human(size_of(limit))})")
    return out
