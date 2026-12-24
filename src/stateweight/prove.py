"""Show that a change kept the graph's behaviour, by replaying the same turns on both versions.

Three runs of the project's measure.py:

1. the old code, recording what the model and other HTTP services answered;
2. the old code again, replaying them. Whatever differs from run 1 changes by itself (a clock,
   a random id), so it proves nothing either way and is left out, by name;
3. the new code, replaying them, compared with run 2.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import wire
from .fixes import human, names, waste_change
from .recorder import EVIDENCE

TIMEOUT = 900


TEMPLATE = '''from stateweight import weigh
from myapp.graph import graph  # your compiled graph, or the StateGraph

# outputs: keys only the caller reads
with weigh(graph, outputs=["answer"]) as app:
    for who in ("ana", "ben", "chloe"):
        for text in ("Hi", "Where is my order?", "Thanks"):
            app.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": who}})
    app.report("stateweight-report", root=".")'''


class CantProve(ValueError):
    """There's nothing to compare, through no fault of the change itself."""


def find_script(folder: Path, script: str) -> Path:
    """The script that prove and fix replay, or an error that says what it is and how to get one."""
    at = folder / script
    if at.exists():
        return at
    try:
        source = json.loads((folder / "profile.json").read_text(encoding="utf-8")).get("source") or {}
    except (OSError, ValueError):
        source = {}
    if source.get("kind") == "langsmith":
        raise CantProve(f"this map was read from LangSmith traces, so there's nothing here to replay. prove and fix run the graph itself, "
                        f"from a script that isn't here: {at}")
    raise CantProve(f"there's no {script} in {folder}. A measurement alone isn't enough: prove and fix run your graph again on the old and the new code, "
                    f"and {script} is the script that runs it. Save this as {at}, with your graph and a few real turns, and try again:\n\n{TEMPLATE}\n")


# --------------------------------------------------------------------------
# Comparing
# --------------------------------------------------------------------------
def leaves(value: Any, at: str = "") -> dict[str, Any]:
    if isinstance(value, dict) and value:
        return {k: v for name, item in value.items() for k, v in leaves(item, f"{at}.{name}" if at else name).items()}
    if isinstance(value, list) and value:
        return {k: v for i, item in enumerate(value) for k, v in leaves(item, f"{at}[{i}]").items()}
    return {at: value}


def differing(a: Any, b: Any) -> set[str]:
    a, b = leaves(a), leaves(b)
    return {k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]}


def _top(path: str) -> str:
    return path.split(".")[0].split("[")[0]


def compare(recorded: dict, control: dict, after: dict) -> dict:
    """The verdict on ``after``, turn by turn. ``control`` is the old code on the same tape."""
    outputs = set(control["outputs"])
    kept = lambda run: {k for t in run["turns"] for k in (t["final"] or {})}  # noqa: E731
    gone, added = kept(control) - kept(after), kept(after) - kept(control)
    problems: list[str] = []
    varies: set[str] = set()
    same = failing = 0
    if len(recorded["turns"]) != len(control["turns"]):
        raise CantProve("measure.py didn't run the same turns twice on the unchanged code")
    if len(control["turns"]) != len(after["turns"]):
        problems.append(f"measure.py ran {len(control['turns'])} turns before and {len(after['turns'])} after")
    if gone & outputs:
        problems.append(f"{names(sorted(gone & outputs))} should be returned to the caller, but {'is' if len(gone & outputs) == 1 else 'are'} gone")
    for n, (r, c, a) in enumerate(zip(recorded["turns"], control["turns"], after["turns"]), 1):
        if r["path"] != c["path"] or r["failed"] != c["failed"]:
            raise CantProve(f"turn {n} doesn't go the same way twice, even on the unchanged code"
                            + (f" ({c['failed'] or r['failed']})" if c["failed"] or r["failed"] else ""))
        if r["prompts"] != c["prompts"]:
            raise CantProve(f"turn {n} sends the model a different prompt each time, even on the unchanged code. "
                            "Is there a clock or a random id in it? Fix that value in measure.py and try again")
        if c["final"] is None and not c["failed"]:
            raise CantProve("the graph's final state can't be seen. Use invoke or ainvoke in measure.py, or give the graph a checkpointer")
        wrong = []
        drop = lambda state: {k: v for k, v in (state or {}).items() if k not in gone and k not in added}  # noqa: E731,B023
        own = differing(drop(r["final"]), drop(c["final"]))
        varies |= own
        if c["failed"]:
            failing += a["failed"] == c["failed"]
            if a["failed"] != c["failed"]:
                wrong.append(f"it failed before ({c['failed']}) and now {'fails differently: ' + a['failed'] if a['failed'] else 'works'}")
        elif a["failed"]:
            wrong.append(f"it fails: {a['failed']}")
        else:
            here = c["input"] if isinstance(c["input"], dict) else {"input": c["input"]}
            there = a["input"] if isinstance(a["input"], dict) else {"input": a["input"]}
            moved = {_top(k) for k in differing(here, there) - differing(r["input"] if isinstance(r["input"], dict) else {"input": r["input"]}, here)} - gone
            if moved:
                wrong.append(f"it was given a different {names(sorted(moved))}")
            if a["path"] != c["path"]:
                wrong.append("it took another way through the graph: " + " > ".join("+".join(s) for s in a["path"]))
            if a["prompts"] != c["prompts"]:
                wrong.append("the model was sent something different" if len(a["prompts"]) == len(c["prompts"])
                             else f"the model was called {len(a['prompts'])} times instead of {len(c['prompts'])}")
            changed = {_top(k) for k in differing(drop(c["final"]), drop(a["final"])) - own}
            if changed:
                wrong.append(f"{names(sorted(changed))} ended up different")
        if wrong:
            problems.append(f"turn {n} ({c['conversation']}): " + "; ".join(wrong))
        elif not c["failed"]:
            same += 1
    for miss in after["missed"]:
        if miss not in control["missed"]:
            problems.append(f"the new code asked for something the old code never did: {miss}")
    p = after["profile"] or {"runs": {"nodes_ran": 0, "nodes_total": 0}}
    if not same and not problems:
        raise CantProve("every turn fails, before and after, so there's nothing to compare")
    return {"proved": not problems, "turns": len(control["turns"]), "same": same, "failing": failing,
            "prompts": sum(len(t["prompts"]) for t in control["turns"]), "problems": problems,
            "varies": sorted({_top(v) for v in varies}), "gone": sorted(gone), "added": sorted(added),
            "nodes_ran": p["runs"]["nodes_ran"], "nodes_total": p["runs"]["nodes_total"]}


def describe(v: dict) -> str:
    """The verdict in words, including what it doesn't cover."""
    lines = []
    if v["proved"]:
        what = "same answers, same way through the graph" + (f", same {v['prompts']} prompts to the model" if v["prompts"] else "")
        lines.append(f"PROVED  {v['same']} of {v['turns']} turns identical: {what}.")
    else:
        lines.append(f"NOT PROVED  {v['same']} of {v['turns']} turns identical.")
        lines += [f"  - {p.replace('`', '')}" for p in v["problems"][:12]]
        if len(v["problems"]) > 12:
            lines.append(f"  - and {len(v['problems']) - 12} more")
    if v["gone"]:
        lines.append(f"  No longer in the state: {', '.join(v['gone'])}.")
    if v["added"]:
        lines.append(f"  New in the state: {', '.join(v['added'])}.")
    if v["failing"]:
        lines.append(f"  {v['failing']} turns fail the same way before and after, so they show nothing.")
    if v["varies"]:
        lines.append(f"  Parts of {', '.join(v['varies'])} change on every run by themselves, so those parts weren't compared.")
    if v["nodes_ran"] < v["nodes_total"]:
        lines.append(f"  These turns reached {v['nodes_ran']} of {v['nodes_total']} nodes. The rest wasn't tested.")
    if not v["prompts"]:
        lines.append("  No model calls were seen, so prompts weren't compared.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------
def run_once(tree: Path, script: Path, work: Path, name: str, replay: bool, timeout: int = TIMEOUT) -> dict:
    """Run measure.py inside ``tree`` and return its evidence."""
    out = work / f"{name}.json"
    out.unlink(missing_ok=True)
    ours = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, EVIDENCE: str(out), wire.TAPE: str(work / "tape"), wire.MODE: "replay" if replay else "record",
           "PYTHONPATH": os.pathsep.join(p for p in (ours, os.environ.get("PYTHONPATH")) if p), "PYTHONHASHSEED": "0",
           "PYTHONDONTWRITEBYTECODE": "1", "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false", "LANGCHAIN_TRACING": "false"}
    done = subprocess.run([sys.executable, "-m", "stateweight", "run", str(script)], cwd=tree, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if not out.exists():
        raise Crashed(f"{script.name} stopped: {_error(done.stderr) or 'it never ran the graph under weigh()'}")
    evidence = json.loads(out.read_text(encoding="utf-8"))
    if done.returncode:
        raise Crashed(f"{script.name} stopped: {_error(done.stderr) or f'exit code {done.returncode}'}")
    return evidence


def _error(stderr: str) -> str:
    """The line of a traceback that names the error, not the notes LangGraph adds below it."""
    lines = [line for line in (stderr or "").splitlines() if line.strip()]
    named = [line for line in lines if re.match(r"[A-Za-z_][\w.]*(: |$)", line)]
    return (named or lines or [""])[-1][:300]


class Crashed(CantProve):
    pass


def came_from(evidence: dict, tree: Path, elsewhere: Path) -> None:
    """Make sure the version under test is the one that ran, not an installed copy of the other."""
    tree, elsewhere = tree.resolve(), elsewhere.resolve()
    files = [Path(f).resolve() for f in evidence["files"]]
    stray = [f for f in files if f.is_relative_to(elsewhere) and not f.is_relative_to(tree)]
    if stray or not any(f.is_relative_to(tree) for f in files):
        shown = stray[0] if stray else files[0] if files else "an unknown place"
        raise CantProve(f"the graph's code was loaded from {shown}, not from the version being tested. "
                        "Is the project installed in this environment? measure.py should import it from the project's folder")


def git(where: Path, *args: str, check: bool = True) -> str:
    done = subprocess.run(["git", "-C", str(where), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and done.returncode:
        raise CantProve(f"git {args[0]}: {(done.stderr or done.stdout).strip()[:300]}")
    return done.stdout.strip()


@contextmanager
def checkout(root: Path, ref: str, branch: str | None = None) -> Iterator[tuple[Path, Path]]:
    """A separate copy of the project at ``ref``, and a private folder to work in. Both are
    removed afterwards; a new branch stays."""
    work = Path(tempfile.mkdtemp(prefix="stateweight-")).resolve()
    tree = work / "tree"
    top = Path(git(root, "rev-parse", "--show-toplevel")).resolve()
    try:
        git(top, "worktree", "add", *(["-b", branch] if branch else ["--detach"]), str(tree), ref)
        yield tree / root.resolve().relative_to(top), work
    finally:
        git(top, "worktree", "remove", "--force", str(tree), check=False)
        shutil.rmtree(work, ignore_errors=True)
        git(top, "worktree", "prune", check=False)


def place(folder: Path, root: Path, tree: Path) -> Path:
    """Put the measuring script, which git ignores, into a checkout. Returns its path there."""
    there = tree / folder.resolve().relative_to(root.resolve())
    there.mkdir(parents=True, exist_ok=True)
    for file in folder.glob("*.py"):
        shutil.copy2(file, there / file.name)
    return there


def baseline(tree: Path, script: Path, work: Path, elsewhere: Path) -> tuple[dict, dict]:
    recorded = run_once(tree, script, work, "recorded", replay=False)
    came_from(recorded, tree, elsewhere)
    try:
        return recorded, run_once(tree, script, work, "control", replay=True)
    except Crashed as err:
        raise CantProve(f"the unchanged code can't be replayed: {err}. Does it need a network service that isn't called through "
                        "httpx or requests? Give measure.py a fake for it") from None


def prove(root: Path, folder: Path, against: str = "HEAD", script: str = "measure.py") -> dict:
    """Compare the project as it is now with ``against``. Returns the verdict with both profiles."""
    root, folder = root.resolve(), folder.resolve()
    find_script(folder, script)
    with checkout(root, against) as (tree, work):
        there = place(folder, root, tree)
        recorded, control = baseline(tree, there / script, work, root)
        try:
            after = run_once(root, folder / script, work, "after", replay=True)
        except Crashed as err:
            return {"proved": False, "turns": len(control["turns"]), "same": 0, "failing": 0, "prompts": 0, "problems": [str(err)], "varies": [],
                    "gone": [], "added": [], "nodes_ran": 0, "nodes_total": 0, "before": control["profile"], "after": None}
        came_from(after, root, tree)
        return {**compare(recorded, control, after), "before": control["profile"], "after": after["profile"]}


def weights(before: dict, after: dict) -> str:
    a, b = before["state"], after["state"]
    return (f"State  {human(a['size'])} -> {human(b['size'])} a conversation\nWaste  {waste_change(a, b)}\n"
            f"Saved  {human(before['storage']['changed_per_turn'])} -> {human(after['storage']['changed_per_turn'])} a turn")
