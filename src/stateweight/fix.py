"""``stateweight fix``: your own Claude Code makes the edit on a separate branch, and the edit
is only kept if ``prove`` shows the recorded turns still come out the same.

Claude gets to read and edit files, nothing else: no shell, no network tools, and no say in
whether it worked. Your working copy isn't touched. You merge the branch, or don't.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from . import money
from .fixes import human
from .prove import CantProve, Crashed, baseline, checkout, compare, describe, find_script, git, place, run_once
from .server import DENIED

KINDS = ("dead", "duplicate", "resave", "repeat")  # for the rest, "the turns came out identical" is the wrong test:
_PROMPT = "fixing it changes what the model sees, so replaying can't show it's safe. Fix it by hand and judge the answers"
WHY_NOT = {"growth": "trimming it changes what the graph remembers, so replaying can't show it's safe. Fix it by hand and judge the answers",
           "overlap": "whoever reads the one you drop gets another text, so replaying can't show it's safe. Fix it by hand and judge the answers",
           "idle": "these runs never read it, so replaying them can't show it's safe. Run turns that do read it first",
           "again": "what it costs is time, which a replay doesn't measure. Fix it by hand"}
TIMEOUT = 900
RULES = """
You are working in a separate checkout, on its own branch. Make the edit yourself, now.
- Change only what this problem needs, only in Python files, and leave {folder}/ alone.
- You can read and edit files, but not run anything. stateweight runs the project itself afterwards: it replays {turns} recorded turns \
and keeps your edit only if every turn takes the same steps, sends the model the same prompts and ends with the same answers.
- Look for every reader first. If the state really needs the key as it is, change nothing and say why.
- Prefer a fix that doesn't ask callers to pass anything new: load shared data where it's read, through a small cached function.
Finish with one or two plain sentences for the commit message: what you changed and why it's safe. Leave out what you couldn't run or check."""
RESHAPE = """
- The replay compares keys by name: one that keeps its name has to end each turn with the same value. So don't reshape {keys} in place. \
Put the new shape in a key with a new name, move every reader to it, and remove the old key. If something outside the graph needs the old key, change nothing and say so."""


def why_not(finding: dict) -> str:
    """Why ``fix`` leaves a finding alone when nobody asked for it by name."""
    if finding["kind"] in KINDS:
        return f"it makes little difference here. To fix it anyway: stateweight fix {finding['id']}"
    return WHY_NOT.get(finding["kind"], _PROMPT)


def preview(data: dict, ids: list[str] | None = None) -> str:
    """What each fix would change, worked out from the last measurement. Nothing is run or edited."""
    data = money.ready(data)
    known = {f["id"] for f in data["findings"]}
    if unknown := [i for i in ids or [] if i not in known]:
        raise ValueError(f"no finding called {', '.join(unknown)}. There {'is' if len(known) == 1 else 'are'}: {', '.join(sorted(known)) or 'none'}")
    size, keys, cost = data["state"]["size"], {k["name"]: k["size"] for k in data["keys"]}, data.get("cost")
    bill = money.dollars(cost) / cost["turns"] * 1000 if cost and money.dollars(cost) else None
    rows = [(f, less) for f, less in money.ranked(data) if not ids or f["id"] in ids]
    if not rows:
        return "There's nothing here that needs fixing."
    lines = [f"What {'this fix' if len(rows) == 1 else 'each fix'} would change, estimated from the last measurement. Nothing was run or edited."]
    for f, less in rows:
        lines.append(f"\n  [{f['id']}] {f['title'].replace('`', '')}")
        if f["left"] is None:
            lines.append("    Can't be estimated from these runs.")
            continue
        off = sum(keys[k] * (1 - share) for k, share in f["left"].items())
        lines.append(f"    State  {human(size)} -> {human(size - off)} a conversation" if human(size - off) != human(size) else f"    State  {'barely changes from' if off else 'stays'} {human(size)} a conversation")
        if f["kind"] == "resave" and f["saves"]:
            saved = data["storage"]["changed_per_turn"]
            lines.append(f"    Saved  {human(saved)} -> {human(max(saved - f['saves'], 0))} a turn")
        if bill is not None:
            after = f"{money.usd(bill)} -> {'at best ' if f['bill'] and f['bill'].get('most') else ''}{money.usd(max(bill - less, 0))}" if less and less >= .005 else None
            lines.append(f"    Bill   {after or ('effect unknown' if less is None else f'stays {money.usd(bill)}')}{'' if less is None else ' per 1,000 turns'}")
    return "\n".join(lines + (["\nThese overlap: fixing one makes the others smaller, so don't add them up."] if len(rows) > 1 else []))


def branch_name(root: Path) -> str:
    taken = set(git(root, "for-each-ref", "--format=%(refname:short)", "refs/heads/stateweight").splitlines())
    n = 1
    while f"stateweight/fix-{n}" in taken:
        n += 1
    return f"stateweight/fix-{n}"


def edit(claude: str, tree: Path, prompt: str, session: str | None, model: str | None) -> tuple[str, str | None]:
    args = [claude, "-p", "--output-format", "json", "--strict-mcp-config", "--tools", "Read,Grep,Glob,Edit,Write",
            "--permission-mode", "acceptEdits", "--allowedTools", "Read", "Grep", "Glob", "--disallowedTools", *DENIED]
    if session and re.fullmatch(r"[0-9a-fA-F-]{36}", session):
        args += ["--resume", session]
    if model:
        args += ["--model", model]
    done = subprocess.run(args, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=tree, timeout=TIMEOUT)
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError:
        raise CantProve(f"Claude Code gave no answer: {(done.stderr or done.stdout).strip()[:300]}") from None
    if reply.get("is_error"):
        raise CantProve(f"Claude Code stopped: {str(reply.get('result'))[:300]}")
    return str(reply.get("result", "")).strip(), reply.get("session_id")


def helped(finding: dict, before: dict, after: dict) -> str:
    """Empty if the finding is gone or at least halved, or what is still there."""
    left = next((f for f in after["findings"] if f["id"] == finding["id"]), None)
    if left and left["saves"] > finding["saves"] / 2:
        return f"nothing changed in how the turns came out, but the problem is still there: {left['detail']}"
    heavier = after["state"]["size"] - before["state"]["size"]
    return f"the state got {human(heavier)} heavier" if heavier > max(200, before["state"]["size"] * .02) else ""


def fix(root: Path, folder: Path, ids: list[str], *, script: str = "measure.py", tests: str | None = None, model: str | None = None,
        tries: int = 2, say: Callable[[str], None] = print, claude: str | None = None) -> dict:
    root, folder = root.resolve(), folder.resolve()
    find_script(folder, script)
    claude = claude or shutil.which("claude")
    if not claude:
        raise CantProve("this needs Claude Code on your PATH. Or make the edit yourself, then run: stateweight prove")
    dirty = [line for line in git(root, "status", "--porcelain", "--", "*.py").splitlines() if line]
    if dirty:
        raise CantProve(f"commit or stash your changes first, so the fix starts from them ({dirty[0].split()[-1]}{' and others' if len(dirty) > 1 else ''})")
    branch, commits = branch_name(root), []
    failed: list[dict] = []
    with checkout(root, "HEAD", branch) as (tree, work):
        there = place(folder, root, tree)
        say("Recording the turns on your code as it is, then replaying them as a check...")
        recorded, control = baseline(tree, there / script, work, root)
        first = compare(recorded, control, control)
        if tests:
            _tests(tests, tree, "your tests already fail before any change")
        before = now = control["profile"]
        known = {f["id"]: f for f in before["findings"]}
        unknown = [i for i in ids if i not in known]
        if unknown:
            raise CantProve(f"there's no {unknown[0]} here. This run found: {', '.join(known) or 'nothing'}")
        chosen = [known[i] for i in ids] if ids else [f for f in before["findings"] if f["kind"] in KINDS and f["severity"] != "low"]
        off = [f["id"] for f in chosen if f["kind"] not in KINDS]
        if off:
            raise CantProve(f"can't fix {off[0]}: {why_not(known[off[0]])}")
        verdict = first
        for finding in chosen:
            current = {f["id"]: f for f in now["findings"]}
            if finding["id"] not in current:
                say(f"\n{_title(finding)}\n  Already gone with the fixes above.")
                continue
            say(f"\n{_title(finding)}")
            kept, session, why = None, None, ""
            for attempt in range(1, tries + 1):
                rules = RULES.format(folder=folder.relative_to(root).as_posix(), turns=first["turns"])
                if finding["kind"] == "repeat":
                    rules += RESHAPE.format(keys=" or ".join(f"`{k}`" for k in finding["keys"]))
                problem = current[finding["id"]]["prompt"].rsplit("\n", 1)[0]  # its last line asks for a run, which is our job here
                ask = f"{problem}\n{rules}" if attempt == 1 or not session else (
                    f"That edit was undone, because {why}\nTry again from the original code, or change nothing if there's no safe way.")
                said, session = edit(claude, tree, ask, session, model)
                files = _changed(tree)
                if not files:
                    why = f"Claude left the code alone: {said[:300]}"
                    break
                place(folder, root, tree)  # whatever was edited, the measurement is the original one
                try:
                    if [f for f in files if not f.endswith(".py")]:
                        raise Crashed(f"it touched files that aren't Python: {', '.join(files)}")
                    after = run_once(tree, there / script, work, "after", replay=True)
                    verdict = compare(recorded, control, after)
                    why = "; ".join(verdict["problems"]) or helped(finding, now, after["profile"])
                    if not why and tests:
                        _tests(tests, tree, "the project's tests fail")
                except Crashed as err:
                    why = str(err)
                if not why:
                    kept = after["profile"]
                    break
                say(f"  Try {attempt}: undone. {why.replace('`', '')}")
                git(tree, "checkout", "--", ".")
                git(tree, "clean", "-fdq", "--", ".")
                place(folder, root, tree)
            if kept is None:
                failed.append({"id": finding["id"], "title": finding["title"], "why": why})
                if attempt < tries or not files:
                    say(f"  Not fixed. {why.replace('`', '')}")
                continue
            git(tree, "add", "--", *[str(p) for p in files])
            git(tree, "commit", "-q", "-m", f"{finding['title'].replace('`', '')}: {finding['fix']['title'][0].lower()}{finding['fix']['title'][1:]}\n\n"
                f"{said.split(chr(10) + chr(10))[0]}\n\nstateweight replayed {verdict['turns']} recorded turns: {verdict['same']} identical.\n"
                f"{_change(now, kept)}.")
            commits.append({"id": finding["id"], "title": finding["title"], "said": said, "files": files, "commit": git(tree, "rev-parse", "--short", "HEAD"),
                            "before": now["state"]["size"], "after": kept["state"]["size"]})
            before_it, now, final = now, kept, verdict
            say(f"  Kept: {verdict['same']} of {verdict['turns']} turns identical. {_change(before_it, kept)}. ({', '.join(files)})")
        verdict = final if commits else first
    if not commits:
        git(root, "branch", "-D", branch, check=False)  # ours, and empty
    picked, left = {f["id"] for f in chosen}, {f["id"] for f in now["findings"]}
    skipped = [{"id": f["id"], "title": f["title"], "why": why_not(f)} for f in before["findings"] if f["id"] in left - picked] if not ids else []
    return {**verdict, "branch": branch if commits else None, "fixes": commits, "failed": failed, "skipped": skipped, "before": before, "after": now, "words": describe(verdict)}


def _change(before: dict, after: dict) -> str:
    saved = [d["storage"]["changed_per_turn"] for d in (before, after)]
    return (f"State {human(before['state']['size'])} -> {human(after['state']['size'])} a conversation, "
            f"saved {human(saved[0])} -> {human(saved[1])} a turn")


def _title(finding: dict) -> str:
    return f"[{finding['id']}] {finding['title'].replace('`', '')}"


def _changed(tree: Path) -> list[str]:
    out = subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames", "--", "."],
                         capture_output=True, text=True, encoding="utf-8").stdout
    top = Path(git(tree, "rev-parse", "--show-toplevel"))
    return [Path(os.path.relpath(top / line[3:], tree)).as_posix() for line in out.split("\0") if line]


def _tests(command: str, tree: Path, trouble: str) -> None:
    done = subprocess.run(command, shell=True, cwd=tree, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT)
    if done.returncode:
        tail = (done.stdout + done.stderr).strip().splitlines()[-1:]
        raise Crashed(f"{trouble}: {tail[0] if tail else command}")
