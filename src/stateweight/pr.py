"""The verdict of ``stateweight prove`` as a pull request comment, and posting it.

Two halves on purpose. ``comment`` writes the text, in the process that ran the pull request's code. Posting needs a token, which that
process isn't given, so action.yml does it in a step of its own by running this file by itself: ``python -I pr.py comment.md``. That half uses
nothing but the standard library.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

DOCS = "https://github.com/Routask-Research/stateweight#what-a-proof-does-and-doesnt-show"
MARK = re.compile(r"<!-- stateweight:[\w./-]* -->")
LONGEST = 60_000  # GitHub takes 65,536 characters
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|DATABASE_URL", re.I)


# --------------------------------------------------------------------------
# Writing it
# --------------------------------------------------------------------------
def comment(verdict: dict | None, before: dict | None, after: dict | None, *, folder: str = "stateweight-report", trouble: str = "") -> str:
    """Markdown for a verdict from ``prove``, or for the reason there is none (``trouble``)."""
    from .fixes import human, waste_of

    lines = [f"<!-- stateweight:{re.sub(r'[^A-Za-z0-9_./-]', '-', folder)} -->"]
    if verdict is None:
        lines += ["### State Weight couldn't compare this pull request", "", _code(trouble, 1500), "", "This says nothing about the change itself."]
        return _finish(lines)
    turns = f"{verdict['same']} of {verdict['turns']} turns identical"
    if after is None:
        lines += [f"### {turns}: the new code doesn't get through", "", *(f"- {_code(p)}" for p in verdict["problems"][:12])]
        return _finish(lines)

    a, b = before["state"], after["state"]
    lines += [f"### {turns}, state {_change(a['size'], b['size'], 'lighter', 'heavier')}", ""]
    if verdict["proved"]:
        lines += ["Same answers, same way through the graph" + (f", same {verdict['prompts']} prompts to the model." if verdict["prompts"] else "."), ""]
    else:
        lines += ["What changed for the same input:", "", *(f"- {_code(p)}" for p in verdict["problems"][:12])]
        if len(verdict["problems"]) > 12:
            lines.append(f"- and {len(verdict['problems']) - 12} more")
        lines += ["", "If the change was meant to do this, that's fine: check that it's all here.", ""]
    rows = [("State per conversation", a["size"], b["size"], human),
            ("Saved per turn", before["storage"]["changed_per_turn"], after["storage"]["changed_per_turn"], human)]
    if before.get("prompts") and after.get("prompts"):
        rows.append(("Tokens sent per turn", before["prompts"]["per_turn"], after["prompts"]["per_turn"], "{:,}".format))
    lines += ["| | Before | This pull request | |", "|---|---:|---:|---:|"]
    lines += [f"| {name} | {show(x)} | {show(y)} | {_change(x, y, 'less', 'more')} |" for name, x, y, show in rows]
    lines.append(f"| Wasted | {waste_of(a)[2]:.0%} | {waste_of(b)[2]:.0%} | |")
    old, new = ({k["name"]: k["size"] for k in d["keys"]} for d in (before, after))
    moved = sorted((k for k in old.keys() | new.keys() if old.get(k) != new.get(k)), key=lambda k: (-abs(new.get(k, 0) - old.get(k, 0)), k))
    if moved:
        lines += ["", f"<details><summary>{len(moved)} key{'s' if len(moved) > 1 else ''} changed size</summary>", "", "| Key | Before | This pull request |", "|---|---:|---:|"]
        lines += [f"| {_code(k, 80)} | {human(old[k]) if k in old else 'new'} | {human(new[k]) if k in new else 'gone'} |" for k in moved[:30]]
        lines += [f"| and {len(moved) - 30} more | | |"] * (len(moved) > 30) + ["", "</details>"]
    limits = []
    if verdict["nodes_ran"] < verdict["nodes_total"]:
        limits.append(f"These turns reached {verdict['nodes_ran']} of {verdict['nodes_total']} steps. The rest wasn't tested.")
    if verdict["failing"]:
        limits.append(f"{verdict['failing']} turns fail the same way before and after, so they show nothing.")
    if verdict["varies"]:
        limits.append(f"Not compared, because it changes on every run by itself: {', '.join(_code(k, 80) for k in verdict['varies'][:8])}.")
    if not verdict["prompts"]:
        limits.append("No model calls were seen, so prompts weren't compared.")
    return _finish(lines + ([""] + [f"- {x}" for x in limits] if limits else []))


def _change(a: float, b: float, down: str, up: str) -> str:
    if not a:
        return "unchanged" if not b else "new"
    part = 1 - b / a
    return "unchanged" if a == b else f"{'<1' if abs(part) < .005 else format(abs(part), '.0%')[:-1]}% {down if part > 0 else up}"


def _code(text: str, longest: int = 400) -> str:
    """Text from the pull request's own code, as inline code: it can't mention people, link, or add HTML there."""
    text = " ".join(_clean(str(text)).replace("`", "'").replace("|", "¦").split())
    return f"`{text[:longest] + ('…' if len(text) > longest else '') or ' '}`"


def _clean(text: str) -> str:
    """Without the secrets this process was given. GitHub hides those in logs, but not in comments."""
    for value in sorted({v for k, v in os.environ.items() if SECRET.search(k) and len(v) >= 8}, key=len, reverse=True):
        text = text.replace(value, "***")
    return re.sub(r"\b(sk|pk|lsv2|gh[pousr]|github_pat|xox[a-z])[-_][\w-]{8,}", "***", text)


def _finish(lines: list[str]) -> str:
    return "\n".join([*lines, "", f"<sub>From replaying the same recorded turns on both versions, with State Weight. [What this does and doesn't show]({DOCS})</sub>", ""])


# --------------------------------------------------------------------------
# Posting it
# --------------------------------------------------------------------------
class Refused(Exception):
    pass


def _call(method: str, url: str, token: str, body: dict | None = None) -> object:
    request = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(), headers={
        "Accept": "application/vnd.github+json", "Content-Type": "application/json", "User-Agent": "stateweight", "X-GitHub-Api-Version": "2022-11-28"})
    request.add_unredirected_header("Authorization", f"Bearer {token}")  # never follows a redirect to another host
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            return json.loads(reply.read() or b"null")
    except urllib.error.HTTPError as err:
        raise Refused(f"GitHub answered {err.code}") from None
    except (urllib.error.URLError, TimeoutError, ValueError) as err:
        raise Refused(f"GitHub couldn't be reached: {err}") from None


def post(body: str, repo: str, number: int, token: str, api: str = "https://api.github.com") -> str:
    """Write the comment, or update the one from last time. Returns "posted" or "updated"."""
    mark = MARK.match(body)
    if not mark or len(body) > LONGEST:
        raise ValueError("that isn't a comment from stateweight")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not api.startswith("https://"):
        raise ValueError("GITHUB_REPOSITORY or GITHUB_API_URL doesn't look right")
    try:
        me = _call("GET", f"{api}/user", token)["login"]
    except Refused:
        me = None  # the token of a workflow has no user, and writes as a bot
    mine = lambda who: who.get("login") == me if me else who.get("type") == "Bot"  # noqa: E731
    for page in range(1, 31):
        found = _call("GET", f"{api}/repos/{repo}/issues/{number}/comments?per_page=100&page={page}", token)
        for c in found:
            if (c.get("body") or "").startswith(mark[0]) and mine(c.get("user") or {}):  # anyone could paste the mark into a comment of their own
                _call("PATCH", f"{api}/repos/{repo}/issues/comments/{int(c['id'])}", token, {"body": body})
                return "updated"
        if len(found) < 100:
            break
    _call("POST", f"{api}/repos/{repo}/issues/{number}/comments", token, {"body": body})
    return "posted"


def main(argv: list[str]) -> int:
    if not Path(argv[0]).is_file():
        print("::warning::stateweight didn't get as far as a verdict. See the step before this one.")
        return 0
    body = Path(argv[0]).read_text(encoding="utf-8")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(body)
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    number = (event.get("pull_request") or {}).get("number")
    token = os.environ.get("GITHUB_TOKEN")
    if not number or not token:
        print("stateweight: not a pull request, or no token, so the result is only in the job's summary")
        return 0
    try:
        print(f"stateweight: {post(body, os.environ['GITHUB_REPOSITORY'], int(number), token, os.environ.get('GITHUB_API_URL') or 'https://api.github.com')} the comment")
    except Refused as err:  # a pull request from a fork gets a token that can only read
        print(f"::warning::stateweight couldn't comment ({err}). The result is in the job's summary. "
              "Does the job have 'permissions: pull-requests: write'? Pull requests from forks never do.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
