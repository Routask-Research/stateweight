"""The pull request comment, and posting it to a stand-in for GitHub."""
import io
import json
import re
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
from test_prove import NO_DEBUG, change, project  # noqa: F401  (a small project with a graph and a measure.py)

from stateweight import pr
from stateweight.__main__ import main

HERE = Path(__file__).parent.parent
DATA = {"state": {"size": 28467, "waste": 24197, "repeated": 0}, "storage": {"changed_per_turn": 52838}, "prompts": {"per_turn": 3197},
        "keys": [{"name": "handbook", "size": 12390}, {"name": "messages", "size": 4000}]}
AFTER = {"state": {"size": 4198, "waste": 0, "repeated": 0}, "storage": {"changed_per_turn": 1740}, "prompts": {"per_turn": 3197}, "keys": [{"name": "messages", "size": 4000}]}
PROVED = {"proved": True, "turns": 10, "same": 10, "failing": 0, "prompts": 20, "problems": [], "varies": [], "gone": ["handbook"], "added": [], "nodes_ran": 6, "nodes_total": 7}


def test_the_headline_says_what_was_proved_and_how_much_lighter():
    said = pr.comment(PROVED, DATA, AFTER)
    assert "### 10 of 10 turns identical, state 85% lighter" in said and "same 20 prompts to the model" in said
    assert "| State per conversation | 27.8 KB | 4.1 KB | 85% less |" in said and "| Tokens sent per turn | 3,197 | 3,197 | unchanged |" in said and "| Wasted | 85% | 0% | |" in said
    assert "| `handbook` | 12.1 KB | gone |" in said and "reached 6 of 7 steps" in said and pr.MARK.match(said)


def test_a_change_in_behaviour_is_told_as_one():
    said = pr.comment({**PROVED, "proved": False, "same": 8, "problems": ["turn 3 (ana): `answer` ended up different", "turn 4 (ana): the model was sent something different"]}, DATA, {**AFTER, "state": {**DATA["state"], "size": 30000}})
    assert "### 8 of 10 turns identical, state 5% heavier" in said and "- `turn 3 (ana): 'answer' ended up different`" in said and "Same answers" not in said
    broken = pr.comment({**PROVED, "proved": False, "same": 0, "problems": ["measure.py stopped: KeyError: 'doc'"]}, DATA, None)
    assert "### 0 of 10 turns identical: the new code doesn't get through" in broken and "KeyError" in broken
    unsure = pr.comment(None, None, None, trouble="there's no measure.py here")
    assert "couldn't compare" in unsure and "no measure.py" in unsure and "identical" not in unsure


def test_text_from_the_code_cant_act_on_github_or_leak_a_secret(monkeypatch):
    monkeypatch.setenv("SHOP_API_KEY", "topsecretvalue")
    nasty = "@everyone `</code><img src=x onerror=1>` | see #1\n\n# Big [link](https://evil.example) topsecretvalue sk-abcdefghijkl1234"
    said = pr.comment({**PROVED, "proved": False, "problems": [nasty], "varies": [nasty]}, DATA, {**AFTER, "keys": [{"name": nasty, "size": 9}]})
    assert "topsecretvalue" not in said and "sk-abc" not in said
    outside = re.sub(r"`[^`\n]*`", "", said)                                   # inline code is shown as it is, and does nothing
    assert "@everyone" not in outside and "<img" not in outside and "evil" not in outside and "# Big" not in outside and said.count("`") % 2 == 0


class GitHub:
    """Answers like api.github.com, and remembers what it was asked."""

    def __init__(self, comments=(), user=None, refuse=None):
        self.comments, self.user, self.refuse, self.asked = list(comments), user, refuse, []

    def __call__(self, request, timeout):
        assert timeout and "Authorization" not in request.headers and request.unredirected_hdrs["Authorization"] == "Bearer t0ken"
        method, url, sent = request.get_method(), request.full_url, json.loads(request.data) if request.data else None
        self.asked.append((method, url, sent))
        if url.endswith("/user") and not self.user or self.refuse == method:
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO(b"{}"))
        if url.endswith("/user"):
            return io.BytesIO(json.dumps({"login": self.user}).encode())
        if method == "GET":
            page = int(url.split("page=")[-1])
            return io.BytesIO(json.dumps(self.comments[(page - 1) * 100:page * 100]).encode())
        return io.BytesIO(b"{}")

    wrote = property(lambda self: [(m, u.split("/repos/")[1]) for m, u, _ in self.asked if m != "GET"])


def at(github, monkeypatch, body=None):
    monkeypatch.setattr("urllib.request.urlopen", github)
    return pr.post(body or pr.comment(PROVED, DATA, AFTER), "acme/shop", 7, "t0ken")


def said_by(n, body, login="github-actions[bot]", kind="Bot"):
    return {"id": n, "body": body, "user": {"login": login, "type": kind}}


def test_it_posts_once_and_then_updates_the_same_comment(monkeypatch):
    body = pr.comment(PROVED, DATA, AFTER)
    first = GitHub([said_by(1, "Nice!", "ana", "User")])
    assert at(first, monkeypatch) == "posted" and first.wrote == [("POST", "acme/shop/issues/7/comments")] and first.asked[-1][2] == {"body": body}
    later = GitHub([said_by(n, "Nice!", "ana", "User") for n in range(120)] + [said_by(500, body)])      # on the second page
    assert at(later, monkeypatch) == "updated" and later.wrote == [("PATCH", "acme/shop/issues/comments/500")]


def test_it_leaves_comments_of_others_alone(monkeypatch):
    body = pr.comment(PROVED, DATA, AFTER)
    copied = GitHub([said_by(1, body, "mallory", "User"), said_by(2, pr.comment(PROVED, DATA, AFTER, folder="other"))])
    assert at(copied, monkeypatch) == "posted"
    personal = GitHub([said_by(1, body), said_by(2, body, "ana", "User")], user="ana")                    # a personal token writes as that person
    assert at(personal, monkeypatch) == "updated" and personal.wrote == [("PATCH", "acme/shop/issues/comments/2")]
    with pytest.raises(ValueError):
        at(GitHub(), monkeypatch, "just any text")


def run(monkeypatch, tmp_path, github, event, token="t0ken"):
    (tmp_path / "event.json").write_text(json.dumps(event))
    (tmp_path / "comment.md").write_text(pr.comment(PROVED, DATA, AFTER), encoding="utf-8")
    for k, v in {"GITHUB_EVENT_PATH": tmp_path / "event.json", "GITHUB_STEP_SUMMARY": tmp_path / "summary.md", "GITHUB_REPOSITORY": "acme/shop", "GITHUB_TOKEN": token}.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.delenv("GITHUB_API_URL", raising=False)
    monkeypatch.setattr("urllib.request.urlopen", github)
    return pr.main([str(tmp_path / "comment.md")])


def test_a_fork_cant_comment_but_still_gets_its_result(monkeypatch, tmp_path, capsys):
    assert run(monkeypatch, tmp_path, GitHub(refuse="POST"), {"pull_request": {"number": 7}}) == 0
    assert "::warning::" in capsys.readouterr().out and "85% lighter" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    quiet = GitHub()
    assert run(monkeypatch, tmp_path, quiet, {"ref": "refs/heads/main"}) == 0 and run(monkeypatch, tmp_path, quiet, {"pull_request": {"number": 7}}, token="") == 0
    assert quiet.asked == [] and pr.main([str(tmp_path / "missing.md")]) == 0


def test_prove_writes_the_comment(project, tmp_path, capsys):  # noqa: F811
    change(project, NO_DEBUG)
    out = tmp_path / "comment.md"
    assert main(["prove", "--root", str(project), "--markdown", str(out)]) == 0
    said = out.read_text(encoding="utf-8")
    assert re.search(r"### 6 of 6 turns identical, state \d\d% lighter", said) and "| `debug` |" in said and "gone" in said
    assert main(["prove", "--root", str(project), "--script", "nope.py", "--markdown", str(out)]) == 2
    assert "couldn't compare" in out.read_text(encoding="utf-8")


def test_the_action_keeps_the_token_from_the_code_it_runs():
    yaml = pytest.importorskip("yaml")
    steps = yaml.safe_load((HERE / "action.yml").read_text(encoding="utf-8"))["runs"]["steps"]
    prove, = [s for s in steps if "stateweight prove" in s["run"]]
    write, = [s for s in steps if "pr.py" in s["run"]]
    assert "token" not in json.dumps(prove).lower() and "GITHUB_TOKEN" in write["env"] and " -I " in write["run"]
    assert not [s["name"] for s in steps if "${{" in s["run"]]                    # what a pull request can name never becomes shell code


def test_the_half_with_the_token_needs_nothing_installed(tmp_path):
    done = subprocess.run([sys.executable, "-I", "-S", str(HERE / "src" / "stateweight" / "pr.py"), str(tmp_path / "none.md")], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0 and "didn't get as far" in done.stdout
