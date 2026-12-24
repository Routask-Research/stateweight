import json
import threading
import urllib.error
import urllib.request

import pytest

from stateweight import server
from stateweight.server import ask, make_server, parse


@pytest.fixture
def site(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<head></head>")
    (tmp_path / "profile.json").write_text("{}")
    asked = []
    monkeypatch.setattr(server, "ask", lambda *a: asked.append(a) or {"answer": "ok", "keys": [], "session": None})
    s = make_server(tmp_path, tmp_path, 0, claude="claude")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}", asked
    s.shutdown()
    s.server_close()


def call(url, data=None, **headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers)) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_only_this_machine_and_only_the_map(site):
    url, asked = site
    status, page = call(url)
    token = json.loads(page.split("STATEWEIGHT_SERVER=")[1].split(";</script>")[0])["token"]
    body = b'{"question": "why?"}'
    assert status == 200
    assert call(url, Host="evil.test")[0] == 403 and call(url, Origin="http://evil.test")[0] == 403
    assert call(url + "/profile.json")[0] == 404 and call(url + "/../profile.json")[0] == 404
    assert call(url + "/api/ask", body)[0] == 403
    assert call(url + "/api/ask", body, **{"X-Stateweight-Token": "wrong"})[0] == 403
    assert not asked
    assert call(url + "/api/ask", b"[1]", **{"X-Stateweight-Token": token})[0] == 400
    assert call(url + "/api/ask", body, **{"X-Stateweight-Token": token})[0] == 200 and asked


def test_the_question_never_reaches_the_command_line(monkeypatch, tmp_path):
    seen = {}

    def run(args, input, **kwargs):
        seen.update(args=args, input=input)
        return type("Done", (), {"stdout": json.dumps({"result": '{"answer": "fine", "keys": ["kb", 3]}', "session_id": "s"}), "stderr": ""})

    monkeypatch.setattr(server.subprocess, "run", run)
    question = "--dangerously-skip-permissions & calc.exe"
    out = ask("claude", tmp_path, {"findings": []}, question, session="--model x")
    assert out == {"answer": "fine", "keys": ["kb"], "session": "s"}
    assert question in seen["input"] and not any("calc.exe" in a for a in seen["args"]) and "--resume" not in seen["args"]
    tools = seen["args"][seen["args"].index("--tools") + 1]
    assert tools == "Read,Grep,Glob"


def test_an_answer_that_is_not_json_is_still_shown():
    assert parse("Just words") == {"answer": "Just words", "keys": []}
