"""Connecting from the page. Above all: where the key goes, and where it doesn't."""
import json
import threading
import time

import pytest
from test_langsmith import CODE, SECRET, Server, serve, shop  # noqa: F401  (fixtures)
from test_server import call

from stateweight import connect
from stateweight.connect import Connection, place
from stateweight.langsmith import LangSmithError
from stateweight.server import make_server


@pytest.fixture
def page(shop, serve, tmp_path, monkeypatch):  # noqa: F811
    """(ask the server something, the fake LangSmith, the folder the map goes in, the page's address)"""
    smith = serve(shop[1])
    for name in ("LANGSMITH_API_KEY", "LANGSMITH_ENDPOINT"):
        monkeypatch.delenv(name)
    folder = tmp_path / "report"
    monkeypatch.undo()
    s = make_server(folder, shop[0], 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_address[1]}"
    token = json.loads(call(url)[1].split("STATEWEIGHT_SERVER=")[1].split(";</script>")[0])["token"]

    def ask(what, **body):
        status, reply = call(f"{url}/api/langsmith/{what}", json.dumps(body).encode(), **{"X-Stateweight-Token": token})
        replies.append(reply)
        return status, json.loads(reply)
    replies = ask.replies = []
    yield ask, smith, folder, url
    s.shutdown()
    s.server_close()


def finish(ask):
    for _ in range(200):
        job = ask("status")[1]
        if job["state"] not in ("reading", "measuring"):
            return job
        time.sleep(.05)
    raise AssertionError(job)


def test_from_a_key_to_a_map(page):
    ask, smith, folder, url = page
    assert "cx-title" in call(url)[1] and not folder.exists()  # nothing measured yet: the page starts with Connect
    assert "${start ? OTHER : ''}" in call(url)[1] and "stateweight scan path/to/project" in call(url)[1]  # and says how to start without LangSmith
    status, link = ask("connect", key=" good-key ", endpoint=smith.url)
    assert status == 200 and [w["name"] for w in link["workspaces"]] == ["Dev", "Empty"] and link["workspace"] == "w1"
    assert [p["name"] for p in link["projects"]] == ["shop-dev"]
    assert ask("projects", workspace="w2")[1]["projects"] == [] and ask("projects", workspace="w1")[1]["projects"]
    assert ask("projects", workspace="somebody-else")[0] == 400
    assert ask("code")[1]["graphs"] == [{"file": "graph.py", "steps": 3}]
    assert ask("resume")[1]["workspace"] == "w1"
    assert ask("read", project="shop-dev", since="30d", turns=100)[0] == 200
    job = finish(ask)
    assert job["state"] == "done" and job["turns_read"] == 4 and job["folder"] == str(folder)
    data = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "shop-dev" and data["enough"]["verdict"] == "no"
    assert '"name":"shop-dev"' in call(url)[1]  # and the same address now shows it
    assert ask("forget")[0] == 200 and ask("resume")[1] == {} and ask("read", project="shop-dev")[0] == 400


def test_the_key_stays_in_memory(page, tmp_path, capsys):
    ask, smith, folder, url = page
    ask("connect", key="good-key", endpoint=smith.url)
    ask("read", project="shop-dev", since="30d", turns=100)
    finish(ask)
    ask("connect", key="very-wrong-key", endpoint=smith.url)
    ask("connect", key="two words", endpoint=smith.url)
    ask("connect", key="good-key", endpoint="http://not-safe.example")
    ask("read", project=["good-key"], turns="good-key")
    seen = "".join(ask.replies) + call(url)[1] + "".join(capsys.readouterr())
    seen += "".join(p.read_text(encoding="utf-8", errors="replace") for p in tmp_path.rglob("*") if p.is_file())
    for private in ("good-key", "very-wrong-key", "two words", SECRET, "ana +57300"):
        assert private not in seen


@pytest.mark.parametrize("key, says", [("", "Paste"), ("lsv2_tr_abc", "tracing key"), ("ls__abc", "old key"), ("a b", "spaces"), ("wrong", "refused the key")])
def test_a_key_that_wont_work_is_explained(page, key, says):
    ask, smith, *_ = page
    status, reply = ask("connect", key=key, endpoint=smith.url)
    assert status == 400 and says in reply["error"]
    assert smith.keys == ([] if key != "wrong" else ["wrong"] * len(smith.keys))  # the others never left this machine


def test_only_the_page_may_use_it(page):
    _, smith, _, url = page
    body = json.dumps({"key": "good-key", "endpoint": smith.url}).encode()
    for headers in ({}, {"X-Stateweight-Token": "guess"}, {"Origin": "http://evil.test"}, {"Host": "evil.test"}):
        assert call(url + "/api/langsmith/connect", body, **headers)[0] == 403
    assert smith.keys == []


def test_the_page_cant_send_anything_elsewhere(page):
    import urllib.request
    with urllib.request.urlopen(page[3]) as r:
        policy, html = r.headers["Content-Security-Policy"], r.read().decode()
    nonce = policy.split("'nonce-")[1].split("'")[0]
    assert "connect-src 'self'" in policy and "form-action 'none'" in policy and "unsafe-inline'; font" in policy and "script-src 'nonce-" in policy
    assert html.count("<script nonce=") == html.count("<script") and nonce in html
    with urllib.request.urlopen(page[3]) as r:
        assert nonce not in r.headers["Content-Security-Policy"]  # a new one each time


def test_a_redirect_doesnt_take_the_key_along(shop, tmp_path):  # noqa: F811
    from http.server import BaseHTTPRequestHandler, HTTPServer
    other = Server(shop[1])

    class Away(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", other.url + self.path)
            self.end_headers()

        def log_message(self, *a):
            pass
    away = HTTPServer(("127.0.0.1", 0), Away)
    threading.Thread(target=away.serve_forever, daemon=True).start()
    with pytest.raises(LangSmithError):
        Connection(tmp_path, tmp_path).connect({"key": "good-key", "endpoint": f"http://127.0.0.1:{away.server_port}"})
    assert other.keys == []
    for s in (away, other.http):
        s.shutdown()
        s.server_close()


def test_the_key_is_forgotten_after_a_while(shop, tmp_path, monkeypatch):  # noqa: F811
    smith = Server(shop[1])
    monkeypatch.setattr(connect, "QUIET", .3)
    link = Connection(tmp_path, tmp_path, {"LANGSMITH_API_KEY": "good-key", "LANGSMITH_ENDPOINT": smith.url})
    assert link.about()["env"] is True and "good-key" not in json.dumps(link.about())
    assert link.connect({"env": True})["projects"]
    assert link._api
    time.sleep(.7)
    assert link._api is None
    smith.http.shutdown()
    smith.http.server_close()


def test_stopping_saves_nothing(shop, tmp_path, monkeypatch):  # noqa: F811
    smith = Server(shop[1])
    link = Connection(tmp_path / "r", shop[0])
    link.connect({"key": "good-key", "endpoint": smith.url})
    going, waiting = threading.Event(), threading.Event()
    real = connect.download

    def slow(api, project, since, turns, say):
        def held(*a):
            going.set()
            waiting.wait(5)
            say(*a)
        return real(api, project, since, turns, held)
    monkeypatch.setattr(connect, "download", slow)
    link.read({"project": "shop-dev", "since": "30d"})
    going.wait(5)
    with pytest.raises(LangSmithError):
        link.read({"project": "shop-dev"})  # one at a time
    link.stop()
    waiting.set()
    for _ in range(100):
        if link.status()["state"] == "stopped":
            break
        time.sleep(.02)
    assert link.status()["state"] == "stopped" and not (tmp_path / "r").exists()
    link.forget()
    smith.http.shutdown()
    smith.http.server_close()


def test_another_projects_map_isnt_overwritten(tmp_path):
    def put(at, name, kind):
        at.mkdir(parents=True, exist_ok=True)
        (at / "profile.json").write_text(json.dumps({"project": {"name": name}, "source": {"kind": kind}}))
    top = tmp_path / "r"
    assert place(top, "a") == top
    put(top, "Bookshop", "run")
    assert place(top, "../../x y") == top / "langsmith-x-y"
    put(top / "langsmith-a", "a", "langsmith")
    assert place(top / "langsmith-a", "a") == top / "langsmith-a" and place(top / "langsmith-a", "b") == top / "langsmith-b"


def test_the_question_box_doesnt_pass_the_key_on(monkeypatch, tmp_path):
    from stateweight import server
    seen = {}
    monkeypatch.setenv("LANGSMITH_API_KEY", "good-key")

    def start(*args, **how):
        seen.update(how)
        raise OSError("far enough")

    monkeypatch.setattr(server.subprocess, "Popen", start)
    with pytest.raises(OSError, match="far enough"):
        server.ask("claude", tmp_path, {"findings": []}, "why?")
    assert "good-key" not in json.dumps(seen["env"])
