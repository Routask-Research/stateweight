"""Watch HTTP calls, and while a fix is being proved, record them once and replay them after.

Replaying is what makes two runs comparable: the model gives the same replies, the database
the same rows. It is also what makes it safe. A replay never sends a request, and Python's
own sockets refuse to leave this machine.
"""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
import os
import pickle
import socket
import sys
import threading
from pathlib import Path
from typing import Any, Callable

TAPE, MODE = "STATEWEIGHT_TAPE", "STATEWEIGHT_TAPE_MODE"
DROPPED = {"content-encoding", "content-length", "transfer-encoding"}


class NotRecorded(ConnectionError):
    """The replayed code asked for something the recorded run never did."""


class Tape:
    def __init__(self, path: str | os.PathLike, replay: bool) -> None:
        self.path, self.replay = Path(path), replay
        self.calls: dict[str, list] = pickle.loads(self.path.read_bytes()) if replay else {}
        self.used: dict[str, int] = {}
        self.missed: list[str] = []
        self.lock = threading.Lock()

    @staticmethod
    def key(method: str, url: str, body: bytes) -> str:
        try:
            body = json.dumps(json.loads(body), sort_keys=True).encode()
        except ValueError:
            pass
        return f"{method} {url} {hashlib.sha256(body).hexdigest()}"

    def add(self, key: str, answer: tuple) -> None:
        with self.lock:
            self.calls.setdefault(key, []).append(answer)

    def play(self, key: str, shown: str) -> tuple:
        with self.lock:
            answers, n = self.calls.get(key), self.used.get(key, 0)
            if not answers:
                self.missed.append(shown)
                raise NotRecorded(f"stateweight: the recorded run never made this request: {shown}")
            self.used[key] = n + 1
            return answers[min(n, len(answers) - 1)]  # a call made once can be asked for again

    def save(self) -> None:
        if not self.replay:
            self.path.write_bytes(pickle.dumps(self.calls))


_listeners: list[Callable] = []
_tape: Tape | None = None
_undo: list[Callable] = []
_lock = threading.Lock()


def tape() -> Tape | None:
    return _tape


def listen(on_request: Callable[[str, bytes], Callable[[Any], None] | None]) -> Callable[[], None]:
    """Hear about every request sent through httpx: ``on_request(path, body)`` may return a
    function that is given the reply's JSON. Returns a function that stops listening."""
    with _lock:
        _install()
        _listeners.append(on_request)

    def stop() -> None:
        with _lock:
            if on_request in _listeners:
                _listeners.remove(on_request)
            if not _listeners and _tape is None:
                while _undo:
                    _undo.pop()()
    return stop


def start_tape() -> Tape | None:
    """Record or replay for the whole process, when ``stateweight prove`` started it."""
    global _tape
    if _tape is None and os.environ.get(TAPE):
        _tape = Tape(os.environ[TAPE], os.environ.get(MODE) == "replay")
        with _lock:
            _install()
            _install_requests()
        if _tape.replay:
            sys.addaudithook(_stay_home)
    return _tape


def _heard(path: str, body: bytes) -> list[Callable]:
    out = []
    for listener in list(_listeners):
        try:
            after = listener(path, body)
        except Exception:  # watching must never break the app
            continue
        if after:
            out.append(after)
    return out


def _tell(after: list[Callable], response: Any) -> None:
    if after:
        try:
            reply = json.loads(response.content)
        except Exception:  # streamed, or not JSON
            return
        for hear in after:
            hear(reply)


def _install() -> None:
    if _undo:
        return
    import httpx

    send, asend = httpx.Client.send, httpx.AsyncClient.send
    real = (httpx.HTTPTransport, httpx.AsyncHTTPTransport)

    def about(client: Any, request: Any) -> tuple[str, str, bytes] | None:
        # A test client or a mock transport is the project's own fake: leave it alone.
        if not isinstance(getattr(client, "_transport", None), real):
            return None
        try:
            body = request.content
        except httpx.RequestNotRead:
            return None
        url = request.url
        return Tape.key(request.method, str(url), body), f"{request.method} {url.host}{url.path}", body

    def rebuilt(saved: tuple, request: Any) -> Any:
        if saved[0] == "error":
            raise getattr(httpx, saved[1], httpx.TransportError)(saved[2])
        response = httpx.Response(saved[1], headers=saved[2], content=saved[3], request=request)
        response.elapsed = datetime.timedelta(0)
        return response

    def kept(response: Any, body: bytes) -> tuple:
        return "ok", response.status_code, [(k, v) for k, v in response.headers.multi_items() if k.lower() not in DROPPED], body

    def sync(self, request, **kwargs):
        what = about(self, request)
        if what is None:
            return send(self, request, **kwargs)
        after = _heard(request.url.path, what[2])
        if _tape is None:
            response = send(self, request, **kwargs)
        elif _tape.replay:
            response = rebuilt(_tape.play(what[0], what[1]), request)
        else:
            try:
                live = send(self, request, **kwargs)
                saved = kept(live, live.read())
                live.close()
            except httpx.TransportError as err:
                _tape.add(what[0], ("error", type(err).__name__, str(err)))
                raise
            _tape.add(what[0], saved)
            response = rebuilt(saved, request)
        _tell(after, response)
        return response

    async def async_(self, request, **kwargs):
        what = about(self, request)
        if what is None:
            return await asend(self, request, **kwargs)
        after = _heard(request.url.path, what[2])
        if _tape is None:
            response = await asend(self, request, **kwargs)
        elif _tape.replay:
            response = rebuilt(_tape.play(what[0], what[1]), request)
        else:
            try:
                live = await asend(self, request, **kwargs)
                saved = kept(live, await live.aread())
                await live.aclose()
            except httpx.TransportError as err:
                _tape.add(what[0], ("error", type(err).__name__, str(err)))
                raise
            _tape.add(what[0], saved)
            response = rebuilt(saved, request)
        _tell(after, response)
        return response

    httpx.Client.send, httpx.AsyncClient.send = sync, async_

    def undo() -> None:
        httpx.Client.send, httpx.AsyncClient.send = send, asend

    _undo.append(undo)


def _install_requests() -> None:
    if importlib.util.find_spec("requests") is None:
        return
    import requests

    send = requests.Session.send

    def patched(self, request, **kwargs):
        body = request.body or b""
        if not isinstance(body, (str, bytes)):
            return send(self, request, **kwargs)
        key = Tape.key(request.method, request.url, body.encode() if isinstance(body, str) else body)
        if _tape.replay:
            return pickle.loads(_tape.play(key, f"{request.method} {request.url.split('?')[0]}")[1])
        response = send(self, request, **kwargs)
        response.content  # read it all, so it can be kept
        _tape.add(key, ("requests", pickle.dumps(response)))
        return response

    requests.Session.send = patched


def _stay_home(event: str, args: tuple) -> None:
    """An audit hook: during a replay, no Python socket leaves this machine."""
    if event == "socket.getaddrinfo":
        host = args[0]
    elif event in ("socket.connect", "socket.sendto"):
        address = args[1]
        if not isinstance(address, tuple):
            return  # a local pipe or Unix socket
        host = address[0]
    else:
        return
    host = host.decode() if isinstance(host, bytes) else host
    if not host or host in ("localhost", "::1", "0.0.0.0", "::") or host.startswith("127.") or host == socket.gethostname():
        return
    if _tape and f"a connection to {host}" not in _tape.missed:
        _tape.missed.append(f"a connection to {host}")
    raise NotRecorded(f"stateweight: a replay can't reach the network ({host})")
