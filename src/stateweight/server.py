"""Serve the map on this machine and answer its Ask bar with the user's own Claude Code.

Local only: it listens on 127.0.0.1, checks the Host and Origin headers, and wants a random
token that only the served page knows. Questions run ``claude -p`` with read-only tools. The
page can also connect to LangSmith: see connect.py for what happens to the key.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import subprocess
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .connect import Connection
from .langsmith import LangSmithError
from .report import build, start_page

PORT = 4391
TIMEOUT = 240
DENIED = ["Read(**/.env)", "Read(**/.env.*)", "Read(**/*.pem)", "Read(**/*.key)", "Read(**/index.html)"]
GUIDE = """You answer questions about a LangGraph graph's state, shown to the user as a map of nodes and state keys.
The measurements are below: sizes in bytes, averages per conversation. They hold key names and sizes, never values.
You may read the project's code to check how a key is used. Don't open .env files or anything that looks like credentials.
For a "what if" question, work it out from the numbers and say which assumptions you made.
Say plainly what was measured and what is your estimate. Never call a key unused if its status isn't "dead".
Reply with one JSON object and nothing else:
{"answer": "a short plain answer, `backticks` around code names", "keys": ["state keys to highlight, most important first"]}"""


def slim(data: dict) -> dict:
    """The part of a profile a question needs: no step-by-step trace and no ready-made prompts."""
    keep = {k: v for k, v in data.items() if k not in ("trace", "findings", "copies", "proof")}
    keep["findings"] = [{k: f[k] for k in ("title", "detail", "severity", "saves", "saves_what")} for f in data["findings"]]
    return keep


def parse(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        found = json.loads(match[0]) if match else {}
    except json.JSONDecodeError:
        found = {}
    if isinstance(found, dict) and isinstance(found.get("answer"), str):
        keys = found.get("keys")
        return {"answer": found["answer"], "keys": [k for k in keys if isinstance(k, str)] if isinstance(keys, list) else []}
    return {"answer": text.strip(), "keys": []}


def typed(prices: object, data: dict) -> str:
    """The prices typed on the Cost page, in words, for the models in this profile that have none of their own."""
    unpriced = (data.get("cost") or {}).get("unpriced") or {}
    given = {}
    for name in (unpriced.get("by") or {"unknown": 0}) if unpriced.get("calls") and isinstance(prices, dict) else ():
        row = prices.get(name) if isinstance(prices.get(name), dict) else {}
        row = {way: row[way] for way in ("in", "out") if type(row.get(way)) in (int, float) and math.isfinite(row[way]) and row[way] > 0}
        if row:
            given[name] = row
    if not given:
        return ""
    return ("Prices the user typed on the Cost page, in dollars per million tokens in and out: " + json.dumps(given) + ". They are for the calls under `unpriced`. "
            "Use them for dollar questions, and say they are the user's own. Like the page, don't discount cached tokens, or say so if you do.")


def ask(claude: str, root: Path, data: dict, question: str, session: str | None = None, model: str | None = None, prices: object = None) -> dict:
    # The question goes in through stdin, never the command line, so it can't be read as an option or by a shell.
    args = [claude, "-p", "--output-format", "json", "--strict-mcp-config", "--tools", "Read,Grep,Glob",
            "--allowedTools", "Read", "Grep", "Glob", "--disallowedTools", *DENIED]
    told = typed(prices, data)  # with every question: they can be typed or changed half-way through a conversation
    if session and re.fullmatch(r"[0-9a-fA-F-]{36}", session):
        args += ["--resume", session]
        prompt = f"{told}\n\nQuestion: {question}" if told else question
    else:
        prompt = f"{GUIDE}\n\n<measurements>\n{json.dumps(slim(data))}\n</measurements>\n\n" + (f"{told}\n\n" if told else "") + f"Question: {question}"
    if model:
        args += ["--model", model]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LANGSMITH_", "LANGCHAIN_"))}  # it has no use for that key
    done = subprocess.run(args, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          cwd=root, timeout=TIMEOUT, env=env)
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError:
        raise RuntimeError((done.stderr or done.stdout or "Claude Code gave no answer").strip()[:400]) from None
    if reply.get("is_error"):
        raise RuntimeError(str(reply.get("result") or "Claude Code reported an error")[:400])
    return {**parse(str(reply.get("result", ""))), "session": reply.get("session_id")}


def make_server(folder: Path, root: Path, port: int = PORT, claude: str | None = None, model: str | None = None,
                env: dict[str, str] | None = None) -> ThreadingHTTPServer:
    link = Connection(folder, root, env)
    steps = {"/api/langsmith/connect": link.connect, "/api/langsmith/projects": link.projects, "/api/langsmith/resume": lambda _: link.resume(), "/api/langsmith/code": link.code, "/api/langsmith/read": link.read,
             "/api/langsmith/status": lambda _: link.status(), "/api/langsmith/stop": lambda _: link.stop(), "/api/langsmith/forget": lambda _: link.forget()}
    token = secrets.token_hex(16)
    busy = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def reply(self, status: int, body: bytes, kind: str, policy: str = "default-src 'none'") -> None:
            self.send_response(status)
            self.send_header("Content-Security-Policy", policy)
            self.send_header("Referrer-Policy", "no-referrer")
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                                ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "SAMEORIGIN")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def json(self, status: int, body: dict) -> None:
            self.reply(status, json.dumps(body).encode(), "application/json")

        def local(self) -> bool:
            port = self.server.server_address[1]
            host, origin = (self.headers.get("Host") or "").lower(), self.headers.get("Origin")
            return host in (f"127.0.0.1:{port}", f"localhost:{port}") and origin in (None, f"http://{host}")

        def do_GET(self) -> None:
            if not self.local():
                return self.json(403, {"error": "This map only answers on this machine."})
            if self.path.split("?")[0] not in ("/", "/index.html"):
                return self.json(404, {"error": "Not found"})
            at = link.folder / "index.html"
            page = at.read_text(encoding="utf-8") if at.exists() else start_page()
            told = json.dumps({"token": token, "claude": bool(claude), "langsmith": link.about()}).replace("<", "\\u003c")
            page = page.replace("</head>", f"<script>window.STATEWEIGHT_SERVER={told};</script></head>", 1)
            # Only the scripts in this page may run, and they may only talk to this server: nothing here can send a key elsewhere.
            nonce = secrets.token_urlsafe(16)
            page = re.sub(r"<script(?=[ >])", f'<script nonce="{nonce}"', page)
            self.reply(200, page.encode(), "text/html; charset=utf-8",
                       f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; font-src data:; img-src data:; connect-src 'self'; "
                       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

        def do_POST(self) -> None:
            given = self.headers.get("X-Stateweight-Token") or ""
            if not self.local() or not secrets.compare_digest(given.encode(), token.encode()):
                return self.json(403, {"error": "Reload the map and ask again."})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size)) if 0 < size <= 20_000 else {}
            except ValueError:
                body = {}
            body = body if isinstance(body, dict) else {}
            if self.path in steps:
                try:
                    return self.json(200, steps[self.path](body))
                except LangSmithError as err:
                    return self.json(400, {"error": str(err)})
                except Exception as err:  # noqa: BLE001 - never echo what was sent: it may be the key
                    return self.json(500, {"error": f"Something unexpected went wrong: {type(err).__name__}"})
            if self.path != "/api/ask" or not claude:
                return self.json(404, {"error": "Not found"})
            question = str(body.get("question") or "").strip()[:4000]
            if not question:
                return self.json(400, {"error": "Type a question first."})
            if not busy.acquire(blocking=False):
                return self.json(429, {"error": "Still answering the last question."})
            try:
                data = json.loads((link.folder / "profile.json").read_text(encoding="utf-8"))
                self.json(200, ask(claude, link.root, data, question, body.get("session"), model, body.get("prices")))
            except subprocess.TimeoutExpired:
                self.json(504, {"error": "Claude Code took too long. Try a narrower question."})
            except (RuntimeError, OSError) as err:
                self.json(502, {"error": f"Claude Code couldn't answer: {err}"})
            finally:
                busy.release()

    class Server(ThreadingHTTPServer):
        def server_close(self) -> None:
            link.forget()
            super().server_close()

    for tried in range(port, port + 20):
        try:
            return Server(("127.0.0.1", tried), Handler)
        except OSError:
            continue
    raise OSError(f"no free port between {port} and {port + 19}")


def serve(folder: Path, root: Path, port: int = PORT, browser: bool = True, model: str | None = None) -> None:
    if (folder / "profile.json").exists():
        build(folder)  # the page may have been drawn by an older version
    claude = shutil.which("claude")
    server = make_server(folder, root, port, claude, model, dict(os.environ))
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Map: {url}", f"Ask bar: {'on, using your Claude Code' if claude else 'copies a prompt (Claude Code was not found)'}",
          "Stop with Ctrl+C.", sep="\n", flush=True)
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
