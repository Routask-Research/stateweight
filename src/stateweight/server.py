"""Serve the map on this machine and answer its Ask bar with the user's own Claude Code.

Local only: it listens on 127.0.0.1, checks the Host and Origin headers, and wants a random
token that only the served page knows. Questions run ``claude -p`` with read-only tools. The
page can also connect to LangSmith: see connect.py for what happens to the key.
"""
from __future__ import annotations

import json
import math
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import money
from .connect import Connection
from .langsmith import LangSmithError
from .money import SOURCES, clean, rates, ready
from .report import build, start_page

PORT = 4391
TIMEOUT = 240
BEAT = 1.0
DENIED = ["Read(**/.env)", "Read(**/.env.*)", "Read(**/*.pem)", "Read(**/*.key)", "Read(**/index.html)"]
GUIDE = """You answer questions about a LangGraph graph's state, shown to the user as a map of nodes and state keys.
The measurements are below: sizes in bytes, averages per conversation. They hold key names and sizes, never values.
You may read the project's code to check how a key is used. Don't open .env files or anything that looks like credentials.
For a "what if" question, work it out from the numbers and say which assumptions you made.
Say plainly what was measured and what is your estimate. Never call a key unused if its status isn't "dead".
Reply with one JSON object and nothing else:
{"title": "the answer in a few words",
 "answer": "a plain answer in at most four sentences; numbers for each step go in items. Write a step as [[step:its id]] and a state key as [[key:its name]], so they can be clicked. `backticks` around other code names",
 "items": [{"id": "step:its id, or key:its name", "note": "what matters about it, with its number"}],
 "change": {"kb": [state per conversation now, after], "usd_per_1000_turns": [the model bill now, after]},
 "basis": "measured if every number comes straight from the measurements, estimated if you worked any of them out",
 "followups": ["up to three short questions worth asking next"]}
Use the exact ids of `nodes` and names of `keys`. In `items`, put only what the answer is about, the most important first: the map highlights exactly those.
Give `change` only if you were asked about a change, and leave out either pair you can't work out."""


def slim(data: dict) -> dict:
    """The part of a profile a question needs: no step-by-step trace and no ready-made prompts."""
    keep = {k: v for k, v in data.items() if k not in ("trace", "findings", "copies", "proof", "replay")}
    keep["findings"] = [{k: f[k] for k in ("title", "detail", "severity", "saves", "saves_what")} for f in data["findings"]]
    return keep


def parse(text: str, data: dict | None = None) -> dict:
    """Claude's reply in the shape the page expects. Whatever is missing or malformed is left empty, and a reply that isn't JSON is all answer.

    With a profile, items that aren't in the graph are dropped: the page would have nothing to point at."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        found = json.loads(match[0]) if match else {}
    except json.JSONDecodeError:
        found = {}
    if not isinstance(found, dict) or not isinstance(found.get("answer"), str):
        found = {"answer": text.strip()}

    def words(name: str) -> list[str]:
        return [x for x in found[name] if isinstance(x, str) and x.strip()] if isinstance(found.get(name), list) else []

    there = None if data is None else {f"step:{n['id']}" for n in data.get("nodes", [])} | {f"key:{k['name']}" for k in data.get("keys", [])}
    given = found["items"] if isinstance(found.get("items"), list) else []
    items = {x["id"]: x.get("note") for x in given if isinstance(x, dict) and isinstance(x.get("id"), str) and x["id"].startswith(("step:", "key:"))}
    items = {**items, **{f"key:{k}": "" for k in words("keys") if f"key:{k}" not in items}}  # the older shape
    pairs = found["change"] if isinstance(found.get("change"), dict) else {}
    change = {k: pairs[k] for k in ("kb", "usd_per_1000_turns") if isinstance(pairs.get(k), list) and len(pairs[k]) == 2
              and all(type(n) in (int, float) and math.isfinite(n) and n >= 0 for n in pairs[k])}
    return {"title": found["title"].strip() if isinstance(found.get("title"), str) else "", "answer": found["answer"],
            "items": [{"id": i, "note": note if isinstance(note, str) else ""} for i, note in items.items() if there is None or i in there],
            "change": change or None, "basis": found.get("basis") if found.get("basis") in ("measured", "estimated") else None, "followups": words("followups")[:3]}


def dollars_in_words(prices: object, data: dict) -> str:
    """What the model costs, for the answer: the page's prices (from the list, or typed there), and the totals the page shows with them."""
    data = ready(data)
    cost = data.get("cost")
    if not cost:
        return ""
    models = [m for m, t in cost["unpriced"]["by"].items() if t["in"] or t["out"]]
    typed = {m: row for m in models if (row := clean(prices.get(m)))} if isinstance(prices, dict) else {}
    used = {m: {k: round(v, 6) for k, v in r.items() if v is not None} for m in models if (r := rates(m, typed.get(m)))}
    out = ""
    if used:
        out = ("Prices in dollars per million tokens (read and write are for the provider's cache): " + json.dumps(used) + ". "
               + (f"The user typed {json.dumps(typed)} on the Cost page. " if typed else "") + f"What they didn't type is a list price ({SOURCES}) or follows from the input price. ")
    per = 1000 / cost["turns"]
    total = money.dollars(cost, typed)
    if total is None:
        without = [m for m in models if not money.has_price(m, cost["unpriced"]["by"][m], typed.get(m))]
        return out + f"No full price is known for {', '.join(without)}, so the total and each step's share of the bill are unknown. Say so, and don't compare steps by tokens."
    steps = {n["node"]: round(money.dollars(n, typed) * per, 2) for n in cost["nodes"]}
    cuts = {f["title"]: round(c, 2) for f, c in money.ranked(data, typed) if c is not None}
    return (out + f"In dollars per 1,000 turns, with cached tokens at their own rates: the total is {total * per:.2f}; by step: {json.dumps(steps)}. "
            f"What fixing each finding would cut, at most: {json.dumps(cuts)}. Those overlap: don't add them up. Use these numbers for dollar questions and say where the prices come from.")


class Stopped(Exception):
    """The user closed the answer or pressed Stop."""


class Run:
    """One question to Claude Code, which can be stopped from another thread."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.stopped = False
        self.lock = threading.Lock()

    def start(self, args: list[str], **how) -> subprocess.Popen:
        with self.lock:
            if self.stopped:
                raise Stopped
            self.process = subprocess.Popen(args, start_new_session=os.name != "nt", **how)
            return self.process

    def stop(self) -> None:
        with self.lock:
            self.stopped = True
            self.end()

    def end(self) -> None:
        """Stop it and what it started: on Windows, `claude` is a script that starts the real program."""
        p = self.process
        if p is None or p.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, check=False)
        else:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        p.wait(10)


def doing(event: dict, root: Path) -> str | None:
    """What Claude is up to, in a few words, from one line of its output."""
    content = (event.get("message") or {}).get("content") if event.get("type") == "assistant" else None
    for part in content if isinstance(content, list) else []:
        given = part.get("input") if isinstance(part.get("input"), dict) else {}
        if part.get("type") == "tool_use" and part.get("name") == "Read":
            at = Path(str(given.get("file_path") or ""))
            return f"Reading {at.relative_to(root).as_posix() if at.is_relative_to(root) else at.name}"
        if part.get("type") == "tool_use" and part.get("name") in ("Grep", "Glob"):
            return f"Looking for {str(given.get('pattern') or '')[:60]}"
        if part.get("type") == "text":
            return "Writing the answer"
    return None


def talk(args: list[str], prompt: str, root: Path, env: dict[str, str], tell, run: Run) -> dict:
    """Run Claude Code, tell what it's doing as it goes, and return its last word."""
    last, late = None, threading.Event()
    with tempfile.TemporaryFile() as errors:
        p = run.start(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, cwd=root, env=env)

        def feed() -> None:
            try:
                p.stdin.write(prompt.encode("utf-8"))
                p.stdin.close()
            except OSError:
                pass  # it ended before reading everything: its output says why

        def expire() -> None:
            late.set()
            run.end()

        clock = threading.Timer(TIMEOUT, expire)
        clock.daemon = True
        clock.start()
        threading.Thread(target=feed, daemon=True).start()
        other = []
        try:
            for line in p.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    other.append(line)
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "result":
                    last = event
                elif said := doing(event, root):
                    tell(said)
            p.wait()
        finally:
            clock.cancel()
            run.end()
            p.stdout.close()
        if run.stopped:
            raise Stopped
        if late.is_set():
            raise subprocess.TimeoutExpired("claude", TIMEOUT)
        if last is None:
            errors.seek(0)
            said = errors.read().decode("utf-8", "replace") or b"".join(other).decode("utf-8", "replace")
            raise RuntimeError((said or "Claude Code gave no answer").strip()[:400])
        return last


def ask(claude: str, root: Path, data: dict, question: str, session: str | None = None, model: str | None = None, prices: object = None,
        tell=lambda said: None, run: Run | None = None) -> dict:
    # The question goes in through stdin, never the command line, so it can't be read as an option or by a shell.
    args = [claude, "-p", "--output-format", "stream-json", "--verbose", "--strict-mcp-config", "--tools", "Read,Grep,Glob",
            "--allowedTools", "Read", "Grep", "Glob", "--disallowedTools", *DENIED]
    told = dollars_in_words(prices, data)  # with every question: they can be typed or changed half-way through a conversation
    if session and re.fullmatch(r"[0-9a-fA-F-]{36}", session):
        args += ["--resume", session]
        prompt = f"{told}\n\nQuestion: {question}" if told else question
    else:
        prompt = f"{GUIDE}\n\n<measurements>\n{json.dumps(slim(data))}\n</measurements>\n\n" + (f"{told}\n\n" if told else "") + f"Question: {question}"
    if model:
        args += ["--model", model]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LANGSMITH_", "LANGCHAIN_"))}  # it has no use for that key
    reply = talk(args, prompt, root, env, tell, run or Run())
    if reply.get("is_error"):
        raise RuntimeError(str(reply.get("result") or "Claude Code reported an error")[:400])
    return {**parse(str(reply.get("result", "")), data), "session": reply.get("session_id")}


def make_server(folder: Path, root: Path, port: int = PORT, claude: str | None = None, model: str | None = None,
                env: dict[str, str] | None = None) -> ThreadingHTTPServer:
    link = Connection(folder, root, env)
    steps = {"/api/langsmith/connect": link.connect, "/api/langsmith/projects": link.projects, "/api/langsmith/resume": lambda _: link.resume(), "/api/langsmith/code": link.code, "/api/langsmith/read": link.read,
             "/api/langsmith/status": lambda _: link.status(), "/api/langsmith/stop": lambda _: link.stop(), "/api/langsmith/forget": lambda _: link.forget()}
    token = secrets.token_hex(16)
    busy = threading.Lock()
    current: list[Run] = []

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
            if self.path == "/api/ask/stop":
                for run in current[:]:
                    run.stop()
                if busy.acquire(timeout=10):  # it has let go, so the next question can start
                    busy.release()
                return self.json(200, {})
            if self.path != "/api/ask" or not claude:
                return self.json(404, {"error": "Not found"})
            question = str(body.get("question") or "").strip()[:4000]
            if not question:
                return self.json(400, {"error": "Type a question first."})
            if not busy.acquire(blocking=False):
                return self.json(429, {"error": "Still answering the last question."})
            run = Run()
            current.append(run)
            try:
                if body.get("stream") is True:
                    self.stream(lambda tell: answer(question, body, tell, run), run)
                else:
                    self.json(*answer(question, body, lambda said: None, run))
            finally:
                current.remove(run)
                busy.release()

        def stream(self, work, run: Run) -> None:
            """One JSON object a line: {"doing": ...} as it goes, and last the answer or {"error": ...}."""
            said: queue.Queue = queue.Queue()
            worker = threading.Thread(target=lambda: said.put(work(lambda text: said.put({"doing": text}))[1]), daemon=True)
            self.send_response(200)
            for name, value in (("Content-Type", "application/x-ndjson"), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"), ("Content-Security-Policy", "default-src 'none'")):
                self.send_header(name, value)
            self.end_headers()
            worker.start()
            try:
                while True:
                    try:
                        line = said.get(timeout=BEAT)
                    except queue.Empty:
                        line = {}  # nothing new, but writing is how to notice that the page has gone
                    self.wfile.write(json.dumps(line).encode() + b"\n")
                    self.wfile.flush()
                    if "answer" in line or "error" in line:
                        break
            except OSError:
                run.stop()
            finally:
                worker.join()

    def answer(question: str, body: dict, tell, run: Run) -> tuple[int, dict]:
        try:
            data = json.loads((link.folder / "profile.json").read_text(encoding="utf-8"))
            return 200, ask(claude, link.root, data, question, body.get("session"), model, body.get("prices"), tell, run)
        except Stopped:
            return 499, {"error": "Stopped."}
        except subprocess.TimeoutExpired:
            return 504, {"error": "Claude Code took too long. Try a narrower question."}
        except (RuntimeError, OSError) as err:
            return 502, {"error": f"Claude Code couldn't answer: {err}"}
        except Exception as err:  # noqa: BLE001 - the page is waiting for a last line
            return 500, {"error": f"Something unexpected went wrong: {type(err).__name__}"}

    class Server(ThreadingHTTPServer):
        def server_close(self) -> None:
            for run in current[:]:
                run.stop()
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
