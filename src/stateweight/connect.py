"""The map's Connect window: from a LangSmith key to a measured map, one step at a time.

The key lives in this process's memory and nowhere else. It's never written, logged, or sent back
to the page, it goes only to the LangSmith address that was picked, and it's forgotten after
fifteen quiet minutes, when the window is told to forget it, or when stateweight stops.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

from .langsmith import ENDPOINT, REGIONS, Api, LangSmithError, Traces, download, when

QUIET = 15 * 60
SINCE = ("24h", "7d", "30d", "90d")
MOST = 1000


def _wrong_key(key: str) -> str | None:
    """What's wrong with a key that can be told without asking LangSmith."""
    if not key:
        return "Paste your LangSmith key first."
    if re.search(r"\s", key) or len(key) > 500:
        return "That doesn't look like a key. Copy it again, without spaces or line breaks."
    if key.startswith("lsv2_tr_"):
        return "That's a tracing key. It can only send traces, not read them. Create a service key instead."
    if key.startswith("ls__"):
        return "That's an old key that LangSmith no longer accepts. Create a new one."
    return None


class Connection:
    def __init__(self, folder: Path, root: Path, env: dict[str, str] | None = None) -> None:
        self.folder, self.root = folder, root   # where the map being shown is, and the code it's about
        env = env or {}
        self._env = {k: env.get(f"LANGSMITH_{k}") or env.get(f"LANGCHAIN_{k}") for k in ("API_KEY", "ENDPOINT", "WORKSPACE_ID")}
        self._lock = threading.RLock()
        self._api: Api | None = None
        self._used = 0.0
        self._timer: threading.Timer | None = None
        self._workspaces: list[dict] = []
        self._link: dict[str, Any] = {}
        self._job: dict[str, Any] = {"state": "idle"}
        self._stop = threading.Event()

    # -- the key -----------------------------------------------------------
    def about(self) -> dict:
        """What the page may know before connecting."""
        return {"regions": REGIONS, "env": bool(self._env["API_KEY"]), "env_host": Api.host_of(self._env["ENDPOINT"] or ENDPOINT) if self._env["API_KEY"] else None,
                "root": str(self.root)}

    def connect(self, given: dict) -> dict:
        from_env = bool(given.get("env"))
        key = self._env["API_KEY"] or "" if from_env else str(given.get("key") or "").strip()
        if problem := _wrong_key(key):
            raise LangSmithError(problem)
        endpoint = (self._env["ENDPOINT"] or ENDPOINT) if from_env else str(given.get("endpoint") or ENDPOINT)
        self.forget()
        api = Api(key, endpoint, (self._env["WORKSPACE_ID"] if from_env else None), tries=3)
        try:
            spaces = api.workspaces()
            chosen = str(given.get("workspace") or "").strip() or (self._env["WORKSPACE_ID"] if from_env else None) or (spaces[0]["id"] if spaces else None)
            api.use(chosen)
            projects = api.projects()
        except BaseException:
            api.close()
            raise
        with self._lock:
            self._api, self._workspaces = api, spaces
            self._link = {"host": api.host, "workspaces": spaces, "workspace": chosen, "personal": key.startswith("lsv2_pt_")}
            self._touch()
        return {**self._link, "projects": projects}

    def resume(self) -> dict:
        """The connection there already is, so the key needn't be pasted again. Empty when there's none."""
        with self._lock:
            if not self._api:
                return {}
            api = self._ready()
        return {**self._link, "projects": api.projects()}

    def projects(self, given: dict) -> dict:
        api = self._ready()
        chosen = str(given.get("workspace") or "")
        if chosen not in {w["id"] for w in self._workspaces}:
            raise LangSmithError("Pick one of the workspaces in the list.")
        api.use(chosen)
        self._link["workspace"] = chosen
        return {"workspace": chosen, "projects": api.projects()}

    def forget(self) -> dict:
        with self._lock:
            self._stop.set()
            if self._timer:
                self._timer.cancel()
            api, self._api = self._api, None
        if api:
            api.close()
        return {"ok": True}

    def _touch(self) -> None:
        self._used = time.monotonic()
        if self._timer:
            self._timer.cancel()
        self._timer = threading.Timer(QUIET, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def _expire(self) -> None:
        if self._job["state"] == "reading":  # still at work: look again later
            with self._lock:
                self._touch()
        else:
            self.forget()

    def _ready(self) -> Api:
        with self._lock:
            if not self._api:
                raise LangSmithError("Not connected any more. Paste the key again.")
            self._touch()
            return self._api

    # -- the code ----------------------------------------------------------
    def code(self, given: dict) -> dict:
        from . import static

        root = self._folder(given)
        found = [g for g in static.graphs(static.Source(root)) if g["nodes"]]
        return {"root": str(root), "graphs": [{"file": g["file"], "steps": len(g["nodes"])} for g in sorted(found, key=lambda g: -len(g["nodes"]))[:5]]}

    def _folder(self, given: dict) -> Path:
        root = Path(str(given.get("root") or self.root).strip().strip('"')).expanduser()
        if not root.is_dir():
            raise LangSmithError(f"There's no folder at {root}")
        return root.resolve()

    # -- reading -----------------------------------------------------------
    def read(self, given: dict) -> dict:
        api = self._ready()
        project, root = str(given.get("project") or ""), self._folder(given)
        turns = max(1, min(int(given.get("turns") or 100), MOST))
        since = when(given["since"] if given.get("since") in SINCE else "7d")
        if not project:
            raise LangSmithError("Pick a project first.")
        with self._lock:
            if self._job["state"] == "reading":
                raise LangSmithError("Still reading. Wait for it to finish, or stop it.")
            self._stop = threading.Event()
            self._job = {"state": "reading", "looked": 0, "got": 0, "turns": turns, "project": project}
        threading.Thread(target=self._read, args=(api, project, root, since, turns, self._job, self._stop), daemon=True).start()
        return dict(self._job)

    def _read(self, api: Api, project: str, root: Path, since: Any, turns: int, job: dict, stop: threading.Event) -> None:
        from .analyze import analyze
        from .report import summary, write

        def say(looked: int, got: int) -> None:
            job.update(looked=looked, got=min(got, turns))
            if stop.is_set():
                raise InterruptedError

        try:
            traces = list(download(api, project, since, turns, say))
            if not traces:
                raise LangSmithError(f"No finished LangGraph runs in {project} in that time. Look further back, or pick another project.")
            job["state"] = "measuring"
            found = Traces(traces, name=project, root=root)
            data = analyze(found, root if found.source["code"] else None)
            summary(data)
            folder = place(self.folder, project)
            write(data, folder)
            self.folder, self.root = folder, root
            job.update(state="done", folder=str(folder), enough=data["enough"]["words"], turns_read=data["runs"]["turns"])
        except InterruptedError:
            job["state"] = "stopped"
        except ValueError as err:  # LangSmithError is one
            job.update(state="failed", error=str(err))
        except Exception as err:  # noqa: BLE001 - its message could quote a trace, so only the kind is shown
            job.update(state="stopped" if stop.is_set() else "failed", error=f"Something unexpected went wrong while reading: {type(err).__name__}")

    def status(self) -> dict:
        return dict(self._job)

    def stop(self) -> dict:
        self._stop.set()
        return {"ok": True}


def place(folder: Path, project: str) -> Path:
    """Where a project's map goes: the open folder if it's free or already about this project, or one inside it."""
    import json

    def about(at: Path) -> str | None:
        try:
            data = json.loads((at / "profile.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data["project"]["name"] if (data.get("source") or {}).get("kind") == "langsmith" else ""

    if about(folder) in (None, project):
        return folder
    top = folder.parent if about(folder) and (folder.parent / "profile.json").exists() else folder
    name = re.sub(r"[^\w-]+", "-", project).strip("-")[:60] or "project"
    return top / f"langsmith-{name}"
