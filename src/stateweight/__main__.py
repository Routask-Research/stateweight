"""The ``stateweight`` command."""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

from . import __version__
from .check import listed, problems
from .fixes import human, waste_change, waste_of, waste_parts
from .report import build, record, summary
from .scan import scan

FOLDER = "stateweight-report"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # an old Windows console can't print every key name
    parser = argparse.ArgumentParser(prog="stateweight", description="See what makes your LangGraph state heavy, and where it's wasted.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scan", help="find the graphs in a project and what their code reads (runs nothing)")
    p.add_argument("root", nargs="?", default=".")
    p = sub.add_parser("run", help="run a script with stateweight importable, without installing it")
    p.add_argument("script")
    p.add_argument("args", nargs=argparse.REMAINDER)
    for name, text in (("show", "print the last measurement"), ("build", "redraw the map after editing notes.json"),
                       ("open", "open the map, with an Ask bar and a way to connect LangSmith"), ("compare", "the last measurement against the one before")):
        p = sub.add_parser(name, help=text)
        p.add_argument("folder", nargs="?", default=FOLDER)
        if name == "show":
            p.add_argument("--price", type=float, metavar="DOLLARS", help="your model's price for a million input tokens")
        if name == "open":
            p.add_argument("--root", default=".", help="your project, which questions may read (default: here)")
            p.add_argument("--port", type=int, default=4391)
            p.add_argument("--model", help="the Claude model that answers")
            p.add_argument("--no-browser", action="store_true")
    p = sub.add_parser("langsmith", help="weigh a graph from its LangSmith traces, without running it")
    p.add_argument("project", help="the LangSmith project to read, by name")
    p.add_argument("--root", default=".", help="the graph's code, which says what each step reads (default: here)")
    p.add_argument("--since", default="7d", help="how far back to look: 7d, 12h or 2026-12-01 (default: 7d)")
    p.add_argument("--turns", type=int, default=100, help="the most graph runs to read, newest first (default: 100)")
    p.add_argument("--graph", metavar="NAME", help="the graph's name in the traces, if there are several")
    p.add_argument("--output", action="append", default=[], metavar="KEY", help="a key your app reads from the result")
    p.add_argument("--env-file", metavar="FILE", help="take the LANGSMITH_ settings from this file, and nothing else in it")
    p.add_argument("--folder", default=FOLDER, help=f"where to write the map (default: {FOLDER})")
    p = sub.add_parser("simulate", help="what the provider's prompt cache costs you, and would with shared text first (calls no model)")
    p.add_argument("folder", nargs="?", default=FOLDER, help=f"a measurement: its folder, or a profile.json (default: {FOLDER})")
    p.add_argument("--model", help="work it out as if this model had answered every call, like gpt-5.6-luna")
    p.add_argument("--apart", action="store_true", help="let no turn use what another turn stored, as when turns come hours apart")
    p.add_argument("--json", action="store_true", help="print the numbers as JSON")
    p = sub.add_parser("xray", help="which key, and how much old history, fills a checkpoint database (only reads it)")
    p.add_argument("database", nargs="?", help="a SQLite file, or a postgresql:// address")
    p.add_argument("--env", metavar="NAME", help="take the address from this environment variable, so its password stays out of your shell history")
    p.add_argument("--schema", help="the Postgres schema with LangGraph's tables (default: the connection's own)")
    p.add_argument("--timeout", type=float, default=30, metavar="SECONDS", help="stop reading after this long (default: 30)")
    p.add_argument("--rows", type=int, default=2000, help="the most checkpoints to open to weigh each key, spread evenly (default: 2000)")
    p.add_argument("--json", action="store_true", help="print the numbers as JSON")
    p = sub.add_parser("check", help="fail when the last measurement is over budget")
    p.add_argument("folder", nargs="?", default=FOLDER)
    p.add_argument("--state", help="the most a conversation may hold, like 20KB")
    p.add_argument("--waste", help="the most that may be wasted, like 10%%")
    p.add_argument("--key", action="append", default=[], metavar="NAME=SIZE", help="a budget for one key")
    for name, text in (("prove", "replay the same turns on the old and new code, and compare"),
                       ("fix", "have Claude Code fix findings on a branch, keeping only what is proved identical")):
        p = sub.add_parser(name, help=text)
        if name == "fix":
            p.add_argument("ids", nargs="*", metavar="FINDING", help="like dead:debug_info (default: all that matter)")
            p.add_argument("--dry-run", action="store_true", help="only estimate what each fix would change, from the last measurement")
            p.add_argument("--test", metavar="COMMAND", help="also run your tests after each fix, like \"pytest -q\"")
            p.add_argument("--model", help="the Claude model that edits")
        else:
            p.add_argument("--against", default="HEAD", metavar="REF", help="the version to compare with (default: the last commit)")
            p.add_argument("--markdown", metavar="FILE", help="also write the verdict as a pull request comment")
        p.add_argument("--root", default=".", help="your project (default: here)")
        p.add_argument("--folder", default=FOLDER, help=f"where measure.py is (default: {FOLDER})")
        p.add_argument("--script", default="measure.py")
    a = parser.parse_args(argv)

    try:
        if a.command == "scan":
            return _scan(a.root)
        if a.command == "run":
            sys.argv = [a.script, *a.args]
            src = Path.cwd() / "src"  # before site-packages: the code here wins over an installed copy
            sys.path[:0] = [str(Path(a.script).resolve().parent), str(Path.cwd()), *([str(src)] if src.is_dir() else [])]
            runpy.run_path(a.script, run_name="__main__")
            return 0
        if a.command == "langsmith":
            return _langsmith(a)
        if a.command == "xray":
            return _xray(a)
        if a.command in ("prove", "fix"):
            return _prove(a) if a.command == "prove" else _fix(a)
        folder = Path(a.folder)
        if a.command == "simulate":
            from .caching import describe, simulate

            found = simulate(json.loads((folder if folder.suffix == ".json" else folder / "profile.json").read_text(encoding="utf-8")), model=a.model, apart=a.apart)
            print(json.dumps(found, indent=1) if a.json else describe(found))
            return 0
        if a.command == "open":
            from .server import serve

            if not Path(a.root).is_dir():
                raise ValueError(f"--root {a.root} isn't a folder")
            serve(folder, Path(a.root).resolve(), a.port, not a.no_browser, a.model)
            return 0
        data = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
        if a.command == "show":
            print(summary(data, a.price))
        elif a.command == "build":
            out, wrong = build(folder)
            print(f"Map: {out}")
            for problem in wrong:
                print(f"notes.json: {problem}")
            return 1 if wrong else 0
        elif a.command == "compare":
            return _compare(folder, data)
        elif a.command == "check":
            if not (a.state or a.waste or a.key):
                parser.error("give at least one budget: --state, --waste or --key")
            over = problems(data, state=a.state, waste=a.waste, keys=_budgets(a.key, data))
            print("\n".join(f"over budget: {o}" for o in over) or "within budget")
            if a.waste and not over:
                print(f"  {waste_of(data['state'])[2]:.0%} of the state is wasted: {waste_parts(data['state'])}")
            return 1 if over else 0
    except FileNotFoundError as err:
        print(f"stateweight: can't find {err.filename}. Measure a graph first: app.report() writes {FOLDER}/. "
              "Nothing to run yet? 'stateweight scan' reads a project's source, and 'stateweight open' reads LangSmith traces.", file=sys.stderr)
        return 2
    except ValueError as err:
        print(f"stateweight: {err}", file=sys.stderr)
        return 2
    return 0


def _budgets(given: list[str], data: dict) -> dict[str, str]:
    """--key NAME=SIZE, checked: a budget for a key that isn't there would always pass."""
    known, out = [k["name"] for k in data["keys"]], {}
    for text in given:
        name, sep, size = text.rpartition("=")
        if not (sep and name and size):
            raise ValueError(f"--key {text} needs a name and a size, like --key {(known or ['messages'])[0]}=10KB")
        if name not in known:
            raise ValueError(f"--key {text}: there's no key {name!r} in this measurement. {listed(known)}")
        out[name] = size
    return out


def _scan(root: str) -> int:
    found = scan(root)
    graphs = sorted(found["graphs"], key=lambda g: (g["test"], -g["nodes"]))
    print(f"{found['files']} Python file{'' if found['files'] == 1 else 's'}")
    print("\nGRAPHS" if graphs else "\nNo StateGraph found here.")
    for g in graphs[:20]:
        print(f"  {g['file']}:{g['line']}  state {g['state']}"
              + (f", built in {g['function']}()" if g["function"] else "") + ("  (test)" if g["test"] else ""))
    from .static import check

    rows = [r for r in check(root) if r["unread"] or r["handed_back"] or r["untrimmed"]]
    doubling = [h for r in rows for h in r["handed_back"] if h["doubles"]]
    if doubling:
        print("\nLISTS THAT DOUBLE THEMSELVES (fix these first)")
        for h in {(h["file"], h["line"]): h for h in doubling}.values():
            many = len(h["doubles"]) > 1
            print(f"  {h['file']}:{h['line']}  {', '.join(h['doubles'])}\n    {h['node']} returns the whole state ({h['how']}). LangGraph appends the returned "
                  f"{'lists' if many else 'list'} to the old {'ones' if many else 'one'}, so {'they double' if many else 'it doubles'} every time this step runs.\n"
                  f"    Fix: return only the keys {h['node']} changes.")
    if rows:
        print("\nWORTH A LOOK (from the source alone; run the graph to see what it costs)")
    for r in rows[:20]:
        print(f"  {r['file']}:{r['line']}")
        for k, w in r["unread"].items():
            print(f"    nothing here reads {k} by name; written at {w['file']}:{w['line']}")
        for h in r["handed_back"]:
            print(f"    {h['node']} hands the whole state back ({h['how']}) at {h['file']}:{h['line']}" + (", see above" if h["doubles"] else ""))
        if r["untrimmed"]:
            print(f"    {r['untrimmed']} is appended to, and nothing here trims it")
    return 0


def _settings(file: str | None) -> dict[str, str]:
    import os

    found = {k: v for k, v in os.environ.items() if k.startswith(("LANGSMITH_", "LANGCHAIN_"))}
    if file:
        for line in Path(file).read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and name.strip().startswith(("LANGSMITH_", "LANGCHAIN_")):
                value = value.strip()
                quoted = value[:1] in ("'", '"') and value.find(value[0], 1)
                found[name.strip()] = value[1:quoted] if quoted and quoted > 0 else value.split(" #")[0].strip()
    return found


def _xray(a: argparse.Namespace) -> int:
    import os

    from .xray import describe, inspect

    if bool(a.database) == bool(a.env):
        raise ValueError("give a SQLite file or a postgresql:// address, or --env with the variable that holds one")
    target = a.database or os.environ.get(a.env, "")
    if not target:
        raise ValueError(f"{a.env} isn't set")
    found = inspect(target, timeout=a.timeout, rows=a.rows, schema=a.schema)
    print(json.dumps(found, indent=1) if a.json else describe(found))
    return 0


def _langsmith(a: argparse.Namespace) -> int:
    from getpass import getpass

    from .analyze import analyze
    from .langsmith import ENDPOINT, Api, Traces, download, when
    from .report import write

    if a.turns < 1:
        raise ValueError("--turns must be at least 1")
    if not Path(a.root).is_dir():
        raise ValueError(f"--root {a.root} isn't a folder")
    since, env = when(a.since), _settings(a.env_file)
    get = lambda name: env.get(f"LANGSMITH_{name}") or env.get(f"LANGCHAIN_{name}")  # noqa: E731
    key = get("API_KEY")
    if not key and sys.stdin.isatty() and sys.stdout.isatty():  # Windows calls an empty stdin a terminal too
        key = getpass("LangSmith API key (not shown, not saved): ").strip()
    if not key:
        raise ValueError("set LANGSMITH_API_KEY first, or give --env-file. Use a key limited to one workspace")
    with Api(key, get("ENDPOINT") or ENDPOINT, get("WORKSPACE_ID")) as api:
        print(f"Reading {a.project} from {api.host}", flush=True)
        traces = list(download(api, a.project, since, a.turns, lambda looked, got: print(f"  {looked} traces read, {got} with a graph", flush=True) if looked % 10 == 0 else None))
    if not traces:
        raise ValueError(f"no finished LangGraph runs in {a.project} since {since:%Y-%m-%d %H:%M} UTC. Try a longer --since")
    found = Traces(traces, name=a.project, outputs=a.output, root=a.root, graph=a.graph)
    if found.skipped:
        print(f"  left out {found.skipped} runs of other graphs")
    if not found.source["code"]:
        print(f"  no matching graph in {Path(a.root).resolve()}, so who reads each key is unknown. Give --root")
    data = analyze(found, a.root if found.source["code"] else None)
    out = write(data, a.folder)
    print(f"\n{summary(data)}\n\nMap: {out}\nIt holds key names, step names and sizes. No messages or other values were saved.")
    return 0


def _prove(a: argparse.Namespace) -> int:
    from .prove import describe, prove, weights

    from .pr import comment

    root = Path(a.root)
    try:
        found = prove(root, root / a.folder, a.against, a.script)
    except ValueError as err:
        if a.markdown:
            Path(a.markdown).write_text(comment(None, None, None, folder=a.folder, trouble=str(err)), encoding="utf-8")
        raise
    before, after = found.pop("before"), found.pop("after")
    if a.markdown:
        Path(a.markdown).write_text(comment(found, before, after, folder=a.folder), encoding="utf-8")
    print(describe(found))
    if after:
        print(weights(before, after))
        record(after, before, {**found, "against": a.against}, root / a.folder)
    return 0 if found["proved"] else 1


def _fix(a: argparse.Namespace) -> int:
    from .fix import fix, preview
    from .prove import weights

    root = Path(a.root)
    if a.dry_run:
        print(preview(json.loads((root / a.folder / "profile.json").read_text(encoding="utf-8")), a.ids))
        return 0
    found = fix(root, root / a.folder, a.ids, script=a.script, tests=a.test, model=a.model, say=lambda t: print(t, flush=True))
    before, after, skipped = found.pop("before"), found.pop("after"), found.pop("skipped")
    if skipped:
        print("\nSkipped, still open:")
        for f in skipped:
            print(f"  [{f['id']}] {f['title'].replace('`', '')}\n    {f['why']}.")
    if not found["fixes"]:
        print("\nNothing was changed." + ("" if before["findings"] else " There's nothing here that needs fixing."))
        return 1 if found["failed"] else 0
    print(f"\n{found['words']}\n{weights(before, after)}")
    out = record(after, before, found, root / a.folder)
    print(f"\nOn branch {found['branch']}, {len(found['fixes'])} commit{'s' if len(found['fixes']) > 1 else ''}. Your working copy is unchanged."
          f"\n  Look:   git diff HEAD...{found['branch']}\n  Keep:   git merge {found['branch']}\n  Drop:   git branch -D {found['branch']}\n  Map:    {out}")
    return 1 if found["failed"] else 0


def _compare(folder: Path, now: dict) -> int:
    before = json.loads((folder / "previous.json").read_text(encoding="utf-8"))
    a, b = before["state"], now["state"]
    print(f"State   {human(a['size'])} -> {human(b['size'])}\nWaste   {waste_change(a, b)}")
    print(f"Stored  {human(before['storage']['changed_per_turn'])} -> {human(now['storage']['changed_per_turn'])} a turn, if only changed keys are saved")
    if before.get("prompts") and now.get("prompts"):
        print(f"Prompts {before['prompts']['per_turn']:,} -> {now['prompts']['per_turn']:,} tokens a turn")
    old, new = ({k["name"]: k["size"] for k in d["keys"]} for d in (before, now))
    changed = sorted((n for n in old.keys() | new.keys() if old.get(n, 0) != new.get(n, 0)), key=lambda n: new.get(n, 0) - old.get(n, 0))
    for n in changed[:20]:
        print(f"  {n}: {human(old[n]) if n in old else 'new'} -> {human(new[n]) if n in new else 'gone'}")
    if before["runs"]["turns"] != now["runs"]["turns"]:
        print(f"Careful: {before['runs']['turns']} turns before, {now['runs']['turns']} now, so these aren't the same runs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
