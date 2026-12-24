"""Repeat the survey: find public LangGraph projects, download their source, and check it.

    python survey/survey.py FOLDER

Repositories are only read, never run or imported. Needs the GitHub CLI for the search.
Hits still have to be read by a person: see "How" in README.md.
"""
import json
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SEARCHES = ("topic:langgraph language:python archived:false fork:false", "langgraph in:name,description language:python archived:false fork:false")
KEEP = {".py", ".ts", ".tsx", ".js", ".jsx", ".html", ".j2", ".jinja", ".jinja2", ".yaml", ".yml", ".txt", ".prompt", ".vue", ".svelte", ".ipynb", ".toml"}
SKIP = {"node_modules", "dist", "build", ".git", "vendor", "site-packages", ".venv", "venv"}
POOL, SAMPLE, MAX_GRAPHS, SECONDS = 200, 50, 10, 100


def search() -> dict[str, int]:
    found = {}
    for query in SEARCHES:
        for page in (1, 2):
            out = subprocess.run(["gh", "api", "-X", "GET", "search/repositories", "-f", f"q={query}", "-f", "sort=stars", "-f", "per_page=100", "-f", f"page={page}"],
                                 capture_output=True, text=True, encoding="utf-8", check=True).stdout
            found.update({r["full_name"]: r["stargazers_count"] for r in json.loads(out)["items"]})
    mine = [(n, s) for n, s in found.items() if not n.lower().startswith("langchain-ai/")]  # LangGraph's own authors
    return dict(sorted(mine, key=lambda r: -r[1])[:POOL])


def fetch(job: tuple[Path, str]) -> str | None:
    """Stream the archive and keep small text sources. Returns the name, or None if it's too big or gone."""
    base, name = job
    out = base / "repos" / name.replace("/", "__")
    if (out / ".done").exists():
        return name
    start = time.time()
    try:
        request = urllib.request.Request(f"https://codeload.github.com/{name}/tar.gz/HEAD", headers={"User-Agent": "stateweight-survey"})
        with urllib.request.urlopen(request, timeout=30) as reply, tarfile.open(fileobj=reply, mode="r|gz") as tar:
            for member in tar:
                if time.time() - start > SECONDS:
                    return None
                path = PurePosixPath(member.name)
                parts = path.parts[1:]
                if (not member.isfile() or member.size > 600_000 or not parts or path.suffix.lower() not in KEEP
                        or any(p in SKIP or p == ".." or re.search(r'[<>:"|?*\\]', p) for p in parts)):
                    continue
                target = out.joinpath(*parts)
                if len(str(target)) < 245:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(tar.extractfile(member).read())
    except (OSError, tarfile.TarError):
        return None
    out.mkdir(parents=True, exist_ok=True)
    (out / ".done").touch()
    return name


def look(job: tuple[Path, str]) -> tuple[str, list[dict]]:
    from stateweight.static import check

    return job[1], check(job[0] / "repos" / job[1].replace("/", "__"))


def main() -> None:
    base = Path(sys.argv[1])
    stars = search()
    with ThreadPoolExecutor(10) as pool:
        names = [n for n in pool.map(fetch, [(base, n) for n in stars]) if n]
    with ProcessPoolExecutor() as pool:
        rows = dict(pool.map(look, [(base, n) for n in names]))
    # The biggest graph of each project stands for it. More than ten graphs is a collection of examples.
    usable = [(n, rows[n][0]) for n in names if rows[n] and len(rows[n]) <= MAX_GRAPHS and rows[n][0]["nodes"] >= 3 and rows[n][0]["keys"] >= 3]
    sample = usable[:SAMPLE]
    (base / "hits.json").write_text(json.dumps(sample, indent=1), encoding="utf-8")
    print(f"{len(names)} projects read, {sum(bool(r) for r in rows.values())} with a graph, {len(usable)} usable, first {len(sample)} by stars:")
    for label, test in (("a key nothing reads", lambda g: g["unread"]), ("a node hands the whole state back", lambda g: g["handed_back"]),
                        ("...appending a list to itself", lambda g: any(h["doubles"] for h in g["handed_back"])), ("messages nothing trims", lambda g: g["untrimmed"])):
        print(f"  {sum(bool(test(g)) for _, g in sample):>3}  {label}")
    print(f"Read them one by one before counting them: {base / 'hits.json'}")


if __name__ == "__main__":
    main()
