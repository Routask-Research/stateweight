"""Started by run.ps1. Checks the key, then runs each test with a clean environment: the tests see this key and none of your others."""
import json, os, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent
size, only, limit = sys.argv[1], sys.argv[2], sys.argv[3]
key = os.environ.pop("SW_TEST_KEY", "")
base = os.environ.get("SW_TEST_BASE", "https://api.openai.com/v1")  # only my dry run changes this
if not key.startswith("sk-"):
    sys.exit("That doesn't look like an OpenAI key: they start with sk-. Nothing was run.")
for model in ("gpt-6-luna", "gpt-6-sol"):
    try:
        urllib.request.urlopen(urllib.request.Request(f"{base}/models/{model}", headers={"Authorization": f"Bearer {key}"}), timeout=20).close()
    except urllib.error.HTTPError as e:
        if e.code == 401:
            sys.exit("OpenAI says this key isn't valid. Nothing was run.")
        if e.code == 404:
            sys.exit(f"This key can't use {model}. Allow it in the key's project, then try again. Nothing was run.")
    except OSError as e:
        sys.exit(f"Couldn't reach OpenAI ({type(e).__name__}). Nothing was run.")

out = here / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}-{size}"
home = out / "home"
home.mkdir(parents=True)
keep = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "COMSPEC", "PATHEXT", "WINDIR", "NUMBER_OF_PROCESSORS") if k in os.environ}
env = {**keep, "USERPROFILE": str(home), "HOME": str(home), "LOCALAPPDATA": str(home), "APPDATA": str(home), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
       "PYTHONUNBUFFERED": "1", "OPENAI_API_KEY": key, "OPENAI_BASE_URL": base, "SW_LIMIT": limit, "SW_OUT": str(out)}
jobs = []
if only in ("ta", "both"):
    jobs += [("ta", "1")] + ([("ta", "5")] if size == "full" else [])
if only in ("gr", "both"):
    jobs += [("gr", "1")]
print(f"Running {len(jobs)} test{'s' if len(jobs) > 1 else ''} at the same time. Each stops at about ${limit}. This takes a while; the details go to\n{out}\n")


def run(kind: str, rounds: str) -> None:
    name = f"{kind}-{rounds}"
    with open(out / f"{name}.log", "w", encoding="utf-8") as log:
        p = subprocess.Popen([str(here / "envs" / kind / "Scripts" / "python.exe"), str(here / f"{kind}.py"), name, rounds, size], cwd=out, env=env,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            line = line.replace(key, "[key]")
            log.write(line)
            log.flush()
            if line.startswith("##"):
                print(f"[{name}] {line[2:].strip()}", flush=True)
        if p.wait():
            print(f"[{name}] stopped early (code {p.returncode}). See {name}.log")


threads = [threading.Thread(target=run, args=j) for j in jobs]
[t.start() for t in threads]
[t.join() for t in threads]
found = [f for f in out.rglob("*") if f.is_file() and key.encode() in f.read_bytes()]
for f in found:
    f.write_bytes(f.read_bytes().replace(key.encode(), b"[key]"))
total = sum(json.loads(f.read_text())["dollars"] for f in out.glob("*/spend.json"))
print(f"\nDone. About ${total:.2f} in total by these tests' own count; your OpenAI usage page has the exact figure.")
print("The key isn't in any result file." if not found else f"The key had been written to {len(found)} file(s); it's been removed.")
print(f"Results: {out}")
