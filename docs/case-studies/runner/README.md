# Run the case studies yourself

Windows PowerShell, Python 3.13 and [uv](https://docs.astral.sh/uv/). The small run cost us $0.40 and the full one $1.55.

```
git clone --branch v0.7.1 https://github.com/TauricResearch/TradingAgents projects/TradingAgents
git clone https://github.com/assafelovic/gpt-researcher projects/gpt-researcher
git -C projects/gpt-researcher checkout 972de01
uv venv --python 3.13 envs/ta
uv pip install --python envs/ta/Scripts/python.exe -e projects/TradingAgents git+https://github.com/Routask-Research/stateweight langgraph-checkpoint-sqlite
uv venv --python 3.13 envs/gr
uv pip install --python envs/gr/Scripts/python.exe -r projects/gpt-researcher/requirements.txt json5 git+https://github.com/Routask-Research/stateweight
.\run.ps1          # small: one stock, one report
.\run.ps1 -Full    # three stocks at 1 and 5 rounds, three reports
```

It asks for an OpenAI key without showing it. The key goes only to the two projects, and never to a file. Each test stops at a spending limit (`-Limit`). Prices are written in `guard.py`: check that they're still right.

The published findings were worked out again from these runs after fixing two mistakes the full run exposed in stateweight: it hid repeated text when *another* step used the cache, and it suggested merging the calls of a step that works through a list.
