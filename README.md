<p align="center">
  <img src="docs/brand/banner.png" alt="State Weight: like a bundle analyzer, for your LangGraph state. In the demo, a conversation goes from 27.8 KB to 4.1 KB with the same answers." width="100%">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#what-it-finds">What it finds</a> ·
  <a href="#fix-it-and-prove-nothing-broke">Fix and prove</a> ·
  <a href="#already-on-langsmith-start-there">LangSmith</a> ·
  <a href="docs/case-studies/tradingagents/README.md">Case study</a> ·
  <a href="#what-it-cant-see">Limits</a>
</p>

LangGraph hands the state to every step and saves it as the conversation goes. It's easy to put a whole document in there, or leave a debug key behind, and never notice.

**State Weight shows you what's heavy, which step put it there, who reads it, and what it costs.** It runs on your machine.

Design based on [Floorplan](https://github.com/haydenschmitty/floorplan) by Hayden Smith (MIT), which maps whole codebases. See [NOTICE.md](NOTICE.md).

![The map: every pipe is as thick as the state it carries, and waste is red](docs/images/map.png)

## Quick start

**No LangSmith, no setup, nothing installed?** With [uv](https://docs.astral.sh/uv/), from any folder:

```
uvx --from git+https://github.com/Routask-Research/stateweight stateweight scan path/to/your/project
```

It only reads your source and runs nothing. If a list in your state doubles itself, it says so first.

**To weigh a real run**, install it next to your graph and wrap the graph. No account or key is needed, and nothing leaves your machine:

```
pip install git+https://github.com/Routask-Research/stateweight
```

```python
# measure.py
from stateweight import weigh
from myapp.graph import graph                      # your compiled graph, or the StateGraph

with weigh(graph, outputs=["answer"]) as app:      # outputs: keys only the caller reads
    for text in ["Hi", "Where's my order?", "Thanks"]:
        app.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": "ana"}})
    app.report("stateweight-report", root=".")
```

`python measure.py`, then `stateweight open`. Keep that file in `stateweight-report/`: `prove` and `fix` run it again.

| You have | Do this |
|---|---|
| Traces in LangSmith | `stateweight open`, then **Connect LangSmith**. Nothing runs. [More](#already-on-langsmith-start-there) |
| Claude Code or Codex | Install the plugin and ask *"What's making my LangGraph state so big?"* [More](#use-it-with-claude-code-or-codex) |
| A graph you can run | Wrap it with `weigh(graph)`. [More](#use-it-from-python) |
| Only the source code | `stateweight scan` |
| A checkpoint database | `stateweight xray checkpoints.db`. It only reads. [More](#x-ray-a-checkpoint-database) |

Just curious? Clone this and run `python examples/bookshop.py`: no keys needed.

## Follow a key

Pick a key to follow it. Green: on its way to a step that reads it. Red: nobody ahead will.

![Following one key through the graph](docs/images/trace.png)

## What it finds

| | |
|---|---|
| **Nobody reads it** | No step or router read the key, and no code in your project reads it by name |
| **Same in every conversation** | A document or catalog copied into each one, instead of shared |
| **Saved again, unchanged** | Usually a step that returns `{**state, ...}` |
| **Grows every turn** | A list nothing trims |
| **Repeated in every model call** | The same text sent to the model each time |
| **Sent again within one run** | The same text handed to several agents, where the provider's cache can't reuse it |
| **Holds its own text twice** | A transcript kept whole, by speaker, and as the latest reply |
| **Two keys that say the same** | The same document in two formats |
| **Looked up again, same answer** | A step that repeats a lookup the state already answers |
| **A list that doubles itself** | `return {**state, ...}` with an `operator.add` list appends the list to itself. `stateweight scan` finds it without running anything |
| **Cached but never read back** | You pay to write the cache, and no later call uses it |

Each comes with a fix, what it saves, and what to be careful about. The fixes are tested against real LangGraph in [`tests/test_fixes.py`](tests/test_fixes.py).

## Fix it, and prove nothing broke

```
stateweight fix
```

Want to see the difference first? Press **Preview** on a finding: the lines shrink and the bill drops as they would after the fix. `stateweight fix --dry-run` prints the same for all of them. Neither touches your code.

Your own Claude Code makes each fix on a separate branch. stateweight then replays the same conversations on the old and the new code, and keeps the fix only if every turn takes the same steps, sends the model the same prompts and ends with the same answers. On the demo:

```
PROVED  10 of 10 turns identical: same answers, same way through the graph, same 20 prompts to the model.
State  27.8 KB -> 4.1 KB a conversation
Waste  85% -> 0%
Saved  51.6 KB -> 1.7 KB a turn
```

![The map after the fix, with the proof: 10 of 10 turns identical](docs/images/proved.png)

Your working copy isn't touched: merge the branch or drop it. Prefer to edit by hand, or with another agent? `stateweight prove` checks your changes against the last commit the same way.

## Put the proof on every pull request

> ### 10 of 10 turns identical, state 85% lighter
> Same answers, same way through the graph, same 20 prompts to the model.

```yaml
# .github/workflows/stateweight.yml
name: State Weight
on: pull_request
permissions:
  contents: read
  pull-requests: write
jobs:
  prove:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with: { fetch-depth: 0, persist-credentials: false }
      - uses: actions/setup-python@v7
        with: { python-version: "3.13" }
      - run: pip install -r requirements.txt       # what your graph needs, but not your project itself
      - uses: Routask-Research/stateweight@main    # or the commit you've checked
```

Commit the script it runs first: `git add -f stateweight-report/measure.py`. Each push updates the same comment.

- **It only informs.** A change in behaviour is often the point of a pull request, so the job passes. Set `fail-on-change: "true"` to make it fail.
- **The step that runs your code isn't given the token** that writes the comment. Pull requests from forks can't comment, so their result is in the job's summary.
- **Use a fake model in `measure.py`**, or give the job a key: the old code calls the model once, and the rest is replayed. Keep `on: pull_request`; `pull_request_target` would hand your secrets to anyone's fork.

## See what it costs, and which step to blame

![The Cost page: dollars per 1,000 turns, by step, by model and by conversation](docs/images/cost.png)

The map marks the **costliest step**. The Cost page shows dollars per 1,000 turns, per conversation and per month; what you pay for (state, the rest of the prompt, replies); how long people wait for the model; and steps that ask it twice when once might do. Dollars are LangSmith's own when it has a price for the model. Otherwise they use OpenAI's and Anthropic's list prices, which you can change, or the ones you type for any other model. Reading from the provider's cache and writing to it are billed at their own rates. stateweight never guesses a price: with several models, shares stay "unknown" until each has one.

Findings are ranked by what fixing them would cut from the bill. What they keep **stored** is shown apart, since most stored text never reaches the model.

### What would caching save?

```
stateweight simulate
```

It replays the prompts you recorded against OpenAI's and Anthropic's caching rules, and shows dollars before and after. No model is called. On [TradingAgents](docs/case-studies/tradingagents/README.md) at 5 rounds:

```
                               read back     written   per 1,000 turns
  As billed                       85,836     998,928           $131.89
  As sent, replayed               23,183   1,063,468           $134.43    +2%
  Without paid caching                 0           0           $114.46   -13%
  Shared text first, at best     711,441     101,865            $93.97   -29%
```

The second row is the check: the rules alone come within 2% of the real bill. The last one is a ceiling, because it knows every later call. Measuring with a fake model? Add `--model gpt-5.6-luna` to price it as that one. The measurement keeps the length of each piece of a prompt and which pieces repeat, never the text.

The Prompts page goes one level deeper: how much of each call came from which state key, and what's repeated word for word every time.

![The Prompts view: how much of each model call came from which state key](docs/images/prompts.png)

## X-ray a checkpoint database

```
stateweight xray checkpoints.db
stateweight xray --env DATABASE_URL
```

Which key fills the tables, and how much is old history? This is the database of the 5-round case study:

```
  On disk       21.4 MB
  Threads       3, with 159 checkpoints. The biggest thread holds 5.5 MB
  Old versions  95%, 19.8 MB: everything but the newest checkpoint of each thread

  Key                                               size   share    copies    old
  investment_debate_state                         9.2 MB     62%        90    96%
  risk_debate_state                               2.7 MB     18%        90    90%
```

It reads LangGraph's SQLite and Postgres tables (`pip install "stateweight[postgres]"` for the second), and can't change them:

- **Read-only.** SQLite is opened read-only, without creating files next to the database. Postgres is read in one read-only transaction that is rolled back. For more certainty, give it a role that may only read, or a replica.
- **It stops by itself** after 30 seconds (`--timeout`), and opens at most 2,000 checkpoints to weigh the keys (`--rows`). Beyond that, it says the sizes are estimated.
- **No values.** They're measured without being decoded, and thread ids are only counted.

## Already on LangSmith? Start there

```
stateweight open
```

Nothing measured yet? The map opens on **Connect LangSmith**, and there's a button for it afterwards. Paste a key, pick the workspace and the project, and it draws your graph from real traffic. Nothing runs, so there's no fake data to write.

![The Connect window, with how to make a key that opens one workspace only](docs/images/connect.png)

**Use a service key for one workspace, with an expiry date.** The window shows how to make one. A personal token works too, but opens everything you can open. A tracing key can't read, so it won't work.

**What happens to the key.** It stays in the memory of the stateweight process on your computer. It's never written to disk, never shown again, never put in a log or an error, and goes only to the LangSmith address you picked. It's forgotten after 15 quiet minutes, when you press *Forget the key*, or when you stop stateweight. The page can't send anything to other sites: its security policy forbids it. If you'd rather not paste it at all, set `LANGSMITH_API_KEY` in the terminal first and press *Use it*.

**What happens to your traces.** They can hold your customers' messages, so they're measured in memory and never saved. The report has key names, step names, sizes, costs and the project's name, and conversations become "chat 1", "chat 2". stateweight only sends requests that read.

### Is it enough data?

![The Data check: what's missing, and what to log next](docs/images/check.png)

The **Data check** says whether the traces hold enough to trust, and what to log next if they don't, with the code to add:

- too few turns, or turns that don't say which conversation they belong to
- steps nobody reached (with a ready question for Claude: which messages would reach them?)
- hidden inputs, model calls that bypass tracing, missing token counts or prices
- steps that spend time on something no trace explains, usually a database

### From the command line

```
stateweight langsmith my-project --root path/to/your/graph --since 30d --turns 300
```

It takes `LANGSMITH_API_KEY`, `LANGSMITH_ENDPOINT` (outside the US) and `LANGSMITH_WORKSPACE_ID` (if the key opens several) from the environment, or from a file with `--env-file`.

**What traces can't say.** Which keys a step read. stateweight works that out from your code, so a step may be shown reading a key it only reads sometimes. For exact reads, and for `prove` and `fix`, run the graph. LangChain message objects also measure about 80 bytes smaller each than in a live run.

## Use it with Claude Code or Codex

```
/plugin marketplace add Routask-Research/stateweight
/plugin install stateweight@stateweight
```

Then ask: *"What's making my LangGraph state so big?"* It finds your graph, runs it with fake data, reads your code to check each finding, and opens the map. Each finding has a **Fix with Claude** button that copies a ready request, and you can ask what-ifs on the map: *"What if the shop adds 500 more books?"*

## Use it from Python

```python
from stateweight import weigh

with weigh(graph, outputs=["answer"]) as app:      # your StateGraph or compiled graph
    for text in ["Hi", "Where's my order?", "Thanks"]:
        app.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": "ana"}})
    app.report(root=".")                           # writes stateweight-report/index.html
```

```
stateweight open        the map: ask it questions, or connect LangSmith
stateweight scan        what the source alone shows, without running anything
stateweight fix         fix findings on a branch, keeping only what is proved identical
stateweight prove       your own changes against the last commit
stateweight simulate    what the provider's cache costs you, and could, without calling a model
stateweight xray        what fills a checkpoint database, by key and by age
stateweight compare     this measurement against the last one
stateweight check --state 10KB --waste 10%         fails your build when state gets heavy
```

In a test: `app.assert_under(state="10KB", waste=0.1)`. Waste is what nobody reads, what every conversation copies, and text a key holds more than once.

Run several conversations of a few turns: copies show up between conversations, and growth shows up over turns. Try the demo with `python examples/bookshop.py`.

## On real projects

Nine runs with real models and real data, on two popular projects, unmodified:

- **[TradingAgents](docs/case-studies/tradingagents/README.md)**, agents that debate a stock. With 5 rounds of debate, 47% of its state is text it already holds. The debaters wrote 866,000 tokens to the provider's cache and read back **none**, although 63% of what they send starts exactly like an earlier prompt.
- **[gpt-researcher](docs/case-studies/gpt-researcher/README.md)**, agents that write research reports. One key is 38% of everything sent to the model, because three steps each get all of it. Nothing is read from the cache there either.

## What other projects keep in their state

We read the source of 50 popular LangGraph projects: [what we found](survey/README.md).

## What a proof does and doesn't show

`prove` and `fix` run your `measure.py` three times: once on the old code, recording what the model and other services answer, then on the old and the new code with those answers replayed.

- **A replay sends nothing.** Requests made with httpx or requests, which covers the OpenAI and Anthropic SDKs, get the recorded answer. Python's own connections to other machines are refused.
- **Libraries that connect outside Python aren't blocked**, such as some database drivers and gRPC, and neither is anything on your own machine. Give those a fake in `measure.py`: it runs three times, so a real insert would happen three times.
- **It covers the turns you recorded.** It says how many steps they reached. Pass `--test "pytest -q"` to run your tests on each fix too.
- **What changes by itself**, like a timestamp, is left out and named.
- **Fixes that change what the model sees**, such as trimming messages, can't be proved this way. `fix` leaves those to you, and lists what it skipped and why.
- It needs git, and `measure.py` in `stateweight-report/`. The skill writes that file for you.

## What it can't see

- **Only what ran.** A key that no run read is called "not read in these runs", never "unused", unless the code was searched too.
- **A step that handles the whole state at once** (`{**state}`, `state.items()`) may read keys unseen. The finding says so.
- **Reads outside your project**, such as another service reading the checkpoint tables. Name those keys in `outputs`.
- **Inside a subgraph.** It's measured from outside; weigh it on its own to look in.
- **Prompts from a hand-written fake model**, unless it calls `stateweight.prompt(messages)`. LangChain models and SDKs that use httpx are noticed on their own.
- **Short values in prompts.** Text is traced to its key by matching runs of words, so a single word or number isn't.
- Sizes are what LangGraph's serializer writes, before your database compresses it.

## Your data

Everything runs on your machine. The report holds key names, step names, file paths and sizes, never the values in your state, and it keeps itself out of git. Questions in the Ask bar go to your own Claude Code, which gets those measurements and can read your project's code, but not edit it.

`fix` lets Claude Code read and edit files in a temporary checkout, with no shell. The edited code then runs on your machine. While a fix is being proved, the recorded answers and your state's values sit in a temporary folder, which is deleted at the end.

## Requirements

Python 3.11+ and langgraph 0.6+. Tested on langgraph 0.6, 1.0, 1.1, 1.2 and 1.3.

## Name

The project is State Weight. The package, the command and the plugin are `stateweight`.

## Licence

MIT. Not affiliated with Floorplan or LangChain.
