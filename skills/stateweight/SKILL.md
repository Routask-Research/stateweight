---
name: stateweight
description: "Weigh a LangGraph app's state: run the graph, then draw an interactive map of every node and state key showing what is heavy, which node put it there, who reads it, and where it is wasted, with fixes and what-ifs. It is saved as a self-contained stateweight-report/index.html. Use whenever the user wants to know why their LangGraph state, checkpoints, threads or checkpoint database are big, slow or expensive; what is in the state; which keys are unused, duplicated or saved again and again; how state would grow (\"what if a conversation runs for 100 turns?\"); whether to use a cache, Store, runtime context, UntrackedValue or DeltaChannel; what fills the model's prompt and what it costs; or to fix heavy state and prove the answers didn't change. For LangGraph graphs in Python."
argument-hint: "[path-to-project] [question or what-if]"
allowed-tools:
  - Bash(python ${CLAUDE_SKILL_DIR}/scripts/sw.py scan *)
  - Bash(python ${CLAUDE_SKILL_DIR}/scripts/sw.py show *)
  - Bash(python ${CLAUDE_SKILL_DIR}/scripts/sw.py build *)
  - Bash(python ${CLAUDE_SKILL_DIR}/scripts/sw.py compare *)
---

# stateweight

You produce `stateweight-report/` in the user's project: a map of their graph where every pipe is as thick as the state it carries, and waste is red.

- **Measured:** `profile.json`, from really running the graph. Never edit it or make up numbers for it.
- **You write:** `measure.py` (the run) and `notes.json` (what things are, what the code shows, what-ifs).
- **Generated:** `index.html`.

Arguments: $ARGUMENTS

`SW` below means `<python> ${CLAUDE_SKILL_DIR}/scripts/sw.py`. For `run`, `<python>` must be the project's own interpreter (its `.venv`, `uv run python`, `poetry run python`), since it has to import the graph. In Codex, or if that path wasn't filled in, it's this skill's folder. Nothing gets installed in the project.

## If `stateweight-report/profile.json` already exists

- A question or a what-if: answer it from `SW show` and the code. Read [references/what-ifs.md](references/what-ifs.md) for what-ifs.
- The code changed: run `measure.py` again (step 3), then `SW compare`.
- Otherwise, open it (step 6).

## First run

1. **Find the graph.** `SW scan <root>` lists every `StateGraph` and its state class, and what already looks wrong in the source. It runs nothing. If there are several graphs, take the one the app serves; ask only if you can't tell.

2. **Find a safe way to run it.** The graph really runs, so this step matters most. In order of preference:
   1. an existing test or fixture that drives the compiled graph with fakes;
   2. your own fakes for the model, database and any API the nodes call;
   3. the real model on a development setup, only if the user agrees, since it costs money.

   **Never run it against production.** A local `.env` may well point there. Check where clients are created, don't print secrets, and if you can't be sure what a run would touch, stop and ask. Fakes must return data of a realistic size and shape: a two-line fake document hides the very thing you're measuring. Use invented content, not customers' data.

3. **Write `stateweight-report/measure.py` and run it.**

   ```python
   from stateweight import weigh
   from myapp.graph import graph          # the compiled graph, or the StateGraph

   # outputs: keys only the caller reads, so they aren't reported as unused
   with weigh(graph, outputs=["answer"], name="Support agent") as app:
       for who, messages in CONVERSATIONS.items():
           for text in messages:
               app.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": who}})
       app.report("stateweight-report", root=".")   # root: the code to search for readers
   ```

   - **At least 3 conversations of 3 or more turns**, for different users of the *same* tenant: copies only show up between conversations, and growth only over turns. Reach the main routes.
   - Async graphs: `await app.ainvoke(...)`. If the app calls the graph itself, weigh that same object and call the app.
   - No `thread_id`? Wrap calls in `with app.conversation("ana"):` and pass the state back in as the app does.
   - Fakes for a model: a LangChain fake model is noticed on its own. In a hand-written one, call `stateweight.prompt(messages)` so the Prompts view knows what was sent.
   - Nodes get a dict that watches reads. Pydantic and dataclass states keep their type.

   Run it from the project's root: `SW run stateweight-report/measure.py`. Keep the file for re-measuring.

4. **Check the numbers against the code before believing them.** Read each finding's nodes and readers.
   - "Nobody reads it" means no recorded read and no read by name in the code. Look for what that misses: names built at runtime, state passed whole to a helper, a template, another service reading the checkpoint, the caller. If you find a reader, add the key to `outputs` or say so in the note.
   - `idle` keys weren't read *in these runs*. Never call them unused.
   - `repeat:` (a key holds its own text twice): look for who reads each copy, including reports and screens outside the graph, before proposing to drop one.
   - `overlap:` (two keys say the same): one may be a fallback for the other. Find when each is used.
   - `again:` (a step gives back what the state already holds): check whether it must look every time because the data can change.
   - `resent:` and `cache:unread`: read how the prompt is built. A cache reuses only an opening that is exactly the same, and the rules differ by provider and model, so look them up. Never state a saving you didn't measure.
   - Turns that failed, or few nodes reached, mean the picture is partial. Fix `measure.py` or say so.

5. **Write `stateweight-report/notes.json`**, then `SW build`. Read [references/fixes.md](references/fixes.md) first.

   ```json
   {
     "project": { "summary": "Answers customers and tracks orders." },
     "nodes": { "load_shop": { "label": "Load the shop", "summary": "Fetches the handbook and catalog" } },
     "keys": { "handbook": { "summary": "The shop's policies, as one text." } },
     "findings": { "duplicate:handbook": { "note": "Only `answer` needs it, and `loader.py:20` already caches the query. Read it there and drop the key." } },
     "hypotheticals": [ { "question": "What if you add a second shop?", "answer": "…", "keys": ["handbook"] } ]
   }
   ```

   - Finding ids are in `profile.json`. A note says what *this* code shows and the fix that fits it, with `file:line`. Skip findings you have nothing to add to. If the built-in fix is wrong here, say that.
   - 2–4 what-ifs that matter for *this* app: its growth, its next feature, its deploy. Show the arithmetic and name the assumptions. See [references/what-ifs.md](references/what-ifs.md).
   - Node summaries fit on one line (about 40 characters). Plain words. Never put values from the state in notes.

6. **Show it.** Start `SW open stateweight-report --root <root>` in the background and give the user the URL it prints. The Ask bar then answers with their own Claude Code, read-only. Without a browser on this machine, point them to `stateweight-report/index.html`, which works on its own.

7. **Report**, in a few lines: how heavy a conversation is and how much of it is waste; the one or two fixes that matter, with what each saves; what the model reads each turn, if one key dominates it; what the runs didn't cover. Tell them to click a key to follow it through the graph, and that **Replay a turn** shows it step by step. Then offer to make the fixes. Don't edit their code before they say so.

## If the app already sends traces to LangSmith

`stateweight langsmith PROJECT --root .` draws the map from real traffic without running anything. Offer it when running the graph would need a lot of fakes.

- Ask the user which project, and suggest a development one. Traces can hold real people's messages, so don't pick a production project yourself.
- Easiest for the user: `stateweight open --root .`, then **Connect LangSmith** in the page. It explains how to make a key for one workspace.
- Never ask for the key in chat, read it, print it, or open the project's `.env`. The user pastes it in that page, or runs the command themselves with `--env-file`.
- Which keys each step reads is worked out from the code here, not observed. Say so when it matters, and check the code before calling a key unused.
- Read `enough` in profile.json first: it says what's missing and what to log. Don't state an average as fact when its verdict is `no`.
- `cost` has tokens and dollars by step. For dollars, use what `stateweight show` prints: it knows list prices, bills cached tokens at their own rates, and says what each finding would cut. If it prints no cost, a model has no price: say so, and don't compare steps by tokens.
- `prove` and `fix` still need a `measure.py`.

## Fixing

One finding at a time, following [references/fixes.md](references/fixes.md). You make the edits; stateweight checks them:

1. The code to compare with must be committed. Ask before committing anything yourself.
2. Make the edit. Don't touch `measure.py`: the same turns have to run on both versions.
3. `SW prove` (add `--against REF` for another version). It records the old code's run once, replays it on both versions, and compares steps, prompts and answers. The recording run is real, so the rule about never running against production applies here too.
4. `PROVED`: run the project's tests, then report the verdict and the before and after. Pass on what it says it didn't cover.
5. `NOT PROVED`: the lines below say which turns and keys differ. Fix the edit or undo it. Never explain a difference away.

If it can't compare at all, it says why. The usual reasons: a clock or random id in the prompt (fix that value in `measure.py`), or a service that isn't called through httpx or requests (give it a fake).

Trimming messages or sending less to the model changes the prompts on purpose, so `prove` will report a difference. Compare real answers with the user instead.

`SW fix` does all of this unattended on a new branch, using a second Claude Code. Mention it for later; inside a session, edit and `prove`.

To keep it fixed, offer a budget in their tests or CI:

```python
app.assert_under(state="10KB", waste=0.1)      # in a test
```
```
stateweight check --state 10KB --waste 10%     # on the last measurement
```

## Good to know

- Sizes are the bytes LangGraph's own serializer writes, before a database compresses them.
- The report holds key names, node names, file paths and sizes, never values. It ignores itself in git.
- A subgraph node is measured from outside. To see inside, weigh the subgraph on its own.
