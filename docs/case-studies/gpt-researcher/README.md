# Case study: gpt-researcher

[gpt-researcher](https://github.com/assafelovic/gpt-researcher) is a popular open-source project that writes research reports. We ran its multi-agent LangGraph version (8 steps, commit `972de01`), unmodified.

**In short:** every key is read. But three steps each send all of `research_data` to the model, and nothing is ever read back from the cache. Fixing both could cut about 16% of the cost.

![The Cost page](cost.png)

## The runs

Three questions, one report each: AI hype, heat pumps, and coral bleaching. Three sections a report, real web search with DuckDuckGo, GPT-6 Sol. 23 December 2026.

| Average per report | |
|---|---|
| Model calls | 16 |
| Tokens sent | 63,000 |
| Cost, at OpenAI's list prices | $0.34 |
| Costliest step | `researcher`: 47% of it, in 9 calls |
| State at the end | 116 KB, of which the finished report is 49 KB |
| Written to the cache | 60,000 tokens |
| **Read back from it** | **0** |

The screenshot shows $0.31 instead of $0.34, because stateweight's Cost page doesn't count the extra charge for writing to the cache.

## What we'd change

1. **Put `research_data` first in the prompt.** It goes in full to `writer`, `fact_checker` and `visualizer`: 38% of everything sent. Each of those prompts opens with a different role, so no two start the same way. As a first message, word for word the same, two of the three could read it from the cache: about 11% of the cost.
2. **Don't write what nobody reads.** The other prompts are used once, and writing them to the cache costs 25% extra: about 5% of the cost. [OpenAI's guide](https://developers.openai.com/api/docs/guides/prompt-caching) explains how to choose what gets written.
3. **Before adding a checkpointer:** `initial_research` (17 KB) is only read by `planner`, the second step, but every later step carries it. The graph saves nothing today, so it's free for now.

Both savings are worked out from the real token counts and prices. We didn't run a changed version, and moving the role can change the answers.

## Limits

- Three reports. Web pages differ every time, so sizes will too, and some sites refused to be read.
- `researcher` runs its own subgraph for each section. stateweight measures it from outside.
- We didn't judge the quality of the reports.

## Repeat it

The scripts are in [`../runner`](../runner/README.md). The measurements are in [`3-questions.json`](3-questions.json), and every model call is in [`3-questions-calls.jsonl`](3-questions-calls.jsonl).
