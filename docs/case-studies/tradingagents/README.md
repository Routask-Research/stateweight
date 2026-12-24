# Case study: TradingAgents

[TradingAgents](https://github.com/TauricResearch/TradingAgents) is a popular open-source LangGraph project: 13 steps that research a stock, debate it in rounds, and decide. We ran version 0.7.1, its last Python release, unmodified.

**In short:** every key is used. But the debate keys hold the same text two or three times, and the debaters pay to write to a cache they never read. Fixing the prompts could cut about 20% of the cost at 5 rounds, and about 6% at the default 1 round.

![The map at 5 rounds: 47% of the state is repeated text](map.png)

## The runs

NVDA, KO and BTC-USD, each at 1 debate round (the default) and at 5. GPT-6 Luna and GPT-6 Sol, which are the project's defaults, with real market data and news. Reddit refused our requests, so its posts are missing. Checkpoints were on; the project leaves them off by default. 23 December 2026.

| Average per run | 1 round | 5 rounds |
|---|---|---|
| Model calls | 17 | 37 |
| Tokens sent | 88,000 | 363,000 |
| Cost, at OpenAI's list prices | $0.04 | $0.13 |
| State at the end | 80 KB | 257 KB |
| **Of it, text the same key already holds** | **37%** | **47%** |
| Written to the cache by the debaters | 34,000 tokens | 289,000 tokens |
| **Read back by the debaters** | **0** | **0** |

## 1. The debaters pay for a cache they never read

At 5 rounds, 63% of what the debaters send starts exactly like an earlier prompt of the same run. Still, nothing was read back.

The reason is how the prompts are built: each one is **a single message** that ends with the latest arguments. From GPT-5.6 on, OpenAI's automatic mode saves up to the end of a message ([guide](https://developers.openai.com/api/docs/guides/prompt-caching)), and that message is different every time. So each call pays the 25% extra to save a prompt that no later call matches. Across all steps, that extra is about 11% of the bill at 1 round and 15% at 5.

**Fix:** split the prompt into messages, with what's shared first, and mark where the shared part ends.

| Worked out from the real prompts and prices | 1 round | 5 rounds |
|---|---|---|
| The four reports first, then everything else | 6% cheaper | 13% cheaper |
| The reports, then the debate so far, then the role | 6% cheaper | 20% cheaper |

These are percentages of the whole run. `stateweight simulate 5-rounds.json` works out the ceiling from the same calls: 29% at 5 rounds and 15% at 1, if every piece of shared text went first in the best order, managers included. Its replay of the prompts as they were sent comes within 2% of the bill at 5 rounds and 4% at 1; nearly all the difference is in the analysts, whose tool descriptions these recordings left out.

We didn't run the changed version. Moving the role to the end can change the answers, so compare them.

## 2. The debate keys hold their own text two or three times

`risk_debate_state` keeps the full transcript, each speaker's lines again, and each one's latest reply again. `investment_debate_state` does the same with two speakers.

With checkpoints on, the whole object is saved again at every debate step: about 5 MB a run at 5 rounds. A finished run clears its own checkpoints, so this is size in flight, not a database that keeps growing.

**Fix:** keep one list of `{by, text}` entries with a reducer, and build the other views from it. The command line and the saved reports read the per-speaker fields, so they'd need to build them too.

## 3. Two calls are most of the bill

The two managers use the bigger model. They make 2 of the 17 calls at 1 round and are 63% of the cost; at 5 rounds, 55%. By tokens alone they look small.

## Limits

- Three runs per setting. Texts, prices and news differ every time.
- We didn't judge the quality of the decisions.
- The analysts work inside their own subgraphs, which stateweight measures from outside.
- **How good is the storage estimate?** At 5 rounds stateweight said 4.92 MB a run, and the main graph's checkpoints added up to 5.04 MB. The whole SQLite file was 7.5 MB a run, because it also holds pending writes and the subgraphs' checkpoints, which stateweight doesn't count.

## Repeat it

- **With real models:** the scripts are in [`../runner`](../runner/README.md).
- **For free, with a made-up model:** [`measure.py`](measure.py) and [`prefix.py`](prefix.py), next to a clone of the project at `v0.7.1`. `python measure.py deep 5 sqlite`, then `python prefix.py deep`. It finds the same patterns, with smaller sizes.

The measurements are in [`1-round.json`](1-round.json) and [`5-rounds.json`](5-rounds.json), and every model call is in the `-calls.jsonl` files.
