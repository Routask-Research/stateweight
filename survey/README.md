# What 50 LangGraph projects keep in their state

**In 24 of 50 popular projects, the source alone shows a state habit worth fixing.** Read on 23 December 2026 with `stateweight scan`, then checked by hand.

![Projects out of 50 with each habit: 15, 9, 6 and 4](chart.png)

| Habit | Projects |
|---|---|
| A step writes a key that nothing in the project reads by name | 15 |
| A step hands the whole state back (`return state`, `{**state, ...}`), so every key is written again | 9 |
| Messages are saved between turns, and nothing in the code trims them | 6 |
| A list is appended to itself | 4 |

Six projects have more than one of the first three. The fourth is a consequence of the second.

## The one to check for today

It takes two harmless-looking lines:

```python
log: Annotated[list, operator.add]      # in the state

return {**state, "done": True}          # in a node
```

LangGraph runs every returned key through its reducer. So this returns the old `log`, and `operator.add` appends it to the old `log`. The list doubles each time the node runs. In one project the list was the chat history, and the node ran every turn.

`return {"done": True}` fixes it. `add_messages` isn't affected, because it matches messages by id.

## How

1. The 200 most-starred results for Python projects with the topic `langgraph`, or "langgraph" in the name or description. LangGraph's own authors were left out.
2. Their source was downloaded and read, never run. Eight archives were too large to fetch in time, so 192 were read, and 146 of them build a graph.
3. Each project is represented by its biggest graph outside tests. It needed at least 3 steps and 3 state keys, in a project with 10 graphs or fewer: more than that is usually a collection of examples. 83 were left, and the 50 with the most stars were kept (193 to 4,614 stars).
4. The scan flagged candidates and stays quiet when unsure. Then every mention of every flagged key outside tests was read, along with the code behind each self-appending list. That removed two unread keys (one is never written, one looks like a result for the caller) and one self-appending list that may always be empty. For messages, only projects that save state between turns were counted.

To repeat it: `python survey/survey.py FOLDER`. It prints the scan's counts before the reading by hand, and projects change, so expect different numbers.

## What this doesn't show

- **How much it costs.** Nothing was run, so there are no sizes. Many of the unread keys are short strings: clutter, not a bill.
- **Every reader.** A key might be read by another service, or by whoever receives the whole state.
- **LangGraph projects in general.** These are popular public ones, and several are courses or demos.
- **What was missed.** The scan can't always tell which function a step runs, so the true counts may be higher.

No project is named here. If you want to know whether yours was in it, run `stateweight scan` on it.
