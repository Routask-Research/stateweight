# Answering a what-if

Use numbers from `profile.json` and keep three things apart: **measured**, **worked out from measurements**, **assumed**. State every assumption that would change the answer. Give a rounded figure, not false precision. If the runs can't answer it, say which run would, and offer it.

## The arithmetic

- State now: `state.size` per conversation. One key: `keys[].size`, largest seen `max`.
- Stored per turn: `storage.changed_per_turn` for savers that store changed keys (Postgres, in-memory), `storage.full_per_turn` for savers that store everything at each step (SQLite).
- Growth: slope of `keys[].growth`, which is the size after each turn.
- A list saved whole after every change costs about `slope × turns² / 2` in total. At twice the turns, four times the bytes.
- All conversations: `size × open conversations`. Checkpoint history: `stored per turn × turns`, kept until someone deletes it.

## Common ones

| What if… | Look at | Usually |
|---|---|---|
| conversations get longer | keys with `growth` | Storage grows with the square; model cost with the length |
| we get 10× the customers | keys that are `shared` | Copies multiply; a cache costs one per tenant |
| one tenant has much more data | the largest `shared` key | Every conversation of theirs grows by it |
| we add a checkpointer | `rewrites`, `storage` | Harmless re-saves start costing |
| we move from SQLite to Postgres | both `storage` figures | Less written, but re-saves now matter |
| we run several replicas | anything moved to a memory cache | Each replica has its own copy, and they can differ for a while |
| we add human approval (`interrupt`) | keys using `UntrackedValue` | They're gone on resume: reload them |
| we split a step into five smaller ones | `storage` | SQLite: five more full copies. Postgres: only what each one writes |
| we run branches in parallel with `Send` | payloads of `Send` | Each task's payload is saved: send ids, not documents |
| we move this to a subgraph | keys shared with the parent | Shared keys are saved in both |
| a tool returns 1 MB | `messages`, or the tool's key | Saved each time that key changes, and sent to the model again |
| we store personal data here | which keys, for how long | Every checkpoint is a copy to delete later. Keep an id |
| we want to delete old checkpoints | history kept | Safe if nobody uses time travel; paused runs need their last one |

The last six come from how LangGraph works, not from a measurement. Test them on the user's version before promising a number.

## Good what-ifs to add to the map

Pick what this app is likely to meet: the largest customer it could sign, the longest conversation it already has, the next node being built. "What if you have a million users?" helps nobody.
