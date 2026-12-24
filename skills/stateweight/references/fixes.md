# Fixing heavy state

State is what a conversation must remember. Everything else belongs somewhere cheaper. For each heavy key, ask in this order:

1. **Does anyone read it?** No: delete it.
2. **Is it the same for many conversations?** Yes: share it (cache, runtime context, Store) and keep an id.
3. **Can it be fetched or worked out again?** Yes: keep the id, or keep it only while the graph runs (`UntrackedValue`).
4. **Does it grow?** Put a limit on it.
5. **None of these?** It's real state. Leave it alone.

## Which home for what

| Data | Home | In the checkpoint? |
|---|---|---|
| Tenant config, documents, prompts, catalogs | Module cache with an expiry, passed as runtime `context` | No |
| Clients, connections, API keys | Runtime `context`. Never state: checkpoints would hold the secret | No |
| Facts about a user, across conversations | `Store` | No, stored once per user |
| Large tool output, files, images | Object storage or a table; keep the id and a short summary | Id only |
| Something one node hands to the next in the same turn | `UntrackedValue` | No |
| Messages, choices, ids, progress | State | Yes |

A node's **private state is still saved**. Moving a key there tidies the schema and saves nothing.

## Patterns

### A node returns the whole state (`resave`)
```python
-    return {**state, "status": "done"}
+    return {"status": "done"}
```
LangGraph merges the update, so the rest stays. With savers that store changed keys (Postgres, in-memory), this alone can halve storage. On keys with a reducer it is also a bug: the old list is appended to itself.
**Check:** helpers that build on the returned dict, and tests that call the node directly and expect every key.

### Reloading the same data every turn (`resave` on a loader)
Skip the load when the key is there (`if state.get("profile"): return {}`), or better, move it out of the state. Skipping needs a way to notice stale data: an expiry or a version id.

### The same document in every conversation (`duplicate`)
```python
@dataclass
class Ctx:
    handbook: str

def answer(state, runtime: Runtime[Ctx]):
    text = runtime.context.handbook

graph = StateGraph(State, context_schema=Ctx).compile(checkpointer=saver)
graph.invoke(inputs, config, context=Ctx(handbook=load_handbook(tenant_id)))   # load_handbook is cached
```
`context` and `Runtime` need langgraph 0.6+. The cache is per process, which is fine for documents that can be a few minutes old.
**Check:** is it identical by design, or only because the test data is? Would a conversation break if the document changed half-way? Then keep a version id. **Always key the cache by tenant**, or one customer sees another's data.

### Nobody reads it (`dead`)
Remove it from the node's return first, then from the state class. Old checkpoints that still hold it load fine.
**Check:** the caller, analytics jobs reading the checkpoint tables, and front ends that stream state.

### It's needed within a turn, not after (`dead` or `duplicate`, or by reading the code)
```python
docs: Annotated[list, UntrackedValue]
```
Never saved. **Check:** interrupts. After `interrupt()` and resume, or a crash, the value is gone, so the reader must cope or load it again.

### Messages only ever grow (`growth`)
```python
def trim(state):
    return {"messages": [RemoveMessage(id=m.id) for m in state["messages"][:-12]]}
```
Works with `add_messages`. Summarise first if older turns matter. Cut at a user message so a tool result never loses its tool call: providers reject that.
If the full history has to stay, `DeltaChannel` (langgraph 1.2+, beta) stores what was added instead of the whole list again. Its reducer takes a *list* of updates, and a beta format is a risk for data you must keep.

### Big tool results in messages
Keep what the model needs, store the rest by id. A 200 KB search response in `messages` is paid for in every later checkpoint *and* every later model call.

### The same text in every model call (`prompt`)
Two different fixes. Pick by asking whether the model needs all of it:
- **Only part of it matters per question:** choose the part first (by section, or by search) and send that. This changes answers, so compare real ones before and after.
- **It needs all of it:** put the stable text at the very start of the prompt, before the date, the user's name or the messages, and turn on the provider's prompt caching. One changing word near the top stops the rest from being cached.

Moving a document out of the state doesn't make prompts smaller. Say so if the user expects it to.

### A list that doubles
`return {**state, ...}` with a key that uses `operator.add` appends the list to itself each time. `stateweight scan` names these. Return only what changed. `add_messages` is safe from it, since it matches ids.

## Not worth doing

- Shortening key names, or compressing by hand.
- Splitting one key into many without changing who loads it.
- Shaving a state that's already a few KB. Say it's fine.
- Moving to another saver to hide a copy problem. Fix what's saved first.
