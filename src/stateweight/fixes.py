"""What stateweight knows about fixing state: findings, their fixes, and the what-ifs.

Everything here is deterministic. The skill (skills/stateweight) has a model read the code and
sharpen these for the project; ``references/fixes.md`` is the longer playbook it works from.
The LangGraph features named here are exercised against the real library in tests/test_fixes.py.
"""
from __future__ import annotations

SMALL = 200


def human(size: float) -> str:
    if size < 1000:
        return f"{round(size)} B"
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1024
        if size < 1000:
            break
    return f"{size:.1f} {unit}" if size < 100 else f"{size:.0f} {unit}"


def names(items: list[str], limit: int = 4) -> str:
    items = [f"`{i}`" for i in items]
    if len(items) > limit:
        items = items[:limit] + [f"{len(items) - limit} more"]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""


def waste_of(state: dict) -> tuple[float, float, float]:
    """(bytes nobody reads or every conversation copies, bytes a key repeats inside itself, both as a share of the state).

    Worked out here and not read from ``waste_share``: profiles written by 0.3.0 and before left repeated text out of it."""
    unread, repeated = state["waste"], state.get("repeated") or 0
    return unread, repeated, min(1, (unread + repeated) / state["size"]) if state["size"] else 0


def waste_parts(state: dict) -> str:
    unread, repeated, _ = waste_of(state)
    return f"{human(unread)} unread or copied, {human(repeated)} repeated inside a key"


def waste_change(before: dict, after: dict) -> str:
    a, b = waste_of(before), waste_of(after)
    return (f"{a[2]:.0%} -> {b[2]:.0%}\n  unread or copied       {human(a[0])} -> {human(b[0])}"
            f"\n  repeated inside a key  {human(a[1])} -> {human(b[1])}")


def _severity(share: float) -> str:
    return "high" if share >= .2 else "medium" if share >= .05 else "low"


def _places(where: list[dict], limit: int = 3) -> str:
    return ", ".join(f"{w['file']}:{w['line']}" for w in where[:limit])


# --------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------
def findings(data: dict) -> list[dict]:
    total = max(data["state"]["size"], 1)
    out = []
    tiny_dead = []
    for k in data["keys"]:
        if k["status"] == "dead":
            if k["size"] < SMALL:
                tiny_dead.append(k)
            else:
                out.append(_dead(k, total, data))
        elif k["shared"]:
            out.append(_duplicate(k, total, data))
        elif k["status"] == "idle" and k["size"] >= SMALL and k["size"] / total >= .05:
            out.append(_idle(k, total, data))
        if k["growth"]:
            out.append(_growth(k, total, data))
    out += _resaves(data)
    out += _prompt_findings(data)
    out += _repeated_calls(data) + _unread_cache(data) + _again(data) + _overlaps(data) + _repeats(data) + _resent(data)
    if tiny_dead:
        out.append(_tiny(tiny_dead, total, data))
    order = {"high": 0, "medium": 1, "low": 2}
    out.sort(key=lambda f: (order[f["severity"]], -f["saves"]))
    return out


def _finding(id: str, kind: str, severity: str, title: str, detail: str, keys: list[str], nodes: list[str],
             saves: float, fix: dict, data: dict, saves_what: str = "of state per conversation") -> dict:
    f = {"id": id, "kind": kind, "severity": severity, "title": title, "detail": detail, "keys": keys,
         "nodes": nodes, "saves": round(saves), "saves_what": saves_what, "fix": fix, "note": ""}
    f["prompt"] = _prompt(f, data)
    return f


def _dead(k: dict, total: int, data: dict) -> dict:
    name, writers = k["name"], [n for n in k["written_by"] if n != "__start__"]
    who = names(writers) if writers else "the caller"
    sure = k["sure"]
    return _finding(
        f"dead:{name}", "dead", _severity(k["size"] / total),
        f"Nobody reads `{name}`" if sure else f"`{name}` looks unused",
        f"{who[0].upper() + who[1:]} put{'' if len(writers) > 1 else 's'} {human(k['size'])} in the state, and no node, router or line of code reads it"
        + (" by name." if sure else f" by name. {names(k['blind'])} handled the whole state at once, so check there first."),
        [name], writers, k["waste"],
        {"title": "Stop putting it in the state",
         "steps": [f"Check nothing outside this project reads `{name}` from the graph's result.",
                   f"Remove `{name}` from what {who} {'return' if len(writers) > 1 else 'returns'}, and from the state class.",
                   "If a caller does need it, return it from there, or mark it with outputs=(...) when you weigh."],
         "snippet": f"def {writers[0] if writers else 'node'}(state):\n-    return {{..., \"{name}\": {name}}}\n+    return {{...}}",
         "careful": "Conversations saved before the change may still hold the key. That's harmless: LangGraph ignores it."},
        data)


def _tiny(ks: list[dict], total: int, data: dict) -> dict:
    keys = [k["name"] for k in ks]
    size = sum(k["size"] for k in ks)
    return _finding(
        "tiny-dead", "dead", "low", f"{len(ks)} small key{'s' if len(ks) > 1 else ''} nobody reads",
        f"{names(keys, 6)}. Only {human(size)} together, so this is about readability, not size.",
        keys, [], size,
        {"title": "Tidy the state class", "steps": ["Delete the ones you don't recognise a use for."], "snippet": "",
         "careful": "Some may belong to paths or features these runs and this search didn't cover."}, data)


def _duplicate(k: dict, total: int, data: dict) -> dict:
    name = k["name"]
    readers = k["read_by"]
    return _finding(
        f"duplicate:{name}", "duplicate", _severity(k["waste"] / total),
        f"Every conversation has its own copy of `{name}`" if k["same_in"] == k["conversations"]
        else f"{k['same_in']} conversations hold the same `{name}`",
        f"The same {human(k.get('copy') or k['size'])} is in {k['same_in']} of {k['conversations']} conversations"
        + (f", and only {names(readers)} read{'s' if len(readers) == 1 else ''} it." if readers else ".")
        + (f" Across all of them there were {k['versions']} different versions." if k.get("versions", 1) > 1 else ""),
        [name], readers, k["waste"],
        {"title": "Share it instead of copying it",
         "steps": [f"Load `{name}` once per tenant, in a small cache with an expiry of a few minutes.",
                   f"Hand it to nodes through the graph's runtime context, and read it in {names(readers) or 'the node that needs it'}.",
                   "Keep only an id in the state, such as the tenant's."],
         "snippet": f"@dataclass\nclass Ctx:\n    {name}: ...\n\ndef {readers[0] if readers else 'node'}(state, runtime: Runtime[Ctx]):\n"
                    f"-    data = state[\"{name}\"]\n+    data = runtime.context.{name}\n\n"
                    f"graph = StateGraph(State, context_schema=Ctx)\napp.invoke(inputs, config, context=Ctx({name}=load(tenant_id)))",
         "careful": "Does it differ from one customer to another? Then keep one copy per customer in the cache: what you save is the copies in "
                    "conversations that share a customer. A cached value can also change mid-conversation. If a conversation must finish with the version it started with, "
                    "keep a version id in the state."},
        data)


def _idle(k: dict, total: int, data: dict) -> dict:
    name = k["name"]
    seen = _places(k["in_code"])
    return _finding(
        f"idle:{name}", "idle", "low", f"`{name}` was carried but not read in these runs",
        f"{human(k['size'])} travelled through every step. " +
        (f"Code does read it ({seen}), on paths these runs didn't take." if seen else
         "The project's code wasn't searched, so another path may read it."),
        [name], [], 0,
        {"title": "Load it only where it's needed",
         "steps": ["First run a conversation that reaches those paths, to see the full picture.",
                   f"If only one path needs `{name}`, load it in that path's node instead of up front."],
         "snippet": "", "careful": "Loading late adds a call on that path. It pays off when most conversations never get there."},
        data)


def _growth(k: dict, total: int, data: dict) -> dict:
    name, g = k["name"], k["growth"]
    per_turn = (g[-1] - g[0]) / (len(g) - 1)
    saver = data["saver"]
    steps = [f"Decide how much history the model really needs, and drop or summarise the rest in one node.",
             "With add_messages, return RemoveMessage(id=...) for the old ones; a plain list key can be sliced."]
    if saver["name"]:
        steps.append("To keep it all but stop re-saving it, use DeltaChannel (langgraph 1.2+, still beta).")
    return _finding(
        f"growth:{name}", "growth", _severity(g[-1] / total) if saver["name"] or g[-1] < total * .05 else "medium",
        f"`{name}` grows every turn",
        f"From {human(g[0])} to {human(g[-1])} in {len(g)} turns, about {human(per_turn)} a turn. Nothing trimmed it in these runs."
        + _sent_too(name, data)
        + (" A saver writes the whole list again each time it changes, so stored bytes grow with the square of the length."
           if saver["name"] and k["channel"] != "DeltaChannel" else ""),
        [name], [n for n in k["written_by"] if n != "__start__"], 0,
        {"title": "Put a limit on it", "steps": steps,
         "snippet": f"def trim(state):\n    old = state[\"{name}\"][:-12]\n    return {{\"{name}\": [RemoveMessage(id=m.id) for m in old]}}",
         "careful": "Don't separate a tool call from its result when trimming: providers reject the orphan."},
        data)


def _sent_too(name: str, data: dict) -> str:
    k = next((k for k in (data.get("prompts") or {}).get("keys", []) if k["name"] == name), None)
    return f" It's also {k['share']:.0%} of what the model is sent." if k and k["share"] >= .1 else ""


def _resaves(data: dict) -> list[dict]:
    by_node: dict[str, list[tuple[dict, dict]]] = {}
    for k in data["keys"]:
        for node, r in k["rewrites"].items():
            by_node.setdefault(node, []).append((k, r))
    out = []
    saver, turns = data["saver"], data["runs"]["turns"]
    stored = max(data["storage"]["changed_per_turn"] * turns, 1)
    for node, rows in by_node.items():
        rows.sort(key=lambda row: -row[1]["bytes"])
        size = sum(r["bytes"] for _, r in rows)
        if size / turns < SMALL:
            continue
        keys = [k["name"] for k, _ in rows]
        counts = saver["writes"] == "changed"
        severity = _severity(size / stored) if counts else "low"
        who = "Your app passes" if node == "__start__" else f"`{node}` saves"
        whole = next((n["whole"] for n in data["nodes"] if n["id"] == node), False)
        detail = f"{who} {names(keys)} again without changing {'it' if len(keys) == 1 else 'them'}: {human(size / turns)} a turn."
        if whole:
            detail += " It copies the whole state, which usually means it returns {**state, ...}."
        if saver["writes"] == "full":
            detail += f" {saver['name']} stores the whole state at every step anyway, so this costs nothing extra until you change saver."
        elif not saver["name"]:
            detail += " There's no checkpointer, so it costs nothing today. It will the day you add one."
        out.append(_finding(
            f"resave:{node}", "resave", severity,
            "Your app sends the state back in every turn" if node == "__start__" else f"`{node}` re-saves what it didn't change",
            detail, keys, [] if node == "__start__" else [node], size / turns if counts else 0,
            {"title": "Return only what changed",
             "steps": ["With a checkpointer, pass only the new message in: LangGraph restores the rest."] if node == "__start__" else
                      [f"In `{node}`, return just the keys it changes. LangGraph keeps the others.",
                       "If it reloads the same data every turn, check whether the key is already there first."],
             "snippet": "" if node == "__start__" else f"def {node}(state):\n-    return {{**state, \"status\": \"done\"}}\n+    return {{\"status\": \"done\"}}",
             "careful": "With reducer keys (like messages) this also fixes duplicates: returning the old list appends it again."},
            data, "of checkpoint storage per turn"))
    return out


def _prompt_findings(data: dict) -> list[dict]:
    """Text sent to the model again, word for word, in every call."""
    sent = data.get("prompts")
    out = []
    for k in (sent or {}).get("keys", []):
        if not k["same"] or k["per_turn"] < 300:
            continue
        name = k["name"]
        out.append(_finding(
            f"prompt:{name}", "prompt", "medium" if k["share"] >= .3 else "low",
            f"Every model call repeats the same `{name}`",
            f"It's about {k['per_turn']:,} tokens a turn, {k['share']:.0%} of everything sent, and the text never changes. {names(k['nodes'])} send{'s' if len(k['nodes']) == 1 else ''} it.",
            [name], k["nodes"], 0,
            {"title": "Send less of it, or let the provider cache it",
             "steps": [f"If a question only needs part of `{name}`, pick that part first (by section, or by search) and send only that.",
                       "If the model needs all of it, put it at the very start of the prompt, before anything that changes, and use your provider's prompt "
                       "caching. Repeated text is then billed at a lower rate."],
             "snippet": "", "careful": "Sending less changes what the model knows. Compare real answers before and after; replaying recorded turns can't show that."},
            data, "of tokens"))
    return out


def _repeated_calls(data: dict) -> list[dict]:
    """Steps that often ask the model more than once in the same run."""
    cost = data.get("cost")
    out = []
    for n in (cost or {}).get("nodes", []):
        if n["repeated"] < 3 or n["repeated"] < n["runs"] * .3:
            continue
        share = (n["in"] + n["out"]) / max(cost["in"] + cost["out"], 1)
        wait = f", each waiting about {n['seconds'] / n['calls']:.1f} s" if n["seconds"] else ""
        out.append(_finding(
            f"calls:{n['node']}", "calls", "medium" if share >= .2 else "low",
            f"`{n['node']}` asks the model more than once",
            f"In {n['repeated']} of its {n['runs']} runs it made two or more calls{wait}. It accounts for {share:.0%} of all tokens.",
            [], [n["node"]], 0,
            {"title": "See if one call can answer both questions",
             "steps": ["Read what each call asks. Two small classifications about the same message can usually share one prompt and one reply with two fields.",
                       "If the second call needs the first one's answer, leave them apart. If it doesn't, run them at the same time.",
                       "Check first whether a plain rule can answer the easy cases without a model."],
             "snippet": "", "careful": "One prompt with two jobs can get worse at each. Run your evals before and after. In a step that loops over tools, several calls are normal."},
            data, "of tokens"))
    return out


def _unread_cache(data: dict) -> list[dict]:
    """Prompts the provider charges extra to cache, and that are hardly ever read back."""
    cost = data.get("cost") or {}
    rows = [n for n in cost.get("nodes", []) if n.get("stored", 0) >= 5000 and n["cached"] < n["stored"] * .28]  # below that, caching costs more than it saves
    if not rows:
        return []
    stored, read = (sum(n[k] for n in rows) for k in ("stored", "cached"))
    share = stored / max(cost["in"], 1)
    return [_finding(
        "cache:unread", "cache", "medium" if share >= .3 else "low", "You pay to cache prompts that are hardly reused",
        f"{names([n['node'] for n in rows])} wrote {stored:,} tokens to the provider's cache and read back {read:,}. "
        "OpenAI (since GPT-5.6) and Anthropic charge about 25% extra to write a token, and 90% less to read it.",
        [], [n["node"] for n in rows], 0,
        {"title": "Cache only the part that repeats",
         "steps": ["Send the fixed part first (rules, documents) as its own message, and what changes (history, the new message) after it. In one single message, "
                   "the cached text ends with the new message, so it never matches again.",
                   "Mark where the fixed part ends. It has to be at least 1,024 tokens long for most models.",
                   "Do the calls come further apart than the cache lasts (5 to 30 minutes by default)? Then turn caching off: explicit mode with no mark."],
         "snippet": "# OpenAI, GPT-5.6 and later. Anthropic: use cache_control on the block instead.\n"
                    "llm = ChatOpenAI(model=..., prompt_cache_options={\"mode\": \"explicit\"})\n"
                    "fixed = {\"type\": \"text\", \"text\": RULES, \"prompt_cache_breakpoint\": {\"mode\": \"explicit\"}}\n"
                    "-llm.invoke(f\"{RULES}\\n{history}\\n{message}\")\n+llm.invoke([(\"system\", [fixed]), (\"human\", f\"{history}\\n{message}\")])",
         "careful": "Moving text between messages can change answers a little. Run your evals before and after."}, data, "of tokens")]


def _again(data: dict) -> list[dict]:
    """Steps that spend time to give back what the state already had."""
    out = []
    for n in data["nodes"]:
        again = n.get("again") or {}
        if again.get("times", 0) < 3 or (again.get("seconds") or 0) < .2:
            continue
        lost = again["times"] * again["seconds"] / data["runs"]["turns"]
        out.append(_finding(
            f"again:{n['id']}", "again", "medium" if lost >= .3 else "low", f"`{n['id']}` looks up what the state already has",
            f"In {again['times']} of its {n['runs']} runs, everything it returned was already there. Each of those took {again['seconds']:.1f} s.",
            [k for k, w in n["writes"].items() if w["same"] and w["size"] > 8], [n["id"]], 0,
            {"title": "Skip the work when the answer is known",
             "steps": [f"At the top of `{n['id']}`, return early if the state already has what it would look up.",
                       "Look at the other runs too: a small cache may answer those."],
             "snippet": f"def {n['id']}(state):\n+    if state.get(\"...\"):\n+        return {{}}\n     ...",
             "careful": "Check what else the step does. It may also write to a database, or be there to notice that the data changed."}, data, "of time"))
    return out


def _repeats(data: dict) -> list[dict]:
    """Keys that hold the same text more than once inside themselves."""
    out = []
    for k in data["keys"]:
        share = k.get("repeats") or 0
        extra = k["size"] * share
        if k["status"] == "dead" or share < .25 or extra < 2000:
            continue
        writes = [n for n in k["written_by"] if n != "__start__"]
        out.append(_finding(
            f"repeat:{k['name']}", "repeat", _severity(extra / max(data["state"]["size"], 1)), f"`{k['name']}` holds the same text more than once",
            f"About {share:.0%} of its {human(k['size'])} is a second copy of text that is already in it."
            + (f" It's saved again each time it changes: {human(k['stored_per_turn'])} a turn." if data["saver"]["name"] and k["stored_per_turn"] > 2 * k["size"] else ""),
            [k["name"]], writes, extra,
            {"title": "Store each piece once",
             "steps": ["Keep one list of entries, each with who said it: `{\"by\": \"bull\", \"text\": ...}`.",
                       "Build the other views (one speaker's lines, the latest reply, the full transcript) from that list where they're needed.",
                       "Make it a reducer key (`Annotated[list, operator.add]`), so each step returns only its own entry."],
             "snippet": f"class State(TypedDict):\n+    turns: Annotated[list, operator.add]\n\n def speaker(state):\n-    return {{\"{k['name']}\": {{\"history\": history + reply, \"mine\": mine + reply, \"latest\": reply}}}}\n"
                        "+    return {\"turns\": [{\"by\": \"speaker\", \"text\": reply}]}",
             "careful": "Reports or screens outside the graph may read the old fields. Look for them before removing any."}, data))
    return out


def _resent(data: dict) -> list[dict]:
    """Text that goes to the model again, unchanged, within one run."""
    sent = data.get("prompts") or {}
    rows = [k for k in sent.get("keys", []) if k.get("resent", 0) >= 300 and not k["same"]]
    total = sum(k["resent"] for k in rows)
    if total < 2000 or total < sent["per_turn"] * .2:
        return []
    cost = data.get("cost") or {}
    mostly = {s["node"] for s in sent.get("sites", []) if sum(k["tokens"] for k in s["keys"] if k["name"] in {r["name"] for r in rows}) >= .2 * s["tokens"]}
    read = sum(n["cached"] for n in cost.get("nodes", []) if n["node"] in mostly)  # only in the steps that send this text
    if read / max(cost.get("turns", 1), 1) >= total / 2:
        return []  # the provider already reads most of it back from its cache
    rows.sort(key=lambda k: -k["resent"])
    nodes = list(dict.fromkeys(n for k in rows for n in k["nodes"]))
    share = total / sent["per_turn"]
    return [_finding(
        "resent:within-a-run", "resent", "high" if share >= .4 else "medium", "The same text goes to the model again and again in one run",
        f"{names([k['name'] for k in rows])} went out unchanged, up to {rows[0]['most']} times each. "
        f"The repeats are about {total:,} tokens a turn, {share:.0%} of everything sent. A provider's cache can reuse them only where the prompt starts the same way.",
        [k["name"] for k in rows], nodes, 0,
        {"title": "Put the shared text first, so the provider can cache it",
         "steps": ["Make it the first message, word for word the same in every step that sends it. What differs (the step's role, the history) goes after it.",
                   "Mark where the shared part ends if your provider needs it (`cache_control` for Anthropic, `prompt_cache_breakpoint` for GPT-5.6 and later). Reading it back costs about a tenth.",
                   "Or send less: one step writes a short brief, and later rounds use that."],
         "snippet": "-prompt = f\"You are the {role}. {rules}\\n{reports}\\n{history}\"\n+messages = [(\"system\", reports), (\"human\", f\"You are the {role}. {rules}\\n{history}\")]",
         "careful": "The role now comes after the material, which can change answers a little. Compare results before and after."}, data, "of tokens")]


def _overlaps(data: dict) -> list[dict]:
    keys = {k["name"]: k for k in data["keys"]}
    out = []
    for o in data.get("overlaps") or []:
        small, large = keys[o["small"]], keys[o["large"]]
        out.append(_finding(
            f"overlap:{o['small']}+{o['large']}", "overlap", _severity(small["size"] / max(data["state"]["size"], 1)),
            f"`{o['small']}` and `{o['large']}` say much the same",
            f"{o['share']:.0%} of the text in `{o['small']}` ({human(small['size'])}) is in `{o['large']}` ({human(large['size'])}) too.",
            [o["small"], o["large"]], sorted({*small["read_by"], *large["read_by"]}), small["size"],
            {"title": "Keep one of them",
             "steps": ["Check who reads each one. Often one is the old format, kept as a fallback.", "Build the second form from the first where it's needed, or load the fallback only when the main one is missing."],
             "snippet": "", "careful": "Compared by runs of words, so numbers and structure that differ may not show."}, data))
    return out


def lighter(f: dict, data: dict) -> dict[str, float] | None:
    """What a finding's fix would leave of each key it changes, from 0 (gone) to 1, for previews. Nothing in it: the state stays as it is.

    None: these runs can't say, because it depends on how much you'd keep."""
    if f["kind"] in ("growth", "idle", "again"):
        return None
    if f["saves_what"] != "of state per conversation" or not f["saves"]:
        return {}
    if f["kind"] == "dead":
        return dict.fromkeys(f["keys"], 0.0)
    size = next((k["size"] for k in data["keys"] if k["name"] == f["keys"][0]), 0)  # of two keys that say the same, the smaller comes first
    return {f["keys"][0]: round(max(0.0, 1 - f["saves"] / size), 4)} if size else {}


def _prompt(f: dict, data: dict) -> str:
    """A ready-to-paste request for a coding agent."""
    where = {n["id"]: n["source"] for n in data["nodes"]}
    spots = [f"- `{n}`: {where[n]['file']}:{where[n]['line']}" for n in f["nodes"] if where.get(n)]
    reads = [f"- `{k['name']}` is read at {_places(k['in_code'], 6)}" for k in data["keys"]
             if k["name"] in f["keys"] and k["in_code"]]
    lines = [f"In this LangGraph project, fix this state problem: {f['title']}.", "", f["detail"], ""]
    if spots or reads:
        lines += ["Where to look:", *spots, *reads, ""]
    lines += ["Suggested fix:", *[f"{i}. {s}" for i, s in enumerate(f["fix"]["steps"], 1)], ""]
    if f["fix"]["careful"]:
        lines += [f"Be careful: {f['fix']['careful']}", ""]
    lines += ["Before editing, check this in the code: the measurement only covers the runs that were recorded.",
              "Keep behaviour the same and run the tests. " + (
                  "Tell me what you changed and why it's safe." if (data.get("source") or {}).get("kind") == "langsmith" else  # nothing to replay
                  "Then run `stateweight prove`: it replays the recorded turns on the old and the new code. Tell me its verdict and the before and after.")]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# What-ifs
# --------------------------------------------------------------------------
def hypotheticals(data: dict) -> list[dict]:
    """Questions worth asking about this graph, with an answer worked out from the measurements."""
    out = []
    state, saver, storage = data["state"], data["saver"], data["storage"]
    shared = [k for k in data["keys"] if k["shared"]]
    dead = [k for k in data["keys"] if k["status"] == "dead" and k["size"] >= SMALL]
    growing = [k for k in data["keys"] if k["growth"]]
    lean = max(state["size"] - state["waste"], 0)

    def add(question: str, answer: str, keys: list[dict]) -> None:
        out.append({"question": question, "answer": answer, "keys": [k["name"] for k in keys], "source": "measured"})

    if shared:
        big = shared[0]
        extra = big["size"] * 9
        add("What if a new customer's data is 10 times larger?",
            f"`{big['name']}` is copied into every conversation, so each one grows by {human(extra)}, to "
            f"{human(state['size'] + extra)}. Shared through a cache, it would cost {human(big['size'] * 10)} once, "
            "however many conversations are open.", [big])
    if growing:
        k = growing[0]
        g = k["growth"]
        step = (g[-1] - g[0]) / (len(g) - 1)
        at = g[0] + step * 99
        text = f"`{k['name']}` would reach about {human(at)} at this pace."
        if saver["writes"] == "changed" and k["channel"] != "DeltaChannel":
            text += f" Saving it again after every change would add up to roughly {human(at * 100 / 2 * max(k['stored_per_turn'] / max(k['size'], 1), 1))} for that one conversation."
        add("What if a conversation runs for 100 turns?", text + " The model also gets slower and dearer, since history is sent with each call.", [k])
    if saver["writes"] == "full":
        add("What if you moved to the Postgres saver?",
            f"It stores a key only when a node writes it. For these runs that's about {human(storage['changed_per_turn'])} a turn "
            f"instead of {human(storage['full_per_turn'])}.", [])
    elif saver["name"] is None:
        add("What if you add a checkpointer?",
            f"One that saves changed keys (Postgres, in-memory) would write about {human(storage['changed_per_turn'])} a turn. "
            f"One that saves everything at each step (SQLite) would write about {human(storage['full_per_turn'])}.", [])
    if saver["writes"] == "changed":
        add("What if you switched to the SQLite saver?",
            f"It stores the whole state at every step: about {human(storage['full_per_turn'])} a turn, against "
            f"{human(storage['changed_per_turn'])} now. Fine for local work, costly in production.", [])
    if shared and shared[0]["conversations"] >= 4:
        k = shared[0]
        chats, versions = k["conversations"], k["versions"]
        add("What if every customer has different data?",
            f"A cache then holds one copy per customer, while the state holds one per conversation. In these runs `{k['name']}` had {versions} "
            f"version{'s' if versions > 1 else ''} in {chats} conversations: about {human(k['copy'] * versions)} instead of {human(k['copy'] * chats)}. "
            "The gain shrinks as customers get closer to one open conversation each.", [k])
    if dead or shared:
        add("What if you only fix the waste above?",
            f"Each conversation goes from {human(state['size'])} to about {human(lean)}. Ten thousand open conversations "
            f"would take {human(lean * 10000)} instead of {human(state['size'] * 10000)}.", dead + shared)
        add("What if you just move those keys to a node's private state?",
            "It won't help storage. LangGraph saves private keys too. Use the runtime context, a cache, or UntrackedValue "
            "(kept while the graph runs, never saved).", dead + shared)
    return out
