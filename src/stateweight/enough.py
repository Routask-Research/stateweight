"""Is what was recorded enough to trust, and if not, what should be logged or run next?

Each check says which answer it affects, what's missing, and how to add it. The thresholds are
rules of thumb, and the wording says so.
"""
from __future__ import annotations

from .fixes import names

TURNS, CHATS = 30, 5
SLOW = .5          # seconds a step spends on something no trace explains, before it's worth a card


def assess(data: dict, facts: dict | None = None) -> dict:
    """``facts`` is what only the traces can say (see ``langsmith.Traces``); a live run has none."""
    f, runs, checks = facts or {}, data["runs"], []

    def add(id: str, about: str, level: str, title: str, detail: str, steps: list[str] = (), snippet: str = "", careful: str = "", copy: str = "") -> None:
        checks.append({"id": id, "about": about, "level": level, "title": title, "detail": detail, "steps": list(steps), "snippet": snippet,
                       "careful": careful, "copy": copy})

    # -- how much was seen
    turns, chats = runs["turns"], runs["conversations"]
    level = "good" if turns >= TURNS and chats >= CHATS else "warn" if turns >= 10 and chats >= 2 else "bad"
    add("volume", "Everything", level, f"{turns} turns in {chats} conversation{'s' if chats != 1 else ''}",
        "Enough for averages to settle." if level == "good" else
        f"As a rule of thumb, look for {TURNS} turns in {CHATS} conversations before trusting an average."
        + (" With one conversation, nothing can be called a copy." if chats < 2 else ""),
        [] if level == "good" else ["Read further back, or read more turns." if f else "Weigh more conversations in measure.py.",
                                    "If there's no more traffic yet, have a few test conversations that end in different ways."])
    if f:
        shared = f["threaded"] / max(turns, 1)
        level = "good" if shared >= .95 else "warn" if shared >= .5 else "bad"
        add("threads", "Copies and growth", level,
            "Turns are grouped into conversations" if level == "good" else f"{turns - f['threaded']} of {turns} turns don't say which conversation they belong to",
            "Each turn carries a thread id." if level == "good" else "Each one counts as a conversation of its own, so copies are over-counted and growth is missed.",
            [] if level == "good" else ["Give every turn of a conversation the same thread id. LangGraph passes it on to every step."],
            "" if level == "good" else 'app.invoke(inputs, {"configurable": {"thread_id": conversation_id}})',
            "" if level == "good" else "Use an internal id, not a phone number or an email: it's stored in LangSmith.")
        held = min(f["with_inputs"], f["with_outputs"]) / max(f["steps"], 1)
        level = "good" if held >= .95 else "warn" if held >= .5 else "bad"
        add("state", "Sizes", level, "Every step logs what it received and returned" if level == "good" else
            f"Only {held:.0%} of steps log both what they received and what they returned",
            "So sizes are measured, not guessed." if level == "good" else "Sizes and re-saves are missing for the rest.",
            [] if level == "good" else ["Check that LANGSMITH_HIDE_INPUTS and LANGSMITH_HIDE_OUTPUTS aren't set where the app runs.",
                                        "If they're on for privacy, turn them off in a development project only, with invented customers."])

    # -- coverage
    missed, total = data["unreached"], runs["nodes_total"]
    share = runs["nodes_ran"] / max(total, 1)
    level = "good" if share >= .8 else "warn" if share >= .4 else "bad"
    add("coverage", "The map", level, f"{runs['nodes_ran']} of {total} steps were reached",
        f"Not seen: {names(missed, 8)}. Nothing here says what they cost or waste." if missed else "Nothing is missing from the map.",
        ["Have conversations that reach them, on a development copy of the app.", "Some may be error paths, or dead code. Those are worth knowing about too."] if missed else [],
        copy="" if not missed else "In this LangGraph project, these steps were never reached in the conversations I measured: "
        + ", ".join(f"`{n}`" for n in missed) + ".\n\nRead the graph's routing code. For each one, tell me the shortest conversation that would reach it (the messages to send, "
        "and any data that has to exist first), or say that it's an error path or can't be reached. Group steps that one conversation can cover.")
    if f.get("unknown_steps"):
        add("version", "The map", "warn", "The traces and the code don't match",
            f"{names(f['unknown_steps'])} ran, but {'it isn' if len(f['unknown_steps']) == 1 else 'they aren'}'t in the code you pointed at.",
            ["Point stateweight at the version of the code that was running, or read only traces made since it was deployed."])
    blind = [n["id"] for n in data["nodes"] if n["opaque"]]
    if f and not data["source"].get("code"):
        add("code", "Who reads what", "bad", "The graph's code wasn't found",
            "Traces don't record which keys a step reads, so nothing can be called unused.", ["Point stateweight at the folder that holds your graph's code."])
    elif blind:
        add("code", "Who reads what", "warn", f"{len(blind)} step{'s' if len(blind) > 1 else ''} can't be looked into",
            f"What {names(blind)} read{'s' if len(blind) == 1 else ''} is unknown.", ["Usually a subgraph or an object. Weigh the subgraph on its own to see inside."])

    # -- model calls, tokens and prices
    cost = data["cost"]
    calls = cost["calls"] if cost else 0
    if f.get("silent"):
        add("calls", "Cost", "bad" if not calls else "warn", f"{len(f['silent'])} step{'s call' if len(f['silent']) > 1 else ' calls'} a model without logging it",
            f"The code of {names(f['silent'])} seems to call a provider directly, and no model call was traced there. That spending is missing here.",
            ["Wrap the provider's client once, where it's created. Every call is then logged with its tokens.", "For other providers, mark the function that makes the call."],
            "from langsmith import traceable\nfrom langsmith.wrappers import wrap_openai\n\n+client = wrap_openai(openai.Client())\n\n"
            "+@traceable(run_type=\"llm\", metadata={\"ls_provider\": \"acme\", \"ls_model_name\": \"acme-1\"})\n def ask(messages):\n     reply = ...\n"
            "+    return {\"messages\": [reply], \"usage_metadata\": {\"input_tokens\": 120, \"output_tokens\": 30, \"total_tokens\": 150}}")
    elif not calls:
        add("calls", "Cost", "warn", "No model calls were seen", "So there's nothing to price. That's fine if this graph doesn't use a model.",
            ["If it does, check that its calls go through LangChain, or wrap the provider's client."],
            "from langsmith.wrappers import wrap_openai\n\n+client = wrap_openai(openai.Client())" if f else "stateweight.prompt(messages)   # in a hand-written fake model")
    if calls:
        level = "good" if cost["counted"] == calls else "warn" if cost["counted"] >= calls * .5 else "bad"
        add("tokens", "Cost", level, "Every model call logs its tokens" if level == "good" else f"{calls - cost['counted']} of {calls} model calls don't log their tokens",
            "The provider's own count, in and out." if level == "good" else "For those, tokens are estimated at 4 characters each, and what the model wrote back isn't counted.",
            [] if level == "good" else ["Return the provider's token counts with the reply.", "With OpenAI-style streaming, ask for usage: it's off by default."],
            "" if level == "good" else "@traceable(run_type=\"llm\")\ndef ask(messages):\n    reply = client.create(...)\n"
            "+    get_current_run_tree().set(usage_metadata={\n+        \"input_tokens\": reply.usage.prompt_tokens,\n+        \"output_tokens\": reply.usage.completion_tokens,\n"
            "+        \"total_tokens\": reply.usage.total_tokens})\n    return reply" if f else "")
        if f:
            level = "good" if cost["priced"] == calls else "warn"
            unnamed = f["model_calls"] - f["with_model"]
            add("prices", "Cost", level, "LangSmith has a price for every call" if level == "good" else f"{calls - cost['priced']} of {calls} model calls have no price",
                "Costs are LangSmith's own, from its price list." if level == "good" else
                (f"{unnamed} of them don't say which model they used. " if unnamed else "") + "Until then, the Cost page uses list prices where it knows the model, and what you type.",
                [] if level == "good" else ["In LangSmith, open Settings, then Models, and add the model's price. The match pattern has to fit the model's name.",
                                            "Calls also need ls_provider and ls_model_name in their metadata. LangChain adds those itself."],
                careful="" if level == "good" else "New prices only apply to traces made afterwards.")
        if f.get("outside", {}).get("calls"):
            o = f["outside"]
            add("outside", "Cost", "warn", f"{o['calls']} model call{'s' if o['calls'] > 1 else ''} happen outside the graph",
                "They're in the same traces but in no step, so they aren't on the map or in its totals"
                + (f" (${o['cost']:.4f} here)." if o["cost"] else "."), ["If they belong to the conversation, move them into a step, or keep them in mind when you read the totals."])

    # -- time nobody can explain: where a logging point would say something new
    slow = sorted((n for n in data["nodes"] if (n.get("unexplained") or 0) >= SLOW), key=lambda n: -n["unexplained"] * n["runs"])
    if slow:
        add("time", "Speed", "warn", f"{len(slow)} step{'s spend' if len(slow) > 1 else ' spends'} time on work that isn't logged",
            "; ".join(f"`{n['id']}` {n['unexplained']:.1f} s of its {n['seconds']:.1f} s" for n in slow[:4]) + (f"; and {len(slow) - 4} more" if len(slow) > 4 else "")
            + ". Usually a database or another service.",
            [f"Log the slow calls inside {names([n['id'] for n in slow], 3)}, starting with the database.", "Hide what they receive if it holds personal data."],
            "from langsmith import traceable\n\n+@traceable(run_type=\"tool\", name=\"load_services\", process_inputs=lambda i: {})\n def load_services(business_id):\n     ...",
            "process_inputs hides what the function receives. Its result is logged too: hide that with process_outputs.")
    elif f and any(n.get("seconds") for n in data["nodes"]):
        add("time", "Speed", "good", "The slow parts are logged", f"No step spends over {SLOW:g} s on something the traces don't explain.")
    if runs["failed"]:
        add("failed", "The map", "warn", f"{runs['failed']} turn{'s' if runs['failed'] > 1 else ''} failed part-way", "What would have come after isn't here.",
            ["Look at the steps marked as failed when you replay a turn."])

    levels = {c["id"]: c["level"] for c in checks}
    if any(levels.get(i) == "bad" for i in ("volume", "state", "coverage")):
        verdict, words = "no", "Not enough yet"
    elif any(v != "good" for v in levels.values()):
        verdict, words = "partly", "Enough to start, with gaps"
    else:
        verdict, words = "yes", "Enough to trust"
    order = {"bad": 0, "warn": 1, "good": 2}
    checks.sort(key=lambda c: order[c["level"]])
    return {"verdict": verdict, "words": words, "good": sum(v == "good" for v in levels.values()), "checks": checks}
