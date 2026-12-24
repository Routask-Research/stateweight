"""gpt-researcher's multi-agent graph with real models and a real web search, unmodified, measured by stateweight."""
import asyncio, os, sys, time
from pathlib import Path

name, _, size = sys.argv[1:4]
out = Path(os.environ["SW_OUT"]) / name
out.mkdir()
os.chdir(out)  # it writes its reports to the current folder
project = Path(__file__).resolve().parent / "projects" / "gpt-researcher"
sys.path.insert(1, str(project))
os.environ.update(FAST_LLM="openai:gpt-6-luna", SMART_LLM="openai:gpt-6-sol", STRATEGIC_LLM="openai:gpt-6-sol", RETRIEVER="duckduckgo", CONTEXT_FILTER="keyword")
from guard import Stop, guard
from multi_agents.agents import ChiefEditorAgent
import stateweight
from stateweight.report import write

QUESTIONS = ["Is AI in a hype cycle?", "How do heat pumps compare with gas boilers for heating a home?", "What causes coral bleaching, and can reefs recover?"]


async def main() -> int:
    task = {"query": QUESTIONS[0], "max_sections": 3, "max_plan_revisions": 3, "publish_formats": {"markdown": True, "pdf": False, "docx": False},
            "include_human_feedback": False, "follow_guidelines": False, "model": "gpt-6-sol", "guidelines": [], "verbose": False}
    graph = stateweight.weigh(ChiefEditorAgent(task).init_research_team().compile(), name="gpt-researcher, multi-agent", outputs=["report"])
    status = {}
    for i, question in enumerate(QUESTIONS if size == "full" else QUESTIONS[:1], 1):
        guard.label, began = f"q{i}", time.time()
        print(f"## question {i}: started")
        try:
            end = await graph.ainvoke({"task": {**task, "query": question}}, {"configurable": {"thread_id": f"q{i}"}})
            status[f"q{i}"] = "finished" if end.get("report") else "ended without a report"
            Path(f"answer-q{i}.md").write_text(str(end.get("report")), encoding="utf-8")
        except Stop as e:
            status[f"q{i}"] = str(e)
        except Exception as e:
            import traceback; traceback.print_exc()
            status[f"q{i}"] = f"failed: {type(e).__name__}"
        print(f"## question {i}: {status[f'q{i}']} after {time.time() - began:.0f} s, ${guard.dollars:.2f} so far")
        guard.save(out, status)
        write(graph.profile(root=str(project / "multi_agents")), out / "report")
        if guard.dollars >= float(os.environ["SW_LIMIT"]):
            break
    print(f"## map: {out / 'report' / 'index.html'}")
    return int(any(s != "finished" for s in status.values()))


sys.exit(asyncio.run(main()))
