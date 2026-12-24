"""TradingAgents v0.7.1 with real models and real data, unmodified, measured by stateweight."""
import json, os, sqlite3, sys, time
from pathlib import Path

name, rounds, size = sys.argv[1], int(sys.argv[2]), sys.argv[3]
out = Path(os.environ["SW_OUT"]) / name
out.mkdir()
for k, v in {"RESULTS_DIR": "logs", "CACHE_DIR": "cache", "MEMORY_LOG_PATH": "memory.md"}.items():
    os.environ[f"TRADINGAGENTS_{k}"] = str(out / v)
from guard import Stop, guard
import tradingagents.graph.trading_graph as tg
from tradingagents.default_config import DEFAULT_CONFIG
from langgraph.checkpoint.sqlite import SqliteSaver
import stateweight
from stateweight.report import write

config = {**DEFAULT_CONFIG, "results_dir": str(out / "logs"), "data_cache_dir": str(out / "cache"), "memory_log_path": str(out / "memory.md"),
          "llm_provider": "openai", "deep_think_llm": "gpt-6-sol", "quick_think_llm": "gpt-6-luna", "max_debate_rounds": rounds, "max_risk_discuss_rounds": rounds}
if "api.openai.com" not in os.environ["OPENAI_BASE_URL"]:
    config["backend_url"] = os.environ["OPENAI_BASE_URL"]
app = tg.TradingAgentsGraph(config=config)
saver = SqliteSaver(sqlite3.connect(out / "checkpoints.db", check_same_thread=False))
saver.setup()
graph = stateweight.weigh(app.workflow.compile(checkpointer=saver), name=f"TradingAgents, {rounds} round{'s' if rounds > 1 else ''}",
                          outputs=["final_trade_decision", "final_rating", "memory_note"])
status = {}
for ticker in ("NVDA", "KO", "BTC-USD") if size == "full" else ("NVDA",):
    guard.label, began = ticker, time.time()
    print(f"## {ticker}: started")
    try:
        start = app.create_run_state(ticker, "2026-12-18", "crypto" if "USD" in ticker else "stock")
        with tg.run_config(config):
            end = graph.invoke(start, {"recursion_limit": 200, "configurable": {"thread_id": ticker}})
        status[ticker] = "finished"
        (out / f"answer-{ticker}.md").write_text(str(end.get("final_trade_decision")), encoding="utf-8")
    except Stop as e:
        status[ticker] = str(e)
    except Exception as e:
        import traceback; traceback.print_exc()
        status[ticker] = f"failed: {type(e).__name__}"
    print(f"## {ticker}: {status[ticker]} after {time.time() - began:.0f} s, ${guard.dollars:.2f} so far")
    guard.save(out, status)
    write(graph.profile(root=str(Path(tg.__file__).parents[2])), out / "report")
    if guard.dollars >= float(os.environ["SW_LIMIT"]):
        break
print(f"## map: {out / 'report' / 'index.html'}")
sys.exit(any(s != "finished" for s in status.values()))
