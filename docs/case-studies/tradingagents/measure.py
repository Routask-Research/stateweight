"""TradingAgents v0.7.1 under stateweight: its real graph, prompts, routing and data tools. Only the model is made up."""
import json, os, random, sys, logging, sqlite3, time, zlib
from pathlib import Path
here = Path(__file__).parent; name, rounds, save = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "sqlite"
home = here / f"home-{name}"
for k, v in {"TRADINGAGENTS_RESULTS_DIR": "logs", "TRADINGAGENTS_CACHE_DIR": "cache", "TRADINGAGENTS_MEMORY_LOG_PATH": "memory.md"}.items(): os.environ[k] = str(home / v)
home.mkdir(exist_ok=True); sys.path.insert(0, str(here / "TradingAgents")); logging.disable(logging.WARNING)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
import tradingagents.graph.trading_graph as tg
from tradingagents.default_config import DEFAULT_CONFIG
import stateweight

WORDS = "margin demand guidance revenue momentum valuation risk support trend volume cash growth supply pricing cycle debt rates market product segment quarter estimate upside downside exposure liquidity sentiment catalyst earnings spending".split()
SCALE = float(os.environ.get("SCALE", 1))
REPORT, ARGUMENT, FIELD = (int(n * SCALE) for n in (800, 350, 180))   # words the model writes: an assumption
def prose(n, seed): r = random.Random(zlib.crc32(seed.encode())); return " ".join(f"{r.choice(WORDS)} {r.randint(1, 999)}" for _ in range(n // 2))
ARGS = {"start_date": "2026-09-20", "end_date": "2026-12-18", "curr_date": "2026-12-18", "look_back_days": 30, "indicator": "rsi,macd,close_50_sma", "limit": 10, "freq": "quarterly", "topic": "Fed rates", "indicators": "cpi"}

SENT = []
class Fake(BaseChatModel):
    offered: list = []
    tier: str = ""
    @property
    def _llm_type(self): return "made-up"
    def bind_tools(self, tools, **k):
        from langchain_core.utils.function_calling import convert_to_openai_tool
        return Fake(offered=list(tools), tier=self.tier).bind(tools=[convert_to_openai_tool(t) for t in tools])
    def with_structured_output(self, schema, **k):
        def fill(prompt):
            said = self.invoke(prompt).content
            return schema(**{f: value(f, i, said) for f, i in schema.model_fields.items()})
        return RunnableLambda(fill)
    def _generate(self, messages, stop=None, run_manager=None, **k):
        SENT.append('\n'.join(str(m.content) for m in messages))
        text = str(messages[-1].content) + str(len(messages)) + str(messages[0].content)[:3000]
        done = {c["name"] for m in messages for c in getattr(m, "tool_calls", None) or []}
        left = [t for t in self.offered if t.name not in done]
        if left:  # each data tool once, two per round
            calls = []
            for t in left[:2]:
                known = t.tool_call_schema.model_json_schema().get("properties", {})
                calls.append({"name": t.name, "args": {a: ARGS.get(a, s.get("default", "market")) for a, s in known.items() if a in ARGS or a in t.tool_call_schema.model_json_schema().get("required", [])}, "id": f"{t.name}-{len(messages)}"})
            return ChatResult(generations=[ChatGeneration(message=AIMessage("", tool_calls=calls))])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(prose(REPORT if self.offered else ARGUMENT, text)))])
def value(field, info, said):
    import enum, typing
    kind = info.annotation; options = [a for a in typing.get_args(kind) if a is not type(None)] or [kind]
    one = options[0]
    if isinstance(one, type) and issubclass(one, enum.Enum): return list(one)[0]
    if isinstance(one, str): return one
    if one in (float, int): return 5
    if one is bool: return True
    if one is str: return prose(REPORT if field == "narrative" else FIELD, field + said)
    return None

import tradingagents.agents.analysts.sentiment_analyst as sa
sa.fetch_reddit_posts = lambda ticker, *a, **k: prose(600, 'reddit' + ticker)  # Reddit limits repeated requests
sa.fetch_stocktwits_messages = lambda ticker, *a, **k: prose(450, 'twits' + ticker)
tg.create_tier_client = lambda config, tier, **k: type("C", (), {"get_llm": lambda s: Fake(tier=tier)})()
config = {**DEFAULT_CONFIG, "results_dir": str(home / "logs"), "data_cache_dir": str(home / "cache"), "memory_log_path": str(home / "memory.md"), "max_debate_rounds": rounds, "max_risk_discuss_rounds": rounds}
app = tg.TradingAgentsGraph(config=config)
saver = None
if save:
    from langgraph.checkpoint.sqlite import SqliteSaver
    db = home / "checkpoints.db"; db.unlink(missing_ok=True); saver = SqliteSaver(sqlite3.connect(db, check_same_thread=False)); saver.setup()
graph = app.workflow.compile(checkpointer=saver)
rec = stateweight.weigh(graph, name=f"TradingAgents, {rounds} round{'s' if rounds > 1 else ''}", outputs=["final_trade_decision", "final_rating", "memory_note"])
sizes = {}
for ticker in ("NVDA", "KO", "BTC-USD") if name != "try" else ("NVDA",):
    SENT.clear(); t = time.time(); start = app.create_run_state(ticker, "2026-12-18", "crypto" if "USD" in ticker else "stock")
    with tg.run_config(config):
        out = rec.invoke(start, {"recursion_limit": 100, "configurable": {"thread_id": ticker}})
    shared = [out[k] for k in ('instrument_context', 'market_report', 'sentiment_report', 'news_report', 'fundamentals_report')]
    json.dump({'sent': SENT, 'shared': shared}, open(home / f'sent-{ticker}.json', 'w'))
    sizes[ticker] = {k: len(str(v)) for k, v in out.items()}
    print(ticker, f"{time.time() - t:.1f}s", {k: v for k, v in sizes[ticker].items() if v > 300}, out.get("final_rating"))
from stateweight.report import write
p = rec.profile(root=str(here / "TradingAgents")); write(p, here / f"report-{name}")
if save: print("database on disk", db.stat().st_size + sum(f.stat().st_size for f in home.glob("checkpoints.db-wal")))
