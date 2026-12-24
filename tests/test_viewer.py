"""What the map says, by running its own script in Node on a stand-in for the page."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from stateweight.money import ready
from stateweight.report import html

ROUNDS = Path(__file__).parent.parent / "docs" / "case-studies" / "tradingagents" / "5-rounds.json"
PAGE = """
const make = (id) => { const names = new Set(); const el = { id, innerHTML: '', textContent: '', style: { setProperty() {} }, dataset: {}, offsetWidth: 300, clientWidth: 900, value: '', parts: {},
  classList: { add: (...n) => n.forEach((x) => names.add(x)), remove: (n) => names.delete(n), contains: (n) => names.has(n), toggle: (n, on = !names.has(n)) => on ? names.add(n) : names.delete(n) },
  get className() { return [...names].join(' '); }, set className(v) { names.clear(); v.split(' ').filter(Boolean).forEach((n) => names.add(n)); },
  setAttribute(k, v) { el[k] = v; }, removeAttribute(k) { if (k === 'class') names.clear(); }, querySelector: (q) => el.parts[q] ??= make(q), querySelectorAll: () => [],
  getBoundingClientRect: () => ({ width: 900, height: 600 }), addEventListener() {}, focus() {}, append() {}, remove() {}, scrollIntoView() {} }; return el; };
const made = {}, nodeEls = {}, edgeEls = {}, sent = [];
globalThis.document = { body: make('body'), documentElement: make('html'), createElement: make, addEventListener() {}, getElementById: (id) => made[id] ??= make(id),
  querySelectorAll: (q) => q === '.node[data-n]' ? ids.map((i) => { const el = nodeEls[i] ??= make(i); el.dataset.n = i; return el; })
    : q === '#edges g[data-e]' ? L.chains.map((c, i) => { const el = edgeEls[i] ??= make(i); el.dataset.e = i; el.children ??= [0, 1, 2, 3].map(make); return el; }) : [] };
made.data = { textContent: JSON.stringify(INPUT.data) };
Object.assign(globalThis, { window: globalThis, STATEWEIGHT_SERVER: INPUT.server, innerWidth: INPUT.size[0], innerHeight: INPUT.size[1], addEventListener() {}, location: { hash: '' },
  localStorage: { getItem: (k) => INPUT.stored[k] ?? null, setItem() {} },
  fetch: async (url, o) => { sent.push(JSON.parse(o.body)); return { ok: true, json: async () => ({ answer: 'ok', keys: [], session: 's' }) }; } });
"""


@pytest.fixture
def viewer(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")

    def run(probe: str, data: dict | None = None, size=(1440, 900), server=None, stored=None):
        """Run the map's script, then ``probe``: an async function's body that returns something JSON can hold."""
        data = data or json.loads(ROUNDS.read_text(encoding="utf-8"))
        code = max(re.findall(r"<script>(.*?)</script>", html({}), re.S), key=len)
        given = json.dumps({"data": ready(data), "size": size, "server": server, "stored": stored or {}})
        at = tmp_path / "probe.js"
        at.write_text(f"const INPUT = {given};\n{PAGE}\n{code}\n(async () => {{ {probe} }})().then((x) => console.log('\\n>>>' + JSON.stringify(x)));", encoding="utf-8")
        done = subprocess.run([node, str(at)], capture_output=True, text=True, encoding="utf-8", timeout=30)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout.split(">>>")[1])

    return run


def test_the_ask_bar_sends_the_prices_typed_in_cost(viewer):
    stored = {"stateweight-prices": json.dumps({"gpt-6-luna": {"in": "0.10", "out": "0.60"}, "gpt-6-sol": {"in": "", "out": ""}, "of another project": {"in": "3"}})}
    ask = "$('q').value = 'how much?'; await $('ask').onsubmit({ preventDefault() {} }); return sent;"
    server = {"token": "t", "claude": True}
    assert viewer(ask, server=server, stored=stored) == [{"question": "how much?", "session": None, "prices": {"gpt-6-luna": {"in": .1, "out": .6}}}]
    assert viewer(ask, server=server)[0]["prices"] == {}


ANALYSTS = {"Fundamentals Analyst", "Market Analyst", "News Analyst", "Sentiment Analyst"}


def test_a_step_nobody_can_see_into_is_unknown_not_unread(viewer):
    said = viewer("""pickKey('trade_date');
      const tags = Object.fromEntries(D.nodes.map((n) => [n.id, [n.opaque, nodeEls[n.id].className, nodeEls[n.id].parts['.tags'].innerHTML, nodeEls[n.id].parts['.bar'].innerHTML]]));
      const lines = L.chains.map((c, i) => [c.e.from, c.e.to, edgeEls[i].className]); return { tags, lines, panel: $('panel').innerHTML };""")
    unseen = {n: t for n, t in said["tags"].items() if t[0]}
    assert set(unseen) == ANALYSTS
    for _, name, tag, bar in unseen.values():
        assert "t-unknown" in name and ">Unknown<" in tag and "--text-3" in tag and "--bad" not in tag + bar and "not read" not in tag
    unread = [n for n, t in said["tags"].items() if "Carried, not read" in t[2]]
    assert unread and not ANALYSTS & set(unread)
    assert f"Carried unread through <b>{len(unread)}</b> step" in said["panel"] and "Unknown in <b>4</b> steps" in said["panel"]
    assert not [line for line in said["lines"] if line[1] in ANALYSTS and "bad" in line[2]]  # red says nobody ahead reads it


def test_replay_says_unknown_too(viewer):
    said = viewer("""startReplay(); const out = {};
      D.trace[0].steps.forEach((s, i) => { S.step = i; replay(); out[s.node] = [$('play').innerHTML, $('keys').innerHTML]; }); return out;""")
    for step, (words, keys) in said.items():
        assert ("What it reads is unknown." in words) == (step in ANALYSTS) and (">unknown</em>" in keys) == (step in ANALYSTS)
        assert "reads nothing" not in words or step not in ANALYSTS


def test_a_key_nobody_reads_is_still_red(viewer):
    data = json.loads(ROUNDS.read_text(encoding="utf-8"))
    next(k for k in data["keys"] if k["name"] == "trade_date").update(status="dead", read_by=[])
    for n in data["nodes"]:
        n["reads"] = [k for k in n["reads"] if k != "trade_date"]
    lines = viewer("pickKey('trade_date'); return L.chains.map((c, i) => [c.e.to, edgeEls[i].className]);", data)
    assert all("bad" in name for to, name in lines if to in ANALYSTS)


HITS = """const inside = (r, [x, y]) => x > r.x + 1 && x < r.x + r.w - 1 && y > r.y + 1 && y < r.y + r.h - 1, hits = [];
  L.chains.forEach((c, i) => { if (!c.back) return; const p = route(c);
    for (let j = 1; j < p.length; j++) for (let t = 0; t <= 200; t++) { const at = [0, 1].map((n) => p[j - 1][n] + (p[j][n] - p[j - 1][n]) * t / 200);
      for (const [cell, r] of L.pos) if (!cell.lane && inside(r, at)) hits.push(`${c.e.from} > ${c.e.to} behind ${cell.id}`); } });
  return { loops: L.chains.filter((c) => c.back).length, down: L.down, rows: new Set([...L.pos.values()].map((r) => r.band)).size, hits: [...new Set(hits)] };"""


def graph(*edges: str) -> dict:
    """A profile with these edges ("a b") and nothing else worth drawing."""
    data = json.loads(ROUNDS.read_text(encoding="utf-8"))
    pairs = [e.split() for e in edges]
    names = list(dict.fromkeys(n for pair in pairs for n in pair if not n.startswith("__")))
    data["nodes"] = [{**data["nodes"][-1], "id": n, "label": n} for n in names]
    return {**data, "edges": [{"from": a, "to": b, "times": 1} for a, b in pairs], "trace": [], "findings": [], "prompts": None, "cost": None}


@pytest.mark.parametrize("size", [(1440, 900), (1920, 1080), (1536, 864), (1280, 800), (900, 1000), (390, 844)])
def test_a_loop_never_passes_behind_another_card(viewer, size):
    found = viewer(HITS, size=size)
    assert found["loops"] == 2 and found["hits"] == []


@pytest.mark.parametrize("size", [(1440, 900), (900, 1000), (700, 1600), (2400, 500)])
def test_loops_stay_clear_in_graphs_of_other_shapes(viewer, size):
    line = [f"{a} {b}" for a, b in zip(["__start__", *"abcdefgh"], [*"abcdefgh", "__end__"])]
    stacked = ["__start__ a", *(f"a {m}" for m in "pqr"), *(f"{m} z" for m in "pqr"), "z y", "y x", "x w", "w __end__"]
    for edges in ([*line, "h b", "f e", "g c"], [*stacked, "q a", "w q", "y p", "x r"], [*stacked, "p a", "r a", "w a"]):
        found = viewer(HITS, graph(*edges), size)
        assert found["loops"] >= 3 and found["hits"] == [], (edges, found)


def test_arrowheads_take_the_color_and_weight_of_their_line(viewer):
    page = html({})
    for rule in ("#edges path.tip { fill: var(--pipe)", "#edges .good path.tip { fill: var(--good)", "#edges .bad path.tip { fill: var(--bad)"):
        assert rule in page  # #edges path { fill: none } wins over a bare .tip
    sizes = viewer("return L.chains.map((c, i) => [edgeEls[i].children[0].style.strokeWidth, +edgeEls[i].children[3].transform.match(/scale\\((.*)\\)/)[1]]);")
    sizes.sort()
    assert sizes[-1][0] > 2 * sizes[0][0] and sizes[-1][1] > 1.5 * sizes[0][1] and [s for _, s in sizes] == sorted(s for _, s in sizes)


def test_show_on_map_marks_every_step_a_finding_names(viewer):
    """The cache finding names 8 steps and no key. Only the first one used to be picked, and the finding left the panel."""
    findings = {f["id"]: f for f in json.loads(ROUNDS.read_text(encoding="utf-8"))["findings"]}
    assert len(findings["cache:unread"]["nodes"]) == 8 and not findings["cache:unread"]["keys"]
    for start in ("", "pickNode('Trader');", "openPanel(true); view('cost');"):
        said = viewer(start + """const out = {}; for (const f of D.findings) { showFinding(f); out[f.id] = { view: S.view, panel: $('panel').innerHTML,
          named: D.nodes.map((n) => n.id).filter((i) => nodeEls[i].classList.contains('named')), off: D.nodes.map((n) => n.id).filter((i) => nodeEls[i].classList.contains('off')) }; }
          reset(); out.after = D.nodes.filter((n) => nodeEls[n.id].className !== 'node' && nodeEls[n.id].className !== 'node is-dear').length; return out;""")
        assert said.pop("after") == 0
        for id, seen in said.items():
            assert seen["view"] == "map" and set(seen["named"]) == set(findings[id]["nodes"]) and not set(seen["named"]) & set(seen["off"])
            assert seen["panel"].count('class="card on"') == 1
            assert f'data-show="{id}"' in seen["panel"].split('class="card on"')[1].split('class="card "')[0]
        assert len(said["cache:unread"]["off"]) == 5  # the steps it isn't about
