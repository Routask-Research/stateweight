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
  fetch: async (url, o) => { sent.push(JSON.parse(o.body)); return { ok: true, json: async () => ({ answer: 'ok', items: [], session: 's' }) }; } });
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
    assert viewer(ask, server=server, stored=stored) == [{"question": "how much?", "session": None, "prices": {"gpt-6-luna": {"in": .1, "out": .6}}, "stream": True}]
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


CREDIT = 'Design based on <a href="https://github.com/haydenschmitty/floorplan" target="_blank" rel="noopener">Floorplan by Hayden Smith</a> (MIT)'


def test_the_credit_is_at_the_foot_of_every_panel(viewer):
    panels = viewer("""const out = [], see = () => out.push($('panel').innerHTML); see(); pickNode('Trader'); see(); pickKey('messages'); see(); showFinding(D.findings[0]); see(); openCheck(); see();
      for (const v of ['prompts', 'cost']) { $('v-' + v).onclick(); see(); } return out;""")
    assert len(panels) == 7 and all(p.endswith(f'<p class="credit">{CREDIT}</p>') for p in panels)


def test_an_exported_report_carries_the_credit(tmp_path):
    from stateweight.report import write

    page = write(json.loads(ROUNDS.read_text(encoding="utf-8")), tmp_path / "report").read_text(encoding="utf-8")
    assert CREDIT in page
    root = Path(__file__).parent.parent
    readme, notice = ((root / f).read_text(encoding="utf-8") for f in ("README.md", "NOTICE.md"))
    assert -1 < readme.index("by Hayden Smith (MIT)") < readme.index("docs/images/") and "Show on map" in notice and "Not a problem" in notice


ANSWER = {"title": "What makes the debate heavy", "answer": "[[step:Bull Researcher]] adds 15.1 KB a run, `[[Bear Researcher]]` less. Both write [[key:investment_debate_state]], not [[step:Nobody <b>]].",
          "items": [{"id": "step:Bull Researcher", "note": "+15.1 KB a run"}, {"id": "step:Bear Researcher", "note": "+12.2 KB a run"}],
          "change": {"kb": [257, 137], "usd_per_1000_turns": [131.89, 131.89]}, "basis": "measured", "followups": ["What would <caching> save?"], "session": "s"}
ASK = """const reply = async (a) => { globalThis.fetch = async (url, o) => { sent.push([url, JSON.parse(o.body)]); return { ok: true, json: async () => a }; }; $('q').value = 'why?'; await $('ask').onsubmit({ preventDefault() {} }); };
  const click = (data) => $('answer').onclick({ target: { closest: () => ({ dataset: data }) } }), marked = (c) => D.nodes.map((n) => n.id).filter((i) => nodeEls[i].classList.contains(c));
  const now = () => ({ named: marked('named'), sel: marked('sel'), off: marked('off').length, view: S.view, panel: $('panel').innerHTML.match(/<h2[^>]*>(.*?)<\\/h2>/)?.[1] });
"""


def test_an_answer_marks_its_steps_and_a_click_selects_one(viewer):
    said = viewer(ASK + f"openCheck(); await reply({json.dumps(ANSWER)}); const out = [now(), $('answer').innerHTML];" + """
      click({ ref: 'step:Bear Researcher' }); out.push(now()); click({ ref: 'key:investment_debate_state' }); out.push([S.keys, now().panel]);
      view('cost'); click({ ref: 'step:Trader' }); out.push(now()); click({ close: '' }); out.push([$('answer').hidden, now().named.length + now().off]); return out;""", server={"token": "t", "claude": True})
    both = ["Bear Researcher", "Bull Researcher"]
    first, card, second, key, outside, closed = said
    assert (sorted(first["named"]), first["sel"], first["off"], first["view"], first["panel"]) == (both, ["Bull Researcher"], 11, "map", "Bull researcher")  # it stayed on Data check
    assert (sorted(second["named"]), second["sel"], second["panel"]) == (both, ["Bear Researcher"], "Bear researcher")
    assert key == [["investment_debate_state"], "investment_debate_state"]
    assert outside["sel"] == ["Trader"] and outside["view"] == "map" and closed == [True, 0]
    assert card.count('data-ref="step:Bull Researcher"') == 2 and card.count('data-ref="step:Bear Researcher"') == 2 and "[[" not in card and "`" not in card
    assert "Nobody &lt;b&gt;" in card and "Nobody" not in "".join(re.findall('data-ref="(.*?)"', card)) and "What would &lt;caching&gt; save?" in card
    assert "State 257 KB → 137 KB" in card and "Model bill stays at $132 per 1,000 turns" in card and "Measured in these runs" in card


def test_answers_without_steps_still_show(viewer):
    said = viewer(ASK + """await reply({ answer: 'Just **words**', session: 's' }); const plain = [$('answer').innerHTML, now()];
      await reply({ answer: 'a', items: [{ id: 'key:messages', note: '' }, { id: 'key:trade_date', note: '' }] }); return [plain, S.keys, now().panel];""", server={"token": "t", "claude": True})
    assert "Just <b>words</b>" in said[0][0] and said[0][1]["named"] == [] and said[1] == ["messages", "trade_date"] and said[2] == "messages"


def test_a_failed_question_goes_back_in_the_box(viewer):
    said = viewer(ASK + """globalThis.fetch = async () => { throw new TypeError('Failed to fetch'); }; $('q').value = 'why?'; await $('ask').onsubmit({ preventDefault() {} });
      const down = [$('q').value, $('q').disabled, $('send').disabled, $('answer').innerHTML];
      globalThis.fetch = async () => ({ ok: false, json: async () => ({ error: 'Took too long.' }) }); await $('ask').onsubmit({ preventDefault() {} }); return [down, $('q').value, $('answer').innerHTML];""", server={"token": "t", "claude": True})
    assert said[0][:3] == ["why?", False, False] and "Is it still running in your terminal?" in said[0][3] and "Failed to fetch" not in said[0][3]
    assert said[1] == "why?" and "Took too long." in said[2]


@pytest.mark.parametrize("how", ["click({ stop: '' })", "click({ close: '' })", "startReplay()"])
def test_stopping_cancels_the_question(viewer, how):
    """Closing the answer used to leave Claude working, and its reply repainted the map from a hidden panel."""
    said = viewer(ASK + f"""const urls = []; let finish, cut = false;
      globalThis.fetch = (url, o) => {{ urls.push(url); if (url.endsWith('stop')) return Promise.resolve({{ ok: true }});
        o.signal.addEventListener('abort', () => cut = true); return new Promise((r) => finish = () => r({{ ok: true, json: async () => ({json.dumps(ANSWER)}) }})); }};
      $('q').value = 'why?'; const done = $('ask').onsubmit({{ preventDefault() {{}} }}); await new Promise((r) => setTimeout(r, 5));
      {how}; finish(); await done; const after = [urls, cut, $('answer').hidden, $('q').value, $('q').disabled, now().named]; stop(); clearInterval(timer); return after;""", server={"token": "t", "claude": True})
    assert said == [["/api/ask", "/api/ask/stop"], True, True, "why?", False, []]


def test_progress_shows_while_claude_works(viewer):
    said = viewer(ASK + """const seen = [], bytes = new TextEncoder().encode('{"doing": "Reading é.py"}\\n{}\\n{"doing": "Writing the answer"}\\n{"answer": "done", "session": "s"}\\n'); let at = 0;
      const read = async () => { seen.push($('doing').textContent); return at < bytes.length ? { done: false, value: bytes.slice(at, at += 17) } : { done: true }; };  // cut anywhere, even inside a letter
      globalThis.fetch = async () => ({ ok: true, body: { getReader: () => ({ read }) } }); $('q').value = 'why?'; await $('ask').onsubmit({ preventDefault() {} }); return [[...new Set(seen)], $('answer').innerHTML, session];""", server={"token": "t", "claude": True})
    assert said[0] == ["", "Reading é.py", "Writing the answer"] and '<div class="a">done</div>' in said[1] and said[2] == "s"


ADDRESS = "globalThis.history = { replaceState: (a, b, to) => location.hash = to[0] === '#' ? to : '' }; Object.assign(location, { pathname: '/', search: '' });"


def test_the_address_follows_the_selection_and_brings_it_back(viewer):
    said = viewer(ADDRESS + """const out = [], see = () => out.push(location.hash), now = () => [S.view, S.panel, S.node, S.keys, S.finding?.id ?? null];
      pickNode('Bull Researcher'); see(); pickKey('messages'); see(); showFinding(D.findings[0]); see(); openCheck(); see(); $('v-cost').onclick(); see(); $('v-map').onclick(); see();
      const back = []; for (const h of ['#step=Bull%20Researcher', '#key=messages', '#finding=cache%3Aunread', '#check', '#view=cost', '#step=Trader&view=cost', '#step=Gone&key=%E0%A4%A', '#toString=1', '#']) { go(h); back.push([h, ...now()]); if (h.length > 1 && !/Gone|toString/.test(h)) see(); }
      return [out, back];""")
    addresses = ["#step=Bull%20Researcher", "#key=messages", "#finding=repeat%3Ainvestment_debate_state", "#check", "#view=cost", ""]
    assert said[0] == [*addresses, "#step=Bull%20Researcher", "#key=messages", "#finding=cache%3Aunread", "#check", "#view=cost", "#step=Trader&view=cost"]
    nothing = ["map", "waste", None, [], None]
    assert [b[1:] for b in said[1]] == [["map", "node", "Bull Researcher", [], None], ["map", "key", None, ["messages"], None], ["map", "waste", None, [], "cache:unread"], ["map", "check", None, [], None],
                                       ["cost", "waste", None, [], None], ["cost", "node", "Trader", [], None], nothing, nothing, nothing]


def test_search_finds_keys_and_steps(viewer):
    said = viewer("""const look = (q) => { $('find').value = q; $('find').oninput(); return $('keys').innerHTML; }, enter = (key = 'Enter') => $('find').onkeydown({ key });
      $('find').blur = () => {}; const all = look(''), debate = look('Debate state'), bull = look('bull'), none = look('<zzz>'); look('bull'); enter(); const picked = S.node; look('trade date'); enter(); enter(); const key = S.keys; enter('Escape'); return { all, debate, bull, none, picked, key, cleared: $('keys').innerHTML.includes('What’s in the state') };""")
    listed = lambda html, what: re.findall(f'data-{what}="(.*?)"', html)  # noqa: E731
    assert len(listed(said["all"], "k")) > 10 and sorted(listed(said["debate"], "k")) == ["investment_debate_state", "risk_debate_state"]
    assert listed(said["bull"], "step") == ["Bull Researcher"] and "No key or step is called “&lt;zzz&gt;”" in said["none"]
    assert said["picked"] == "Bull Researcher" and said["key"] == ["trade_date"] and said["cleared"]


def test_not_a_problem_puts_a_finding_aside_with_its_reason(viewer):
    probe = """const see = () => [$('panel').innerHTML.split('Not a problem (')[0].includes('You pay to cache'), $('n-waste').textContent, $('panel').innerHTML.match(/Not a problem \\((\\d)\\)/)?.[1] ?? null];
      let kept; localStorage.setItem = (k, v) => { if (k === 'stateweight-aside') kept = v; }; const out = [see()]; """
    before, put, inside, cost, back, kept, words = viewer(probe + """putAside('cache:unread', 'We <turned> it off'); out.push(see()); const panel = $('panel').innerHTML; $('v-cost').onclick(); out.push([panel.includes('We &lt;turned&gt; it off')], see()); const saved = kept;
      reset(); view('map'); putAside('cache:unread'); out.push(see()); return [...out, JSON.parse(saved), findingCard(D.findings[0])];""")
    assert before == back == [True, 4, None] and put == [False, 3, "1"] and inside == [True] and cost[0] is False
    assert kept == {"TradingAgents, 5 rounds": {"cache:unread": "We <turned> it off"}} and "required" in words
    stored = {"stateweight-aside": json.dumps(kept)}
    assert viewer(probe + "return out;", stored=stored)[0] == [False, 3, "1"]
    other = {**json.loads(ROUNDS.read_text(encoding="utf-8")), "project": {"name": "Another", "summary": ""}}
    assert viewer(probe + "return out;", other, stored=stored)[0] == before  # one project's reasons say nothing about another's


def test_both_sides_can_be_put_away(viewer):
    said = viewer("""const has = (c) => document.body.classList.contains(c), out = []; $('b-side').onclick(); out.push(has('nopanel')); $('b-dock').onclick(); out.push(has('nodock')); pickNode('Trader'); out.push(has('nopanel'));
      $('b-dock').onclick(); out.push(has('nodock')); return out;""")
    assert said == [True, True, False, False]  # picking a step brings its panel back


def test_previewing_a_fix_thins_the_lines_and_shows_the_bill(viewer):
    probe = """
      const width = () => L.chains.map((c, i) => parseFloat(edgeEls[i].children[0].style.strokeWidth)), f = (id) => D.findings.find((x) => x.id === id);
      const card = (x) => findingCard(x), was = width(), listed = $('keys').innerHTML;
      preview(f('repeat:risk_debate_state')); const state = { width: width(), note: card(S.preview), on: S.preview.id, hash: location.hash, keys: $('keys').innerHTML };
      preview(f('cache:unread')); const cache = { width: width(), note: card(S.preview) };
      preview(f('cache:unread')); return { was, state, cache, off: S.preview, after: width(), same: $('keys').innerHTML === listed };"""
    got = viewer(probe)
    assert all(b <= a for a, b in zip(got["was"], got["state"]["width"])) and sum(b < a for a, b in zip(got["was"], got["state"]["width"])) >= 4
    assert "257 KB → 204 KB" in got["state"]["note"] and "stays $132" in got["state"]["note"] and "no code was changed" in got["state"]["note"]
    assert "With the fix (estimate)" in got["state"]["keys"] and "204 KB" in got["state"]["keys"]
    assert got["cache"]["width"] == got["was"] and "$132 → $112 per 1,000 turns" in got["cache"]["note"] and "stays 257 KB" in got["cache"]["note"]
    assert got["off"] is None and got["after"] == got["was"] and got["same"]


def test_no_preview_where_there_is_nothing_to_show(viewer):
    data = json.loads(ROUNDS.read_text(encoding="utf-8"))
    data["findings"][0] = {**data["findings"][0], "kind": "growth"}
    assert viewer("return D.findings.map((f) => canPreview(f));", data) == [False, True, True, True]
