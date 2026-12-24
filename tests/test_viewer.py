"""What the map says, by running its own script in Node on a stand-in for the page."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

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
        given = json.dumps({"data": data, "size": size, "server": server, "stored": stored or {}})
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
