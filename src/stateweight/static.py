"""What a project's source alone shows about its graphs' state. Nothing is run or imported.

Sizes need a run. But three costly habits are visible in the code: keys that are written and
never read by name, nodes that hand the whole state back, and message lists nothing trims.
Everything uncertain counts as fine, so what's left is worth looking at.
"""
from __future__ import annotations

import ast
import os
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from .scan import MAX_FILES, SKIP, _name, _read_key, _text, is_test

OTHER = {".ts", ".tsx", ".js", ".jsx", ".html", ".vue", ".svelte", ".j2", ".jinja", ".jinja2", ".yaml", ".yml", ".txt", ".prompt", ".ipynb", ".md", ".toml"}
DOCS = {".md", ".txt"}         # only prompts in these count as readers: `{key}`, not prose
TRIMS = re.compile(r"trim_messages|RemoveMessage|REMOVE_ALL_MESSAGES|SummarizationNode|SummarizationMiddleware|summari[sz]e_(conversation|messages|history)"
                   r"|(messages|history|state\[[\"']\w+[\"']\]|\.get\([\"']messages[\"'][^)]*\))\s*\[\s*-\s*\w+\s*:")
SAVER = re.compile(r"\b(InMemorySaver|MemorySaver|(?:Async)?(?:Shallow)?(?:Postgres|Sqlite|Redis|MongoDB|MySQL|PyMySQL|AIOMySQL|DynamoDB|Oracle|CosmosDB|Firestore)Saver)\b")


class Source:
    """Every parsed file of a project, with the lookups the checks need."""

    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root).resolve()
        self.trees: dict[str, ast.Module] = {}
        self.text: dict[str, str] = {}
        self.other: dict[str, str] = {}
        self.classes: dict[str, list[tuple[str, ast.ClassDef]]] = defaultdict(list)
        self.functions: dict[str, list[tuple[str, ast.AST]]] = defaultdict(list)
        for path, rel in self._files():
            try:
                text = path.read_text(encoding="utf-8-sig", errors="replace")
                if path.suffix != ".py":
                    self.other[rel] = text
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    tree = ast.parse(text, filename=rel)
            except (SyntaxError, ValueError, OSError, RecursionError, MemoryError):
                continue
            self.trees[rel], self.text[rel] = tree, text
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    self.classes[node.name].append((rel, node))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.functions[node.name].append((rel, node))

    def _files(self) -> Iterator[tuple[Path, str]]:
        count = 0
        for folder, dirs, files in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith(".") and not (Path(folder) / d / "pyvenv.cfg").exists())
            for name in sorted(files):
                path = Path(folder) / name
                if path.suffix == ".py" or path.suffix in OTHER and not re.search(r"lock|\.min\.", name) and path.stat().st_size < 400_000:
                    count += 1
                    if count > MAX_FILES * 2:
                        return
                    yield path, path.relative_to(self.root).as_posix()

    def pick(self, found: list[tuple[str, Any]], near: str) -> tuple[str, Any] | None:
        """The definition a name most likely means, seen from the file ``near``. None if unclear."""
        for test in (lambda r: r == near, lambda r: self._imports(near, r), lambda r: r.rsplit("/", 1)[0] == near.rsplit("/", 1)[0]):
            hits = [f for f in found if test(f[0])]
            if len(hits) == 1:
                return hits[0]
            if hits and hits[0][0] == near:
                return hits[-1]
        return found[0] if len(found) == 1 else None

    def _imports(self, near: str, rel: str) -> bool:
        end = rel.removesuffix(".py").removesuffix("/__init__").split("/")
        for node in ast.walk(self.trees[near]):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[-2:] == end[-len(node.module.split(".")[-2:]):]:
                return True
        return False


# --------------------------------------------------------------------------
# Graphs, their state and their nodes
# --------------------------------------------------------------------------
def fields(src: Source, name: str, near: str, seen: frozenset = frozenset()) -> dict[str, dict]:
    """{key: {file, line, reducer}} for a state class, with the classes it inherits from."""
    if name == "MessagesState":
        return {"messages": {"file": "", "line": 0, "reducer": True, "appends": False}}
    found = src.pick(src.classes.get(name, []), near)
    if not found or name in seen:
        return {}
    rel, cls = found
    out: dict[str, dict] = {}
    for base in cls.bases:
        out.update(fields(src, _name(base), rel, seen | {name}))
    for item in cls.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and not item.target.id.startswith("_"):
            shown = ast.unparse(item.annotation)
            if "ClassVar" not in shown:
                out[item.target.id] = {"file": rel, "line": item.lineno, "reducer": "Annotated[" in shown and "UntrackedValue" not in shown,
                                       "appends": bool(re.search(r"^Annotated\[.*,\s*(operator\.)?(add|iadd|concat)\]$", shown, re.S))}
    return out


def _scopes(tree: ast.Module) -> Iterator[ast.AST]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            yield node


def graphs(src: Source) -> list[dict]:
    out = []
    for rel, tree in src.trees.items():
        if is_test(rel) or "StateGraph" not in src.text[rel]:
            continue
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _name(n.func) == "StateGraph"]
        for call in calls:
            state = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "state_schema"), None)
            var = next((ast.unparse(n.targets[0]) for n in ast.walk(tree) if isinstance(n, ast.Assign) and call in ast.walk(n.value)), None)
            inner = [s for s in _scopes(tree) if s is not tree and s.lineno <= call.lineno <= s.end_lineno]
            scope = max(inner, key=lambda s: s.lineno, default=tree)
            adds = _adds(scope, var) or _adds(tree, var if var and "." in var else None if len(calls) == 1 else var)
            nodes = {}
            for add, args in [pair for add in adds for pair in _each(scope, add)]:
                target = args[1] if len(args) > 1 else args[0] if args else None
                if isinstance(target, ast.Call) and _name(target.func) == "get" and len(target.args) == 2:
                    target = target.args[1]  # overrides.get("node", fn): the usual one
                if isinstance(target, ast.Call):  # partial(fn, ...), Node(), wrap(fn)
                    target = target.args[0] if target.args and _name(target.func) == "partial" else target.func
                label = _text(args[0]) if args else None
                nodes[label or _name(target) or f"line {add.lineno}"] = src.pick(src.functions.get(_name(target), []), rel) or _callable_class(src, _name(target), rel)
            out.append({"file": rel, "line": call.lineno, "state": _name(state), "nodes": nodes, "keys": fields(src, _name(state), rel) if state else {},
                        "routers": _routers(src, rel, scope, var), "attributes": _by_attribute(src, _name(state), rel)})
    return out


def _each(scope: ast.AST, add: ast.Call) -> Iterator[tuple[ast.Call, list[ast.AST]]]:
    """An add_node call and its arguments; once per item when it's in a loop over things spelled out there."""
    args = [*add.args, *(k.value for k in add.keywords if k.arg in ("action", "node"))]
    loop = max((n for n in ast.walk(scope) if isinstance(n, ast.For) and n.lineno <= add.lineno <= (n.end_lineno or 0)), key=lambda n: n.lineno, default=None)
    items = loop.iter if loop else None
    if isinstance(items, ast.Call) and _name(items.func) == "items" and isinstance(items.func, ast.Attribute) and isinstance(items.func.value, ast.Dict):
        items = ast.Tuple([ast.Tuple([k, v]) for k, v in zip(items.func.value.keys, items.func.value.values)])
    if not isinstance(items, (ast.Tuple, ast.List)) or not items.elts:
        yield add, args
        return
    for item in items.elts:
        pairs = zip(loop.target.elts, item.elts) if isinstance(loop.target, ast.Tuple) and isinstance(item, (ast.Tuple, ast.List)) else [(loop.target, item)]
        now = {_name(t): v for t, v in pairs}

        def filled(arg: ast.AST) -> ast.AST:
            if isinstance(arg, ast.Attribute) and arg.attr == "__name__" and _name(arg.value) in now:
                return ast.Constant(_name(now[_name(arg.value)]))
            return now.get(arg.id, arg) if isinstance(arg, ast.Name) else arg
        yield add, [filled(a) for a in args]


def _routers(src: Source, rel: str, scope: ast.AST, var: str | None) -> dict[str, list]:
    """{node: the functions that choose where to go after it}"""
    out: dict[str, list] = defaultdict(list)
    for call in ast.walk(scope):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "add_conditional_edges" and len(call.args) > 1:
            source, choose = _text(call.args[0]), call.args[1]
            args = next((s.args for s in [scope] if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
            if args and isinstance(choose, ast.Name):  # create(router=usual_router): take the default
                named = [*args.posonlyargs, *args.args][-len(args.defaults):] if args.defaults else []
                choose = {a.arg: d for a, d in zip(named, args.defaults)}.get(choose.id, choose)
            found = (rel, choose) if isinstance(choose, ast.Lambda) else src.pick(src.functions.get(_name(choose), []), rel)
            if source and found:
                out[source].append(found)
    return dict(out)


def _by_attribute(src: Source, name: str, near: str) -> bool:
    """Whether the state is an object (Pydantic, dataclass) rather than a dict."""
    found = src.pick(src.classes.get(name, []), near)
    if not found:
        return False
    bases = [_name(b) for b in found[1].bases]
    if any("TypedDict" in b or b == "MessagesState" for b in bases):
        return False
    return "BaseModel" in bases or any("dataclass" in ast.unparse(d) for d in found[1].decorator_list) or any(_by_attribute(src, b, found[0]) for b in bases if b != name)


def _callable_class(src: Source, name: str, near: str) -> tuple[str, Any] | None:
    found = src.pick(src.classes.get(name, []), near)
    method = next((i for i in found[1].body if isinstance(i, (ast.FunctionDef, ast.AsyncFunctionDef)) and i.name == "__call__"), None) if found else None
    return (found[0], method) if method else None


def _adds(scope: ast.AST, var: str | None) -> list[ast.Call]:
    return [n for n in ast.walk(scope) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_node"
            and (var is None or ast.unparse(n.func.value).split(".add_node(")[0] == var or ".add_node(" in ast.unparse(n.func.value))]


# --------------------------------------------------------------------------
# The three checks
# --------------------------------------------------------------------------
def unread(src: Source, graph: dict) -> dict[str, dict]:
    """Keys some code writes, with no sign anywhere that anything reads them."""
    keys = set(graph["keys"])
    written: dict[str, dict] = {}
    alive: set[str] = set()
    spread = False
    for rel, tree in src.trees.items():
        if is_test(rel):
            continue
        keyed = set()  # string constants that are dict keys: writes, not reads
        for node in ast.walk(tree):
            where = {"file": rel, "line": getattr(node, "lineno", 0)}
            if isinstance(node, ast.Dict):
                for k in node.keys:
                    if _text(k) in keys:
                        keyed.add(id(k))
                        written.setdefault(_text(k), where)
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)) and _text(node.slice) in keys:
                keyed.add(id(node.slice))
                written.setdefault(_text(node.slice), where)
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg in keys:
                        written.setdefault(kw.arg, where)
                    elif kw.arg is None and _name(kw.value) in ("state", "result", "final_state", "s"):
                        spread = True
            elif isinstance(node, ast.Attribute):
                if isinstance(node.ctx, ast.Load):
                    alive.add(node.attr)
                elif node.attr in keys:
                    written.setdefault(node.attr, where)
            if (read := _read_key(node)) is not None:
                alive.add(read)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in keyed:
                if node.value in keys:
                    alive.add(node.value)  # named in a list, a getattr, a config: may be a read
                elif "{" in node.value:
                    alive.update(re.findall(r"\{\s*(\w+)", node.value))  # a prompt template
    if spread:
        alive.update(a.arg for found in src.functions.values() for _, f in found for a in [*f.args.args, *f.args.kwonlyargs])
    for rel, text in src.other.items():
        if Path(rel).suffix in DOCS:
            alive.update(re.findall(r"\{\s*(\w+)", text))
        else:
            alive.update(k for k in keys - alive if re.search(rf"\b{re.escape(k)}\b", text))
    return {k: {**written[k], "declared": graph["keys"][k]} for k in sorted(keys & written.keys() - alive)}


def reads(src: Source, graph: dict) -> dict[str, dict]:
    """{node: {"reads", "routes", "whole"}}: the keys a node's code can read, following the state into helpers.

    ``whole`` means the state went somewhere this can't follow, so there may be more."""
    keys = set(graph["keys"])
    out = {}
    for node, found in graph["nodes"].items():
        if found:
            mine, whole = _follow(src, found[0], found[1], None, keys, set())
            routes: set[str] = set()
            for rel, choose in graph["routers"].get(node, []):
                more, blind = _follow(src, rel, choose, None, keys, set())
                routes |= more
                whole |= blind
            out[node] = {"reads": mine, "routes": routes, "whole": whole}
    return out


PROVIDER = re.compile(r"\.chat\.completions\.(create|parse)|\.messages\.(create|stream)\(|\.responses\.(create|parse)|\.generate_content|litellm\.a?completion"
                      r"|\.converse(_stream)?\(|api\.(openai|anthropic|mistral|groq)\.(com|ai)")


def providers(src: Source, graph: dict) -> list[str]:
    """Nodes whose code, or a helper it calls, seems to call a model provider without LangChain."""
    def calls(rel: str, fn: Any, done: set, depth: int = 0) -> bool:
        if id(fn) in done or depth > 4:
            return False
        done.add(id(fn))
        if PROVIDER.search(ast.get_source_segment(src.text[rel], fn) or ""):
            return True
        helpers = (src.pick(src.functions.get(_name(c.func), []), rel) for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name))
        return any(calls(h[0], h[1], done, depth + 1) for h in helpers if h)
    return [node for node, found in graph["nodes"].items() if found and calls(found[0], found[1], set())]


COPIES = {"dict", "deepcopy", "copy", "cast"}
HARMLESS = {"len", "bool", "isinstance", "type", "id", "hasattr"}


def _follow(src: Source, rel: str, fn: Any, param: str | None, keys: set[str], done: set) -> tuple[set[str], bool]:
    args = [a.arg for a in [*fn.args.posonlyargs, *fn.args.args] if a.arg not in ("self", "cls")]
    param = param or (args[0] if args else None)
    if not param or (id(fn), param) in done:
        return set(), False
    done.add((id(fn), param))
    nodes = [n for part in (fn.body if isinstance(fn.body, list) else [fn.body]) for n in ast.walk(part)]
    names = {param}
    for _ in range(3):  # a copy of a copy
        for n in nodes:
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                target = n.targets[0] if isinstance(n, ast.Assign) else n.target
                if isinstance(target, ast.Name) and (isinstance(n.value, ast.Name) and n.value.id in names or _is_whole(n.value, names)):
                    names.add(target.id)
    is_state = lambda n: isinstance(n, ast.Name) and n.id in names  # noqa: E731
    found: set[str] = set()
    whole = False
    for n in nodes:
        if isinstance(n, ast.Subscript) and is_state(n.value) and isinstance(n.ctx, ast.Load):
            found.add(_text(n.slice) or "")
            whole |= _text(n.slice) is None  # state[name]
        elif isinstance(n, ast.Compare) and any(is_state(c) for c in n.comparators) and _text(n.left):
            found.add(_text(n.left))
        elif isinstance(n, ast.Attribute) and is_state(n.value) and isinstance(n.ctx, ast.Load):
            if n.attr in ("items", "values", "keys", "model_dump", "dict", "json"):
                whole = True
            found.add(n.attr)
        elif isinstance(n, (ast.For, ast.comprehension)) and is_state(n.iter):
            whole = True
        if not isinstance(n, ast.Call):
            continue
        if isinstance(n.func, ast.Attribute) and is_state(n.func.value) and n.func.attr in ("get", "pop", "setdefault") and n.args:
            found.add(_text(n.args[0]) or "")
            whole |= _text(n.args[0]) is None
        called = _name(n.func)
        given = [(i, None) for i, a in enumerate(n.args) if is_state(a)] + [(None, k.arg) for k in n.keywords if is_state(k.value)]
        for place, keyword in given:
            if called in COPIES | HARMLESS:
                continue
            helper = src.pick(src.functions.get(called, []), rel)
            if keyword is None and helper:
                theirs = [a.arg for a in [*helper[1].args.posonlyargs, *helper[1].args.args] if a.arg not in ("self", "cls")]
                keyword = theirs[place] if place < len(theirs) else None
            if helper and keyword:
                more, blind = _follow(src, helper[0], helper[1], keyword, keys, done)
                found |= more
                whole |= blind
            else:
                whole = True
    return found & keys, whole


def saver_of(src: Source, graph: dict) -> str | None:
    """The checkpointer this graph's file compiles it with, if it names one."""
    text = src.text[graph["file"]]
    named = SAVER.findall(text) or savers(src)
    return named[0] if re.search(r"\.compile\([^)]*checkpointer\s*=\s*(?!None|False)", text) and named else None


def handed_back(src: Source, graph: dict) -> list[dict]:
    """Nodes that return the whole state: ``return state`` or ``return {**state, ...}``.

    ``doubles`` names the lists this appends to themselves: LangGraph runs a returned key through its
    reducer, and with ``operator.add`` that's the old list plus the old list."""
    out = []
    for name, found in graph["nodes"].items():
        if not found or is_test(found[0]):
            continue
        rel, fn = found
        args = [a.arg for a in [*fn.args.posonlyargs, *fn.args.args] if a.arg not in ("self", "cls")]
        if not args:
            continue
        state = args[0]
        copies, replaced = {state}, {}
        for node in _own(fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and _is_whole(node.value, copies):
                copies.add(node.targets[0].id)
                replaced[node.targets[0].id] = _set_in(node.value)
        for node in _own(fn):
            if isinstance(node, ast.Return) and node.value is not None and (_is_whole(node.value, copies) or isinstance(node.value, ast.Name) and node.value.id in copies):
                new = _set_in(node.value) | replaced.get(node.value.id, set()) if isinstance(node.value, ast.Name) else _set_in(node.value)
                changed = {_text(n.slice) for n in _own(fn) if isinstance(n, ast.Subscript) and not isinstance(n.ctx, ast.Load)}  # may have been emptied
                out.append({"node": name, "file": rel, "line": node.lineno, "how": ast.unparse(node.value).split("\n")[0][:60],
                            "doubles": [k for k, f in graph["keys"].items() if f["appends"] and k not in new | changed]})
                break
    return out


def _set_in(value: ast.AST) -> set[str]:
    """Keys given a value of their own next to ``**state``."""
    return {k for k in map(_text, value.keys) if k} if isinstance(value, ast.Dict) else set()


def _own(fn: ast.AST) -> Iterator[ast.AST]:
    """The nodes of a function, without those of functions inside it."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _is_whole(value: ast.AST, names: set[str]) -> bool:
    if isinstance(value, ast.Dict):
        return any(k is None and isinstance(v, ast.Name) and v.id in names for k, v in zip(value.keys, value.values))
    if isinstance(value, ast.Call):
        if isinstance(value.func, ast.Attribute) and value.func.attr == "copy" and isinstance(value.func.value, ast.Name) and value.func.value.id in names:
            return True
        return _name(value.func) in ("dict", "deepcopy", "copy") and len(value.args) == 1 and isinstance(value.args[0], ast.Name) and value.args[0].id in names
    return False


def untrimmed(src: Source, graph: dict) -> str | None:
    """The message list of a graph, if it's appended to and nothing in the project ever trims one."""
    key = next((k for k, f in graph["keys"].items() if f["reducer"] and re.search(r"messages|history", k)), None)
    return key if key and not any(TRIMS.search(t) for rel, t in src.text.items() if not is_test(rel)) else None


def savers(src: Source) -> list[str]:
    return sorted({m[1] for rel, t in src.text.items() if not is_test(rel) for m in SAVER.finditer(t)})


def check(root: str | os.PathLike) -> list[dict]:
    """One row for each graph outside tests, biggest first."""
    src = Source(root)
    kinds = savers(src)
    rows = []
    for g in sorted(graphs(src), key=lambda g: (-len(g["nodes"]), g["file"], g["line"])):
        rows.append({"file": g["file"], "line": g["line"], "state": g["state"], "nodes": len(g["nodes"]), "found": sum(bool(f) for f in g["nodes"].values()),
                     "keys": len(g["keys"]), "unread": unread(src, g), "handed_back": handed_back(src, g), "untrimmed": untrimmed(src, g), "savers": kinds})
    return rows
