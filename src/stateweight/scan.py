"""Read a project's Python (never run it) to find its graphs and who reads which key.

A run only shows the paths it took. Before calling a key unused, stateweight looks for code
that reads it anywhere in the project. Any ``x["key"]``, ``x.get("key")`` or ``"key" in x``
counts, whatever ``x`` is: a false "someone reads this" only makes a report quieter, while a
false "nobody reads this" could get a key deleted.
"""
from __future__ import annotations

import ast
import os
import warnings
from pathlib import Path

SKIP = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", "site-packages", ".tox", "build", "dist",
        ".mypy_cache", ".pytest_cache", "stateweight-report", ".next", ".idea"}
MAX_FILES = 5000


def python_files(root: Path):
    count = 0
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not (Path(folder) / d / "pyvenv.cfg").exists())
        for name in sorted(files):
            if name.endswith(".py"):
                count += 1
                if count > MAX_FILES:
                    return
                yield Path(folder) / name


def is_test(rel: str) -> bool:
    parts = rel.split("/")
    return any(p in ("tests", "test") for p in parts[:-1]) or parts[-1].startswith("test_") or parts[-1] == "conftest.py"


def scan(root: str | os.PathLike) -> dict:
    root = Path(root).resolve()
    reads: dict[str, list[dict]] = {}
    attributes: dict[str, list[dict]] = {}
    graphs, copies, files = [], [], 0
    for path in python_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the project's own warnings aren't ours to print
                tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=rel)
        except (SyntaxError, ValueError, OSError):
            continue
        files += 1
        test = is_test(rel)
        for node in ast.walk(tree):
            where = {"file": rel, "line": getattr(node, "lineno", 0)}
            if not test:
                key = _read_key(node)
                if key is not None:
                    reads.setdefault(key, []).append(where)
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    attributes.setdefault(node.attr, []).append(where)
                if isinstance(node, ast.Dict):
                    for k, v in zip(node.keys, node.values):
                        if k is None and isinstance(v, ast.Name) and v.id in ("state", "s", "st"):
                            copies.append(where)
            if isinstance(node, ast.Call) and _name(node.func) == "StateGraph":
                state = node.args[0] if node.args else next(
                    (k.value for k in node.keywords if k.arg == "state_schema"), None)
                graphs.append({**where, "state": _name(state) or "?", "test": test,
                               "nodes": _count_nodes(tree), "function": _enclosing(tree, node)})
    return {"root": str(root), "files": files, "reads": reads, "attributes": attributes, "graphs": graphs, "copies": copies}


def _read_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        return _text(node.slice)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "pop") and node.args:
        return _text(node.args[0])
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)):
        return _text(node.left)
    return None


def _text(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _name(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _name(node.value)
    return ""


def _count_nodes(tree: ast.AST) -> int:
    return sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_node"
               for n in ast.walk(tree))


def _enclosing(tree: ast.AST, target: ast.AST) -> str:
    best = ""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno <= target.lineno <= (node.end_lineno or 0):
            best = node.name
    return best
