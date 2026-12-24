"""Which key, and how much old history, fills a checkpoint database. It only ever reads.

SQLite is opened read-only, and Postgres in a read-only transaction. Both have a time limit. Stored values are never decoded: LangGraph's own
loader can run code from the data, so this only steps over them to see how long each one is. Thread ids are counted, never shown.
"""
from __future__ import annotations

import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import unquote, urlsplit

from .fixes import human

TIMEOUT, ROWS = 30.0, 2000
OWN = re.compile(r"^(__\w+__|branch:.*|__pregel_\w+|\w+:__\w+__)$")  # what LangGraph keeps for itself
POSTGRES = ("postgres://", "postgresql://")


class TooSlow(ValueError):
    pass


def inspect(target: str, *, timeout: float = TIMEOUT, rows: int = ROWS, schema: str | None = None) -> dict:
    if not timeout > 0 or rows < 2:
        raise ValueError("--timeout must be more than 0, and --rows at least 2")
    if target.startswith(POSTGRES):
        return postgres(target, timeout, rows, schema)
    if "://" in target:
        raise ValueError("this reads SQLite files and postgresql:// addresses")
    return sqlite(Path(target), timeout, rows)


# --------------------------------------------------------------------------
# msgpack, measured without being decoded
# --------------------------------------------------------------------------
_FIXED = {0xC0: 0, 0xC2: 0, 0xC3: 0, 0xCA: 4, 0xCB: 8, 0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8, 0xD0: 1, 0xD1: 2, 0xD2: 4, 0xD3: 8,
          0xD4: 2, 0xD5: 3, 0xD6: 5, 0xD7: 9, 0xD8: 17}
_LONG = {0xC4: (1, 0), 0xC5: (2, 0), 0xC6: (4, 0), 0xC7: (1, 1), 0xC8: (2, 1), 0xC9: (4, 1), 0xD9: (1, 0), 0xDA: (2, 0), 0xDB: (4, 0)}  # bytes of length, bytes of type


def _step(b: bytes, i: int) -> tuple[int, int]:
    """(where the next thing starts, how many things inside this one follow)"""
    c = b[i]
    if c <= 0x7F or c >= 0xE0:
        return i + 1, 0
    if c <= 0x8F:
        return i + 1, 2 * (c & 15)
    if c <= 0x9F:
        return i + 1, c & 15
    if c <= 0xBF:
        return i + 1 + (c & 31), 0
    if c in _FIXED:
        return i + 1 + _FIXED[c], 0
    if c in _LONG:
        size, kind = _LONG[c]
        return i + 1 + size + kind + int.from_bytes(b[i + 1:i + 1 + size], "big"), 0
    if c in (0xDC, 0xDD, 0xDE, 0xDF):
        size = 2 if c in (0xDC, 0xDE) else 4
        return i + 1 + size, int.from_bytes(b[i + 1:i + 1 + size], "big") * (2 if c >= 0xDE else 1)
    raise ValueError("not msgpack")


def _past(b: bytes, i: int, until: float) -> int:
    left, steps = 1, 0
    while left:
        i, inside = _step(b, i)
        left, steps = left + inside - 1, steps + 1
        if not steps % 50_000 and time.perf_counter() > until:
            raise sqlite3.OperationalError("interrupted")
    return i


def _entries(b: bytes, i: int, until: float) -> Iterator[tuple[str, int, int]]:
    """(key, start, end) of each value of the map at ``i``."""
    if not (0x80 <= b[i] <= 0x8F or b[i] in (0xDE, 0xDF)):
        raise ValueError("not a map")
    i, inside = _step(b, i)
    for _ in range(inside // 2):
        at = _past(b, i, until)
        c = b[i]
        head = 1 if 0xA0 <= c <= 0xBF else 1 + _LONG[c][0] if c in (0xD9, 0xDA, 0xDB) else 0
        end = _past(b, at, until)
        yield b[i + head:at].decode("utf-8", "replace") if head else "?", at, end
        i = end


def weigh_blob(blob: bytes, until: float = float("inf")) -> dict[str, int] | None:
    """{channel: bytes} of a saved checkpoint, or None if it's in a form this can't read, such as an encrypted one."""
    try:
        for key, start, end in _entries(blob, 0, until):
            if key == "channel_values":
                if end > len(blob):
                    return None
                return {name: b - a for name, a, b in _entries(blob, start, until)}
    except (ValueError, IndexError):
        return None
    return {}


# --------------------------------------------------------------------------
# SQLite
# --------------------------------------------------------------------------
def sqlite(path: Path, timeout: float, rows: int) -> dict:
    if not path.is_file():
        raise ValueError(f"there's no file {path}")
    with open(path, "rb") as f:
        head = f.read(20)
    if head[:16] != b"SQLite format 3\0":
        raise ValueError(f"{path} isn't a SQLite database")
    wal = Path(f"{path}-wal")
    pending = wal.stat().st_size if wal.exists() else 0
    # In write-ahead mode even a read-only connection creates files next to the database. With no changes waiting there, "immutable" leaves the folder alone.
    still = head[18:20] == b"\2\2" and not pending
    look = lambda: (path.stat().st_size, path.stat().st_mtime_ns, wal.stat().st_size if wal.exists() else 0)  # noqa: E731
    before, until = look(), time.perf_counter() + timeout
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro{'&immutable=1' if still else ''}", uri=True, timeout=min(timeout, 5))
    try:
        db.execute("PRAGMA query_only = ON")
        db.set_progress_handler(lambda: time.perf_counter() > until, 20_000)
        found = _sqlite(db, path, rows, until)
    except sqlite3.OperationalError as err:
        if "interrupted" in str(err):
            raise TooSlow(f"stopped after {timeout:g} s without finishing. Give it longer with --timeout, or look at a copy") from None
        raise ValueError(f"SQLite couldn't read it: {err}") from None
    except sqlite3.DatabaseError as err:
        raise ValueError(f"SQLite couldn't read it: {err}") from None
    finally:
        db.close()
    return {**found, "disk": found["disk"] + pending, "moved": look() != before}


def _sqlite(db: sqlite3.Connection, path: Path, rows: int, until: float) -> dict:
    one = lambda sql, *args: db.execute(sql, args).fetchone()  # noqa: E731
    columns = {t: {c[1] for c in db.execute(f"PRAGMA table_info({t})")} for t in ("checkpoints", "writes")}
    if not {"thread_id", "checkpoint_id", "checkpoint"} <= columns["checkpoints"]:
        raise ValueError(f"{path.name} has no LangGraph checkpoints in it")
    newest = "SELECT thread_id, checkpoint_ns, max(checkpoint_id) AS id FROM checkpoints GROUP BY 1, 2"
    is_new = "EXISTS (SELECT 1 FROM newest n WHERE n.thread_id = t.thread_id AND n.checkpoint_ns = t.checkpoint_ns AND n.id = t.checkpoint_id)"
    size = "coalesce(length(checkpoint), 0) + coalesce(length(metadata), 0)"
    n, total, old = one(f"WITH newest AS MATERIALIZED ({newest}) SELECT count(*), coalesce(sum(s), 0), coalesce(sum(CASE WHEN new THEN 0 ELSE s END), 0) "
                        f"FROM (SELECT {size} AS s, {is_new} AS new FROM checkpoints t)")
    tables = [{"name": "checkpoints", "rows": n, "size": total, "old": old}]
    if columns["writes"]:
        w = one(f"WITH newest AS MATERIALIZED ({newest}) SELECT count(*), coalesce(sum(s), 0), coalesce(sum(CASE WHEN new THEN 0 ELSE s END), 0) "
                f"FROM (SELECT coalesce(length(value), 0) AS s, {is_new} AS new FROM writes t)")
        tables.append({"name": "writes", "rows": w[0], "size": w[1], "old": w[2]})

    keys: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0])
    read = unread = 0
    for new in (1, 0):  # sampled apart, so that a few newest checkpoints aren't lost among many old ones
        count, whole = one(f"WITH newest AS MATERIALIZED ({newest}) SELECT count(*), coalesce(sum(length(checkpoint)), 0) FROM checkpoints t WHERE {is_new} = ?", new)
        step, used, held = max(1, -(-count // max(1, rows // 2))), 0, defaultdict(lambda: [0, 0])
        for ns, blob in db.execute(f"WITH newest AS MATERIALIZED ({newest}) SELECT checkpoint_ns, checkpoint FROM checkpoints t WHERE {is_new} = ? AND t.rowid % ? = 0", (new, step)):
            if time.perf_counter() > until:
                raise sqlite3.OperationalError("interrupted")
            found = weigh_blob(blob, until) if isinstance(blob, bytes) else None
            read, unread, used = read + 1, unread + (found is None), used + len(blob or b"")
            for name, size_ in (found or {}).items():
                held[_named(ns, name)][0] += size_
                held[_named(ns, name)][1] += 1
        scale = whole / used if used and step > 1 else 1
        for name, (size_, times) in held.items():
            row = keys[name]
            row[0], row[1], row[2] = row[0] + size_ * scale, row[1] + (0 if new else size_ * scale), row[2] + times * step
    page, pages, free = (one(f"PRAGMA {p}")[0] for p in ("page_size", "page_count", "freelist_count"))
    threads, most = one(f"SELECT count(*), coalesce(max(s), 0) FROM (SELECT sum({size}) AS s FROM checkpoints GROUP BY thread_id)")
    return {"kind": "SQLite", "name": path.name, "disk": page * pages, "free": page * free, "threads": threads, "biggest": most, "checkpoints": n, "tables": tables,
            "history": True, "read": read, "unread": unread, "keys": _keys({k: [round(s), round(o), c] for k, (s, o, c) in keys.items()})}


def _named(ns: str | None, name: str) -> str:
    inside = " > ".join(part.split(":")[0] for part in (ns or "").split("|") if part)  # a subgraph's namespace ends in a random id
    name = "(LangGraph's own)" if OWN.match(name) else name
    return f"{inside} > {name}" if inside else name


def _keys(found: dict[str, list]) -> list[dict]:
    return sorted(({"name": k, "size": s, "old": o, "versions": c} for k, (s, o, c) in found.items()), key=lambda k: (-k["size"], k["name"]))


# --------------------------------------------------------------------------
# Postgres
# --------------------------------------------------------------------------
def postgres(url: str, timeout: float, rows: int, schema: str | None) -> dict:
    try:
        import psycopg
        from psycopg import sql
    except ImportError:
        raise ValueError("reading Postgres needs psycopg: pip install \"stateweight[postgres]\"") from None

    until = time.perf_counter() + timeout
    try:
        db = psycopg.connect(url, connect_timeout=max(2, min(10, int(timeout))), application_name="stateweight", prepare_threshold=None)
    except psycopg.Error as err:
        raise ValueError(f"can't connect: {_hidden(str(err), url)}") from None
    try:
        db.read_only, db.isolation_level = True, psycopg.IsolationLevel.REPEATABLE_READ  # one transaction, rolled back at the end

        def ask(query: Any, *args: Any) -> list[tuple]:
            left = int((until - time.perf_counter()) * 1000)
            if left <= 0:
                raise TooSlow
            with db.transaction():  # a savepoint, so a query that runs out of time doesn't lose the rest
                db.execute(sql.SQL("SET LOCAL statement_timeout = {}").format(left))
                return db.execute(query, args or None).fetchall()

        db.execute("SET LOCAL lock_timeout = '2s'")
        if db.execute("SHOW transaction_read_only").fetchone()[0] != "on":
            raise ValueError("Postgres didn't accept a read-only transaction, so nothing was read")
        return _postgres(ask, sql, db.info.dbname, schema, timeout, rows)
    except (TooSlow, psycopg.errors.QueryCanceled):
        raise TooSlow(f"stopped after {timeout:g} s without finishing. Give it longer with --timeout, or use a read replica") from None
    except psycopg.Error as err:
        raise ValueError(f"Postgres said: {_hidden(str(err), url)}") from None
    finally:
        try:
            db.rollback()
        except psycopg.Error:
            pass
        db.close()


def _hidden(text: str, url: str) -> str:
    try:
        secret = urlsplit(url).password
    except ValueError:
        secret = None
    for s in {secret, unquote(secret or "")} - {None, ""}:
        text = text.replace(s, "***")
    return " ".join(text.replace(url, "the database").split())


def _postgres(ask: Any, sql: Any, name: str, schema: str | None, timeout: float, rows: int) -> dict:
    import psycopg

    at = ask("SELECT n.nspname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE c.oid = to_regclass(%s)",
             f'"{schema.replace(chr(34), chr(34) * 2)}".checkpoints' if schema else "checkpoints")
    if not at:
        raise ValueError(f"no LangGraph checkpoints in {name}" + (f", schema {schema}" if schema else ". In another schema? Name it with --schema"))
    schema = at[0][0]
    has: dict[str, set] = defaultdict(set)
    for table, column in ask("SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = %s AND table_name IN ('checkpoints', 'checkpoint_blobs', 'checkpoint_writes')", schema):
        has[table].add(column)
    if not {"thread_id", "checkpoint_ns", "checkpoint"} <= has["checkpoints"] or "channel" not in has["checkpoint_blobs"]:
        raise ValueError(f"the checkpoints table in {name} isn't LangGraph's, or is too old to read")
    table = lambda t: sql.Identifier(schema, t)  # noqa: E731
    disk = dict(ask("SELECT c.relname, pg_total_relation_size(c.oid) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = %s AND c.relname IN ('checkpoints', 'checkpoint_blobs', 'checkpoint_writes')", schema))
    out = {"kind": "Postgres", "name": f"{name}, schema {schema}", "disk": sum(disk.values()), "free": 0, "read": None, "unread": 0, "moved": False,
           "history": "checkpoint_id" in has["checkpoints"], "tables": [{"name": t, "rows": None, "size": s, "old": None} for t, s in disk.items()],
           "threads": None, "biggest": None, "checkpoints": None, "keys": [], "late": False}
    history = out["history"]
    # The newest checkpoint of each thread says which version of every key it uses. Lengths are known without loading the values.
    newest = sql.SQL("newest AS (SELECT thread_id, checkpoint_ns, " + ("max(checkpoint_id)" if history else "NULL::text") + " AS id FROM {} GROUP BY 1, 2)").format(table("checkpoints"))
    current = sql.SQL("current AS (SELECT c.thread_id, c.checkpoint_ns, v.key, v.value FROM newest n JOIN {} c ON c.thread_id = n.thread_id AND c.checkpoint_ns = n.checkpoint_ns "
                      + ("AND c.checkpoint_id = n.id " if history else "") + "CROSS JOIN LATERAL jsonb_each_text(c.checkpoint -> 'channel_versions') v)").format(table("checkpoints"))
    try:
        out["checkpoints"], out["threads"] = ask(sql.SQL("SELECT count(*), count(DISTINCT thread_id) FROM {}").format(table("checkpoints")))[0]
        mine = {t["name"]: t for t in out["tables"]}
        keys: dict[str, list] = defaultdict(lambda: [0, 0, 0])

        def add(found: list[tuple], times: int = 1) -> None:
            for ns, channel, count, size, old in found:
                row = keys[_named(ns, channel)]
                row[0], row[1], row[2] = row[0] + size * times, row[1] + old * times, row[2] + count * times
            out["keys"] = _keys(keys)

        found = ask(sql.SQL("WITH {}, {} SELECT regexp_replace(b.checkpoint_ns, ':[^|]*', '', 'g'), b.channel, count(*), coalesce(sum(octet_length(b.blob)), 0)::bigint, "
                            + ("coalesce(sum(octet_length(b.blob)) FILTER (WHERE k.key IS NULL), 0)::bigint " if history else "0::bigint ")
                            + "FROM {} b " + ("LEFT JOIN current k ON k.thread_id = b.thread_id AND k.checkpoint_ns = b.checkpoint_ns AND k.key = b.channel AND k.value = b.version " if history else "")
                            + "GROUP BY 1, 2").format(newest, current, table("checkpoint_blobs")))
        add(found)
        if "checkpoint_blobs" in mine:
            mine["checkpoint_blobs"].update(rows=sum(r[2] for r in found), old=_part(sum(r[4] for r in found), sum(r[3] for r in found), disk["checkpoint_blobs"]) if history else None)
        if history:
            for t, blob in (("checkpoints", "checkpoint"), ("checkpoint_writes", "blob")):
                if t in mine:
                    n, size, old = ask(sql.SQL("WITH {} SELECT count(*), coalesce(sum(pg_column_size(t.{})), 0)::bigint, coalesce(sum(pg_column_size(t.{})) FILTER (WHERE n.id IS NULL), 0)::bigint "
                                               "FROM {} t LEFT JOIN newest n ON n.thread_id = t.thread_id AND n.checkpoint_ns = t.checkpoint_ns AND n.id = t.checkpoint_id")
                                       .format(newest, sql.Identifier(blob), sql.Identifier(blob), table(t)))[0]
                    mine[t].update(rows=n, old=_part(old, size, disk[t]))
        out["biggest"] = ask(sql.SQL("SELECT coalesce(max(s), 0)::bigint FROM (SELECT sum(n) AS s FROM (SELECT thread_id, octet_length(blob) AS n FROM {} UNION ALL "
                                     "SELECT thread_id, pg_column_size(checkpoint) FROM {}) a GROUP BY thread_id) x").format(table("checkpoint_blobs"), table("checkpoints")))[0][0]
        # Plain strings and numbers are kept in the checkpoint's own row, which has to be loaded to see them. So this part goes last, and on a sample.
        out["read"] = 0
        for new in (True, False) if history else (True,):
            which = sql.SQL("FROM newest n JOIN {} t ON t.thread_id = n.thread_id AND t.checkpoint_ns = n.checkpoint_ns" + (" AND t.checkpoint_id = n.id" if history else "") if new else
                            "FROM {} t LEFT JOIN newest n ON n.thread_id = t.thread_id AND n.checkpoint_ns = t.checkpoint_ns AND n.id = t.checkpoint_id").format(table("checkpoints"))
            only = "TRUE" if new else "n.id IS NULL"
            count = ask(sql.SQL("WITH {} SELECT count(*) {} WHERE " + only).format(newest, which))[0][0]
            step = max(1, -(-count // max(1, rows // 2)))
            some = sql.SQL(f"WHERE {only} AND abs(hashtext(t.thread_id || t.checkpoint_ns" + (" || t.checkpoint_id" if history else "") + f")::bigint) % {step} = 0")
            add(ask(sql.SQL("WITH {} SELECT regexp_replace(t.checkpoint_ns, ':[^|]*', '', 'g'), v.key, count(*), coalesce(sum(pg_column_size(v.value)), 0)::bigint, "
                            + ("0::bigint " if new else "coalesce(sum(pg_column_size(v.value)), 0)::bigint ")
                            + "{} CROSS JOIN LATERAL jsonb_each(CASE jsonb_typeof(t.checkpoint -> 'channel_values') WHEN 'object' THEN t.checkpoint -> 'channel_values' ELSE '{{}}' END) v {} GROUP BY 1, 2")
                    .format(newest, which, some)), step)
            out["read"] += -(-count // step)
    except (TooSlow, psycopg.errors.QueryCanceled):
        out["late"] = timeout  # the sizes on disk are known by now, so say those
    out["tables"].sort(key=lambda t: -t["size"])
    return out


def _part(old: int, size: int, disk: int) -> int:
    """Old bytes, as a share of what the table takes on disk with its indexes."""
    return round(disk * old / size) if size else 0


# --------------------------------------------------------------------------
# In words
# --------------------------------------------------------------------------
def describe(r: dict, limit: int = 20) -> str:
    share = lambda old, size: "" if old is None else f"{old / size:.0%}" if size else "0%"  # noqa: E731
    size, old = sum(t["size"] for t in r["tables"]), sum(t["old"] or 0 for t in r["tables"])
    lines = [f"{r['name']} ({r['kind']}, read-only)", "", f"  On disk       {human(r['disk'])}" + (f", of it {human(r['free'])} free to reuse" if r["free"] else "")]
    if r["threads"] is not None:
        lines.append(f"  Threads       {r['threads']:,}, with {r['checkpoints']:,} checkpoints" + (f". The biggest thread holds {human(r['biggest'])}" if r["biggest"] else ""))
    if not r["history"]:
        lines.append("  Old versions  none: this saver keeps only the newest")
    elif not r.get("late"):
        lines.append(f"  Old versions  {share(old, size)}, {human(old)}: everything but the newest checkpoint of each thread")
    lines += ["", f"  {'Table':<30}{'size':>10}{'rows':>10}{'old':>7}"]
    lines += [f"  {t['name']:<30}{human(t['size']):>10}{'' if t['rows'] is None else format(t['rows'], ','):>10}{share(t['old'], t['size']):>7}".rstrip() for t in r["tables"]]
    if r["keys"]:
        total = sum(k["size"] for k in r["keys"]) or 1
        width = max(30, min(60, max(len(k["name"]) for k in r["keys"][:limit]) + 2))
        lines += ["", f"  {'Key':<{width}}{'size':>10}{'share':>8}{'copies':>10}{'old':>7}"]
        lines += [f"  {k['name']:<{width}}{human(k['size']):>10}{k['size'] / total:>8.0%}{k['versions']:>10,}{share(k['old'], k['size']) if r['history'] else '':>7}".rstrip() for k in r["keys"][:limit]]
        if len(r["keys"]) > limit:
            lines.append(f"  and {len(r['keys']) - limit} smaller keys")
    lines.append("")
    if r.get("late"):
        lines.append(f"  Ran out of time after {r['late']:g} s, so not every figure is here. Give it longer with --timeout, or use a read replica.")
    if r["read"] is not None and r["read"] < r["checkpoints"] and not r.get("late"):
        lines.append(f"  Keys are estimated from about {r['read']:,} of the {r['checkpoints']:,} checkpoints. --rows reads more.")
    if r["kind"] == "Postgres" and r["keys"]:
        lines.append("  Keys are sized before Postgres compresses them, so they can add up to more than the tables.")
    if r["unread"]:
        lines.append(f"  {r['unread']:,} checkpoints aren't in a form this can read (encrypted, perhaps), so their keys are missing here.")
    if r["moved"]:
        lines.append("  The database changed while it was being read, so figures may be slightly off.")
    if r["history"] and old:
        lines.append("  Old versions are for going back in time. Before removing any: with DeltaChannel, the newest state may still be built from them.")
    lines.append("  Nothing was changed. Only names and sizes were read out: no values, no thread ids.")
    return "\n".join(lines)
