"""The checkpoint X-ray: right about sizes, and unable to change anything."""
import hashlib
import operator
import os
import sqlite3
import sys
import types
from typing import Annotated, TypedDict

import ormsgpack
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from stateweight import xray
from stateweight.__main__ import main

TABLES = """
CREATE TABLE checkpoints (thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '', checkpoint_id TEXT NOT NULL, parent_checkpoint_id TEXT, type TEXT,
  checkpoint BLOB, metadata BLOB, PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id));
CREATE TABLE writes (thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '', checkpoint_id TEXT NOT NULL, task_id TEXT NOT NULL, idx INTEGER NOT NULL,
  channel TEXT NOT NULL, type TEXT, value BLOB, PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx));
"""


class State(TypedDict, total=False):
    log: Annotated[list, operator.add]
    doc: str
    n: int


def graph(saver):
    g = StateGraph(State)
    g.add_node("load", lambda s: {"doc": "secret words " * 400 + str(s["n"]), "log": ["said " * 100]})
    g.add_node("reply", lambda s: {"log": ["answered " * 30]})
    g.add_edge(START, "load")
    g.add_edge("load", "reply")
    g.add_edge("reply", END)
    return g.compile(checkpointer=saver)


def play(app):
    for who in ("ana@example.com", "ben@example.com"):
        for n in range(4):
            app.invoke({"n": n}, {"configurable": {"thread_id": who}})


@pytest.fixture
def database(tmp_path):
    """What LangGraph's SqliteSaver writes, from a real run: same tables, same serializer, same write-ahead mode."""
    memory, folder = InMemorySaver(), tmp_path / "db"
    folder.mkdir()
    play(app := graph(memory))
    db, pack = sqlite3.connect(folder / "checkpoints.db"), JsonPlusSerializer()
    db.executescript("PRAGMA journal_mode=WAL;" + TABLES)
    for who in ("ana@example.com", "ben@example.com"):
        for c in app.checkpointer.list({"configurable": {"thread_id": who}}):
            at = c.config["configurable"]
            db.execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, ?, ?)", (who, "", at["checkpoint_id"], None, *pack.dumps_typed(c.checkpoint), b"{}"))
            for i, (task, channel, value) in enumerate(c.pending_writes or []):
                db.execute("INSERT INTO writes VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (who, "", at["checkpoint_id"], task, i, channel, *pack.dumps_typed(value)))
    db.commit()
    db.close()
    return folder / "checkpoints.db"


def folder_of(path):
    return {p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns, p.stat().st_size) for p in path.parent.iterdir()}


def test_it_finds_the_heavy_key_and_the_old_versions_and_leaves_no_trace(database, capsys):
    before = folder_of(database)
    assert list(before) == ["checkpoints.db"]
    assert main(["xray", str(database)]) == 0
    assert folder_of(database) == before                                    # not a byte, not a date, not a -wal or -shm file
    said = capsys.readouterr().out
    assert "ana@" not in said and "secret" not in said and "Nothing was changed" in said

    found = xray.inspect(str(database))
    db = sqlite3.connect(f"{database.as_uri()}?mode=ro&immutable=1", uri=True)
    rows = [(who, ormsgpack.unpackb(blob, ext_hook=lambda *_: None)["channel_values"]) for who, blob in db.execute("SELECT thread_id, checkpoint FROM checkpoints ORDER BY checkpoint_id")]
    db.close()
    newest = {who: values for who, values in rows}
    size = lambda states, k: sum(len(ormsgpack.packb(v[k])) for v in states if k in v)  # noqa: E731
    keys = {k["name"]: k for k in found["keys"]}
    for k in ("doc", "log", "n"):
        assert keys[k]["size"] == size([v for _, v in rows], k) and keys[k]["size"] - keys[k]["old"] == size(newest.values(), k)
    assert found["keys"][0]["name"] == "doc" and found["threads"] == 2 and found["checkpoints"] == len(rows)
    assert found["tables"][0]["old"] / found["tables"][0]["size"] > .8 and not found["moved"]


def test_a_sample_comes_close_to_the_whole(database):
    whole, some = (xray.inspect(str(database), rows=n) for n in (2000, 16))
    assert some["read"] < whole["read"] == whole["checkpoints"]
    a, b = ({k["name"]: k["size"] for k in r["keys"]} for r in (whole, some))
    assert abs(b["doc"] / a["doc"] - 1) < .35 and "estimated from about" in xray.describe(some)


def test_a_database_in_use_shows_what_was_just_written_and_is_left_alone(database):
    app = sqlite3.connect(database)
    app.execute("INSERT INTO checkpoints SELECT 'carl', checkpoint_ns, checkpoint_id, NULL, type, checkpoint, metadata FROM checkpoints LIMIT 1")
    app.commit()                                                              # still only in the -wal file
    try:
        was = [hashlib.sha256((database.parent / f).read_bytes()).hexdigest() for f in ("checkpoints.db", "checkpoints.db-wal")]
        assert xray.inspect(str(database))["threads"] == 3
        assert [hashlib.sha256((database.parent / f).read_bytes()).hexdigest() for f in ("checkpoints.db", "checkpoints.db-wal")] == was
    finally:
        app.close()


@pytest.mark.parametrize("wal", [True, False])
def test_a_write_is_refused(database, monkeypatch, wal):
    if not wal:
        db = sqlite3.connect(database)
        db.execute("PRAGMA journal_mode=DELETE")
        db.close()
    before = folder_of(database)
    monkeypatch.setattr(xray, "_sqlite", lambda db, *_: db.execute("DELETE FROM checkpoints"))
    with pytest.raises(ValueError, match="readonly|read-only"):
        xray.inspect(str(database))
    assert folder_of(database) == before


def test_it_stops_at_the_time_limit(database, capsys):
    with pytest.raises(xray.TooSlow, match="--timeout"):
        xray.inspect(str(database), timeout=1e-9)
    assert main(["xray", str(database), "--timeout", "0.000000001"]) == 2 and "stopped after" in capsys.readouterr().err
    big = ormsgpack.packb({"channel_values": {"many": list(range(120_000))}})
    with pytest.raises(sqlite3.OperationalError):                             # also inside one enormous value
        xray.weigh_blob(big, until=0)
    with pytest.raises(ValueError, match="more than 0"):
        xray.inspect(str(database), timeout=0)


def test_values_are_measured_without_being_decoded(monkeypatch):
    monkeypatch.setattr(JsonPlusSerializer, "loads_typed", lambda *_: pytest.fail("a stored value was decoded"))
    values = {"none": None, "yes": True, "small": -3, "big": 2**40, "real": 1.5, "text": "é" * 40, "long": "x" * 70_000, "bytes": b"\0" * 300, "list": list(range(40)),
              "nested": {"a": [{"b": "c" * 50}] * 20, "d": {}}, "object": ormsgpack.Ext(5, b"anything" * 9), "tiny": ormsgpack.Ext(1, b"ab")}
    blob = ormsgpack.packb({"v": 4, "id": "1", "channel_values": values, "channel_versions": {"a": 1}})
    assert xray.weigh_blob(blob) == {k: len(ormsgpack.packb(v)) for k, v in values.items()}
    assert xray.weigh_blob(ormsgpack.packb({"v": 4})) == {}
    for broken in (b"", b"\xc1", b"encrypted, perhaps", blob[:200], b"\xdf\xff\xff\xff\xff"):
        assert xray.weigh_blob(broken) is None


def test_what_it_cant_read_is_counted_not_guessed(database):
    db = sqlite3.connect(database)
    db.execute("UPDATE checkpoints SET checkpoint = x'c1c1' WHERE thread_id LIKE 'ben%'")
    db.commit()
    db.close()
    found = xray.inspect(str(database))
    assert found["unread"] == found["checkpoints"] / 2 and "aren't in a form this can read" in xray.describe(found)


def test_other_files_get_a_plain_answer(tmp_path, capsys, monkeypatch):
    (tmp_path / "notes.txt").write_text("hello")
    sqlite3.connect(tmp_path / "other.db").execute("CREATE TABLE a (b)").connection.close()
    for target, words in ((tmp_path / "none.db", "there's no file"), (tmp_path / "notes.txt", "isn't a SQLite database"), (tmp_path / "other.db", "no LangGraph checkpoints"), ("mysql://x", "SQLite files and postgresql")):
        assert main(["xray", str(target)]) == 2 and words in capsys.readouterr().err
    assert not (tmp_path / "none.db").exists()
    monkeypatch.delenv("NOT_SET", raising=False)
    assert main(["xray", "--env", "NOT_SET"]) == 2 and main(["xray"]) == 2


def test_subgraphs_are_named_without_their_random_ids():
    assert xray._named("Market Analyst:0b1c|tools:77", "messages") == "Market Analyst > tools > messages"
    assert xray._named("", "branch:to:answer") == "(LangGraph's own)" and xray._named(None, "doc") == "doc"


# --------------------------------------------------------------------------
# Postgres
# --------------------------------------------------------------------------
def test_postgres_reads_nothing_unless_the_transaction_is_read_only(monkeypatch):
    pytest.importorskip("psycopg")
    import psycopg

    ran = []

    class Fake:
        info = types.SimpleNamespace(dbname="app")
        read_only = False

        def execute(self, query, *_):
            ran.append((self.read_only, str(query)))
            return types.SimpleNamespace(fetchone=lambda: ("off",))

        rollback = close = lambda self: ran.append("ended")

    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: Fake())
    with pytest.raises(ValueError, match="didn't accept a read-only"):
        xray.inspect("postgresql://u:p@h/app")
    assert all(r[0] for r in ran if r != "ended") and ran[-2:] == ["ended", "ended"] and len(ran) == 4


def test_errors_never_show_the_password(monkeypatch):
    pytest.importorskip("psycopg")
    import psycopg

    def refuse(url, **_):
        raise psycopg.OperationalError(f"no: {url} (password p@ss)")

    monkeypatch.setattr(psycopg, "connect", refuse)
    with pytest.raises(ValueError) as err:
        xray.inspect("postgresql://u:p%40ss@h/app")
    assert "p%40ss" not in str(err.value) and "p@ss" not in str(err.value)


def test_postgres_without_its_driver_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(ValueError, match=r"stateweight\[postgres\]"):
        xray.inspect("postgresql://h/app")


@pytest.mark.skipif(not os.environ.get("STATEWEIGHT_TEST_POSTGRES"), reason="needs STATEWEIGHT_TEST_POSTGRES, the address of a database it may fill")
def test_a_real_postgres():
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver

    url = os.environ["STATEWEIGHT_TEST_POSTGRES"]
    names = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
    with psycopg.connect(url, autocommit=True) as db:
        assert not db.execute("SELECT to_regclass('checkpoints')").fetchone()[0], "use an empty database"
        try:
            with PostgresSaver.from_conn_string(url) as saver:
                saver.setup()
                play(graph(saver))
            held = lambda: [db.execute(f"SELECT count(*), md5(string_agg(x::text, '' ORDER BY x::text)) FROM {t} x").fetchone() for t in names]  # noqa: E731
            before, found = held(), xray.inspect(url)
            assert held() == before
            keys = {k["name"]: k for k in found["keys"]}
            assert found["keys"][0]["name"] == "doc" and keys["doc"]["old"] / keys["doc"]["size"] > .8     # kept in the checkpoint's own row
            assert keys["log"]["versions"] == db.execute("SELECT count(*) FROM checkpoint_blobs WHERE channel = 'log'").fetchone()[0]
            assert found["threads"] == 2 and "ana@" not in xray.describe(found)
            with psycopg.connect(url) as other:
                other.execute("LOCK TABLE checkpoint_blobs IN ACCESS EXCLUSIVE MODE")
                with pytest.raises(ValueError):
                    xray.inspect(url, timeout=1)
        finally:
            db.execute("DROP TABLE IF EXISTS checkpoints, checkpoint_blobs, checkpoint_writes, checkpoint_migrations")
