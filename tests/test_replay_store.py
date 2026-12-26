"""Single-host replay reservations, real SQLite files and no network."""
from concurrent.futures import ThreadPoolExecutor
import os
import sqlite3
from contextlib import closing
from threading import Barrier

import pytest

from szl_inference_gateway.payment_context_shadow import MAX_LIFETIME_SECONDS
from szl_inference_gateway.replay_store import SQLiteReplayCache, initialize

pytestmark = pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX file permissions")


@pytest.fixture
def clock(monkeypatch):
    seconds = [123]
    monkeypatch.setattr(SQLiteReplayCache, "_wall_seconds", staticmethod(lambda: seconds[0]))
    return seconds


@pytest.fixture
def ledger(tmp_path, clock):
    tmp_path.chmod(0o700)
    path = tmp_path / "test ledger.sqlite"
    initialize(path)
    return path


def test_restart_and_expiry(ledger, clock):
    clock[0] = 100
    token = "synthetic-paid-event"
    SQLiteReplayCache(str(ledger)).consume(token, now_unix=100)
    clock[0] = 100 + MAX_LIFETIME_SECONDS - 1
    restarted = SQLiteReplayCache(str(ledger))
    with pytest.raises(ValueError, match="PAYMENT_CONTEXT_REPLAY"):
        restarted.consume(token, now_unix=100 + MAX_LIFETIME_SECONDS - 1)
    assert token.encode() not in ledger.read_bytes()
    with closing(sqlite3.connect(ledger)) as db:
        assert db.execute("SELECT length(digest) FROM reservations").fetchall() == [(32,)]
    clock[0] += 1
    restarted.consume("different", now_unix=100 + MAX_LIFETIME_SECONDS)
    clock[0] -= 1
    with pytest.raises(ValueError, match="CLOCK_UNAVAILABLE"):
        restarted.consume(token, now_unix=100)


def test_exactly_one_of_eight_independent_connections(ledger):
    barrier = Barrier(8)
    workers = [SQLiteReplayCache(str(ledger)) for _ in range(8)]

    def race(worker):
        barrier.wait(timeout=10)
        try:
            worker.consume("same", now_unix=123)
        except ValueError as exc:
            return str(exc)
        return "winner"

    with ThreadPoolExecutor(8) as pool:
        outcomes = list(pool.map(race, workers))
    assert outcomes.count("winner") == 1
    assert outcomes.count("PAYMENT_CONTEXT_REPLAY") == 7


def test_no_eviction_when_full(ledger, clock):
    clock[0] = 1
    store = SQLiteReplayCache(str(ledger), max_entries=1)
    store.consume("first", now_unix=1)
    clock[0] = 3
    with pytest.raises(ValueError, match="CACHE_FULL"):
        store.consume("second", now_unix=2)
    with pytest.raises(ValueError, match="PAYMENT_CONTEXT_REPLAY"):
        store.consume("first", now_unix=3)
    clock[0] = 1 + MAX_LIFETIME_SECONDS
    store.consume("second", now_unix=1 + MAX_LIFETIME_SECONDS)


def test_missing_or_replaced_database_never_resets(ledger):
    store = SQLiteReplayCache(str(ledger))
    moved = ledger.with_suffix(".previous")
    ledger.rename(moved)
    with pytest.raises(FileNotFoundError):
        store.consume("x", now_unix=5)
    assert not ledger.exists()
    initialize(ledger)
    with pytest.raises(ValueError, match="UNAVAILABLE"):
        store.consume("x", now_unix=6)
    with pytest.raises(FileExistsError):
        initialize(ledger)


def test_unsafe_permissions_and_uninitialized_file(ledger):
    empty = ledger.with_suffix(".empty")
    empty.touch(mode=0o600)
    with pytest.raises(ValueError, match="NOT_INITIALIZED"):
        SQLiteReplayCache(str(empty))
    link = ledger.with_suffix(".link")
    link.symlink_to(ledger)
    with pytest.raises(ValueError, match="PATH_INVALID"):
        SQLiteReplayCache(str(link))
    ledger.chmod(0o644)
    with pytest.raises(ValueError, match="FILE_NOT_PRIVATE"):
        SQLiteReplayCache(str(ledger))


def test_lock_timeout_does_not_consume(ledger):
    store = SQLiteReplayCache(str(ledger))
    with closing(sqlite3.connect(ledger)) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError):
            store.consume("retry", now_unix=4)
    store.consume("retry", now_unix=5)


def test_request_order_need_not_match_database_order(ledger, clock):
    early = SQLiteReplayCache(str(ledger))
    later = SQLiteReplayCache(str(ledger))
    later.consume("later", now_unix=123)
    clock[0] = 124
    seen = []
    early.consume("earlier", now_unix=122, revalidate=seen.append)
    assert seen == [124]
    with pytest.raises(ValueError, match="PAYMENT_CONTEXT_REPLAY"):
        later.consume("earlier", now_unix=124)
    with closing(sqlite3.connect(ledger)) as db:
        assert db.execute("SELECT last_seen FROM clock").fetchone() == (124,)
