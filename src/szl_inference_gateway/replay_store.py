"""Optional single-host SQLite ledger for already verified payment contexts."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from .payment_context_shadow import MAX_LIFETIME_SECONDS


class SQLiteReplayCache:
    """Serialize reservations across workers with no per-process fallback."""

    def __init__(self, path: str, *, max_entries: int = 10_000) -> None:
        if type(max_entries) is not int or not 1 <= max_entries <= 100_000:
            raise ValueError("REPLAY_CACHE_SIZE_INVALID")
        self._max_entries = max_entries
        target = Path(path)
        if (not target.is_absolute() or target.resolve() != target
                or not target.parent.is_dir() or not hasattr(os, "getuid")):
            raise ValueError("REPLAY_STORE_PATH_INVALID")
        parent = target.parent.stat()
        if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
            raise ValueError("REPLAY_STORE_DIRECTORY_NOT_PRIVATE")
        meta = target.lstat()
        if (not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid()
                or meta.st_mode & 0o077 or meta.st_nlink != 1):
            raise ValueError("REPLAY_STORE_FILE_NOT_PRIVATE")
        self._path = target
        self._identity = (meta.st_dev, meta.st_ino)
        self._uri = target.as_uri() + "?mode=rw"
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone() != (1,):
                raise ValueError("REPLAY_STORE_NOT_INITIALIZED")
            db.execute("SELECT digest, expires FROM reservations LIMIT 0")
            self._clock(db)
            db.commit()

    def _connect(self) -> sqlite3.Connection:
        info = self._path.lstat()
        if ((info.st_dev, info.st_ino) != self._identity or info.st_nlink != 1
                or info.st_mode & 0o077 or not stat.S_ISREG(info.st_mode)):
            raise ValueError("REPLAY_STORE_UNAVAILABLE")
        db = sqlite3.connect(self._uri, timeout=0.5, isolation_level=None, uri=True)
        try:
            db.execute("PRAGMA synchronous=FULL")
            return db
        except Exception:
            db.close()
            raise

    @staticmethod
    def _clock(db: sqlite3.Connection) -> int:
        row = db.execute("SELECT last_seen FROM clock WHERE id=1").fetchone()
        if not row or type(row[0]) is not int or row[0] < 0:
            raise ValueError("REPLAY_STORE_UNAVAILABLE")
        return row[0]

    @staticmethod
    def _wall_seconds() -> int:
        return int(time.time())

    def consume(
        self, token: str, *, now_unix: int,
        revalidate: Callable[[int], None] | None = None,
    ) -> None:
        if type(now_unix) is not int or not 0 < now_unix < 2**53:
            raise ValueError("CLOCK_UNAVAILABLE")
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        with closing(self._connect()) as db:
            # A failed check, write or commit never returns an authorization.
            # Closing a connection rolls back an uncommitted transaction.
            db.execute("BEGIN IMMEDIATE")
            # Request order can differ from reservation order. Only compare
            # serialized observations to the durable wall-clock high water.
            request_time = now_unix
            now_unix = self._wall_seconds()
            if (type(now_unix) is not int or now_unix >= 2**53
                    or now_unix < request_time or now_unix < self._clock(db)):
                raise ValueError("CLOCK_UNAVAILABLE")
            if now_unix != request_time and revalidate is not None:
                revalidate(now_unix)
            db.execute("DELETE FROM reservations WHERE expires <= ?", (now_unix,))
            if db.execute("SELECT 1 FROM reservations WHERE digest=?", (digest,)).fetchone():
                raise ValueError("PAYMENT_CONTEXT_REPLAY")
            if db.execute("SELECT count(*) FROM reservations").fetchone()[0] >= self._max_entries:
                raise ValueError("PAYMENT_CONTEXT_REPLAY_CACHE_FULL")
            db.execute("INSERT INTO reservations (digest, expires) VALUES (?, ?)",
                       (digest, now_unix + MAX_LIFETIME_SECONDS))
            db.execute("UPDATE clock SET last_seen=? WHERE id=1", (now_unix,))
            db.commit()


def initialize(path: Path) -> None:
    """Create a private, new ledger only during explicit operator provisioning."""
    if not path.is_absolute() or path.resolve() != path or not hasattr(os, "getuid"):
        raise ValueError("REPLAY_STORE_PATH_INVALID")
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("REPLAY_STORE_DIRECTORY_NOT_PRIVATE")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db:
        db.executescript("""
            PRAGMA synchronous=FULL;
            BEGIN IMMEDIATE;
            CREATE TABLE reservations (digest BLOB PRIMARY KEY NOT NULL,
                                       expires INTEGER NOT NULL) WITHOUT ROWID;
            CREATE INDEX by_expiry ON reservations(expires);
            CREATE TABLE clock (id INTEGER PRIMARY KEY CHECK(id=1), last_seen INTEGER NOT NULL);
            INSERT INTO clock VALUES (1, 0);
            PRAGMA user_version=1;
            COMMIT;
        """)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Initialize a new private replay store once.")
    parser.add_argument("--initialize", required=True, type=Path)
    initialize(parser.parse_args().initialize)
