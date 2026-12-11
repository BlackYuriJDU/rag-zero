"""Thread-aware access to the SQLite database used by framework adapters."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from threading import get_ident

from rag_zero import db


class ThreadAwareConnection:
    """Reuse the supplied connection on its owner thread.

    Frameworks such as Haystack AsyncPipeline and LangChain inherited async
    retrieval may execute synchronous retrievers in worker threads. SQLite
    connections cannot cross that boundary, so file-backed databases get a
    short-lived connection per worker call. In-memory databases remain usable
    synchronously and fail explicitly when dispatched to another thread.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._owner_thread = get_ident()
        main = next(
            (row for row in connection.execute("PRAGMA database_list") if row[1] == "main"),
            None,
        )
        self._database_path = str(main[2]) if main is not None else ""

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        if get_ident() == self._owner_thread:
            yield self._connection
            return

        if not self._database_path:
            raise RuntimeError(
                "Async retrieval requires a file-backed SQLite database; "
                "an in-memory connection can only be used on its owner thread."
            )

        worker_connection = db.connect(self._database_path)
        try:
            yield worker_connection
        finally:
            worker_connection.close()
