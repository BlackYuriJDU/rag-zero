"""Tests for SQLite connection ownership in framework adapters."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from integrations.frameworks._connections import ThreadAwareConnection
from rag_zero import db
from tests.conftest import insert, make_item


def test_file_backed_database_gets_a_worker_owned_connection(tmp_path) -> None:
    path = tmp_path / "corpus.db"
    owner = db.connect(path)
    db.init_db(owner)
    insert(owner, make_item())
    owner.commit()
    adapter = ThreadAwareConnection(owner)

    with adapter.connection() as same_thread:
        assert same_thread is owner

    def read_from_worker() -> tuple[bool, int]:
        with adapter.connection() as worker:
            return worker is owner, db.count_contratacoes(worker)

    with ThreadPoolExecutor(max_workers=1) as executor:
        is_owner_connection, count = executor.submit(read_from_worker).result()

    assert is_owner_connection is False
    assert count == 1
    assert db.count_contratacoes(owner) == 1
    owner.close()


def test_in_memory_database_rejects_worker_thread_use() -> None:
    owner = db.connect(":memory:")
    db.init_db(owner)
    adapter = ThreadAwareConnection(owner)

    with adapter.connection() as same_thread:
        assert same_thread is owner

    def read_from_worker() -> None:
        with adapter.connection():
            pass

    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(RuntimeError, match="file-backed SQLite database"):
            executor.submit(read_from_worker).result()

    owner.close()
