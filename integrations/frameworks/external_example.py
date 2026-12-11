"""Retriever externo de exemplo para ``rag-zero evals run-external``.

Não é um framework: mostra o contrato mínimo
``retrieve(query, k) -> list[numero_controle_pncp]`` usando o BM25 nativo.
"""

from __future__ import annotations

from rag_zero import db, retrieval


class RagZeroBm25Retriever:
    def __init__(self, db_path: str | None = None) -> None:
        self._db_path = db_path
        self._conn = None

    def retrieve(self, query: str, k: int) -> list[str]:
        if self._conn is None:
            self._conn = db.connect(self._db_path)
            db.init_db(self._conn)
        return [
            hit.numero_controle_pncp
            for hit in retrieval.search(self._conn, query, mode="bm25", k=k)
        ]


retriever = RagZeroBm25Retriever()
