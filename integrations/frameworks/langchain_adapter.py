"""Adaptador: use o RAG Zero como retriever do LangChain.

Instalação:
    pip install langchain-core

Uso:
    from rag_zero import db
    from integrations.frameworks.langchain_adapter import (
        RagZeroLangChainRetriever,
    )

    conn = db.connect()
    db.init_db(conn)
    retriever = RagZeroLangChainRetriever(conn=conn, mode="bm25", k=10)
    docs = retriever.invoke("merenda escolar em Recife")
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr

from rag_zero import retrieval

from ._connections import ThreadAwareConnection


class RagZeroLangChainRetriever(BaseRetriever):
    """Retriever LangChain com citação PNCP preservada nos metadados."""

    mode: str = "bm25"
    k: int = 10
    _connections: object = PrivateAttr()
    _embedder: object | None = PrivateAttr(default=None)

    def __init__(self, conn, *, mode: str = "bm25", k: int = 10, embedder=None) -> None:
        super().__init__(mode=mode, k=k)
        self._connections = ThreadAwareConnection(conn)
        self._embedder = embedder

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        with self._connections.connection() as conn:
            hits = retrieval.search(
                conn,
                query,
                mode=self.mode,
                k=self.k,
                embedder=self._embedder,
            )
        return [
            Document(
                page_content=hit.conteudo,
                metadata={
                    "numero_controle_pncp": hit.numero_controle_pncp,
                    "uf": hit.uf,
                    "municipio": hit.municipio,
                    "orgao": hit.orgao,
                    "valor": hit.valor,
                    "link": hit.link,
                },
            )
            for hit in hits
        ]
