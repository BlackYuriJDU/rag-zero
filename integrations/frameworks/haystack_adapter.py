"""Adaptador: use o RAG Zero como retriever do Haystack 2.x.

Instalação:
    pip install haystack-ai

Uso:
    from rag_zero import db
    from integrations.frameworks.haystack_adapter import (
        RagZeroHaystackRetriever,
    )

    conn = db.connect()
    db.init_db(conn)
    retriever = RagZeroHaystackRetriever(conn=conn, mode="bm25", top_k=10)
    result = retriever.run(query="merenda escolar em Recife")
"""

from __future__ import annotations

from haystack import Document, component

from rag_zero import retrieval

from ._connections import ThreadAwareConnection


@component
class RagZeroHaystackRetriever:
    """Componente Haystack que devolve ``Document`` com metadados de citação."""

    def __init__(self, conn, *, mode: str = "bm25", top_k: int = 10, embedder=None) -> None:
        self._connections = ThreadAwareConnection(conn)
        self._mode = mode
        self._top_k = top_k
        self._embedder = embedder

    @component.output_types(documents=list[Document])
    def run(self, query: str, top_k: int | None = None) -> dict[str, list[Document]]:
        k = top_k if top_k is not None else self._top_k
        with self._connections.connection() as conn:
            hits = retrieval.search(
                conn,
                query,
                mode=self._mode,
                k=k,
                embedder=self._embedder,
            )
        return {
            "documents": [
                Document(
                    id=hit.numero_controle_pncp,
                    content=hit.conteudo,
                    meta={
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
        }
