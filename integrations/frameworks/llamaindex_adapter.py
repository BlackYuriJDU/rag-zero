"""Adaptador: use o RAG Zero como retriever do LlamaIndex.

Instalação:
    pip install llama-index-core

Uso:
    from rag_zero import db
    from integrations.frameworks.llamaindex_adapter import (
        RagZeroLlamaIndexRetriever,
    )

    conn = db.connect()
    db.init_db(conn)
    retriever = RagZeroLlamaIndexRetriever(conn=conn, mode="bm25", k=10)
    nodes = retriever.retrieve("merenda escolar em Recife")
"""

from __future__ import annotations

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from rag_zero import retrieval


class RagZeroLlamaIndexRetriever(BaseRetriever):
    """Traduz ``SearchHit`` para ``NodeWithScore`` sem perder citação."""

    def __init__(self, conn, *, mode: str = "bm25", k: int = 10, embedder=None) -> None:
        # LlamaIndex usa Pydantic; atributos privados são definidos antes do init.
        self._conn = conn
        self._mode = mode
        self._k = k
        self._embedder = embedder
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        hits = retrieval.search(
            self._conn,
            query_bundle.query_str,
            mode=self._mode,
            k=self._k,
            embedder=self._embedder,
        )
        return [
            NodeWithScore(
                node=TextNode(
                    text=hit.conteudo,
                    id_=hit.numero_controle_pncp,
                    metadata={
                        "numero_controle_pncp": hit.numero_controle_pncp,
                        "uf": hit.uf,
                        "municipio": hit.municipio,
                        "orgao": hit.orgao,
                        "link": hit.link,
                    },
                ),
                score=hit.score,
            )
            for hit in hits
        ]
