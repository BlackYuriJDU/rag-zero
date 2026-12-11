"""Camada de ferramentas do RAG Zero, independente do SDK MCP.

Manter as funções aqui (sem importar ``mcp``) permite testá-las no CI sem o
extra opcional e reutilizá-las em uma API HTTP ou em um harness de agente.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from threading import Lock

from rag_zero import db, retrieval
from rag_zero.answer import answer_question
from rag_zero.config import settings
from rag_zero.embeddings import Embedder

# Teto de candidatos por chamada: um cliente MCP escolhe ``k``, e sem teto
# uma única chamada poderia varrer o corpus inteiro.
MAX_K = 50

_DENSE_EMBEDDER: Embedder | None = None
_DENSE_EMBEDDER_LOCK = Lock()
_CONTRATACAO_PUBLIC_FIELDS = (
    "numero_controle_pncp",
    "ano_compra",
    "sequencial_compra",
    "numero_compra",
    "processo",
    "objeto_compra",
    "informacao_complementar",
    "valor_total_estimado",
    "valor_total_homologado",
    "modalidade_id",
    "modalidade_nome",
    "modo_disputa_nome",
    "situacao_compra_nome",
    "srp",
    "uf",
    "municipio",
    "orgao_cnpj",
    "orgao_razao_social",
    "unidade_nome",
    "data_publicacao",
    "data_abertura_proposta",
    "data_encerramento_proposta",
    "link_sistema_origem",
)


def _open(db_path: str | None) -> sqlite3.Connection:
    """Abre um corpus existente só para leitura.

    As ferramentas nunca criam o arquivo, o schema nem mudam o modo de journal:
    preparar o corpus é tarefa do operador (``rag-zero ingest``).
    """
    path = Path(db_path) if db_path else settings.db_file
    if not path.is_file():
        raise ValueError(f"corpus não encontrado em {path}; rode `rag-zero ingest` antes")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _check_k(k: int) -> None:
    if k > MAX_K:
        raise ValueError(f"k deve ser <= {MAX_K}: {k}")


def _embedder(mode: str) -> Embedder | None:
    if mode not in {"dense", "hybrid"}:
        return None
    from rag_zero.embeddings import DenseUnavailableError, FastEmbedder

    global _DENSE_EMBEDDER
    with _DENSE_EMBEDDER_LOCK:
        if _DENSE_EMBEDDER is None:
            try:
                _DENSE_EMBEDDER = FastEmbedder()
            except DenseUnavailableError as exc:
                raise ValueError(str(exc)) from exc
        return _DENSE_EMBEDDER


def status_corpus(db_path: str | None = None) -> dict[str, object]:
    """Tamanho, janela temporal, UFs e modalidades do corpus indexado."""
    conn = _open(db_path)
    try:
        return {"schema_version": "1", **db.corpus_info(conn)}
    finally:
        conn.close()


def buscar(
    query: str,
    *,
    k: int = 10,
    mode: str = "bm25",
    db_path: str | None = None,
) -> dict[str, object]:
    """Busca contratações; retorna IDs, objetos, valores e links."""
    _check_k(k)
    conn = _open(db_path)
    try:
        hits = retrieval.search(conn, query, mode=mode, k=k, embedder=_embedder(mode))
        return {
            "schema_version": "1",
            "query": query,
            "mode": mode,
            "count": len(hits),
            "hits": [hit.to_dict(rank=rank) for rank, hit in enumerate(hits, start=1)],
            "corpus": db.corpus_info(conn),
        }
    finally:
        conn.close()


def responder(
    pergunta: str,
    *,
    k: int = 8,
    mode: str = "bm25",
    db_path: str | None = None,
) -> dict[str, object]:
    """Responde com citações verificáveis ou recusa explícita."""
    _check_k(k)
    conn = _open(db_path)
    try:
        answer = answer_question(conn, pergunta, mode=mode, k=k, embedder=_embedder(mode))
        payload = answer.to_dict(mode=mode)
        payload["corpus"] = db.corpus_info(conn)
        return payload
    finally:
        conn.close()


def obter_contratacao(
    numero_controle_pncp: str, db_path: str | None = None
) -> dict[str, object] | None:
    """Ficha estruturada de uma contratação pelo ID PNCP."""
    conn = _open(db_path)
    try:
        row = db.get_contratacao(conn, numero_controle_pncp)
        if row is None:
            return None
        return {
            "schema_version": "1",
            **{field: row[field] for field in _CONTRATACAO_PUBLIC_FIELDS},
        }
    finally:
        conn.close()
