"""Ferramentas MCP sem depender do SDK (testáveis no CI principal)."""

from __future__ import annotations

from rag_zero import db, embeddings, mcp_tools
from tests.conftest import insert, make_item

NUMERO = "12345678000196-1-000123/2026"


def _seed(tmp_path) -> str:
    path = tmp_path / "corpus.db"
    conn = db.connect(path)
    db.init_db(conn)
    insert(conn, make_item())
    conn.commit()
    conn.close()
    return str(path)


def test_status_corpus(tmp_path) -> None:
    db_path = _seed(tmp_path)
    payload = mcp_tools.status_corpus(db_path)
    assert payload["contratacoes"] == 1
    assert payload["ufs"] == ["PE"]


def test_buscar_returns_contract_json(tmp_path) -> None:
    db_path = _seed(tmp_path)
    payload = mcp_tools.buscar("merenda escolar", db_path=db_path)
    assert payload["count"] == 1
    assert payload["hits"][0]["numero_controle_pncp"] == NUMERO
    assert payload["hits"][0]["rank"] == 1
    assert isinstance(payload["hits"][0]["ranks"], dict)


def test_responder_matches_cli_contract(tmp_path) -> None:
    db_path = _seed(tmp_path)
    payload = mcp_tools.responder("merenda escolar", db_path=db_path)
    assert payload["schema_version"] == "1"
    assert payload["refused"] is False
    assert payload["citations"][0]["numero_controle_pncp"] == NUMERO
    assert payload["mode"] == "bm25"
    assert payload["hits"][0]["rank"] == 1


def test_obter_contratacao(tmp_path) -> None:
    db_path = _seed(tmp_path)
    payload = mcp_tools.obter_contratacao(NUMERO, db_path)
    assert payload is not None
    assert payload["schema_version"] == "1"
    assert payload["numero_controle_pncp"] == NUMERO
    assert "raw" not in payload
    assert "fingerprint" not in payload
    assert "coletado_em" not in payload
    assert mcp_tools.obter_contratacao("00000000000000-1-000000/2031", db_path) is None


def test_responder_lookup_does_not_claim_retrieval_mode(tmp_path) -> None:
    db_path = _seed(tmp_path)
    payload = mcp_tools.responder(NUMERO, db_path=db_path)
    assert payload["refused"] is False
    assert payload["mode"] is None
    assert payload["hits"] == []


def test_dense_embedder_is_reused_between_tool_calls(monkeypatch) -> None:
    constructions = 0

    class FakeEmbedder:
        def __init__(self) -> None:
            nonlocal constructions
            constructions += 1

    monkeypatch.setattr(embeddings, "FastEmbedder", FakeEmbedder)
    monkeypatch.setattr(mcp_tools, "_DENSE_EMBEDDER", None)

    first = mcp_tools._embedder("dense")
    second = mcp_tools._embedder("hybrid")

    assert first is second
    assert constructions == 1
    assert mcp_tools._embedder("bm25") is None


def test_tools_refuse_a_missing_corpus_without_creating_it(tmp_path) -> None:
    import pytest

    missing = tmp_path / "missing.db"
    with pytest.raises(ValueError, match="corpus não encontrado"):
        mcp_tools.status_corpus(str(missing))
    assert not missing.exists()


def test_tools_open_the_corpus_read_only(tmp_path) -> None:
    import sqlite3

    import pytest

    db_path = _seed(tmp_path)
    conn = mcp_tools._open(db_path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM contratacoes")
    finally:
        conn.close()


def test_tools_cap_candidate_depth(tmp_path) -> None:
    import pytest

    db_path = _seed(tmp_path)
    with pytest.raises(ValueError, match="k deve ser <="):
        mcp_tools.buscar("merenda escolar", k=mcp_tools.MAX_K + 1, db_path=db_path)
    with pytest.raises(ValueError, match="k deve ser <="):
        mcp_tools.responder("merenda escolar", k=mcp_tools.MAX_K + 1, db_path=db_path)
