"""Ferramentas MCP sem depender do SDK (testáveis no CI principal)."""

from __future__ import annotations

from rag_zero import db, mcp_tools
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


def test_responder_matches_cli_contract(tmp_path) -> None:
    db_path = _seed(tmp_path)
    payload = mcp_tools.responder("merenda escolar", db_path=db_path)
    assert payload["schema_version"] == "1"
    assert payload["refused"] is False
    assert payload["citations"][0]["numero_controle_pncp"] == NUMERO


def test_obter_contratacao(tmp_path) -> None:
    db_path = _seed(tmp_path)
    payload = mcp_tools.obter_contratacao(NUMERO, db_path)
    assert payload is not None
    assert payload["numero_controle_pncp"] == NUMERO
    assert mcp_tools.obter_contratacao("00000000000000-1-000000/2031", db_path) is None
