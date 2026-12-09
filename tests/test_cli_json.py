"""Contrato JSON da CLI — consumido por agentes e adaptadores."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from rag_zero import db
from rag_zero.cli import app
from tests.conftest import insert, make_item

NUMERO = "12345678000196-1-000123/2026"


def _seed(tmp_path) -> Path:
    path = tmp_path / "corpus.db"
    conn = db.connect(path)
    db.init_db(conn)
    insert(conn, make_item())
    conn.commit()
    conn.close()
    return path


def test_ask_json_has_stable_contract(tmp_path) -> None:
    path = _seed(tmp_path)
    result = CliRunner().invoke(
        app,
        ["ask", "merenda escolar", "--db-path", str(path), "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["schema_version"] == "1"
    assert payload["refused"] is False
    assert payload["mode"] == "bm25"
    assert payload["citations"][0]["numero_controle_pncp"] == NUMERO
    assert payload["hits"][0]["rank"] == 1
    assert payload["corpus"]["contratacoes"] == 1


def test_search_json_lists_hits(tmp_path) -> None:
    path = _seed(tmp_path)
    result = CliRunner().invoke(app, ["search", "merenda", "--db-path", str(path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["count"] >= 1
    assert payload["hits"][0]["numero_controle_pncp"] == NUMERO
    assert payload["hits"][0]["rank"] == 1


def test_status_json_reports_corpus(tmp_path) -> None:
    path = _seed(tmp_path)
    result = CliRunner().invoke(app, ["status", "--db-path", str(path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["contratacoes"] == 1
    assert payload["chunks"] == 1



def test_ask_json_lookup_does_not_claim_retrieval_mode(tmp_path) -> None:
    path = _seed(tmp_path)
    result = CliRunner().invoke(
        app,
        ["ask", NUMERO, "--db-path", str(path), "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["refused"] is False
    assert payload["mode"] is None
    assert payload["hits"] == []
