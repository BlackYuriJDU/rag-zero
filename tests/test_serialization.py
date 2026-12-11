"""Contrato JSON de Answer/SearchHit (schema 1)."""

from __future__ import annotations

from rag_zero.answer import Answer, Citation
from rag_zero.retrieval import SearchHit


def _hit() -> SearchHit:
    return SearchHit(
        chunk_id=7,
        numero_controle_pncp="12345678000196-1-000123/2026",
        seq=0,
        secao="ficha",
        conteudo="Objeto: merenda escolar",
        uf="PE",
        municipio="Recife",
        orgao="Prefeitura Municipal do Recife",
        objeto="Merenda escolar",
        valor=120000.50,
        encerramento="2026-11-10T09:00:00",
        modalidade="Pregão - Eletrônico",
        link="https://example.test/compras/1",
        score=12.5,
        bm25=12.5,
        dense=None,
        ranks={"bm25": 1},
    )


def test_answer_to_dict_contract() -> None:
    answer = Answer(
        text="ok",
        citations=[
            Citation(
                numero_controle_pncp="12345678000196-1-000123/2026",
                link="https://example.test/compras/1",
            )
        ],
        confidence=0.9,
        latency_ms=12.3456,
        hits=[_hit()],
        retrieval_used=True,
    )
    payload = answer.to_dict(mode="bm25")
    assert payload["schema_version"] == "1"
    assert payload["mode"] == "bm25"
    assert payload["refused"] is False
    assert payload["latency_ms"] == 12.346
    assert payload["citations"][0]["secao"] == "ficha"
    assert payload["hits"][0]["rank"] == 1
    assert payload["hits"][0]["ranks"] == {"bm25": 1}
    assert payload["hits"][0]["valor"] == 120000.50


def test_refusal_keeps_reason_and_empty_citations() -> None:
    answer = Answer(text="sem evidência", refused=True, reason="evidencia_insuficiente")
    payload = answer.to_dict()
    assert payload["refused"] is True
    assert payload["reason"] == "evidencia_insuficiente"
    assert payload["citations"] == []
    assert payload["mode"] is None
