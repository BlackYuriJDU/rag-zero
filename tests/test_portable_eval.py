"""Avaliação portátil e formato neutro do golden set."""

from __future__ import annotations

import pytest

from integrations.eval_harnesses.convert import lm_eval, openai_evals
from rag_zero.evals.golden import GoldenItem
from rag_zero.evals.portable import (
    evaluate_retriever,
    from_neutral,
    load_jsonl,
    save_jsonl,
    to_neutral,
)


class FakeRetriever:
    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self._mapping = mapping

    def retrieve(self, query: str, k: int) -> list[str]:
        return self._mapping.get(query, [])[:k]


def _items() -> list[GoldenItem]:
    return [
        GoldenItem(
            id="r1",
            tipo="retrieval",
            pergunta="merenda",
            resposta_esperada="A",
            fontes_esperadas=[{"numero_controle_pncp": "A"}],
            subtipo="verbatim",
        ),
        GoldenItem(
            id="r2",
            tipo="retrieval",
            pergunta="transporte",
            resposta_esperada="B",
            fontes_esperadas=[{"numero_controle_pncp": "B"}],
            subtipo="verbatim",
        ),
        GoldenItem(
            id="s1",
            tipo="estrutural",
            pergunta="consulta por identificador",
            resposta_esperada="C",
            fontes_esperadas=[{"numero_controle_pncp": "C"}],
            subtipo="lookup",
        ),
        GoldenItem(
            id="u1",
            tipo="sem_resposta",
            pergunta="submarino",
            resposta_esperada=None,
            fontes_esperadas=[],
            subtipo="unanswerable",
        ),
    ]


def test_evaluate_retriever_metrics() -> None:
    report = evaluate_retriever(
        FakeRetriever({"merenda": ["A"], "transporte": ["B"]}),
        _items(),
        k=2,
    )
    assert report.counts["items"] == 4
    assert report.counts["retrieval_items"] == 2
    assert report.counts["structural_items"] == 1
    assert report.counts["unanswerable_items"] == 1
    assert report.metrics["recall@2"] == 1.0
    assert report.metrics["mrr@2"] == 1.0
    assert report.metrics["structural_recall@2"] == 0.0
    assert report.metrics["structural_mrr@2"] == 0.0
    assert report.metrics["refusal_accuracy"] == 1.0
    assert report.by_slice["verbatim"]["n"] == 2


def test_neutral_jsonl_roundtrip(tmp_path) -> None:
    path = save_jsonl(_items(), tmp_path / "golden.jsonl")
    loaded = load_jsonl(path)
    assert [item.id for item in loaded] == ["r1", "r2", "s1", "u1"]
    assert loaded[0].fontes_esperadas[0]["numero_controle_pncp"] == "A"
    assert to_neutral(loaded[0])["query"] == "merenda"
    assert from_neutral(to_neutral(loaded[1])).pergunta == "transporte"
    assert loaded[2].tipo == "estrutural"


def test_answer_only_converters_reject_unanswerable_items() -> None:
    item = {
        "query": "pergunta sem resposta",
        "type": "sem_resposta",
        "answer": None,
        "relevant_ids": [],
    }
    with pytest.raises(ValueError, match="refusal-aware"):
        openai_evals(item)
    with pytest.raises(ValueError, match="refusal-aware"):
        lm_eval(item)


def test_slice_named_like_a_summary_key_keeps_the_total() -> None:
    items = [
        GoldenItem(
            id="a",
            tipo="retrieval",
            pergunta="merenda",
            resposta_esperada="A",
            fontes_esperadas=[{"numero_controle_pncp": "A"}],
            subtipo="items",
        ),
        GoldenItem(
            id="b",
            tipo="retrieval",
            pergunta="transporte",
            resposta_esperada="B",
            fontes_esperadas=[{"numero_controle_pncp": "B"}],
            subtipo="verbatim",
        ),
    ]
    report = evaluate_retriever(FakeRetriever({"merenda": ["A"], "transporte": ["B"]}), items, k=2)
    assert report.counts["items"] == 2
    assert report.by_slice["items"]["n"] == 1
    assert report.by_slice["verbatim"]["n"] == 1
