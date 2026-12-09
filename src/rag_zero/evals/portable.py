"""Avaliação portátil de retrievers externos contra o golden set do RAG Zero.

O runner nativo (`evals/runner.py`) mede o pipeline completo (resposta + recusa).
Este módulo mede **só retrieval**, com qualquer objeto que implemente
``retrieve(query, k) -> list[ids]``. É a ponte para LlamaIndex, Haystack,
LangChain, Inspect, OpenAI Evals, lm-evaluation-harness etc., sem acoplar o
projeto a nenhum deles.
"""

from __future__ import annotations

import importlib
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rag_zero.evals.golden import GoldenItem
from rag_zero.evals.metrics import mean, recall_at_k, reciprocal_rank


class Retriever(Protocol):
    """Interface mínima que qualquer framework consegue cumprir."""

    def retrieve(self, query: str, k: int) -> Sequence[str]: ...


@dataclass
class PortableReport:
    k: int
    counts: dict[str, int]
    metrics: dict[str, float | None]
    by_slice: dict[str, dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "1",
            "k": self.k,
            "counts": self.counts,
            "metrics": self.metrics,
            "by_slice": self.by_slice,
        }


def evaluate_retriever(
    retriever: Retriever, items: list[GoldenItem], *, k: int = 10
) -> PortableReport:
    """Mede retrieval e recusa sem misturar tipos de item.

    As métricas principais de recall/MRR usam apenas itens ``retrieval``, para
    continuar comparáveis ao runner nativo. Itens ``estrutural`` (lookup) têm
    métricas próprias. ``sem_resposta`` mede recusa como lista vazia.
    """
    buckets: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"recall": [], "mrr": [], "refusal": []}
    )
    counts: dict[str, int] = defaultdict(int)
    retrieval_recalls: list[float] = []
    retrieval_mrrs: list[float] = []
    structural_recalls: list[float] = []
    structural_mrrs: list[float] = []
    refusals: list[float] = []

    for item in items:
        retrieved = [str(doc_id) for doc_id in retriever.retrieve(item.pergunta, k)]
        slice_name = item.subtipo or item.tipo
        counts[slice_name] += 1

        if item.tipo == "sem_resposta":
            outcome = 1.0 if not retrieved else 0.0
            buckets[slice_name]["refusal"].append(outcome)
            refusals.append(outcome)
            continue

        expected = [str(fonte["numero_controle_pncp"]) for fonte in item.fontes_esperadas]
        recall = recall_at_k(retrieved, expected, k)
        mrr = reciprocal_rank(retrieved, expected, k)
        buckets[slice_name]["recall"].append(recall)
        buckets[slice_name]["mrr"].append(mrr)

        if item.tipo == "retrieval":
            retrieval_recalls.append(recall)
            retrieval_mrrs.append(mrr)
        elif item.tipo == "estrutural":
            structural_recalls.append(recall)
            structural_mrrs.append(mrr)

    by_slice: dict[str, dict[str, object]] = {}
    for name, values in buckets.items():
        by_slice[name] = {
            "n": counts[name],
            f"recall@{k}": mean(values["recall"]),
            f"mrr@{k}": mean(values["mrr"]),
            "refusal_accuracy": mean(values["refusal"]),
        }

    return PortableReport(
        k=k,
        counts={
            "items": len(items),
            "retrieval_items": len(retrieval_recalls),
            "structural_items": len(structural_recalls),
            "unanswerable_items": len(refusals),
            **dict(counts),
        },
        metrics={
            f"recall@{k}": mean(retrieval_recalls),
            f"mrr@{k}": mean(retrieval_mrrs),
            f"structural_recall@{k}": mean(structural_recalls),
            f"structural_mrr@{k}": mean(structural_mrrs),
            "refusal_accuracy": mean(refusals),
        },
        by_slice=by_slice,
    )


def to_neutral(item: GoldenItem) -> dict[str, object]:
    """Formato neutro (JSONL) independente de framework."""
    return {
        "id": item.id,
        "query": item.pergunta,
        "relevant_ids": [fonte["numero_controle_pncp"] for fonte in item.fontes_esperadas],
        "answer": item.resposta_esperada,
        "type": item.tipo,
        "slice": item.subtipo or item.tipo,
        "notes": item.notas,
    }


def from_neutral(data: dict[str, object]) -> GoldenItem:
    """Reconstrói um ``GoldenItem`` a partir do formato neutro."""
    relevant = data.get("relevant_ids")
    if not isinstance(relevant, list):
        relevant = []
    answer = data.get("answer")
    return GoldenItem(
        id=str(data.get("id", "")),
        tipo=str(data.get("type", "retrieval")),
        pergunta=str(data.get("query", "")),
        resposta_esperada=answer if isinstance(answer, str) else None,
        fontes_esperadas=[
            {"numero_controle_pncp": str(doc_id), "secao": "ficha"} for doc_id in relevant
        ],
        notas=str(data.get("notes", "")),
        subtipo=str(data.get("slice", "")),
    )


def save_jsonl(items: list[GoldenItem], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(to_neutral(item), ensure_ascii=False) + "\n")
    return path


def load_jsonl(path: str | Path) -> list[GoldenItem]:
    return [
        from_neutral(json.loads(line))
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_retriever(spec: str) -> Retriever:
    """Carrega ``module:attr``; se for classe, instancia sem argumentos."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError("Use module:attr, ex.: examples.retriever:retriever")
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    obj = getattr(importlib.import_module(module_name), attr)
    return obj() if isinstance(obj, type) else obj
