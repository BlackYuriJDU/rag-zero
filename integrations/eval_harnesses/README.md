# Harnesses de avaliação

O RAG Zero não tenta substituir Inspect, OpenAI Evals, lm-evaluation-harness ou
promptfoo. Ele exporta o **mesmo golden set** e mede o que esses harnesses não
medem bem: recall/MRR de retrieval e recusa.

## 1. Exportar o formato neutro

```bash
uv run rag-zero evals export --out evals/golden_set.jsonl
```

Cada linha:

```json
{"id":"gs-001","query":"...","relevant_ids":["..."],"answer":"...","type":"retrieval","slice":"paraphrase","notes":"..."}
```

## 2. OpenAI Evals

```bash
python integrations/eval_harnesses/convert.py \
  --format openai-evals \
  --input evals/golden_set.jsonl \
  --output /tmp/rag_zero_openai.jsonl
```

O JSONL resultante tem `input` (mensagem do usuário) e `ideal` (resposta ou ID).
Itens `sem_resposta` são omitidos porque este formato não define uma asserção de
recusa; o conversor informa quantos foram omitidos. Use um eval de
exact-match/includes do próprio OpenAI Evals. **Limite:** OpenAI Evals é centrado
em resposta; ele não calcula recall@k/MRR nem recusa. Para isso, use o runner
portátil.

## 3. lm-evaluation-harness

```bash
python integrations/eval_harnesses/convert.py \
  --format lm-eval \
  --input evals/golden_set.jsonl \
  --output integrations/eval_harnesses/rag_zero_lm_eval.jsonl
```

O `lm_eval_task.yaml` deste diretório usa `dataset_path: json` e
`doc_to_text: "{{query}}"`. Itens `sem_resposta` também são omitidos, porque o
formato exportado é answer-only. Rode com o modelo que você quer comparar.
**Limite:** o lm-eval avalia o modelo, não o retriever do RAG Zero; a task é útil
para comparar respostas de LLMs nas mesmas perguntas, não para medir o BM25 nem
recusas.

## 4. Avaliar o retrieval do RAG Zero contra um framework

O caminho correto para comparar LlamaIndex/Haystack/LangChain com o RAG Zero é o
runner portátil:

```bash
uv run rag-zero evals run-external \
  --retriever seu_modulo:seu_retriever \
  --golden evals/golden_set.yaml --k 10
```

O objeto precisa apenas de:

```python
def retrieve(self, query: str, k: int) -> list[str]:
    """Retorna numero_controle_pncp em ordem de relevância."""
```

O relatório inclui `recall@k`, `MRR@k`, `refusal_accuracy` (lista vazia em
perguntas `sem_resposta`) e `by_slice`.

## 5. Harnesses prontos neste repo

- `integrations/inspect/` — task Inspect AI ponta a ponta (citação + recusa).
- `integrations/promptfoo/` — regressão de resposta/citação com asserts JS.
- `integrations/frameworks/` — adaptadores LlamaIndex/Haystack/LangChain.

## Recomendação

Mantenha o runner Python determinístico como **fonte de verdade** para
recall/MRR/recusa. Use os harnesses externos como camada de regressão,
observabilidade ou comparação de geração — nunca como definição das métricas.
