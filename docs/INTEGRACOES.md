# Integrações — agentes, frameworks e harnesses de avaliação

O RAG Zero foi desenhado para ser **consumido**, não para virar plataforma. Há
três camadas de integração, todas opcionais e sem acoplar o core.

## 1. Agentes (MCP + JSON + skill)

- **JSON estável:** `rag-zero ask --json`, `search --json`, `status --json`.
- **MCP (stdio):** `rag-zero mcp` — Claude Code, Codex, Cursor, OpenCode etc.
- **Skill/AGENTS.md:** contrato de citação/recusa em `AGENTS.md` e
  `skills/rag-zero/SKILL.md`.

Guia: [`MCP.md`](MCP.md).

```bash
uv sync --extra mcp
uv run rag-zero mcp
```

## 2. Frameworks RAG (LlamaIndex, Haystack, LangChain)

Adaptadores em `integrations/frameworks/` traduzem `SearchHit` para o documento
do framework, preservando `numero_controle_pncp`, UF, município, órgão e link.

```python
from rag_zero import db
from integrations.frameworks.llamaindex_adapter import RagZeroLlamaIndexRetriever

conn = db.connect()
db.init_db(conn)
retriever = RagZeroLlamaIndexRetriever(conn=conn, mode="bm25", k=10)
nodes = retriever.retrieve("merenda escolar em Recife")
```

O caminho inverso — avaliar um retriever de framework com o golden set do RAG
Zero — usa o protocolo mínimo:

```python
class MeuRetriever:
    def retrieve(self, query: str, k: int) -> list[str]: ...
```

```bash
uv run rag-zero evals run-external --retriever meu_modulo:meu_retriever --k 10
```

## 3. Harnesses de avaliação

| Harness | Como | O que mede |
|---|---|---|
| Runner nativo | `rag-zero evals run` | recall/MRR/citação/recusa do pipeline |
| Runner portátil | `rag-zero evals run-external` | recall/MRR de qualquer retriever; em `sem_resposta`, conta como recusa uma lista vazia de IDs (aproximação: não lê a resposta nem o campo `refused` do produto) |
| Inspect AI | `integrations/inspect/` | ponta a ponta (citação + recusa) |
| promptfoo | `integrations/promptfoo/` | checa que respostas não recusadas trazem citações com ID não vazio e que a pergunta fora do corpus é recusada; não confere o texto da resposta nem se o ID citado é o correto |
| OpenAI Evals | `integrations/eval_harnesses/convert.py` | exact-match de resposta |
| lm-evaluation-harness | `convert.py` + `lm_eval_task.yaml` | exact-match de LLM |
| Ragas/ARES | fora do core | faithfulness/answer relevancy (juiz LLM) |

Regra: o runner Python determinístico é a **fonte de verdade** de retrieval e
recusa. No runner portátil, `recall@k` e `MRR@k` principais usam apenas itens
`retrieval`; consultas estruturais/lookup têm métricas próprias. Harnesses
externos são regressão/observabilidade, não definição de métrica. Os conversores
OpenAI Evals e lm-evaluation-harness omitem itens `sem_resposta`, pois seus
formatos answer-only não têm scorer de recusa.


### Exportar o formato neutro

```bash
uv run rag-zero evals export --out evals/golden_set.jsonl
```

Uma linha por item:

```json
{"id":"gs-001","query":"...","relevant_ids":["..."],"answer":"...","type":"retrieval","slice":"paraphrase","notes":"..."}
```

### Inspect AI

```bash
pip install inspect-ai pyyaml
uv run inspect eval integrations/inspect/rag_zero_task.py@rag_zero \
  --model mockllm/model
```

O modo padrão é BM25. Use `RAG_ZERO_MODE=dense` ou `RAG_ZERO_MODE=hybrid` depois
de `uv sync --inexact --extra dense` (o `--inexact` mantém o `inspect-ai`) e
`uv run rag-zero index`.

### promptfoo

```bash
npx promptfoo@latest eval -c integrations/promptfoo/rag-zero.yaml
```

### OpenAI Evals / lm-eval

```bash
python integrations/eval_harnesses/convert.py \
  --format openai-evals \
  --input evals/golden_set.jsonl \
  --output /tmp/rag_zero_openai.jsonl
```

Ver `integrations/eval_harnesses/README.md` para os limites de cada formato.

## O que **não** portar

- A dependência zero (SQLite/FTS5/NumPy) é uma decisão do produto; não troque por
  LangChain/LlamaIndex só para “modernizar”.
- O gerador extrativo é o que torna a avaliação verificável; um LLM gerador deve
  entrar atrás do mesmo contrato de citações, com eval próprio.
- O golden set é a joia: qualquer integração que não consiga rodá-lo está
  medindo outra coisa.

## Referências internas

- `integrations/README.md`
- `integrations/frameworks/README.md`
- `integrations/inspect/README.md`
- `integrations/promptfoo/README.md`
- `integrations/eval_harnesses/README.md`
- `docs/MCP.md`
