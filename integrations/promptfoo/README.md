# promptfoo

Regressão de **resposta e citação** (não de ranking) sobre o corpus real. O
provider `exec` chama `rag-zero ask --json`; os asserts são JavaScript puro, sem
juiz LLM.

## Rodar

```bash
# na raiz do repo, com data/rag_zero.db ingerido
npx promptfoo@latest eval -c integrations/promptfoo/rag-zero.yaml
```

O `npx` baixa o promptfoo na máquina de quem roda; o CI do RAG Zero não depende
dele. Para evitar download, use um promptfoo já instalado (`promptfoo eval ...`).

Se a CLI não estiver no PATH:

```bash
RAG_ZERO_CMD="uv run rag-zero" \
  npx promptfoo@latest eval -c integrations/promptfoo/rag-zero.yaml
```

## O que ele cobre

- pergunta answerable: `refused=false` e pelo menos uma citação com ID PNCP;
- pergunta impossível: `refused=true` e `reason` preenchido.

Para recall/MRR use `rag-zero evals run-external`; para ponta a ponta com dataset,
use `integrations/inspect/`.
