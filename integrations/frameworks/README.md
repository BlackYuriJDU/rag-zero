# Frameworks

Três direções, todas finas:

1. **RAG Zero como retriever** de LlamaIndex/Haystack/LangChain (adaptadores deste diretório).
2. **Framework como retriever avaliado** pelo golden set do RAG Zero:
   implemente `retrieve(query, k) -> list[ids]` e rode
   `rag-zero evals run-external --retriever seu_modulo:seu_objeto`.
3. **Comparação**: exporte o golden set neutro (`rag-zero evals export`) e rode
   o mesmo conjunto em cada framework.

## Instalação

```bash
pip install llama-index-core      # llamaindex_adapter.py
pip install haystack-ai           # haystack_adapter.py
pip install langchain-core        # langchain_adapter.py
```

Os adaptadores não são importados pelo core; versões de terceiros podem exigir
ajustes. O contrato de citação (`numero_controle_pncp` + `link`) é preservado nos
metadados de cada documento.

### Execução assíncrona e SQLite

Haystack `AsyncPipeline` e o `ainvoke` herdado do LangChain podem executar o
retriever síncrono em uma thread de worker. Os adaptadores detectam essa troca:
na thread que criou o retriever, reutilizam a conexão recebida; em uma thread de
worker, abrem uma conexão SQLite curta para o mesmo arquivo e a fecham ao final
da chamada.

Para chamadas assíncronas, use um banco SQLite em arquivo. Uma conexão
`:memory:` existe apenas na thread que a criou e, por isso, o adapter gera um
erro explícito quando o framework tenta despachar a consulta para outra thread.


## Exemplo de retriever externo

`external_example.py` implementa o protocolo mínimo usando o próprio BM25 do RAG
Zero. Serve para testar o caminho `run-external` sem instalar framework nenhum:

```bash
uv run rag-zero evals run-external \
  --retriever integrations.frameworks.external_example:retriever \
  --golden evals/golden_set.yaml --k 10
```

O resultado deve ficar próximo do `bm25` nativo — se não ficar, o adaptador está
traduzindo IDs errado.
