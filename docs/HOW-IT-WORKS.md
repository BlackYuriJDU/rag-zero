# How RAG Zero works (study guide)

This guide explains **what** each component does, **why** it exists and **how** to verify it. It follows one record from the PNCP API to an answer with citations.

## 1. The problem in one sentence

The Portal Nacional de Contratações Públicas (PNCP, Brazil’s national public procurement portal) publishes hundreds of thousands of procurement notices per year. The portal looks for exact words, while people ask questions like “Which school meal procurement opportunities are open in Pernambuco?” RAG Zero answers with **verifiable citations**, and refuses when the corpus cannot support an answer.

## 2. Pipeline

```text
PNCP API ──▶ ingest ──▶ SQLite (procurement records)
                 │
                 └──▶ notice summary ──▶ chunks ──▶ embeddings (BLOB)
                                                       │
question ──▶ Portuguese normalization ──▶ BM25 (FTS5) ─┐ │
                                    └──▶ dense (NumPy) ─┴─▶ RRF ──▶ extractive answer
                                                                    ├── citations
                                                                    └── coverage-based refusal
```

### 2.1 Ingestion (`ingest.py`, `pncp/client.py`)

- The public API needs no key. The client handles its conventions: `204` means no results, `pagina` starts at 1, and `tamanhoPagina` must be between 10 and 50 for procurement records.
- The client waits 0.7 s between requests to limit its load on the public API.
- Ingestion is idempotent. It uses `numeroControlePNCP` as the key and a SHA-256 fingerprint of the summary text to decide when to reindex. Running it twice does not create duplicates.

**Verify:** Run `rag-zero ingest` twice in a row. For unchanged data, the second run should report `novos=0` and `inalterados=N`.

### 2.2 Notice summary and chunking (`chunking.py`)

At this stage a “document” is a notice summary: the subject, agency, unit, amounts, dates and procedure. A *licitação* is a public tender. A *pregão eletrônico* is a form of public bidding conducted online. Downloading, extracting and OCRing the full tender notice PDF is planned for P2.

- A chunk is a window of around 180 words with an overlap of 25 words.
- Most summaries fit in **one** chunk. Breaking up short documents too aggressively dilutes the retrieval signal.
- The lexical index uses stemmed tokens with accents removed. The original text remains available as citation evidence.

**Why stem:** `licitação` and `licitações` should map to the same stem. Portuguese Snowball does this correctly when it receives the word **with its accents**, hence `stem → strip_accents`.

**Verify:** `tests/test_chunking.py::test_stemming_unifica_plural_e_acento`.

### 2.3 Embeddings (`embeddings.py`)

- Model: `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, ONNX, CPU).
- Vectors are normalized on write, so cosine similarity becomes a dot product.
- The model loads lazily. `search --mode bm25` never downloads the 220 MB model.

Embeddings support retrieval. Using a small local model avoids a per-query model charge and makes the evaluation reproducible offline.

### 2.4 Retrieval (`retrieval.py`)

| Mode | Signal | Strength | Limitation |
|---|---|---|---|
| `bm25` | Lexical (FTS5) | Rare terms, IDs and names | Synonyms |
| `dense` | Semantic | Paraphrases | Exact details |
| `hybrid` | RRF of both | Combines signals | Needs both indexes |

The default is `bm25` because it won in every slice of the golden set (see §3 and [the decision record](adr/0002-bm25-default.md)). `dense` and `hybrid` are available for comparison.

Reciprocal Rank Fusion (RRF) combines ranks:

```text
score(d) = Σ 1 / (k + rank_i(d))     k = 60
```

This avoids calibrating incompatible score scales. BM25 is unbounded above, while cosine similarity is bounded. Results are deduplicated by procurement record so each notice appears at most once.

**Verify:** Run `rag-zero search "merenda escolar" --mode bm25`, then repeat with `--mode hybrid` and compare the order.

### 2.5 Answers and refusals (`answer.py`)

1. **Explicit ID in the question** → structured lookup. The question already provides the record key.
2. **Natural-language question** → retrieval and an extractive answer built from fields and passages, with a citation.

Refusal depends on **IDF coverage**:

```text
coverage = Σ idf(present terms) / Σ idf(all terms)
```

A term absent from the corpus has maximum IDF and lowers coverage. If the question is about something the corpus never mentions, the system can refuse.

Two additional rules came from observed failures:

- **Time scope.** If the question mentions a year beyond the latest procurement year in the corpus, retrieval does not run. For example, a corpus ending in 2027 cannot answer a question about 2031.
- **Citations proportional to the question.** A singular question such as “Which procurement record…?” cites **one** source. A plural question can cite up to four. Adding sources to a singular answer can include records that do not answer it.

**Known limit:** A synonym that never appears in the corpus lowers coverage too. The golden set measures the trade-off between refusals and coverage. **Compositional** cases such as “nuclear submarines”, where both words appear but the combination does not, remain an open experiment.

### 2.6 Evaluation (`evals/`)

The golden set has three types and four subtypes:

- **Structured** (`lookup`) checks a specific field, such as a value, deadline or agency.
- **Retrieval** checks whether the right notice was found.
  - `verbatim` repeats real text from the notice and establishes the lexical baseline.
  - `paraphrase` uses hand-written synonyms to test generalization.
- **Unanswerable** (`unanswerable`) checks that the system refuses when the corpus has no answer.

Metrics use explicit definitions and do not require an LLM judge:

- `recall@k` is the fraction of expected sources retrieved in the top k.
- `MRR@k` averages the reciprocal ranks of the first correct result.
- `citation precision` is the fraction of citations in the expected sources.
- `structural accuracy` checks whether the normalized answer contains the expected value.
- `refusal accuracy` is the fraction of unanswerable cases correctly refused.

**Verify:** `rag-zero evals run --modes bm25,dense,hybrid` writes the metrics and settings to `evals/results/latest.json`.

## 3. Measured results (k=10, 72 items)

| Mode | Recall@10 | MRR@10 | Cit. precision | Structured | Refusal | p95 |
|---|---|---|---|---|---|---|
| **bm25** | **0.905** | **0.758** | **0.690** | 1.000 | 0.667 | **68 ms** |
| dense | 0.405 | 0.262 | 0.190 | 1.000 | 0.667 | 901 ms |
| hybrid | 0.762 | 0.487 | 0.381 | 1.000 | 0.667 | 778 ms |

| Subtype | n | bm25 | dense | hybrid |
|---|---|---|---|---|
| verbatim | 30 | **0.867 / 0.712** | 0.267 / 0.134 | 0.700 / 0.370 |
| paraphrase | 12 | **1.000 / 0.873** | 0.750 / 0.581 | 0.917 / 0.778 |
| unanswerable | 6 | 0.667 | 0.667 | 0.667 |

Values show recall@10 / MRR@10, or the correctly refused fraction for unanswerable items.

- BM25 wins in both retrieval subtypes. The comparison `cos(stored, fresh) = 1.0` checked that stored embeddings matched regenerated ones. The model and corpus limit performance here.
- RRF can lower scores by blending a strong ranking with a weaker one.
- Refusals rose from 3/6 to 4/6 after adding the time-scope rule. The remaining failures are compositional: “bullet trains” and “nuclear submarines”. IDF coverage sees each term but cannot test the combination.
- All 12 paraphrases name a municipality, giving BM25 a lexical anchor. That limits the claims these results support.

## 4. Decisions you can question

- **SQLite in place of Postgres.** See the [SQLite-first decision](adr/0001-sqlite-first.md) for the criteria for switching.
- **Extractive answers.** These isolate retrieval and refusal quality from generation quality. The citation contract is ready for an LLM generator in P2.
- **Partly synthetic golden set.** Mechanical cases are derived from the database. Paraphrases and unanswerable cases are written by hand. Every item is checked against the corpus.

## 5. Planned work

- **Tender notice PDFs.** Downloading, text extraction and OCR are planned for P2. The current corpus already supports screening questions.
- **Reranker.** P3 follows measurement of the limits of hybrid retrieval.
- **API and UI.** P4.
- **Prompt-injection tests.** P5.
