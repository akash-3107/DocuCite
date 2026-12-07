# DocuCite

**Document Q&A with verifiable citations, and the evaluation harness to prove it works.**

Citewise answers questions about your documents using retrieval-augmented generation (RAG). Every answer carries page-level citations, and when the documents don't contain the answer, it says so instead of guessing. The project puts as much effort into *measuring* quality (a hand-reviewed golden dataset, separate retrieval and generation metrics, a pass/fail quality gate) as into building the pipeline.

> **Status:** ingestion, retrieval, evaluation, and the API are complete. Containerized deployment and the CI evaluation gate are in progress (see [Roadmap](#roadmap)).

---

## Highlights

- **Grounded answers with citations.** Responses cite `[file, page]` and refuse with "I don't know based on the provided documents." when the context lacks the answer.
- **Hybrid retrieval.** Vector search and Postgres full-text search, merged with Reciprocal Rank Fusion, then reranked by a cross-encoder.
- **Query rewriting.** Follow-up questions ("what about for contractors?") become standalone questions using the chat history.
- **Evaluation as a first-class feature.** Golden dataset, recall@k and MRR for retrieval, faithfulness, answer relevancy, citation rate, and refusal rate for generation, plus an experiment runner and threshold gate.
- **One database for everything.** PostgreSQL with pgvector holds vectors, document metadata, query logs, user feedback, and evaluation runs.
- **A production-minded API.** FastAPI with streaming (SSE), input validation, API-key-protected uploads, rate limiting, timeouts and retries, connection pooling, and structured JSON logs.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF upload] --> B[Clean: headers, footers, hyphenation]
        B --> C[Chunk with overlap]
        C --> D[Embed]
        D --> DB[(PostgreSQL + pgvector)]
    end

    subgraph Query
        Q[Question + chat history] --> RW[Rewrite to standalone question]
        RW --> V[Vector search, top 20]
        RW --> K[Keyword search, top 20]
        V --> F[Reciprocal Rank Fusion]
        K --> F
        F --> RR[Cross-encoder rerank, top 4]
        RR --> L[LLM answers with citations]
        L --> OUT[Answer + sources]
    end

    DB --> V
    DB --> K
    L --> LOG[(queries and feedback tables)]
```

---

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangChain (LCEL) |
| Vector + relational store | PostgreSQL 16 with pgvector (HNSW index) and full-text search |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dimensions) |
| Generator | OpenAI `gpt-4o-mini` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local, via sentence-transformers) |
| Evaluation | Custom retrieval metrics, RAGAS (faithfulness, answer relevancy), `gpt-4o` as judge |
| API | FastAPI, Uvicorn, slowapi (rate limiting), psycopg connection pool |
| Local infrastructure | Docker Compose |

---

## Quickstart

**Prerequisites:** Python 3.11+, Docker, an OpenAI API key.

```bash
git clone <repo-url> citewise && cd citewise
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then set OPENAI_API_KEY and API_KEY
```

Start the database and apply the schema migrations:

```bash
docker compose up -d
for f in db/migrations/*.sql; do docker compose exec -T db psql -U docpilot < "$f"; done
```

> `db/init.sql` creates the base schema on first start. The migrations add collections (for chunking experiments) and extra query-logging columns.

Download sample documents and ingest them:

```bash
python scripts/download_corpus.py            # two public arXiv papers, replace with your own PDFs
python -m app.ingest --dry-run --show 2      # inspect chunks first (no API or DB calls)
python -m app.ingest                         # clean, chunk (800/100), embed, store
```

Ask a question:

```bash
python -m scripts.ask "What are the two components of the RAG model?"
python -m scripts.ask                        # interactive chat with follow-up handling
```

Run the API:

```bash
uvicorn app.main:app --reload --proxy-headers
```

Interactive API docs are generated at **http://localhost:8000/docs**.

---

## API

| Endpoint | Description | Notable responses |
|---|---|---|
| `GET /health` | Liveness plus a database check | `503` if the database is unreachable |
| `POST /documents` | Upload and ingest a PDF. Requires the `X-API-Key` header | `401` bad key, `413` too large, `415` not a PDF, `422` no extractable text, `503` no key configured |
| `POST /ask` | Question (plus optional chat history) in, answer and sources out | `422` invalid input, `429` rate limited, `502` upstream failure |
| `POST /ask/stream` | Same, streamed as Server-Sent Events: `sources`, `token`, `done`, `error` | |
| `POST /feedback` | Thumbs up/down (`1` or `-1`) tied to a `query_id` | `404` unknown query |

```bash
# Upload
curl -X POST localhost:8000/documents -H "X-API-Key: $API_KEY" -F "file=@data/raw/rag_paper.pdf"

# Ask
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What are the two components of the RAG model?"}'

# Ask with history (the follow-up is rewritten into a standalone question)
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{
  "question": "And what does the generator do?",
  "history": [
    {"role": "user", "content": "What are the two components of the RAG model?"},
    {"role": "assistant", "content": "A retriever and a generator."}
  ]}'

# Stream (-N disables curl buffering)
curl -N -X POST localhost:8000/ask/stream -H "Content-Type: application/json" \
  -d '{"question": "How does the retriever work?"}'
```

The API is **stateless**: the client sends recent history with each request, so any instance can serve any request.

---

## How it works

### Ingestion
PDFs are loaded page by page. Lines that repeat near the top or bottom of many pages (headers, footers, page numbers) are detected by frequency and removed, words hyphenated across lines are re-joined, and NUL characters (which Postgres rejects) are stripped. Pages are split with `RecursiveCharacterTextSplitter` (paragraph, then line, then sentence boundaries). Files are deduplicated by content hash. Each chunking configuration is stored as a named **collection** (for example `cs800-ov100-clean`), so the same documents can exist in several configurations side by side for experiments.

### Retrieval
1. **Query rewriting:** on follow-up turns, a small LLM call turns the question into a standalone one. On the first turn the call is skipped.
2. **Hybrid search:** pgvector cosine similarity and Postgres full-text search each return 20 candidates. Keyword queries use OR semantics, because the default AND semantics return nothing for natural-language questions.
3. **Reciprocal Rank Fusion:** merges the two lists by rank, not score, since cosine similarity and text-search scores aren't comparable.
4. **Cross-encoder reranking:** reads the question and each candidate together and keeps the best 4.

### Generation
The prompt restricts the model to the retrieved context, requires `[file, page]` citations, and defines an exact refusal sentence. Every request is logged with the chunk IDs it used, the rewritten question, the latency, and the pipeline configuration, so a bad answer can be traced to the exact text the model saw.

### Design decisions

| Decision | Reason |
|---|---|
| Postgres + pgvector instead of a separate vector database | One system to run, and vector search, keyword search, and relational data combine in SQL |
| Custom retriever instead of LangChain's `PGVector` class | Full control over the schema, the full-text column, and the query logs |
| Hybrid search | Embeddings blur exact terms such as acronyms and codes, and keyword search misses paraphrases |
| Retrieve 20, rerank to 4 | Cheap broad recall first, expensive precision second |
| Plain `def` endpoints | The pipeline is blocking, and FastAPI runs such endpoints in a thread pool instead of freezing the event loop |
| Pipeline behaviour as a `RagConfig` dataclass | Every experiment is reproducible and is logged with each query |

---

## Evaluation

Retrieval and generation are evaluated **separately**: if only the final answer is judged, there is no way to tell which half is broken.

### Golden dataset
`data/eval/golden.jsonl` contains about **TODO: N** questions, drafted by an LLM from sampled chunks and then **reviewed by hand**, plus hand-written exact-term, paraphrased, and **unanswerable** questions (**TODO: M**). Each answerable question stores a short verbatim *evidence span* instead of chunk IDs, so the same dataset works across different chunking configurations.

### Metrics

| Layer | Metric | Question it answers |
|---|---|---|
| Retrieval | recall@1 / @4 / @10 | Was a chunk containing the evidence retrieved? |
| Retrieval | MRR | How high was the first correct chunk ranked? |
| Generation | Faithfulness (RAGAS) | Is every claim supported by the retrieved context? |
| Generation | Answer relevancy (RAGAS) | Does the answer address the question? |
| Generation | Refusal rate on unanswerable questions | Does it say "I don't know" when it should? |
| Generation | False refusal rate | Does it wrongly refuse answerable questions? |
| Generation | Citation rate | Does the answer contain `[file, page]` citations? |
| System | p50 / p95 latency | Is it fast enough? |

Refusals are excluded from the LLM-judged metrics, which would otherwise penalize them. They are measured by the deterministic refusal metrics instead.

### Running it

```bash
# Create more chunking configurations to compare
python -m app.ingest --chunk-size 400  --overlap 50
python -m app.ingest --chunk-size 1600 --overlap 200
python -m app.ingest --no-clean                       # raw, uncleaned text

# Draft questions, then review and edit them by hand
python -m evaluation.draft_golden --n 60

# Cheap sweep over all configurations (retrieval metrics only)
python -m evaluation.run_eval --retrieval-only

# Full run (generation + LLM judge) for chosen configurations
python -m evaluation.run_eval baseline hybrid_rerank

# See which individual questions changed between two runs
python -m evaluation.flips baseline hybrid_rerank

# Fail with exit code 1 if thresholds are missed
python -m evaluation.run_eval hybrid_rerank --gate
```

Results are saved to the `eval_runs` table (with git SHA, configuration, and dataset fingerprint) and to `data/eval/results/`.

### Results

> **TODO:** replace with the table printed by `run_eval`, and state the dataset size.

| experiment | recall@1 | recall@4 | recall@10 | mrr | faithfulness | answer_relevancy | refusal_on_unanswerable | citation_rate | latency_p95_s |
|---|---|---|---|---|---|---|---|---|---|
| baseline (vector only) | | | | | | | | | |
| hybrid | | | | | | | | | |
| hybrid + rerank | | | | | | | | | |
| chunk size 400 | | | | | | | | | |
| chunk size 1600 | | | | | | | | | |
| raw text (no cleaning) | | | | | | | | | |

### Quality gate
Thresholds live in `app/config.py` (`ProjectSpec`) and `evaluation/gate.py`. The initial values were chosen before seeing results and should be tuned from the observed baseline, never lowered just to make a run pass:

| Metric | Threshold |
|---|---|
| Faithfulness | at least 0.85 |
| Answer relevancy | at least 0.80 |
| recall@4 | at least 0.80 |
| Refusal on unanswerable | at least 0.90 |
| Citation rate | at least 0.95 |
| p95 latency | at most 6 s |

### What I learned

> **TODO:** write 3 to 5 honest findings from your own runs, for example which upgrade helped most, one that did not help, a question the system consistently gets wrong and why, and any surprise.

### Caveats about the evaluation
- **Small samples are noisy.** With about 40 answerable questions, a recall of 0.80 has a 95% confidence interval of roughly ±12 points, and one question is worth 2.5 points. Differences of a few points are not evidence, so `evaluation.flips` is used to inspect individual questions.
- **Chunk-size comparisons are not apples to apples.** Larger chunks contain the evidence more often simply because they hold more text.
- **LLM judges are noisy and biased.** A different, stronger model than the generator is used as judge, and a sample of scores is checked by hand.
- **Evidence matching has edge cases.** A chunk boundary that splits the evidence span produces a false miss, so spans are kept short.

---

## Project structure

```
.
├── app/
│   ├── main.py              # FastAPI application
│   ├── pipeline.py          # rewrite, retrieve, generate, log; RagConfig
│   ├── retriever.py         # vector, keyword, and hybrid (RRF) retrievers
│   ├── rerank.py            # cross-encoder reranking retriever
│   ├── ingest.py            # PDF ingestion CLI and function
│   ├── cleaning.py          # header/footer removal and text cleanup
│   ├── schemas.py           # Pydantic request/response models
│   ├── db.py                # Postgres connection pool
│   ├── config.py            # ProjectSpec: the success definition as numbers
│   └── logging_config.py    # structured JSON logging
├── evaluation/
│   ├── golden.py            # dataset loading and fingerprint
│   ├── draft_golden.py      # LLM-drafted questions for manual review
│   ├── metrics.py           # recall@k, MRR, refusal, citation checks
│   ├── judge.py             # RAGAS faithfulness and answer relevancy
│   ├── run_eval.py          # experiment runner and results table
│   ├── gate.py              # threshold checks
│   └── flips.py             # per-question comparison of two runs
├── scripts/                 # download_corpus, ask (CLI chat), comparison helpers
├── db/
│   ├── init.sql             # base schema
│   └── migrations/          # collections, extra query logging
├── data/
│   ├── raw/                 # source PDFs (not committed)
│   └── eval/golden.jsonl    # golden dataset
├── tests/                   # cleaning and API tests
├── docker-compose.yml       # Postgres with pgvector
├── requirements.txt
└── .env.example
```

---

## Configuration

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | yes | Embeddings, generation, and the evaluation judge |
| `DATABASE_URL` | yes | e.g. `postgresql://docpilot:docpilot@localhost:5432/docpilot` |
| `API_KEY` | for uploads | Required in the `X-API-Key` header for `POST /documents`. If unset, uploads are disabled |
| `ASK_RATE_LIMIT` | no | Rate limit for `/ask` and `/ask/stream` (default `10/minute`) |
| `CORS_ORIGINS` | no | Comma-separated origins allowed to call the API from a browser |
| `DB_POOL_MAX` | no | Maximum pooled database connections (default `10`) |

Optional tracing: LangChain tracing can be switched on purely through environment variables (see the LangSmith documentation for the current names). Note that traces include prompts and retrieved text, so only enable it for documents you are comfortable sending to a third party.

---

## Testing

```bash
pytest -q
```

The API tests replace the pipeline with a fake, so they need no API keys or database. They cover input validation, the response shape, and upload authentication. If imports fail with `No module named 'app'`, run `python -m pytest`, or add `pythonpath = ["."]` under `[tool.pytest.ini_options]` in `pyproject.toml`.

---

## Security and production notes

- Uploads require an API key (compared in constant time) and fail closed when none is configured. Files are checked by extension, size, and PDF magic bytes, and filenames are reduced to their basename.
- All request bodies are validated with Pydantic (question length, history length, rating values).
- LLM and embedding calls have timeouts and automatic retries.
- Errors returned to clients are generic. Details go to the structured logs, which record metadata (path, status, latency, request ID) and not users' questions or secrets.

## Known limitations

- Ingestion runs inside the upload request. Large files would need a background job queue.
- The rate limiter is per process and in memory. Multiple instances need shared (for example Redis) storage, and behind a proxy the real client IP depends on `--proxy-headers`.
- There is no per-user access control: all users share one corpus.
- Prompt injection through uploaded documents is not mitigated.
- Feedback is not deduplicated per client.
- Scanned PDFs without a text layer are rejected, since OCR is not implemented.
- The golden dataset is small, so small metric differences should not be over-interpreted.

## Roadmap

- [ ] `Dockerfile` for the API and a full `docker-compose.yml` (API + Postgres)
- [ ] GitHub Actions: tests, then the evaluation gate, then build and deploy
- [ ] Hosted demo (Render, Cloud Run, or AWS) with a live link
- [ ] Streaming chat UI with clickable citations
- [ ] Background ingestion queue
- [ ] Per-user document access (Postgres row-level security)
- [ ] Guardrails against prompt injection in uploaded documents
- [ ] Agentic retry when retrieved context is insufficient (LangGraph)

## License

TODO: add a `LICENSE` file (for example MIT).
