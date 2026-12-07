CREATE EXTENSION IF NOT EXISTS vector;

-- One row per uploaded file. The hash stops us from ingesting the same file twice.
CREATE TABLE documents (
    id           SERIAL PRIMARY KEY,
    filename     TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    page_count   INT,
    uploaded_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk. This is what we search.
CREATE TABLE chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    page        INT,                              -- 1-indexed page number
    text        TEXT NOT NULL,
    embedding   vector(1536) NOT NULL,            -- text-embedding-3-small has 1536 dimensions
    text_tsv    tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    metadata    JSONB NOT NULL DEFAULT '{}'
);

-- Fast approximate nearest-neighbour search on vectors
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
-- Fast keyword search (we'll use this for hybrid search in Step 4)
CREATE INDEX chunks_tsv_idx ON chunks USING gin (text_tsv);
CREATE INDEX chunks_document_idx ON chunks (document_id);

-- Every question asked, so we can debug bad answers later
CREATE TABLE queries (
    id                  BIGSERIAL PRIMARY KEY,
    question            TEXT NOT NULL,
    answer              TEXT,
    retrieved_chunk_ids BIGINT[],
    latency_ms          INT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Thumbs up/down from real users
CREATE TABLE feedback (
    id         BIGSERIAL PRIMARY KEY,
    query_id   BIGINT NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    rating     SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
    comment    TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per evaluation run, so quality can be tracked over time
CREATE TABLE eval_runs (
    id         SERIAL PRIMARY KEY,
    git_sha    TEXT,
    config     JSONB,      -- chunk size, embedding model, reranker on/off...
    metrics    JSONB,      -- faithfulness, recall@4, ...
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

