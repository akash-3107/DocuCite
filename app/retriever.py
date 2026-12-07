from typing import Any, List

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.db import get_conn

VECTOR_SQL = """
    SELECT c.id, c.text, c.page, d.filename,
           1 - (c.embedding <=> %s) AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE d.collection = %s
    ORDER BY c.embedding <=> %s
    LIMIT %s
"""

KEYWORD_SQL = """
    WITH q AS (
        SELECT to_tsquery('english', replace(plainto_tsquery('english', %s)::text, '&', '|')) AS query
    )
    SELECT c.id, c.text, c.page, d.filename,
           ts_rank_cd(c.text_tsv, q.query) AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    CROSS JOIN q
    WHERE d.collection = %s AND c.text_tsv @@ q.query
    ORDER BY score DESC
    LIMIT %s
"""


def _to_docs(rows, score_key: str) -> List[Document]:
    return [
        Document(
            page_content=text,
            metadata={"chunk_id": cid, "source": filename, "page": page, score_key: float(score)},
        )
        for cid, text, page, filename, score in rows
    ]


def vector_search(conn, qvec, collection: str, n: int) -> List[Document]:
    conn.execute("SET hnsw.ef_search = 200")
    rows = conn.execute(VECTOR_SQL, (qvec, collection, qvec, n)).fetchall()
    return _to_docs(rows, "vector_score")


def keyword_search(conn, query: str, collection: str, n: int) -> List[Document]:
    rows = conn.execute(KEYWORD_SQL, (query, collection, n)).fetchall()
    return _to_docs(rows, "keyword_score")


def rrf_fuse(rank_lists: List[List[Document]], k: int = 60) -> List[Document]:
    """Reciprocal Rank Fusion: merge several ranked lists using ranks only."""
    scores: dict[int, float] = {}
    docs: dict[int, Document] = {}
    for ranked in rank_lists:
        for rank, d in enumerate(ranked, start=1):
            cid = d.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid in docs:
                docs[cid].metadata.update(d.metadata)   # keep both vector_score and keyword_score
            else:
                docs[cid] = d
    fused = sorted(docs.values(), key=lambda d: scores[d.metadata["chunk_id"]], reverse=True)
    for d in fused:
        d.metadata["rrf_score"] = scores[d.metadata["chunk_id"]]
    return fused


class PgVectorRetriever(BaseRetriever):
    """Vector search only (our Step 2/3 baseline)."""
    embeddings: Any
    k: int = 4
    collection: str = "cs800-ov100-clean"

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        qvec = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        with get_conn() as conn:
            return vector_search(conn, qvec, self.collection, self.k)


class HybridRetriever(BaseRetriever):
    """Vector + keyword search, merged with RRF."""
    embeddings: Any
    k: int = 4                 # how many fused results to return
    fetch_k: int = 20          # candidates pulled from EACH method
    collection: str = "cs800-ov100-clean"

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        qvec = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        with get_conn() as conn:
            vec_hits = vector_search(conn, qvec, self.collection, self.fetch_k)
            kw_hits = keyword_search(conn, query, self.collection, self.fetch_k)
        return rrf_fuse([vec_hits, kw_hits])[: self.k]