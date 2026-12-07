from typing import Any, List

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.db import get_conn


class PgVectorRetriever(BaseRetriever):
    embeddings: Any          # any LangChain embeddings object
    k: int = 4
    collection: str = "cs800-ov100-clean"      # NEW

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        qvec = np.array(self.embeddings.embed_query(query), dtype=np.float32)

        sql = """
            SELECT c.id, c.text, c.page, d.filename,
                   1 - (c.embedding <=> %s) AS score      -- cosine similarity
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.collection = %s                      -- NEW
            ORDER BY c.embedding <=> %s                    -- <=> is cosine distance
            LIMIT %s
        """
        with get_conn() as conn:
            #rows = conn.execute(sql, (qvec, qvec, self.k)).fetchall()
            conn.execute("SET hnsw.ef_search = 200")     # NEW, see note below
            rows = conn.execute(sql, (qvec, self.collection, qvec, self.k)).fetchall()
            # the return statement is unchanged

        return [
            Document(
                page_content=text,
                metadata={"chunk_id": cid, "source": filename, "page": page, "score": float(score)},
            )
            for cid, text, page, filename, score in rows
        ]