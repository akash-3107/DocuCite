import hashlib
import sys
from pathlib import Path

import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.db import get_conn

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest_pdf(path: Path) -> None:
    h = file_hash(path)

    with get_conn() as conn:   # commits on success, rolls back on error
        # 1. Skip files we've already ingested
        if conn.execute("SELECT 1 FROM documents WHERE content_hash = %s", (h,)).fetchone():
            print(f"skip {path.name} (already ingested)")
            return

        # 2. Load pages and split into chunks
        pages = PyPDFLoader(str(path)).load()
        chunks = splitter.split_documents(pages)
        print(f"{path.name}: {len(pages)} pages -> {len(chunks)} chunks")

        # 3. Embed all chunks (batched by the library)
        vectors = embeddings.embed_documents([c.page_content for c in chunks])

        # 4. Insert the document row, then its chunks
        doc_id = conn.execute(
            "INSERT INTO documents (filename, content_hash, page_count) VALUES (%s, %s, %s) RETURNING id",
            (path.name, h, len(pages)),
        ).fetchone()[0]

        rows = [
            (doc_id, i, c.metadata.get("page", 0) + 1, c.page_content,
             np.array(v, dtype=np.float32))
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, chunk_index, page, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                rows,
            )
        print(f"stored {len(rows)} chunks for {path.name}")


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    for pdf in sorted(folder.glob("*.pdf")):
        ingest_pdf(pdf)