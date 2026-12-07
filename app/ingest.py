import argparse
import hashlib
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.cleaning import clean_pages
from app.db import get_conn


@dataclass(frozen=True)
class IngestConfig:
    chunk_size: int = 800
    chunk_overlap: int = 100
    clean: bool = True

    @property
    def collection(self) -> str:
        mode = "clean" if self.clean else "raw"
        return f"cs{self.chunk_size}-ov{self.chunk_overlap}-{mode}"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(path: Path, cfg: IngestConfig):
    """Load -> (clean) -> chunk. Pure: touches neither the database nor the embedding API."""
    pages = PyPDFLoader(str(path)).load()
    removed: set[str] = set()
    if cfg.clean:
        pages, removed = clean_pages(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],   # prefer paragraph, then line, then sentence breaks
    )
    return pages, splitter.split_documents(pages), removed


def describe(path: Path, cfg: IngestConfig, pages, chunks, removed, show: int = 0) -> None:
    lengths = [len(c.page_content) for c in chunks]
    print(f"\n{path.name}  [{cfg.collection}]")
    print(f"  pages kept: {len(pages)}   chunks: {len(chunks)}")
    if lengths:
        print(f"  chunk chars: min {min(lengths)}, median {int(statistics.median(lengths))}, max {max(lengths)}")
    if removed:
        print(f"  boilerplate removed: {sorted(removed)[:5]}")
    for c in chunks[:show]:
        print(f"  --- p.{c.metadata.get('page', 0) + 1} ---\n  {c.page_content[:300]!r}")


def ingest_pdf(path: Path, cfg: IngestConfig, embeddings: OpenAIEmbeddings, show: int = 0) -> None:
    h = file_hash(path)

    with get_conn() as conn:
        exists = conn.execute(
            "SELECT 1 FROM documents WHERE content_hash = %s AND collection = %s",
            (h, cfg.collection),
        ).fetchone()
        if exists:
            print(f"skip {path.name} (already in {cfg.collection})")
            return

        pages, chunks, removed = prepare(path, cfg)
        describe(path, cfg, pages, chunks, removed, show)

        vectors = embeddings.embed_documents([c.page_content.replace("\x00", "") for c in chunks])

        doc_id = conn.execute(
            "INSERT INTO documents (filename, content_hash, page_count, collection) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (path.name, h, len(pages), cfg.collection),
        ).fetchone()[0]

        rows = [
            (doc_id, i, c.metadata.get("page", 0) + 1, c.page_content.replace("\x00", ""),
             np.array(v, dtype=np.float32))
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, chunk_index, page, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                rows,
            )
        print(f"  stored {len(rows)} chunks")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest PDFs into DocPilot")
    ap.add_argument("folder", nargs="?", default="data/raw")
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=100)
    ap.add_argument("--no-clean", action="store_true", help="skip header/footer and whitespace cleaning")
    ap.add_argument("--dry-run", action="store_true", help="show what would be stored; no API or DB calls")
    ap.add_argument("--show", type=int, default=0, help="print the first N chunks of each file")
    args = ap.parse_args()

    if args.overlap >= args.chunk_size:
        ap.error("--overlap must be smaller than --chunk-size")

    cfg = IngestConfig(args.chunk_size, args.overlap, clean=not args.no_clean)
    pdfs = sorted(Path(args.folder).glob("*.pdf"))
    if not pdfs:
        ap.error(f"no PDFs found in {args.folder}")

    if args.dry_run:
        for pdf in pdfs:
            pages, chunks, removed = prepare(pdf, cfg)
            describe(pdf, cfg, pages, chunks, removed, args.show or 2)
        return

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")   # created here so --dry-run needs no API key
    for pdf in pdfs:
        ingest_pdf(pdf, cfg, embeddings, args.show)


if __name__ == "__main__":
    main()