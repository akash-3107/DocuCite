import json
import logging
import os
import secrets
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import OpenAIEmbeddings
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.db import close_pool, get_conn
from app.ingest import IngestConfig, ingest_pdf
from app.logging_config import setup_logging
from app.pipeline import RagConfig, answer, build_retriever, log_query, rewrite_question, stream_generate
from app.rerank import DEFAULT_MODEL, _load_model
from app.schemas import AskRequest, AskResponse, DocumentOut, FeedbackRequest, Source

setup_logging()
log = logging.getLogger("docpilot")

INGEST_CFG = IngestConfig()                               # uploads are chunked with the default settings
CFG = RagConfig(collection=INGEST_CFG.collection)         # ...and queries read the same collection
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ASK_LIMIT = os.getenv("ASK_RATE_LIMIT", "10/minute")

_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", timeout=60, max_retries=2)
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    with get_conn() as conn:                              # fail fast if the DB is unreachable
        conn.execute("SELECT 1")
    if CFG.rerank:
        _load_model(DEFAULT_MODEL)                        # load the reranker now, not on the first user request
    log.info("startup complete", extra={"collection": CFG.collection})
    yield
    close_pool()


app = FastAPI(title="DocPilot", version="0.1.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if origins:                                               # only needed when a browser UI is on another origin
    app.add_middleware(CORSMiddleware, allow_origins=origins,
                       allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    log.info("request", extra={
        "request_id": request_id, "method": request.method, "path": request.url.path,
        "status": response.status_code, "ms": int((time.perf_counter() - start) * 1000),
    })
    return response


# ---------- helpers ----------

def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("API_KEY")
    if not expected:                                      # fail closed: no key configured, no uploads
        raise HTTPException(503, "Uploads are disabled (no API_KEY configured)")
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Invalid or missing API key")


def to_messages(history) -> list:
    return [HumanMessage(t.content) if t.role == "user" else AIMessage(t.content) for t in history]


def to_source(d: Document) -> Source:
    m = d.metadata
    return Source(
        chunk_id=m["chunk_id"], source=m["source"], page=m["page"], text=d.page_content,
        score=m.get("rerank_score", m.get("rrf_score", m.get("vector_score"))),
    )


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ---------- endpoints ----------

@app.get("/health")
def health():
    try:
        with get_conn() as conn:
            conn.execute("SELECT 1")
    except Exception:
        log.exception("health check failed")
        raise HTTPException(503, "database unavailable")
    return {"status": "ok"}


@app.post("/documents", response_model=DocumentOut, dependencies=[Depends(require_api_key)])
def upload_document(file: UploadFile = File(...)):
    name = Path(file.filename or "").name                 # strip any directory parts from the client's filename
    if not name.lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files are supported")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_BYTES // 1024 // 1024} MB)")
    if not data.startswith(b"%PDF-"):                     # check the content, not just the extension
        raise HTTPException(415, "File does not look like a PDF")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(data)
        try:
            stored = ingest_pdf(path, INGEST_CFG, _embeddings)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception:
            log.exception("ingestion failed")
            raise HTTPException(500, "Could not process this PDF")

    return DocumentOut(filename=name, chunks_stored=stored or 0,
                       status="duplicate" if stored is None else "ingested")


@app.post("/ask", response_model=AskResponse)
@limiter.limit(ASK_LIMIT)
def ask(request: Request, body: AskRequest):
    try:
        result = answer(body.question, to_messages(body.history), CFG)
    except Exception:
        log.exception("ask failed")
        raise HTTPException(502, "The answer service failed. Please try again.")
    return AskResponse(
        answer=result.answer, standalone_question=result.standalone_question,
        sources=[to_source(d) for d in result.sources],
        query_id=result.query_id, latency_ms=result.latency_ms,
    )


@app.post("/ask/stream")
@limiter.limit(ASK_LIMIT)
def ask_stream(request: Request, body: AskRequest):
    history = to_messages(body.history)

    def events():
        start = time.perf_counter()
        try:
            standalone = rewrite_question(body.question, history) if CFG.rewrite else body.question
            docs = build_retriever(CFG).invoke(standalone)
            yield sse("sources", {"sources": [to_source(d).model_dump() for d in docs]})

            parts = []
            for token in stream_generate(standalone, docs):
                parts.append(token)
                yield sse("token", {"text": token})

            latency_ms = int((time.perf_counter() - start) * 1000)
            query_id = log_query(body.question, standalone, "".join(parts), docs, latency_ms, CFG)
            yield sse("done", {"query_id": query_id, "latency_ms": latency_ms,
                               "standalone_question": standalone})
        except Exception:
            # Headers are already sent, so we can't change the status code. Tell the client in-band.
            log.exception("stream failed")
            yield sse("error", {"message": "Something went wrong. Please try again."})

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},   # stop proxies from buffering
    )


@app.post("/feedback", status_code=201)
@limiter.limit("30/minute")
def feedback(request: Request, body: FeedbackRequest):
    try:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO feedback (query_id, rating, comment) VALUES (%s, %s, %s)",
                (body.query_id, body.rating, body.comment),
            )
    except psycopg.errors.ForeignKeyViolation:
        raise HTTPException(404, "Unknown query_id")
    return {"status": "recorded"}