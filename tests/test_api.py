import os

os.environ.setdefault("OPENAI_API_KEY", "test")          # the modules read these at import time
os.environ.setdefault("DATABASE_URL", "postgresql://u:p@localhost:5432/db")

from fastapi.testclient import TestClient            # noqa: E402
from langchain_core.documents import Document        # noqa: E402

from app import main                                  # noqa: E402
from app.pipeline import RagResult                    # noqa: E402

client = TestClient(main.app)    # not used as a context manager, so startup (DB, model load) is skipped


def fake_answer(question, history=None, cfg=None, log=True):
    doc = Document(
        page_content="RAG has a retriever and a generator.",
        metadata={"chunk_id": 1, "source": "rag_paper.pdf", "page": 2, "rerank_score": 3.2},
    )
    return RagResult(question, question, "A retriever and a generator [rag_paper.pdf, p.2]", [doc], 12, 99)


def test_ask_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(main, "answer", fake_answer)
    r = client.post("/ask", json={"question": "What are the parts of RAG?"})
    assert r.status_code == 200
    body = r.json()
    assert body["query_id"] == 99
    assert body["sources"][0]["page"] == 2


def test_short_question_rejected():
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_bad_rating_rejected():
    assert client.post("/feedback", json={"query_id": 1, "rating": 5}).status_code == 422


def test_upload_disabled_without_server_key(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    files = {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
    assert client.post("/documents", files=files).status_code == 503


def test_upload_rejects_wrong_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    files = {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
    assert client.post("/documents", files=files, headers={"X-API-Key": "nope"}).status_code == 401


def test_upload_rejects_fake_pdf(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    files = {"file": ("a.pdf", b"not really a pdf", "application/pdf")}
    assert client.post("/documents", files=files, headers={"X-API-Key": "secret"}).status_code == 415