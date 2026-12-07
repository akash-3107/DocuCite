import time
from dataclasses import asdict, dataclass

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from psycopg.types.json import Jsonb

from app.db import get_conn
from app.rerank import RerankRetriever
from app.retriever import HybridRetriever, PgVectorRetriever

load_dotenv(override=True)


@dataclass(frozen=True)
class RagConfig:
    collection: str = "cs800-ov100-clean"
    retrieval: str = "hybrid"        # "vector" or "hybrid"
    rerank: bool = True
    rewrite: bool = True
    k: int = 4                        # chunks given to the LLM
    fetch_k: int = 20                 # candidates per retrieval method
    llm_model: str = "gpt-4o-mini"


@dataclass
class RagResult:
    question: str
    standalone_question: str
    answer: str
    sources: list[Document]
    latency_ms: int
    query_id: int | None


_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", timeout=30, max_retries=2)
_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=30, max_retries=2)

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below.
Cite sources like [filename, page]. If the context does not contain
the answer, reply exactly: "I don't know based on the provided documents."

Context:
{context}

Question: {question}"""
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest question as a standalone question, using the chat history "
     "to resolve references like 'it', 'that', or 'what about X'. If it is already standalone, "
     "return it unchanged. Output only the question, nothing else."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{d.metadata['source']}, p.{d.metadata['page']}]\n{d.page_content}" for d in docs
    )


def build_retriever(cfg: RagConfig):
    if cfg.retrieval == "hybrid":
        base = HybridRetriever(
            embeddings=_embeddings, k=cfg.fetch_k, fetch_k=cfg.fetch_k, collection=cfg.collection
        )
    else:
        base = PgVectorRetriever(embeddings=_embeddings, k=cfg.fetch_k, collection=cfg.collection)

    if cfg.rerank:
        return RerankRetriever(base=base, top_n=cfg.k)
    base.k = cfg.k                    # no reranker: the retriever itself returns the final k
    return base


def rewrite_question(question: str, history: list[BaseMessage]) -> str:
    if not history:
        return question               # nothing to resolve, skip the LLM call
    chain = REWRITE_PROMPT | _llm | StrOutputParser()
    return chain.invoke({"history": history[-6:], "question": question}).strip()


def generate(question: str, docs: list[Document]) -> str:
    return (ANSWER_PROMPT | _llm | StrOutputParser()).invoke(
        {"context": format_docs(docs), "question": question}
    )



def stream_generate(question: str, docs: list[Document]):
    """Yields the answer token by token."""
    chain = ANSWER_PROMPT | _llm | StrOutputParser()
    yield from chain.stream({"context": format_docs(docs), "question": question})


def log_query(question, standalone, text, docs, latency_ms, cfg) -> int:
    with get_conn() as conn:
        return conn.execute(
            "INSERT INTO queries (question, answer, retrieved_chunk_ids, latency_ms, "
            "rewritten_question, retriever_config) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
            (question, text, [d.metadata["chunk_id"] for d in docs], latency_ms,
             standalone, Jsonb(asdict(cfg))),
        ).fetchone()[0]


def answer(
    question: str,
    history: list[BaseMessage] | None = None,
    cfg: RagConfig = RagConfig(),
    log: bool = True,
) -> RagResult:
    start = time.perf_counter()
    history = history or []

    standalone = rewrite_question(question, history) if cfg.rewrite else question
    docs = build_retriever(cfg).invoke(standalone)
    text = generate(standalone, docs).invoke(
        {"context": format_docs(docs), "question": standalone}
    )

    latency_ms = int((time.perf_counter() - start) * 1000)

    #query_id = None
    query_id = log_query(question, standalone, text, docs, latency_ms, cfg) if log else None
    if log:
        with get_conn() as conn:
            query_id = conn.execute(
                "INSERT INTO queries (question, answer, retrieved_chunk_ids, latency_ms, "
                "rewritten_question, retriever_config) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                (question, text, [d.metadata["chunk_id"] for d in docs], latency_ms,
                 standalone, Jsonb(asdict(cfg))),
            ).fetchone()[0]

    return RagResult(question, standalone, text, docs, latency_ms, query_id)