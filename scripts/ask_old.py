import sys
import time
import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.db import get_conn
from app.retriever import PgVectorRetriever

load_dotenv(override=True)

retriever = PgVectorRetriever(
    embeddings=OpenAIEmbeddings(model="text-embedding-3-small"), 
    k=4,
    collection=os.getenv("COLLECTION", "cs800-ov100-clean"),
    )
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below.
Cite sources like [filename, page]. If the context does not contain
the answer, reply exactly: "I don't know based on the provided documents."

Context:
{context}

Question: {question}"""
)


def format_docs(docs):
    # page is already 1-indexed in our database
    return "\n\n".join(f"[{d.metadata['source']}, p.{d.metadata['page']}]\n{d.page_content}" for d in docs)


def ask(question: str) -> str:
    start = time.perf_counter()

    docs = retriever.invoke(question)
    answer = (prompt | llm | StrOutputParser()).invoke(
        {"context": format_docs(docs), "question": question}
    )

    latency_ms = int((time.perf_counter() - start) * 1000)

    with get_conn() as conn:
        conn.execute(
            "INSERT INTO queries (question, answer, retrieved_chunk_ids, latency_ms) "
            "VALUES (%s, %s, %s, %s)",
            (question, answer, [d.metadata["chunk_id"] for d in docs], latency_ms),
        )
    return answer


if __name__ == "__main__":
    print(ask(" ".join(sys.argv[1:]) or "What are the two components of the RAG model?"))