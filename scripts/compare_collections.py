import sys

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

from app.db import get_conn
from app.retriever import PgVectorRetriever

load_dotenv()
question = " ".join(sys.argv[1:])
emb = OpenAIEmbeddings(model="text-embedding-3-small")

with get_conn() as conn:
    collections = [r[0] for r in conn.execute("SELECT DISTINCT collection FROM documents ORDER BY 1")]

for col in collections:
    print(f"\n=== {col} ===")
    for d in PgVectorRetriever(embeddings=emb, k=3, collection=col).invoke(question):
        m = d.metadata
        print(f"{m['score']:.3f}  {m['source']} p.{m['page']}  {len(d.page_content):>4} chars | {d.page_content[:70]!r}")