import sys

from app.pipeline import RagConfig, build_retriever

question = " ".join(sys.argv[1:])
variants = {
    "vector only":   RagConfig(retrieval="vector", rerank=False),
    "hybrid":        RagConfig(retrieval="hybrid", rerank=False),
    "hybrid+rerank": RagConfig(retrieval="hybrid", rerank=True),
}

for name, cfg in variants.items():
    print(f"\n=== {name} ===")
    for d in build_retriever(cfg).invoke(question):
        m = d.metadata
        print(f"chunk {m['chunk_id']:>5}  {m['source']} p.{m['page']} | {d.page_content[:70]!r}")