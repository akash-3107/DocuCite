from functools import lru_cache
from typing import Any, List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from sentence_transformers import CrossEncoder

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _load_model(name: str) -> CrossEncoder:
    return CrossEncoder(name)      # loaded once per process, not once per query


class RerankRetriever(BaseRetriever):
    """Wraps another retriever: fetch many candidates, keep only the best top_n."""
    base: Any                      # any retriever
    top_n: int = 4
    model_name: str = DEFAULT_MODEL

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        docs = self.base.invoke(query)
        if not docs:
            return []
        scores = _load_model(self.model_name).predict([(query, d.page_content) for d in docs])
        ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)[: self.top_n]
        for d, s in ranked:
            d.metadata["rerank_score"] = float(s)
        return [d for d, _ in ranked]