import math

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy

JUDGE_MODEL = "gpt-4o"      # use a different/stronger model than the one that generates answers


def ragas_scores(rows: list[dict]) -> tuple[list[float], list[float]]:
    """rows need: question, contexts (list[str]), answer, reference. Returns per-row (faithfulness, relevancy)."""
    judge = LangchainLLMWrapper(ChatOpenAI(model=JUDGE_MODEL, temperature=0))
    emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    dataset = EvaluationDataset(samples=[
        SingleTurnSample(
            user_input=r["question"],
            retrieved_contexts=r["contexts"],
            response=r["answer"],
            reference=r["reference"],
        )
        for r in rows
    ])
    df = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(llm=judge), ResponseRelevancy(llm=judge, embeddings=emb)],
    ).to_pandas()

    faith_col = next(c for c in df.columns if "faith" in c)
    rel_col = next(c for c in df.columns if "relevan" in c)
    return df[faith_col].tolist(), df[rel_col].tolist()


def mean_clean(xs: list[float]) -> float | None:
    vals = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(vals) / len(vals) if vals else None