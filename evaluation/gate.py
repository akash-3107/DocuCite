from app.config import SPEC

MIN_REFUSAL_RATE = 0.90      # my choices: 100% is unrealistic with an LLM
MIN_CITATION_RATE = 0.95


def check(m: dict) -> list[str]:
    rules = [
        ("faithfulness", ">=", SPEC.min_faithfulness),
        ("answer_relevancy", ">=", SPEC.min_answer_relevancy),
        ("recall@4", ">=", SPEC.min_recall_at_4),
        ("refusal_on_unanswerable", ">=", MIN_REFUSAL_RATE),
        ("citation_rate", ">=", MIN_CITATION_RATE),
        ("latency_p95_s", "<=", SPEC.max_p95_latency_s),
    ]
    failures = []
    for key, op, threshold in rules:
        v = m.get(key)
        if v is None:                 # metric wasn't computed in this run (e.g. --retrieval-only)
            continue
        ok = v >= threshold if op == ">=" else v <= threshold
        if not ok:
            failures.append(f"{key} = {v:.3f} (required {op} {threshold})")
    return failures