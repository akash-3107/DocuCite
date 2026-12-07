import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

from app.db import get_conn
from app.pipeline import RagConfig, build_retriever, generate
from evaluation.gate import check
from evaluation.golden import golden_sha, load_golden
from evaluation.judge import mean_clean, ragas_scores
from evaluation.metrics import first_hit_rank, has_citation, is_refusal, mean, retrieval_summary

load_dotenv(override=True)

RESULTS_DIR = Path("data/eval/results")
EVAL_K = 10

EXPERIMENTS = {
    "baseline":      RagConfig(retrieval="vector", rerank=False),
    "hybrid":        RagConfig(retrieval="hybrid", rerank=False),
    "hybrid_rerank": RagConfig(retrieval="hybrid", rerank=True),
    "cs400":         RagConfig(collection="cs400-ov50-clean", retrieval="hybrid", rerank=True),
    "cs1600":        RagConfig(collection="cs1600-ov200-clean", retrieval="hybrid", rerank=True),
    "baseline_raw":  RagConfig(collection="cs800-ov100-raw", retrieval="vector", rerank=False),
}

TABLE_COLUMNS = ["recall@1", "recall@4", "recall@10", "mrr", "faithfulness",
                 "answer_relevancy", "refusal_on_unanswerable", "citation_rate", "latency_p95_s"]


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def run_experiment(cfg: RagConfig, items, with_generation: bool) -> list[dict]:
    retriever = build_retriever(replace(cfg, k=EVAL_K))
    retriever.invoke("warm up")                       # load the reranker before we start timing

    rows = []
    for i, it in enumerate(items, start=1):
        print(f"  {i}/{len(items)}", end="\r")
        t0 = time.perf_counter()
        docs = retriever.invoke(it.question)
        row = {
            "id": it.id, "question": it.question, "answerable": it.answerable,
            "rank": first_hit_rank(docs, it.evidence) if it.answerable else None,
            "retrieval_ms": (time.perf_counter() - t0) * 1000,
        }
        if with_generation:
            context_docs = docs[: cfg.k]
            t1 = time.perf_counter()
            answer = generate(it.question, context_docs)
            row.update(
                answer=answer,
                generation_ms=(time.perf_counter() - t1) * 1000,
                refused=is_refusal(answer),
                cited=has_citation(answer),
                contexts=[d.page_content for d in context_docs],
            )
        rows.append(row)
    print()
    return rows


def aggregate(rows: list[dict], items, with_generation: bool) -> dict:
    by_id = {it.id: it for it in items}
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    m = retrieval_summary([r["rank"] for r in answerable])
    m["n_answerable"], m["n_unanswerable"] = len(answerable), len(unanswerable)

    if not with_generation:
        m["latency_p95_s"] = float(np.percentile([r["retrieval_ms"] for r in rows], 95)) / 1000
        return m

    answered = [r for r in rows if not r["refused"]]
    m["refusal_on_unanswerable"] = mean(r["refused"] for r in unanswerable)
    m["false_refusal_rate"] = mean(r["refused"] for r in answerable)
    m["citation_rate"] = mean(r["cited"] for r in answered)

    judged = [r for r in answerable if not r["refused"]]
    if judged:
        faith, rel = ragas_scores([
            {"question": r["question"], "contexts": r["contexts"], "answer": r["answer"],
             "reference": by_id[r["id"]].reference_answer}
            for r in judged
        ])
        for r, f, v in zip(judged, faith, rel):
            r["faithfulness"], r["answer_relevancy"] = f, v
        m["faithfulness"], m["answer_relevancy"] = mean_clean(faith), mean_clean(rel)
        m["n_judged"] = len(judged)

    total_s = [(r["retrieval_ms"] + r["generation_ms"]) / 1000 for r in rows]
    m["latency_p50_s"] = float(np.percentile(total_s, 50))
    m["latency_p95_s"] = float(np.percentile(total_s, 95))
    return m


def save(name: str, cfg: RagConfig, metrics: dict, rows: list[dict], n_items: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    config = {**asdict(cfg), "name": name, "golden_sha": golden_sha(), "n_questions": n_items}
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO eval_runs (git_sha, config, metrics) VALUES (%s, %s, %s)",
            (git_sha(), Jsonb(config), Jsonb({k: (round(v, 4) if isinstance(v, float) else v)
                                              for k, v in metrics.items()})),
        )


def markdown_table(results: dict[str, dict]) -> str:
    lines = ["| experiment | " + " | ".join(TABLE_COLUMNS) + " |",
             "|---" * (len(TABLE_COLUMNS) + 1) + "|"]
    for name, m in results.items():
        cells = [f"{m[c]:.2f}" if isinstance(m.get(c), (int, float)) else "–" for c in TABLE_COLUMNS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--retrieval-only", action="store_true", help="skip generation and the LLM judge (cheap)")
    ap.add_argument("--limit", type=int, help="use only the first N questions (smoke test)")
    ap.add_argument("--gate", action="store_true", help="exit 1 if any experiment misses the thresholds")
    args = ap.parse_args()

    unknown = [e for e in args.experiments if e not in EXPERIMENTS]
    if unknown:
        ap.error(f"unknown experiments {unknown}; choose from {list(EXPERIMENTS)}")

    items = load_golden()
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} questions, dataset {golden_sha()}")

    results, failed = {}, False
    for name in args.experiments:
        cfg = EXPERIMENTS[name]
        print(f"\n[{name}] {cfg.collection}, {cfg.retrieval}, rerank={cfg.rerank}")
        rows = run_experiment(cfg, items, with_generation=not args.retrieval_only)
        metrics = aggregate(rows, items, with_generation=not args.retrieval_only)
        save(name, cfg, metrics, rows, len(items))
        results[name] = metrics

        for r in [r for r in rows if r["answerable"] and r["rank"] is None][:5]:
            print(f"  retrieval miss: {r['id']}  {r['question'][:80]}")
        if args.gate:
            failures = check(metrics)
            failed |= bool(failures)
            for f in failures:
                print(f"  GATE FAIL: {f}")

    print("\n" + markdown_table(results))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()