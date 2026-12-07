import argparse

from langchain_core.messages import AIMessage, HumanMessage

from app.pipeline import RagConfig, answer


def show(result) -> None:
    if result.standalone_question != result.question:
        print(f"\n  (rewritten as: {result.standalone_question})")
    print(f"\nDocPilot: {result.answer}\n")
    for d in result.sources:
        m = d.metadata
        extra = f"rerank {m['rerank_score']:.2f}" if "rerank_score" in m else ""
        print(f"  - {m['source']} p.{m['page']} {extra}")
    print(f"  [{result.latency_ms} ms]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*", help="one-shot question; omit for interactive chat")
    ap.add_argument("--collection", default=RagConfig.collection)
    ap.add_argument("--retrieval", choices=["vector", "hybrid"], default="hybrid")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-rewrite", action="store_true")
    args = ap.parse_args()

    cfg = RagConfig(
        collection=args.collection,
        retrieval=args.retrieval,
        rerank=not args.no_rerank,
        rewrite=not args.no_rewrite,
    )

    if args.question:
        show(answer(" ".join(args.question), cfg=cfg))
        return

    history = []
    print("DocPilot chat. Ctrl+C to quit.")
    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        result = answer(q, history, cfg)
        show(result)
        history += [HumanMessage(q), AIMessage(result.answer)]


if __name__ == "__main__":
    main()