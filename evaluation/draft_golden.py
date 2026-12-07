import argparse
import json

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.db import get_conn
from evaluation.metrics import norm

load_dotenv(override=True)


class Draft(BaseModel):
    usable: bool = Field(description="False if the passage is a bibliography, a table fragment, or has no self-contained fact")
    question: str = Field(description="A standalone question that the passage answers")
    reference_answer: str = Field(description="A short answer fully supported by the passage")
    evidence: str = Field(description="5-15 consecutive words copied EXACTLY from the passage that contain the key fact")


PROMPT = """You write test questions for a document Q&A system.
Read the passage and write ONE question it answers.

Rules:
- The question must make sense to someone who has never seen the passage. Never say "the passage" or "the text".
- Do NOT reuse phrases from the passage. Paraphrase, the way a real user who doesn't know the wording would ask.
- The answer must be fully supported by the passage.
- evidence: copy 5-15 consecutive words EXACTLY from the passage.

Passage:
{passage}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default="cs800-ov100-clean")
    ap.add_argument("--n", type=int, default=60, help="chunks to sample (some will be discarded)")
    ap.add_argument("--out", default="data/eval/golden_draft.jsonl")
    args = ap.parse_args()

    llm = ChatOpenAI(model="gpt-4o", temperature=0.3).with_structured_output(Draft)

    with get_conn() as conn:
        conn.execute("SELECT setseed(0.42)")     # reproducible sample
        rows = conn.execute(
            "SELECT d.filename, c.page, c.text FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE d.collection = %s AND length(c.text) > 400 ORDER BY random() LIMIT %s",
            (args.collection, args.n),
        ).fetchall()

    kept = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for filename, page, text in rows:
            d = llm.invoke(PROMPT.format(passage=text))
            if not d.usable or norm(d.evidence) not in norm(text):   # reject evidence that isn't verbatim
                continue
            kept += 1
            f.write(json.dumps({
                "id": f"q{kept:03d}", "question": d.question, "answerable": True,
                "reference_answer": d.reference_answer, "evidence": d.evidence,
                "source": filename, "page": page,
            }, ensure_ascii=False) + "\n")
    print(f"kept {kept} of {len(rows)} drafts -> {args.out}")


if __name__ == "__main__":
    main()