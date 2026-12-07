from dataclasses import dataclass

@dataclass(frozen=True)
class ProjectSpec:
    # Who uses this and for what
    users: str = "Employees asking factual questions about internal documents"
    corpus: str = "Public PDFs in data/raw (swap for real handbook/manuals)"

    # What "good" means, as numbers we can test later
    min_faithfulness: float = 0.85       # answers supported by retrieved text
    min_answer_relevancy: float = 0.80   # answers address the question
    min_recall_at_4: float = 0.80        # right chunk is in the top 4
    must_refuse_unanswerable: bool = True  # say "I don't know" when not in docs
    must_cite_sources: bool = True         # every answer cites [doc, page]
    max_p95_latency_s: float = 6.0

SPEC = ProjectSpec()