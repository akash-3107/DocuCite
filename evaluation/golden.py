import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

GOLDEN_PATH = Path("data/eval/golden.jsonl")


@dataclass
class GoldenItem:
    id: str
    question: str
    answerable: bool
    reference_answer: str = ""
    evidence: str = ""
    source: str = ""
    page: int | None = None


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    items = [
        GoldenItem(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for it in items:
        if it.answerable and not it.evidence.strip():
            raise ValueError(f"{it.id}: answerable questions need an evidence span")
    return items


def golden_sha(path: Path = GOLDEN_PATH) -> str:
    """Fingerprint of the dataset. Runs are only comparable if this matches."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]