import re

REFUSAL = "i don't know based on the provided documents"
CITATION_RE = re.compile(r"\[[^\[\]]+,\s*p\.\s*\d+\]")      # matches [file.pdf, p.3]


def norm(text: str) -> str:
    """Lowercase and keep only letters/digits, so hyphenation and whitespace differences don't matter."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def first_hit_rank(docs, evidence: str) -> int | None:
    ev = norm(evidence)
    for rank, d in enumerate(docs, start=1):
        if ev in norm(d.page_content):
            return rank
    return None


def retrieval_summary(ranks: list[int | None], ks=(1, 4, 10)) -> dict:
    n = len(ranks)
    if n == 0:
        return {}
    out = {f"recall@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in ks}
    out["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return out


def is_refusal(answer: str) -> bool:
    return REFUSAL in answer.lower().replace("’", "'")


def has_citation(answer: str) -> bool:
    return bool(CITATION_RE.search(answer))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None