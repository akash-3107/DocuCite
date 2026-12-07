import re
from collections import Counter

from langchain_core.documents import Document


def _norm(line: str) -> str:
    """Lowercase and replace digits, so 'Page 12' and 'Page 13' look identical."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_lines(pages: list[Document], edge: int = 3, min_ratio: float = 0.4) -> set[str]:
    """Find lines that show up near the top/bottom of many pages (headers, footers, page numbers)."""
    counts: Counter[str] = Counter()
    for page in pages:
        lines = [l for l in page.page_content.splitlines() if l.strip()]
        edge_lines = {_norm(l) for l in lines[:edge] + lines[-edge:]}
        counts.update(edge_lines)

    threshold = max(3, int(len(pages) * min_ratio))   # tiny docs: never strip anything
    return {line for line, n in counts.items() if n >= threshold}


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")                  # Postgres rejects NUL characters
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)     # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)              # collapse runs of spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)           # collapse big vertical gaps
    return text.strip()


def clean_pages(pages: list[Document]) -> tuple[list[Document], set[str]]:
    """Returns (cleaned pages, the boilerplate lines that were removed)."""
    repeated = find_repeated_lines(pages)
    cleaned = []
    for page in pages:
        kept = [l for l in page.page_content.splitlines() if _norm(l) not in repeated]
        text = clean_text("\n".join(kept))
        if text:                                       # drop pages that are now empty
            cleaned.append(Document(page_content=text, metadata=page.metadata))
    return cleaned, repeated