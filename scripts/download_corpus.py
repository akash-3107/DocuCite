import requests
from pathlib import Path

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Replace/extend with your own public PDFs
CORPUS = {
    "rag_paper.pdf": "https://arxiv.org/pdf/2005.11401",
    "attention_paper.pdf": "https://arxiv.org/pdf/1706.03762",
}

for name, url in CORPUS.items():
    path = RAW_DIR / name
    if path.exists():
        print(f"skip {name} (already downloaded)")
        continue
    print(f"downloading {name} ...")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    path.write_bytes(r.content)

print("done:", [p.name for p in RAW_DIR.glob("*.pdf")])