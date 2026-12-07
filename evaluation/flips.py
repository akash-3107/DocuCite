import json
import sys


def load(name):
    with open(f"data/eval/results/{name}.jsonl", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


a, b = load(sys.argv[1]), load(sys.argv[2])
for qid in a:
    ra, rb = a[qid].get("rank"), b[qid].get("rank")
    if a[qid]["answerable"] and (ra is None) != (rb is None):
        print(f"{qid}  A rank={ra}  B rank={rb} | {a[qid]['question'][:70]}")