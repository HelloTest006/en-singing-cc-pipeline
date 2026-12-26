import json
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO = "hello-test1/en-singing-cc"
PLAN = Path(r"D:\singing_dataset\manifests\pdm_plan.jsonl")
OUT = Path(r"C:\Users\user\BITPACKER\ghjobs\chunk_assignments.json")

plan = [json.loads(l) for l in PLAN.open(encoding="utf-8") if l.strip()]
chunks = []
cur, cs = [], 0.0
for r in plan:
    e = (r.get("length") or 0) or 200.0
    if cur and (cs + e > 4 * 3600 or len(cur) >= 150):
        chunks.append((cur, cs))
        cur, cs = [], 0.0
    cur.append(r)
    cs += e
if cur:
    chunks.append((cur, cs))
print("chunks", len(chunks), "est hours", round(sum(c[1] for c in chunks) / 3600, 1))

api = HfApi(token=os.environ["HF_TOKEN"])
have = set()
for f in api.list_repo_files(REPO, repo_type="dataset"):
    if "/pdm/" in f and f.endswith(".tar"):
        have.add(f.split("/")[-1])
print("have", len(have))
remaining = [i for i in range(len(chunks)) if f"shard-pdm-{i:04d}.tar" not in have]
print("remaining", len(remaining), "est hours", round(sum(chunks[i][1] for i in remaining) / 3600, 1))

N = 20
buckets = [[] for _ in range(N)]
loads = [0.0] * N
for i in sorted(remaining, key=lambda i: -chunks[i][1]):
    b = min(range(N), key=lambda k: loads[k])
    buckets[b].append(i)
    loads[b] += chunks[i][1]
buckets = [sorted(b) for b in buckets]
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump({"n_jobs": N, "n_chunks": len(chunks), "buckets": buckets}, OUT.open("w", encoding="utf-8"))
print("buckets sizes:", [len(b) for b in buckets])
print("bucket hours:", [round(l / 3600, 1) for l in loads])
