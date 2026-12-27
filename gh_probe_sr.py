import json
import os
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi

REPO = "hello-test1/en-singing-cc0-pdm-48k"
UA = "Mozilla/5.0 (dataset-builder)"


def probe(row):
    url = f"https://archive.org/download/{urllib.parse.quote(row['item_id'])}/{urllib.parse.quote(row['filename'])}"
    for attempt in range(3):
        try:
            p = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                 "stream=sample_rate", "-of", "csv=p=0", url],
                capture_output=True, text=True, timeout=60,
            )
            lines = p.stdout.strip().splitlines()
            if lines:
                return int(float(lines[0].split(",")[0]))
        except Exception:
            pass
        time.sleep(1 + attempt)
    return None


def main():
    job = int(os.environ.get("JOB_INDEX", "0"))
    njobs = int(os.environ.get("TOTAL_JOBS", "20"))
    rows = []
    for ds in ("pdm", "cc0"):
        plan = [json.loads(l) for l in open(f"{ds}_plan.jsonl", encoding="utf-8") if l.strip()]
        rows.extend((ds, r) for r in plan)
    mine = [x for i, x in enumerate(rows) if i % njobs == job]
    print(f"job={job} total={len(rows)} mine={len(mine)}", flush=True)

    out = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda x: (x[0], x[1], probe(x[1])), mine))
    for ds, r, sr in res:
        out.append({"ds": ds, "item_id": r["item_id"], "track_key": r["track_key"], "sr": sr})
    print(f"job={job} probed={len(out)} none={sum(1 for x in out if x['sr'] is None)} {time.time()-t0:.0f}s", flush=True)

    path = f"sr_part_{job}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    api = HfApi(token=os.environ["HF_TOKEN"])
    for attempt in range(4):
        try:
            api.upload_file(path_or_fileobj=path, path_in_repo=f"_sr/part_{job}.jsonl",
                            repo_id=REPO, repo_type="dataset")
            break
        except Exception:
            time.sleep(5 * (attempt + 1))
    print(f"job={job} DONE", flush=True)


if __name__ == "__main__":
    main()
