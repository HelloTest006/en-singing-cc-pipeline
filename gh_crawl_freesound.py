import json
import os
import time

import requests
from huggingface_hub import HfApi

REPO = "hello-test1/en-singing-cc0-pdm-48k"
API = "https://freesound.org/apiv2/search/text/"
FIELDS = "id,name,duration,samplerate,license,username,url,previews,tags,description"
TERMS = ["music", "song", "singing", "instrumental", "jazz", "piano", "guitar", "folk", "rock", "pop",
         "classical", "choir", "hymn", "orchestra", "band", "violin", "flute", "electronic", "ambient",
         "blues", "country", "gospel", "rap", "hip hop", "drum", "melody", "soundtrack", "opera",
         "lullaby", "carol", "anthem", "theme", "tune", "synth", "vocal", "acoustic", "singer", "remix",
         "demo", "loop"]
FILTER = 'license:"Creative Commons 0" samplerate:48000'


def main():
    job = int(os.environ.get("JOB_INDEX", "0"))
    njobs = int(os.environ.get("TOTAL_JOBS", "20"))
    tok = os.environ["FREESOUND_API_KEY"]
    s = requests.Session()
    mine = [t for i, t in enumerate(TERMS) if i % njobs == job]
    print(f"job={job} terms={mine}", flush=True)

    found = {}
    for term in mine:
        page = 1
        while page <= 8:
            params = {"query": term, "token": tok, "page_size": 150, "page": page,
                      "filter": FILTER, "fields": FIELDS}
            for attempt in range(4):
                try:
                    r = s.get(API, params=params, timeout=60)
                    if r.status_code == 200:
                        break
                    time.sleep(5 * (attempt + 1))
                except Exception:
                    time.sleep(5)
            else:
                break
            if r.status_code != 200:
                print("  stop", term, r.status_code, r.text[:100], flush=True)
                break
            d = r.json()
            res = d.get("results") or []
            for x in res:
                found[str(x["id"])] = x
            print(f"  {term} page {page} -> {len(res)} (unique {len(found)})", flush=True)
            if len(res) < 150:
                break
            page += 1
            time.sleep(1.5)
        time.sleep(1.5)

    rows = list(found.values())
    path = f"freesound_part_{job}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    api = HfApi(token=os.environ["HF_TOKEN"])
    for attempt in range(4):
        try:
            api.upload_file(path_or_fileobj=path, path_in_repo=f"_crawl/freesound_part_{job}.jsonl",
                            repo_id=REPO, repo_type="dataset")
            break
        except Exception:
            time.sleep(5 * (attempt + 1))
    print(f"job={job} DONE rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
