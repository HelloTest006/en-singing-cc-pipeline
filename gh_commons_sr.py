import json
import os
import time

import requests
from huggingface_hub import HfApi, hf_hub_download

REPO = "hello-test1/en-singing-cc0-pdm-48k"
MW = "https://commons.wikimedia.org/w/api.php"
UA = "en-singing-cc-crawler/1.0 (dataset builder; contact: dataset-builder@example.com)"


def api(s, params, tries=8):
    for a in range(tries):
        try:
            r = s.get(MW, params={**params, "format": "json"}, timeout=60)
            d = r.json()
            if "error" in d:
                time.sleep(4 * (a + 1))
                continue
            return d
        except Exception:
            time.sleep(4 * (a + 1))
    return {}


def find_field(obj, name):
    if isinstance(obj, dict):
        if obj.get("name") == name:
            return obj.get("value")
        for v in obj.values():
            r = find_field(v, name)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for x in obj:
            r = find_field(x, name)
            if r is not None:
                return r
    return None


def main():
    job = int(os.environ.get("JOB_INDEX", "0"))
    njobs = int(os.environ.get("TOTAL_JOBS", "20"))
    api_hf = HfApi(token=os.environ["HF_TOKEN"])
    files = [f for f in api_hf.list_repo_files(REPO, repo_type="dataset")
             if f.startswith("_crawl/commons_part_")]
    uniq = {}
    for f in files:
        p = hf_hub_download(REPO, f, repo_type="dataset", local_dir="commons_parts",
                            token=os.environ["HF_TOKEN"])
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("title"):
                    uniq[r["title"]] = r
    items = list(uniq.values())
    mine = [x for i, x in enumerate(items) if i % njobs == job]
    print(f"job={job} titles_total={len(items)} mine={len(mine)}", flush=True)

    s = requests.Session()
    s.headers["User-Agent"] = UA
    out = []
    for i in range(0, len(mine), 40):
        batch = mine[i:i + 40]
        d = api(s, {"action": "query", "titles": "|".join(x["title"] for x in batch),
                    "prop": "videoinfo", "viprop": "url|size|mime|metadata"})
        pages = d.get("query", {}).get("pages", {})
        for pid, p in pages.items():
            vi = (p.get("videoinfo") or [{}])[0]
            md = vi.get("metadata") or []
            sr = None
            length = None
            for m in md:
                if m.get("name") == "streams":
                    try:
                        v = m.get("value")
                        a = find_field(v, "audio_sample_rate")
                        if a is not None:
                            sr = int(float(a))
                        else:
                            tp = str(find_field(v, "type") or "").lower()
                            if tp == "opus":
                                sr = 48000
                    except Exception:
                        pass
                if m.get("name") == "length":
                    try:
                        length = float(m.get("value"))
                    except Exception:
                        pass
            if length is None and vi.get("duration") is not None:
                try:
                    length = float(vi.get("duration"))
                except Exception:
                    pass
            out.append({"title": p.get("title"), "sr": sr, "duration": length,
                        "url": vi.get("url"), "mime": vi.get("mime"), "size": vi.get("size")})
        time.sleep(1.5)
    print(f"job={job} rows={len(out)} sr48={sum(1 for x in out if x['sr'] == 48000)}", flush=True)

    path = f"commons_sr_part_{job}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    for attempt in range(4):
        try:
            api_hf.upload_file(path_or_fileobj=path, path_in_repo=f"_crawl/commons_sr_part_{job}.jsonl",
                               repo_id=REPO, repo_type="dataset")
            break
        except Exception:
            time.sleep(5 * (attempt + 1))
    print(f"job={job} DONE", flush=True)


if __name__ == "__main__":
    main()
