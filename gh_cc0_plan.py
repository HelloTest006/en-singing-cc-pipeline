import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from huggingface_hub import HfApi

REPO = "hello-test1/en-singing-cc0-pdm-48k"
SRC = "archive_harvest_items.jsonl"
AUDIO_FMTS = {"vbr mp3", "mp3", "flac", "ogg vorbis", "64kbps mp3", "128kbps mp3", "256kbps mp3"}
FMT_PRIO = {"flac": 0, "vbr mp3": 1, "256kbps mp3": 2, "128kbps mp3": 3, "mp3": 4, "64kbps mp3": 5, "ogg vorbis": 6}
UA = "Mozilla/5.0 (dataset-builder)"


def one(it):
    ident = it["id"]
    m = None
    for attempt in range(3):
        try:
            r = requests.get(f"https://archive.org/metadata/{ident}", timeout=60, headers={"User-Agent": UA})
            m = r.json()
            break
        except Exception:
            time.sleep(1 + attempt)
    if m is None:
        return []
    md = m.get("metadata", {}) or {}
    lic = md.get("licenseurl") or ""
    if "/publicdomain/zero/" not in lic.lower():
        return []
    creator = md.get("creator")
    artist = "; ".join(map(str, creator)) if isinstance(creator, list) else (str(creator) if creator else "")
    date = md.get("date") or md.get("publicdate")
    subject = md.get("subject")
    subj = "; ".join(map(str, subject)) if isinstance(subject, list) else (str(subject) if subject else "")
    files = [f for f in (m.get("files", []) or []) if str(f.get("format", "")).lower() in AUDIO_FMTS]
    best = {}
    for f in files:
        nm = f.get("name") or ""
        stem = nm.rsplit(".", 1)[0] if "." in nm else nm
        key = f.get("title") or stem
        fmt = str(f.get("format", "")).lower()
        try:
            ln = float(f.get("length", 0) or 0)
        except (TypeError, ValueError):
            ln = 0.0
        prio = FMT_PRIO.get(fmt, 9)
        if key not in best or prio < best[key][0]:
            best[key] = (prio, ln, f)
    out = []
    for key, (prio, ln, f) in best.items():
        out.append({
            "item_id": ident, "track_key": str(key)[:300], "filename": f.get("name"),
            "length": ln, "artist": artist, "date": str(date)[:40] if date else None,
            "subject": subj[:500], "licenseurl": lic,
        })
    return out


def main():
    job = int(os.environ.get("JOB_INDEX", "0"))
    njobs = int(os.environ.get("TOTAL_JOBS", "20"))
    items = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
    items = [r for r in items if r.get("lic") == "cc0"]
    mine = [it for i, it in enumerate(items) if i % njobs == job]
    print(f"job={job} total_cc0_items={len(items)} mine={len(mine)}", flush=True)

    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, res in enumerate(ex.map(one, mine), 1):
            rows.extend(res)
            if i % 500 == 0:
                print(f"  {i}/{len(mine)} rows={len(rows)} {time.time()-t0:.0f}s", flush=True)

    out = f"cc0_part_{job}.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    api = HfApi(token=os.environ["HF_TOKEN"])
    for attempt in range(4):
        try:
            api.upload_file(path_or_fileobj=out, path_in_repo=f"_plan/cc0_part_{job}.jsonl",
                            repo_id=REPO, repo_type="dataset")
            break
        except Exception:
            time.sleep(5 * (attempt + 1))
    print(f"job={job} DONE rows={len(rows)} hours_est={sum(r['length'] for r in rows)/3600:.1f}", flush=True)


if __name__ == "__main__":
    main()
