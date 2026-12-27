import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from huggingface_hub import HfApi

REPO = "hello-test1/en-singing-cc0-pdm-48k"
BASE = "https://archive.org"
UA = "Mozilla/5.0 (compatible; dataset-builder/1.0)"
TMP = Path(os.environ.get("RUNNER_TEMP", "/tmp"))
WORK = TMP / "work48"
ROWS_LOCAL = TMP / "rows48"
SR = 48000


def split_of(artist):
    h = int(hashlib.md5(str(artist or "").encode("utf-8")).hexdigest()[:8], 16) % 1000
    if h < 10:
        return "test"
    if h < 20:
        return "validation"
    return "train"


def build_chunks(plan):
    chunks = []
    cur, cs = [], 0.0
    for r in plan:
        e = (r.get("length") or 0) or 200.0
        if cur and (cs + e > 4 * 3600 or len(cur) >= 150):
            chunks.append(cur)
            cur, cs = [], 0.0
        cur.append(r)
        cs += e
    if cur:
        chunks.append(cur)
    return chunks


def process_chunk(ds, idx, rows, api, ulock, out_local, run_id):
    prefix = "shard-pdm" if ds == "pdm" else "shard-cc0"
    tarfname = f"{prefix}-{idx:04d}.tar"
    repo_path = f"data/{ds}/{tarfname}"
    tar_path = WORK / tarfname
    wdir = WORK / f"w_{ds}_{idx}"
    wdir.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = UA
    manifest = []
    n_err = 0
    with tarfile.open(tar_path, "w") as tf:
        for r in rows:
            ident = r["item_id"]
            fn = r.get("filename") or ""
            if not fn:
                continue
            sid = "ao_" + hashlib.md5(f"{ident}|{r['track_key']}".encode()).hexdigest()[:12]
            raw = wdir / f"{sid}.raw"
            fl = wdir / f"{sid}.flac"
            try:
                url = f"{BASE}/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(fn)}"
                with s.get(url, stream=True, timeout=(30, 120)) as resp:
                    if resp.status_code != 200:
                        n_err += 1
                        continue
                    with open(raw, "wb") as fh:
                        for b in resp.iter_content(1 << 16):
                            fh.write(b)
                p = subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw),
                     "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "flac", "-sample_fmt", "s32",
                     "-compression_level", "8", str(fl)],
                    capture_output=True, timeout=1200,
                )
                raw.unlink(missing_ok=True)
                if p.returncode != 0 or not fl.exists() or fl.stat().st_size == 0:
                    fl.unlink(missing_ok=True)
                    n_err += 1
                    continue
                src_sr = None
                try:
                    pr = subprocess.run(
                        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                         "stream=sample_rate", "-of", "csv=p=0", url],
                        capture_output=True, text=True, timeout=60,
                    )
                    src_sr = int(pr.stdout.strip().splitlines()[0].split(",")[0])
                except Exception:
                    src_sr = None
                info = sf.info(str(fl))
                dur = info.frames / info.samplerate if info.samplerate else 0
                if dur <= 0:
                    fl.unlink(missing_ok=True)
                    continue
                h = hashlib.sha1()
                with sf.SoundFile(str(fl)) as sfh:
                    while True:
                        buf = sfh.read(1_000_000, dtype="float32")
                        if len(buf) == 0:
                            break
                        if buf.ndim > 1:
                            buf = buf.mean(axis=1)
                        h.update((np.clip(buf, -1, 1) * 32767).astype("<i2").tobytes())
                sha = h.hexdigest()
                fbytes = fl.stat().st_size
                if ds == "pdm":
                    spdx, lname, bucket = "PDM-1.0", "Public Domain Mark 1.0", "pdm"
                else:
                    spdx, lname, bucket = "CC0-1.0", "CC0 1.0 Universal", "cc0"
                row = {
                    "id": sid, "source": "archive_org", "title": r["track_key"],
                    "artist": r.get("artist") or "", "artist_id": r.get("artist") or "",
                    "source_url": f"{BASE}/details/{ident}",
                    "license_spdx": spdx,
                    "license_url": r.get("licenseurl") or "",
                    "license_name": lname,
                    "license_bucket": bucket, "lang": "en",
                    "duration_s": round(dur, 2), "flac_bytes": fbytes, "pcm_sha1": sha,
                    "lyrics_raw": "", "upload_date": r.get("date"), "tags": r.get("subject"),
                    "categories": None, "bpm": None, "ccplus": None, "view_count": None, "like_count": None,
                    "is_dup": False, "dup_of": None, "split": split_of(r.get("artist")),
                    "src_sr": src_sr,
                }
                tf.add(str(fl), arcname=f"{sid}.flac")
                data = json.dumps(row, ensure_ascii=False).encode("utf-8")
                ti = tarfile.TarInfo(name=f"{sid}.json")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
                manifest.append(row)
                fl.unlink(missing_ok=True)
            except Exception:
                raw.unlink(missing_ok=True)
                fl.unlink(missing_ok=True)
                n_err += 1
                continue

    uploaded = False
    if manifest:
        for attempt in range(6):
            try:
                with ulock:
                    api.upload_file(path_or_fileobj=str(tar_path), path_in_repo=repo_path,
                                    repo_id=REPO, repo_type="dataset")
                uploaded = True
                break
            except Exception as e:
                print(f"  upload retry {ds}:{idx} attempt={attempt}: {str(e)[:120]}", flush=True)
                time.sleep(15 * (attempt + 1))
    tar_path.unlink(missing_ok=True)
    shutil.rmtree(wdir, ignore_errors=True)
    print(f"{ds}:{idx} rows={len(manifest)} errs={n_err} uploaded={uploaded}", flush=True)
    return ds, idx, uploaded, manifest


def main():
    job = int(os.environ.get("JOB_INDEX", "0"))
    workers = int(os.environ.get("WORKERS", "1"))
    run_id = os.environ.get("GITHUB_RUN_ID", "0")
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)

    pdm_plan = [json.loads(l) for l in open("pdm_plan.jsonl", encoding="utf-8") if l.strip()]
    cc0_plan = [json.loads(l) for l in open("cc0_plan.jsonl", encoding="utf-8") if l.strip()]
    chunks = {"pdm": build_chunks(pdm_plan), "cc0": build_chunks(cc0_plan)}
    assigns = json.load(open("chunk_assignments_48k.json", encoding="utf-8"))["buckets"][job]

    have = {"pdm": set(), "cc0": set()}
    for f in api.list_repo_files(REPO, repo_type="dataset"):
        if f.startswith("data/pdm/shard-pdm-"):
            have["pdm"].add(int(f.split("shard-pdm-")[-1][:4]))
        elif f.startswith("data/cc0/shard-cc0-"):
            have["cc0"].add(int(f.split("shard-cc0-")[-1][:4]))

    todo = [(ds, idx) for ds, idx in assigns if idx not in have[ds]]
    print(f"job={job} assigned={len(assigns)} todo={len(todo)}", flush=True)

    WORK.mkdir(parents=True, exist_ok=True)
    ROWS_LOCAL.mkdir(parents=True, exist_ok=True)
    ulock = threading.Lock()
    rows_path = ROWS_LOCAL / f"job-{job}-{run_id}.jsonl"
    rows_pushed = {"n": 0}

    def save_rows(manifest):
        if not manifest:
            return
        with rows_path.open("a", encoding="utf-8") as fh:
            for r in manifest:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        for attempt in range(4):
            try:
                with ulock:
                    api.upload_file(path_or_fileobj=str(rows_path),
                                    path_in_repo=f"_rows/job-{job}-{run_id}.jsonl",
                                    repo_id=REPO, repo_type="dataset")
                break
            except Exception:
                time.sleep(3 * (attempt + 1))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for ds, idx in todo:
            futs[ex.submit(process_chunk, ds, idx, chunks[ds][idx], api, ulock,
                           ROWS_LOCAL, run_id)] = (ds, idx)
        ok = fail = 0
        for fut in as_completed(futs):
            try:
                ds, idx, uploaded, manifest = fut.result()
            except Exception as e:
                print("chunk exception:", str(e)[:200], flush=True)
                fail += 1
                continue
            if uploaded:
                save_rows(manifest)
                ok += 1
            else:
                fail += 1
    print(f"job={job} done ok={ok} fail={fail} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
