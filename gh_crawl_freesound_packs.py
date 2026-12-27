import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from huggingface_hub import HfApi

REPO = "hello-test1/en-singing-cc0-pdm-48k"
API = "https://freesound.org/apiv2"
TMP = Path(os.environ.get("RUNNER_TEMP", "/tmp"))
WORK = TMP / "fs_work"
ROWS_LOCAL = TMP / "fs_rows"
SR = 48000
TERMS = ["music", "song", "singing", "instrumental", "jazz", "piano", "guitar", "folk", "rock", "pop",
         "classical", "choir", "hymn", "orchestra", "band", "violin", "flute", "electronic", "ambient",
         "blues", "country", "gospel", "rap", "hip hop", "drum", "melody", "soundtrack", "opera",
         "lullaby", "carol", "anthem", "theme", "tune", "synth", "vocal", "acoustic", "singer", "remix",
         "demo", "loop"]
FILTER = 'license:"Creative Commons 0" samplerate:48000'
MAX_PACKS_PER_JOB = int(os.environ.get("MAX_PACKS", "25"))


def split_of(artist):
    h = int(hashlib.md5(str(artist or "").encode("utf-8")).hexdigest()[:8], 16) % 1000
    if h < 10:
        return "test"
    if h < 20:
        return "validation"
    return "train"


def main():
    job = int(os.environ.get("JOB_INDEX", "0"))
    njobs = int(os.environ.get("TOTAL_JOBS", "20"))
    tok = os.environ["FREESOUND_API_KEY"]
    bear = os.environ.get("FREESOUND_ACCESS_TOKEN", "")
    api = HfApi(token=os.environ["HF_TOKEN"])
    s = requests.Session()
    run_id = os.environ.get("GITHUB_RUN_ID", "0")

    mine = [t for i, t in enumerate(TERMS) if i % njobs == job]
    print(f"job={job} terms={mine}", flush=True)

    packs = set()
    for term in mine:
        for page in (1, 2, 3):
            r = s.get(f"{API}/search/text/", params={
                "query": term, "token": tok, "page_size": 150, "page": page, "group_by_pack": 1,
                "filter": FILTER, "fields": "id,name,pack,n_from_same_pack"}, timeout=60)
            if r.status_code != 200:
                time.sleep(5)
                break
            res = r.json().get("results") or []
            for x in res:
                if x.get("pack"):
                    packs.add(x["pack"].rstrip("/").split("/")[-1])
            if len(res) < 150:
                break
            time.sleep(1)
    packs = sorted(packs)[:MAX_PACKS_PER_JOB]
    print(f"job={job} packs={len(packs)}", flush=True)

    WORK.mkdir(parents=True, exist_ok=True)
    ROWS_LOCAL.mkdir(parents=True, exist_ok=True)
    rowspath = ROWS_LOCAL / f"fs_job-{job}-{run_id}.jsonl"
    rows_lock = threading.Lock()

    def push_rows(rows):
        with rows_lock:
            with rowspath.open("a", encoding="utf-8") as fh:
                for x in rows:
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            for attempt in range(4):
                try:
                    api.upload_file(path_or_fileobj=str(rowspath), path_in_repo=f"_rows/fs_job-{job}-{run_id}.jsonl",
                                    repo_id=REPO, repo_type="dataset")
                    break
                except Exception:
                    time.sleep(4 * (attempt + 1))

    for pid in packs:
        # pack sounds metadata
        cand = {}
        page = 1
        while True:
            r = s.get(f"{API}/packs/{pid}/sounds/", params={
                "token": tok, "page_size": 150, "page": page,
                "fields": "id,name,duration,samplerate,license,type,username"}, timeout=60)
            if r.status_code != 200:
                break
            d = r.json()
            for x in d.get("results") or []:
                lic = (x.get("license") or "").lower()
                if "publicdomain/zero" not in lic:
                    continue
                if (x.get("samplerate") or 0) < 48000:
                    continue
                if (x.get("duration") or 0) < 15:
                    continue
                cand[str(x["id"])] = x
            if not d.get("next"):
                break
            page += 1
            time.sleep(0.5)
        if not cand:
            print(f"pack {pid}: no candidates", flush=True)
            continue

        # download pack zip (single request)
        zr = None
        for attempt in range(4):
            try:
                zr = s.get(f"{API}/packs/{pid}/download/", headers={"Authorization": "Bearer " + bear},
                           timeout=600)
                if zr.status_code == 200:
                    break
                time.sleep(5 * (attempt + 1))
            except Exception:
                time.sleep(5)
        if zr is None or zr.status_code != 200:
            print(f"pack {pid}: zip fail {getattr(zr,'status_code',None)}", flush=True)
            continue

        wdir = WORK / f"p{pid}"
        wdir.mkdir(parents=True, exist_ok=True)
        tar_path = WORK / f"shard-fs-{pid}.tar"
        manifest = []
        try:
            z = zipfile.ZipFile(io.BytesIO(zr.content))
            names = z.namelist()
            with tarfile.open(tar_path, "w") as tf:
                for nm in names:
                    sid = nm.split("__")[0]
                    if sid not in cand or "__" not in nm:
                        continue
                    meta = cand[sid]
                    raw = wdir / nm.split("/")[-1]
                    fl = wdir / f"fs_{sid}.flac"
                    with open(raw, "wb") as fh:
                        fh.write(z.read(nm))
                    p = subprocess.run(
                        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw),
                         "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "flac", "-sample_fmt", "s32",
                         "-compression_level", "8", str(fl)],
                        capture_output=True, timeout=1200,
                    )
                    raw.unlink(missing_ok=True)
                    if p.returncode != 0 or not fl.exists() or fl.stat().st_size == 0:
                        fl.unlink(missing_ok=True)
                        continue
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
                    row = {
                        "id": f"fs_{sid}", "source": "freesound", "title": meta.get("name"),
                        "artist": meta.get("username") or "", "artist_id": meta.get("username") or "",
                        "source_url": f"https://freesound.org/people/{meta.get('username')}/sounds/{sid}/",
                        "license_spdx": "CC0-1.0", "license_url": meta.get("license") or "",
                        "license_name": "CC0 1.0 Universal", "license_bucket": "cc0", "lang": "en",
                        "duration_s": round(dur, 2), "flac_bytes": fl.stat().st_size, "pcm_sha1": h.hexdigest(),
                        "lyrics_raw": "", "upload_date": None, "tags": None,
                        "categories": None, "bpm": None, "ccplus": None, "view_count": None, "like_count": None,
                        "is_dup": False, "dup_of": None, "split": split_of(meta.get("username")),
                        "src_sr": int(meta.get("samplerate") or 48000),
                    }
                    tf.add(str(fl), arcname=f"fs_{sid}.flac")
                    data = json.dumps(row, ensure_ascii=False).encode("utf-8")
                    ti = tarfile.TarInfo(name=f"fs_{sid}.json")
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
                    manifest.append(row)
                    fl.unlink(missing_ok=True)
        except Exception as e:
            print(f"pack {pid} err {str(e)[:120]}", flush=True)

        if manifest:
            ok = False
            for attempt in range(4):
                try:
                    api.upload_file(path_or_fileobj=str(tar_path), path_in_repo=f"data/cc0/shard-fs-{pid}.tar",
                                    repo_id=REPO, repo_type="dataset")
                    ok = True
                    break
                except Exception:
                    time.sleep(5 * (attempt + 1))
            if ok:
                push_rows(manifest)
            print(f"pack {pid}: rows={len(manifest)} uploaded={ok}", flush=True)
        else:
            print(f"pack {pid}: no rows", flush=True)
        tar_path.unlink(missing_ok=True)
        shutil.rmtree(wdir, ignore_errors=True)
        time.sleep(1)
    print(f"job={job} DONE", flush=True)


if __name__ == "__main__":
    main()
