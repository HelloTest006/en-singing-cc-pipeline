import json
import os
import subprocess
import time

import requests
from huggingface_hub import HfApi

REPO = "hello-test1/en-singing-cc0-pdm-48k"
UA = "en-singing-cc-crawler/1.0 (dataset builder; contact: dataset-builder@example.com)"
MW = "https://commons.wikimedia.org/w/api.php"
LICS = {"cc0": "Q6938433", "pdm": "Q7257361"}
TERMS = ["music", "song", "singing", "instrumental", "jazz", "piano", "guitar", "folk", "rock", "pop",
         "classical", "choir", "hymn", "orchestra", "band", "violin", "flute", "electronic", "ambient",
         "blues", "country", "gospel", "rap", "hip hop", "drum", "melody", "soundtrack", "opera",
         "lullaby", "carol", "anthem", "theme", "tune", "synth", "vocal", "acoustic", "singer", "remix",
         "demo", "loop"]

s = requests.Session()
s.headers["User-Agent"] = UA


def api(params, tries=6):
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


def ffprobe(url):
    for attempt in range(4):
        try:
            p = subprocess.run(
                ["ffprobe", "-v", "error", "-user_agent", UA, "-select_streams", "a:0",
                 "-show_entries", "stream=sample_rate,codec_name:format=duration",
                 "-of", "json", url],
                capture_output=True, text=True, timeout=90,
            )
            if p.returncode == 0 and p.stdout.strip():
                d = json.loads(p.stdout)
                st = (d.get("streams") or [{}])[0]
                fm = d.get("format") or {}
                return {
                    "sr": int(st.get("sample_rate")) if st.get("sample_rate") else None,
                    "codec": st.get("codec_name"),
                    "duration": float(fm.get("duration")) if fm.get("duration") else None,
                }
            err = p.stderr.lower()
            if "429" in err or "too many" in err:
                time.sleep(10 * (attempt + 1))
                continue
            return {"err": p.stderr.strip()[:120]}
        except Exception:
            time.sleep(3)
    return {"err": "retries"}


def main():
    job = int(os.environ.get("JOB_INDEX", "0"))
    njobs = int(os.environ.get("TOTAL_JOBS", "20"))
    combos = [(lic, t) for lic in LICS for t in TERMS]
    mine = [c for i, c in enumerate(combos) if i % njobs == job]
    print(f"job={job} combos={mine}", flush=True)

    titles = {}
    for lic, term in mine:
        q = f"filetype:audio haswbstatement:P275={LICS[lic]} {term}"
        d = api({"action": "query", "list": "search", "srsearch": q, "srnamespace": 6, "srlimit": 500})
        got = d.get("query", {}).get("search", [])
        for x in got:
            titles.setdefault(x["title"], lic)
        print(f"  query {(lic, term)} -> {len(got)} titles (total {len(titles)})", flush=True)
        time.sleep(1)

    rows = []
    tl = list(titles.keys())
    for i in range(0, len(tl), 40):
        batch = tl[i:i + 40]
        d = api({"action": "query", "titles": "|".join(batch), "prop": "imageinfo",
                 "iiprop": "url|mime|size|extmetadata"})
        pages = d.get("query", {}).get("pages", {})
        for _, p in pages.items():
            ii = (p.get("imageinfo") or [{}])[0]
            mime = str(ii.get("mime") or "")
            u = ii.get("url")
            if not u or not (mime.startswith("audio/") or mime in ("application/ogg",)):
                continue
            if "midi" in mime:
                continue
            ext = (ii.get("extmetadata") or {})
            lic_short = (ext.get("LicenseShortName") or {}).get("value")
            pr = ffprobe(u)
            rows.append({
                "title": p.get("title"), "url": u, "mime": mime, "size": ii.get("size"),
                "license_short": lic_short, "lic_wd": titles.get(p.get("title")),
                "sr": pr.get("sr"), "codec": pr.get("codec"), "duration": pr.get("duration"),
                "err": pr.get("err"),
            })
            time.sleep(0.4)
        print(f"  probed {min(i+40, len(tl))}/{len(tl)} rows={len(rows)}", flush=True)
        time.sleep(1)

    path = f"commons_part_{job}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    api_hf = HfApi(token=os.environ["HF_TOKEN"])
    for attempt in range(4):
        try:
            api_hf.upload_file(path_or_fileobj=path, path_in_repo=f"_crawl/commons_part_{job}.jsonl",
                               repo_id=REPO, repo_type="dataset")
            break
        except Exception:
            time.sleep(5 * (attempt + 1))
    print(f"job={job} DONE rows={len(rows)} sr48={sum(1 for r in rows if r.get('sr')==48000)}", flush=True)


if __name__ == "__main__":
    main()
