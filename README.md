# en-singing-cc dataset build pipeline (PDM streaming)

This repository contains the streaming pipeline that builds the archive.org
Public Domain Mark (PDM) portion of the Hugging Face dataset
[`hello-test1/en-singing-cc`](https://huggingface.co/datasets/hello-test1/en-singing-cc).

## What it does

- `pdm_plan.jsonl` — track-level plan for English music-ish PDM items from
  Internet Archive (`audio_music` collection): item id, track title, file name,
  artist/creator, date, subject, license URL, length.
- `gh_pdm_stream.py` — takes the plan, groups tracks into ~4 h chunks
  (`build_chunks`), filters out shards already uploaded, downloads each source
  file from archive.org, transcodes to 24 kHz mono 16-bit FLAC, builds a
  WebDataset tar shard (`<id>.flac` + `<id>.json` with license/attribution
  metadata), and uploads it to the dataset repo under
  `data/permissive/pdm/shard-pdm-XXXX.tar`.
- `chunk_assignments.json` — balanced assignment of chunk indices to 20 matrix
  jobs (per-estimated-duration LPT bin packing).
- `.github/workflows/pdm.yml` — runs the 20 matrix jobs (4 workers each) on
  `workflow_dispatch`; each job resumes automatically (skips shards already in
  the dataset repo).

## Output layout in the dataset repo

```
data/permissive/pdm/shard-pdm-XXXX.tar   # <id>.flac + <id>.json
_pdm_rows/job-N.jsonl                    # manifest rows produced by job N
```

## License

The dataset samples are Public Domain Mark 1.0 (archive.org metadata). Code in
this repo is provided under the MIT license.
