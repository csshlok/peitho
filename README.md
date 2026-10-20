# Peitho

Peitho is a local creator archive and evidence search backend. It imports caption and media bundles, transcribes speech, reads text from slides, and assigns tags with source evidence. Keyword and multilingual semantic search return original text with links and source timestamps. The Python sidecar is designed for an Electron main process to launch and supervise.

## Run the demo

Use [uv](https://docs.astral.sh/uv/) and Python 3.13 on Windows. Install the project dependencies and index the included fictional archive.

```powershell
uv sync --python 3.13 --extra media
uv run --no-sync python -m peitho import examples/demo-creator.json
uv run --no-sync python -m peitho search Valeora
```

The sample returns an English sponsorship caption and a Portuguese excerpt at `00:12.400`. Search supports `--creator`, `--source`, `--limit`, and `--json`. The archive defaults to `.peitho/archive.sqlite3`. Pass `--db <path>` before the subcommand to choose another workspace.

## Import local media

Install Tesseract 5 for image OCR. Peitho detects it on `PATH` or in common Windows install locations. Set `PEITHO_TESSERACT` to select another executable. Prepare the pinned local Whisper model and English and Portuguese Tesseract data once. [Tesseract installation](https://tesseract-ocr.github.io/tessdoc/Installation.html)

```powershell
uv run --no-sync python -m peitho prepare-media
```

Media processing uses local files after setup. CPU transcription is the default. For Windows NVIDIA acceleration, use `uv sync --python 3.13 --extra media --extra gpu`, then set `PEITHO_WHISPER_DEVICE=cuda` before running the backend. Set `PEITHO_WHISPER_MODEL` to a compatible local CTranslate2 model directory and `PEITHO_TESSDATA` to a custom OCR data directory. `PEITHO_OCR_LANGUAGES` controls OCR language priority, such as `por+eng` for predominantly Portuguese slides. [Faster Whisper runtime requirements](https://github.com/SYSTRAN/faster-whisper#requirements)

Save a JSON manifest alongside your authorized media. Use a stable post ID, an ISO publication date, and an HTTPS post URL. Attachments use paths relative to the manifest and may have a one-based slide position.

```json
{
  "schema_version": 1,
  "creator": "demo_studio",
  "posts": [
    {
      "id": "campaign-recap",
      "published_on": "2026-11-18",
      "permalink": "https://example.invalid/campaign-recap",
      "post_type": "carousel",
      "caption": "Campaign recap",
      "media": [
        {"kind": "image", "path": "media/cover.png", "slide": 1},
        {"kind": "video", "path": "media/reel.mp4", "slide": 2}
      ]
    }
  ]
}
```

For large archives use `.jsonl` or `.ndjson`. The first line is the JSON object `{"schema_version":1,"creator":"demo_studio"}`. Each following line contains one post object. Imported posts become searchable in batches after validation. Reimporting a stable ID updates the post. Peitho reuses media output when its bytes and the extraction engine are unchanged.

`peitho import` prints the job ID and its final status. Use `peitho job <id> status` to inspect it and `peitho job <id> resume` after installing a missing model or restarting a stopped CLI. A completed job may include individually failed or unavailable attachments. The existing captions stay searchable. The service removes its temporary media copies after a media item finishes and on recovery after a forced stop.

## Tagging and hybrid search

The sidecar tags and indexes committed evidence in the background. Automatic tags cover hashtags, account mentions, and an initial English and Portuguese topic vocabulary. They include exact source offsets. A user can add a custom label or hide an automatic tag. Edits survive reimport under the same creator and post ID.

Prepare the pinned multilingual E5 model once. The download is about 487 MB. Model inference and indexing then run locally. With the sidecar closed, `index` processes existing posts and passages. For setups without the embedding model, `index --tags-only` updates tags.

```powershell
uv sync --python 3.13 --extra media --extra retrieval
uv run --no-sync python -m peitho prepare-retrieval
uv run --no-sync python -m peitho index
uv run --no-sync python -m peitho search 'What moisturizer did they use in colder weather?' --creator demo_studio --mode hybrid
uv run --no-sync python -m peitho search --creator demo_studio --tag topic:sponsorship-disclosure
```

`keyword` is the default. `semantic` ranks passages by meaning, while `hybrid` combines keyword and semantic ranks and returns one passage per post. Hybrid search uses keyword results if the model is unavailable. Explicit semantic search reports the model error. The `matched_span` field uses zero-based Unicode code-point offsets into the original source text when a search result comes from a semantic match. A transcript citation still uses the original segment timing. Semantic matches are evidence candidates for review.

Filter by creator, normalized tag ID, inclusive dates (`--from`, `--to`), source (`--source`), post type (`--post-type`), or known passage language (`--language`). Use a tag alone to browse posts with that tag and matching source evidence. The demo and CLI also run without the retrieval extra for keyword search and tagging.

## Ask a creator question

```powershell
uv run --no-sync python -m peitho ask demo_studio 'Has this creator talked about Valeora?'
```

The response includes the indexed date range, caption and media coverage, and claims with exact quotes, post links, slide numbers, or transcript timestamps. The status is `supported`, `no_match`, or `insufficient_coverage`. Coverage describes the imported archive. The backend checks all returned evidence against the current archive and keeps the original language, negation, and attribution in the cited text. The command also accepts inclusive `--from` and `--to` dates.

The built-in excerpt path works offline with English and Portuguese topic aliases. For model-assisted evidence selection, run a local Ollama server with cloud features disabled (`OLLAMA_NO_CLOUD=1`), pull a local model, and set `PEITHO_ANSWER_MODEL` to its name. The sidecar connects to `127.0.0.1` and uses `PEITHO_ANSWER_PORT` only if you use a port other than `11434`. If the model is unavailable or returns invalid selections, Peitho returns validated excerpts directly. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

## Electron integration

`desktop/sidecar.cjs` exports `startSidecar`. Give it the Python executable, the workspace database path, and the working directory containing the Python package. It creates a per-launch token, starts the sidecar on a random loopback port, verifies the reported process identity, and returns an authenticated request function for Electron main. Call `stop()` to close the sidecar. The rendered app can expose named IPC actions around these operations.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Sidecar liveness |
| `GET /v1/system/identity` | Authenticated launch and archive readiness |
| `GET /v1/openapi.json` | Typed API schema |
| `GET /v1/models` | Local speech and OCR availability |
| `POST /v1/imports` | Queue an absolute path to a local manifest |
| `GET /v1/jobs/{id}` | Durable stage, post counts, and media coverage |
| `POST /v1/jobs/{id}/{action}` | Pause, resume, or cancel |
| `GET /v1/jobs/{id}/media` | Paginated attachment outcomes and diagnostics |
| `GET /v1/creators` | Paginated creator history and media coverage |
| `GET /v1/search` | Evidence search with `q`, `mode`, `creator`, `source_kind`, `tag`, `start`, `end`, `post_type`, `language`, and `limit` |
| `GET /v1/evidence/{id}` | Resolve a passage and its citation |
| `GET /v1/retrieval/status` | Model setup and pending tags, passages, and vectors |
| `GET /v1/posts/{id}/tags` | Tag status, active tags, source quotes, and hidden IDs |
| `PUT /v1/posts/{id}/tags` | Replace edits using `add` for custom labels and `hide` for automatic tag IDs |

## Verify locally

```powershell
uv sync --python 3.13 --extra media --extra retrieval --extra gpu
./scripts/test-backend.ps1
./scripts/test-backend.ps1 -Cuda -Model
./scripts/test-backend.ps1 -Scale
```

The default suite covers the API, CLI, Electron launcher, schema migration, stale evidence, vector and tag recovery, and keyword search during a forced restart in a 10,000-post import. `-Media` adds native CPU speech and OCR checks after media setup. `-Cuda` adds the NVIDIA acceptance test and also runs `-Media`. `-Model` checks the prepared offline E5 model with 20 English and 20 Portuguese queries. `-Scale` runs the on-disk comparison of exact and compressed vector search across 100 creators, 100,000 posts, and one million passages. The synthetic scale fixture uses production-sized vectors and takes several minutes and a few GB of temporary disk. Use `PEITHO_VECTOR_TEST_POSTS` and `PEITHO_VECTOR_TEST_PASSAGES` to set smaller loads.
