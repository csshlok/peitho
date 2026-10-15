# Peitho

Peitho is a local creator archive and evidence search backend. It imports caption and media bundles, transcribes speech, reads text from slides, and returns matching quotes with links and source timestamps. The Python sidecar is designed for an Electron main process to launch and supervise.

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
| `GET /v1/search` | Keyword search by `q`, optionally filtered by `creator` or `source_kind` |
| `GET /v1/evidence/{id}` | Resolve a passage and its citation |

## Verify locally

```powershell
uv run --no-sync python -m pytest -q -s
node --test desktop/sidecar.test.cjs
```

The default suite includes a generated 10,000-post archive, keyword search during ingest, and a forced backend restart. To run the Windows-native media acceptance checks after setup, set `PEITHO_RUN_MEDIA_TESTS=1` before running pytest. Also set `PEITHO_RUN_CUDA_TESTS=1` to exercise an actual NVIDIA run with the GPU dependencies installed.
