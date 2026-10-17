import argparse
import json
import os
import sqlite3
from datetime import date
from pathlib import Path
from uuid import uuid4

from .archive import run_import
from .embeddings import prepare_retrieval
from .enrichment import Enrichment
from .jobs import JobRunner, workspace_writer
from .media import prepare_media
from .questions import Questions
from .retrieval import Retrieval, Scope
from .review import Profile, ProfileUpdate, ReviewAction, Reviews
from .store import Store
from .tags import tag_batch


def format_timestamp(milliseconds: int) -> str:
    minutes, seconds = divmod(milliseconds // 1000, 60)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds % 1000:03d}"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="peitho", description="Search creator evidence locally."
    )
    parser.add_argument("--db", type=Path, default=Path(".peitho/archive.sqlite3"))
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser(
        "import", help="Index posts and local media from a JSON or JSON Lines manifest."
    )
    importer.add_argument("manifest", type=Path)
    instagram = commands.add_parser(
        "import-instagram", help="Import posts from a public Instagram profile link."
    )
    instagram.add_argument("profile")
    instagram.add_argument("--limit", type=int, default=12)
    instagram.add_argument("--captions-only", action="store_true")
    finder = commands.add_parser(
        "search", help="Find matching captions, transcripts, and image text."
    )
    finder.add_argument("query", nargs="?", default="")
    finder.add_argument("--creator", help="Limit results to one creator handle.")
    finder.add_argument("--limit", type=int, default=10)
    finder.add_argument(
        "--source", choices=("caption", "transcript", "ocr", "disclosure")
    )
    finder.add_argument(
        "--mode", choices=("keyword", "semantic", "hybrid"), default="keyword"
    )
    finder.add_argument("--tag", help="Limit results to a normalized post tag ID.")
    finder.add_argument("--from", dest="start", type=date.fromisoformat)
    finder.add_argument("--to", dest="end", type=date.fromisoformat)
    finder.add_argument("--post-type")
    finder.add_argument("--language")
    finder.add_argument("--json", action="store_true")
    asker = commands.add_parser(
        "ask", help="Answer a creator question with scoped archive evidence."
    )
    asker.add_argument("creator")
    asker.add_argument("question")
    asker.add_argument("--from", dest="start", type=date.fromisoformat)
    asker.add_argument("--to", dest="end", type=date.fromisoformat)
    vetting = commands.add_parser(
        "vetting", help="Manage brand profiles and review findings."
    )
    actions = vetting.add_subparsers(dest="vetting_action", required=True)
    new_profile = actions.add_parser("create-profile")
    new_profile.add_argument("file", type=Path)
    update_profile = actions.add_parser("update-profile")
    update_profile.add_argument("profile_id")
    update_profile.add_argument("file", type=Path)
    profile_info = actions.add_parser("profile")
    profile_info.add_argument("profile_id")
    findings = actions.add_parser("findings")
    findings.add_argument("profile_id")
    findings.add_argument("--creator")
    findings.add_argument("--after", type=int, default=0)
    findings.add_argument("--limit", type=int, default=50)
    review = actions.add_parser("review")
    review.add_argument("finding_id")
    review.add_argument("file", type=Path)
    actions.add_parser(
        "index", help="Finish pending finding scans in a closed workspace."
    )
    job = commands.add_parser("job", help="Inspect or control a persisted import.")
    job.add_argument("id")
    job.add_argument(
        "action",
        choices=("status", "pause", "resume", "cancel"),
        default="status",
        nargs="?",
    )
    sidecar = commands.add_parser(
        "serve", help="Start the authenticated local sidecar on an ephemeral port."
    )
    sidecar.add_argument("--parent-pipe", action="store_true", help=argparse.SUPPRESS)
    setup = commands.add_parser(
        "prepare-media", help="Download the pinned offline Whisper and OCR data."
    )
    setup.add_argument("--ocr-only", action="store_true")
    commands.add_parser(
        "prepare-retrieval", help="Download the pinned offline search model."
    )
    indexer = commands.add_parser(
        "index", help="Update derived tags and search vectors in a closed workspace."
    )
    indexer.add_argument("--tags-only", action="store_true")
    args = parser.parse_args()
    store = Store(args.db)

    try:
        if args.command == "serve":
            from .api import serve

            serve(
                store,
                os.environ.get("PEITHO_API_TOKEN", ""),
                os.environ.get("PEITHO_LAUNCH_ID") or uuid4().hex,
                parent_pipe=args.parent_pipe,
            )
            return
        if args.command == "prepare-media":
            prepare_media(store.database.parent / "models", ocr_only=args.ocr_only)
            return
        if args.command == "prepare-retrieval":
            prepare_retrieval(store.database.parent / "models")
            return
        if args.command == "index":
            with workspace_writer(store):
                store.initialize()
                derived = Enrichment(store)
                while tag_batch(store):
                    pass
                if not args.tags_only:
                    key = derived.model.identity()
                    derived.vectors.recover()
                    while derived.embed_batch(key):
                        pass
                    derived.vectors.build(key)
                    while derived.prune(key):
                        pass
                print(json.dumps(derived.status()))
            return
        if args.command in {"job", "import", "import-instagram"}:
            show_job(args, store, parser)
            return
        if args.command == "ask":
            answer = Questions(store, Retrieval(store)).ask(
                args.creator, args.question, args.start, args.end
            )
            print(json.dumps(answer))
            return
        if args.command == "vetting":
            print(json.dumps(vetting_command(args, store)))
            return
        scope = Scope(
            creator=args.creator,
            source_kind=args.source,
            tag=args.tag,
            start=args.start,
            end=args.end,
            post_type=args.post_type,
            language=args.language,
        )
        results = Retrieval(store).find(
            args.query, mode=args.mode, limit=args.limit, scope=scope
        )
    except (
        ImportError,
        LookupError,
        OSError,
        RuntimeError,
        ValueError,
        sqlite3.Error,
    ) as error:
        parser.exit(1, f"peitho: {error}\n")

    if args.json:
        print(json.dumps(results))
        return
    if not results:
        print("No matching evidence in the indexed posts.")
    for result in results:
        timestamp = result["start_ms"]
        source = {
            "caption": "Caption",
            "ocr": "On-image text",
            "disclosure": "Imported partnership label",
            "transcript": "Transcript",
        }[result["source_kind"]]
        if result["slide"] is not None:
            source += f" on slide {result['slide']}"
        if timestamp is not None:
            source += f" at {format_timestamp(timestamp)}"
        print(f"@{result['creator']} | {result['published_on']} | {source}")
        print(result["text"])
        print(f"{result['permalink']}\n")


def show_job(args, store: Store, parser) -> None:
    runner = JobRunner(store)
    if args.command == "job" and args.action == "status":
        print(json.dumps(runner.status(args.id)))
        return
    with workspace_writer(store):
        store.initialize()
        runner.recover()
        if args.command in {"import", "import-instagram"}:
            job_id = (
                runner.queue(args.manifest)
                if args.command == "import"
                else runner.queue_instagram(
                    args.profile, args.limit, download_media=not args.captions_only
                )
            )
            print(f"Import job {job_id}", flush=True)
            result = run_import(runner, job_id)
        else:
            result = runner.change(args.id, args.action)
            if args.action == "resume":
                result = run_import(runner, args.id)
            else:
                runner.cleanup()
    if (
        args.command in {"import", "import-instagram"}
        and result["status"] == "completed"
    ):
        print(f"Indexed {result['published_posts']} posts for @{result['creator']}.")
    print(json.dumps(result))
    if result["status"] in {"failed", "blocked"}:
        parser.exit(1, f"peitho: {result['error']}\n")


def vetting_command(args, store):
    reviews = Reviews(store)
    action = args.vetting_action
    if action == "profile":
        return reviews.profile(args.profile_id)
    if action == "findings":
        if not 1 <= args.limit <= 100 or not 0 <= args.after < 2**63:
            raise ValueError("Invalid findings limit or cursor.")
        return reviews.list(args.profile_id, args.creator, args.after, args.limit)
    with workspace_writer(store):
        store.initialize()
        if action == "index":
            while reviews.step():
                pass
            return {"status": "complete"}
        with args.file.open("rb") as source:
            payload = source.read(256 * 1024 + 1)
        if len(payload) > 256 * 1024:
            raise ValueError("Vetting JSON input exceeds 256 KiB.")
        payload = payload.decode("utf-8-sig")
        if action == "create-profile":
            return reviews.save_profile(Profile.model_validate_json(payload))
        if action == "update-profile":
            return reviews.save_profile(
                ProfileUpdate.model_validate_json(payload), args.profile_id
            )
        return reviews.perform(
            args.finding_id, ReviewAction.model_validate_json(payload)
        )


if __name__ == "__main__":
    main()
