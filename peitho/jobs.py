from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

from .instagram import (
    POST_LIMIT,
    InstagramError,
    PublicInstagram,
    collect,
    profile_handle,
)
from .manifest import Post, media_path, prepare_snapshot, read_batch, validation_message
from .media import Extraction, LocalMedia, MediaError, MediaInterrupted, stage_media
from .store import Store, add_passages, media_slot, now, post_identity

BATCH_SIZE = 128
TERMINAL = {"cancelled", "failed", "completed"}
LOG = logging.getLogger(__name__)
SNAPSHOT_NAME = re.compile(r"job-([0-9a-f]{32})\.(jsonl|part)")
MEDIA_NAME = re.compile(r"media-[0-9a-f]{32}\.[a-z0-9]+")
INSTAGRAM_NAME = re.compile(r"instagram-([0-9a-f]{32})")


class JobConflict(ValueError):
    pass


def remove_temporary(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        LOG.warning("A temporary import file is still in use. Cleanup will retry.")


@contextmanager
def workspace_writer(store: Store):
    """Hold the workspace's exclusive writer lock until the process stops its worker."""
    store.database.parent.mkdir(parents=True, exist_ok=True)
    lock = store.database.with_name(f"{store.database.name}.lock")
    with lock.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            # Windows can release the previous process's byte-range lock shortly after a kill.
            deadline = time.monotonic() + 1.0
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if time.monotonic() >= deadline:
                        raise JobConflict(
                            "This archive is already open for writing. Use the running Peitho API."
                        ) from error
                    time.sleep(0.05)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            return
        try:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise JobConflict(
                "This archive is already open for writing. Use the running Peitho API."
            ) from error
        yield


class JobRunner:
    def __init__(
        self, store: Store, media=None, *, batch_size: int = BATCH_SIZE, instagram=None
    ):
        self.store = store
        self.media = (
            media if media is not None else LocalMedia(store.database.parent / "models")
        )
        self.instagram = PublicInstagram() if instagram is None else instagram
        self.batch_size = max(1, min(batch_size, BATCH_SIZE))
        self.stopping = Event()
        self.wake = Event()
        self.worker: Thread | None = None

    def recover(self) -> None:
        with self.store.connect() as connection:
            running = connection.execute(
                "SELECT id FROM jobs WHERE status='running'"
            ).fetchall()
            for job in running:
                if not self.apply_action(connection, job["id"]):
                    connection.execute(
                        "UPDATE jobs SET status='queued', updated_at=? WHERE id=?",
                        (now(), job["id"]),
                    )
            live = {
                row[0]
                for row in connection.execute(
                    "SELECT id FROM jobs WHERE stage='validate' AND status IN ('queued','paused')"
                )
            }
        self.clean_files(live)

    def clean_files(self, active_snapshots: set[str]) -> None:
        with self.store.connect(read_only=True) as connection:
            active_instagram = {
                row[0]
                for row in connection.execute("""
                    SELECT j.id FROM jobs j JOIN instagram_imports i ON i.job_id=j.id
                    WHERE j.status IN ('queued','running','paused','blocked')
                """)
            }
        for path in self.store.work.iterdir():
            match = SNAPSHOT_NAME.fullmatch(path.name)
            if (match and match[1] not in active_snapshots) or MEDIA_NAME.fullmatch(
                path.name
            ):
                remove_temporary(path)
            instagram = INSTAGRAM_NAME.fullmatch(path.name)
            if (
                instagram
                and instagram[1] not in active_instagram
                and path.is_dir()
                and path.resolve() == path
            ):
                try:
                    for entry in path.iterdir():
                        if entry.is_file() or entry.is_symlink():
                            remove_temporary(entry)
                    path.rmdir()
                except OSError:
                    LOG.debug(
                        "A temporary Instagram bundle will be cleaned up again later."
                    )

    def start(self) -> None:
        self.recover()
        self.worker = Thread(target=self.run, daemon=True, name="peitho-imports")
        self.worker.start()

    def stop(self) -> None:
        self.stopping.set()
        self.wake.set()
        if self.worker:
            self.worker.join()

    def queue(self, source: Path) -> str:
        source = source.resolve(strict=True)
        if (
            source.suffix.lower() not in {".json", ".jsonl", ".ndjson"}
            or not source.is_file()
        ):
            raise ValueError("select a local .json, .jsonl, or .ndjson manifest")
        job_id = uuid4().hex
        with self.store.connect() as connection:
            connection.execute(
                "INSERT INTO jobs (id, manifest, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (job_id, str(source), now(), now()),
            )
        self.wake.set()
        return job_id

    def queue_instagram(
        self, profile: str, limit: int = 12, *, download_media: bool = True
    ) -> str:
        handle = profile_handle(profile)
        if not 1 <= limit <= POST_LIMIT:
            raise ValueError(f"Select between 1 and {POST_LIMIT} visible posts.")
        job_id = uuid4().hex
        manifest = self.store.work / f"instagram-{job_id}" / "profile.jsonl"
        with self.store.connect() as connection:
            connection.execute(
                """
                INSERT INTO jobs (id, manifest, creator, stage, created_at, updated_at)
                VALUES (?, ?, ?, 'fetch', ?, ?)
            """,
                (job_id, str(manifest), handle, now(), now()),
            )
            connection.execute(
                "INSERT INTO instagram_imports(job_id,post_limit,download_media) VALUES(?,?,?)",
                (job_id, limit, int(download_media)),
            )
        self.wake.set()
        return job_id

    def status(self, job_id: str) -> dict:
        with self.store.connect(read_only=True) as connection:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT * FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if row is None:
                raise LookupError("Import job could not be found.")
            counts = (
                json.loads(row["media_summary"])
                if row["media_summary"]
                else self.media_counts(connection, job_id)
            )
            source = None
            if connection.execute("PRAGMA user_version").fetchone()[0] >= 4:
                source = connection.execute(
                    "SELECT coverage FROM instagram_imports WHERE job_id=?", (job_id,)
                ).fetchone()
        response = {
            key: row[key]
            for key in (
                "id",
                "status",
                "stage",
                "creator",
                "total_posts",
                "published_posts",
                "error_code",
                "error",
                "requested_action",
                "created_at",
                "updated_at",
            )
        }
        if source and source["coverage"]:
            response["source"] = json.loads(source["coverage"])
        return {**response, "media": counts}

    def list_media(self, job_id: str, after: int, limit: int) -> list[dict]:
        with self.store.connect(read_only=True) as connection:
            if not connection.execute(
                "SELECT 1 FROM jobs WHERE id=?", (job_id,)
            ).fetchone():
                raise LookupError("Import job could not be found.")
            return [
                dict(row)
                for row in connection.execute(
                    """
                SELECT media.id, posts.public_id AS post_id, media.kind, media.slide, media.status,
                       media.error_code, media.error, media.duration_ms, media.language,
                       media.confidence, media.engine, media.digest
                FROM media JOIN posts ON posts.id=media.post_id
                WHERE media.job_id=? AND media.id>? ORDER BY media.id LIMIT ?
            """,
                    (job_id, after, limit),
                )
            ]

    @staticmethod
    def media_counts(connection, job_id: str) -> dict[str, int]:
        counts = {
            row[0]: row[1]
            for row in connection.execute(
                """
            SELECT status, COUNT(*) FROM media WHERE job_id=? GROUP BY status
        """,
                (job_id,),
            )
        }
        return {"total": sum(counts.values()), **counts}

    def change(self, job_id: str, action: str) -> dict:
        with self.store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if row is None:
                raise LookupError("Import job could not be found.")
            status = row["status"]
            if action == "resume" and status in {"paused", "blocked"}:
                connection.execute(
                    "UPDATE media SET status='pending', error=NULL, error_code=NULL WHERE job_id=? AND status='blocked'",
                    (job_id,),
                )
                connection.execute(
                    """
                    UPDATE jobs SET status='queued', requested_action=NULL, error=NULL, error_code=NULL, updated_at=? WHERE id=?
                """,
                    (now(), job_id),
                )
            elif action == "pause" and status in {"queued", "running", "paused"}:
                connection.execute(
                    """
                    UPDATE jobs SET requested_action='pause', updated_at=? WHERE id=? AND requested_action IS NULL
                """,
                    (now(), job_id),
                )
                if status != "running":
                    self.apply_action(connection, job_id)
            elif action == "cancel" and status not in TERMINAL:
                connection.execute(
                    "UPDATE jobs SET requested_action='cancel', updated_at=? WHERE id=?",
                    (now(), job_id),
                )
                if status != "running":
                    self.apply_action(connection, job_id)
            else:
                raise JobConflict(f"Cannot {action} an import in the {status} state.")
        self.wake.set()
        return self.status(job_id)

    def apply_action(self, connection, job_id: str) -> bool:
        row = connection.execute(
            "SELECT requested_action FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if row["requested_action"] == "pause":
            connection.execute(
                "UPDATE jobs SET status='paused', requested_action=NULL, updated_at=? WHERE id=?",
                (now(), job_id),
            )
            return True
        if row["requested_action"] == "cancel":
            connection.execute(
                "UPDATE media SET status='cancelled' WHERE job_id=? AND status IN ('pending','blocked')",
                (job_id,),
            )
            self.finish(connection, job_id, "cancelled")
            return True
        return False

    def finish(
        self,
        connection,
        job_id: str,
        status: str,
        code: str | None = None,
        error: str | None = None,
    ):
        summary = (
            json.dumps(self.media_counts(connection, job_id))
            if status in TERMINAL
            else None
        )
        connection.execute(
            """
            UPDATE jobs SET status=?, error_code=?, error=?, media_summary=?, requested_action=NULL, updated_at=? WHERE id=?
        """,
            (status, code, error, summary, now(), job_id),
        )

    def run(self) -> None:
        next_cleanup = 0.0
        while not self.stopping.is_set():
            try:
                if self.step():
                    continue
                if time.monotonic() >= next_cleanup:
                    self.cleanup()
                    next_cleanup = time.monotonic() + 5
            except sqlite3.Error:
                LOG.warning("Archive worker will retry after a storage error.")
            self.wake.wait(0.2)
            self.wake.clear()

    def step(self) -> bool:
        with self.store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            job = connection.execute("""
                SELECT j.* FROM jobs j WHERE j.status IN ('queued','running')
                AND (j.stage='validate' OR NOT EXISTS (
                    SELECT 1 FROM jobs older WHERE older.rowid<j.rowid
                    AND ((older.creator=j.creator AND older.status IN ('queued','running','paused'))
                        OR (older.creator IS NULL AND older.status IN ('queued','running')))
                )) ORDER BY j.rowid LIMIT 1
            """).fetchone()
            if job is None:
                return False
            if self.apply_action(connection, job["id"]):
                return True
            if job["status"] == "queued":
                connection.execute(
                    "UPDATE jobs SET status='running', updated_at=? WHERE id=?",
                    (now(), job["id"]),
                )
        handler = {
            "fetch": self.fetch_instagram,
            "validate": self.validate,
            "publish": self.publish,
            "media": self.process_media,
        }[job["stage"]]
        try:
            handler(job)
        except MediaInterrupted:
            # The next step or process startup applies any persisted cancel/pause request.
            pass
        except InstagramError as error:
            with self.store.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if not self.apply_action(connection, job["id"]):
                    self.finish(
                        connection,
                        job["id"],
                        "blocked" if error.retryable else "failed",
                        error.code,
                        str(error),
                    )
        except (ValueError, OSError, sqlite3.IntegrityError) as error:
            code = "invalid_manifest" if job["stage"] == "validate" else "archive_error"
            detail = (
                validation_message(error)
                if isinstance(error, ValueError)
                else "The archive or manifest could not be read or written."
            )
            with self.store.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if not self.apply_action(connection, job["id"]):
                    self.finish(connection, job["id"], "failed", code, detail)
        except sqlite3.Error:
            raise
        except Exception as error:  # noqa: BLE001
            LOG.warning("An import stage raised %s", type(error).__name__)
            with self.store.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if not self.apply_action(connection, job["id"]):
                    self.finish(
                        connection,
                        job["id"],
                        "failed",
                        "import_error",
                        "The import stopped on an unexpected error.",
                    )
        return True

    def fetch_instagram(self, job):
        with self.store.connect(read_only=True) as connection:
            source = connection.execute(
                "SELECT * FROM instagram_imports WHERE job_id=?", (job["id"],)
            ).fetchone()
        folder = Path(job["manifest"]).parent
        folder.mkdir(exist_ok=True)
        if folder.resolve() != folder:
            raise ValueError(
                "The Instagram staging folder must stay inside the workspace."
            )
        interrupted = self.interrupted(job["id"])
        coverage = collect(
            self.instagram,
            job["creator"],
            folder,
            source["post_limit"],
            source["download_media"],
            interrupted,
        )
        with self.store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if self.apply_action(connection, job["id"]):
                return
            connection.execute(
                "UPDATE instagram_imports SET coverage=? WHERE job_id=?",
                (json.dumps(coverage), job["id"]),
            )
            connection.execute(
                "UPDATE jobs SET stage='validate', updated_at=? WHERE id=?",
                (now(), job["id"]),
            )

    def interrupted(self, job_id: str):
        next_check = 0.0
        action = False

        def check() -> bool:
            nonlocal next_check, action
            if self.stopping.is_set():
                return True
            if time.monotonic() >= next_check:
                with self.store.connect(read_only=True) as connection:
                    action = bool(
                        connection.execute(
                            "SELECT requested_action FROM jobs WHERE id=?", (job_id,)
                        ).fetchone()[0]
                    )
                next_check = time.monotonic() + 0.15
            return action

        return check

    def validate(self, job) -> None:
        source = Path(job["manifest"])
        snapshot = self.store.work / f"job-{job['id']}.jsonl"
        if not prepare_snapshot(source, snapshot, self.interrupted(job["id"])):
            return
        creator, posts, offset, finished = read_batch(
            snapshot,
            source.parent,
            job["byte_offset"],
            job["total_posts"],
            self.batch_size,
        )
        with self.store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if self.apply_action(connection, job["id"]):
                return
            for ordinal, post in enumerate(posts, job["total_posts"] + 1):
                try:
                    connection.execute(
                        "INSERT INTO staged_posts VALUES (?, ?, ?, ?)",
                        (job["id"], ordinal, post.id, post.model_dump_json()),
                    )
                except sqlite3.IntegrityError as error:
                    raise ValueError(
                        f"post {ordinal}: duplicate post id {post.id!r}"
                    ) from error
            connection.execute(
                """
                UPDATE jobs SET creator=?, byte_offset=?, total_posts=total_posts+?, stage=?, updated_at=? WHERE id=?
            """,
                (
                    creator,
                    offset,
                    len(posts),
                    "publish" if finished else "validate",
                    now(),
                    job["id"],
                ),
            )
        if finished:
            remove_temporary(snapshot)

    def publish(self, job) -> None:
        with self.store.connect() as connection:
            staged = connection.execute(
                """
                SELECT ordinal, payload FROM staged_posts WHERE job_id=? ORDER BY ordinal LIMIT ?
            """,
                (job["id"], self.batch_size),
            )
            posts = []
            input_bytes = 0
            last_ordinal = 0
            for row in staged:
                posts.append(Post.model_validate_json(row["payload"]))
                last_ordinal = row["ordinal"]
                input_bytes += len(row["payload"].encode("utf-8"))
                if input_bytes >= 4 * 1024 * 1024:
                    break
            staged.close()
            # Hash attachments before taking the write transaction.
            unchanged = self.unchanged_media(connection, job, posts)
            connection.execute("BEGIN IMMEDIATE")
            if self.apply_action(connection, job["id"]):
                return
            for post in posts:
                self.store.publish_post(
                    connection, job["id"], job["creator"], post, unchanged
                )
            published = job["published_posts"] + len(posts)
            if last_ordinal:
                connection.execute(
                    "DELETE FROM staged_posts WHERE job_id=? AND ordinal<=?",
                    (job["id"], last_ordinal),
                )
            connection.execute(
                "UPDATE jobs SET published_posts=?, stage=?, updated_at=? WHERE id=?",
                (
                    published,
                    "media" if published == job["total_posts"] else "publish",
                    now(),
                    job["id"],
                ),
            )

    def unchanged_media(self, connection, job, posts) -> set[tuple[str, str]]:
        """Find reimported attachments whose bytes match the committed extraction."""
        root = Path(job["manifest"]).parent
        stop = self.interrupted(job["id"])
        same = set()
        for post in posts:
            key = post_identity(job["creator"], post.id)
            digests = {
                row["slot"]: row["digest"]
                for row in connection.execute(
                    """
                    SELECT media.slot, media.digest FROM media JOIN posts ON posts.id=media.post_id
                    WHERE posts.public_id=? AND media.output_status IS NOT NULL
                """,
                    (key,),
                )
            }
            for index, item in enumerate(post.media, 1):
                slot = media_slot(item, index)
                if slot not in digests or not item.path or stop():
                    continue
                try:
                    with media_path(root, item.path).open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                except (OSError, ValueError):
                    continue
                if digest == digests[slot]:
                    same.add((key, slot))
        return same

    def process_media(self, job) -> None:
        with self.store.connect() as connection:
            item = connection.execute(
                """
                SELECT media.*, posts.public_id AS post_key FROM media JOIN posts ON posts.id=media.post_id
                WHERE media.job_id=? AND media.status='pending' ORDER BY media.id LIMIT 1
            """,
                (job["id"],),
            ).fetchone()
            if item is None:
                connection.execute("BEGIN IMMEDIATE")
                if not self.apply_action(connection, job["id"]):
                    blocked = self.media_counts(connection, job["id"]).get("blocked", 0)
                    self.finish(
                        connection,
                        job["id"],
                        "blocked" if blocked else "completed",
                        "media_setup_required" if blocked else None,
                        "Some media requires local engine setup. Resume after setup."
                        if blocked
                        else None,
                    )
                return
        digest = engine = None
        error = None
        result = None
        reuse = False
        stop = self.interrupted(job["id"])
        temporary = None
        try:
            source = (
                media_path(Path(job["manifest"]).parent, item["path"])
                if item["path"]
                else None
            )
            if source is None or not source.is_file():
                raise MediaError(
                    "unavailable",
                    "media_missing",
                    "The supplied bundle has no readable copy of this media.",
                )
            engine = self.media.identity(item["kind"])
            temporary = self.store.work / f"media-{uuid4().hex}{source.suffix.lower()}"
            digest = stage_media(source, temporary, item["kind"], stop)
            reuse = bool(
                item["output_status"]
                and digest == item["digest"]
                and engine == item["engine"]
            )
            if not reuse:
                result = self.media.extract(
                    item["kind"], temporary, engine, item["slide"], stop
                )
            if stop():
                return
        except (MediaInterrupted, sqlite3.Error):
            raise
        except MediaError as failure:
            error = failure
        except (OSError, ValueError) as failure:
            error = MediaError(
                "failed",
                "media_unreadable",
                "Could not read an attachment in the supplied bundle.",
            )
            LOG.debug(
                "Failed to read a media attachment of type %s", type(failure).__name__
            )
        except Exception as failure:  # noqa: BLE001
            # One attachment that a decoder or engine cannot handle must not stop the worker.
            error = MediaError(
                "failed",
                "media_processing_failed",
                "The local engine could not process this attachment.",
            )
            LOG.warning("Media processing raised %s", type(failure).__name__)
        finally:
            if temporary:
                remove_temporary(temporary)

        with self.store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if self.stopping.is_set() or self.apply_action(connection, job["id"]):
                return
            if reuse:
                connection.execute(
                    "UPDATE media SET status=output_status WHERE id=?", (item["id"],)
                )
            elif error:
                connection.execute(
                    """
                    UPDATE media SET status=?, error_code=?, error=?,
                        output_status=CASE WHEN ?='blocked' THEN output_status END WHERE id=?
                    """,
                    (error.status, error.code, str(error), error.status, item["id"]),
                )
            else:
                self.save_media(connection, item, result, digest, engine)
            connection.execute(
                "UPDATE jobs SET updated_at=? WHERE id=?", (now(), job["id"])
            )

    @staticmethod
    def save_media(
        connection, item, result: Extraction, digest: str, engine: str
    ) -> None:
        connection.execute("DELETE FROM passages WHERE media_id=?", (item["id"],))
        add_passages(
            connection,
            item["post_id"],
            item["post_key"],
            item["slot"],
            result.passages,
            item["id"],
        )
        connection.execute(
            """
            UPDATE media SET status=?, output_status=?, digest=?, engine=?, duration_ms=?, language=?, confidence=?
            WHERE id=?
        """,
            (
                result.status,
                result.status,
                digest,
                engine,
                result.duration_ms,
                result.language,
                result.confidence,
                item["id"],
            ),
        )

    def cleanup(self) -> None:
        with self.store.connect() as connection:
            connection.execute(
                """
                DELETE FROM staged_posts WHERE rowid IN (
                    SELECT s.rowid FROM staged_posts s JOIN jobs j ON j.id=s.job_id
                    WHERE j.status IN ('cancelled','failed') LIMIT ?
                )
            """,
                (self.batch_size,),
            )
            active = {
                row[0]
                for row in connection.execute("""
                SELECT id FROM jobs WHERE stage='validate' AND status IN ('queued','running','paused')
            """)
            }
        self.clean_files(active)
