from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .store import VISIBLE, Store

TOPICS = {
    "skincare": (
        "Skincare",
        r"skin\s?care|cuidados? (?:com|da) a?\s?pele|rotina (?:da|de) pele",
    ),
    "sunscreen": (
        "Sunscreen",
        r"sunscreens?|sun protection|protetor(?:es)? solar(?:es)?|protecao solar|fps\s?\d+|spf\s?\d+",
    ),
    "fragrance-free": (
        "Fragrance-free",
        r"fragrance[ -]free|unscented|sem (?:perfume|fragrancia)",
    ),
    "moisturizer": (
        "Moisturizer",
        r"moisturi[sz](?:ers?|ing)|hidratantes?|creme hidratante",
    ),
    "makeup": ("Makeup", r"make[ -]?up|maquiagem|batom|lipsticks?"),
    "fitness": ("Fitness", r"workouts?|strength training|treino(?:s)?|musculacao"),
    "travel": (
        "Travel",
        r"travel itinerary|packing list|trip to|viagens?|roteiro de viagem",
    ),
    "food": ("Food and recipes", r"recipes?|receitas?|prato caseiro|home cooking"),
    "technology": ("Technology", r"smartphones?|celulares?|tecnologia|tech review"),
    "fashion": ("Fashion", r"outfits?|fashion week|moda|look do dia"),
    "discount": (
        "Discount code",
        r"discount codes?|promo codes?|cupom de desconto|codigo promocional",
    ),
    "sponsorship-disclosure": (
        "Sponsorship disclosure",
        r"paid partnership|parceria paga|conteudo patrocinado|sponsored post|publicidade paga",
    ),
}
PATTERNS = {
    key: (label, re.compile(rf"\b(?:{patterns})\b"))
    for key, (label, patterns) in TOPICS.items()
}
SOCIAL = re.compile(r"(?<![\w./@#])[#@][^\W][\w.]{0,49}(?![\w.])")
MAX_TAGS = 24
MAX_EVIDENCE = 2


@dataclass(frozen=True)
class Tag:
    id: str
    label: str
    kind: str
    start: int
    end: int


def folded_text(text: str) -> tuple[str, list[int]]:
    characters, positions = [], []
    for index, char in enumerate(text):
        for part in unicodedata.normalize("NFKD", char.casefold()):
            if not unicodedata.combining(part):
                characters.append(part)
                positions.append(index)
    return "".join(characters), positions


def tag_key(label: str) -> str:
    text = folded_text(label)[0]
    return re.sub(r"[^\w.]+", "-", text).strip("-.")


def matches(text: str):
    folded, positions = folded_text(text)

    def source_range(found):
        end = positions[found.end() - 1] + 1
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        return positions[found.start()], end

    for key, (label, pattern) in PATTERNS.items():
        if found := pattern.search(folded):
            yield Tag(f"topic:{key}", label, "topic", *source_range(found))
    for found in SOCIAL.finditer(folded):
        start, end = source_range(found)
        label = text[start:end].rstrip(".")
        key = tag_key(label[1:])
        kind = "hashtag" if found.group(0)[0] == "#" else "account"
        if key:
            yield Tag(f"{kind}:{key}", label, kind, start, start + len(label))


def tag_batch(store: Store, limit: int = 16) -> int:
    with store.connect(read_only=True) as db:
        db.execute("BEGIN")
        pending = db.execute(
            """
            SELECT post_id, revision FROM post_tag_state WHERE tagged_revision<revision ORDER BY post_id LIMIT ?
        """,
            (limit,),
        ).fetchall()
        compiled = []
        for post in pending:
            tags: dict[str, list[tuple[Tag, int]]] = {}
            has_text = False
            social_count = 0
            for passage in db.execute(
                f"""
                SELECT p.id, p.text FROM passages p LEFT JOIN media ON media.id=p.media_id
                WHERE p.post_id=? AND {VISIBLE} ORDER BY p.id
            """,
                (post["post_id"],),
            ):
                has_text = has_text or bool(passage["text"].strip())
                seen_in_passage = set()
                for item in matches(passage["text"]):
                    if item.id in seen_in_passage:
                        continue
                    if item.id not in tags and item.kind != "topic":
                        if social_count >= MAX_TAGS - len(TOPICS):
                            continue
                        social_count += 1
                    seen_in_passage.add(item.id)
                    records = tags.setdefault(item.id, [])
                    if len(records) < MAX_EVIDENCE:
                        records.append((item, passage["id"]))
            compiled.append((post["post_id"], post["revision"], has_text, tags))
    if not compiled:
        return 0
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        count = 0
        for post_id, version, has_text, tags in compiled:
            changed = db.execute(
                """
                UPDATE post_tag_state SET tagged_revision=?, status=?
                WHERE post_id=? AND revision=? AND tagged_revision<revision
            """,
                (
                    version,
                    "ready" if has_text else "insufficient_text",
                    post_id,
                    version,
                ),
            )
            if not changed.rowcount:
                continue
            db.execute("DELETE FROM automatic_tags WHERE post_id=?", (post_id,))
            db.executemany(
                "INSERT INTO automatic_tags VALUES (?,?,?,?,?,?,?)",
                (
                    (
                        post_id,
                        item.id,
                        item.label,
                        item.kind,
                        passage_id,
                        item.start,
                        item.end,
                    )
                    for records in tags.values()
                    for item, passage_id in records
                ),
            )
            count += 1
    return count


def read_tags(store: Store, post_key: str) -> dict:
    with store.connect(read_only=True) as db:
        db.execute("BEGIN")
        post = db.execute(
            """
            SELECT posts.id, posts.public_id, tag.status, tag.revision, tag.tagged_revision
            FROM posts JOIN post_tag_state tag ON tag.post_id=posts.id WHERE posts.public_id=?
        """,
            (post_key,),
        ).fetchone()
        if post is None:
            raise LookupError("Post could not be found in the active archive.")
        edits = {
            row["tag_id"]: row["label"]
            for row in db.execute(
                "SELECT tag_id, label FROM tag_overrides WHERE post_id=? ORDER BY tag_id",
                (post["id"],),
            )
        }
        tags = {
            key: {
                "id": key,
                "label": label,
                "kind": "custom",
                "provenance": "manual",
                "evidence": [],
            }
            for key, label in edits.items()
            if label is not None
        }
        for row in db.execute(
            f"""
            SELECT a.*, p.public_id, p.text FROM automatic_tags a JOIN passages p ON p.id=a.passage_id
            LEFT JOIN media ON media.id=p.media_id WHERE a.post_id=? AND {VISIBLE} ORDER BY a.tag_id, p.id
        """,
            (post["id"],),
        ):
            key = row["tag_id"]
            if key in edits:
                continue
            tag = tags.setdefault(
                key,
                {
                    "id": key,
                    "label": row["label"],
                    "kind": row["kind"],
                    "provenance": "automatic",
                    "evidence": [],
                },
            )
            tag["evidence"].append(
                {
                    "evidence_id": row["public_id"],
                    "start_char": row["start_char"],
                    "end_char": row["end_char"],
                    "quote": row["text"][row["start_char"] : row["end_char"]],
                }
            )
        status = (
            "pending" if post["revision"] > post["tagged_revision"] else post["status"]
        )
    return {
        "post_id": post_key,
        "status": status,
        "tags": list(tags.values()),
        "hidden": [key for key, label in edits.items() if label is None],
    }


def replace_overrides(
    store: Store, post_key: str, add: list[str], hide: list[str]
) -> dict:
    if len(add) > MAX_TAGS or len(hide) > MAX_TAGS:
        raise ValueError(
            f"At most {MAX_TAGS} added and hidden tags are allowed per post"
        )
    edits: dict[str, str | None] = {}
    for label in add:
        label = label.strip()
        key = tag_key(label)
        if (
            not key
            or len(label) > 64
            or len(key) > 128
            or any(ord(char) < 32 for char in label)
        ):
            raise ValueError(
                "Manual tags need searchable text and at most 64 characters"
            )
        edits[f"custom:{key}"] = label
    for key in hide:
        if not re.fullmatch(r"(?:topic|hashtag|account):[\w.\-]{1,128}", key):
            raise ValueError("Hidden tags must be automatic tag IDs")
        edits[key] = None
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        post = db.execute(
            "SELECT id FROM posts WHERE public_id=?", (post_key,)
        ).fetchone()
        if post is None:
            raise LookupError("Post could not be found in the active archive.")
        db.execute("DELETE FROM tag_overrides WHERE post_id=?", (post[0],))
        db.executemany(
            "INSERT INTO tag_overrides VALUES (?,?,?)",
            ((post[0], key, label) for key, label in edits.items()),
        )
    return read_tags(store, post_key)
