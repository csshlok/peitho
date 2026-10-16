from .archive import EVIDENCE_FIELDS
from .store import VISIBLE


def evidence_rows(db, identifiers, creator=None):
    if not identifiers:
        return {}
    slots = ",".join("?" for _ in identifiers)
    scope = " AND post.creator=?" if creator is not None else ""
    params = (*identifiers, creator) if creator is not None else identifiers
    return {
        row["evidence_id"]: dict(row)
        for row in db.execute(
            f"""SELECT {EVIDENCE_FIELDS} FROM passages p JOIN posts post ON post.id=p.post_id
            LEFT JOIN media ON media.id=p.media_id WHERE p.public_id IN ({slots})
            AND {VISIBLE}{scope}""",
            params,
        )
    }


def cite(evidence, start, end):
    result = dict(evidence)
    text = result.pop("text")
    return {**result, "start_char": start, "end_char": end, "quote": text[start:end]}
