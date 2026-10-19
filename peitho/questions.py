import json
import re
from datetime import date

from .answer_model import LocalAnswerModel, Selection
from .archive import EVIDENCE_FIELDS
from .citations import cite, evidence_rows
from .embeddings import ModelUnavailable
from .manifest import creator_handle, source_text
from .retrieval import Retrieval, Scope
from .store import VISIBLE, Store
from .tags import folded_text

WORD = re.compile(r"[^\W_]+")
BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
EXCERPT_CHARS = 560
PACKET_BYTES = 5_600
MAX_EXCERPTS = 8
MAX_CLAIMS = 4
STOP = set(  # The one-line-per-language word lists stay readable in this form.
    """a an and about are as at be been brand by can content creator did do does ever for from had has have
    he her here him his how i in is it made make me mention mentioned mentions of on or post posts reel reels
    said say says she show talk talked talking tell that the their them there these they this those time to
    use used uses using want was were what when where which who with would you your
    a ao aos alguma algum algo apareceu as bem com como criador criadora da das de dela dele do dos e ela
    ele em era essa esse esta falou fez ja me mencao mencionou menciona mostrar na nas no nos o os ou para
    pela pelo por postou publicou qual quais quando que quero sobre tem teve uma um usa usou voce""".split()  # noqa: SIM905
)
# Words that describe the act of asking, not the subject being asked about.
STOP |= set(
    """any anything some something they their them mentioning discuss discusses discussed discussing
    recommend recommends recommended recommending promote promotes promoted promoting feature features
    featured featuring talks says showed shows shown posted posting share shares shared like likes liked
    try tries tried think thinks
    algum alguma algo recomenda recomendou recomendar discute discutiu comentou comenta divulga divulgou
    falar fala gosta""".split()  # noqa: SIM905
)
CONCEPTS = (
    ("fragrance free", "no fragrance", "unscented", "sem fragrancia", "sem perfume"),
    ("dry skin", "pele seca", "pele ressecada"),
    ("sensitive skin", "pele sensivel"),
    ("skin care", "skincare", "cuidados com a pele", "rotina de pele"),
    (
        "sun screen",
        "sunscreen",
        "spf",
        "protetor solar",
        "protecao solar",
        "filtro solar",
        "fps",
    ),
    ("mineral", "physical", "fisico"),
    ("zinc oxide", "oxido de zinco"),
    ("moisturizer", "moisturiser", "hidratante"),
    ("paid partnership", "sponsored", "parceria paga", "patrocinado", "patrocinada"),
    ("discount code", "coupon", "cupom de desconto", "codigo promocional"),
    ("air fryer", "airfryer", "fritadeira sem oleo"),
    ("running shoes", "tenis de corrida"),
    ("strength training", "musculacao", "treino de forca"),
    ("coffee", "cafe"),
)


def focus(question):
    text = " ".join(WORD.findall(folded_text(question)[0]))
    request = re.match(
        r"^(?:has|did|does|have|what|when|which|tell|show|ela|ele|ja|o que|quando|quais?)\b.{0,120}?\b(?:about|sobre)\s+",
        text,
    )
    if request:
        text = text[request.end() :]
    groups = []
    for equivalents in CONCEPTS:
        pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, equivalents)) + r")(?!\w)"
        text, matched = re.subn(pattern, " ", text)
        if matched:
            groups.append(equivalents)
    groups.extend((word,) for word in dict.fromkeys(text.split()) if word not in STOP)
    if not groups or len(groups) > 24:
        raise ValueError("Ask a focused question with one to 24 searchable concepts.")
    return groups


def patterns_for(groups):
    return [
        re.compile(
            r"(?<!\w)(?:"
            + "|".join(r"[\W_]+".join(map(re.escape, term.split())) for term in group)
            + r")(?!\w)"
        )
        for group in groups
    ]


def coverage(db, creator, scope):
    where = ["creator=?"]
    params = [creator]
    for clause, bound in (
        ("published_on>=?", scope.start),
        ("published_on<=?", scope.end),
    ):
        if bound:
            where.append(clause)
            params.append(bound.isoformat())
    where_sql = " AND ".join(where)
    totals = dict(
        db.execute(
            f"""
        WITH selected AS (SELECT id, published_on FROM posts WHERE {where_sql}),
        evidence_by_post AS (
            SELECT p.post_id, MAX(p.source_kind='caption') AS caption,
                   MAX(p.source_kind='transcript') AS video,
                   MAX(p.source_kind='ocr') AS slide
            FROM selected s JOIN passages p ON p.post_id=s.id
            LEFT JOIN media ON media.id=p.media_id WHERE {VISIBLE} GROUP BY p.post_id
        )
        SELECT COUNT(*) AS posts, MIN(s.published_on) AS first_post, MAX(s.published_on) AS last_post,
               COUNT(e.post_id) AS searchable_posts, COALESCE(SUM(e.caption),0) AS caption_posts,
               COALESCE(SUM(e.video),0) AS transcript_posts, COALESCE(SUM(e.slide),0) AS ocr_posts
        FROM selected s LEFT JOIN evidence_by_post e ON s.id=e.post_id
    """,
            params,
        ).fetchone()
    )
    media = {"video": {}, "image": {}}
    for row in db.execute(
        f"""
        SELECT media.kind, media.status, COUNT(*) AS items FROM
        (SELECT id FROM posts WHERE {where_sql}) selected JOIN media ON media.post_id=selected.id
        GROUP BY media.kind, media.status
    """,
        params,
    ):
        media[row["kind"]][row["status"]] = row["items"]
    jobs = db.execute(
        """
        SELECT COUNT(*) FROM jobs WHERE creator=? AND status IN ('queued','running','paused','blocked')
    """,
        (creator,),
    ).fetchone()[0]
    # An import stopped mid-publish leaves posts out until a later import completes.
    partial = db.execute(
        """
        SELECT 1 FROM jobs stopped WHERE creator=? AND status IN ('cancelled','failed')
        AND stage='publish' AND published_posts<total_posts AND NOT EXISTS (
            SELECT 1 FROM jobs later WHERE later.creator=stopped.creator
            AND later.rowid>stopped.rowid AND later.status IN ('completed','blocked')
        ) LIMIT 1
    """,
        (creator,),
    ).fetchone()
    incomplete = {
        "pending",
        "processing",
        "blocked",
        "unavailable",
        "failed",
        "cancelled",
    }
    complete = (
        totals["posts"] > 0
        and totals["posts"] == totals["searchable_posts"]
        and not jobs
        and not partial
        and not any(incomplete.intersection(items) for items in media.values())
    )
    return {**totals, "media": media, "open_imports": jobs, "complete": complete}


def lexical_candidates(db, scope, groups):
    filters, params = scope.filters()
    match = " AND ".join(
        "(" + " OR ".join(f'"{term}"' for term in group) + ")" for group in groups
    )
    return [
        dict(row)
        for row in db.execute(
            f"""
            SELECT {EVIDENCE_FIELDS} FROM passage_search JOIN passages p ON p.id=passage_search.rowid
            JOIN posts post ON post.id=p.post_id LEFT JOIN media ON media.id=p.media_id
            WHERE passage_search MATCH ? AND {filters} ORDER BY passage_search.rank LIMIT 32
        """,
            (match, *params),
        )
    ]


def extract(row, patterns):
    text = row["text"]
    folded, positions = folded_text(text)
    for anchor in patterns[0].finditer(folded):
        point = positions[anchor.start()]
        if len(text) <= EXCERPT_CHARS:
            start, end = 0, len(text)
        else:
            start = max(0, point - EXCERPT_CHARS // 3)
            end = min(len(text), start + EXCERPT_CHARS)
            previous = [item.end() for item in BOUNDARY.finditer(text, start, point)]
            if len(previous) > 1:
                start = previous[-2]
            following = list(BOUNDARY.finditer(text, point, end))
            if following:
                end = following[-1].start()
        excerpt = text[start:end]
        folded_excerpt = folded_text(excerpt)[0]
        if all(pattern.search(folded_excerpt) for pattern in patterns):
            return cite(row, start, end)
        if len(text) <= EXCERPT_CHARS:
            break
    return None


def nearest(row):
    """Quote the passage window that semantic search matched."""
    span = row.get("matched_span")
    start = span["start_char"] if span else 0
    end = min(span["end_char"] if span else len(row["text"]), start + EXCERPT_CHARS)
    evidence = {key: value for key, value in row.items() if key != "matched_span"}
    return cite(evidence, start, end)


def pack(question, excerpts):
    packet = {"question": question, "excerpts": []}
    for i, item in enumerate(excerpts, 1):
        packet["excerpts"].append({"number": i, "quote": item["quote"]})
        if len(json.dumps(packet, ensure_ascii=False).encode("utf-8")) > PACKET_BYTES:
            packet["excerpts"].pop()
            break
    return json.dumps(packet, ensure_ascii=False), len(packet["excerpts"])


class Questions:
    def __init__(self, store: Store, retrieval: Retrieval, model=None):
        self.store = store
        self.retrieval = retrieval
        self.model = LocalAnswerModel() if model is None else model

    def ask(
        self,
        creator: str,
        question: str,
        start: date | None = None,
        end: date | None = None,
    ):
        creator = creator_handle(creator)
        question = source_text(question)
        if len(question) > 500:
            raise ValueError("The question must have at most 500 characters.")
        groups = focus(question)
        patterns = patterns_for(groups)
        scope = Scope(creator=creator, start=start, end=end)
        with self.store.connect(read_only=True) as db:
            db.execute("BEGIN")
            if not db.execute(
                """
                SELECT 1 FROM posts WHERE creator=? UNION ALL SELECT 1 FROM jobs WHERE creator=? LIMIT 1
            """,
                (creator, creator),
            ).fetchone():
                raise LookupError("Creator could not be found in the active archive.")
            lexical = lexical_candidates(db, scope, groups)
        try:
            semantic = self.retrieval.find(
                question, mode="semantic", scope=scope, limit=16
            )
        except ModelUnavailable:
            semantic = []
        excerpts = []
        seen = set()
        for row in (*lexical, *semantic):
            if len(excerpts) == MAX_EXCERPTS:
                break
            if row["post_id"] in seen:
                continue
            row = {key: value for key, value in row.items() if key != "matched_span"}
            if excerpt := extract(row, patterns):
                seen.add(row["post_id"])
                excerpts.append(excerpt)
        # Meaning-only matches are not proof: a model may select them, otherwise they
        # are listed separately for the reader to judge.
        direct = len(excerpts)
        for row in semantic:
            if len(excerpts) == MAX_EXCERPTS:
                break
            if row["post_id"] not in seen:
                seen.add(row["post_id"])
                excerpts.append(nearest(row))

        packet, size = pack(question, excerpts)
        choice = self.model.select(packet) if size else None
        numbers = choice.excerpts if isinstance(choice, Selection) else []
        valid = (
            bool(numbers)
            and len(set(numbers)) == len(numbers)
            and all(1 <= i <= size for i in numbers)
        )
        with self.store.connect(read_only=True) as db:
            db.execute("BEGIN")
            stats = coverage(db, creator, scope)
            current = evidence_rows(
                db, [item["evidence_id"] for item in excerpts], creator
            )
        safe = {}
        for i, item in enumerate(excerpts, 1):
            row = current.get(item["evidence_id"])
            if (
                not row
                or (start and row["published_on"] < start.isoformat())
                or (end and row["published_on"] > end.isoformat())
            ):
                continue
            fresh = cite(row, item["start_char"], item["end_char"])
            if fresh["quote"] == item["quote"]:
                safe[i] = fresh
        generated = valid and all(i in safe for i in numbers)
        citations = (
            [safe[i] for i in numbers]
            if generated
            else [item for i, item in safe.items() if i <= direct][:MAX_CLAIMS]
        )
        related = (
            []
            if citations
            else [item for i, item in safe.items() if i > direct][:MAX_CLAIMS]
        )
        posts = stats["posts"]
        if citations:
            state = "supported"
            summary = f"Found relevant evidence in {len(citations)} of {posts} indexed posts in this date range."
        elif stats["complete"]:
            state = "no_match"
            summary = f"No matching evidence was found in the {posts} indexed posts in this date range."
        else:
            state = "insufficient_coverage"
            summary = f"No matching evidence was found. {stats['searchable_posts']} of {posts} indexed posts in this date range have searchable text, and archive coverage is incomplete."
        if related:
            summary += (
                f" {len(related)} possibly related passages are listed for review."
            )
        return {
            "creator": creator,
            "question": question,
            "status": state,
            "summary": summary,
            "method": "model_selected" if generated else "extractive",
            "coverage": stats,
            "claims": [
                {"text": item["quote"], "evidence_ids": [item["evidence_id"]]}
                for item in citations
            ],
            "citations": citations,
            "related": related,
        }
