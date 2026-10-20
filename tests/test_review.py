import json
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest
from test_backend import (
    ControlledMedia,
    client_for,
    post,
    queue,
    wait_job,
    write_bundle,
)
from test_retrieval import MissingModel, transcript

from peitho.detection import Detector
from peitho.enrichment import Enrichment
from peitho.jobs import JobRunner
from peitho.retrieval_schema import RETRIEVAL_SCHEMA
from peitho.review import Profile, ProfileUpdate, Reviews
from peitho.store import SCHEMA, Passage, Store, add_passages, post_identity

PROFILE = {
    "brand": {"name": "Harbor Labs"},
    "category": "Skincare",
    "competitors": [
        {"name": "Nova Glow", "aliases": ["Lúmina"], "handles": ["@novaglow"]},
        {"name": "Blue Spring", "handles": ["@bluespring"]},
    ],
}


def profile_for(client, config=PROFILE):
    response = client.post("/v1/brand-profiles", json=config)
    assert response.status_code == 201, response.text
    return response.json()


def drain(client, profile):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        response = client.get(f"/v1/brand-profiles/{profile}")
        assert response.status_code == 200, response.text
        if response.json()["posts_pending"] == 0:
            return
        time.sleep(0.03)
    pytest.fail("Finding index did not drain")


def listing(client, profile, **params):
    result = client.get("/v1/findings", params={"profile_id": profile, **params})
    assert result.status_code == 200, result.text
    return result.json()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Paid partnership with NoVa   Glow.", {"nova glow": "disclosed"}),
        ("Parceria paga com @novaglow.", {"nova glow": "disclosed"}),
        ("#AD with @bluespring", {"blue spring": "disclosed"}),
        ("Cupom de desconto da Lu\u0301mina.", {"nova glow": "possible_commercial"}),
        ("Gifted by Blue Spring.", {"blue spring": "possible_commercial"}),
        (
            "Try Nova-Glow https://shop.example/item?aff_id=123.",
            {"nova glow": "possible_commercial"},
        ),
        ("I bought Blue Spring at the drugstore.", {"blue spring": "organic_mention"}),
        (
            "Not a paid partnership with Blue Spring.",
            {"blue spring": "organic_mention"},
        ),
        ("Never sponsored by Nova Glow.", {"nova glow": "organic_mention"}),
        (
            "Blue Spring can teach you what does #ad mean.",
            {"blue spring": "organic_mention"},
        ),
        (
            "Nova Glow. Paid partnership with Blue Spring.",
            {"nova glow": "organic_mention", "blue spring": "disclosed"},
        ),
        (
            "#ad with Nova Glow and Blue Spring.",
            {
                "nova glow": "organic_mention",
                "blue spring": "organic_mention",
                "": "disclosed",
            },
        ),
        ("Nova Glowish and @novaglow.store", {}),
        ("Email sales@novaglow or see https://example.invalid/novaglow#AD", {}),
        ("I use a #adhesive.", {}),
        ("Ad-free reading, organic food, link in my bio", {}),
        ("Link in bio for my new video.", {}),
        ("Collab with my sister.", {}),
        ("An example of paid partnership labels.", {}),
    ],
)
def test_sponsorship_tiers_and_exact_evidence(text, expected):
    detector = Detector.compile(Profile.model_validate(PROFILE).model_dump())
    found = detector.scan(
        [{"text": text, "evidence_id": "source", "source_kind": "caption"}]
    )
    assert {key: value["tier"] for key, value in found.items()} == expected
    for item in found.values():
        evidence = item["evidence"][0]
        assert text[evidence["start_char"] : evidence["end_char"]] == evidence["quote"]


def test_labelled_fixture_sponsorship_precision_and_recall():
    disclosed = "disclosed"
    possible = "possible_commercial"
    organic = "organic_mention"
    fixture = [
        ("#publi com a Lúmina", disclosed),
        ("Publicidade paga com Nova Glow", disclosed),
        ("Nova Glow / #publicidad", disclosed),
        ("Paid promotion with Lúmina", disclosed),
        ("This is sponsored by Nova Glow", disclosed),
        ("I received payment from Nova Glow for this one", disclosed),
        ("Usa meu cupom LUMI10 na Nova Glow", possible),
        ("Collab with Nova Glow for spring", possible),
        ("Nova Glow sent me this moisturizer", possible),
        ("Pick Nova Glow: affiliate link in profile", possible),
        ("Nova Glow provided a PR package for the launch", possible),
        ("A non-sponsored comparison of Nova Glow with Drugstore Blend", organic),
        ("Minha rotina antiga com Nova Glow e produtos de farmácia", organic),
        ("Nova Glow é a marca da embalagem que comprei", organic),
        ("Nova Glow offered no discount code with this purchase", organic),
        ("Where was the Nova Glow product manufactured?", organic),
        ("I went hiking after making coffee.", None),
        ("My sister is gifted at making lotion.", None),
        ("Luminance is a measure of light intensity.", None),
        ("https://example.invalid/@novaglow#publi", None),
    ]
    detector = Detector.compile(Profile.model_validate(PROFILE).model_dump())
    results = []
    for text, expected in fixture:
        found = detector.scan(
            [{"text": text, "evidence_id": "fixture", "source_kind": "caption"}]
        )
        result = found.get("nova glow")
        results.append((expected, result["tier"] if result else None))
    scores = {}
    for tier in (disclosed, possible, organic):
        matches = sum(actual == expected == tier for expected, actual in results)
        precision = matches / sum(actual == tier for _, actual in results)
        recall = matches / sum(expected == tier for expected, _ in results)
        scores[tier] = {"precision": precision, "recall": recall}
        if tier != organic:
            assert precision >= 0.90 and recall >= 0.75
    print(
        json.dumps({"labelled_fixture_posts": len(fixture), "scores": scores}),
        flush=True,
    )


def test_profile_and_review_lifecycle_with_original_citations(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    original = post(
        "deal",
        caption="News",
        post_type="reel",
        published_on="2024-01-14",
        transcript=[transcript("Parceria paga com @novaglow.", 18_400)],
    )
    archive = write_bundle(
        tmp_path,
        [
            original,
            post("gift", caption="Gifted by Blue Spring."),
            post("labeled", paid_partnership="@BlueSpring"),
            post("generic", paid_partnership=True),
            post("normal", caption="I bought Lúmina yesterday."),
        ],
    )
    other = write_bundle(
        tmp_path,
        [post("outside", caption="Paid partnership with Lúmina.")],
        creator="outsider",
        name="other.json",
    )
    with client_for(store, enrichment=Enrichment(store, MissingModel())) as client:
        profile = profile_for(client)
        key = profile["id"]
        for bundle in (archive, other):
            assert wait_job(client, queue(client, bundle))["status"] == "completed"
        drain(client, key)
        params = {"creator": "@DEMO_STUDIO"}
        page = listing(client, key, limit=2, **params)
        second = listing(client, key, after=page["next_after"], **params)
        assert len(page["items"]) + len(second["items"]) == 5
        assert second["next_after"] is None
        rows = {
            item["evidence"][0]["source_id"]: item
            for item in page["items"] + second["items"]
        }
        assert rows["gift"]["tier"] == "possible_commercial"
        assert rows["labeled"]["evidence"][0]["source_kind"] == "disclosure"
        assert rows["generic"]["brand"]["role"] == "unassigned"
        assert rows["normal"]["tier"] == "organic_mention"
        assert len(listing(client, key)["items"]) == 6
        dated = listing(client, key, start="2024-01-14", end="2024-01-14")
        assert [item["id"] for item in dated["items"]] == [rows["deal"]["id"]]
        assert (
            client.get(
                "/v1/findings",
                params={"profile_id": key, "start": "2026-01-02", "end": "2026-01-01"},
            ).status_code
            == 422
        )
        summary = client.get(
            "/v1/findings/summary", params={"profile_id": key, **params}
        ).json()
        assert summary["latest_disclosed"]["id"] == rows["labeled"]["id"]
        assert summary["latest_possible"]["id"] == rows["gift"]["id"]
        assert summary["posts_pending"] == 0

        deal = rows["deal"]
        endpoint = f"/v1/findings/{deal['id']}"
        (evidence,) = deal["evidence"]
        assert (
            evidence["start_ms"] == 18_400
            and evidence["quote"] == "Parceria paga com @novaglow."
        )
        canonical = client.get(f"/v1/evidence/{evidence['evidence_id']}").json()
        assert canonical["text"] == evidence["quote"]
        assert client.get(endpoint).json() == deal
        assert (
            client.post(
                endpoint + "/reviews",
                json={"action": "edit", "version": deal["version"]},
            ).status_code
            == 422
        )
        edit = client.post(
            endpoint + "/reviews",
            json={
                "action": "edit",
                "version": deal["version"],
                "tier": "possible_commercial",
                "note": "Check attribution",
            },
        ).json()
        assert (
            edit["status"] == "pending"
            and edit["effective_tier"] == "possible_commercial"
        )
        request = {
            "action": "approve",
            "version": deal["version"],
            "previous_review_id": edit["review"]["id"],
        }
        with ThreadPoolExecutor(2) as pool:
            responses = list(
                pool.map(
                    lambda _item: client.post(endpoint + "/reviews", json=request),
                    range(2),
                )
            )
        assert sorted(response.status_code for response in responses) == [200, 409]
        approved = client.get(endpoint).json()
        assert (
            approved["status"] == "approved"
            and approved["review"]["note"] == "Check attribution"
        )
        assert listing(client, key, status="approved", tier="possible_commercial")[
            "items"
        ] == [approved]

        repeat = write_bundle(tmp_path, [original], name="repeat.json")
        assert wait_job(client, queue(client, repeat))["status"] == "completed"
        drain(client, key)
        assert client.get(endpoint).json() == approved

        original["transcript"] = [transcript("Recebido de Nova Glow.", 24_000)]
        replacement = write_bundle(tmp_path, [original], name="replacement.json")
        assert wait_job(client, queue(client, replacement))["status"] == "completed"
        drain(client, key)
        refreshed = client.get(endpoint).json()
        assert (
            refreshed["status"] == "needs_review"
            and refreshed["version"] == deal["version"] + 1
        )
        assert refreshed["evidence"][0]["start_ms"] == 24_000
        assert client.get(f"/v1/evidence/{evidence['evidence_id']}").status_code == 404
        assert client.post(endpoint + "/reviews", json=request).status_code == 409
        dismissed = client.post(
            endpoint + "/reviews",
            json={
                "action": "dismiss",
                "version": refreshed["version"],
                "previous_review_id": approved["review"]["id"],
            },
        ).json()
        assert dismissed["status"] == "dismissed"
        history = client.get(endpoint + "/reviews", params={"limit": 2}).json()
        assert [item["action"] for item in history["items"]] == ["edit", "approve"]
        assert history["items"][1]["snapshot"]["evidence"][0] == evidence
        page = client.get(
            endpoint + "/reviews", params={"after": history["next_after"]}
        ).json()
        assert page["items"][0]["action"] == "dismiss"

        cleared = write_bundle(
            tmp_path, [post("deal", caption="A cooking class.")], name="removed.json"
        )
        assert wait_job(client, queue(client, cleared))["status"] == "completed"
        drain(client, key)
        assert client.get(endpoint).json()["active"] is False
        assert deal["id"] not in {item["id"] for item in listing(client, key)["items"]}
        assert deal["id"] in {
            item["id"] for item in listing(client, key, include_inactive=True)["items"]
        }


def test_profile_edits_rescan_aliases_and_keep_old_review_history(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    with client_for(store, enrichment=Enrichment(store, MissingModel())) as client:
        bundle = write_bundle(
            tmp_path, [post("old", caption="Paid partnership with Nova Glow.")]
        )
        assert wait_job(client, queue(client, bundle))["status"] == "completed"
        profile = profile_for(client)
        key = profile["id"]
        drain(client, key)
        (original,) = listing(client, key)["items"]
        endpoint = f"/v1/findings/{original['id']}/reviews"
        response = client.post(
            endpoint, json={"version": original["version"], "action": "approve"}
        )
        assert response.status_code == 200

        updated = {
            **PROFILE,
            "competitors": [{"name": "A Different Brand"}],
            "version": 1,
        }
        path = f"/v1/brand-profiles/{key}"
        assert client.put(path, json=updated).json()["version"] == 2
        assert client.put(path, json=updated).status_code == 409
        drain(client, key)
        assert {item["brand"]["role"] for item in listing(client, key)["items"]} == {
            "unassigned"
        }
        assert (
            client.get(endpoint).json()["items"][0]["snapshot"]["evidence"]
            == original["evidence"]
        )
        assert client.get(path + "-missing").status_code == 404
        assert (
            client.get(
                "/v1/findings", params={"profile_id": key, "limit": 101}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/brand-profiles", json=PROFILE, headers={"Authorization": ""}
            ).status_code
            == 401
        )
        second = profile_for(client)
        profiles = client.get("/v1/brand-profiles", params={"limit": 1}).json()
        assert profiles["items"][0]["id"] == key
        assert (
            client.get(
                "/v1/brand-profiles", params={"after": profiles["next_after"]}
            ).json()["items"][0]["id"]
            == second["id"]
        )


@pytest.mark.parametrize(
    "bad_brand",
    [
        {"name": "..."},
        {"name": "nova glow"},
        {"name": "Good", "aliases": ["Lumina"]},
        {"name": "Good", "handles": ["NOVAGLOW"]},
        {"name": "Good", "handles": ["..."]},
    ],
)
def test_profile_rejects_empty_or_ambiguous_aliases(bad_brand):
    with pytest.raises(ValueError):
        Profile.model_validate(
            {**PROFILE, "competitors": [PROFILE["competitors"][0], bad_brand]}
        )


def test_reviews_resume_after_upgrade_from_populated_v2(tmp_path):
    store = Store(tmp_path / "previous.sqlite3")
    with store.connect() as db:
        db.executescript(SCHEMA + RETRIEVAL_SCHEMA + "PRAGMA user_version=2;")
        for number in range(30):
            key = post_identity("demo_studio", str(number))
            row = db.execute(
                """
                INSERT INTO posts (public_id,creator,source_id,published_on,permalink)
                VALUES (?,'demo_studio',?,'2026-01-01','https://example.invalid')
            """,
                (key, str(number)),
            ).lastrowid
            add_passages(
                db,
                row,
                key,
                "prepared",
                [Passage("caption", "Paid partnership with Blue Spring.")],
            )
    store.initialize()
    backup = next(tmp_path.glob("previous.sqlite3.v2-*.bak"))
    with sqlite3.connect(backup) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM passages").fetchone()[0] == 30
    first = Reviews(store)
    key = first.save_profile(Profile.model_validate(PROFILE))["id"]
    assert first.step()
    remaining = first.profile(key)["posts_pending"]
    assert 0 < remaining < 30
    restarted = Reviews(Store(store.database))
    while restarted.step():
        pass
    assert restarted.profile(key)["posts_pending"] == 0
    assert len(restarted.list(key, None, 0, 100)["items"]) == 30


def test_cli_import_question_and_review(tmp_path):
    database = tmp_path / "cli.sqlite3"
    bundle = write_bundle(
        tmp_path,
        [
            post(
                "clip",
                transcript=[transcript("Paid partnership with Blue Spring.", 7300)],
            )
        ],
    )
    config = tmp_path / "profile.json"
    config.write_text(json.dumps(PROFILE), encoding="utf-8-sig")
    command = [sys.executable, "-m", "peitho", "--db", str(database)]

    def run(*args):
        return subprocess.check_output(
            [*command, *map(str, args)], text=True, timeout=20
        )

    assert "Indexed 1 posts" in run("import", bundle)
    answer = json.loads(run("ask", "@DEMO_STUDIO", "Has she talked about Blue Spring?"))
    assert (
        answer["status"] == "supported" and answer["citations"][0]["start_ms"] == 7300
    )
    profile = json.loads(run("vetting", "create-profile", config))
    assert json.loads(run("vetting", "index")) == {"status": "complete"}
    (finding,) = json.loads(run("vetting", "findings", profile["id"]))["items"]
    decision = tmp_path / "review.json"
    decision.write_text(
        json.dumps({"action": "dismiss", "version": finding["version"]}),
        encoding="utf-8",
    )
    assert (
        json.loads(run("vetting", "review", finding["id"], decision))["status"]
        == "dismissed"
    )


def test_replacing_media_invalidates_live_approval_and_preserves_old_snapshot(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    media = ControlledMedia()
    slide = tmp_path / "sponsorship.png"
    slide.write_bytes(b"Paid partnership with Blue Spring.")
    manifest = write_bundle(
        tmp_path,
        [
            post(
                "slide",
                post_type="carousel",
                media=[{"kind": "image", "path": slide.name}],
            )
        ],
    )
    with client_for(
        store, JobRunner(store, media), Enrichment(store, MissingModel())
    ) as client:
        profile = profile_for(client)["id"]
        media.allow.set()
        assert wait_job(client, queue(client, manifest))["status"] == "completed"
        drain(client, profile)
        (original,) = listing(client, profile)["items"]
        old_quote = original["evidence"][0]
        assert old_quote["slide"] == 1
        endpoint = f"/v1/findings/{original['id']}"
        approved = client.post(
            endpoint + "/reviews",
            json={"action": "approve", "version": original["version"]},
        ).json()
        assert approved["status"] == "approved"
        media.started.clear()
        media.allow.clear()
        slide.write_bytes(b"Picked up Blue Spring on the way home.")
        job = queue(client, manifest)
        try:
            assert media.started.wait(10)
            assert client.get(endpoint).json()["status"] == "needs_review"
            assert (
                client.get(f"/v1/evidence/{old_quote['evidence_id']}").status_code
                == 404
            )
            stale = client.post(
                endpoint + "/reviews",
                json={
                    "action": "approve",
                    "version": approved["version"],
                    "previous_review_id": approved["review"]["id"],
                },
            )
            assert stale.status_code == 409
        finally:
            media.allow.set()
        assert wait_job(client, job)["status"] == "completed"
        drain(client, profile)
        current = client.get(endpoint).json()
        assert (
            current["status"] == "needs_review" and current["tier"] == "organic_mention"
        )
        assert client.get(endpoint + "/reviews").json()["items"][0]["snapshot"][
            "evidence"
        ] == [old_quote]


def test_profile_revision_prevents_publication_of_in_flight_scan(tmp_path, monkeypatch):
    store = Store(tmp_path / "archive.sqlite3")
    store.initialize()
    with store.connect() as db:
        public_id = post_identity("demo_studio", "deal")
        post_id = db.execute(
            """
            INSERT INTO posts(public_id,creator,source_id,published_on,permalink)
            VALUES (?,'demo_studio','deal','2026-01-01','https://example.invalid')
        """,
            (public_id,),
        ).lastrowid
        add_passages(
            db,
            post_id,
            public_id,
            "prepared",
            [Passage("caption", "Paid partnership with Nova Glow.")],
        )
    service = Reviews(store)
    profile = service.save_profile(Profile.model_validate(PROFILE))["id"]
    scan = Detector.scan
    rewrite = ProfileUpdate.model_validate({**PROFILE, "competitors": [], "version": 1})

    def edit_during_scan(detector, passages):
        result = scan(detector, passages)
        assert service.save_profile(rewrite, profile)["version"] == 2
        return result

    with monkeypatch.context() as edits:
        edits.setattr(Detector, "scan", edit_during_scan)
        assert not service.step()
    assert service.list(profile, None, 0, 100)["items"] == []
    assert service.profile(profile)["posts_pending"] == 1
    assert service.step()
    (finding,) = service.list(profile, None, 0, 100)["items"]
    assert finding["brand"]["role"] == "unassigned"


@pytest.mark.archive_scale
@pytest.mark.skipif(
    os.getenv("PEITHO_RUN_REVIEW_SCALE") != "1", reason="large findings benchmark"
)
def test_large_findings_scan_resumes_with_a_bounded_cursor(tmp_path):
    store = Store(tmp_path / "large.sqlite3")
    store.initialize()
    count = 100_000
    with store.connect() as db:
        db.executemany(
            """INSERT INTO posts(id,public_id,creator,source_id,published_on,permalink) VALUES
            (?,?,?,?,?,'https://example.invalid')""",
            (
                (
                    i,
                    f"post-{i}",
                    f"archive{i % 100:02d}",
                    str(i),
                    date(2026, 1, i % 28 + 1).isoformat(),
                )
                for i in range(1, count + 1)
            ),
        )
        db.executemany(
            """INSERT INTO passages(public_id,post_id,source_kind,text) VALUES
            (?,?,'caption',?)""",
            (
                (
                    f"ev-{i}",
                    i,
                    "Gifted by Blue Spring."
                    if i % 101 == 0
                    else "An unrelated archive entry.",
                )
                for i in range(1, count + 1)
            ),
        )
    runner = Reviews(store)
    profile = runner.save_profile(Profile.model_validate(PROFILE))["id"]
    started = time.monotonic()
    for _ in range(20):
        assert runner.step()
    assert 0 < runner.profile(profile)["posts_pending"] < count
    restarted = Reviews(Store(store.database))
    while restarted.step():
        pass
    assert restarted.profile(profile)["posts_pending"] == 0
    with store.connect(read_only=True) as db:
        assert db.execute("SELECT count(*) FROM findings").fetchone()[0] == count // 101
    print(
        f"findings_scale posts={count} creators=100 elapsed_s={time.monotonic() - started:.2f}"
    )
