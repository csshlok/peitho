import json
import time

import pytest

from peitho.detection import Detector
from peitho.review import Profile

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
