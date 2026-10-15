import json
import os
import subprocess
import sys
import time
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import pytest
from test_backend import client_for, post, queue, wait_job, write_bundle
from test_retrieval import insert_post, transcript, wait_for

from peitho.embeddings import MAX_TOKENS, EmbeddingModel
from peitho.enrichment import Enrichment
from peitho.store import Passage, Store

MODEL_ROOT = Path(__file__).resolve().parents[1] / ".peitho" / "models"
pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(
        os.getenv("PEITHO_RUN_MODEL_TESTS") != "1",
        reason="requires prepared local E5 files",
    ),
]

CORPUS = (
    (
        "sunscreen",
        "Uso um protetor solar mineral com óxido de zinco para proteger a pele do sol.",
        "Does she wear mineral SPF containing zinc oxide?",
        "Qual filtro físico ela aplica no rosto?",
    ),
    (
        "epoxy",
        "Estou restaurando a mesa antiga com resina epóxi transparente para cobrir as rachaduras.",
        "How did she repair the cracks in a piece of wooden furniture?",
        "O que ela usou para restaurar a mesa velha?",
    ),
    (
        "coffee",
        "Moí o café na hora e fiz a extração com uma prensa francesa.",
        "How does she brew her freshly ground beans?",
        "Qual método ela usou para preparar o café?",
    ),
    (
        "sourdough",
        "Deixo o pão de fermentação natural descansar durante a noite na geladeira.",
        "Does her sourdough dough proof overnight in the fridge?",
        "Onde o pão de levain passa a noite?",
    ),
    (
        "tripod",
        "Levei um tripé leve para fotografar as estrelas de madrugada na serra.",
        "What gear did she bring for nighttime astrophotography?",
        "Com que equipamento ela fotografou o céu noturno?",
    ),
    (
        "shoes",
        "Antes da maratona eu amaciei os tênis de corrida treinando em distâncias curtas.",
        "How did she break in her running shoes?",
        "Como ela preparou os calçados para a maratona?",
    ),
    (
        "orchid",
        "Evito regar a orquídea até que o substrato seque para as raízes não apodrecerem.",
        "What is her advice about watering orchids to avoid root rot?",
        "Quando é seguro pôr água na orquídea?",
    ),
    (
        "cat",
        "Estou acostumando o gato à caixa de transporte com petiscos antes de ir ao veterinário.",
        "How did she prepare her cat for a vet visit?",
        "Como acostumou o felino a viajar na caixa?",
    ),
    (
        "helmet",
        "Troquei o capacete da bicicleta depois da queda porque absorveu o impacto.",
        "Did she replace her cycling helmet after a crash?",
        "Por que ela comprou outra proteção para pedalar?",
    ),
    (
        "flight",
        "A companhia aérea extraviou minha mala e abri um chamado no balcão de bagagens.",
        "What did she do when the airline lost her suitcase?",
        "Onde ela reclamou da mala que sumiu no voo?",
    ),
    (
        "mint",
        "A hortelã ficou num vaso separado para não tomar conta da horta inteira.",
        "Why does she grow mint separately in a pot?",
        "Como controla a expansão da hortelã na horta?",
    ),
    (
        "battery",
        "Ativo o modo avião para economizar bateria do celular quando fico sem sinal.",
        "How does she save her phone battery when out of cell range?",
        "O que faz no telefone quando perde o sinal?",
    ),
    (
        "socks",
        "Para caminhar na neve, coloquei meias de lã grossa dentro das botas impermeáveis.",
        "What kind of socks does she wear on snowy hikes?",
        "Que meias usou para caminhar na neve?",
    ),
    (
        "paint",
        "Passei uma camada de tinta antimofo no teto do banheiro depois de secar a infiltração.",
        "How did she prevent mildew on her bathroom ceiling?",
        "O que passou no teto para impedir o bolor?",
    ),
    (
        "bus",
        "Fiz toda a viagem de ônibus noturno e economizei uma diária de hotel.",
        "How did she travel overnight without paying for another hotel night?",
        "Como deixou de pagar uma diária na viagem?",
    ),
    (
        "glasses",
        "Uso óculos polarizados para evitar o reflexo da água quando pesco no lago.",
        "How does she cut through water glare while fishing?",
        "O que ela usa para enxergar na água sem reflexo?",
    ),
    (
        "basil",
        "Congelei folhas de manjericão em cubos com azeite para temperar a massa.",
        "How does she preserve basil for pasta dishes?",
        "Como guardou o manjericão para usar no macarrão?",
    ),
    (
        "guitar",
        "Afinei o violão de ouvido, usando a quinta casa como referência para as cordas.",
        "How did she tune an acoustic guitar without an electronic tuner?",
        "Como acertou a afinação das cordas sem afinador?",
    ),
    (
        "running-watch",
        "Desliguei as notificações do relógio esportivo durante o treino para manter o foco.",
        "How did she avoid being distracted by her fitness watch?",
        "O que fez com as notificações para se concentrar no treino?",
    ),
    (
        "wardrobe",
        "Doamos os casacos de inverno que não usamos para um abrigo do bairro.",
        "What did she do with the unused winter coats?",
        "Quem recebeu os agasalhos que estavam sobrando?",
    ),
)


def test_real_model_bilingual_retrieval_and_original_citation(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    store = Store(tmp_path / "model.sqlite3")
    model = EmbeddingModel(MODEL_ROOT)
    key = model.identity()
    long = "Uma longa introdução sobre cafés, praias e viagens. " * 75 + CORPUS[0][1]
    windows = model.windows(key, long)
    assert len(windows) > 2 and all(len(item.tokens) <= MAX_TOKENS for item in windows)
    assert windows[0].start == 0 and windows[-1].end == len(long)
    assert all(item.tokens[:3] == windows[0].tokens[:3] for item in windows)
    assert all(a.start < b.start < a.end < b.end for a, b in pairwise(windows))
    archive = write_bundle(
        tmp_path,
        [
            post(
                name,
                published_on="2024-01-01" if i == 0 else "2025-12-02",
                post_type="reel",
                transcript=[transcript(text, 12400 if i == 0 else 0)],
            )
            for i, (name, text, _, _) in enumerate(CORPUS)
        ],
    )
    other = write_bundle(
        tmp_path,
        [post("unrelated-creator", caption="Zinc oxide sunscreen")],
        name="other.json",
        creator="other",
    )
    with client_for(store, enrichment=Enrichment(store, model)) as client:
        for bundle in (archive, other):
            assert wait_job(client, queue(client, bundle))["status"] == "completed"
        wait_for(
            client,
            lambda status: (
                status["vectors"] == len(CORPUS) + 1 and not status["passages_pending"]
            ),
        )
        endpoint = "/v1/search"
        results = {language: {"hybrid": [], "keyword": []} for language in ("en", "pt")}
        times = []
        for expected, _, english, portuguese in CORPUS:
            for language, query_text in (("en", english), ("pt", portuguese)):
                for mode in ("hybrid", "keyword"):
                    start = perf_counter()
                    response = client.get(
                        endpoint,
                        params={
                            "q": query_text,
                            "mode": mode,
                            "creator": "demo_studio",
                            "limit": 5,
                        },
                    )
                    if mode == "hybrid":
                        times.append((perf_counter() - start) * 1000)
                    assert response.status_code == 200, response.text
                    results[language][mode].append(
                        expected in {item["source_id"] for item in response.json()}
                    )
        scores = {
            language: {mode: sum(hits) / len(hits) for mode, hits in modes.items()}
            for language, modes in results.items()
        }
        print(
            json.dumps(
                {
                    "hit_at_5": scores,
                    "queries_per_language": len(CORPUS),
                    "model": key,
                    "small_archive_hybrid_p95_ms": round(sorted(times)[37], 1),
                }
            ),
            flush=True,
        )
        assert all(modes["hybrid"] >= 0.8 for modes in scores.values())
        params = {
            "q": CORPUS[0][2],
            "mode": "semantic",
            "creator": "demo_studio",
            "end": "2024-01-01",
        }
        response = client.get(endpoint, params=params)
        assert response.status_code == 200, response.text
        (evidence,) = response.json()
        assert (evidence["source_id"], evidence["start_ms"], evidence["text"]) == (
            "sunscreen",
            12400,
            CORPUS[0][1],
        )
        span = evidence.pop("matched_span")
        assert evidence["text"][span["start_char"] : span["end_char"]] == CORPUS[0][1]
        assert client.get(f"/v1/evidence/{evidence['evidence_id']}").json() == evidence
        assert (
            client.get(endpoint, params={**params, "creator": "no_posts"}).json() == []
        )


def test_native_embedding_cli_recovers_from_a_forced_stop(tmp_path, monkeypatch):
    model = EmbeddingModel(MODEL_ROOT)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("PEITHO_EMBEDDING_MODEL", str(model.path.resolve()))
    store = Store(tmp_path / "restart.sqlite3")
    store.initialize()
    text = "Notas de viagem sobre cafés, praias e estrelas. " * 600 + CORPUS[0][1]
    windows = model.windows(model.identity(), text)
    with store.connect() as db:
        insert_post(db, "studio", "long", [Passage("caption", text)])
    command = [sys.executable, "-m", "peitho", "--db", str(store.database), "index"]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as child:
        try:
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline and child.poll() is None:
                with store.connect(read_only=True) as db:
                    saved = db.execute(
                        "SELECT id, window FROM embedding_vectors ORDER BY window"
                    ).fetchall()
                if 0 < len(saved) < len(windows):
                    break
                time.sleep(0.05)
            else:
                pytest.fail(
                    "The indexer did not commit a partial window batch before stopping"
                )
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=10)
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True, timeout=120
    )
    status = json.loads(completed.stdout)
    assert status["passages_pending"] == 0 and status["vectors"] == len(windows)
    with store.connect(read_only=True) as db:
        rows = db.execute(
            "SELECT id, window, start_char, end_char FROM embedding_vectors ORDER BY window"
        ).fetchall()
    assert [(row["id"], row["window"]) for row in saved] == [
        (row["id"], row["window"]) for row in rows[: len(saved)]
    ]
    assert [(row["start_char"], row["end_char"]) for row in rows] == [
        (window.start, window.end) for window in windows
    ]
