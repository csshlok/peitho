from __future__ import annotations

import os
import subprocess
import time
import wave
from pathlib import Path

import pytest
from test_backend import client_for, post, queue, wait_job, write_bundle

from peitho.store import Store

HERE = Path(__file__).resolve().parents[1]
pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(
        os.name != "nt" or os.environ.get("PEITHO_RUN_MEDIA_TESTS") != "1",
        reason="Requires Windows Speech and prepared local model files",
    ),
]


def real_clip(directory):
    import av
    import numpy as np

    wave = directory / "statement.wav"
    script = """
Add-Type -AssemblyName System.Speech
$voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$voice.Rate = -2
$voice.SetOutputToWaveFile($env:PEITHO_FIXTURE_WAVE)
$voice.Speak('Our current sunscreen contains zinc oxide. Zinc oxide is the active ingredient in this sunscreen.')
$voice.Dispose()
"""
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        env={**os.environ, "PEITHO_FIXTURE_WAVE": str(wave)},
        check=True,
        timeout=20,
    )
    out = directory / "video.mp4"
    with av.open(str(wave)) as speech, av.open(str(out), "w") as video:
        audio = video.add_stream("aac", rate=16_000)
        track = video.add_stream("mpeg4", rate=2)
        track.width = track.height = 96
        track.pix_fmt = "yuv420p"
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16_000)
        samples = 0
        for frame in speech.decode(audio=0):
            for converted in resampler.resample(frame):
                samples += converted.samples
                for packet in audio.encode(converted):
                    video.mux(packet)
        for converted in resampler.resample(None):
            for packet in audio.encode(converted):
                video.mux(packet)
        for packet in audio.encode():
            video.mux(packet)
        for _ in range(max(1, round(samples / 8000))):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((96, 96, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in track.encode(frame):
                video.mux(packet)
        for packet in track.encode():
            video.mux(packet)
    return out


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_real_transcription_and_ocr(tmp_path, monkeypatch, device):
    if device == "cuda" and os.environ.get("PEITHO_RUN_CUDA_TESTS") != "1":
        pytest.skip(
            "Enable with PEITHO_RUN_CUDA_TESTS=1 after installing the GPU dependencies"
        )
    from PIL import Image, ImageDraw, ImageFont

    monkeypatch.setenv("PEITHO_WHISPER_DEVICE", device)
    monkeypatch.setenv("PEITHO_OCR_LANGUAGES", "por+eng")
    monkeypatch.setenv(
        "PEITHO_WHISPER_MODEL",
        os.environ.get(
            "PEITHO_WHISPER_MODEL", str(HERE / ".peitho/models/whisper-tiny")
        ),
    )
    monkeypatch.setenv(
        "PEITHO_TESSDATA",
        os.environ.get("PEITHO_TESSDATA", str(HERE / ".peitho/models/tessdata")),
    )
    image = Image.new("RGB", (1120, 260), "white")
    font = ImageFont.truetype(str(Path(os.environ["WINDIR"]) / "Fonts/arial.ttf"), 58)
    ImageDraw.Draw(image).multiline_text(
        (40, 35), "PARCERIA PAGA\nProteção para a pele", font=font, fill="black"
    )
    image.save(tmp_path / "slide.png")
    clip = real_clip(tmp_path)
    with wave.open(str(tmp_path / "silent.wav"), "wb") as silence:
        silence.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        silence.writeframes(bytes(64_000))
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    bundle = write_bundle(
        tmp_path,
        [
            post(
                "real",
                caption="A real media acceptance fixture",
                post_type="carousel",
                media=[
                    {"kind": "video", "path": clip.name},
                    {"kind": "image", "path": "slide.png"},
                ],
            ),
            post(
                "broken",
                caption="Another searchable caption",
                media=[{"kind": "video", "path": "broken.mp4"}],
            ),
            post("silent", media=[{"kind": "video", "path": "silent.wav"}]),
        ],
    )
    store = Store(tmp_path / "archive.sqlite3")
    began = time.perf_counter()
    with client_for(store) as client:
        job = queue(client, bundle)
        status = wait_job(client, job)
        assert status["status"] == "completed", client.get(
            f"/v1/jobs/{job}/media"
        ).json()
        assert status["media"] == {
            "total": 4,
            "transcribed": 1,
            "recognized": 1,
            "failed": 1,
            "no_speech": 1,
        }
        speech = client.get(
            "/v1/search", params={"q": "zinc oxide", "source_kind": "transcript"}
        ).json()
        assert speech and speech[0]["language"] == "en"
        assert (
            0 <= speech[0]["start_ms"] < speech[0]["end_ms"] and speech[0]["slide"] == 1
        )
        slides = client.get(
            "/v1/search", params={"q": "protecao", "source_kind": "ocr"}
        ).json()
        assert slides[0]["slide"] == 2
        assert client.get(
            "/v1/search", params={"q": "another searchable", "source_kind": "caption"}
        ).json()
        assert not list(store.work.glob("media-*"))
    print(
        f"local_media device={device} wall_s={time.perf_counter() - began:.2f} "
        f"speech_start_ms={speech[0]['start_ms']} speech_end_ms={speech[0]['end_ms']}"
    )
