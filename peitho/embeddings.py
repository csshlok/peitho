from __future__ import annotations

import os
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

from .media import revision
from .store import fingerprint

REPO = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DIMENSIONS = 384
MAX_TOKENS = 256
OVERLAP = 32


class ModelUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Window:
    tokens: tuple[int, ...]
    start: int
    end: int


class EmbeddingModel:
    def __init__(self, models: Path):
        self.path = Path(
            os.environ.get(
                "PEITHO_EMBEDDING_MODEL", models / "multilingual-e5-small/onnx"
            )
        )
        self.lock = Lock()
        self.loaded_key: str | None = None
        self.session = None
        self.tokenizer = None
        self.pad_id = 1

    def identity(self) -> str:
        if not all(find_spec(name) for name in ("numpy", "onnxruntime", "tokenizers")):
            raise ModelUnavailable("Install the Peitho retrieval dependencies.")
        files = [self.path / name for name in ("model.onnx", "tokenizer.json")]
        if not all(file.is_file() for file in files):
            raise ModelUnavailable(
                "Download the local model with peitho prepare-retrieval."
            )
        try:
            return "e5-v2:" + fingerprint(MAX_TOKENS, OVERLAP, *map(revision, files))
        except OSError as error:
            raise ModelUnavailable(
                "Could not read the local embedding model files."
            ) from error

    def runtime(self, key: str):
        with self.lock:
            if self.loaded_key == key:
                return self.tokenizer, self.session, self.pad_id
            if self.identity() != key:
                raise ModelUnavailable(
                    "The embedding model files changed during indexing. Try again."
                )
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
                tokenizer.no_truncation()
                if any(
                    tokenizer.token_to_id(token) is None
                    for token in ("<s>", "</s>", "<pad>")
                ):
                    raise ValueError("Missing E5 tokenizer special tokens")
                options = ort.SessionOptions()
                options.intra_op_num_threads = min(4, os.cpu_count() or 1)
                options.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    str(self.path / "model.onnx"),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                if "last_hidden_state" not in {
                    output.name for output in session.get_outputs()
                }:
                    raise ValueError("Missing embedding output")
            except Exception as error:
                raise ModelUnavailable(
                    "The local E5 model could not load. Check or replace the prepared files."
                ) from error
            if self.identity() != key:
                raise ModelUnavailable(
                    "The embedding model files changed during indexing. Try again."
                )
            self.tokenizer = tokenizer
            self.pad_id = tokenizer.token_to_id("<pad>")
            self.session = session
            self.loaded_key = key
            return self.tokenizer, self.session, self.pad_id

    def windows(self, key: str, text: str, *, query: bool = False) -> list[Window]:
        tokenizer, _, _ = self.runtime(key)
        prefix = "query: " if query else "passage: "
        encoding = tokenizer.encode(prefix + text, add_special_tokens=False)
        header = tuple(
            token
            for token, (_, end) in zip(encoding.ids, encoding.offsets, strict=True)
            if end <= len(prefix)
        )
        body = [
            (token, max(0, start - len(prefix)), end - len(prefix))
            for token, (start, end) in zip(encoding.ids, encoding.offsets, strict=True)
            if end > len(prefix)
        ]
        first, last = tokenizer.token_to_id("<s>"), tokenizer.token_to_id("</s>")
        budget = MAX_TOKENS - len(header) - 2
        result = []
        for start in range(0, len(body), budget - OVERLAP):
            chunk = body[start : start + budget]
            tokens = (first, *header, *(part[0] for part in chunk), last)
            result.append(Window(tokens, chunk[0][1], chunk[-1][2]))
            if query or start + budget >= len(body):
                break
        return result

    def encode(self, key: str, windows: list[Window]):
        import numpy as np

        _, session, pad_id = self.runtime(key)
        length = max(len(item.tokens) for item in windows)
        ids = np.full((len(windows), length), pad_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        for index, item in enumerate(windows):
            ids[index, : len(item.tokens)] = item.tokens
            mask[index, : len(item.tokens)] = 1
        inputs = {"input_ids": ids, "attention_mask": mask}
        if any(node.name == "token_type_ids" for node in session.get_inputs()):
            inputs["token_type_ids"] = np.zeros_like(ids)
        try:
            with self.lock:
                hidden = session.run(["last_hidden_state"], inputs)[0]
            pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if (
                pooled.shape != (len(windows), DIMENSIONS)
                or not np.isfinite(pooled).all()
                or (norms == 0).any()
            ):
                raise ValueError("Unexpected embedding dimensions or values")
            return np.asarray(pooled / norms, dtype="<f4")
        except Exception as error:
            raise ModelUnavailable(
                "The local embedding runtime could not encode this text."
            ) from error

    def query(self, key: str, text: str):
        windows = self.windows(key, text, query=True)
        if not windows:
            raise ValueError("query has no searchable tokens")
        return self.encode(key, windows)[0]


def prepare_retrieval(models: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        REPO,
        revision=REVISION,
        token=False,
        local_dir=models / "multilingual-e5-small",
        allow_patterns=["onnx/model.onnx", "onnx/tokenizer.json"],
    )
