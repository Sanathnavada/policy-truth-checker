"""Small CPU-only inference adapter, isolated from the checker and its rules."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import json
import os
import sys

from .models import MODEL_FILE, model_directory, verify_models


@dataclass(frozen=True)
class NLIScores:
    entailment: float
    contradiction: float
    neutral: float


class SemanticBackend(Protocol):
    """NLI arguments are (premise, hypothesis); None means unsafely long input."""

    def embed(self, texts: list[str]): ...
    def nli(self, pairs: list[tuple[str, str]]) -> list[NLIScores | None]: ...


class OnnxBackend:
    def __init__(self, directory: Path | None = None, *, threads: int = 2, batch_size: int = 8):
        if threads < 1 or batch_size < 1:
            raise ValueError("Threads and batch size must be positive.")
        # ORT 1DS telemetry must be disabled before its native library loads.
        # If a caller imported a telemetry-enabled runtime first, do not claim
        # this class can retroactively guarantee an offline initialization.
        if "onnxruntime" in sys.modules and os.environ.get("ORT_DISABLE_TELEMETRY") != "1":
            raise ValueError("Set ORT_DISABLE_TELEMETRY=1 before importing ONNX Runtime, or start a fresh process.")
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ValueError("Install the optional semantic dependencies: pip install -r requirements-semantic.txt") from exc
        ort.disable_telemetry_events()
        self.np = np
        self.batch_size = batch_size
        directory = Path(directory) if directory else model_directory()
        verify_models(directory)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.sessions = {}
        self.tokenizers = {}
        for name in ("embed", "nli"):
            self.sessions[name] = ort.InferenceSession(str(directory / name / MODEL_FILE), sess_options=options,
                                                       providers=["CPUExecutionProvider"])
            tokenizer = Tokenizer.from_file(str(directory / name / "tokenizer.json"))
            tokenizer.no_padding()
            tokenizer.no_truncation()
            self.tokenizers[name] = tokenizer
        config = json.loads((directory / "nli/config.json").read_text(encoding="utf-8"))
        self.labels = {str(label).lower(): int(i) for i, label in config["id2label"].items()}
        if set(self.labels) != {"entailment", "contradiction", "neutral"}:
            raise ValueError("NLI model has unexpected labels.")
        self.nli_max_length = config["max_position_embeddings"]

    def _run(self, kind: str, encodings):
        np = self.np
        size = max(len(e.ids) for e in encodings)
        data = {name: [] for name in ("input_ids", "attention_mask", "token_type_ids")}
        for e in encodings:
            padding = [0] * (size - len(e.ids))
            data["input_ids"].append(e.ids + padding)
            data["attention_mask"].append(e.attention_mask + padding)
            data["token_type_ids"].append(e.type_ids + padding)
        session = self.sessions[kind]
        inputs = {item.name: np.asarray(data[item.name], dtype=np.int64) for item in session.get_inputs()}
        output = session.run(None, inputs)[0]
        if not np.isfinite(output).all():
            raise ValueError("Model returned non-finite values.")
        return output, inputs["attention_mask"]

    def embed(self, texts: list[str]):
        """Mask-aware mean pooling, L2 normalized for cosine dot products.

        The embedding model card specifies a 256-token limit. Long passages
        may be truncated for retrieval only (never for verification).
        """
        np = self.np
        tokenizer = self.tokenizers["embed"]
        tokenizer.enable_truncation(max_length=256)
        result = []
        for i in range(0, len(texts), self.batch_size):
            encodings = tokenizer.encode_batch(texts[i:i + self.batch_size])
            output, mask = self._run("embed", encodings)
            pooled = (output * mask[..., None]).sum(axis=1) / np.maximum(mask.sum(axis=1, keepdims=True), 1)
            result.append((pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)).astype(np.float32))
        return np.concatenate(result) if result else np.empty((0, 384), dtype=np.float32)

    def nli(self, pairs: list[tuple[str, str]]) -> list[NLIScores | None]:
        np = self.np
        encoded = self.tokenizers["nli"].encode_batch(pairs)
        # Never verify a claim against a silently truncated premise or hypothesis.
        valid = [(i, e) for i, e in enumerate(encoded) if len(e.ids) <= self.nli_max_length]
        result: list[NLIScores | None] = [None] * len(pairs)
        # Dynamic quantization can make a pair's logits depend on the other
        # samples/padding in its batch. Verify each pair independently.
        for pair in valid:
            batch = [pair]
            logits, _ = self._run("nli", [e for _, e in batch])
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            for (i, _), row in zip(batch, probs):
                result[i] = NLIScores(**{label: float(row[idx]) for label, idx in self.labels.items()})
        return result
