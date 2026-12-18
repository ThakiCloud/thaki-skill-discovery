"""Embedder / reranker interfaces and implementations.

* ``HashingEmbedder`` - deterministic feature hashing, no model, no download. Used by the
  test-suite and usable as an offline fallback (lexical quality only).
* ``OnnxEmbedder`` / ``OnnxCrossEncoder`` - run a registry entry with ONNX Runtime. Heavy
  imports and the weight download happen on first use, never at construction or import.

Anything with the same methods can be passed to ``Memory`` - the interfaces are Protocols.
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .bm25 import tokenize
from .registry import ModelSpec, get_embedder_spec, get_reranker_spec


@runtime_checkable
class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return float32 array (len(texts), dim), L2-normalised."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return float32 array (dim,), L2-normalised."""
        ...


@runtime_checkable
class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, query: str, docs: Sequence[str]) -> np.ndarray:
        """Return one relevance score per doc (higher is better)."""
        ...


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


class HashingEmbedder:
    """Feature-hashing bag of words + character trigrams. No model weights.

    Similarity is lexical, not semantic. Its purpose is tests and offline smoke use.
    """

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hashing-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [f"#{t[i : i + 3]}" for t in toks for i in range(max(1, len(t) - 2))]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self._dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return _l2(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def _providers(device: str) -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    wanted = {"cuda": "CUDAExecutionProvider", "coreml": "CoreMLExecutionProvider"}.get(device)
    if wanted is None:
        raise ValueError(f"unsupported device {device!r} (cpu, cuda, coreml)")
    if wanted not in available:
        raise RuntimeError(f"{wanted} not available in this onnxruntime build: {available}")
    return [wanted, "CPUExecutionProvider"]


def _configure_tokenizer(tok: Any, *, max_length: int) -> Any:
    """Apply truncation and padding to a HF ``tokenizers`` object; return the encoder to use.

    ``tokenizers`` < 1.0 configures the ``Tokenizer`` in place (``enable_truncation`` and
    ``enable_padding``) and encodes with it. From 1.0 the ``Tokenizer`` is a builder: set
    ``truncation``/``padding`` and call ``compile()``. Both paths return an object whose
    ``encode_batch`` takes single texts or (query, document) pairs and yields ``.ids``,
    ``.attention_mask`` and ``.type_ids``.
    """
    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max_length)
        tok.enable_padding()
        return tok
    from tokenizers import Padding, Truncation

    tok.truncation = Truncation(max_length=max_length)
    tok.padding = Padding()
    return tok.compile()


class _OnnxModel:
    """Lazy holder for (tokenizer, session). Thread-safe first load."""

    def __init__(
        self,
        spec: ModelSpec,
        device: str,
        model_dir: str | os.PathLike[str] | None,
        threads: int | None,
    ) -> None:
        self.spec = spec
        self.device = device
        self.model_dir = Path(model_dir) if model_dir else None
        self.threads = threads
        self._lock = threading.Lock()
        self._tok: Any = None
        self._sess: Any = None
        self._inputs: set[str] = set()

    def _fetch(self, filename: str) -> str:
        if self.model_dir is not None:
            p = self.model_dir / filename
            if not p.exists():
                raise FileNotFoundError(f"{p} missing (model_dir given, no download attempted)")
            return str(p)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:  # pragma: no cover - depends on extras
            raise ImportError("pip install 'thaki-memory[onnx]' to use ONNX models") from e
        return hf_hub_download(self.spec.repo, filename, revision=self.spec.revision)

    def load(self) -> tuple[Any, Any]:
        if self._sess is not None:
            return self._tok, self._sess
        with self._lock:
            if self._sess is None:
                try:
                    import onnxruntime as ort
                    from tokenizers import Tokenizer
                except ImportError as e:  # pragma: no cover - depends on extras
                    raise ImportError("pip install 'thaki-memory[onnx]' to use ONNX models") from e
                tok = _configure_tokenizer(
                    Tokenizer.from_file(self._fetch("tokenizer.json")),
                    max_length=self.spec.max_length,
                )
                opts = ort.SessionOptions()
                if self.threads:
                    opts.intra_op_num_threads = self.threads
                sess = ort.InferenceSession(
                    self._fetch(self.spec.onnx_file),
                    sess_options=opts,
                    providers=_providers(self.device),
                )
                self._inputs = {i.name for i in sess.get_inputs()}
                self._tok = tok
                self._sess = sess
        return self._tok, self._sess

    def run(self, encodings: list[Any]) -> list[np.ndarray]:
        _, sess = self.load()
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
        feed = {k: v for k, v in feed.items() if k in self._inputs}
        return [mask, *sess.run(None, feed)]


class OnnxEmbedder:
    def __init__(
        self,
        spec: ModelSpec | str,
        *,
        device: str = "cpu",
        model_dir: str | os.PathLike[str] | None = None,
        threads: int | None = None,
        batch_size: int = 32,
    ) -> None:
        self.spec = get_embedder_spec(spec) if isinstance(spec, str) else spec
        self._model = _OnnxModel(self.spec, device, model_dir, threads)
        self.batch_size = batch_size

    @property
    def name(self) -> str:
        return f"{self.spec.repo}@{self.spec.revision[:12]}"

    @property
    def dim(self) -> int:
        return self.spec.dim

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        tok, _ = self._model.load()
        chunks: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            enc = tok.encode_batch(list(texts[i : i + self.batch_size]))
            mask, hidden, *_ = self._model.run(enc)
            if hidden.ndim == 2:  # model already pooled
                pooled = hidden
            elif self.spec.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                m = mask[..., None].astype(np.float32)
                pooled = (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)
            chunks.append(pooled.astype(np.float32))
        out = np.concatenate(chunks) if chunks else np.zeros((0, self.dim), np.float32)
        if out.shape[1] != self.dim:
            raise ValueError(f"{self.spec.name}: got dim {out.shape[1]}, registry says {self.dim}")
        return _l2(out) if self.spec.normalize else out

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.spec.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.spec.query_prefix + text])[0]


class OnnxCrossEncoder:
    def __init__(
        self,
        spec: ModelSpec | str,
        *,
        device: str = "cpu",
        model_dir: str | os.PathLike[str] | None = None,
        threads: int | None = None,
        batch_size: int = 16,
    ) -> None:
        self.spec = get_reranker_spec(spec) if isinstance(spec, str) else spec
        self._model = _OnnxModel(self.spec, device, model_dir, threads)
        self.batch_size = batch_size

    @property
    def name(self) -> str:
        return f"{self.spec.repo}@{self.spec.revision[:12]}"

    def score(self, query: str, docs: Sequence[str]) -> np.ndarray:
        tok, _ = self._model.load()
        out: list[np.ndarray] = []
        for i in range(0, len(docs), self.batch_size):
            enc = tok.encode_batch([(query, d) for d in docs[i : i + self.batch_size]])
            _, logits, *_ = self._model.run(enc)
            out.append(np.asarray(logits, dtype=np.float32).reshape(len(enc), -1)[:, 0])
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def resolve_embedder(
    embedder: Embedder | str | None,
    *,
    device: str = "cpu",
    model_dir: str | os.PathLike[str] | None = None,
) -> Embedder:
    from .registry import default_embedder_name

    if embedder is None:
        embedder = default_embedder_name()
    if isinstance(embedder, str):
        if embedder.startswith("hashing"):
            _, _, d = embedder.partition("-")
            return HashingEmbedder(int(d) if d else 256)
        return OnnxEmbedder(embedder, device=device, model_dir=model_dir)
    if not isinstance(embedder, Embedder):
        raise TypeError("embedder must implement name, dim, embed_documents, embed_query")
    return embedder


def resolve_reranker(reranker: Reranker | str | None, *, device: str = "cpu") -> Reranker | None:
    if reranker is None or not isinstance(reranker, str):
        return reranker
    return OnnxCrossEncoder(reranker, device=device)
