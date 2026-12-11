from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from thaki_memory import HashingEmbedder, Memory

TOPICS = ["coffee", "python", "seoul", "gpu", "music"]


class TopicEmbedder:
    """Fake embedder: one axis per known topic word, plus a 'rest' axis. Counts calls."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def name(self) -> str:
        return "fake-topic-6"

    @property
    def dim(self) -> int:
        return len(TOPICS) + 1

    def _v(self, text: str) -> np.ndarray:
        t = text.lower()
        v = np.array([1.0 if w in t else 0.0 for w in TOPICS] + [0.1], dtype=np.float32)
        return v / np.linalg.norm(v)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        return np.stack([self._v(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        self.calls += 1
        return self._v(text)


class ReverseReranker:
    """Fake cross-encoder: prefers shorter documents."""

    name = "fake-reverse"

    def score(self, query: str, docs: Sequence[str]) -> np.ndarray:
        return np.array([-len(d) for d in docs], dtype=np.float32)


@pytest.fixture
def topic_embedder() -> TopicEmbedder:
    return TopicEmbedder()


@pytest.fixture
def mem(tmp_path, topic_embedder) -> Memory:
    m = Memory(tmp_path / "mem.db", embedder=topic_embedder)
    yield m
    m.close()


@pytest.fixture
def hashing() -> HashingEmbedder:
    return HashingEmbedder(128)
