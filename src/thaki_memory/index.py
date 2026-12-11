"""Dense vector indexes. SQLite always holds the vectors; an index is a derived view.

``NumpyIndex`` (default) is exact brute-force cosine over an in-memory matrix rebuilt from
SQLite. ``QdrantIndex`` mirrors vectors into Qdrant (local path, ``:memory:`` or a server
URL) and needs ``pip install 'thaki-memory[qdrant]'``.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np


class VectorIndex(Protocol):
    def rebuild(self, ids: Sequence[str], vectors: np.ndarray) -> None: ...

    def upsert(self, ids: Sequence[str], vectors: np.ndarray) -> None: ...

    def delete(self, ids: Sequence[str]) -> None: ...

    def query(
        self, vector: np.ndarray, limit: int, allowed: Sequence[str] | None = None
    ) -> list[tuple[str, float]]: ...


class NumpyIndex:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._pos: dict[str, int] = {}
        self._mat: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    def rebuild(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        self._ids = list(ids)
        self._pos = {m: i for i, m in enumerate(self._ids)}
        self._mat = np.asarray(vectors, dtype=np.float32)

    def upsert(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        # Memory rebuilds the numpy index from SQLite after every write; nothing to do.
        return None

    def delete(self, ids: Sequence[str]) -> None:
        return None

    def query(
        self, vector: np.ndarray, limit: int, allowed: Sequence[str] | None = None
    ) -> list[tuple[str, float]]:
        if not self._ids or limit <= 0:
            return []
        rows: np.ndarray
        if allowed is None:
            rows = np.arange(len(self._ids))
        else:
            rows = np.array([self._pos[a] for a in allowed if a in self._pos], dtype=np.int64)
            if rows.size == 0:
                return []
        # numpy 2.x on macOS Accelerate emits spurious FP warnings from matmul on finite
        # inputs; results are exact (checked against an elementwise sum). Silence them.
        with np.errstate(all="ignore"):
            sims = self._mat[rows] @ np.asarray(vector, dtype=np.float32)
        top = np.argsort(-sims, kind="stable")[:limit]
        return [(self._ids[int(rows[i])], float(sims[i])) for i in top]


def _point_id(mid: str) -> str:
    try:
        return str(uuid.UUID(mid))
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"thaki-memory:{mid}"))


class QdrantIndex:
    """Experimental. Exercised by the test-suite only in Qdrant local (in-process) mode."""

    def __init__(
        self,
        dim: int,
        *,
        location: str = ":memory:",
        url: str | None = None,
        collection: str = "thaki_memory",
        client: Any = None,
    ) -> None:
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as e:  # pragma: no cover - depends on extras
            raise ImportError("pip install 'thaki-memory[qdrant]' to use QdrantIndex") from e
        self._m = models
        if client is not None:
            self._c = client
        elif url:
            self._c = QdrantClient(url=url)
        elif location == ":memory:":
            self._c = QdrantClient(":memory:")
        else:
            self._c = QdrantClient(path=location)
        self.collection = collection
        self.dim = dim
        if not self._c.collection_exists(collection):
            self._c.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def rebuild(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        self._c.delete_collection(self.collection)
        self._c.create_collection(
            self.collection,
            vectors_config=self._m.VectorParams(size=self.dim, distance=self._m.Distance.COSINE),
        )
        self.upsert(ids, vectors)

    def upsert(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        if not len(ids):
            return
        pts = [
            self._m.PointStruct(id=_point_id(m), vector=v.tolist(), payload={"mid": m})
            for m, v in zip(ids, np.asarray(vectors, dtype=np.float32), strict=True)
        ]
        self._c.upsert(self.collection, points=pts)

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._c.delete(
                self.collection,
                points_selector=self._m.PointIdsList(points=[_point_id(m) for m in ids]),
            )

    def query(
        self, vector: np.ndarray, limit: int, allowed: Sequence[str] | None = None
    ) -> list[tuple[str, float]]:
        flt = None
        if allowed is not None:
            if not allowed:
                return []
            flt = self._m.Filter(
                must=[self._m.HasIdCondition(has_id=[_point_id(a) for a in allowed])]
            )
        res = self._c.query_points(
            self.collection,
            query=np.asarray(vector, dtype=np.float32).tolist(),
            limit=limit,
            query_filter=flt,
            with_payload=True,
        )
        return [(p.payload["mid"], float(p.score)) for p in res.points]
