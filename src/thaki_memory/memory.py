"""``Memory``: add / search / forget / export over a single SQLite file."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .bm25 import BM25
from .encoders import Embedder, Reranker, resolve_embedder, resolve_reranker
from .index import NumpyIndex, VectorIndex

SCHEMA_VERSION = "1"
Mode = Literal["hybrid", "dense", "bm25"]
Filter = Mapping[str, Any] | Callable[[dict[str, Any]], bool]


class EmbedderMismatchError(ValueError):
    """The store was written with a different embedder; vectors would not be comparable."""


@dataclass(frozen=True)
class MemoryItem:
    id: str
    text: str
    metadata: dict[str, Any]
    created_at: float


@dataclass(frozen=True)
class SearchResult:
    id: str
    text: str
    metadata: dict[str, Any]
    created_at: float
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


def _match(meta: dict[str, Any], flt: Filter | None) -> bool:
    if flt is None:
        return True
    if callable(flt):
        return bool(flt(meta))
    for key, want in flt.items():
        if key not in meta:
            return False
        have = meta[key]
        if isinstance(want, (list, tuple, set, frozenset)):
            if have not in want:
                return False
        elif have != want:
            return False
    return True


class Memory:
    """Long-term memory for an agent, stored locally in one SQLite file.

    Construction never downloads or loads a model; the embedder loads on the first
    ``add`` or dense/hybrid ``search``. ``search(mode="bm25")``, ``forget``, ``get`` and
    ``export`` never touch a model.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] = ":memory:",
        *,
        embedder: Embedder | str | None = None,
        reranker: Reranker | str | None = None,
        device: str = "cpu",
        hybrid: bool = True,
        rrf_k: int = 60,
        index: VectorIndex | None = None,
        model_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.path = str(path)
        self.device = device
        self.hybrid = hybrid
        self.rrf_k = rrf_k
        self._lock = threading.RLock()
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=30.0)
        self._db.execute("PRAGMA busy_timeout=30000")
        # forget() must not leave the deleted text readable in free pages of the file.
        self._db.execute("PRAGMA secure_delete=ON")
        if self.path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        with self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, text TEXT NOT NULL,"
                " metadata TEXT NOT NULL, created_at REAL NOT NULL, vector BLOB NOT NULL)"
            )
        stored = dict(self._db.execute("SELECT key, value FROM meta").fetchall())
        if embedder is None and stored.get("embedder_ref"):
            embedder = stored["embedder_ref"]
        ref = embedder if isinstance(embedder, str) else None
        self.embedder: Embedder = resolve_embedder(embedder, device=device, model_dir=model_dir)
        self.reranker: Reranker | None = resolve_reranker(reranker, device=device)
        if "embedder" in stored and stored["embedder"] != self.embedder.name:
            self._db.close()
            raise EmbedderMismatchError(
                f"{self.path} was written with embedder {stored['embedder']!r}; got "
                f"{self.embedder.name!r}. Open with the original embedder or export and re-add."
            )
        if "embedder" not in stored:
            with self._db:
                rows = {
                    "schema_version": SCHEMA_VERSION,
                    "embedder": self.embedder.name,
                    "dim": str(self.embedder.dim),
                }
                if ref:
                    rows["embedder_ref"] = ref
                self._db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", rows.items())
        self._index: VectorIndex = index if index is not None else NumpyIndex()
        self._dirty = True
        self._data_version = -1
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._metas: list[dict[str, Any]] = []
        self._created: list[float] = []
        self._bm25: BM25 | None = None

    # ------------------------------------------------------------------ cache
    def _refresh(self) -> None:
        """Reload rows if this or another connection/process changed the file."""
        dv = self._db.execute("PRAGMA data_version").fetchone()[0]
        if not self._dirty and dv == self._data_version:
            return
        rows = self._db.execute(
            "SELECT id, text, metadata, created_at, vector FROM memories ORDER BY created_at, id"
        ).fetchall()
        self._ids = [r[0] for r in rows]
        self._texts = [r[1] for r in rows]
        self._metas = [json.loads(r[2]) for r in rows]
        self._created = [r[3] for r in rows]
        dim = self.embedder.dim
        vecs = (
            np.stack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
            if rows
            else np.zeros((0, dim), dtype=np.float32)
        )
        if isinstance(self._index, NumpyIndex) or self._data_version == -1:
            self._index.rebuild(self._ids, vecs)
        self._bm25 = None
        self._dirty = False
        self._data_version = dv

    # ------------------------------------------------------------------ write
    def add(
        self, text: str, metadata: Mapping[str, Any] | None = None, *, id: str | None = None
    ) -> str:
        """Store one memory and return its id. An existing ``id`` is overwritten."""
        return self.add_many(
            [text],
            [metadata] if metadata is not None else None,
            ids=[id] if id is not None else None,
        )[0]

    def add_many(
        self,
        texts: Sequence[str],
        metadatas: Sequence[Mapping[str, Any] | None] | None = None,
        *,
        ids: Sequence[str | None] | None = None,
    ) -> list[str]:
        if isinstance(texts, str):
            raise TypeError("add_many expects a sequence of strings")
        n = len(texts)
        metadatas = list(metadatas) if metadatas is not None else [None] * n
        ids_in = list(ids) if ids is not None else [None] * n
        if len(metadatas) != n or len(ids_in) != n:
            raise ValueError("texts, metadatas and ids must have the same length")
        for t in texts:
            if not isinstance(t, str) or not t.strip():
                raise ValueError("memory text must be a non-empty string")
        metas = [dict(m) if m else {} for m in metadatas]
        blobs = [json.dumps(m, ensure_ascii=False, sort_keys=True) for m in metas]
        out_ids = [i if i is not None else uuid.uuid4().hex for i in ids_in]
        if n == 0:
            return []
        vecs = np.asarray(self.embedder.embed_documents(list(texts)), dtype=np.float32)
        if vecs.shape != (n, self.embedder.dim):
            raise ValueError(f"embedder returned {vecs.shape}, expected {(n, self.embedder.dim)}")
        now = time.time()
        with self._lock:
            with self._db:
                self._db.executemany(
                    "INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?, ?)",
                    [
                        (i, t, b, now, v.tobytes())
                        for i, t, b, v in zip(out_ids, texts, blobs, vecs, strict=True)
                    ],
                )
            self._index.upsert(out_ids, vecs)
            self._dirty = True
        return out_ids

    def forget(self, id: str) -> bool:
        """Delete one memory. Returns False if it did not exist.

        The row is removed and, with SQLite ``secure_delete`` on, its bytes are overwritten in
        the database file. Until the next WAL checkpoint (at the latest when the last
        connection closes) an older copy can still sit in the ``-wal`` file.
        """
        with self._lock:
            with self._db:
                cur = self._db.execute("DELETE FROM memories WHERE id = ?", (id,))
            if cur.rowcount:
                self._index.delete([id])
                self._dirty = True
            return cur.rowcount > 0

    # ------------------------------------------------------------------ read
    def get(self, id: str) -> MemoryItem | None:
        with self._lock:
            r = self._db.execute(
                "SELECT id, text, metadata, created_at FROM memories WHERE id = ?", (id,)
            ).fetchone()
        return MemoryItem(r[0], r[1], json.loads(r[2]), r[3]) if r else None

    def __len__(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        rerank: bool = False,
        filter: Filter | None = None,
        mode: Mode | None = None,
        candidates: int | None = None,
    ) -> list[SearchResult]:
        """Return up to ``k`` memories, best first.

        mode: ``hybrid`` (dense + BM25 fused by reciprocal rank, default when the Memory
        was built with ``hybrid=True``), ``dense`` or ``bm25`` (no model needed).
        filter: dict of metadata equality / membership (list value), or a predicate.
        rerank: rescore the fused top ``candidates`` with the configured cross-encoder.
        """
        if k <= 0:
            return []
        mode = mode or ("hybrid" if self.hybrid else "dense")
        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"unknown mode {mode!r}")
        if rerank and self.reranker is None:
            raise ValueError("rerank=True needs Memory(reranker=...)")
        pool = max(candidates or 0, 4 * k, 50)
        qvec = self.embedder.embed_query(query) if mode != "bm25" else None

        with self._lock:
            self._refresh()
            rows = [i for i, m in enumerate(self._metas) if _match(m, filter)]
            if not rows:
                return []
            pos = {self._ids[i]: i for i in rows}
            allowed = None if len(rows) == len(self._ids) else [self._ids[i] for i in rows]
            dense: dict[int, float] = {}
            if qvec is not None:
                for mid, s in self._index.query(qvec, pool, allowed):
                    if mid in pos:
                        dense[pos[mid]] = s
            lex: dict[int, float] = {}
            if mode != "dense":
                if self._bm25 is None:
                    self._bm25 = BM25().fit(self._texts)
                scored = [
                    (i, s)
                    for i, s in zip(rows, self._bm25.scores(query, rows), strict=True)
                    if s > 0
                ]
                scored.sort(key=lambda x: -x[1])
                lex = dict(scored[:pool])
            if mode == "dense":
                fused = dict(dense)
            elif mode == "bm25":
                fused = dict(lex)
            else:
                fused = {}
                for ranking in (dense, lex):
                    for rank, i in enumerate(sorted(ranking, key=lambda j: -ranking[j])):
                        fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            order = sorted(fused, key=lambda i: (-fused[i], i))
            snapshot = [
                (i, self._ids[i], self._texts[i], self._metas[i], self._created[i])
                for i in order[: max(k, candidates or 20) if rerank else k]
            ]

        rr: dict[int, float] = {}
        if rerank and snapshot and self.reranker is not None:
            scores = self.reranker.score(query, [s[2] for s in snapshot])
            rr = {s[0]: float(x) for s, x in zip(snapshot, scores, strict=True)}
            snapshot.sort(key=lambda s: -rr[s[0]])
        return [
            SearchResult(
                id=mid,
                text=text,
                metadata=dict(meta),
                created_at=created,
                score=rr[i] if rr else fused[i],
                dense_score=dense.get(i),
                bm25_score=lex.get(i),
                rerank_score=rr.get(i),
            )
            for i, mid, text, meta, created in snapshot[:k]
        ]

    # ------------------------------------------------------------------ io
    def export(
        self, path: str | os.PathLike[str] | None = None, *, include_vectors: bool = False
    ) -> list[dict[str, Any]]:
        """Return all memories as dicts (oldest first); also write JSONL if ``path``."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, text, metadata, created_at, vector FROM memories"
                " ORDER BY created_at, id"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = asdict(MemoryItem(r[0], r[1], json.loads(r[2]), r[3]))
            if include_vectors:
                d["vector"] = np.frombuffer(r[4], dtype=np.float32).tolist()
            out.append(d)
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                for d in out:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return out

    def info(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "count": len(self),
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "reranker": self.reranker.name if self.reranker else None,
            "hybrid": self.hybrid,
            "index": type(self._index).__name__,
        }

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> Memory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
