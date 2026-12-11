"""Skill / tool discovery: find the few skills or MCP tools relevant to a request.

``SkillIndex`` indexes ``SKILL.md`` files and MCP tool descriptors, and returns the
top-K matches by dense (SkillRet-style) + BM25 hybrid search.

Security model: skill files are *untrusted data*. This module only reads them as text. It
never executes, imports or evals anything from them, never follows a symlink out of the
indexed root, caps file size, and sends nothing over the network (the only network access
is the one-time model download done by the ONNX embedder, if you choose one).
Returned ``description`` strings are untrusted too - do not paste them into a privileged
prompt without the same care you give any third-party text.

Document template for the encoder matches the SkillRet evaluation: ``name | description |
body[:512]`` (queries are encoded bare, CLS pooling, 256 tokens).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .bm25 import BM25
from .encoders import Embedder, resolve_embedder

MAX_FILE_BYTES = 256 * 1024
BODY_CHARS = 512
DEFAULT_SKILL_EMBEDDER = "skillret-edge-22m"
Mode = Literal["hybrid", "dense", "bm25"]

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean(text: str) -> str:
    return _CTRL.sub(" ", unicodedata.normalize("NFC", text)).strip()


@dataclass(frozen=True)
class SkillDoc:
    id: str
    name: str
    description: str
    body: str = ""
    kind: Literal["skill", "mcp_tool"] = "skill"
    source: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        return f"{self.name} | {self.description} | {self.body[:BODY_CHARS]}"

    def digest(self) -> str:
        return hashlib.sha256(self.text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SkillHit:
    id: str
    name: str
    description: str
    kind: str
    source: str
    score: float  # fused ranking score (RRF) in hybrid mode, else the raw mode score
    dense: float | None = None
    bm25: float | None = None


def parse_skill_md(text: str, fallback_name: str) -> tuple[str, str, str]:
    """Return (name, description, body) from a SKILL.md string. Never raises on bad input.

    Understands the usual ``---`` front matter with ``name:`` and ``description:`` (plain,
    quoted, or ``>`` / ``|`` block scalars). Anything else falls back to the file's first
    heading / paragraph. No YAML library is used, so nothing in the file can run.
    """
    text = text.replace("\r\n", "\n")
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end != -1:
            front, body = text[4:end], text[end + 4 :].lstrip("\n")
            key: str | None = None
            style = ""
            buf: list[str] = []

            def flush() -> None:
                if key is not None:
                    sep = "\n" if style == "|" else " "
                    meta[key] = sep.join(s.strip() for s in buf).strip()

            for line in front.split("\n"):
                m = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
                if m and not line.startswith((" ", "\t")):
                    flush()
                    key, val = m.group(1).lower(), m.group(2).strip()
                    style = val[:1] if val[:1] in (">", "|") else ""
                    buf = [] if style else [val.strip("'\"")]
                elif key is not None and (line.startswith((" ", "\t")) or not line.strip()):
                    buf.append(line)
            flush()
    name = _clean(meta.get("name", "")) or fallback_name
    desc = _clean(meta.get("description", ""))
    if not desc:
        for para in re.split(r"\n\s*\n", body):
            if para.lstrip().startswith("#"):
                continue  # headings are not descriptions
            p = _clean(para)
            if p:
                desc = p[:400]
                break
    return name, desc, _clean(body)


def load_skill_dir(root: str | Path, *, pattern: str = "SKILL.md") -> list[SkillDoc]:
    """Read every ``SKILL.md`` under ``root``. Symlinks leaving ``root`` are skipped."""
    root_p = Path(root).resolve()
    docs: list[SkillDoc] = []
    for path in sorted(root_p.rglob(pattern)):
        try:
            real = path.resolve()
            if not real.is_relative_to(root_p) or not real.is_file():
                continue
            if real.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = real.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = str(real.relative_to(root_p))
        name, desc, body = parse_skill_md(raw, fallback_name=real.parent.name or real.stem)
        docs.append(SkillDoc(id=f"skill:{rel}", name=name, description=desc, body=body, source=rel))
    return docs


def mcp_tools_to_docs(tools: Iterable[dict[str, Any]], *, server: str = "") -> list[SkillDoc]:
    """Turn MCP ``tools/list`` entries (name, description, inputSchema) into index docs.

    The argument names and their descriptions go into the body so a query that mentions
    "repository" can find a tool whose schema has a ``repo`` argument.
    """
    docs: list[SkillDoc] = []
    for t in tools:
        name = _clean(str(t.get("name", "")))
        if not name:
            continue
        props = (t.get("inputSchema") or {}).get("properties") or {}
        parts = []
        if isinstance(props, dict):
            for arg, spec in props.items():
                d = spec.get("description", "") if isinstance(spec, dict) else ""
                parts.append(f"{arg}: {d}".strip(": "))
        docs.append(
            SkillDoc(
                id=f"mcp:{server}:{name}",
                name=name,
                description=_clean(str(t.get("description", ""))),
                body=_clean("; ".join(parts)),
                kind="mcp_tool",
                source=server,
            )
        )
    return docs


class SkillIndex:
    """In-memory skill/tool index with incremental updates and optional on-disk cache.

    ``embedder`` is a registry name (default ``skillret-edge-22m``), an ``Embedder`` object,
    or ``"hashing"`` for a model-free lexical fallback.
    """

    def __init__(
        self,
        embedder: Embedder | str | None = DEFAULT_SKILL_EMBEDDER,
        *,
        device: str = "cpu",
        model_dir: str | Path | None = None,
        cache_path: str | Path | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = resolve_embedder(embedder, device=device, model_dir=model_dir)
        self.cache_path = Path(cache_path) if cache_path else None
        self.rrf_k = rrf_k
        self._docs: dict[str, SkillDoc] = {}
        self._vecs: dict[str, np.ndarray] = {}
        self._digest: dict[str, str] = {}
        self._bm25: BM25 | None = None
        self._order: list[str] = []
        self._mat: np.ndarray | None = None
        self._load_cache()

    def __len__(self) -> int:
        return len(self._docs)

    # ---- indexing -------------------------------------------------------------------
    def load_directory(self, root: str | Path, *, prune: bool = True) -> dict[str, int]:
        docs = load_skill_dir(root)
        return self.sync(docs, prune_kind="skill" if prune else None)

    def add_mcp_tools(
        self, tools: Iterable[dict[str, Any]], *, server: str = "", prune: bool = True
    ) -> dict[str, int]:
        docs = mcp_tools_to_docs(tools, server=server)
        return self.sync(docs, prune_kind="mcp_tool" if prune else None, prune_source=server)

    def sync(
        self,
        docs: Sequence[SkillDoc],
        *,
        prune_kind: str | None = None,
        prune_source: str | None = None,
    ) -> dict[str, int]:
        """Add/replace ``docs``; embed only new or changed ones; optionally drop the rest."""
        new = changed = 0
        todo: list[SkillDoc] = []
        for d in docs:
            dig = d.digest()
            if d.id not in self._docs:
                new += 1
            elif self._digest.get(d.id) != dig:
                changed += 1
            else:
                self._docs[d.id] = d  # metadata-only refresh, vector reused
                continue
            self._docs[d.id] = d
            self._digest[d.id] = dig
            todo.append(d)
        if todo:
            vecs = self.embedder.embed_documents([d.text() for d in todo])
            for d, v in zip(todo, vecs, strict=True):
                self._vecs[d.id] = np.asarray(v, dtype=np.float32)
        removed = 0
        if prune_kind is not None:
            keep = {d.id for d in docs}
            for did in [
                i
                for i, d in self._docs.items()
                if d.kind == prune_kind
                and i not in keep
                and (prune_source is None or d.source == prune_source or d.kind == "skill")
            ]:
                self._drop(did)
                removed += 1
        self._rebuild()
        self._save_cache()
        return {"new": new, "changed": changed, "removed": removed, "total": len(self._docs)}

    def remove(self, doc_id: str) -> bool:
        if doc_id not in self._docs:
            return False
        self._drop(doc_id)
        self._rebuild()
        self._save_cache()
        return True

    def _drop(self, did: str) -> None:
        self._docs.pop(did, None)
        self._vecs.pop(did, None)
        self._digest.pop(did, None)

    def _rebuild(self) -> None:
        self._order = list(self._docs)
        if self._order:
            self._mat = np.stack([self._vecs[i] for i in self._order]).astype(np.float32)
            self._bm25 = BM25().fit(self._docs[i].text() for i in self._order)
        else:
            self._mat, self._bm25 = None, None

    # ---- search ---------------------------------------------------------------------
    def search(
        self, query: str, *, top_k: int = 5, mode: Mode = "hybrid", kind: str | None = None
    ) -> list[SkillHit]:
        if not self._order or self._mat is None or self._bm25 is None or top_k <= 0:
            return []
        rows = [
            i for i, did in enumerate(self._order) if kind is None or self._docs[did].kind == kind
        ]
        if not rows:
            return []
        dense = bm = None
        if mode in ("hybrid", "dense"):
            q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
            with np.errstate(all="ignore"):
                dense = self._mat[rows] @ q
        if mode in ("hybrid", "bm25"):
            bm = np.asarray(self._bm25.scores(query, rows), dtype=np.float32)
        if mode == "dense":
            assert dense is not None
            fused = dense
        elif mode == "bm25":
            assert bm is not None
            fused = bm
        else:
            assert dense is not None and bm is not None
            fused = np.zeros(len(rows), dtype=np.float32)
            for s in (dense, bm):
                rank = np.empty(len(rows), dtype=np.int64)
                rank[np.argsort(-s, kind="stable")] = np.arange(len(rows))
                contrib = 1.0 / (self.rrf_k + rank + 1)
                if s is bm:
                    contrib = np.where(bm > 0, contrib, 0.0)  # no lexical overlap = no vote
                fused += contrib.astype(np.float32)
        top = np.argsort(-fused, kind="stable")[:top_k]
        out: list[SkillHit] = []
        for j in top:
            d = self._docs[self._order[rows[int(j)]]]
            out.append(
                SkillHit(
                    id=d.id,
                    name=d.name,
                    description=d.description,
                    kind=d.kind,
                    source=d.source,
                    score=float(fused[j]),
                    dense=None if dense is None else float(dense[j]),
                    bm25=None if bm is None else float(bm[j]),
                )
            )
        return out

    def select(
        self,
        query: str,
        *,
        max_k: int = 5,
        min_dense: float | None = None,
        rel_dense: float | None = None,
        kind: str | None = None,
    ) -> list[SkillHit]:
        """Dynamic Top-K: hits from a dense-ranked shortlist, thinned by score cut-offs.

        ``min_dense`` drops hits below an absolute cosine; ``rel_dense`` drops hits below
        ``rel_dense * best``. Both default to off: the thresholds are model-specific and
        have NOT been validated - calibrate them on your own catalogue before relying on
        them to hide tools from an agent.
        """
        hits = self.search(query, top_k=max_k, mode="hybrid", kind=kind)
        if not hits:
            return hits
        dense_scores = [h.dense for h in hits if h.dense is not None]
        best = max(dense_scores) if dense_scores else 0.0
        keep = []
        for h in hits:
            ds = h.dense if h.dense is not None else 0.0
            if min_dense is not None and ds < min_dense:
                continue
            if rel_dense is not None and ds < rel_dense * best:
                continue
            keep.append(h)
        return keep

    # ---- cache ----------------------------------------------------------------------
    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        ids = list(self._docs)
        meta = {
            "embedder": self.embedder.name,
            "docs": [{**asdict(self._docs[i]), "digest": self._digest[i]} for i in ids],
        }
        mat = np.stack([self._vecs[i] for i in ids]) if ids else np.zeros((0, 0), np.float32)
        tmp = self.cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), vecs=mat)
        tmp.replace(self.cache_path)

    def _load_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            with np.load(self.cache_path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                vecs = z["vecs"]
        except (OSError, ValueError, KeyError):
            return
        if meta.get("embedder") != self.embedder.name:
            return  # different model: stale vectors must never be mixed in
        for rec, v in zip(meta["docs"], vecs, strict=True):
            dig = rec.pop("digest")
            d = SkillDoc(**rec)
            self._docs[d.id] = d
            self._digest[d.id] = dig
            self._vecs[d.id] = v.astype(np.float32)
        self._rebuild()
