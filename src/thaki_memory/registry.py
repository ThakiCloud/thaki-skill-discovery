"""Model registry: a short name -> everything needed to run an ONNX encoder.

Changing the default embedder is a one-line edit of ``DEFAULT_EMBEDDER`` (or set the
``THAKI_MEMORY_EMBEDDER`` environment variable, or pass ``embedder=`` to ``Memory``).

Revisions are pinned to the commit that was inspected when the entry was added, so a
silent upstream change can never alter stored vectors. License and ONNX availability
were read from the Hugging Face model API on 2026-12-10; pooling, prefixes and max length were
re-checked against each model card and its sentence-transformers config files on 2026-12-11
(see README, "Why these defaults", and tests/test_models_and_mcp.py).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

Pooling = Literal["cls", "mean"]
Purpose = Literal["general-memory", "skill-retrieval", "rerank"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    revision: str
    license: str
    purpose: Purpose
    onnx_file: str = "onnx/model.onnx"
    pooling: Pooling = "cls"
    query_prefix: str = ""
    doc_prefix: str = ""
    max_length: int = 512
    dim: int = 0  # 0 for cross-encoders
    normalize: bool = True
    languages: tuple[str, ...] = ("en",)
    onnx_mb: float = 0.0  # size of onnx_file on the Hub, informational
    notes: str = ""
    extra: dict[str, str] = field(default_factory=dict)


EMBEDDERS: dict[str, ModelSpec] = {
    "multilingual-e5-small": ModelSpec(
        name="multilingual-e5-small",
        repo="intfloat/multilingual-e5-small",
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        license="MIT",
        purpose="general-memory",
        pooling="mean",
        query_prefix="query: ",
        doc_prefix="passage: ",
        max_length=512,
        dim=384,
        languages=("multilingual",),
        onnx_mb=470.3,
        notes="Default: covers Korean and other non-English text. Large download for its size.",
    ),
    "bge-small-en-v1.5": ModelSpec(
        name="bge-small-en-v1.5",
        repo="BAAI/bge-small-en-v1.5",
        revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        license="MIT",
        purpose="general-memory",
        pooling="cls",
        query_prefix="Represent this sentence for searching relevant passages: ",
        max_length=512,
        dim=384,
        languages=("en",),
        onnx_mb=133.1,
        notes="English-only alternative with a smaller download.",
    ),
    # Skill (tool) retrieval profiles. Trained to pick a skill out of a catalogue for a
    # request; not trained or evaluated on general conversational memory, English vocab
    # only. Use for tool routing, not as the default memory encoder.
    "skillret-edge-22m": ModelSpec(
        name="skillret-edge-22m",
        repo="ThakiCloud/SKILLRET-Edge-22M",
        revision="14dcfa6e09b47c474f21708c716b7c763393d115",
        license="Apache-2.0",
        purpose="skill-retrieval",
        pooling="cls",
        max_length=256,
        dim=384,
        languages=("en",),
        onnx_mb=90.4,
        notes="Queries are encoded bare (query_prefix.json = none).",
    ),
    "skillret-edge-109m": ModelSpec(
        name="skillret-edge-109m",
        repo="ThakiCloud/SKILLRET-Edge-109M",
        revision="6af4b961f467bc8a56f6f784cb0d54405a6d7177",
        license="Apache-2.0",
        purpose="skill-retrieval",
        pooling="cls",
        max_length=256,
        dim=768,
        languages=("en",),
        onnx_mb=435.8,
        notes="Queries are encoded bare (query_prefix.json = none).",
    ),
}

RERANKERS: dict[str, ModelSpec] = {
    "ms-marco-minilm-l6-v2": ModelSpec(
        name="ms-marco-minilm-l6-v2",
        repo="cross-encoder/ms-marco-MiniLM-L6-v2",
        revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
        license="Apache-2.0",
        purpose="rerank",
        max_length=512,
        languages=("en",),
        onnx_mb=91.0,
    ),
    "bge-reranker-base": ModelSpec(
        name="bge-reranker-base",
        repo="BAAI/bge-reranker-base",
        revision="2cfc18c9415c912f9d8155881c133215df768a70",
        license="MIT",
        purpose="rerank",
        max_length=512,
        languages=("en", "zh"),
        onnx_mb=1112.5,
    ),
}

# One line to change the project-wide default general-memory embedder.
DEFAULT_EMBEDDER = "multilingual-e5-small"


def default_embedder_name() -> str:
    return os.environ.get("THAKI_MEMORY_EMBEDDER", DEFAULT_EMBEDDER)


def register_embedder(spec: ModelSpec, *, overwrite: bool = False) -> None:
    if spec.name in EMBEDDERS and not overwrite:
        raise ValueError(f"embedder {spec.name!r} already registered")
    if spec.dim <= 0:
        raise ValueError("embedder spec needs dim > 0")
    EMBEDDERS[spec.name] = spec


def register_reranker(spec: ModelSpec, *, overwrite: bool = False) -> None:
    if spec.name in RERANKERS and not overwrite:
        raise ValueError(f"reranker {spec.name!r} already registered")
    RERANKERS[spec.name] = spec


def get_embedder_spec(name: str) -> ModelSpec:
    try:
        return EMBEDDERS[name]
    except KeyError:
        raise KeyError(f"unknown embedder {name!r}; known: {sorted(EMBEDDERS)}") from None


def get_reranker_spec(name: str) -> ModelSpec:
    try:
        return RERANKERS[name]
    except KeyError:
        raise KeyError(f"unknown reranker {name!r}; known: {sorted(RERANKERS)}") from None
