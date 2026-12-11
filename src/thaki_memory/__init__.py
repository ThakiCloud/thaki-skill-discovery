"""thaki-memory: local, CPU-first long-term memory and retrieval for agents."""

from .encoders import Embedder, HashingEmbedder, OnnxCrossEncoder, OnnxEmbedder, Reranker
from .index import NumpyIndex, QdrantIndex, VectorIndex
from .memory import EmbedderMismatchError, Memory, MemoryItem, SearchResult
from .registry import (
    DEFAULT_EMBEDDER,
    EMBEDDERS,
    RERANKERS,
    ModelSpec,
    register_embedder,
    register_reranker,
)
from .skills import (
    SkillDoc,
    SkillHit,
    SkillIndex,
    load_skill_dir,
    mcp_tools_to_docs,
    parse_skill_md,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "DEFAULT_EMBEDDER",
    "EMBEDDERS",
    "RERANKERS",
    "Embedder",
    "EmbedderMismatchError",
    "HashingEmbedder",
    "Memory",
    "MemoryItem",
    "ModelSpec",
    "NumpyIndex",
    "OnnxCrossEncoder",
    "OnnxEmbedder",
    "QdrantIndex",
    "Reranker",
    "SearchResult",
    "SkillDoc",
    "SkillHit",
    "SkillIndex",
    "VectorIndex",
    "load_skill_dir",
    "mcp_tools_to_docs",
    "parse_skill_md",
    "register_embedder",
    "register_reranker",
]
