from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import sys

import pytest

from thaki_memory import EMBEDDERS, RERANKERS, Memory, ModelSpec, OnnxEmbedder, register_embedder
from thaki_memory.encoders import _OnnxModel
from thaki_memory.mcp_server import make_tools
from thaki_memory.registry import DEFAULT_EMBEDDER, default_embedder_name


def test_registry_entries_are_pinned_and_licensed():
    for spec in [*EMBEDDERS.values(), *RERANKERS.values()]:
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), spec.name
        assert spec.license in {"MIT", "Apache-2.0"}, spec.name
    for spec in EMBEDDERS.values():
        assert spec.dim > 0 and spec.purpose in {"general-memory", "skill-retrieval"}
    assert EMBEDDERS[DEFAULT_EMBEDDER].purpose == "general-memory"
    assert EMBEDDERS["skillret-edge-22m"].purpose == "skill-retrieval"
    assert EMBEDDERS["skillret-edge-109m"].purpose == "skill-retrieval"


def test_default_embedder_env_override(monkeypatch):
    monkeypatch.setenv("THAKI_MEMORY_EMBEDDER", "bge-small-en-v1.5")
    assert default_embedder_name() == "bge-small-en-v1.5"


def test_register_embedder():
    spec = ModelSpec(
        name="my-model",
        repo="org/my-model",
        revision="0" * 40,
        license="Apache-2.0",
        purpose="general-memory",
        dim=8,
    )
    register_embedder(spec)
    try:
        with pytest.raises(ValueError):
            register_embedder(spec)
        assert OnnxEmbedder("my-model").dim == 8
    finally:
        EMBEDDERS.pop("my-model")


def test_onnx_embedder_is_lazy(tmp_path, monkeypatch):
    """Constructing a Memory with a real model name must not load or download anything."""

    def boom(self):  # noqa: ANN001
        raise AssertionError("model loaded")

    monkeypatch.setattr(_OnnxModel, "load", boom)
    before = set(sys.modules)
    m = Memory(tmp_path / "lazy.db", embedder="multilingual-e5-small")
    assert len(m) == 0
    assert m.export() == []
    assert m.forget("nope") is False
    assert m.search("anything", mode="bm25") == []
    assert "onnxruntime" not in set(sys.modules) - before
    with pytest.raises(AssertionError, match="model loaded"):
        m.add("this needs the model")
    m.close()


def test_mcp_tool_functions(tmp_path, hashing):
    m = Memory(tmp_path / "mcp.db", embedder=hashing)
    tools = make_tools(m)
    mid = tools["memory_add"]("the deploy runbook lives in docs/ops", {"src": "chat"})["id"]
    hits = tools["memory_search"]("runbook", k=3)
    assert hits[0]["id"] == mid and hits[0]["metadata"] == {"src": "chat"}
    assert tools["memory_search"]("runbook", filter={"src": "other"}) == []
    assert tools["memory_forget"](mid) == {"id": mid, "deleted": True}
    m.close()


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="mcp SDK not installed")
def test_mcp_server_registers_tools(tmp_path, hashing):
    from thaki_memory.mcp_server import build_server

    m = Memory(tmp_path / "srv.db", embedder=hashing)
    server = build_server(m)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"memory_add", "memory_search", "memory_forget"}
    m.close()


@pytest.mark.skipif(
    importlib.util.find_spec("qdrant_client") is None, reason="qdrant-client not installed"
)
def test_qdrant_index_matches_numpy(tmp_path, topic_embedder):
    from thaki_memory import QdrantIndex

    q = Memory(tmp_path / "q.db", embedder=topic_embedder, index=QdrantIndex(topic_embedder.dim))
    n = Memory(tmp_path / "n.db", embedder=topic_embedder)
    for m in (q, n):
        m.add("coffee and music", {"u": 1}, id="a")
        m.add("gpu notes", {"u": 2}, id="b")
        m.add("coffee only", {"u": 2}, id="c")
    for kw in ({}, {"filter": {"u": 2}}):
        assert [h.id for h in q.search("coffee", k=3, mode="dense", **kw)] == [
            h.id for h in n.search("coffee", k=3, mode="dense", **kw)
        ]
    q.forget("c")
    assert "c" not in [h.id for h in q.search("coffee", k=3, mode="dense")]
    q.close()
    n.close()


# Expected settings, copied from each model card and its sentence-transformers config files
# (1_Pooling/config.json, sentence_bert_config.json, config_sentence_transformers.json,
# query_prefix.json) at the pinned revision, checked 2026-12-11. A registry edit that drifts
# from the card fails here.
CARD_SETTINGS = {
    # name: (pooling, query_prefix, doc_prefix, max_length, dim)
    "multilingual-e5-small": ("mean", "query: ", "passage: ", 512, 384),
    "bge-small-en-v1.5": (
        "cls",
        "Represent this sentence for searching relevant passages: ",
        "",
        512,
        384,
    ),
    "skillret-edge-22m": ("cls", "", "", 256, 384),
    "skillret-edge-109m": ("cls", "", "", 256, 768),
}
RERANKER_MAX_LENGTH = {"ms-marco-minilm-l6-v2": 512, "bge-reranker-base": 512}


def test_registry_matches_model_cards():
    for name, (pooling, qp, dp, max_len, dim) in CARD_SETTINGS.items():
        s = EMBEDDERS[name]
        assert (s.pooling, s.query_prefix, s.doc_prefix, s.max_length, s.dim) == (
            pooling,
            qp,
            dp,
            max_len,
            dim,
        ), name
        assert s.normalize, name  # every card's pipeline ends with 2_Normalize
    assert set(CARD_SETTINGS) == set(EMBEDDERS)
    for name, max_len in RERANKER_MAX_LENGTH.items():
        assert RERANKERS[name].max_length == max_len
    assert set(RERANKER_MAX_LENGTH) == set(RERANKERS)


def _skillret_22m_dir() -> str:
    """Local directory with SKILLRET-Edge-22M (tokenizer.json + onnx/model.onnx).

    Uses THAKI_MEMORY_ONNX_SMOKE_DIR if set; otherwise downloads the pinned revision into
    the Hugging Face cache (about 90 MB, once) and reuses it afterwards, including with
    HF_HUB_OFFLINE=1. Skips only when the files are not cached and the Hub is unreachable.
    """
    if os.environ.get("THAKI_MEMORY_ONNX_SMOKE_DIR"):
        return os.environ["THAKI_MEMORY_ONNX_SMOKE_DIR"]
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.utils import (
        EntryNotFoundError,
        GatedRepoError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    spec = EMBEDDERS["skillret-edge-22m"]
    try:
        tok = hub.hf_hub_download(spec.repo, "tokenizer.json", revision=spec.revision)
        hub.hf_hub_download(spec.repo, spec.onnx_file, revision=spec.revision)
    except LocalEntryNotFoundError as e:
        pytest.skip(f"model not cached and Hugging Face Hub unreachable/offline: {e}")
    except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError, GatedRepoError):
        raise  # the registry points at something that does not exist: a real failure
    except Exception as e:  # network errors (connection refused, DNS, timeouts, 5xx)
        pytest.skip(f"Hugging Face Hub unreachable: {type(e).__name__}: {e}")
    return os.path.dirname(tok)


def test_onnx_skillret_22m_end_to_end(tmp_path):
    """Real SKILLRET-Edge-22M through Memory and SkillIndex (3 docs; no network in the test)."""
    import numpy as np

    from thaki_memory import SkillIndex

    d = _skillret_22m_dir()
    enc = OnnxEmbedder("skillret-edge-22m", model_dir=d)
    docs = [
        "Chart Builder: turn tabular data into bar or line charts",
        "PDF Merger: combine several PDF files into one",
        "Email Sender: send an email through SMTP",
    ]
    v = enc.embed_documents(docs)
    assert v.shape == (3, 384) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)

    m = Memory(tmp_path / "o.db", embedder=enc)
    m.add_many(docs)
    hit = m.search("I need to convert a spreadsheet into a chart", k=1, mode="dense")[0]
    assert hit.text.startswith("Chart Builder")
    m.close()

    root = tmp_path / "skills"
    for name, desc in [
        ("chart-builder", docs[0]),
        ("pdf-merger", docs[1]),
        ("email-sender", docs[2]),
    ]:
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n")
    cache = tmp_path / "skills.npz"
    idx = SkillIndex(enc, cache_path=cache)
    assert idx.load_directory(root)["new"] == 3
    assert idx.search("merge two pdf documents", top_k=1)[0].name == "pdf-merger"
    again = SkillIndex(enc, cache_path=cache)  # vectors come from the cache, nothing re-embedded
    assert again.load_directory(root) == {"new": 0, "changed": 0, "removed": 0, "total": 3}


@pytest.mark.skipif(
    not os.environ.get("THAKI_MEMORY_RERANK_SMOKE_DIR"),
    reason="set THAKI_MEMORY_RERANK_SMOKE_DIR to a local ms-marco-minilm-l6-v2 copy",
)
def test_onnx_cross_encoder_tiny_smoke(tmp_path, hashing):
    """Real cross-encoder smoke (22M params) from a pre-downloaded directory; no network."""
    from thaki_memory import OnnxCrossEncoder

    ce = OnnxCrossEncoder(
        "ms-marco-minilm-l6-v2", model_dir=os.environ["THAKI_MEMORY_RERANK_SMOKE_DIR"]
    )
    m = Memory(tmp_path / "r.db", embedder=hashing, reranker=ce)
    m.add("Berlin is the capital of Germany")
    m.add("The capital city question: many people ask what the capital is")
    m.add("Paris is the capital and largest city of France")
    hits = m.search("What is the capital of France?", k=3, rerank=True)
    assert hits[0].text.startswith("Paris")
    assert hits[0].rerank_score > hits[-1].rerank_score
    m.close()
