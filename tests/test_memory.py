from __future__ import annotations

import json
import threading

import pytest

from conftest import ReverseReranker, TopicEmbedder
from thaki_memory import EmbedderMismatchError, Memory


def test_add_search_get(mem):
    a = mem.add("I drink coffee every morning", {"user": "u1"})
    mem.add("The GPU queue is full today", {"user": "u1"})
    mem.add("Seoul weather is cold", {"user": "u2"})
    hits = mem.search("coffee", k=2, mode="dense")
    assert hits[0].id == a
    assert hits[0].dense_score is not None
    item = mem.get(a)
    assert item is not None and item.metadata == {"user": "u1"}
    assert len(mem) == 3


def test_add_rejects_empty(mem):
    with pytest.raises(ValueError):
        mem.add("   ")
    with pytest.raises(TypeError):
        mem.add_many("not a list")


def test_explicit_id_overwrites(mem):
    mem.add("old python note", id="n1")
    mem.add("new python note", id="n1")
    assert len(mem) == 1
    assert mem.get("n1").text == "new python note"


def test_forget(mem):
    a = mem.add("coffee beans from Ethiopia")
    b = mem.add("coffee grinder settings")
    assert mem.forget(a) is True
    assert mem.forget(a) is False
    assert [h.id for h in mem.search("coffee", k=5)] == [b]
    assert mem.get(a) is None


def test_persistence_and_stored_embedder_ref(tmp_path):
    p = tmp_path / "p.db"
    with Memory(p, embedder="hashing-64") as m:
        mid = m.add("remember the milk")
    with Memory(p) as m2:  # embedder restored from the file
        assert m2.embedder.name == "hashing-64"
        assert m2.search("milk", k=1)[0].id == mid


def test_embedder_mismatch_is_refused(tmp_path, topic_embedder):
    p = tmp_path / "x.db"
    Memory(p, embedder=topic_embedder).close()
    with pytest.raises(EmbedderMismatchError):
        Memory(p, embedder="hashing-64")


def test_bm25_mode_needs_no_embedding(mem, topic_embedder):
    mem.add("zebra crossing near the office")
    calls = topic_embedder.calls
    hits = mem.search("zebra", k=3, mode="bm25")
    assert hits and hits[0].text.startswith("zebra")
    assert topic_embedder.calls == calls


def test_hybrid_lifts_lexical_match_dense_misses(mem):
    # The fake embedder knows nothing about "kubeconfig": dense ranks every GPU note above
    # the kubeconfig note; BM25 ranks the kubeconfig note first (rare term). Reciprocal-rank
    # fusion must place it higher than dense alone does.
    gpu = mem.add("gpu cluster notes")
    kube = mem.add("kubeconfig lives in the home directory")
    for i in range(10):
        mem.add(f"gpu filler {i}")
    q = "gpu kubeconfig"
    dense = [h.id for h in mem.search(q, k=12, mode="dense")]
    lex = [h.id for h in mem.search(q, k=12, mode="bm25")]
    hybrid = mem.search(q, k=12, mode="hybrid")
    hyb_ids = [h.id for h in hybrid]
    assert dense.index(kube) == 11 and lex.index(kube) == 0
    assert hyb_ids.index(kube) < dense.index(kube)
    assert hyb_ids[0] == gpu  # strong in both lists
    assert all(h.dense_score is not None for h in hybrid)
    assert next(h for h in hybrid if h.id == kube).bm25_score > 0


def test_hybrid_small_store_top2(mem):
    mem.add("gpu cluster notes")
    kube = mem.add("kubeconfig lives in the home directory")
    mem.add("gpu filler")
    assert kube in [h.id for h in mem.search("gpu kubeconfig", k=2)]
    assert kube not in [h.id for h in mem.search("gpu kubeconfig", k=2, mode="dense")]


def test_metadata_filter(mem):
    a = mem.add("python tips", {"user": "u1", "kind": "note"})
    b = mem.add("python tricks", {"user": "u2", "kind": "note"})
    c = mem.add("python todo", {"user": "u1", "kind": "task"})
    mem.add("python without metadata")
    assert {h.id for h in mem.search("python", k=10, filter={"user": "u1"})} == {a, c}
    assert {
        h.id for h in mem.search("python", k=10, filter={"user": ["u1", "u2"], "kind": "note"})
    } == {a, b}
    assert {h.id for h in mem.search("python", k=10, filter=lambda m: m.get("kind") == "task")} == {
        c
    }
    assert mem.search("python", k=10, filter={"user": "nobody"}) == []


def test_rerank(tmp_path):
    m = Memory(tmp_path / "r.db", embedder=TopicEmbedder(), reranker=ReverseReranker())
    m.add("music music music, a very long note about music")
    short = m.add("music")
    hits = m.search("music", k=2, rerank=True)
    assert hits[0].id == short and hits[0].rerank_score is not None
    m.close()


def test_rerank_without_reranker_raises(mem):
    mem.add("music")
    with pytest.raises(ValueError):
        mem.search("music", rerank=True)


def test_export_jsonl(mem, tmp_path):
    mem.add("서울 날씨 메모", {"lang": "ko"})
    mem.add("coffee")
    out = tmp_path / "dump.jsonl"
    rows = mem.export(out, include_vectors=True)
    assert len(rows) == 2 and len(rows[0]["vector"]) == mem.embedder.dim
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["text"] == "서울 날씨 메모" and lines[0]["metadata"] == {"lang": "ko"}


def test_korean_bm25(tmp_path, hashing):
    m = Memory(tmp_path / "ko.db", embedder=hashing)
    a = m.add("사용자는 메모리를 로컬에 저장하길 원한다")
    m.add("오늘 점심은 김치찌개")
    assert m.search("메모리 저장", k=1, mode="bm25")[0].id == a
    m.close()


def test_threads_share_one_memory(tmp_path, hashing):
    m = Memory(tmp_path / "t.db", embedder=hashing)
    errors: list[BaseException] = []

    def writer(w: int) -> None:
        try:
            for i in range(25):
                m.add(f"writer {w} item {i}", {"w": w})
                if i % 5 == 0:
                    m.search(f"writer {w}", k=3)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=writer, args=(w,)) for w in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    assert len(m) == 200
    assert len(m.search("writer 3", k=200, filter={"w": 3})) == 25
    m.close()


def test_two_connections_see_each_other(tmp_path, hashing):
    p = tmp_path / "shared.db"
    a = Memory(p, embedder=hashing)
    b = Memory(p, embedder=hashing)
    assert b.search("anything", k=1) == []
    mid = a.add("written by connection a")
    assert b.search("connection", k=1)[0].id == mid
    assert b.forget(mid)
    assert a.search("connection", k=1) == []
    a.close()
    b.close()


def test_info(mem):
    info = mem.info()
    assert info["embedder"] == "fake-topic-6" and info["index"] == "NumpyIndex"


def test_forget_leaves_no_plaintext_on_disk(tmp_path, hashing):
    secret = "zebra-passphrase-7781"
    m = Memory(tmp_path / "s.db", embedder=hashing)
    # some SQLite builds default to secure_delete=0 (plaintext survives a DELETE); we force 1
    assert m._db.execute("PRAGMA secure_delete").fetchone()[0] == 1
    m.add("unrelated note", id="keep")
    m.add(f"my secret is {secret}", id="gone")
    assert m.forget("gone")
    m.close()  # last connection: WAL is checkpointed into the main file
    for f in tmp_path.iterdir():
        assert secret.encode() not in f.read_bytes(), f.name
    m = Memory(tmp_path / "s.db", embedder=hashing)
    assert m.get("keep") is not None and m.get("gone") is None
    m.close()
