#!/usr/bin/env python3
"""Compare the browser demo's core (run in node by node_embed.mjs) with the Python reference
``thaki_memory.SkillIndex("skillret-edge-22m")`` in dense mode, on verify/fixture.json (26 skills, 16 queries).

Checks: identical document strings, per-vector cosine, top-5 id order per query, max |score diff|.
Run node_embed.mjs twice — max_length 256 (contract) and 512 (negative control) — and pass both; the control
must differ on the long inputs, which shows the check can fail.

    python compare_skillindex.py --tjs out256.json --control out512.json \
        --model-dir <dir with tokenizer.json + onnx/model.onnx> --out parity_result.json
``--model-dir`` must hold the same files Transformers.js downloaded (same revision); the script records sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "packages" / "thaki-memory" / "src"))
from thaki_memory.skills import SkillDoc, SkillIndex


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def compare(fx, idx, docs, o) -> dict:
    py_docs = np.stack([idx._vecs[d.id] for d in docs])
    py_q = np.stack([idx.embedder.embed_query(q["q"]) for q in fx["queries"]])
    js_docs, js_q = np.array(o["doc_vecs"], np.float32), np.array(o["query_vecs"], np.float32)
    doc_cos, q_cos = (py_docs * js_docs).sum(1), (py_q * js_q).sum(1)
    rows, same_order, max_sd = [], 0, 0.0
    for qi, q in enumerate(fx["queries"]):
        py = [(h.id, h.dense) for h in idx.search(q["q"], top_k=5, mode="dense")]
        js = [(i, s) for i, s in o["rankings"][qi]]
        ok = [a for a, _ in py] == [a for a, _ in js]
        same_order += ok
        sd = max(abs(a[1] - b[1]) for a, b in zip(py, js))
        max_sd = max(max_sd, sd)
        rows.append({"query_chars": len(q["q"]), "gold": q["gold"], "py_top5": [a for a, _ in py],
                     "js_top5": [a for a, _ in js], "order_equal": ok, "max_score_diff": sd,
                     "py_top1_score": py[0][1], "js_top1_score": js[0][1]})
    return {"max_length": o["max_length"], "doc_cos_min": float(doc_cos.min()), "query_cos_min": float(q_cos.min()),
            "doc_cos_min_index": int(doc_cos.argmin()), "query_cos_min_index": int(q_cos.argmin()),
            "top5_order_equal": f"{same_order}/{len(rows)}", "max_score_diff": max_sd,
            "top1_gold_hits_js": sum(r["js_top5"][0] == r["gold"] for r in rows), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default=str(HERE / "fixture.json"))
    ap.add_argument("--tjs", required=True)
    ap.add_argument("--control", default=None)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fx = json.loads(Path(a.fixture).read_text())
    docs = [SkillDoc(id=s["id"], name=s["name"], description=s["description"], body=s["body"]) for s in fx["skills"]]
    idx = SkillIndex("skillret-edge-22m", model_dir=a.model_dir)
    idx.sync(docs)
    o = json.loads(Path(a.tjs).read_text())
    text_equal = [d.text() for d in docs] == o["doc_texts"]
    main_res = compare(fx, idx, docs, o)
    res = {
        "reference": "thaki_memory.SkillIndex('skillret-edge-22m', mode='dense') — onnxruntime + tokenizers, 256 tokens",
        "candidate": "ecosystem/demo/skill-discovery-web/skill_discovery_core.mjs in node (Transformers.js "
                     f"{o['tjs_version']}, {o['node']})",
        "model": o["model"], "revision": o["revision"],
        "model_files_sha256": {f: sha256(Path(a.model_dir) / f) for f in ("onnx/model.onnx", "tokenizer.json")},
        "n_skills": len(docs), "n_queries": len(fx["queries"]),
        "doc_token_lengths_untruncated": o["doc_token_lengths_untruncated"],
        "query_token_lengths_untruncated": o["query_token_lengths_untruncated"],
        "doc_text_template_equal": text_equal,
        "contract_256": main_res,
        "host": f"{platform.platform()} python {platform.python_version()}",
    }
    res["pass"] = bool(text_equal and main_res["doc_cos_min"] >= 0.9999 and main_res["query_cos_min"] >= 0.9999
                       and main_res["top5_order_equal"] == f"{len(fx['queries'])}/{len(fx['queries'])}")
    if a.control:
        c = compare(fx, idx, docs, json.loads(Path(a.control).read_text()))
        res["negative_control_512"] = {k: v for k, v in c.items() if k != "rows"}
        res["negative_control_detected"] = bool(min(c["doc_cos_min"], c["query_cos_min"]) < 0.9999)
        res["pass"] = res["pass"] and res["negative_control_detected"]
    summary = {k: v for k, v in res.items() if k not in ("contract_256",)}
    summary["contract_256"] = {k: v for k, v in main_res.items() if k != "rows"}
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
