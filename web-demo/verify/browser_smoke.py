#!/usr/bin/env python3
"""Load the demo in headless Chromium from a local static server, run queries, screenshot, and audit every
network request the page makes.

Pass conditions: model loads under the page's CSP + SRI, each probe query ranks its intended skill first, and no
request after page load goes anywhere except the model/library hosts — and none carries the query or a pasted
skill string (URL or body).

    python browser_smoke.py --proxy http://127.0.0.1:3139   # external traffic through the throttle proxy
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
PROBES = [
    ("shrink this mp4 so I can email it", "video-compress"),
    ("will it rain in Seoul tomorrow", "weather"),
    ("why is my pod crashing, show me its logs", "k8s-logs"),
]
ALLOWED = ("huggingface.co", ".hf.co", "cdn.jsdelivr.net", "127.0.0.1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--load-timeout", type=int, default=600)
    ap.add_argument("--model-dir", default=None, help="local tokenizer.json + onnx/model.onnx for the Python comparison")
    ap.add_argument("--executable-path", default=None, help="Chromium binary if the playwright-bundled one is missing")
    ap.add_argument("--out", default=str(HERE / "browser_smoke.json"))
    a = ap.parse_args()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DEMO))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    reqs, console, res = [], [], {"rows": []}
    secrets = [q for q, _ in PROBES]
    with sync_playwright() as p:
        kw = {"proxy": {"server": a.proxy, "bypass": "127.0.0.1,localhost"}} if a.proxy else {}
        if a.executable_path:
            kw["executable_path"] = a.executable_path
        b = p.chromium.launch(**kw)
        page = b.new_page(viewport={"width": 900, "height": 1100})
        page.on("requestfailed", lambda r: console.append(f"requestfailed: {r.url} {r.failure}"[:300]))
        page.on("request", lambda r: reqs.append({"t": time.time(), "method": r.method, "url": r.url,
                                                  "post": (r.post_data or "")[:200]}))
        page.on("console", lambda m: console.append(f"{m.type}: {m.text}"[:300]))
        page.on("pageerror", lambda e: console.append(f"pageerror: {e}"[:300]))
        t0 = time.time()
        page.goto(f"http://127.0.0.1:{a.port}/index.html")
        # Poll from Python: wait_for_function evaluates a string, which the page's CSP (no 'unsafe-eval') blocks.
        deadline = time.time() + a.load_timeout
        while time.time() < deadline:
            st = page.inner_text("#status")
            if st.startswith("Ready") or "failed" in st or "Paste" in st:
                break
            page.wait_for_timeout(1000)
        res["status_after_load"] = page.inner_text("#status")
        res["load_sec"] = round(time.time() - t0, 1)
        res["browser"] = b.version
        if not res["status_after_load"].startswith("Ready"):  # record why, then stop
            (DEMO / "screenshots").mkdir(exist_ok=True)
            page.screenshot(path=str(DEMO / "screenshots" / "demo-load-failed.png"), full_page=True)
            res.update({"pass": False, "console": console[-40:],
                        "requests": [{k: r[k] for k in ("method", "url")} for r in reqs][-40:]})
            Path(a.out).write_text(json.dumps(res, indent=1))
            print(json.dumps(res, indent=1))
            b.close()
            srv.shutdown()
            return 1
        catalogue_lines = page.input_value("#catalogue").splitlines()
        secrets += [ln.split("|", 1)[1].strip() for ln in catalogue_lines if "|" in ln]
        n_before_queries = len(reqs)
        for q, gold in PROBES:
            page.fill("#q", q)
            page.click("#go")
            page.wait_for_timeout(300)
            page.wait_for_selector("#hits li")
            top5 = [(page.inner_text(f"#hits li:nth-child({i}) code"),
                     float(page.inner_text(f"#hits li:nth-child({i}) .score"))) for i in range(1, 6)]
            res["rows"].append({"q": q, "gold": gold, "top1": top5[0][0], "ok": top5[0][0] == gold,
                                "top5": top5, "timing": page.inner_text("#timing")})
        shots = DEMO / "screenshots"
        shots.mkdir(exist_ok=True)
        page.screenshot(path=str(shots / "demo-query.png"), full_page=True)
        b.close()
    srv.shutdown()
    if a.model_dir:  # same catalogue through the Python reference: top-5 order + 3-decimal scores as displayed
        import sys
        sys.path.insert(0, str(DEMO.parents[2] / "packages" / "thaki-memory" / "src"))
        from thaki_memory.skills import SkillDoc, SkillIndex
        docs = [SkillDoc(id=n.strip(), name=n.strip(), description=d.strip())
                for n, d in (ln.split("|", 1) for ln in catalogue_lines if "|" in ln)]
        idx = SkillIndex("skillret-edge-22m", model_dir=a.model_dir)
        idx.sync(docs)
        for r in res["rows"]:
            py = [(h.id, round(h.dense, 3)) for h in idx.search(r["q"], top_k=5, mode="dense")]
            r["py_top5"] = py
            r["matches_python"] = [x[0] for x in py] == [x[0] for x in r["top5"]] and all(
                abs(x[1] - y[1]) <= 0.0011 for x, y in zip(py, r["top5"]))
        res["browser_vs_python_top5"] = f"{sum(r['matches_python'] for r in res['rows'])}/{len(res['rows'])}"
    hosts = sorted({urlparse(r["url"]).hostname for r in reqs})
    leaks = [r for r in reqs if any(s and (s in r["url"] or s in r["post"]) for s in secrets)]
    res.update({
        "n_requests": len(reqs), "hosts": hosts,
        "requests_after_index_ready": [r["url"] for r in reqs[n_before_queries:]],
        "non_allowed_hosts": [h for h in hosts if not any(h == x.lstrip(".") or h.endswith(x) for x in ALLOWED)],
        "requests_containing_user_text": leaks,
        "external_get_urls": sorted({r["url"].split("?")[0] for r in reqs if "127.0.0.1" not in r["url"]}),
        "console_errors": [c for c in console if c.startswith(("error", "pageerror"))],
    })
    res["pass"] = bool(res["status_after_load"].startswith("Ready") and all(r["ok"] for r in res["rows"])
                       and not leaks and not res["non_allowed_hosts"] and not res["requests_after_index_ready"]
                       and all(r.get("matches_python", True) for r in res["rows"]))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
