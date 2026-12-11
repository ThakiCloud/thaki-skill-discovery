#!/usr/bin/env python3
"""Negative control for Subresource Integrity: serve a copy of the demo whose import-map integrity hash is wrong
(CSP hash recomputed so only SRI can block it) and check the browser refuses Transformers.js and never asks
huggingface.co for model files.

    python sri_negative_check.py <tmp copy dir> --proxy http://127.0.0.1:3141 [--executable-path chromium]
<tmp copy dir> must contain index.html, app.mjs, skill_discovery_core.mjs, style.css (this script edits index.html).
"""
import argparse
import base64
import functools
import hashlib
import http.server
import json
import re
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

GOOD = "sha384-xFDNfwR3J/vPYzGjMr1VSM8LHIcA+ii2Ha4x+6WAuISKpT9I0dxgF/mVQW+I0kSd"
BAD = "sha384-AAAA" + GOOD[11:]

ap = argparse.ArgumentParser()
ap.add_argument("copy_dir"); ap.add_argument("--proxy"); ap.add_argument("--executable-path"); ap.add_argument("--port", type=int, default=8766)
ap.add_argument("--out", default=str(Path(__file__).with_name("sri_negative.json")))
a = ap.parse_args()
idx = Path(a.copy_dir) / "index.html"
s = idx.read_text().replace(GOOD, BAD)
m = re.search(r'<script type="importmap">(.*?)</script>', s, re.DOTALL)
s = re.sub(r"'sha256-[^']+'", "'sha256-" + base64.b64encode(hashlib.sha256(m.group(1).encode()).digest()).decode() + "'", s)
idx.write_text(s)
srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(http.server.SimpleHTTPRequestHandler, directory=a.copy_dir))
threading.Thread(target=srv.serve_forever, daemon=True).start()
logs, reqs = [], []
with sync_playwright() as p:
    kw = {"proxy": {"server": a.proxy, "bypass": "127.0.0.1"}} if a.proxy else {}
    if a.executable_path: kw["executable_path"] = a.executable_path
    b = p.chromium.launch(**kw); pg = b.new_page()
    pg.on("console", lambda m: logs.append(m.text[:240])); pg.on("request", lambda r: reqs.append(r.url))
    pg.goto(f"http://127.0.0.1:{a.port}/index.html"); pg.wait_for_timeout(8000)
    res = {"status": pg.inner_text("#status"), "console": logs,
           "model_host_requests": [u for u in reqs if "huggingface.co" in u or ".hf.co" in u]}
    b.close()
srv.shutdown()
res["pass"] = bool(any("integrity" in l for l in logs) and not res["model_host_requests"])
Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
raise SystemExit(0 if res["pass"] else 1)
