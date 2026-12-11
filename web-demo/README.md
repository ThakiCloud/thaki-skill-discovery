# Thaki Skill Discovery — browser demo

**Local-first semantic tool discovery for any LLM agent.** Paste a list of skills / tools, type a request, get the
top k — ranked by `ThakiCloud/SKILLRET-Edge-22M` running in WebAssembly inside the tab. Static files only: no build
step, no bundler, no server code.

```bash
cd ecosystem/demo/skill-discovery-web
python -m http.server 8000        # then open http://localhost:8000   (ES modules do not load from file://)
```

First load downloads ~90 MB of model weights from Hugging Face plus the ONNX Runtime WASM binary from jsDelivr;
both are cached by the browser afterwards.

## Files

| File | Role |
|---|---|
| `index.html` | page, Content-Security-Policy, import map with SRI |
| `app.mjs` | UI glue (no network calls) |
| `skill_discovery_core.mjs` | encoder contract + parsing + ranking; the same file runs in node for verification |
| `style.css` | styles (external file so the CSP needs no `'unsafe-inline'` styles) |
| `verify/` | parity and browser checks (below) |
| `screenshots/demo-query.png` | headless Chromium after the third probe query |

## Encoder contract (same as `thaki_memory.SkillIndex("skillret-edge-22m")`)

- model `ThakiCloud/SKILLRET-Edge-22M`, revision pinned to `14dcfa6e09b47c474f21708c716b7c763393d115`, fp32 `onnx/model.onnx`
- document text `name | description | body[:512]` (code points, after NFC + control-character clean-up)
- queries bare (no prefix), CLS pooling, L2 normalisation, cosine score
- **256-token truncation including `[CLS]`/`[SEP]`.** The repo's `tokenizer_config.json` says 512, so it is overridden.
  The core builds `[CLS] + 254 word pieces + [SEP]` itself: in Transformers.js 4.3.2,
  `tokenizer(text, {truncation: true, max_length: 256})` drops the trailing `[SEP]` of an over-long input
  (measured: ids end in a word piece instead of 102), which moved a 571-token query to cosine 0.9992 against the
  Python reference (`verify/parity_result_before_sep_fix.json`). Not reported upstream yet.
- Ranking is dense only. The Python `SkillIndex` default is hybrid (dense + BM25 via RRF); compare with `mode="dense"`.

Accepted input: one `name | description [| body]` or `name: description` per line; a JSON array of
`{name, description, body?}`; an MCP `tools/list` result (`{"tools": [...]}` or the array; argument descriptions go
into the body like `mcp_tools_to_docs`); or `{"id": "description"}`. Capped at 2,000 skills. Pasted text is never
evaluated and is rendered with `textContent` only.

## Your data stays in the browser

- `app.mjs` and `skill_discovery_core.mjs` contain no `fetch`, XHR, WebSocket, `sendBeacon`, form submission or
  analytics. The form handler calls `preventDefault()`; the CSP also sets `form-action 'none'`.
- CSP (`index.html`): `connect-src` only `huggingface.co`, `*.hf.co`, `cdn.jsdelivr.net` (and self); `img-src` self/data
  only, so text cannot leave through an image URL either; no `'unsafe-eval'`, no `blob:` scripts.
- `env.allowLocalModels = false` (never probes the serving origin), `env.useWasmCache = false` (see below).
- Measured, not just claimed: `verify/browser_smoke.json` lists every request of a full run — hosts
  `127.0.0.1, cdn.jsdelivr.net, huggingface.co, us.aws.cdn.hf.co`, **zero requests after indexing finished**, and
  no request whose URL or body contains a query or a pasted description.

### External dependencies (pinned)

| What | From | Pinning |
|---|---|---|
| `@huggingface/transformers@4.3.2/dist/transformers.min.js` | jsDelivr | exact version + SRI `sha384-xFDNfwR3…I0kSd` (import-map `integrity` + `modulepreload integrity`). Negative check: a wrong hash makes Chromium refuse the script and no model request is made (`verify/sri_negative.json`) |
| ONNX Runtime Web `1.31.0-dev.20260914-8d85527a0` `ort-wasm-simd-threaded.asyncify.{mjs,wasm}` | jsDelivr | exact version chosen by the Transformers.js build; **no SRI** (fetched by ONNX Runtime at runtime, not by a tag we control) |
| model files (`config.json`, `tokenizer*.json`, `onnx/model.onnx`) | Hugging Face (redirects to `*.hf.co`) | revision `14dcfa6e`; `onnx/model.onnx` sha256 `54f1e4cc…24cb61` (checked in the node run, not in the browser) |

To remove the CDN entirely, copy the two ORT files and `transformers.min.js` next to `index.html` and set
`T.env.backends.onnx.wasm.wasmPaths` — not done here to keep the repo free of large binaries.

## Verification (2026-12-11, MacBook M4 Pro; external traffic through `scripts/throttle_proxy.py --mbps 22`)

1. **Same pipeline vs Python `SkillIndex`** — `verify/node_embed.mjs` runs `skill_discovery_core.mjs` in node
   (Transformers.js 4.3.2, Node v22.22.3, model downloaded from the Hub at the pinned revision);
   `verify/compare_skillindex.py` runs `thaki_memory.SkillIndex("skillret-edge-22m")` (onnxruntime + tokenizers) on the
   same files. Fixture: 26 hand-written skills (one 828-token description, one 2,435-char body with emoji) and 16 queries
   (one 571 tokens). Result `verify/parity_result.json`: **PASS** — document strings identical, cosine min 0.99999988
   (docs) / 0.99999994 (queries), top-5 order identical 16/16, max score diff 3.4e-7. Negative control (512 tokens):
   cosine 0.977 on the long document, top-5 order 14/16 — the check detects a truncation mistake.
2. **Real browser** — `verify/browser_smoke.py` serves this folder on 127.0.0.1, opens it in headless Chromium
   159.0.8154.6 (playwright, through the throttle proxy), waits for indexing, runs 3 queries, screenshots, and audits
   requests. Result `verify/browser_smoke.json`: **PASS** — ready after 37.5 s (download included), 15 skills indexed
   in 186 ms, query 4.6–6.2 ms, top-1 = intended skill 3/3, displayed top-5 names and 3-decimal scores identical to
   Python `SkillIndex` (dense) on the same catalogue 3/3, no CSP or console errors.
3. **SRI negative control** — `verify/sri_negative_check.py`: **PASS** (integrity failure logged, no model request).

Failures found and fixed on the way (kept here because they are easy to reintroduce):
- the inline import map is blocked by the CSP unless its sha256 is in `script-src` — editing the import map means
  recomputing that hash;
- with the default `env.useWasmCache = true`, ONNX Runtime re-imports its WASM factory from a `blob:` URL, which the
  CSP blocks ("no available backend found");
- Playwright's `wait_for_function` evaluates a string, which the CSP (correctly) blocks — the smoke test polls instead.

Not verified: Firefox, Safari, mobile browsers; browsers without import-map `integrity` support (the
`modulepreload integrity` still applies there, but this was not tested); numeric parity of the browser (web) build
beyond the 3 displayed queries; WebGPU; `dtype` other than fp32; catalogues near the 2,000-skill cap (memory/time).
If `transformers.min.js` fails to load (SRI, CSP, offline), the page stays at "Loading model…" without an error message.

Re-run:

```bash
python ../../../scripts/throttle_proxy.py --port 3141 --mbps 22 &
export TJS_PATH=<node_modules>/@huggingface/transformers/dist/transformers.node.mjs
NODE_USE_ENV_PROXY=1 HTTPS_PROXY=http://127.0.0.1:3141 node verify/node_embed.mjs verify/fixture.json /tmp/out256.json /tmp/tjs-cache 256
node verify/node_embed.mjs verify/fixture.json /tmp/out512.json /tmp/tjs-cache 512
python verify/compare_skillindex.py --tjs /tmp/out256.json --control /tmp/out512.json \
  --model-dir /tmp/tjs-cache/ThakiCloud/SKILLRET-Edge-22M/14dcfa6e09b47c474f21708c716b7c763393d115 --out verify/parity_result.json
python verify/browser_smoke.py --proxy http://127.0.0.1:3141 --model-dir <same dir>
```

## Deploying as a static Hugging Face Space (procedure only — nothing uploaded)

A static Space serves the files as-is, so the demo needs no changes.

1. Create a Space with SDK **static** (e.g. `ThakiCloud/skill-discovery-demo`), visibility per owner decision.
2. Add a `README.md` with Space front matter at the Space root:
   ```yaml
   ---
   title: Thaki Skill Discovery
   emoji: 🔎
   sdk: static
   app_file: index.html
   license: apache-2.0
   models: [ThakiCloud/SKILLRET-Edge-22M]
   ---
   ```
3. Upload `index.html`, `app.mjs`, `skill_discovery_core.mjs`, `style.css` (≈ 25 KB total; do not upload `verify/`
   or screenshots unless wanted). Weights stay in the model repo; the visitor's browser downloads them.
4. Check after deploy: the Space is served from `*.hf.space` inside an iframe on huggingface.co. The CSP in a
   `<meta>` tag still applies; `connect-src` already allows `huggingface.co`/`*.hf.co`. Run the same request audit
   against the Space URL (`verify/browser_smoke.py` serves the local folder; a URL option is not written yet) and
   confirm no new hosts appear.
5. Model card: link the Space from `ThakiCloud/SKILLRET-Edge-22M` once it is public.

Blockers before doing this: owner approval for any HF upload (currently forbidden), and a decision on whether the
Space is public.

## Positioning note

Anthropic's Tool Search tool (regex / BM25 variants) already offers on-demand tool discovery for Claude. This demo
shows a local, model-based alternative; it has not been compared with Tool Search on any workload. Token savings from
sending k tools instead of all of them are arithmetic, not measured.
