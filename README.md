# Thaki Skill Discovery

**Local-first semantic tool discovery for any LLM agent.** Give it a folder of `SKILL.md`
files or a list of MCP tools; ask in plain language; get back the few that matter, instead of
loading hundreds of tool descriptions into the agent's context. Runs on a CPU, no server, no
API key. The same package also ships a small local long-term memory store (`Memory`).

Python package: `thaki-memory` (CLI `thaki-skills`, `thaki-memory-mcp`).
Status: **developer preview (0.1.1)**. Not on PyPI yet: install from the GitHub tag (wheel and sdist are
also attached to the [GitHub Release](https://github.com/ThakiCloud/thaki-skill-discovery/releases/tag/v0.1.1)):

```bash
pip install "thaki-memory[onnx,mcp] @ git+https://github.com/ThakiCloud/thaki-skill-discovery@v0.1.1"
```

**Try it without installing:** https://huggingface.co/spaces/ThakiCloud/skill-discovery-demo — static page, the
22M model runs in your browser and your text is not sent anywhere.
A Gradio version that runs this Python package on a CPU is in [`space/`](space/) (run it locally:
`pip install gradio -r space/requirements.txt && python space/app.py`); it is not hosted yet.

**Use it from Claude Code or another MCP client:** [docs/integrations.md](docs/integrations.md).
How it works and what was measured: [docs/technical-note.md](docs/technical-note.md).

## Quick start

Every command in this section was run as written (macOS, Python 3.12, clean virtualenv,
2026-12-11). Run them from the root of this repository.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install ".[onnx,mcp]"

mkdir -p skills/chart-builder skills/pdf-merger skills/k8s-gpu
printf -- '---\nname: chart-builder\ndescription: Turn spreadsheet data into bar or line charts\n---\n' > skills/chart-builder/SKILL.md
printf -- '---\nname: pdf-merger\ndescription: Combine several PDF files into one document\n---\n' > skills/pdf-merger/SKILL.md
printf -- '---\nname: k8s-gpu\ndescription: Debug Kubernetes pods stuck pending on GPU scheduling\n---\n' > skills/k8s-gpu/SKILL.md

thaki-skills search ./skills "merge two pdf files" -k 2
```

The first search downloads the default skill model, `ThakiCloud/SKILLRET-Edge-22M`
(about 90 MB, pinned revision) into the Hugging Face cache; later runs reuse it and also
work with `HF_HUB_OFFLINE=1`. To try it without any download, add `--embedder hashing`
(lexical only):

```bash
thaki-skills --embedder hashing search ./skills "merge two pdf files" -k 2
```

From Python:

```python
from thaki_memory import SkillIndex

index = SkillIndex("skillret-edge-22m", cache_path="skills-cache.npz")
print(index.load_directory("./skills"))   # {'new': 3, 'changed': 0, 'removed': 0, 'total': 3}
for hit in index.search("why is my pod stuck pending", top_k=2):
    print(hit.name, round(hit.score, 4))
```

As an MCP server for an agent (stdio; tools `skill_search`, `skill_reindex`):

```json
{
  "mcpServers": {
    "thaki-skills": {
      "command": "thaki-skills",
      "args": ["serve", "/absolute/path/to/skills"]
    }
  }
}
```

General long-term memory (model-free here so it runs offline; see below for real embedders):

```python
from thaki_memory import Memory

m = Memory("./mem.db", embedder="hashing")
mid = m.add("User prefers answers in Korean", metadata={"user": "u1"})
print(m.search("answers in Korean", k=1)[0].text)
m.forget(mid)
```

## Skill discovery

```python
index.add_mcp_tools(tools_list, server="gh")    # MCP tools/list entries (name, description, inputSchema)
index.search("open an issue in my repository", top_k=5, kind="mcp_tool")
index.select("...", max_k=5, min_dense=0.3)     # optional score cut-offs, off by default
```

- Documents are encoded as `name | description | body[:512]`; queries are encoded bare
  (no prefix), CLS pooling, 256-token truncation - the settings the SkillRet models were
  trained and evaluated with. Do not change them without re-checking.
- Hybrid search = dense cosine + BM25 fused with reciprocal-rank fusion. `mode="dense"` or
  `mode="bm25"` for one of them.
- `load_directory` re-embeds only new or changed files (content hash); with `cache_path`
  the vectors survive restarts.
- `skillret-edge-109m` (768-dim, 436 MB) is the larger option.
- `select(...)` thresholds are unvalidated defaults (off); calibrate them on your own
  catalogue before you rely on them to hide tools from an agent.

What we measured (internal evaluation run, 2026-12-10; the raw artifacts are not part of
this repository): on a 200-query x 1,000-skill subsample of the public `ThakiCloud/SKILLRET`
test split, recall@10 at the 256-token setting this package uses: 0.903 (22M) / 0.943 (109M) vs 0.733 / 0.787 for
the untuned base models of the same architecture (512-token setting: 0.918 / 0.953 vs 0.736 / 0.807); CPU single-query p50 1.3 ms / 8.3 ms. This is an
in-domain subsample, not an independent benchmark. SkillRet models are English-only.

Independent check (public skill corpora, 530 skills after removing documents that overlap the SkillRet data;
LLM-generated requests with code-filtered labels, **no human verification**, 128 test requests): Recall@5 is
84.8% for SkillRet-Edge-22M (95% CI 77.5-90.7), 74.5% for its untuned base arctic-embed-xs, 80.9% for arctic-embed-m,
79.9% for Qwen3-Embedding-0.6B and 69.1% for BM25. The intervals for 22M, arctic-embed-m and Qwen3-Embedding overlap, so
this does not show it is better than those two. It also does **not** generalise to general tool retrieval: on a
1,000-query ToolRet subsample 22M scores 36.4% Recall@5 vs 37.6% for BM25 and 47.6% for Qwen3-Embedding-0.6B (hybrid
search narrows the gap but does not close it). No system reached our targets (Recall@5 90%); agent task success was not
measured. Use it for SKILL.md-style skill catalogues, and measure on your own catalogue before relying on it.

## Security model (short version; see [SECURITY.md](SECURITY.md))

- Skill files and MCP tool descriptions are **untrusted data**. They are read as text only:
  no YAML loader, no imports, no `eval`, no execution. Files over 256 KB and symlinks that
  leave the indexed root are skipped.
- Search results are untrusted third-party text. The MCP tool descriptions say so, and every
  `skill_search` hit carries `"trust": "untrusted"`.
- Discovery only: no tool in this package runs, installs, enables or grants permission to a
  skill or tool. `skill_reindex` takes no arguments, so a client cannot point the server at
  another directory. Both skill tools are annotated read-only and closed-world.
- The only network access is the model download from the Hugging Face Hub (or none, with
  `model_dir=` / `HF_HUB_OFFLINE=1` / the `hashing` embedder). No telemetry.

## Local data: what is stored where, and how to delete it

| What | Where | Contents | How to delete |
|---|---|---|---|
| Memory store | the path you pass to `Memory(...)`; MCP server default `~/.thaki-memory/memory.db` (`THAKI_MEMORY_PATH`) | text, metadata JSON, timestamp and vector of every memory, plus the embedder name | one item: `forget(id)` / MCP `memory_forget`; everything: close it and delete the `.db`, `.db-wal` and `.db-shm` files |
| Skill index cache | only if you set `cache_path=` / `--cache` / `THAKI_SKILLS_CACHE` | name, description, body, source path and vector of each indexed skill/tool | delete the `.npz` file |
| Exports | only where you call `export(path)` | JSONL copy of all memories | delete the file |
| Model weights | Hugging Face cache (`~/.cache/huggingface/hub`, or `HF_HOME`) | downloaded tokenizer + ONNX files, nothing of yours | delete `models--<org>--<name>` in that directory |

`forget` deletes the row with SQLite `secure_delete` on, so the text is overwritten in the
database file; until the next WAL checkpoint (at the latest when the last connection
closes) an older copy can remain in the `-wal` file. The store is a plain SQLite file with
no encryption at rest: do not put secrets in it that you would not keep in a local file.
Nothing is sent anywhere.

## Models

Models live in a registry (`src/thaki_memory/registry.py`): short name -> Hugging Face repo,
pinned commit, ONNX file, pooling, query/document prefixes, max length, dimension, license.
Pooling, prefixes and max length are checked against each model card and its
sentence-transformers config files by `tests/test_models_and_mcp.py`.

| name | repo | purpose | license field on the Hub | dim | pooling / prefix | ONNX size |
|---|---|---|---|---|---|---|
| `skillret-edge-22m` (skills default) | ThakiCloud/SKILLRET-Edge-22M | skill/tool retrieval | apache-2.0 | 384 | CLS, no prefix | 90.4 MB |
| `skillret-edge-109m` | ThakiCloud/SKILLRET-Edge-109M | skill/tool retrieval | apache-2.0 | 768 | CLS, no prefix | 435.8 MB |
| `multilingual-e5-small` (memory default) | intfloat/multilingual-e5-small | general memory | mit | 384 | mean, `query: ` / `passage: ` | 470.3 MB |
| `bge-small-en-v1.5` | BAAI/bge-small-en-v1.5 | general memory (English) | mit | 384 | CLS, BGE query instruction | 133.1 MB |
| `ms-marco-minilm-l6-v2` (reranker) | cross-encoder/ms-marco-MiniLM-L6-v2 | rerank (English) | apache-2.0 | - | logits | 91.0 MB |
| `bge-reranker-base` (reranker) | BAAI/bge-reranker-base | rerank (en/zh) | mit | - | logits | 1112.5 MB |

Model weights are not distributed with this package; each model keeps its own license. The
license column is the model repository's license field at the pinned revision. Several of
these models were trained on third-party datasets with their own terms (for example, the
e5 and ms-marco cards list MS MARCO among their training data); the cards do not state how
those terms apply to the weights. Check each model card yourself before you rely on a model
for your use case.

Swap the model, from least to most permanent:

```python
Memory("./mem.db", embedder="bge-small-en-v1.5")      # per store (fixed once written)
# THAKI_MEMORY_EMBEDDER=bge-small-en-v1.5             # per environment
from thaki_memory import ModelSpec, register_embedder # your own ONNX encoder
register_embedder(ModelSpec(name="my-enc", repo="org/my-enc", revision="<commit sha>",
                            license="Apache-2.0", purpose="general-memory",
                            pooling="mean", dim=384))
Memory("./mem.db", embedder=MyEmbedder())             # any object with name/dim/embed_*
```

Offline / air-gapped: `OnnxEmbedder("name", model_dir="/path")` reads `tokenizer.json` and
the ONNX file from a local directory and never calls the network.

Why these defaults:

- **Skills: SKILLRET-Edge-22M.** Trained to pick a skill out of a catalogue for a request;
  small enough for a CPU next to the agent. English vocabulary only.
- **Memory: `intfloat/multilingual-e5-small`.** Official ONNX export and `tokenizer.json`
  in the repo, mean pooling per its `1_Pooling/config.json`, and multilingual, because agent
  memories are often not English. Cost: a 470 MB download.
- SkillRet models are not the memory default: nothing has measured them on general
  conversational memory.
- `bge-small-en-v1.5` is the smaller English-only alternative. Rerankers are opt-in;
  ms-marco-MiniLM is English-only, bge-reranker-base is large.
- This package calls `onnxruntime` + `tokenizers` directly (not `fastembed`), so the
  registry controls repo, revision, pooling and prefixes, and any Hub repo with an ONNX
  export can be added. Every revision is pinned to a commit so stored vectors do not change
  under a silent upstream update.

## General memory API

```python
m = Memory(path="./mem.db", device="cpu")       # default embedder multilingual-e5-small, nothing downloaded yet
m.add("User prefers answers in Korean", metadata={"user": "u1", "kind": "preference"})
m.add_many(["note a", "note b"], [{"src": "chat"}, {"src": "email"}])
m.search("query", k=5, filter={"user": "u1"})   # hybrid (default)
m.search("query", k=5, mode="bm25")             # lexical only, never loads a model
m.search("query", k=5, mode="dense")            # embeddings only
m.search("query", k=5, filter=lambda md: md.get("kind") != "secret")
m.forget(hit_id)                                # -> True / False
m.export("dump.jsonl")                          # list of dicts, also written as JSONL
Memory("./mem.db", reranker="bge-reranker-base").search("q", rerank=True)
```

`search` returns `SearchResult(id, text, metadata, created_at, score, dense_score,
bm25_score, rerank_score)` so callers can see why something ranked.

- **Storage**: SQLite (standard library), WAL mode, one row per memory. The file records
  which embedder wrote it; opening it with a different embedder raises
  `EmbedderMismatchError` instead of silently mixing vector spaces.
- **Dense search**: exact cosine over an in-memory matrix (`NumpyIndex`). Optional
  `QdrantIndex` (`[qdrant]` extra) mirrors vectors into Qdrant; SQLite stays the source of
  truth.
- **BM25**: pure Python Okapi BM25 (k1=1.5, b=0.75). Tokens are `\w+` words plus character
  bigrams for Hangul/CJK runs, so "메모리를" and "메모리" share terms.
- **Hybrid** (default): dense and BM25 rankings fused with reciprocal-rank fusion (k=60).
- **Rerank** (optional): a cross-encoder rescores the fused top candidates. `rerank=True`
  without a configured reranker is an error, so a reranker is never downloaded implicitly.
- **Concurrency**: one `Memory` is safe to share across threads. Several `Memory` objects or
  processes on one file see each other's writes.
- **Lazy loading**: constructing `Memory` never imports ONNX Runtime or downloads weights.

MCP server `thaki-memory-mcp` (stdio) has three tools: `memory_add(text, metadata?)`,
`memory_search(query, k=5, filter?, mode="hybrid")`, `memory_forget(id)`. Environment:
`THAKI_MEMORY_PATH` (default `~/.thaki-memory/memory.db`), `THAKI_MEMORY_EMBEDDER`
(registry name, or `hashing`), `THAKI_MEMORY_DEVICE` (`cpu` default, `cuda`, `coreml`).
It works with `mcp` 2.x (`MCPServer`) and should work with 1.x (`FastMCP`, not tested).
Without the SDK the tool bodies are plain functions: `thaki_memory.mcp_server.make_tools(memory)`.

## What is verified and what is not

| Item | Status | Evidence |
|---|---|---|
| Memory add / get / search / forget / export, metadata filters, persistence, embedder mismatch refused | verified | pytest |
| `forget` leaves no plaintext in the database files after close | verified | pytest |
| thread safety (8 threads x 25 writes + searches), two connections on one file | verified | pytest |
| no model import/download at construction or in `bm25` / `forget` / `export` | verified | pytest |
| skill parsing, incremental re-embedding, cache round trip, symlink/size/YAML-injection guards | verified | pytest |
| hostile `SKILL.md` content returned as inert text; no tool can run or enable anything | verified | pytest |
| stdio MCP round trip through the MCP client SDK: memory add -> search -> forget; skills tools/list -> search -> reindex | verified | pytest, mcp 2.3.0, `hashing` embedder |
| SKILLRET-Edge-22M through this code: download, Memory + SkillIndex search, cache reuse | verified | pytest (downloads once, skips only if the Hub is unreachable and nothing is cached) |
| SKILLRET-Edge-22M ONNX output vs the transformers reference recipe | verified | 12 texts, min cosine 0.99999994, max abs diff 1.8e-7 |
| model cache + skill cache reused with `HF_HUB_OFFLINE=1`, zero network connections | verified once | `examples/skill_discovery_smoke.py` (48 toy skills, 12 queries) |
| registry pooling / prefixes / max length match each model card | verified | pytest (values copied from the cards) |
| `multilingual-e5-small`, `bge-small-en-v1.5`, `skillret-edge-109m`, `bge-reranker-base` through this code; numeric parity of ms-marco-MiniLM | **not run yet** | |
| retrieval quality of any model as general agent memory | **not measured** | |
| latency / memory use at scale | **not measured** | |
| `cuda` / `coreml`, mcp 1.x, Qdrant server mode, Docker image | **not run** | |
| Python 3.10 / 3.11 / 3.12 (macOS) | verified | full pytest in clean virtualenvs; Linux via CI once the repository exists |

## Limitations

- Dense search is brute force and the whole store is held in RAM; BM25 statistics are
  rebuilt on the first search after a change. Fine up to low hundreds of thousands of items.
- Metadata filters run in Python; there is no SQL-side filtering.
- RRF uses equal weights and a fixed k; no tuned fusion.
- No deduplication, consolidation, TTL or importance decay for memories.
- `QdrantIndex` is experimental (writes by another process are not mirrored).
- A `Dockerfile` for the memory MCP server is included; it has not been built or tested.

## Development

```bash
pip install -e ".[dev,onnx,mcp]"
pytest                 # one test downloads SKILLRET-Edge-22M (~90 MB) once, then reuses the cache
ruff check . && ruff format --check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0 for the code in this repository. Model weights are downloaded from their own
repositories and keep their own licenses (see "Models").
