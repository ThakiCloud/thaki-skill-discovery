# Thaki Skill Discovery: technical note (v0.1.1)

What the package does, how it ranks, and what we have measured. Every number below comes from an evaluation run we
did (December 2026); the raw run artifacts are not part of this repository. Where something was not measured, this
note says so instead of estimating.

## 1. Problem and design

An agent with hundreds of skills or MCP tools cannot read every description on every turn. This package keeps the
catalogue outside the context window and returns the few entries that match a request:

- **Documents**: each `SKILL.md` (or MCP `tools/list` entry) becomes `name | description | body[:512]`. Files are
  parsed as text only (no YAML loader, no imports, no execution); files over 256 KB and symlinks that leave the root
  are skipped.
- **Encoder**: `ThakiCloud/SKILLRET-Edge-22M` by default (BERT-style, 384-dim, CLS pooling, no query prefix,
  256-token truncation, the settings the model was trained and evaluated with). ONNX Runtime + HF `tokenizers`,
  pinned revision, about 90 MB. `SKILLRET-Edge-109M` (768-dim, about 436 MB) is the larger option.
- **Ranking**: exact cosine over an in-memory matrix plus Okapi BM25 (k1=1.5, b=0.75), fused with reciprocal-rank
  fusion (k=60). `mode="dense"` or `mode="bm25"` selects one signal.
- **Incremental index**: a content hash per document, so `load_directory` re-embeds only new or changed files; an
  optional `.npz` cache keeps vectors across restarts.
- **Surfaces**: Python (`SkillIndex`), CLI (`thaki-skills search`), stdio MCP server (`thaki-skills serve`,
  tools `skill_search` and `skill_reindex`, both read-only). See [integrations.md](integrations.md).

## 2. Evaluation setup (independent check)

- **Corpus**: 768 public skills (19 from `anthropics/skills`, 548 from `openai/plugins`, 201 from SkillsBench). We
  removed 86 that overlap the SKILLRET training data (same repo, name or description, or cosine >= 0.9), and 175
  held out for "no answer" queries. The `clean_indep` corpus has **530 skills**.
- **Queries** (test split): E1 n=128 and E2 n=323 are LLM-generated requests filtered by code (paraphrase,
  confusable, multilingual, multi-answer, prompt-injection categories); SB n=30 are real SkillsBench task texts with
  the skills shipped with each task as the answer. **Labels are machine-generated and code-filtered (silver); no
  human verified them.**
- **Systems**: SkillRet-Edge-22M and -109M, their untuned base models (`snowflake-arctic-embed-xs` / `-m`),
  `Qwen3-Embedding-0.6B`, and BM25. Each dense model was also run in hybrid mode.
- **Hardware for latency**: one Linux x86_64 CPU job, 4 threads, sentence-transformers path. Latency is per query
  with the index already built.
- Confidence intervals are 95% bootstrap intervals over queries.

## 3. Results on SKILL.md catalogues (`clean_indep`, 530 skills)

Recall@5 [95% CI], test split.

| system | E1 (n=128) | E2 (n=323) | SB (n=30) | p50 / p95 ms (E1) |
|---|---|---|---|---|
| SkillRet-Edge-22M, dense | 84.8 [77.5, 90.7] | 80.8 [76.2, 85.5] | 79.6 [68.9, 88.8] | 4.1 / 6.3 |
| SkillRet-Edge-22M, hybrid (package default) | 83.3 [76.0, 90.2] | 78.5 [73.4, 83.3] | 80.6 [70.1, 89.8] | 6.4 / 9.4 |
| SkillRet-Edge-109M, dense | 83.8 [76.0, 90.7] | 86.4 [82.4, 90.5] | 89.1 [80.4, 95.8] | 21.0 / 30.8 |
| arctic-embed-xs (22M base), dense | 74.5 [65.7, 82.4] | 73.8 [68.4, 79.1] | 78.7 [68.2, 88.8] | 4.5 / 6.0 |
| arctic-embed-m (109M base), dense | 80.9 [72.5, 87.7] | 81.4 [76.6, 85.9] | 85.6 [75.0, 93.9] | 23.0 / 32.6 |
| Qwen3-Embedding-0.6B, dense | 79.9 [72.1, 87.3] | 77.7 [72.7, 82.4] | 70.2 [57.4, 81.8] | 159.9 / 207.2 |
| BM25 | 69.1 [60.8, 77.9] | 71.3 [65.7, 76.6] | 76.4 [65.0, 86.8] | 1.2 / 1.7 |

Paired bootstrap on the same queries (10,000 resamples), difference to 22M dense:

- 22M dense is higher than its base `arctic-embed-xs` (E1 R@5 +10.3 points, 95% CI [3.4, 17.2]; E2 +7.0 [2.9, 11.2])
  and than BM25 (E1 +15.7 [7.8, 24.0]; E2 +9.5 [4.5, 14.3]).
- Against `arctic-embed-m` and `Qwen3-Embedding-0.6B` the intervals include zero on E1 and E2. The data does not show
  22M is better than those two, and it does not show they are equal either.
- The hybrid default is not shown to improve on dense (E1 -1.5 [-6.4, +3.4], E2 -2.3 [-6.0, +1.4]).
- 109M dense is higher than 22M dense on E2 (R@5 +5.6 [1.9, 9.7]) and SB (+9.4 [3.3, 16.7]).
- No multiple-comparison correction was applied.

Where 22M dense fails (Recall@5 < 1, 561 dev+test queries with an answer, 119 failures): non-English queries fail
40.2% of the time vs 17.2% for English (the model is English-only), and queries with two or more correct skills fail
45.2% vs 16.5% for single-answer queries, mostly by finding one of them and missing the other.

## 4. Where it does not work: general tool retrieval

Recall@5 [95% CI], 10,000-document indexes.

| system | ToolRet subsample (1,000 queries) | MCP registry servers (64 queries) |
|---|---|---|
| SkillRet-Edge-22M, dense | 36.4 [33.8, 39.3] | 48.4 [35.9, 60.9] |
| SkillRet-Edge-22M, hybrid | 43.4 [40.8, 46.2] | 39.1 [28.1, 51.6] |
| Qwen3-Embedding-0.6B, dense | 47.6 [44.8, 50.4] | 53.1 [40.6, 65.6] |
| BM25 | 37.6 [35.2, 40.3] | 15.6 [7.8, 25.0] |

The SkillRet models were trained on skill descriptions. On general tool descriptions 22M dense is no better than
BM25 on ToolRet, and a general embedding model is ahead. Use this package for `SKILL.md`-style catalogues, and
measure before using it to route generic MCP tools.

## 5. CPU cost with the ONNX runtime

Same CPU job for both models, ONNX FP32, 4 threads, 530 documents, 686 queries, dense search:

| model | ONNX file | peak RSS | index 530 docs | query p50 / p95 | hybrid p50 |
|---|---|---|---|---|---|
| SkillRet-Edge-22M | 91 MB | 792 MB | 9.5 s | 4.3 / 18.8 ms | 6.1 ms |
| SkillRet-Edge-109M | 436 MB | 1,597 MB | 31.5 s | 16.7 / 67.8 ms | 18.8 ms |

With 1 thread, 22M p50 was 6.7 ms. In the same job, ONNX vectors matched the PyTorch reference (minimum cosine >=
0.9999999999, identical top-10) for both models. RSS is the whole evaluation process, not the package alone.

## 6. What is not established

- **Agent task success** with and without skill discovery: not measured.
- **Abstention**: a cosine threshold on 22M dense could not keep wrong selections for "no answer" queries under 5%
  while keeping recall. On dev, the threshold that met 5% left Recall@5 at 36.3%. `select(...)` thresholds are off by
  default for this reason.
- **Targets we set before the run** (Recall@5 >= 90%, Recall@10 >= 95%) were not reached by any system on the
  independent corpus.
- **Silver labels and generator overlap**: queries were generated by an LLM from the same model family that generated
  the SKILLRET training queries, which may favour the SkillRet models.
- **Non-English catalogues**, catalogues above a few thousand skills, Windows: not measured.

## 7. Reproduce the package-level checks

```bash
git clone --branch v0.1.1 https://github.com/ThakiCloud/thaki-skill-discovery && cd thaki-skill-discovery
pip install ".[onnx,mcp,dev]" && pytest
python examples/skill_discovery_smoke.py --cache /tmp/skills.npz     # 48 toy skills, 12 queries, cache reuse
python examples/mcp_client_check.py ./skills "merge two pdf files"   # stdio MCP round trip
```

The evaluation harness and corpora above are not in this repository; the numbers in sections 3 to 5 can be checked
against the conditions stated here, not re-run from this repository alone.
