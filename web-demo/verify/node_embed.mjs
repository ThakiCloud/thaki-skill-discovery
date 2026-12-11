// Run the demo's own core (../skill_discovery_core.mjs) in node on verify/fixture.json and dump vectors + top-k.
// This is the same code path the page runs; only the Transformers.js build differs (node vs web bundle).
//
//   TJS_PATH=.../transformers.node.mjs NODE_USE_ENV_PROXY=1 HTTPS_PROXY=http://127.0.0.1:3139 \
//     node node_embed.mjs fixture.json out.json <cacheDir> [maxLength]
// maxLength defaults to 256 (the contract). Passing 512 is the negative control: it must NOT match on long inputs.
import fs from "node:fs";
import { MODEL_ID, REVISION, MAX_LENGTH, loadModel, embed, docText, buildIndex, search } from "../skill_discovery_core.mjs";

const [fixturePath, outPath, cacheDir, maxLenArg] = process.argv.slice(2);
const maxLength = maxLenArg ? Number(maxLenArg) : MAX_LENGTH;
const T = await import(process.env.TJS_PATH || "@huggingface/transformers");
T.env.allowLocalModels = false; // Hub path, like the browser
if (cacheDir) T.env.cacheDir = cacheDir;

const fx = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
const t0 = Date.now();
const m = await loadModel(T);
const loadMs = Date.now() - t0;
const index = await buildIndex(m, fx.skills, { maxLength });
const qv = await embed(m, fx.queries.map((q) => q.q), { maxLength });
const rankings = [];
for (const { q } of fx.queries) rankings.push((await search(m, index, q, 5, { maxLength })).map((h) => [h.id, h.score]));
const tokLens = fx.skills.map((s) => m.tokenizer(docText(s)).input_ids.dims[1]);
const qLens = fx.queries.map(({ q }) => m.tokenizer(q).input_ids.dims[1]);
const out = {
  model: MODEL_ID, revision: REVISION, max_length: maxLength, tjs_version: T.env.version, node: process.version,
  load_ms: loadMs, doc_vecs: index.map((s) => Array.from(s.vec)), query_vecs: qv.map((v) => Array.from(v)),
  rankings, doc_token_lengths_untruncated: tokLens, query_token_lengths_untruncated: qLens,
  doc_texts: fx.skills.map(docText),
};
fs.writeFileSync(outPath, JSON.stringify(out));
console.log(`ok load_ms=${loadMs} docs=${index.length} queries=${qv.length} max_length=${maxLength} tjs=${T.env.version}`);
