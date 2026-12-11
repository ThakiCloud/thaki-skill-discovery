// Thaki Skill Discovery — shared core for the browser demo (index.html) and the node parity check
// (verify/node_embed.mjs). Pure logic, no DOM, no network calls of its own: the only network access is the
// Transformers.js model download that loadModel() triggers (Hugging Face Hub, pinned revision).
//
// The encoder contract mirrors packages/thaki-memory/src/thaki_memory/skills.py + registry.py
// ("skillret-edge-22m"), which is what the published numbers were measured with:
//   - document text  = `${name} | ${description} | ${body[:512]}`  (code points, after NFC + control-char clean)
//   - queries        = bare (no instruction prefix)
//   - truncation     = 256 tokens incl. [CLS]/[SEP] (tokenizer_config.json says 512 — overridden; see encodeBatch)
//   - pooling        = CLS (token 0 of last_hidden_state), then L2 normalisation
//   - score          = cosine (dot product of unit vectors)

export const MODEL_ID = "ThakiCloud/SKILLRET-Edge-22M";
export const REVISION = "14dcfa6e09b47c474f21708c716b7c763393d115"; // same pin as thaki_memory registry
export const MAX_LENGTH = 256;
export const BODY_CHARS = 512;
export const MAX_SKILLS = 2000; // browser safety cap for pasted catalogues

const CTRL = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g;

/** Same as skills._clean: NFC, control characters -> space, strip. */
export function clean(text) {
  return String(text ?? "").normalize("NFC").replace(CTRL, " ").trim();
}

/** Same as SkillDoc.text(): Python slices code points, so slice code points here too (not UTF-16 units). */
export function docText({ name, description, body = "" }) {
  return `${name} | ${description} | ${Array.from(body).slice(0, BODY_CHARS).join("")}`;
}

function fromObject(o, i) {
  if (typeof o !== "object" || o === null) return null;
  const name = clean(o.name ?? o.id ?? "");
  if (!name) return null;
  let body = clean(o.body ?? "");
  const props = o.inputSchema?.properties;
  if (!body && props && typeof props === "object") {
    // MCP tools/list entry: argument names + descriptions go into the body (skills.mcp_tools_to_docs)
    body = clean(Object.entries(props)
      .map(([arg, spec]) => `${arg}: ${spec && typeof spec === "object" ? spec.description ?? "" : ""}`
        .replace(/^[:\s]+|[:\s]+$/g, ""))
      .join("; "));
  }
  return { id: String(o.id ?? name ?? i), name, description: clean(o.description ?? ""), body };
}

/**
 * Parse a pasted catalogue. Accepted formats:
 *   1. JSON array of {name, description, body?} or MCP tools/list entries {name, description, inputSchema}
 *   2. JSON object {"skill-id": "description", ...}
 *   3. one skill per line: `name | description [| body]`  or  `name: description`
 * Returns [{id, name, description, body}]. Never evaluates the input.
 */
export function parseCatalogue(text) {
  const src = String(text ?? "").trim();
  if (!src) return [];
  let out = [];
  if (src.startsWith("[") || src.startsWith("{")) {
    let j;
    try { j = JSON.parse(src); } catch (e) { throw new Error(`Looks like JSON but does not parse: ${e.message}`); }
    if (Array.isArray(j)) out = j.map(fromObject).filter(Boolean);
    else if (Array.isArray(j.tools)) out = j.tools.map(fromObject).filter(Boolean);
    else out = Object.entries(j).map(([id, d]) => ({ id, name: clean(id), description: clean(d), body: "" }));
  } else {
    for (const line of src.split(/\r?\n/)) {
      if (!line.trim() || line.trim().startsWith("#")) continue;
      let parts = line.split("|");
      if (parts.length < 2) {
        const k = line.indexOf(":");
        parts = k > 0 ? [line.slice(0, k), line.slice(k + 1)] : [line, ""];
      }
      const [name, description, ...rest] = parts.map(clean);
      if (name) out.push({ id: name, name, description, body: clean(rest.join("|")) });
    }
  }
  if (out.length > MAX_SKILLS) throw new Error(`${out.length} skills pasted; this demo caps at ${MAX_SKILLS}.`);
  const seen = new Set();
  return out.map((s) => { let id = s.id, n = 2; while (seen.has(id)) id = `${s.id}#${n++}`; seen.add(id); return { ...s, id }; });
}

/** Load tokenizer + ONNX model (fp32 onnx/model.onnx) from the Hub at the pinned revision. */
export async function loadModel(T, { modelId = MODEL_ID, revision = REVISION, progress_callback } = {}) {
  const tokenizer = await T.AutoTokenizer.from_pretrained(modelId, { revision, progress_callback });
  // fp32 is the only ONNX file in the repo; the default device is WASM (CPU) in browsers and CPU in node.
  const model = await T.AutoModel.from_pretrained(modelId, { revision, dtype: "fp32", progress_callback });
  return { T, tokenizer, model };
}

/**
 * Tokenise like HF `tokenizers` with enable_truncation(max_length) + enable_padding(), which is what the Python
 * reference does: [CLS] + first (maxLength-2) word pieces + [SEP], right-padded to the longest in the batch.
 * Why not tokenizer(texts, {truncation: true, max_length}): in Transformers.js 4.3.2 that cuts the trailing [SEP]
 * off over-long inputs (measured: ids end in a word piece, not 102), which moved the cosine of a 571-token query
 * to 0.9992 vs the Python reference. Doing it by hand keeps [SEP].
 */
export function encodeBatch(T, tokenizer, texts, maxLength = MAX_LENGTH) {
  const [cls, sep] = tokenizer.encode(""); // [CLS], [SEP] for this BERT tokenizer
  const seqs = texts.map((t) => [cls, ...tokenizer.encode(t, { add_special_tokens: false }).slice(0, maxLength - 2), sep]);
  const L = Math.max(...seqs.map((s) => s.length));
  const ids = new BigInt64Array(seqs.length * L), mask = new BigInt64Array(seqs.length * L);
  seqs.forEach((s, r) => s.forEach((id, c) => { ids[r * L + c] = BigInt(id); mask[r * L + c] = 1n; }));
  const shape = [seqs.length, L];
  return {
    input_ids: new T.Tensor("int64", ids, shape),
    attention_mask: new T.Tensor("int64", mask, shape),
    token_type_ids: new T.Tensor("int64", new BigInt64Array(seqs.length * L), shape),
  };
}

/** Embed texts -> array of Float32Array unit vectors (CLS pooling, L2). */
export async function embed({ T, tokenizer, model }, texts, { maxLength = MAX_LENGTH, batchSize = 16 } = {}) {
  const vecs = [];
  for (let i = 0; i < texts.length; i += batchSize) {
    const chunk = texts.slice(i, i + batchSize);
    const inputs = encodeBatch(T, tokenizer, chunk, maxLength);
    const { last_hidden_state: h } = await model(inputs);
    const [b, s, d] = h.dims;
    for (let r = 0; r < b; r++) {
      const v = Float32Array.from(h.data.subarray(r * s * d, r * s * d + d)); // token 0 = [CLS]
      let n = 0; for (let k = 0; k < d; k++) n += v[k] * v[k];
      n = Math.sqrt(n) || 1; for (let k = 0; k < d; k++) v[k] /= n;
      vecs.push(v);
    }
  }
  return vecs;
}

export async function buildIndex(m, skills, opts) {
  const vecs = await embed(m, skills.map(docText), opts);
  return skills.map((s, i) => ({ ...s, vec: vecs[i] }));
}

/** Dense-only ranking (SkillIndex mode="dense"). Stable on ties, like numpy argsort(kind="stable"). */
export async function search(m, index, query, k = 5, opts) {
  const [q] = await embed(m, [query], opts);
  const scored = index.map((s, i) => {
    let dot = 0; for (let j = 0; j < q.length; j++) dot += q[j] * s.vec[j];
    return { i, id: s.id, name: s.name, description: s.description, score: dot };
  });
  scored.sort((a, b) => b.score - a.score || a.i - b.i);
  return scored.slice(0, k);
}
