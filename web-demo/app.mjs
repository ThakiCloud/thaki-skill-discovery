// UI glue for index.html. All embedding happens in skill_discovery_core.mjs on this device.
// No fetch()/XHR/sendBeacon here: user text never leaves the page. The only network traffic is Transformers.js
// downloading the model files (and the ONNX Runtime WASM binary) on first load.
import * as T from "@huggingface/transformers";
import { loadModel, parseCatalogue, buildIndex, search, MODEL_ID } from "./skill_discovery_core.mjs";

const $ = (id) => document.getElementById(id);
const status = (msg, err = false) => { $("status").textContent = msg; $("status").classList.toggle("err", err); };

T.env.allowLocalModels = false; // never probe the serving origin for model files
// Load ONNX Runtime's WASM factory straight from the pinned jsDelivr URL instead of re-importing it from a blob:
// URL (the default), so the page's CSP does not need to allow blob: scripts. Measured: with the default the
// import is blocked by script-src and the model fails with "no available backend found".
T.env.useWasmCache = false;

let model = null, index = null;

async function reindex() {
  let skills;
  try { skills = parseCatalogue($("catalogue").value); } catch (e) { status(e.message, true); return; }
  if (!skills.length) { status("Paste at least one skill.", true); return; }
  $("index").disabled = true;
  status(`Embedding ${skills.length} skills…`);
  const t0 = performance.now();
  index = await buildIndex(model, skills);
  status(`Ready — ${index.length} skills indexed in ${Math.round(performance.now() - t0)} ms.`);
  $("index").disabled = false; $("q").disabled = false; $("go").disabled = false; $("q").focus();
}

async function runQuery(ev) {
  ev.preventDefault(); // no form submission, ever
  const q = $("q").value.trim();
  if (!q || !index) return;
  const t0 = performance.now();
  const hits = await search(model, index, q, Number($("k").value));
  const ms = performance.now() - t0;
  const ol = $("hits"); ol.replaceChildren();
  for (const h of hits) { // textContent only: pasted text is untrusted and is never parsed as HTML
    const li = document.createElement("li");
    const sc = Object.assign(document.createElement("span"), { className: "score", textContent: h.score.toFixed(3) });
    const nm = Object.assign(document.createElement("code"), { textContent: h.name });
    const ds = Object.assign(document.createElement("span"), { className: "desc", textContent: ` ${h.description}` });
    li.append(sc, nm, ds); ol.append(li);
  }
  $("timing").textContent = `query embedded and ranked in ${ms.toFixed(1)} ms (this device)`;
}

$("index").addEventListener("click", reindex);
$("qform").addEventListener("submit", runQuery);

try {
  let lastPct = -1;
  model = await loadModel(T, {
    progress_callback: (p) => {
      if (p.status === "progress" && p.file?.endsWith(".onnx")) {
        const pct = Math.floor(p.progress); if (pct !== lastPct) { lastPct = pct; status(`Downloading ${MODEL_ID} … ${pct}%`); }
      }
    },
  });
  await reindex();
} catch (e) {
  status(`Model failed to load: ${e.message}`, true);
  console.error(e);
}
