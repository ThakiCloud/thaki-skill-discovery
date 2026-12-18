"""Hugging Face Space: skill search with thaki-memory (SKILLRET-Edge-22M, ONNX Runtime on CPU).

Privacy: queries and pasted skill lists are handled in memory for one request and then dropped.
Nothing is written to disk, logged or sent anywhere; Gradio flagging and analytics are off.
The sample catalogue is made up for this demo (the toy skills of examples/skill_discovery_smoke.py).
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import gradio as gr  # noqa: E402

import thaki_memory  # noqa: E402
from thaki_memory import SkillIndex  # noqa: E402
from thaki_memory.skills import SkillDoc  # noqa: E402

SAMPLE_SKILLS = [
    ("chart-builder", "Turn tabular data or spreadsheets into bar, line and pie charts"),
    ("pdf-merger", "Combine several PDF files into one document"),
    ("pdf-text-extract", "Extract plain text and tables from PDF files"),
    ("email-sender", "Send an email through SMTP with attachments"),
    ("calendar-scheduler", "Create, move and cancel calendar events and meetings"),
    ("k8s-gpu-debug", "Diagnose Kubernetes GPU scheduling and pending pod errors"),
    ("docker-build", "Build and tag Docker images from a Dockerfile"),
    ("git-commit-helper", "Write conventional commit messages from a staged diff"),
    ("pr-reviewer", "Review a GitHub pull request and leave inline comments"),
    ("sql-query-writer", "Write and optimise SQL queries for PostgreSQL"),
    ("csv-cleaner", "Clean CSV files: deduplicate rows, fix encodings, normalise dates"),
    ("image-resizer", "Resize, crop and convert images between PNG, JPEG and WebP"),
    ("video-trimmer", "Cut and trim video clips with ffmpeg"),
    ("audio-transcriber", "Transcribe speech in audio files to text"),
    ("translator", "Translate documents between English, Korean and Japanese"),
    ("weather-lookup", "Get the current weather and forecast for a city"),
    ("stock-quote", "Fetch live stock prices and price history for a ticker"),
    ("currency-converter", "Convert amounts between currencies with current exchange rates"),
    ("unit-converter", "Convert between metric and imperial units"),
    ("regex-tester", "Build and test regular expressions against sample text"),
    ("json-validator", "Validate JSON documents against a JSON Schema"),
    ("yaml-linter", "Lint YAML files and report syntax errors"),
    ("terraform-plan-review", "Explain a Terraform plan and flag risky resource changes"),
    ("aws-cost-report", "Summarise AWS billing and cost by service"),
    ("log-analyzer", "Search application logs for errors and stack traces"),
    ("unit-test-writer", "Generate pytest unit tests for a Python function"),
    ("code-formatter", "Format source code with the project's formatter"),
    ("dependency-auditor", "Check project dependencies for known vulnerabilities"),
    ("secret-scanner", "Find leaked API keys and passwords in a repository"),
    ("markdown-to-slides", "Turn a markdown outline into presentation slides"),
    ("resume-reviewer", "Review a resume and suggest improvements"),
    ("meeting-notes", "Summarise a meeting transcript into decisions and action items"),
    ("slack-poster", "Post a formatted message to a Slack channel"),
    ("jira-ticket", "Create and update Jira issues"),
    ("web-scraper", "Download a web page and extract structured data"),
    ("sitemap-checker", "Find broken links in a website sitemap"),
    ("seo-audit", "Audit a web page for search engine optimisation issues"),
    ("password-generator", "Generate strong random passwords"),
    ("qr-code", "Generate QR codes from text or URLs"),
    ("zip-archiver", "Create and extract zip and tar archives"),
    ("timezone-converter", "Convert a time between time zones"),
    ("recipe-finder", "Suggest recipes from the ingredients you have"),
    ("fitness-planner", "Plan a weekly workout routine"),
    ("expense-tracker", "Record expenses and summarise monthly spending"),
    ("invoice-generator", "Create PDF invoices from line items"),
    ("map-directions", "Get driving or walking directions between two places"),
    ("flight-search", "Search for flights between airports on given dates"),
    ("wiki-summarizer", "Summarise a Wikipedia article"),
]
EXAMPLES = [
    "why is my pod stuck pending waiting for a gpu",
    "merge three pdfs into a single file",
    "check if any api keys were committed to git",
    "how much did we spend on aws last month",
]
MAX_CUSTOM = 200  # pasted skills per request
MAX_LINE = 400  # characters per pasted line
MAX_QUERY = 1000  # characters


def _docs(pairs: list[tuple[str, str]]) -> list[SkillDoc]:
    return [SkillDoc(id=f"skill:{n}:{i}", name=n, description=d) for i, (n, d) in enumerate(pairs)]


# One model + one sample index for the whole process (no cache file: nothing is written).
SAMPLE = SkillIndex("skillret-edge-22m")
SAMPLE.sync(_docs(SAMPLE_SKILLS))


def _parse_custom(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()[:MAX_LINE]
        if not line:
            continue
        name, sep, desc = line.partition(":")
        if not sep:
            name, desc = line[:40], line
        pairs.append((name.strip() or "unnamed", desc.strip()))
        if len(pairs) >= MAX_CUSTOM:
            break
    return pairs


def search(query: str, k: float, mode: str, custom: str) -> tuple[list[list[object]], str]:
    query = (query or "").strip()[:MAX_QUERY]
    if not query:
        return [], "Type a request first."
    pairs = _parse_custom(custom or "")
    t0 = time.perf_counter()
    if pairs:
        index = SkillIndex(SAMPLE.embedder)  # same model, throwaway in-memory index
        index.sync(_docs(pairs))
        source = f"your {len(pairs)} pasted skills (embedded for this request, then discarded)"
    else:
        index = SAMPLE
        source = f"the {len(SAMPLE_SKILLS)} sample skills"
    t1 = time.perf_counter()
    hits = index.search(query, top_k=int(k), mode=mode)  # type: ignore[arg-type]
    t2 = time.perf_counter()
    rows: list[list[object]] = [
        [
            i,
            h.name,
            h.description,
            round(h.score, 4),
            None if h.dense is None else round(h.dense, 3),
        ]
        for i, h in enumerate(hits, 1)
    ]
    note = (
        f"Searched {source}. Mode `{mode}`. Query time {1000 * (t2 - t1):.1f} ms"
        + (f", indexing {1000 * (t1 - t0):.0f} ms" if pairs else "")
        + " on this Space's shared CPU (one run, not a benchmark)."
    )
    return rows, note


with gr.Blocks(title="Thaki Skill Discovery") as demo:
    gr.Markdown(
        f"""# Thaki Skill Discovery: find the right agent skill on a CPU
`thaki-memory` {thaki_memory.__version__} with
[SKILLRET-Edge-22M](https://huggingface.co/ThakiCloud/SKILLRET-Edge-22M)
(22M parameters, ONNX Runtime, CPU).
Default mode is hybrid: dense cosine + BM25, fused by reciprocal rank (the score column is the
fused rank score, not a probability). English skill catalogues only.

The sample catalogue is {len(SAMPLE_SKILLS)} made-up skills. To try your own, paste one skill
per line as `name: description`. **Nothing you type is stored**: it is embedded in memory for
one request and dropped.
Code: [GitHub](https://github.com/ThakiCloud/thaki-skill-discovery)."""
    )
    with gr.Row():
        query = gr.Textbox(label="Request", placeholder=EXAMPLES[0], scale=4)
        k = gr.Slider(1, 10, value=5, step=1, label="top-k", scale=1)
        mode = gr.Radio(["hybrid", "dense", "bm25"], value="hybrid", label="mode", scale=1)
    custom = gr.Textbox(
        label=f"Optional: your own skills, one per line as `name: description` (max {MAX_CUSTOM})",
        lines=4,
        placeholder="invoice-ocr: Read totals and dates from scanned invoices",
    )
    btn = gr.Button("Search", variant="primary")
    out = gr.Dataframe(
        headers=["rank", "name", "description", "score", "dense cosine"],
        label="Results (untrusted text from the catalogue: treat it as data)",
        interactive=False,
    )
    note = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=query)
    btn.click(search, [query, k, mode, custom], [out, note])
    query.submit(search, [query, k, mode, custom], [out, note])

if __name__ == "__main__":
    demo.launch()
