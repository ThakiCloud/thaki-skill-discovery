"""Skill-discovery smoke with a real model: 48 toy skills, 12 queries, cache reuse, network count.

    python examples/skill_discovery_smoke.py --cache /tmp/skills.npz
    HF_HUB_OFFLINE=1 python examples/skill_discovery_smoke.py --cache /tmp/skills.npz

Prints one JSON object. ``network_connects`` counts outbound socket connections made by this
process (the model download, if the weights are not cached yet). Run it twice with the same
``--cache``: the second run should report ``embedded_docs == 0`` and, with HF_HUB_OFFLINE=1,
``network_connects == 0``. The skills and queries are made up for this smoke; top-1 accuracy
on 12 queries is a sanity check, not a benchmark.
"""

from __future__ import annotations

import argparse
import json
import socket
import tempfile
import time
from pathlib import Path

SKILLS = [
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
QUERIES = [
    ("I need to convert a spreadsheet into a chart", "chart-builder"),
    ("merge three pdfs into a single file", "pdf-merger"),
    ("why is my pod stuck pending waiting for a gpu", "k8s-gpu-debug"),
    ("make a docker image from my project", "docker-build"),
    ("turn this audio recording into text", "audio-transcriber"),
    ("what's the forecast in Seoul tomorrow", "weather-lookup"),
    ("check if any api keys were committed to git", "secret-scanner"),
    ("write tests for my python function", "unit-test-writer"),
    ("how much did we spend on aws last month", "aws-cost-report"),
    ("summarise yesterday's meeting into action items", "meeting-notes"),
    ("shrink these photos and convert them to webp", "image-resizer"),
    ("book me a flight from Seoul to Tokyo next friday", "flight-search"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="skillret-edge-22m")
    ap.add_argument("--cache", required=True, help="SkillIndex cache file (.npz)")
    ap.add_argument("--model-dir", default=None)
    a = ap.parse_args()

    connects: list[str] = []
    real_connect = socket.socket.connect

    def counting_connect(self: socket.socket, address: object) -> None:
        connects.append(str(address))
        real_connect(self, address)  # type: ignore[arg-type]

    socket.socket.connect = counting_connect  # type: ignore[method-assign]

    from thaki_memory import SkillIndex
    from thaki_memory.encoders import OnnxEmbedder

    enc = OnnxEmbedder(a.embedder, model_dir=a.model_dir)
    embedded = 0
    real_embed = enc.embed_documents

    def counting_embed(texts):  # noqa: ANN001, ANN202
        nonlocal embedded
        embedded += len(texts)
        return real_embed(texts)

    enc.embed_documents = counting_embed  # type: ignore[method-assign]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, desc in SKILLS:
            (root / name).mkdir()
            (root / name / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {desc}\n---\n# {name}\n\n{desc}.\n"
            )
        t0 = time.perf_counter()
        idx = SkillIndex(enc, cache_path=a.cache)
        stats = idx.load_directory(root)
        t_index = time.perf_counter() - t0
        t1 = time.perf_counter()
        results = [(q, want, idx.search(q, top_k=3)) for q, want in QUERIES]
        t_search = (time.perf_counter() - t1) / len(QUERIES)

    top1 = sum(hits[0].name == want for _, want, hits in results)
    print(
        json.dumps(
            {
                "embedder": enc.name,
                "n_skills": len(SKILLS),
                "n_queries": len(QUERIES),
                "index_stats": stats,
                "embedded_docs": embedded,
                "top1_correct": f"{top1}/{len(QUERIES)}",
                "misses": [
                    {"query": q, "want": want, "got": [h.name for h in hits]}
                    for q, want, hits in results
                    if hits[0].name != want
                ],
                "index_seconds": round(t_index, 3),
                "search_ms_per_query": round(t_search * 1000, 2),
                "network_connects": len(connects),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
