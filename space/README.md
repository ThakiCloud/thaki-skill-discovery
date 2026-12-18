---
title: Thaki Skill Discovery
emoji: 🔎
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Find the right agent skill with a 22M model on a CPU
models:
  - ThakiCloud/SKILLRET-Edge-22M
---

# Thaki Skill Discovery (Gradio, CPU)

Skill search with [`thaki-memory`](https://github.com/ThakiCloud/thaki-skill-discovery) v0.1.1 and
[SKILLRET-Edge-22M](https://huggingface.co/ThakiCloud/SKILLRET-Edge-22M) on ONNX Runtime (CPU).

- The sample catalogue is 48 made-up skills (the toy set from `examples/skill_discovery_smoke.py`).
- You can paste your own list (`name: description`, one per line, up to 200). It is embedded in memory for that
  request and discarded. The app writes nothing to disk and logs no input; Gradio flagging and analytics are off.
- English skill catalogues only. Scores in hybrid mode are fused rank scores (RRF), not probabilities.

A fully in-browser version (the model runs in your page) is at
[ThakiCloud/skill-discovery-demo](https://huggingface.co/spaces/ThakiCloud/skill-discovery-demo).
Source of this Space: `space/` in the GitHub repository.
