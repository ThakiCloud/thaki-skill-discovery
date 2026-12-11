# Contributing

Thanks for helping. This is a developer preview, so the API can still change.

## Set up

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,onnx,mcp]"
pytest
ruff check . && ruff format --check .
```

Python 3.10-3.12 are tested in CI. One test (`test_onnx_skillret_22m_end_to_end`) downloads
`ThakiCloud/SKILLRET-Edge-22M` (~90 MB) into the Hugging Face cache the first time and reuses
it after that; it skips only when the model is not cached and the Hub cannot be reached.
Everything else runs offline with fake or `hashing` embedders.

## Pull requests

- One topic per pull request; include tests for behaviour changes.
- Keep the core dependency list at `numpy`. New runtime dependencies go behind an extra.
- Do not commit model weights, datasets, or large binary files.
- Changing a registry entry (repo, revision, pooling, prefixes, max length) needs the model
  card and its config files as evidence: update `CARD_SETTINGS` in
  `tests/test_models_and_mcp.py` and say in the PR where each value comes from. A pinned
  revision must be a full 40-character commit hash.
- Anything that parses skill files or returns search results must keep the rules in
  [SECURITY.md](SECURITY.md): untrusted input is read as text only, and no tool runs,
  installs or enables what it finds.
- README claims must be backed by a test or a command you ran; say which in the PR.

## Reporting bugs

Open an issue with the version or commit, the command or code you ran, what you expected and
what happened. Report security problems privately (see SECURITY.md).

By contributing you agree that your contributions are licensed under the Apache License 2.0.
