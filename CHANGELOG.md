# Changelog

## 0.1.1 (2026-12-18)

- Fix: support `tokenizers` 1.0 (builder API + `compile()`); the 0.x API keeps working and is tested in CI.
- Release workflow: wheel and sdist are built, smoke-tested and attached to the GitHub Release. PyPI upload is a
  separate opt-in job (`workflow_dispatch` input or the `PYPI_PUBLISH` repository variable).
- Docs: `docs/integrations.md` (Claude Code / MCP clients, `.mcp.json`), `docs/technical-note.md` (design and
  measured results), `examples/mcp_client_check.py`, `examples/mcp.json`.
- Gradio demo app in `space/` (CPU, runs locally; not hosted yet).

## 0.1.0.dev0

- Initial public preview.
