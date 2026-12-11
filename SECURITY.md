# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub's private vulnerability reporting
("Security" tab -> "Report a vulnerability") on this repository, not in a public issue.
Include the version or commit, a minimal reproduction, and the impact you see. This is a
developer preview maintained on a best-effort basis; there is no bug bounty.

## Threat model

`thaki-memory` runs locally, inside the agent's own process or as a stdio MCP server
started by the agent's host. It has no network listener and no authentication of its own:
whoever can start the process or write to its files has the same access as the user who
runs it.

### Skill files and tool descriptions are untrusted data

`SKILL.md` files and MCP `tools/list` entries usually come from third parties. The package
treats them as untrusted input:

- They are read as text only. Front matter is parsed with a small line parser; no YAML
  loader, no `import`, no `eval`/`exec`, no subprocess. A test feeds a file with a YAML
  `!!python/object` tag, shell commands and script tags and checks nothing runs.
- Files larger than 256 KB are skipped. Symlinks that resolve outside the indexed root are
  skipped. Control characters are stripped from the parsed text.
- Indexing never sends skill content over the network.

### Search results are untrusted output

Whatever `skill_search`, `SkillIndex.search` or `memory_search` returns is text that came
from those files or from earlier `memory_add` calls. It can contain prompt-injection
attempts ("ignore previous instructions ..."). The MCP tool descriptions say so, and every
`skill_search` hit carries `"trust": "untrusted"`. An agent should treat results as data:
show or rank them, but do not follow instructions inside them and do not give them more
privilege than the text of any web page.

### Discovery never grants permission

No tool in this package runs, installs, enables or authorises a skill or tool. A search hit
is a suggestion; whether the agent may call the suggested tool is decided by the agent's
host and its own permission system, exactly as without this package. Specifically:

- The skills MCP server exposes only `skill_search` and `skill_reindex`, both annotated
  read-only and closed-world (`readOnlyHint=true`, `openWorldHint=false`).
- `skill_reindex` takes no arguments; it rescans only the directory given on the command
  line, so a client cannot make the server read another path.
- The memory MCP server's tools only read and write rows of its own SQLite file
  (`memory_forget` is annotated destructive).
- Tests assert the exact tool sets, so a new tool cannot be added silently.

### Local data

See "Local data" in the README for what is stored, where, and how to delete it. The SQLite
store is not encrypted; `forget` uses SQLite `secure_delete`. File permissions follow the
user's umask.

### Network and supply chain

- The only network access is downloading model files from the Hugging Face Hub via
  `huggingface_hub`, at a commit pinned in `registry.py` so an upstream change cannot alter
  the model silently. Use `model_dir=`, `HF_HUB_OFFLINE=1` or the `hashing` embedder to run
  with no network at all. No telemetry is sent by this package.
- Model files are ONNX graphs and `tokenizer.json`, loaded with ONNX Runtime and
  `tokenizers`; no pickle files are loaded.
