# Using Thaki Skill Discovery from Claude Code and other MCP clients

`thaki-skills serve <dir>` is a stdio [MCP](https://modelcontextprotocol.io) server. It indexes every
`SKILL.md` under `<dir>` (the [Agent Skills](https://docs.claude.com/en/docs/agents-and-tools/agent-skills/overview)
file format: YAML front matter with `name` and `description`, then a Markdown body) and exposes two tools:

| tool | arguments | what it does |
|---|---|---|
| `skill_search` | `query` (string), `k` (1-50, default 5), `mode` (`hybrid` \| `dense` \| `bm25`) | returns the `k` most relevant skills, each with `"trust": "untrusted"` |
| `skill_reindex` | none | re-scans the configured directory; only new or changed files are re-embedded |

Both tools are annotated `readOnlyHint: true`, `destructiveHint: false`, `openWorldHint: false`. The server
only suggests skills. It does not run, install, enable or grant permission to anything, and a client cannot
point it at another directory.

Everything below was run on 2026-12-18 (macOS, Apple silicon, Python 3.12, fresh virtualenv with
`tokenizers` 1.0.0, `mcp` 2.3.0, `onnxruntime` 1.32.0, Claude Code 2.1.352). Outputs are copied from those runs.

## 1. Install

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install "thaki-memory[onnx,mcp] @ git+https://github.com/ThakiCloud/thaki-skill-discovery@v0.1.1"
```

The first search downloads `ThakiCloud/SKILLRET-Edge-22M` (about 90 MB, pinned revision) into the Hugging Face
cache. After that, `HF_HUB_OFFLINE=1` works and the server makes no network connections.

## 2. A skills directory

Any folder of `SKILL.md` files works, at any depth (for Claude Code that is typically `~/.claude/skills` or
`.claude/skills` in a project). A three-skill example:

```bash
mkdir -p skills/chart-builder skills/pdf-merger skills/k8s-gpu
printf -- '---\nname: chart-builder\ndescription: Turn spreadsheet data into bar or line charts\n---\n' > skills/chart-builder/SKILL.md
printf -- '---\nname: pdf-merger\ndescription: Combine several PDF files into one document\n---\n' > skills/pdf-merger/SKILL.md
printf -- '---\nname: k8s-gpu\ndescription: Debug Kubernetes pods stuck pending on GPU scheduling\n---\n' > skills/k8s-gpu/SKILL.md

thaki-skills search ./skills "merge two pdf files" -k 2
```

```text
# indexed 3 skills (new 3, changed 0)
1. pdf-merger  [0.0328]  pdf-merger/SKILL.md
   Combine several PDF files into one document
2. chart-builder  [0.0161]  chart-builder/SKILL.md
   Turn spreadsheet data into bar or line charts
```

In the default hybrid mode the bracketed number is the reciprocal-rank-fusion score, not a probability.

## 3. Claude Code: `.mcp.json`

Put this in `.mcp.json` at the root of a project (project scope; a copy is in `examples/mcp.json`). Use absolute paths; `command` must be the
`thaki-skills` executable of the virtualenv you installed into.

```json
{
  "mcpServers": {
    "thaki-skills": {
      "command": "/absolute/path/to/.venv/bin/thaki-skills",
      "args": ["serve", "/absolute/path/to/skills"],
      "env": { "HF_HUB_OFFLINE": "1" }
    }
  }
}
```

Drop the `env` block until the model has been downloaded once (step 2 does that). The same block works for
other MCP clients that read an `mcpServers` map. Optional environment variables: `THAKI_SKILLS_CACHE=/path/skills.npz`
keeps the vectors between restarts, and `THAKI_SKILLS_EMBEDDER=skillret-edge-109m` switches to the larger model.

Claude Code asks you to approve a project-scoped server the first time. Before approval, `claude mcp list`
showed:

```text
thaki-skills: /…/.venv/bin/thaki-skills serve /…/skills - ⏸ Pending approval (run `claude` here and approve when asked)
```

Run `claude` in that directory and approve it. To check without the interactive prompt, pass the file
explicitly. This headless run is what we used to verify the integration:

```bash
claude -p "Call the skill_search tool of the thaki-skills MCP server with query 'merge two pdf files' and k=2. \
Reply with only the returned skill names, one per line." \
  --mcp-config .mcp.json --strict-mcp-config \
  --allowedTools "mcp__thaki-skills__skill_search" --output-format stream-json --verbose
```

Relevant events from that run, abridged:

```text
init        mcp_servers=[{'name': 'thaki-skills', 'status': 'connected'}]
            tools=['mcp__thaki-skills__skill_reindex', 'mcp__thaki-skills__skill_search']
tool_use    mcp__thaki-skills__skill_search {'query': 'merge two pdf files', 'k': 2}
tool_result {"result":[{"id":"skill:pdf-merger/SKILL.md","name":"pdf-merger",
             "description":"Combine several PDF files into one document","kind":"skill",
             "source":"pdf-merger/SKILL.md","score":0.0328,"dense":0.8787,"bm25":2.4452,"trust":"untrusted"},
             {"id":"skill:chart-builder/SKILL.md","name":"chart-builder", ...}]}
text        pdf-merger
            chart-builder
```

### When this helps

Claude Code already loads the `name` and `description` of every installed skill into context. With a few
skills there is nothing to gain. The server is meant for large catalogues that you do not want to install all
at once: keep them in one directory, point the server at it, and let the agent call `skill_search` to find the
two or three to read. Results are third-party text; the tool description tells the model to treat them as data.

## 4. Any MCP client: check the server yourself

`examples/mcp_client_check.py` spawns the server with the MCP Python SDK client and runs `initialize`,
`tools/list`, `tools/call skill_search` and `tools/call skill_reindex`:

```bash
python examples/mcp_client_check.py "$PWD/skills" "why is my pod stuck pending" -k 2
```

```json
{
  "server": "thaki-skills",
  "tools": [
    {"name": "skill_search",  "annotations": {"read_only_hint": true, "destructive_hint": false, "open_world_hint": false}},
    {"name": "skill_reindex", "annotations": {"read_only_hint": true, "destructive_hint": false, "open_world_hint": false}}
  ],
  "query": "why is my pod stuck pending",
  "hits": [
    {"name": "k8s-gpu",    "score": 0.0328, "trust": "untrusted"},
    {"name": "pdf-merger", "score": 0.0161, "trust": "untrusted"}
  ],
  "reindex": {"new": 0, "changed": 0, "removed": 0, "total": 3},
  "startup_to_tools_list_s": 1.04,
  "skill_search_call_s": 0.315
}
```

(The JSON above is reformatted to fit; values are unchanged. Timings are one run on one laptop, with the model
already cached, and include process start and model load: they are not a benchmark.)

## 5. MCP tools as the catalogue (Python)

To pick among MCP tools instead of skill files, feed `tools/list` entries to a `SkillIndex`:

```python
from thaki_memory import SkillIndex

index = SkillIndex("skillret-edge-22m")
index.add_mcp_tools(tools_list, server="github")   # dicts with name, description, inputSchema
index.search("open an issue in my repository", top_k=5, kind="mcp_tool")
```

This path is covered by the unit tests. The SkillRet models were trained on skill descriptions, and on a general
tool-retrieval subsample they did not beat BM25 (see the [technical note](technical-note.md)); measure on your
own tool list first.

## Not verified

- Clients other than Claude Code and the MCP Python SDK client (Cursor, Claude Desktop, etc.).
- `mcp` 1.x (the server code supports `FastMCP`, but it was not run).
- Windows and Linux desktops for the Claude Code flow (CI runs the stdio round trip on Linux with the
  model-free `hashing` embedder).
