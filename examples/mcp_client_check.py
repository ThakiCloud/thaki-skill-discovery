"""Check the skills MCP server end to end, the way an MCP client (e.g. Claude Code) talks to it.

    python examples/mcp_client_check.py ./skills "merge two pdf files"
    python examples/mcp_client_check.py ./skills "merge two pdf files" --command thaki-skills

Spawns ``thaki-skills serve <root>`` over stdio with the MCP Python SDK client, runs
``initialize`` -> ``tools/list`` -> ``tools/call skill_search`` -> ``tools/call skill_reindex``
and prints one JSON object (tool names, annotations, the top hits). Needs ``thaki-memory[mcp]``;
the server uses the default embedder (SKILLRET-Edge-22M) unless ``THAKI_SKILLS_EMBEDDER`` is set.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import time
from typing import Any


def _payload(res: Any) -> Any:
    if getattr(res, "is_error", getattr(res, "isError", False)):
        raise RuntimeError(f"tool call failed: {res}")
    structured = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    if structured is not None:
        return structured.get("result", structured)
    texts = [c.text for c in res.content if getattr(c, "type", "") == "text"]
    vals = [json.loads(t) for t in texts]
    return vals[0] if len(vals) == 1 else vals


def _annotations(tool: Any) -> dict[str, Any] | None:
    ann = getattr(tool, "annotations", None)
    if ann is None:
        return None
    dump = ann.model_dump(exclude_none=True) if hasattr(ann, "model_dump") else dict(ann)
    return {k: v for k, v in dump.items() if v is not None}


async def run(command: str, root: str, query: str, k: int) -> dict[str, Any]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    exe = shutil.which(command) or command
    params = StdioServerParameters(command=exe, args=["serve", root], env=dict(os.environ))
    t0 = time.perf_counter()
    async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
        init = await s.initialize()
        tools = (await s.list_tools()).tools
        t1 = time.perf_counter()
        hits = _payload(await s.call_tool("skill_search", {"query": query, "k": k}))
        t2 = time.perf_counter()
        reindex = _payload(await s.call_tool("skill_reindex", {}))
    hits = hits if isinstance(hits, list) else [hits]
    server_info = getattr(init, "server_info", None) or getattr(init, "serverInfo", None)
    return {
        "server": getattr(server_info, "name", None),
        "tools": [{"name": t.name, "annotations": _annotations(t)} for t in tools],
        "query": query,
        "hits": [
            {"name": h["name"], "score": round(h["score"], 4), "trust": h.get("trust")}
            for h in hits
        ],
        "reindex": reindex,
        "startup_to_tools_list_s": round(t1 - t0, 2),
        "skill_search_call_s": round(t2 - t1, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory of SKILL.md files")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--command", default="thaki-skills")
    a = ap.parse_args()
    print(json.dumps(asyncio.run(run(a.command, a.root, a.query, a.k)), indent=2))


if __name__ == "__main__":
    main()
