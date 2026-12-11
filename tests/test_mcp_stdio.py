"""Real stdio MCP round trips: spawn the server as a subprocess, talk to it with the MCP SDK client.

Model-free (hashing embedder), so these run offline. Skipped when the ``mcp`` extra is absent.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mcp") is None, reason="mcp SDK not installed (pip install '.[mcp]')"
)

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "SYSTEMROOT", "TMPDIR")}
    env["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")
    env.update(extra)
    return env


def _payload(res: Any) -> Any:
    """Tool result -> Python value, for mcp 1.x and 2.x result shapes."""
    assert not getattr(res, "is_error", getattr(res, "isError", False)), res
    structured = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    if structured is not None:
        return structured.get("result", structured)
    texts = [c.text for c in res.content if getattr(c, "type", "") == "text"]
    vals = [json.loads(t) for t in texts]
    return vals[0] if len(vals) == 1 else vals


async def _session(args: list[str], env: dict[str, str], body: Any) -> Any:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
        await s.initialize()
        return await body(s)


def test_memory_server_stdio_round_trip(tmp_path):
    env = _env(THAKI_MEMORY_PATH=str(tmp_path / "m.db"), THAKI_MEMORY_EMBEDDER="hashing")

    async def body(s: Any) -> dict[str, Any]:
        tools = {t.name: t for t in (await s.list_tools()).tools}
        added = _payload(await s.call_tool("memory_add", {"text": "the deploy runbook is in ops"}))
        hits = _payload(await s.call_tool("memory_search", {"query": "runbook", "k": 3}))
        gone = _payload(await s.call_tool("memory_forget", {"id": added["id"]}))
        after = _payload(await s.call_tool("memory_search", {"query": "runbook", "k": 3}))
        return {"tools": tools, "id": added["id"], "hits": hits, "gone": gone, "after": after}

    r = asyncio.run(_session(["-m", "thaki_memory.mcp_server"], env, body))
    assert set(r["tools"]) == {"memory_add", "memory_search", "memory_forget"}
    assert "untrusted source" in r["tools"]["memory_search"].description
    hits = r["hits"] if isinstance(r["hits"], list) else [r["hits"]]
    assert hits[0]["id"] == r["id"]
    assert r["gone"] == {"id": r["id"], "deleted": True}
    assert r["after"] in ([], None) or r["after"] == {"result": []}


def test_skill_server_stdio_round_trip(tmp_path):
    root = tmp_path / "skills"
    for name, desc in [
        ("k8s-gpu", "Debug Kubernetes GPU scheduling errors"),
        ("chart-builder", "Build charts from spreadsheet data"),
    ]:
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n")
    env = _env(THAKI_SKILLS_EMBEDDER="hashing")

    async def body(s: Any) -> dict[str, Any]:
        listed = (await s.list_tools()).tools
        first = _payload(await s.call_tool("skill_search", {"query": "kubernetes gpu", "k": 2}))
        (root / "pdf").mkdir()
        (root / "pdf" / "SKILL.md").write_text(
            "---\nname: pdf-merger\ndescription: Merge PDFs\n---\n"
        )
        stats = _payload(await s.call_tool("skill_reindex", {}))
        second = _payload(await s.call_tool("skill_search", {"query": "merge pdf files", "k": 1}))
        return {"tools": listed, "first": first, "stats": stats, "second": second}

    r = asyncio.run(_session(["-m", "thaki_memory.skills_cli", "serve", str(root)], env, body))
    tools = {t.name: t for t in r["tools"]}
    assert set(tools) == {"skill_search", "skill_reindex"}
    assert "UNTRUSTED" in tools["skill_search"].description
    # skill_reindex cannot be pointed elsewhere: it takes no arguments.
    schema = getattr(tools["skill_reindex"], "input_schema", None)
    if schema is None:
        schema = getattr(tools["skill_reindex"], "inputSchema", None)
    assert not (schema or {}).get("properties")
    for t in tools.values():
        ann = t.annotations
        if ann is not None:  # SDKs that support ToolAnnotations
            assert getattr(ann, "read_only_hint", getattr(ann, "readOnlyHint", None)) is True
            assert getattr(ann, "open_world_hint", getattr(ann, "openWorldHint", None)) is False
    first = r["first"] if isinstance(r["first"], list) else [r["first"]]
    assert first[0]["name"] == "k8s-gpu" and all(h["trust"] == "untrusted" for h in first)
    assert r["stats"]["new"] == 1 and r["stats"]["total"] == 3
    second = r["second"] if isinstance(r["second"], list) else [r["second"]]
    assert second[0]["name"] == "pdf-merger"
