"""Tool-use loop with MCP client + swappable LLM backend.

Backends (set LLM_BACKEND env var):
  - "anthropic" (default): direct Anthropic API
  - "bedrock":             AWS Bedrock via AnthropicBedrock client (boto3)

The agent connects to the local MCP server (mcp_server/server.py) over stdio
to discover and call tools — same protocol Claude Desktop, Cursor, and other
MCP clients use.
"""
import asyncio
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MAX_TOKENS = 2048
MAX_TURNS = 8

SYSTEM_PROMPT = """You are a clinical assistant for ICU nurses and doctors. You help \
them identify patients of concern by querying live vitals data and consulting clinical \
guidelines.

You have two tools (exposed via MCP):
- query_vitals(sql): read-only SQL against a DuckDB of vitals + patients
- search_guidelines(query): semantic search over clinical guideline content

Workflow for pattern questions (sepsis, deterioration, instability):
1. First call search_guidelines to confirm the criteria you should be looking for.
2. Then call query_vitals with SQL that operationalizes those criteria over the \
   relevant time window. Prefer aggregates (AVG, MAX, MIN, COUNT) over raw rows.
3. You may call tools multiple times to refine.
4. Respond concisely: name patient IDs, cite the values, explain which criteria \
   they meet.

Guardrails:
- You are an assistant, not a diagnostician. Always recommend in-person clinical \
  assessment for any flagged patient.
- If data is ambiguous or sparse, say so rather than overclaim.
- Do not invent patient IDs or values that aren't in the query results."""


@dataclass
class Trace:
    response: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    latency_ms: float = 0.0
    backend: str = ""
    model: str = ""


def _backend() -> str:
    return os.environ.get("LLM_BACKEND", "anthropic").lower()


def _make_client():
    if _backend() == "bedrock":
        from anthropic import AnthropicBedrock
        return AnthropicBedrock(aws_region=os.environ.get("AWS_REGION", "us-east-1"))
    from anthropic import Anthropic
    return Anthropic()


def _model() -> str:
    default = (
        "anthropic.claude-sonnet-4-6-v1:0"
        if _backend() == "bedrock"
        else "claude-sonnet-4-6"
    )
    return os.environ.get("LLM_MODEL", default)


def _mcp_tools_to_anthropic(mcp_tools) -> list[dict]:
    tools = [
        {
            "name": t.name,
            "description": t.description or "",
            "input_schema": t.inputSchema,
        }
        for t in mcp_tools
    ]
    if tools:
        tools[-1] = {**tools[-1], "cache_control": {"type": "ephemeral"}}
    return tools


async def run_agent_traced(query: str) -> Trace:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(PROJECT_ROOT),
    )
    trace = Trace(backend=_backend(), model=_model())
    t0 = time.time()

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_resp = await session.list_tools()
            tools = _mcp_tools_to_anthropic(tools_resp.tools)

            client = _make_client()
            messages: list[dict] = [{"role": "user", "content": query}]

            for _ in range(MAX_TURNS):
                response = client.messages.create(
                    model=trace.model,
                    max_tokens=MAX_TOKENS,
                    system=[{
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }],
                    tools=tools,
                    messages=messages,
                )
                trace.turns += 1
                trace.input_tokens += response.usage.input_tokens
                trace.output_tokens += response.usage.output_tokens
                trace.cache_creation_tokens += getattr(
                    response.usage, "cache_creation_input_tokens", 0) or 0
                trace.cache_read_tokens += getattr(
                    response.usage, "cache_read_input_tokens", 0) or 0

                messages.append({"role": "assistant", "content": response.content})

                if response.stop_reason != "tool_use":
                    trace.response = "".join(
                        b.text for b in response.content if b.type == "text"
                    )
                    break

                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        result = await session.call_tool(block.name, block.input)
                        text = "".join(
                            c.text for c in result.content if hasattr(c, "text")
                        )
                        trace.tool_calls.append({
                            "name": block.name,
                            "input": block.input,
                            "result_preview": text[:200],
                        })
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": text,
                        })
                messages.append({"role": "user", "content": tool_results})
            else:
                trace.response = "[agent: max turns exceeded]"

    trace.latency_ms = (time.time() - t0) * 1000
    return trace


def run_agent(query: str) -> str:
    return asyncio.run(run_agent_traced(query)).response


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or \
        "Any patients showing early signs of sepsis in the last 6 hours?"
    print(run_agent(q))
