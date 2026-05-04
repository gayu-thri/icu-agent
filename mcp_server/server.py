"""MCP server exposing ICU vitals + clinical guidelines as tools.

Run standalone:
    python -m mcp_server.server

Or wire it into Claude Desktop / Cursor / any MCP client by adding to the
client's MCP server config:

    {
      "mcpServers": {
        "icu-vitals": {
          "command": "python",
          "args": ["-m", "mcp_server.server"],
          "cwd": "/absolute/path/to/icu-agent"
        }
      }
    }
"""
from mcp.server.fastmcp import FastMCP

from tools.handlers import handle_query_vitals, handle_search_guidelines

mcp = FastMCP("icu-vitals")


@mcp.tool()
def query_vitals(sql: str) -> str:
    """Run a read-only SQL query against the ICU vitals database (DuckDB).

    Schema:
      patients(patient_id INT, name TEXT, age INT, admission_reason TEXT)
      vitals(timestamp TIMESTAMP, patient_id INT, heart_rate INT, spo2 INT,
             bp_systolic INT, bp_diastolic INT, temperature DOUBLE,
             respiratory_rate INT)

    Notes:
    - Vitals are recorded every ~5 seconds for each of 20 patients.
    - Temperature is in Celsius.
    - Use NOW() and INTERVAL for relative time windows
      (e.g. WHERE timestamp >= NOW() - INTERVAL 6 HOUR).
    - Aggregate (AVG, MAX, MIN, COUNT) where possible — raw rows are noisy.
    - Only SELECT and WITH queries are permitted.
    """
    return handle_query_vitals(sql)


@mcp.tool()
def search_guidelines(query: str) -> str:
    """Semantic search over clinical guideline content.

    Use when you need clinical knowledge to interpret patient vitals:
    SIRS criteria, qSOFA, sepsis definitions, hour-1 bundle, etc.
    Returns the top-3 most relevant guideline passages.
    """
    return handle_search_guidelines(query)


if __name__ == "__main__":
    mcp.run()
