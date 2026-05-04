# ICU Clinical Assistant

An agentic clinical assistant for ICU nurses: ask in natural language, get
answers grounded in live patient vitals + clinical guidelines.

```
"Any patients showing early signs of sepsis in the last 6 hours?"
  ↓
  search_guidelines("SIRS criteria") → relevant SSC excerpts
  query_vitals(SQL applying those criteria over a 6h window)
  ↓
"Patient 14 and Patient 17 show 3 of 4 SIRS criteria since 02:00.
 Recommend immediate assessment."
```

## Architecture

| Layer | Tech |
| --- | --- |
| Live structured data | DuckDB (single-file SQL) |
| Clinical knowledge | **LangChain** RAG (PyPDF loader, MultiQueryRetriever, LangSmith tracing) over ChromaDB + sentence-transformers (`all-MiniLM-L6-v2`) |
| Tools | **MCP server** (FastMCP, stdio transport) — consumable by Claude Desktop / Cursor / any MCP client |
| Reasoning | Claude Sonnet 4.6 — swappable between **Anthropic API** and **AWS Bedrock** |
| Eval harness | 13 held-out scenarios with a Claude Haiku judge → P / R / F1 |
| Interface | Gradio chat (or CLI), Docker-deployable |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add ANTHROPIC_API_KEY (or AWS creds for Bedrock)
```

## Run

```bash
# 1. Generate 12h of synthetic vitals (20 patients, 2 drift toward sepsis)
#    For real labeled data, see "Data sources and licensing" below.
python -m loaders.synthetic

# 2. Embed sepsis guideline → ChromaDB
#    (auto-detects guideline.pdf if present, falls back to guideline.txt)
python -m rag.ingest

# 3a. CLI
python -m agent.main "Any patients showing early signs of sepsis in the last 6 hours?"

# 3b. Web UI
python -m ui.app
```

## Use the MCP server from Claude Desktop / Cursor

The agent's tools are exposed as a real MCP server, so any MCP-compatible
client can use them directly. Add to your client's MCP config:

```json
{
  "mcpServers": {
    "icu-vitals": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/absolute/path/to/icu-agent"
    }
  }
}
```

Then in Claude Desktop you can ask "use the icu-vitals tools to find any patient
with rising temp and falling BP in the last 4 hours" — it will call into
`query_vitals` / `search_guidelines` over MCP.

## Swap to AWS Bedrock

```bash
export LLM_BACKEND=bedrock
export AWS_REGION=us-east-1
# AWS creds picked up from the standard chain (env / ~/.aws / IAM role)
python -m agent.main "..."
```

## Eval harness

```bash
python -m evals.run
```

Runs 13 held-out scenarios through the agent and scores with a Claude Haiku judge:

- **patient_set** — judge extracts flagged IDs → precision / recall / F1
- **patient_set_excludes** — flagged IDs must not include certain patients
- **yes_no** — judge classifies the response
- **guideline_check** — response must mention required terms
- **mentions** — response must mention specific patient IDs

Reports per-scenario pass/fail, tool calls, token usage (incl. cache read),
and aggregate P / R / F1. Full results saved to `evals/results.json`.

## Docker

```bash
docker build -t icu-agent .
docker run -p 7860:7860 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY icu-agent
```

Container pre-bakes the synthetic data + vector store at build time; deploys
cleanly to ECS Fargate, Cloud Run, or any container host.

## Project layout

```
icu-agent/
├── loaders/synthetic.py     synthetic vitals → DuckDB (no credentialing)
├── db/                      schema + thin DuckDB helpers
├── rag/                     LangChain RAG (ingest, retrieve)
├── tools/handlers.py        SQL guardrails + RAG dispatch
├── mcp_server/server.py     FastMCP server (stdio transport)
├── agent/main.py            MCP client + Anthropic/Bedrock tool-use loop
├── evals/                   scenarios + judge-based runner
├── ui/app.py                Gradio chat
├── Dockerfile
├── LICENSE                  MIT (see LICENSE for non-clinical-use notice)
└── README.md
```

## RAG details

The retrieval layer wraps Chroma with LangChain's
[`MultiQueryRetriever`](https://python.langchain.com/docs/how_to/MultiQueryRetriever/):
each clinical query is expanded by Claude Haiku into 3-5 paraphrases
("patients showing sepsis" → "SIRS criteria definitions", "qSOFA scoring",
"septic shock indicators", ...), each variant runs a similarity search, and
results are deduped. This measurably improves recall when the user's wording
doesn't match guideline phrasing. Disable with `MULTI_QUERY_RETRIEVAL=false`.

Set `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY` to get full traces
(query expansion, retrieved chunks, latencies) in LangSmith.

## Data sources and licensing

This repository contains **code only**. No clinical data is checked in. The
synthetic loader is the no-credentialing path; for real data, follow the
provider's data-use agreement and load it locally — `.gitignore` keeps it
out of version control.

| Source | License / Access | How to use it here |
| --- | --- | --- |
| Synthetic vitals (`loaders/synthetic.py`) | MIT (this repo) | `python -m loaders.synthetic` — no setup |
| `rag/guideline.txt` | MIT (this repo) — original educational paraphrase, NOT the official Surviving Sepsis Campaign text | Default RAG corpus |
| Surviving Sepsis Campaign (SSC) guidelines | © Society of Critical Care Medicine / European Society of Intensive Care Medicine | Download the PDF yourself, save as `rag/guideline.pdf`, re-run `python -m rag.ingest` — PyPDF loader picks it up. PDF is `.gitignore`d. |
| [PhysioNet 2019 Sepsis Challenge](https://physionet.org/content/challenge-2019/1.0.0/) (40K+ ICU stays, hourly vitals labeled with sepsis onset) | PhysioNet Credentialed Health Data License — requires PhysioNet account + CITI training | Loader path planned. Download to a local directory; do not commit. |
| [MIMIC-IV](https://physionet.org/content/mimiciv/) / [MIMIC-IV-Demo](https://physionet.org/content/mimic-iv-demo/) | PhysioNet Credentialed Health Data License (Demo subset is openly accessible but redistribution prohibited) | Loader path planned. Same: local-only. |

### Notes

- `rag/guideline.txt` is an educational paraphrase of widely-taught sepsis
  criteria, written for this project. It is **not** the official SSC guideline.
- The synthetic loader deterministically drifts patients 14 and 17 toward
  sepsis — this is the ground truth the eval harness checks against.

## License

MIT — see [LICENSE](LICENSE).

**Not for clinical use.** This is a research and educational artifact, not a
medical device. It must not be used to make clinical decisions about real
patients.
