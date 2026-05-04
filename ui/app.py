"""Gradio chat UI over the MCP-powered agent."""
import gradio as gr

from agent.main import run_agent_traced


async def respond(message: str, history: list) -> str:
    trace = await run_agent_traced(message)
    return trace.response


demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="ICU Clinical Assistant",
    description=(
        "Claude + MCP tool use over live vitals (DuckDB) + LangChain RAG "
        "over clinical guidelines (ChromaDB). Backend: Anthropic API or AWS Bedrock."
    ),
    examples=[
        "Any patients showing early signs of sepsis in the last 6 hours?",
        "Which patients have had a heart rate above 100 in the last hour?",
        "Summarize patient 14's vital trends over the last 4 hours.",
        "How does the database define sepsis vs SIRS?",
    ],
)


if __name__ == "__main__":
    demo.launch()
