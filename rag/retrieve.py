"""LangChain retrieval over the ingested guideline collection.

Default mode wraps the base Chroma retriever with MultiQueryRetriever: a small
LLM (Claude Haiku) expands each clinical query into 3-5 paraphrases, runs a
similarity search per variant, then dedupes. This measurably improves recall
on questions like "patients showing sepsis" where the user's wording rarely
matches guideline phrasing ("SIRS criteria", "qSOFA score").

Disable for cheaper retrieval:
    export MULTI_QUERY_RETRIEVAL=false

LangSmith tracing is on automatically when LANGCHAIN_API_KEY is set
(LANGCHAIN_TRACING_V2=true, LANGCHAIN_PROJECT=icu-agent in .env).
"""
import os
from pathlib import Path

from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION = "guidelines"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QUERY_EXPANDER_MODEL = "claude-haiku-4-5-20251001"

_store: Chroma | None = None
_retriever = None


def _multi_query_enabled() -> bool:
    return os.environ.get("MULTI_QUERY_RETRIEVAL", "true").lower() == "true"


def _get_store() -> Chroma:
    global _store
    if _store is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        _store = Chroma(
            collection_name=COLLECTION,
            persist_directory=str(CHROMA_PATH),
            embedding_function=embeddings,
        )
    return _store


def _get_retriever():
    global _retriever
    if _retriever is None:
        base = _get_store().as_retriever(search_kwargs={"k": 4})
        if _multi_query_enabled():
            llm = ChatAnthropic(model=QUERY_EXPANDER_MODEL, temperature=0)
            _retriever = MultiQueryRetriever.from_llm(retriever=base, llm=llm)
        else:
            _retriever = base
    return _retriever


def search(query: str, k: int = 3) -> list[str]:
    docs = _get_retriever().invoke(query)
    return [d.page_content for d in docs[:k]]
