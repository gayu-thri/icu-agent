"""Chunk and embed clinical guidelines via LangChain.

Auto-detects the source format:
  - .pdf → PyPDFLoader (real Surviving Sepsis Campaign etc.)
  - .txt → TextLoader  (the educational placeholder shipped with this repo)

Drop a PDF named guideline.pdf next to guideline.txt and re-run; no code change.
"""
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_PATH = Path(__file__).parent.parent / "chroma_db"
GUIDELINE_DIR = Path(__file__).parent
COLLECTION = "guidelines"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _load_documents():
    pdf = GUIDELINE_DIR / "guideline.pdf"
    txt = GUIDELINE_DIR / "guideline.txt"
    if pdf.exists():
        print(f"Loading PDF: {pdf.name}")
        return PyPDFLoader(str(pdf)).load()
    print(f"Loading text: {txt.name}")
    return TextLoader(str(txt)).load()


def ingest() -> None:
    documents = _load_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=str(CHROMA_PATH),
    )
    print(f"Ingested {len(chunks)} chunks into ChromaDB at {CHROMA_PATH}")


if __name__ == "__main__":
    ingest()
