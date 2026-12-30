"""Offline PDF ingestion pipeline for the Company Policy RAG Chatbot.

Run this script only when adding or updating company policy PDFs.
"""

import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

POLICIES_DIR = Path("data/sample_policies")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "company_policies"
EMBEDDING_MODEL_NAME = "microsoft/harrier-oss-v1-0.6b"

# Explicit metadata for each policy PDF so old versions cannot leak into answers.
POLICY_CATALOG = [
    {
        "file_name": "Leave_Policy_v1.pdf",
        "policy_id": "LEAVE",
        "department": "HR",
        "version": 1,
        "is_active": True,
    },
    {
        "file_name": "WFH_Policy_v1.pdf",
        "policy_id": "WFH",
        "department": "HR",
        "version": 1,
        "is_active": False,
    },
    {
        "file_name": "WFH_Policy_v2.pdf",
        "policy_id": "WFH",
        "department": "HR",
        "version": 2,
        "is_active": True,
    },
    {
        "file_name": "Travel_Expense_Policy_v1.pdf",
        "policy_id": "EXPENSE",
        "department": "Finance",
        "version": 1,
        "is_active": True,
    },
    {
        "file_name": "Payroll_Benefits_Policy_v1.pdf",
        "policy_id": "PAYROLL",
        "department": "Finance",
        "version": 1,
        "is_active": True,
    },
    {
        "file_name": "Notice_Exit_Policy_v1.pdf",
        "policy_id": "EXIT",
        "department": "HR",
        "version": 1,
        "is_active": True,
    },
]


def load_pdf_pages(pdf_path: Path, base_metadata: dict) -> list[Document]:
    """Read a PDF file page by page and attach policy metadata to each page."""
    reader = PdfReader(pdf_path)
    documents: list[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue

        page_metadata = {
            **base_metadata,
            "page": page_number,
        }
        documents.append(Document(page_content=text, metadata=page_metadata))

    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split page documents into overlapping text chunks while keeping metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> HuggingFaceEmbeddings:
    """Load the local HuggingFace embedding model on CPU in float32 for faster inference."""
    import torch

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu", "model_kwargs": {"dtype": torch.float32}},
        encode_kwargs={"normalize_embeddings": True},
    )


def store_in_chroma(
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings,
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """Reset the local ChromaDB collection and save all embedded chunks."""
    if persist_dir.exists():
        try:
            shutil.rmtree(persist_dir)
        except PermissionError:
            # Fallback when another process (like Streamlit) holds a file lock on Windows.
            existing = Chroma(
                persist_directory=str(persist_dir),
                collection_name=collection_name,
                embedding_function=embeddings,
            )
            existing.delete_collection()

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name=collection_name,
    )


def ingest_single_pdf(
    pdf_path: Path,
    policy_id: str,
    department: str,
    version: int,
    is_active: bool = True,
    embeddings: HuggingFaceEmbeddings | None = None,
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Ingest one uploaded PDF into the existing ChromaDB store and return chunk count."""
    base_metadata = {
        "file_name": pdf_path.name,
        "policy_id": policy_id.strip().upper(),
        "department": department.strip(),
        "version": int(version),
        "is_active": bool(is_active),
    }
    pages = load_pdf_pages(pdf_path, base_metadata)
    chunks = split_documents(pages)
    if not chunks:
        return 0

    embed_model = embeddings or get_embedding_model()
    vector_store = Chroma(
        persist_directory=str(persist_dir),
        collection_name=collection_name,
        embedding_function=embed_model,
    )
    vector_store.add_documents(chunks)
    return len(chunks)


def run_ingestion() -> None:
    """Load all policy PDFs, chunk them with metadata, and store them in ChromaDB."""
    load_dotenv()
    all_chunks: list[Document] = []

    for entry in POLICY_CATALOG:
        pdf_path = POLICIES_DIR / entry["file_name"]
        if not pdf_path.exists():
            print(f"Skipping missing file: {pdf_path}")
            continue

        pages = load_pdf_pages(pdf_path, entry)
        chunks = split_documents(pages)
        all_chunks.extend(chunks)
        print(
            f"Loaded {entry['file_name']} -> {len(pages)} pages, "
            f"{len(chunks)} chunks (is_active={entry['is_active']}, version={entry['version']})"
        )

    if not all_chunks:
        print("No chunks found to ingest.")
        return

    print(f"\nLoading embedding model '{EMBEDDING_MODEL_NAME}' and saving {len(all_chunks)} chunks to ChromaDB...")
    embeddings = get_embedding_model()
    store_in_chroma(all_chunks, embeddings)
    print(f"Ingestion complete! Stored {len(all_chunks)} chunks in '{CHROMA_DIR}/'.")


if __name__ == "__main__":
    run_ingestion()
