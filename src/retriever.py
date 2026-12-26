"""Retrieval and debug pipeline for the Company Policy RAG Chatbot.

Searches the pre-built ChromaDB vector store on user questions without
re-embedding any PDFs.
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

try:
    from src.ingest import CHROMA_DIR, COLLECTION_NAME, get_embedding_model
except ImportError:
    from ingest import CHROMA_DIR, COLLECTION_NAME, get_embedding_model

QUERY_INSTRUCTION = (
    "Instruct: Given a company policy question, retrieve relevant policy passages\nQuery: "
)


def format_harrier_query(query: str) -> str:
    """Prefix a user question with Harrier's asymmetric retrieval instruction."""
    return f"{QUERY_INSTRUCTION}{query.strip()}"


def get_vector_store(
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """Load the persisted ChromaDB vector store using the same embedding model."""
    embeddings = get_embedding_model()
    return Chroma(
        persist_directory=str(persist_dir),
        collection_name=collection_name,
        embedding_function=embeddings,
    )


def build_metadata_filter(
    active_only: bool = True,
    department: str | None = None,
) -> dict | None:
    """Build a ChromaDB metadata filter for active status and optional department."""
    conditions: list[dict] = []
    if active_only:
        conditions.append({"is_active": True})
    if department and department != "All":
        conditions.append({"department": department})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def retrieve_chunks(
    query: str,
    vector_store: Chroma | None = None,
    k: int = 6,
    active_only: bool = True,
    department: str | None = None,
) -> list[tuple[Document, float]]:
    """Retrieve the top-k matching chunks and distance scores for a user query.

    When active_only=True, filters out archived policies (is_active=False)
    so old policy versions do not leak into answers.
    """
    store = vector_store or get_vector_store()
    metadata_filter = build_metadata_filter(active_only=active_only, department=department)

    return store.similarity_search_with_score(
        query=format_harrier_query(query),
        k=k,
        filter=metadata_filter,
    )


def print_debug_results(query: str, results: list[tuple[Document, float]]) -> None:
    """Print retrieved chunks, metadata, and distance scores for debugging."""
    print(f"\n{'=' * 70}")
    print(f"QUERY: {query}")
    print(f"RESULTS RETURNED: {len(results)}")
    print(f"{'=' * 70}")

    if not results:
        print("No matching chunks found.")
        return

    for idx, (doc, score) in enumerate(results, start=1):
        meta = doc.metadata
        preview = " ".join(doc.page_content.split())[:220]
        print(
            f"[{idx}] distance={score:.4f} | file={meta.get('file_name')} | "
            f"policy_id={meta.get('policy_id')} | v{meta.get('version')} | "
            f"is_active={meta.get('is_active')} | page={meta.get('page')}"
        )
        print(f"    text: {preview}...")


if __name__ == "__main__":
    vector_store = get_vector_store()
    test_queries = [
        "How many days per week can employees work from home?",
        "How many sick leaves are allowed during probation?",
        "What is policy HR-POL-042?",
        "Does the company provide a free gym membership?",
    ]

    for q in test_queries:
        matches = retrieve_chunks(q, vector_store=vector_store, k=4, active_only=True)
        print_debug_results(q, matches)
