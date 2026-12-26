"""Query and chat pipeline for the Company Policy RAG Chatbot.

Uses pre-built ChromaDB chunks from src/retriever.py and Groq LLM via .env.
"""

import argparse
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

try:
    from src.retriever import get_vector_store, print_debug_results, retrieve_chunks
except ImportError:
    from retriever import get_vector_store, print_debug_results, retrieve_chunks

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_DISTANCE = 0.80

SYSTEM_PROMPT = (
    "You are a helpful Company Policy Assistant. "
    "Answer the employee's question using ONLY the provided policy context. "
    "If the context does not contain the answer, say: "
    "'I could not find this information in the active company policy documents.' "
    "Always cite the file name and page number for every rule you state. "
    "Keep your answer clear, accurate, and in simple English."
)


def get_groq_llm(
    model_name: str = DEFAULT_MODEL,
    temperature: float = 0.0,
) -> ChatGroq:
    """Load GROQ_API_KEY from .env and return a configured ChatGroq client."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add GROQ_API_KEY=your_key to your .env file."
        )

    return ChatGroq(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
    )


def format_context(results: list[tuple[Document, float]]) -> str:
    """Combine retrieved chunks and their source metadata into one prompt string."""
    blocks: list[str] = []
    for idx, (doc, _score) in enumerate(results, start=1):
        meta = doc.metadata
        source_tag = (
            f"[Chunk {idx} | File: {meta.get('file_name')} | "
            f"Page: {meta.get('page')} | Version: {meta.get('version')}]"
        )
        blocks.append(f"{source_tag}\n{doc.page_content}")
    return "\n\n".join(blocks)


def answer_question(
    question: str,
    vector_store: Chroma | None = None,
    llm: ChatGroq | None = None,
    k: int = 4,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    debug: bool = False,
) -> str:
    """Retrieve active policy chunks and generate a grounded answer (or refuse)."""
    results = retrieve_chunks(
        query=question,
        vector_store=vector_store,
        k=k,
        active_only=True,
    )

    if debug:
        print_debug_results(question, results)

    # Refusal guard: block out-of-scope questions before calling the LLM.
    if not results or results[0][1] > max_distance:
        return "I could not find this information in the active company policy documents."

    chat_model = llm or get_groq_llm()
    context = format_context(results)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"Policy Context:\n{context}\n\nEmployee Question: {question}"
        ),
    ]
    response = chat_model.invoke(messages)
    return str(response.content)


def run_cli() -> None:
    """Run an interactive terminal chat (or single question via --question)."""
    parser = argparse.ArgumentParser(description="Company Policy RAG Chatbot")
    parser.add_argument("-q", "--question", type=str, help="Ask a single question")
    parser.add_argument("-k", type=int, default=4, help="Number of chunks to retrieve")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print retrieved chunks, metadata, and distance scores",
    )
    args = parser.parse_args()

    print("Loading ChromaDB vector store and Groq client...")
    vector_store = get_vector_store()
    llm = get_groq_llm()

    if args.question:
        reply = answer_question(
            args.question,
            vector_store=vector_store,
            llm=llm,
            k=args.k,
            debug=args.debug,
        )
        print(f"\nAnswer:\n{reply}")
        return

    print("Ready! Ask a company policy question (type 'exit' to quit).\n")
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        reply = answer_question(
            user_input,
            vector_store=vector_store,
            llm=llm,
            k=args.k,
            debug=args.debug,
        )
        print(f"\nBot:\n{reply}\n")


if __name__ == "__main__":
    run_cli()
