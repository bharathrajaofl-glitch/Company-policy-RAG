"""Query and chat pipeline for the Company Policy RAG Chatbot.

Uses pre-built ChromaDB chunks from src/retriever.py and Groq LLM via .env.
"""

import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from groq import RateLimitError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

try:
    from src.retriever import get_vector_store, print_debug_results, retrieve_chunks
except ImportError:
    from retriever import get_vector_store, print_debug_results, retrieve_chunks

DEFAULT_MODEL = "openai/gpt-oss-20b"
FALLBACK_MODELS = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]
DEFAULT_MAX_DISTANCE = 0.80
CHAT_LOGS_PATH = Path("data/chat_logs.csv")
RESPONSE_CACHE: dict[tuple[str, bool, str], dict] = {}

REFUSAL_TEXT = (
    "I could not find this information in the active company policy documents. "
    "Please reach out to HR or Finance directly—I can currently help with Leave, "
    "Work From Home (WFH), Travel & Expense, Payroll & Benefits, and Notice & Exit policies."
)

REWRITE_PROMPT = (
    "Rewrite the user's question into one short, clear English search query for "
    "searching company HR, Leave, WFH, Travel Expense, Payroll, and Exit policy documents. "
    "Fix typos and translate Tamil or Tanglish (Tamil written in English letters) accurately "
    "(e.g., 'varusham'/'varusathula' = 'per year / annual', 'evolo'/'evlo'/'ethana' = 'how many', "
    "'edukullam'/'eduthukulam' = 'can I take', 'naan'/'na' = 'I'). "
    "Keep exact policy codes (like HR-POL-042) and key nouns (like gym membership) intact. "
    "Return ONLY the rewritten English question, nothing else."
)

SYSTEM_PROMPT = (
    "You are a warm, helpful Company Policy Assistant. "
    "Answer the employee's question using ONLY the provided policy context—never guess or invent rules. "
    f"If the context does not contain the answer, reply with: '{REFUSAL_TEXT}'\n\n"
    "Language Rule:\n"
    "- Reply in the SAME language/style as the employee's question: "
    "English -> English, Tamil script -> Tamil, Tanglish (Tamil in English letters) -> natural, polite Tanglish.\n"
    "- Keep all numbers, policy codes (e.g., HR-POL-042), and file/page citations (e.g., `WFH_Policy_v2.pdf, Page 3`) exact.\n\n"
    "Format every policy answer clearly like a helpful colleague:\n"
    "1. Start with a direct, friendly 1-sentence answer.\n"
    "2. Add **Key Details**: if the question compares limits, tiers, leave types, or notice periods, "
    "present them in a clean Markdown table (with a Source column); otherwise use short bullet points, "
    "citing the file name and page number on each point.\n"
    "3. End with one brief, helpful follow-up line.\n"
    "- Do NOT open with filler like 'Sure thing!' or 'Certainly!'. Start directly with the answer.\n"
    "- Do NOT repeat the same facts in both a bullet list and a table; give a 1-2 sentence direct summary, then the table.\n"
    "- NEVER add empty or dash-only placeholder rows to a table just to cite an extra page (e.g., omit 'FAQ Confirmation | - | -').\n"
    "- Wrap every Source cell in inline backticks using the exact format: `Filename.pdf, Page X`.\n"
    "- Only offer actions this assistant can actually perform (e.g., 'Ask me a follow-up policy question' or "
    "'I can draft a short message to your manager/HR'). NEVER offer to book hotels, upload files, submit portal requests, or log leave directly.\n"
    "Keep the language simple, natural, and easy to scan."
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


def log_chat_event(
    question: str,
    topic: str,
    is_refusal: bool,
    response_time: float,
    log_path: Path = CHAT_LOGS_PATH,
) -> None:
    """Append one query record to data/chat_logs.csv for Policy Analytics."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                ["timestamp", "question", "topic", "status", "response_time_sec"]
            )
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            question,
            topic,
            "Not Found" if is_refusal else "Answered",
            round(response_time, 3),
        ])


def invoke_with_fallback(messages: list, llm: ChatGroq | None = None) -> str:
    """Invoke Groq LLM and fall back to backup models on RateLimitError (429)."""
    if llm is not None:
        try:
            return str(llm.invoke(messages).content)
        except RateLimitError:
            pass

    last_error: Exception | None = None
    for model_name in FALLBACK_MODELS:
        try:
            client = get_groq_llm(model_name=model_name)
            return str(client.invoke(messages).content)
        except RateLimitError as err:
            last_error = err
            continue

    raise last_error or RuntimeError("All Groq models hit rate limits.")


TANGLISH_MARKERS = {
    "na", "naan", "oru", "varusham", "varusathula", "enaku", "athuku",
    "evolo", "evlo", "ethana", "eduthukulam", "edukullam", "kitta",
    "veanum", "venum", "epdi", "eapidi", "epadi", "ipo", "kuhh", "tajke",
}


def needs_rewrite(question: str) -> bool:
    """Return True only when a query contains non-ASCII text, Tanglish, or <4 words."""
    if not question.isascii():
        return True
    words = question.lower().split()
    if len(words) < 4:
        return True
    return any(word.strip("?.,!") in TANGLISH_MARKERS for word in words)


def rewrite_query(question: str, llm: ChatGroq) -> str:
    """Normalize typos, Tamil, or Tanglish into a clean English search query."""
    if not needs_rewrite(question):
        return question
    messages = [
        SystemMessage(content=REWRITE_PROMPT),
        HumanMessage(content=question),
    ]
    rewritten = invoke_with_fallback(messages, llm=llm).strip()
    return rewritten or question


def ask_policy_bot(
    question: str,
    vector_store: Chroma | None = None,
    llm: ChatGroq | None = None,
    k: int = 6,
    active_only: bool = True,
    department: str | None = None,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    debug: bool = False,
    log_to_csv: bool = True,
    use_cache: bool = True,
) -> dict:
    """Run query rewrite, retrieval, and Groq generation; return answer and metadata."""
    start = time.perf_counter()
    cache_key = (" ".join(question.lower().split()), bool(active_only), department or "All")
    if use_cache and not debug and cache_key in RESPONSE_CACHE:
        cached_item = dict(RESPONSE_CACHE[cache_key])
        elapsed = time.perf_counter() - start
        cached_item["response_time"] = elapsed
        cached_item["cached"] = True
        if log_to_csv:
            topic = "Out of Scope" if cached_item["is_refusal"] else "Cached"
            log_chat_event(question, topic, cached_item["is_refusal"], elapsed)
        return cached_item

    chat_model = llm or get_groq_llm()
    search_query = rewrite_query(question, chat_model)

    results = retrieve_chunks(
        query=search_query,
        vector_store=vector_store,
        k=k,
        active_only=active_only,
        department=department,
    )

    if debug:
        print(f"\nREWRITTEN SEARCH QUERY: {search_query}")
        print_debug_results(question, results)

    if not results or results[0][1] > max_distance:
        elapsed = time.perf_counter() - start
        if log_to_csv:
            log_chat_event(question, "Out of Scope", True, elapsed)
        payload = {
            "answer": REFUSAL_TEXT,
            "results": results,
            "response_time": elapsed,
            "is_refusal": True,
            "cached": False,
        }
        if use_cache:
            RESPONSE_CACHE[cache_key] = payload
        return payload

    question_block = (
        f"Employee Question: {question}\n(English meaning: {search_query})"
        if search_query != question
        else f"Employee Question: {question}"
    )
    context = format_context(results)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"Policy Context:\n{context}\n\n{question_block}"
        ),
    ]
    answer_text = invoke_with_fallback(messages, llm=chat_model)
    elapsed = time.perf_counter() - start

    is_refusal = "could not find this information" in answer_text.lower()
    top_topic = "Out of Scope" if is_refusal else str(results[0][0].metadata.get("policy_id", "GENERAL"))
    if log_to_csv:
        log_chat_event(question, top_topic, is_refusal, elapsed)

    payload = {
        "answer": answer_text,
        "results": results,
        "response_time": elapsed,
        "is_refusal": is_refusal,
        "cached": False,
    }
    if use_cache:
        RESPONSE_CACHE[cache_key] = payload
    return payload


def answer_question(
    question: str,
    vector_store: Chroma | None = None,
    llm: ChatGroq | None = None,
    k: int = 6,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    debug: bool = False,
) -> str:
    """Retrieve active policy chunks and generate a grounded answer (or refuse)."""
    result = ask_policy_bot(
        question=question,
        vector_store=vector_store,
        llm=llm,
        k=k,
        active_only=True,
        max_distance=max_distance,
        debug=debug,
        log_to_csv=False,
    )
    return result["answer"]


def run_cli() -> None:
    """Run an interactive terminal chat (or single question via --question)."""
    parser = argparse.ArgumentParser(description="Company Policy RAG Chatbot")
    parser.add_argument("-q", "--question", type=str, help="Ask a single question")
    parser.add_argument("-k", type=int, default=6, help="Number of chunks to retrieve")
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
