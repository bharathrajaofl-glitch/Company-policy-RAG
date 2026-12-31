"""Thin Streamlit UI over the Company Policy RAG pipelines.

Run with:
    streamlit run ui/app.py
"""

import sys
import threading
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is on sys.path so `src.*` imports work cleanly.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chat import CHAT_LOGS_PATH, ask_policy_bot, get_groq_llm
from src.ingest import POLICIES_DIR, ingest_single_pdf
from src.retriever import get_vector_store

st.set_page_config(
    page_title="Company Policy RAG Chatbot",
    page_icon="📘",
    layout="wide",
)


@st.cache_resource
def load_vector_store():
    """Load the Harrier embedding model and ChromaDB once across reruns."""
    return get_vector_store()


@st.cache_resource
def load_llm():
    """Load the Groq LLM client once across reruns."""
    return get_groq_llm()


@st.cache_resource
def start_background_warmup() -> bool:
    """Warm up Harrier, ChromaDB, and Groq in a background thread at startup."""
    def _warm() -> None:
        try:
            load_vector_store()
            load_llm()
        except Exception:
            pass

    threading.Thread(target=_warm, daemon=True).start()
    return True


def init_session_state() -> None:
    """Initialize chat history in session state so messages survive reruns."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def render_sidebar() -> tuple[str, bool]:
    """Render Pipeline 1 (Ingestion) controls, filters, and Clear Chat button."""
    with st.sidebar:
        st.header("Policy Controls")
        department = st.selectbox("Department Filter", ["All", "HR", "Finance"])
        active_only = st.toggle("Active policies only (is_active=True)", value=True)

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.subheader("Upload & Ingest Policy (Pipeline 1)")
        with st.form("ingest_form", clear_on_submit=True):
            uploaded_file = st.file_uploader("Upload Policy PDF", type=["pdf"])
            policy_id = st.text_input("Policy ID", placeholder="e.g., LEAVE, WFH, BONUS")
            upload_dept = st.selectbox("Department", ["HR", "Finance", "IT", "General"])
            version = st.number_input("Version", min_value=1, value=1, step=1)
            submitted = st.form_submit_button("Ingest Policy", use_container_width=True)

        if submitted:
            if not uploaded_file or not policy_id.strip():
                st.warning("Please upload a PDF file and enter a Policy ID.")
            else:
                POLICIES_DIR.mkdir(parents=True, exist_ok=True)
                save_path = POLICIES_DIR / uploaded_file.name
                save_path.write_bytes(uploaded_file.getbuffer())
                with st.spinner(f"Loading model and ingesting {uploaded_file.name}..."):
                    vector_store = load_vector_store()
                    chunk_count = ingest_single_pdf(
                        pdf_path=save_path,
                        policy_id=policy_id,
                        department=upload_dept,
                        version=int(version),
                        is_active=True,
                        embeddings=vector_store._embedding_function,
                    )
                st.success(f"Ingested {chunk_count} chunks from {uploaded_file.name}!")

    return department, active_only


def render_sources_expander(sources: list[dict]) -> None:
    """Display retrieved chunks, metadata, and scores inside a collapsed expander."""
    with st.expander("Show Retrieved Sources (Debug)"):
        if not sources:
            st.write("No chunks retrieved.")
            return
        for idx, item in enumerate(sources, start=1):
            st.markdown(
                f"**[{idx}] `{item['file_name']}`** | "
                f"Page `{item['page']}` | `v{item['version']}` | "
                f"`is_active={item['is_active']}` | Distance: `{item['score']:.4f}`"
            )
            st.caption(item["preview"])


def format_status_caption(msg: dict) -> str:
    """Build a concise status line under each assistant reply."""
    status_text = (
        "Hit Refusal Rule (Out of Scope)"
        if msg.get("is_refusal")
        else "Answered from Active Policy"
    )
    cache_tag = " | Cached ($0 LLM)" if msg.get("cached") else ""
    return f"Response time: {msg.get('response_time', 0):.2f}s | {status_text}{cache_tag}"


def queue_user_prompt(prompt: str) -> None:
    """Append user message immediately and mark it pending for assistant reply."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.pending_prompt = prompt


def process_pending_prompt(department: str, active_only: bool) -> None:
    """Render searching spinner below the user's message and fetch the answer."""
    prompt = st.session_state.pending_prompt
    if not prompt:
        return

    with st.chat_message("assistant"):
        with st.spinner("Searching policies..."):
            try:
                vector_store = load_vector_store()
                llm = load_llm()
                result = ask_policy_bot(
                    question=prompt,
                    vector_store=vector_store,
                    llm=llm,
                    k=6,
                    active_only=active_only,
                    department=department,
                    log_to_csv=True,
                )
            except Exception as err:
                st.session_state.pending_prompt = None
                st.error(f"Could not generate a response right now: {err}")
                return

    sources = [
        {
            "file_name": doc.metadata.get("file_name"),
            "page": doc.metadata.get("page"),
            "version": doc.metadata.get("version"),
            "is_active": doc.metadata.get("is_active"),
            "score": float(score),
            "preview": " ".join(doc.page_content.split())[:220] + "...",
        }
        for doc, score in result["results"]
    ]
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "response_time": result["response_time"],
        "is_refusal": result["is_refusal"],
        "cached": result.get("cached", False),
        "sources": sources,
    })
    st.session_state.pending_prompt = None
    st.rerun()


def render_chat_tab(department: str, active_only: bool) -> None:
    """Render Pipeline 2 (Query) chat history, starter prompts, and live spinner."""
    if not st.session_state.messages:
        st.caption("Try a sample policy question or type your own below:")
        col1, col2, col3 = st.columns(3)
        samples = [
            "How many days can I work from home?",
            "How many sick leaves during probation?",
            "What is the Tier-1 hotel cap?",
        ]
        for col, sample in zip((col1, col2, col3), samples):
            if col.button(sample, use_container_width=True):
                queue_user_prompt(sample)
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                st.caption(format_status_caption(msg))
                render_sources_expander(msg.get("sources", []))

    process_pending_prompt(department, active_only)


def render_analytics_tab() -> None:
    """Render Policy Analytics from data/chat_logs.csv using pandas."""
    if not CHAT_LOGS_PATH.exists():
        st.info("No chat logs yet. Ask a few questions in the Policy Chat tab first!")
        return

    df = pd.read_csv(CHAT_LOGS_PATH)
    if df.empty:
        st.info("Chat log file is empty.")
        return

    total_queries = len(df)
    refusal_rate = (df["status"] == "Not Found").mean() * 100
    avg_time = df["response_time_sec"].mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Queries", total_queries)
    col2.metric("Not-Found / Refusal Rate", f"{refusal_rate:.1f}%")
    col3.metric("Average Response Time", f"{avg_time:.2f}s")

    st.divider()
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Most-Asked Policy Topics")
        st.bar_chart(df["topic"].value_counts())

    with chart_col2:
        st.subheader("Answered vs. Not Found")
        st.bar_chart(df["status"].value_counts())


def main() -> None:
    """Entrypoint for the Company Policy RAG Streamlit application."""
    st.title("Company Policy RAG Chatbot")
    init_session_state()

    department, active_only = render_sidebar()

    tab_chat, tab_analytics = st.tabs(["Policy Chat", "Policy Analytics"])
    with tab_chat:
        render_chat_tab(department, active_only)
    with tab_analytics:
        render_analytics_tab()

    # Keep chat input pinned at the bottom of the viewport outside st.tabs.
    prompt = st.chat_input("Ask a company policy question (English or Tamil)...")
    start_background_warmup()
    if prompt:
        queue_user_prompt(prompt)
        st.rerun()


if __name__ == "__main__":
    main()
