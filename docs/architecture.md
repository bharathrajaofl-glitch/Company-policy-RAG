# Architecture Notes

This document explains the key design choices behind the Company Policy RAG Chatbot in simple English.

## 1. Why Split Ingestion and Querying Into Two Pipelines?

- **Ingestion (`src/ingest.py`)** runs only when we add or update a company policy PDF. It reads the PDF, splits it into chunks, turns those chunks into embeddings (number vectors), and saves them in ChromaDB.
- **Querying (`src/retriever.py` and `src/chat.py`)** runs every time an employee asks a question. It searches the already-saved chunks in ChromaDB and sends the best matches to the LLM.

**Why this matters:** Turning PDFs into embeddings takes time and costs API credits. If we re-embedded PDFs on every question, the chatbot would be slow and expensive. Keeping them separate makes chatting fast and cheap.

## 2. Why Store Chunk Metadata (`version`, `is_active`, etc.)?

Every chunk saved in ChromaDB will carry metadata:
- `policy_id`
- `file_name`
- `department`
- `version`
- `is_active`
- `page`

**Why this matters:** Companies update policies over time (for example, Leave Policy v1 vs. Leave Policy v2). If old chunks stay in the database without an `is_active` flag or `version` tag, the chatbot might mix old rules with new rules. Filtering by `is_active = True` ensures only current policies are used, and `file_name` + `page` lets us cite the exact source.

## 3. Why Debug Retrieval Before Tuning Prompts?

When a RAG chatbot gives a wrong answer, there are two possible reasons:
1. **Bad retrieval:** The database returned the wrong chunks (or missed the right chunk).
2. **Bad generation:** The database returned the right chunks, but the LLM misunderstood them.

Before changing the system prompt or LLM temperature, we will always run a **debug option** that prints:
- The retrieved text chunks
- Each chunk's metadata
- The similarity scores

If the right policy chunk isn't even in the retrieved results, changing the prompt won't fix it. Checking retrieval first saves hours of guesswork.
