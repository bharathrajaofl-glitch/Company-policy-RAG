# Company Policy RAG Chatbot

A beginner-friendly, step-by-step **Retrieval-Augmented Generation (RAG)** chatbot built in Python so employees can ask questions (such as leave policy rules) and get accurate answers directly from official company policy PDFs.

## Problem Statement

Employees often have to search through long, multi-page HR and company policy PDFs to find simple answers (for example, how many sick leaves are allowed or how to apply for parental leave). Searching manually wastes time, and reading an outdated policy version can cause mistakes. This project solves that by building a chatbot that searches only the active company policy documents and answers in plain English with clear sources.

## What This Chatbot Does

- Reads company policy PDFs and breaks them into small, searchable text chunks.
- Saves each chunk with metadata (`policy_id`, `file_name`, `department`, `version`, `is_active`, `page`) so old policies do not leak into answers.
- Lets an employee ask a question (like *"How many annual leaves do I get?"*), finds the most relevant policy chunks, and generates an accurate answer grounded in those chunks.
- Includes a debug mode to inspect retrieved chunks, metadata, and scores before tuning prompts.

## Planned Architecture

The project uses **two separate pipelines** so PDFs are not re-processed every time someone asks a question:

```mermaid
flowchart LR
    subgraph Ingestion ["1. Ingestion Pipeline (src/ingest.py - Run when PDFs change)"]
        A[Policy PDFs] --> B[Split into Chunks]
        B --> C[Attach Metadata: version, is_active, page]
        C --> D[Create Embeddings]
        D --> E[(ChromaDB Vector Store)]
    end

    subgraph Query ["2. Query Pipeline (src/retriever.py + src/chat.py - Run on user questions)"]
        F[Employee Question] --> G[Filter: is_active = true]
        E --> G
        G --> H[Retrieve Top Chunks + Debug Scores]
        H --> I[LLM Generates Grounded Answer]
    end
```

## Planned Tech Stack

- **Language:** Python (function-based, simple and readable)
- **Orchestration:** LangChain 1.x (`langchain`, `langchain-text-splitters`, `langchain-chroma`) — *no `langchain-community`*
- **Vector Database:** ChromaDB (local persistence)
- **Configuration:** `.env` via `python-dotenv`
- **UI / Evaluation:** `ui/` and `eval/` (to be added in later steps)

## Daily Progress Table

| Day | Focus | Status | Notes |
| --- | --- | --- | --- |
| Day 1 | Project Setup & Documentation | Done | Created folder structure, `.gitignore`, `.env.example`, `README.md`, `docs/architecture.md`, and `docs/learning-log.md`. |

## Setup Instructions

> *Placeholder: Detailed virtual environment, package installation, and run commands will be added once we set up `requirements.txt` and Python modules.*
