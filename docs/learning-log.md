# Learning Log

Use this file to write a short 3-line summary in your own words after each step. Explaining what you built helps you prepare for your AI engineering interview.

## Day 1 — Project Setup & Documentation

- - **What I built today:** I set up the `company-policy-rag` folder structure, Git repo,`, `.gitignore`, `.env.example`, `README.md`, and `docs/architecture.md`,learning-log.md (setup and docs only).
- **Why it matters in a real RAG app:** Clean setup keeps API keys out of GitHub and separates PDF ingestion from user chat so the app stays fast, safe, and easy to maintain.
- **One thing I learned / want to remember for interviews:** Run PDF ingestion once in a separate pipeline (`ingest.py`) when a file changes; the chat function should only embed the question and search the saved vector database.