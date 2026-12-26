"""Automated interview evaluation suite for the Company Policy RAG Chatbot.

Run with:
    python eval/test_rag.py
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path so `src.*` imports work cleanly.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chat import ask_policy_bot, get_groq_llm
from src.retriever import get_vector_store

TEST_CASES = [
    {
        "name": "WFH v2 active (no v1 leak)",
        "question": "How many days per week can employees work from home?",
        "must_include": ["3"],
        "must_exclude": ["WFH_Policy_v1.pdf"],
        "expect_refusal": False,
    },
    {
        "name": "WFH internet stipend",
        "question": "What is the home internet stipend?",
        "must_include": ["1,500"],
        "must_exclude": [],
        "expect_refusal": False,
    },
    {
        "name": "Probation rule (chunk overlap)",
        "question": "How many sick leaves are allowed during probation?",
        "must_include": ["1", "probation"],
        "must_exclude": [],
        "expect_refusal": False,
    },
    {
        "name": "Medical certificate rule (k test)",
        "question": "When is a medical certificate required for sick leave?",
        "must_include": [["2", "two"]],
        "must_exclude": [],
        "expect_refusal": False,
    },
    {
        "name": "Exact policy code (HR-POL-042)",
        "question": "What is policy HR-POL-042?",
        "must_include": ["leave"],
        "must_exclude": [],
        "expect_refusal": False,
    },
    {
        "name": "Expense INR table & deadline",
        "question": "What is the Tier-1 hotel cap and bill submission deadline?",
        "must_include": ["6,500", "7"],
        "must_exclude": [],
        "expect_refusal": False,
    },
    {
        "name": "Out-of-scope refusal (gym)",
        "question": "Does the company provide a free gym membership?",
        "must_include": [],
        "must_exclude": [],
        "expect_refusal": True,
    },
]


def evaluate_case(case: dict, result: dict) -> tuple[bool, str]:
    """Check whether one RAG response satisfies expected keywords and refusal rules."""
    answer_lower = result["answer"].lower()
    is_refusal = bool(result["is_refusal"])

    if is_refusal != case["expect_refusal"]:
        return False, f"Expected refusal={case['expect_refusal']}, got {is_refusal}"

    for term in case["must_include"]:
        options = term if isinstance(term, list) else [term]
        if not any(opt.lower() in answer_lower for opt in options):
            return False, f"Missing expected text: '{options[0]}'"

    for banned in case["must_exclude"]:
        if banned.lower() in answer_lower:
            return False, f"Found forbidden text: '{banned}'"

    return True, "OK"


def run_eval() -> None:
    """Run all 7 built-in interview test cases and print a Pass/Fail scorecard."""
    print("Loading vector store and Groq LLM for evaluation...")
    vector_store = get_vector_store()
    llm = get_groq_llm()

    passed_count = 0
    print("\n" + "=" * 70)
    print("COMPANY POLICY RAG — EVALUATION SCORECARD")
    print("=" * 70)

    for idx, case in enumerate(TEST_CASES, start=1):
        result = ask_policy_bot(
            question=case["question"],
            vector_store=vector_store,
            llm=llm,
            log_to_csv=False,
        )
        ok, reason = evaluate_case(case, result)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed_count += 1

        print(
            f"[{status}] {idx}. {case['name']} "
            f"({result['response_time']:.2f}s) -> {reason}"
        )
        if not ok:
            print(f"       Answer: {result['answer']}")

    total = len(TEST_CASES)
    print("=" * 70)
    print(f"FINAL SCORE: {passed_count}/{total} passed")
    print("=" * 70)

    if passed_count != total:
        sys.exit(1)


if __name__ == "__main__":
    run_eval()
