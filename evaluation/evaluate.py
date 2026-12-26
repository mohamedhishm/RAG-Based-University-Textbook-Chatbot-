#!/usr/bin/env python3
"""Run the evaluation questions against an indexed PDF chapter.

Usage (from the project root, with the virtual environment active):
    python evaluation/evaluate.py
    python evaluation/evaluate.py --pdf data/sample_chapter.pdf

The script indexes the PDF, asks every question in
``evaluation/test_questions.json``, and writes ``evaluation/evaluation_results.csv``.

Automated columns are computed by this script:
    retrieval_hit        expected pages were among the retrieved pages
    keyword_coverage     share of expected keywords found in the answer
    answer_similarity    embedding cosine similarity to the expected answer
    groundedness         share of answer content words found in the retrieved text
    automated_result     PASS / FAIL / NOT_RUN from the rules below

Manual columns (``manual_result``, ``manual_assessment``, ``comments``) are
filled by a human reviewer after reading the answers. Existing manual values
are kept when the script is run again for the same question ids.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Allow both "python -m evaluation.evaluate" and "python evaluation/evaluate.py".
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import PROJECT_ROOT, Settings, get_settings  # noqa: E402
from rag.rag_pipeline import (  # noqa: E402
    STATUS_ANSWERED,
    STATUS_NOT_FOUND,
    STATUS_OUT_OF_SCOPE,
    RAGPipeline,
)
from utils.helpers import (  # noqa: E402
    compute_file_hash,
    normalize_for_match,
    tokenize_words,
)

DEFAULT_PDF = PROJECT_ROOT / "data" / "sample_chapter.pdf"
DEFAULT_QUESTIONS = PROJECT_ROOT / "evaluation" / "test_questions.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "evaluation_results.csv"

# Automated pass rules (documented in README.md and docs/project_report.md).
KEYWORD_COVERAGE_THRESHOLD = 0.60
GROUNDEDNESS_THRESHOLD = 0.55

COLUMNS = [
    "id",
    "category",
    "type",
    "question",
    "expected_behavior",
    "expected_answer",
    "expected_pages",
    "retrieved_pages",
    "top_similarity",
    "retrieval_hit",
    "actual_status",
    "actual_answer",
    "keyword_coverage",
    "answer_similarity",
    "groundedness",
    "automated_result",
    "automated_notes",
    "manual_result",
    "manual_assessment",
    "comments",
]
MANUAL_COLUMNS = ["manual_result", "manual_assessment", "comments"]

_STOPWORDS = {
    "about", "after", "again", "against", "also", "among", "another", "because",
    "been", "before", "being", "between", "both", "cannot", "could", "does",
    "doing", "down", "during", "each", "from", "further", "have", "having",
    "here", "into", "itself", "just", "like", "made", "make", "many", "more",
    "most", "much", "must", "only", "other", "over", "same", "should", "some",
    "such", "than", "that", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "under", "until", "very", "were", "what",
    "when", "where", "which", "while", "will", "with", "would", "your",
}


def _stem(word: str) -> str:
    """Very light suffix stripping so 'models' matches 'model' in overlap checks."""
    for suffix in ("ization", "ation", "ing", "edly", "ed", "ies", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            return base + "y" if suffix == "ies" else base
    return word


def _content_stems(text: str) -> list[str]:
    words = tokenize_words(text)
    return [_stem(word) for word in words if len(word) > 3 and word not in _STOPWORDS]


def keyword_coverage(answer: str, keywords: list[str]) -> float | None:
    """Fraction of expected keywords (or keyword stems) present in the answer."""
    if not keywords:
        return None
    normalized_answer = normalize_for_match(answer)
    hits = [kw for kw in keywords if normalize_for_match(kw) in normalized_answer]
    return len(hits) / len(keywords)


def groundedness_score(answer: str, context_text: str) -> float | None:
    """Share of answer content words that appear in the retrieved context."""
    answer_stems = _content_stems(answer)
    if not answer_stems:
        return None
    context_stems = {_stem(word) for word in tokenize_words(context_text)}
    present = sum(1 for stem in answer_stems if stem in context_stems)
    return present / len(answer_stems)


def answer_similarity(settings: Settings, embedder: Any, actual: str, expected: str) -> float:
    """Cosine similarity between the embeddings of the actual and expected answers."""
    actual_vector = np.asarray(embedder.embed_query(actual), dtype=np.float32)
    expected_vector = np.asarray(embedder.embed_query(expected), dtype=np.float32)
    return float(np.dot(actual_vector, expected_vector))


def automated_verdict(
    question_type: str,
    status: str,
    retrieval_hit: bool | None,
    coverage: float | None,
    groundedness: float | None,
    llm_ready: bool,
) -> tuple[str, str]:
    """Apply the automated pass rules and return (result, notes)."""
    if not llm_ready:
        return "NOT_RUN", "LLM not configured; answer generation was skipped."
    if status == "error":
        return "FAIL", "Pipeline error during answer generation."

    reasons: list[str] = []
    if question_type == "answerable":
        if status != STATUS_ANSWERED:
            reasons.append(f"status is '{status}', expected 'answered'")
        if not retrieval_hit:
            reasons.append("expected page not in retrieved pages")
        if coverage is None or coverage < KEYWORD_COVERAGE_THRESHOLD:
            reasons.append(
                f"keyword coverage {coverage:.2f} < {KEYWORD_COVERAGE_THRESHOLD:.2f}"
                if coverage is not None
                else "keyword coverage not available"
            )
        if groundedness is None or groundedness < GROUNDEDNESS_THRESHOLD:
            reasons.append(
                f"groundedness {groundedness:.2f} < {GROUNDEDNESS_THRESHOLD:.2f}"
                if groundedness is not None
                else "groundedness not available"
            )
    elif question_type == "not_in_chapter":
        # Both refusal layers are correct here: the embedding gate may reject the
        # question, or the LLM may answer with the required "could not be found" sentence.
        if status not in {STATUS_NOT_FOUND, STATUS_OUT_OF_SCOPE}:
            reasons.append(
                f"status is '{status}', expected 'not_found' (LLM refusal) or 'out_of_scope' (gate refusal)"
            )
    elif question_type == "unrelated":
        if status != STATUS_OUT_OF_SCOPE:
            reasons.append(f"status is '{status}', expected 'out_of_scope'")
    else:
        reasons.append(f"unknown question type '{question_type}'")

    if reasons:
        return "FAIL", "; ".join(reasons)
    if question_type == "not_in_chapter" and status == STATUS_OUT_OF_SCOPE:
        return "PASS", "Question refused by the relevance gate (below similarity threshold); no LLM call."
    return "PASS", "All automated criteria met."


def load_previous_manual(output_path: Path) -> dict[str, dict[str, str]]:
    """Read manual review columns from an earlier results file, if it exists."""
    if not output_path.exists():
        return {}
    try:
        with output_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            return {
                row["id"]: {column: row.get(column, "") for column in MANUAL_COLUMNS}
                for row in reader
                if row.get("id")
            }
    except Exception:
        return {}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _fmt(value: float | None, digits: int = 3) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def run_evaluation(pdf_path: Path, questions_path: Path, output_path: Path) -> int:
    """Index the PDF, answer every test question, and write the results CSV."""
    settings = get_settings()
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not pdf_path.exists():
        print(f"ERROR: PDF file not found: {pdf_path}")
        return 1

    file_bytes = pdf_path.read_bytes()
    pipeline = RAGPipeline(settings)
    llm_ready = pipeline.llm.is_configured()

    print(f"Embedding model : {settings.embedding_model_name}")
    print(f"Chunking        : size={settings.chunk_size}, overlap={settings.chunk_overlap}")
    print(f"Retrieval       : top_k={settings.top_k}, gate={settings.min_relevance_score}")
    print(f"LLM             : {settings.llm_display_name} (configured: {llm_ready})")
    if not llm_ready:
        print("WARNING: The LLM is not configured. Answer generation will be marked NOT_RUN.")

    started = time.perf_counter()
    index_result = pipeline.index_pdf(file_bytes, pdf_path.name, doc_hash=compute_file_hash(file_bytes))
    index_seconds = time.perf_counter() - started
    document = index_result.document
    print(
        f"Indexed         : {document.filename} | {document.page_count} pages | "
        f"{index_result.chunk_count} chunks | {index_seconds:.2f}s"
    )
    if document.pages_without_text:
        print(f"Note            : pages without selectable text: {document.pages_without_text}")

    previous_manual = load_previous_manual(output_path)
    rows: list[dict[str, str]] = []

    for item in questions:
        qid = str(item["id"])
        qtype = str(item["type"])
        expected_pages = [int(page) for page in item.get("expected_pages", [])]
        expected_keywords = list(item.get("expected_keywords", []))

        question_started = time.perf_counter()
        error_message = ""
        try:
            result = pipeline.answer_question(item["question"])
        except Exception as exc:  # keep the evaluation running for other questions
            error_message = str(exc)
            status = "error"
            answer_text = f"ERROR: {error_message}"
            retrieved_pages: list[int] = []
            top_score: float | None = None
            reference_texts: list[str] = []
        else:
            status = result.status
            answer_text = result.answer
            retrieved_pages = []
            for reference in result.references:
                if reference.page not in retrieved_pages:
                    retrieved_pages.append(reference.page)
            top_score = result.top_score
            reference_texts = [reference.excerpt for reference in result.references]
        question_seconds = time.perf_counter() - question_started

        retrieval_hit: bool | None = None
        coverage: float | None = None
        similarity: float | None = None
        groundedness: float | None = None

        if not error_message and qtype == "answerable":
            retrieval_hit = bool(set(expected_pages) & set(retrieved_pages))
            if status == STATUS_ANSWERED:
                coverage = keyword_coverage(answer_text, expected_keywords)
                similarity = answer_similarity(
                    settings, pipeline.embedding_model, answer_text, str(item["expected_answer"])
                )
                groundedness = groundedness_score(answer_text, "\n".join(reference_texts))

        if error_message:
            automated_result, notes = "FAIL", f"ERROR: {error_message}"
        else:
            automated_result, notes = automated_verdict(
                qtype, status, retrieval_hit, coverage, groundedness, llm_ready
            )

        manual = previous_manual.get(qid, {column: "" for column in MANUAL_COLUMNS})
        row = {
            "id": qid,
            "category": str(item.get("category", "")),
            "type": qtype,
            "question": str(item["question"]),
            "expected_behavior": str(item.get("expected_behavior", "")),
            "expected_answer": str(item.get("expected_answer", "")),
            "expected_pages": ", ".join(str(page) for page in expected_pages),
            "retrieved_pages": ", ".join(str(page) for page in retrieved_pages),
            "top_similarity": _fmt(top_score),
            "retrieval_hit": "" if retrieval_hit is None else ("yes" if retrieval_hit else "no"),
            "actual_status": status,
            "actual_answer": answer_text,
            "keyword_coverage": _fmt(coverage),
            "answer_similarity": _fmt(similarity),
            "groundedness": _fmt(groundedness),
            "automated_result": automated_result,
            "automated_notes": notes,
            "manual_result": manual.get("manual_result", ""),
            "manual_assessment": manual.get("manual_assessment", ""),
            "comments": manual.get("comments", ""),
        }
        rows.append(row)
        print(
            f"[{automated_result:<7}] {qid} {qtype:<15} status={status:<15} "
            f"top={row['top_similarity'] or '-':<6} pages={row['retrieved_pages'] or '-':<10} "
            f"kw={row['keyword_coverage'] or '-':<5} sim={row['answer_similarity'] or '-':<5} "
            f"ground={row['groundedness'] or '-':<5} ({question_seconds:.2f}s)"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # ------------------------------------------------------------------ summary
    answerable = [row for row in rows if row["type"] == "answerable"]
    unsupported = [row for row in rows if row["type"] in {"not_in_chapter", "unrelated"}]
    passed = sum(1 for row in rows if row["automated_result"] == "PASS")
    failed = sum(1 for row in rows if row["automated_result"] == "FAIL")
    not_run = sum(1 for row in rows if row["automated_result"] == "NOT_RUN")

    def numeric(selected: list[dict[str, str]], column: str) -> list[float]:
        return [float(row[column]) for row in selected if row[column] != ""]

    print("\nSummary")
    print(f"  Questions                 : {len(rows)}")
    print(f"  Automated PASS / FAIL / NOT_RUN : {passed} / {failed} / {not_run}")
    for category in sorted({row["category"] for row in rows}):
        group = [row for row in rows if row["category"] == category]
        group_pass = sum(1 for row in group if row["automated_result"] == "PASS")
        print(f"  Category {category:<28}: {group_pass}/{len(group)} automated PASS")
    print(f"  Retrieval hit rate (answerable)     : {sum(1 for r in answerable if r['retrieval_hit'] == 'yes')}/{len(answerable)}")
    for label, column in (
        ("Mean top similarity (answerable)", "top_similarity"),
        ("Mean keyword coverage", "keyword_coverage"),
        ("Mean answer similarity", "answer_similarity"),
        ("Mean groundedness", "groundedness"),
    ):
        value = _mean(numeric(answerable, column))
        print(f"  {label:<35} : {_fmt(value) if value is not None else 'n/a'}")
    gate_correct = sum(
        1
        for row in rows
        if row["type"] == "unrelated" and row["actual_status"] == STATUS_OUT_OF_SCOPE
    )
    print(f"  Unrelated questions rejected by gate : {gate_correct}/{sum(1 for r in rows if r['type'] == 'unrelated')}")
    refusal_correct = sum(
        1
        for row in rows
        if row["type"] == "not_in_chapter" and row["actual_status"] == STATUS_NOT_FOUND
    )
    print(f"  Not-in-chapter questions refused     : {refusal_correct}/{sum(1 for r in rows if r['type'] == 'not_in_chapter')}")
    print(f"  Unsupported questions total          : {len(unsupported)}")
    print(f"\nResults written to: {output_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the RAG chatbot on a PDF chapter.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="PDF chapter to index.")
    parser.add_argument(
        "--questions", type=Path, default=DEFAULT_QUESTIONS, help="JSON file with test questions."
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="CSV file for the results."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(run_evaluation(args.pdf, args.questions, args.output))
