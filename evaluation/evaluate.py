"""Evaluate real-corpus retrieval using a manually verified question set."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.metrics import binary_summary, citation_scores, recall_at_k, reciprocal_rank
from indic_scheme_rag.query_understanding import plan_query
from indic_scheme_rag.rag_pipeline import RAGEngine

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = ROOT / "evaluation" / "test_questions.json"
RESULTS_DIR = ROOT / "evaluation" / "evaluation_results"


def _mean(values: list[float]) -> float:
    return round(sum(values) / max(1, len(values)), 4)


def _language_cue_proxy(answer: str, language: str) -> bool:
    lower = answer.lower()
    hindi_cues = ("है", "हैं", "के लिए", "नहीं", "अधिकतम", "चाहिए", "आवेदक", "परिवार", "में", "प्रति", "कुल")
    marathi_cues = ("आहे", "आहेत", "साठी", "वगळ", "किमान", "जास्तीत", "असावे", "पेक्षा", "कुटुंब", "दरमहा", "प्रत्येक", "मिळते")
    hindi_score = sum(1 for cue in hindi_cues if cue in lower)
    marathi_score = sum(1 for cue in marathi_cues if cue in lower)
    script_present = any("\u0900" <= char <= "\u097f" for char in answer)
    return script_present and (hindi_score > marathi_score if language == "hi" else marathi_score > hindi_score)


def run_evaluation(
    questions_path: str | Path = DEFAULT_QUESTIONS,
    results_dir: str | Path = RESULTS_DIR,
) -> dict[str, Any]:
    questions_file = Path(questions_path)
    if not questions_file.is_file():
        raise FileNotFoundError(
            f"No manually verified real-corpus question set found at {questions_file}. "
            "Create evaluation/test_questions.json with source-section references before running evaluation."
        )
    questions = json.loads(questions_file.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError("The evaluation question set must be a non-empty JSON array.")
    required = {"question_id", "language", "question", "answerable", "relevant_sources"}
    for index, question in enumerate(questions):
        missing = required - question.keys()
        if missing:
            raise ValueError(f"Question {index + 1} is missing fields: {', '.join(sorted(missing))}")
        if question["language"] not in {"en", "hi", "mr"}:
            raise ValueError(f"Question {question['question_id']} has an unsupported language.")

    rag = RAGEngine()
    retrieval = rag.retriever
    retrieval_buckets: dict[str, dict[str, list[float]]] = {
        name: {"recall_at_5": [], "mrr": []}
        for name in ("dense_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_query_expansion")
    }
    answer_rows = []
    per_question = []

    for question in questions:
        language = question["language"]
        original = question["question"]
        plan = plan_query(original, language)
        modes = {
            "dense_only": retrieval.retrieve([original], mode="dense", top_k=5, language=language),
            "bm25_only": retrieval.retrieve([original], mode="bm25", top_k=5, language=language),
            "hybrid_rrf": retrieval.retrieve([original], mode="hybrid", top_k=5, language=language),
            "hybrid_rrf_query_expansion": retrieval.retrieve(
                plan["query_variants"], mode="hybrid_expansion", top_k=5, language=language
            ),
        }
        if question["answerable"]:
            for mode, ranked in modes.items():
                retrieval_buckets[mode]["recall_at_5"].append(recall_at_k(ranked, question, 5))
                retrieval_buckets[mode]["mrr"].append(reciprocal_rank(ranked, question))

        result = rag.ask(
            original,
            language_hint=language,
            top_k=5,
            use_llm=False,
            retrieval_mode="hybrid_expansion",
        )
        source_scores = citation_scores(result, question)
        verification = result.get("verification", {})
        source_valid = verification.get("source_refs_valid", False)
        support = verification.get("answer_support", {}).get("supported", False)
        answer_rows.append({
            "question_id": question["question_id"],
            "language": language,
            "answerable_expected": question["answerable"],
            "abstained": result["abstained"],
            "citation_precision": source_scores["citation_precision"],
            "citation_recall": source_scores["citation_recall"],
            "source_refs_valid": bool(source_valid),
            "faithfulness_proxy": bool(support) if not result["abstained"] else None,
            "language_proxy": (
                _language_cue_proxy(result["answer"], language)
                if language in {"hi", "mr"} and not result["abstained"] else None
            ),
            "verification_status": verification.get("status"),
            "answer_mode": result.get("answer_mode"),
            "citations": result.get("citations", []),
        })
        per_question.append({
            "question_id": question["question_id"],
            "language": language,
            "question": original,
            "answerable_expected": question["answerable"],
            "expected_sources": question["relevant_sources"],
            "retrieval": {
                mode: [
                    {
                        "document_id": hit["document_id"],
                        "section": hit["section_heading"],
                        "page": hit.get("page_number"),
                    }
                    for hit in ranked
                ]
                for mode, ranked in modes.items()
            },
            "actual_answer": result["answer"],
            "actual_citations": result.get("citations", []),
            "abstained": result["abstained"],
            "verification": result["verification"],
        })

    answerable = [row for row in answer_rows if row["answerable_expected"]]
    unanswerable = [row for row in answer_rows if not row["answerable_expected"]]
    decision_accuracy = [row["answerable_expected"] == (not row["abstained"]) for row in answer_rows]
    expected_abstained = [row["abstained"] for row in unanswerable]
    emitted_answer = [not row["abstained"] for row in answerable]
    citation_precisions = [row["citation_precision"] for row in answerable if not row["abstained"]]
    citation_recalls = [row["citation_recall"] for row in answerable if not row["abstained"]]
    faithfulness = [row["faithfulness_proxy"] for row in answerable if row["faithfulness_proxy"] is not None]
    localized = [row for row in answerable if row["language"] in {"hi", "mr"} and row["language_proxy"] is not None]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {"path": str(questions_file), "questions": len(questions), "answerable": len(answerable), "unanswerable": len(unanswerable)},
        "configuration": {
            "retrieval_top_k": 5,
            "embedding_backend": retrieval.index_metadata.get("backend"),
            "lexical_backend": "custom in-memory BM25 Okapi",
            "answer_generation": "extractive multilingual fallback; no external LLM call",
        },
        "retrieval_metrics": {
            mode: {metric: _mean(values) for metric, values in values_by_metric.items()}
            for mode, values_by_metric in retrieval_buckets.items()
        },
        "answer_quality_metrics": {
            "citation_support_precision_mean": _mean(citation_precisions),
            "citation_support_recall_mean": _mean(citation_recalls),
            "answer_faithfulness_lexical_proxy_rate": binary_summary([bool(value) for value in faithfulness]),
            "localized_answer_and_source_proxy_rate_hi_mr": binary_summary(
                [bool(row["language_proxy"]) and row["citation_recall"] > 0 for row in localized]
            ),
            "answerability_decision_accuracy": binary_summary(decision_accuracy),
            "appropriate_abstention_rate_on_unanswerable": binary_summary(expected_abstained),
            "answer_rate_on_answerable": binary_summary(emitted_answer),
            "answerable_abstention_count": sum(row["abstained"] for row in answerable),
            "unanswerable_false_answer_count": sum(not row["abstained"] for row in unanswerable),
        },
        "metric_caveats": [
            "Recall@5 and MRR measure retrieval of manually annotated scheme-section references, not answer quality.",
            "Citation precision/recall compare emitted citations with the manually verified source set.",
            "Faithfulness and language checks are heuristics, not semantic entailment or native-speaker review.",
            "The evaluation set must be manually verified against real source pages before reporting results.",
        ],
        "answer_rows": answer_rows,
        "per_question": per_question,
    }
    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "latest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    retrieval_lines = ["| Method | Recall@5 | MRR |", "|---|---:|---:|"]
    for mode, metrics in summary["retrieval_metrics"].items():
        retrieval_lines.append(f"| {mode} | {metrics['recall_at_5']:.4f} | {metrics['mrr']:.4f} |")
    answer_lines = ["| Metric | Result |", "|---|---:|"]
    for key, value in summary["answer_quality_metrics"].items():
        answer_lines.append(f"| {key} | {value} |")
    report = (
        "# Real-Corpus Evaluation Results\n\n"
        f"Generated at {summary['generated_at_utc']}. Set: {len(questions)} manually verified questions, "
        f"{len(answerable)} answerable and {len(unanswerable)} unanswerable.\n\n"
        "Retrieval metrics use answerable questions only.\n\n## Retrieval\n\n" + "\n".join(retrieval_lines)
        + "\n\n## Answer behavior\n\n" + "\n".join(answer_lines)
        + "\n\nHeuristic metrics do not constitute semantic or native-speaker review. See `latest.json` for per-question detail.\n"
    )
    (output_dir / "summary.md").write_text(report, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="Manually verified real-corpus question JSON")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    print(json.dumps(run_evaluation(args.questions, args.results_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
