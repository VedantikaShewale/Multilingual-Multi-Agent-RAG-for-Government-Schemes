"""CLI for the read-only multilingual scheme RAG application."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from indic_scheme_rag.rag_pipeline import RAGEngine

ROOT = Path(__file__).resolve().parent


def load_dotenv_if_present() -> None:
    path = ROOT / ".env"
    if path.is_file():
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=path, override=False)


def ask(question: str, language: str | None = None) -> None:
    load_dotenv_if_present()
    result = RAGEngine().ask(question, language_hint=language)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Read-only cross-lingual Indic scheme RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)
    query_parser = subparsers.add_parser("ask", help="ask about a scheme in English, Hindi, or Marathi")
    query_parser.add_argument("question")
    query_parser.add_argument("--language", choices=["en", "hi", "mr"])
    subparsers.add_parser("validate-real-data", help="check local multilingual JSONL integrity without cloud access")
    args = parser.parse_args()
    if args.command == "validate-real-data":
        from indic_scheme_rag.scheme_data import validate_reference_files

        print(json.dumps(validate_reference_files(), indent=2, ensure_ascii=False))
    elif args.command == "ask":
        ask(args.question, args.language)


if __name__ == "__main__":
    main()
