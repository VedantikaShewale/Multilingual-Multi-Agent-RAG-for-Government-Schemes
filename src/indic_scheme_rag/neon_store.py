"""Read-only access to the teammate's Neon parents/chunks schema."""

from __future__ import annotations

import os
from typing import Any, Callable


PARENT_COLUMNS = (
    "parent_id", "scheme_id", "language", "section", "section_label", "scheme_name",
    "state", "level", "categories", "source_url", "chunk_ids", "n_chunks", "body", "text", "n_chars",
)
CHUNK_COLUMNS = (
    "chunk_id", "parent_id", "scheme_id", "language", "section", "section_label", "part", "n_parts",
    "scheme_name", "state", "level", "categories", "source_url", "body", "text", "n_chars",
)
REQUIRED_SCHEMA = {
    "parents": {"parent_id", "scheme_id", "language", "section", "section_label", "scheme_name", "source_url", "body", "text"},
    "chunks": {"chunk_id", "parent_id", "scheme_id", "language", "section", "section_label", "scheme_name", "source_url", "body", "text"},
}


class NeonStore:
    """Opens short-lived read-only connections and never creates or updates rows."""

    def __init__(
        self,
        database_url: str | None = None,
        connect_factory: Callable[..., Any] | None = None,
        connect_timeout: int = 10,
    ):
        self._database_url = database_url if database_url is not None else os.getenv("DATABASE_URL", "")
        self._connect_factory = connect_factory
        self._connect_timeout = connect_timeout

    def _connect(self) -> Any:
        if not self._database_url and self._connect_factory is None:
            raise RuntimeError("Neon is selected but DATABASE_URL is not configured in the local environment.")
        if self._connect_factory is not None:
            return self._connect_factory()
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError("Install the optional cloud requirements to use Neon (psycopg[binary]).") from exc
        try:
            return psycopg.connect(
                self._database_url,
                connect_timeout=self._connect_timeout,
                options="-c default_transaction_read_only=on",
                row_factory=dict_row,
            )
        except Exception:
            # Driver errors can contain connection details. Do not expose a DSN in UI or logs.
            raise RuntimeError("Neon connection failed; check DATABASE_URL and network access.") from None

    def _fetch(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        try:
            with self._connect() as connection:
                rows = connection.execute(sql, params).fetchall()
            return [dict(row) for row in rows]
        except RuntimeError:
            raise
        except Exception:
            raise RuntimeError("Neon read failed; verify the existing tables and their schema.") from None

    def validate_schema(self) -> dict[str, set[str]]:
        rows = self._fetch(
            "SELECT table_name, column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = ANY(%s)",
            (["parents", "chunks"],),
        )
        schema: dict[str, set[str]] = {"parents": set(), "chunks": set()}
        for row in rows:
            table = str(row["table_name"])
            if table in schema:
                schema[table].add(str(row["column_name"]))
        missing = {
            table: sorted(required - schema.get(table, set()))
            for table, required in REQUIRED_SCHEMA.items()
            if not required.issubset(schema.get(table, set()))
        }
        if missing:
            details = "; ".join(f"{table}: {', '.join(columns)}" for table, columns in missing.items())
            raise RuntimeError(f"Neon schema is incompatible with the reference project ({details}). No changes were made.")
        return schema

    def fetch_chunks(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        ids = list(dict.fromkeys(value for value in chunk_ids if value))
        if not ids:
            return []
        columns = ", ".join(CHUNK_COLUMNS)
        return self._fetch(f"SELECT {columns} FROM chunks WHERE chunk_id = ANY(%s)", (ids,))

    def fetch_parents(self, parent_ids: list[str]) -> list[dict[str, Any]]:
        ids = list(dict.fromkeys(value for value in parent_ids if value))
        if not ids:
            return []
        columns = ", ".join(PARENT_COLUMNS)
        return self._fetch(f"SELECT {columns} FROM parents WHERE parent_id = ANY(%s)", (ids,))

    def fetch_parents_by_scheme_section(
        self,
        scheme_ids: list[str],
        sections: list[str],
        language: str,
    ) -> list[dict[str, Any]]:
        schemes = list(dict.fromkeys(value for value in scheme_ids if value))
        section_ids = list(dict.fromkeys(value for value in sections if value))
        if not schemes or not section_ids:
            return []
        columns = ", ".join(PARENT_COLUMNS)
        return self._fetch(
            f"SELECT {columns} FROM parents WHERE language = %s AND scheme_id = ANY(%s) AND section = ANY(%s)",
            (language, schemes, section_ids),
        )

    def attach_parent_context(
        self,
        hits: list[dict[str, Any]],
        answer_language: str,
    ) -> list[dict[str, Any]]:
        if not hits:
            return []
        by_parent = {row["parent_id"]: row for row in self.fetch_parents([h.get("parent_id", "") for h in hits])}
        siblings = self.fetch_parents_by_scheme_section(
            [str(h.get("scheme_id") or "") for h in hits],
            [str(h.get("section") or "") for h in hits],
            answer_language,
        )
        by_sibling = {(row["scheme_id"], row["section"], row["language"]): row for row in siblings}
        enriched = []
        for source in hits:
            hit = dict(source)
            parent = by_parent.get(hit.get("parent_id"))
            sibling = by_sibling.get((hit.get("scheme_id"), hit.get("section"), answer_language))
            selected = sibling or parent
            if selected:
                selected_text = str(selected.get("body") or "")
                hit["answer_text"] = selected_text or hit.get("original_text", "")
                hit["answer_language"] = selected.get("language")
                hit["parent_context_available"] = parent is not None
                hit["language_support_missing"] = selected.get("language") != answer_language
                hit["parent_context"] = str(parent.get("body") or "") if parent else ""
                if selected_text:
                    hit["search_text"] = f"{hit.get('search_text', '')}\n{selected_text}".strip()
                # Use metadata from the language-matched parent for the displayed citation.
                for field in ("scheme_name", "section_label", "source_url", "state", "categories"):
                    if selected.get(field) is not None:
                        hit[field] = selected[field]
                hit["document_title"] = str(selected.get("scheme_name") or hit.get("document_title", ""))
                hit["section_heading"] = str(selected.get("section_label") or hit.get("section_heading", ""))
                hit["localized_text"] = {str(selected.get("language")): selected_text}
            else:
                hit["answer_text"] = hit.get("original_text", "")
                hit["answer_language"] = hit.get("language")
                hit["parent_context_available"] = False
                hit["language_support_missing"] = hit.get("language") != answer_language
                hit["parent_context"] = ""
            hit["source_reference_valid"] = bool(hit.get("source_url") and hit.get("scheme_id") and hit.get("parent_id"))
            enriched.append(hit)
        return enriched
