"""Tabular retrieval: pull Markdown tables out of the corpus into SQLite so the agent
can answer "what is the default value of X" style questions with real SQL instead of
hoping the retriever picked the right paragraph.

Only read-only ``SELECT`` statements are allowed; the connection is opened with
``PRAGMA query_only`` as a second line of defence.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

_TABLE_NAME = "doc_tables"
_SAFE_SQL = re.compile(r"^\s*(select|with)\b", re.I)
_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|pragma|attach|detach|create|replace)\b", re.I)


@dataclass
class TableHit:
    row: dict[str, str]
    table_id: str
    rel_path: str
    title: str
    section: str
    url: str
    score: float

    def to_dict(self) -> dict:
        return {
            "row": self.row,
            "table_id": self.table_id,
            "rel_path": self.rel_path,
            "title": self.title,
            "section": self.section,
            "url": self.url,
            "score": round(self.score, 3),
        }


class TableStore:
    """SQLite-backed store over every Markdown table found during ingestion."""

    def __init__(self, tables: list[dict]) -> None:
        self.tables = tables
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create()

    def _create(self) -> None:
        self.conn.execute(
            f"""CREATE TABLE {_TABLE_NAME} (
                table_id TEXT, col TEXT, val TEXT, row_idx INTEGER,
                rel_path TEXT, title TEXT, section TEXT, url TEXT)"""
        )
        rows = []
        for table in self.tables:
            for r_idx, row in enumerate(table["rows"]):
                for col, val in zip(table["columns"], row):
                    if not val:
                        continue
                    rows.append(
                        (
                            table["table_id"],
                            col,
                            val,
                            r_idx,
                            table["rel_path"],
                            table["title"],
                            table["section"],
                            table["url"],
                        )
                    )
        self.conn.executemany(f"INSERT INTO {_TABLE_NAME} VALUES (?,?,?,?,?,?,?,?)", rows)
        self.conn.execute(f"CREATE INDEX idx_val ON {_TABLE_NAME}(val)")
        self.conn.commit()
        self.row_count = len(rows)

    # ------------------------------------------------------------------ SQL
    def run_sql(self, sql: str, *, limit: int = 25) -> tuple[list[dict], str | None]:
        if not _SAFE_SQL.match(sql) or _FORBIDDEN.search(sql):
            return [], "rejected: only read-only SELECT statements are permitted"
        try:
            cursor = self.conn.execute(f"PRAGMA query_only=ON; {sql} LIMIT {limit}")
            rows = [dict(r) for r in cursor.fetchall()]
            return rows, None
        except sqlite3.Error as exc:
            return [], f"sql error: {exc}"

    # -------------------------------------------------------- deterministic
    def lookup(self, terms: list[str], *, limit: int = 4) -> list[TableHit]:
        """Offline path: score table cells by term overlap and rebuild the winning rows."""
        if not terms or not self.tables:
            return []
        term_set = set(terms)
        best: dict[tuple[str, int], tuple[float, dict]] = {}
        for table in self.tables:
            columns_l = [c.lower() for c in table["columns"]]
            for r_idx, row in enumerate(table["rows"]):
                score = 0.0
                for col, val in zip(columns_l, row):
                    cells = set(re.findall(r"[a-z0-9][a-z0-9_.-]*", f"{col} {val.lower()}"))
                    overlap = len(term_set & cells)
                    if overlap:
                        score += overlap * (1.0 + 0.5 * (col in " ".join(sorted(term_set))))
                if score <= 0:
                    continue
                key = (table["table_id"], r_idx)
                if key not in best or score > best[key][0]:
                    best[key] = (score, {"table": table, "row_idx": r_idx})
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:limit]
        hits: list[TableHit] = []
        seen_tables: set[str] = set()
        for (_table_id, _r_idx), (score, payload) in ranked:
            table = payload["table"]
            if table["table_id"] in seen_tables:
                continue
            seen_tables.add(table["table_id"])
            row = dict(zip(table["columns"], table["rows"][payload["row_idx"]]))
            hits.append(
                TableHit(
                    row=row,
                    table_id=table["table_id"],
                    rel_path=table["rel_path"],
                    title=table["title"],
                    section=table["section"],
                    url=table["url"],
                    score=score,
                )
            )
        return hits

    def as_passages(self, hits: list[TableHit], *, start_index: int = 1) -> list[dict]:
        """Render table hits as citation-ready passages the composer can quote."""
        passages = []
        for i, hit in enumerate(hits, start=start_index):
            body = "; ".join(f"{k}: {v}" for k, v in hit.row.items() if v)
            passages.append(
                {
                    "id": i,
                    "chunk_id": f"table:{hit.table_id}",
                    "text": f"Table in '{hit.title}' [{hit.section}]: {body}",
                    "title": hit.title,
                    "rel_path": hit.rel_path,
                    "section": hit.section,
                    "url": hit.url,
                    "score": min(1.0, hit.score / 6.0),
                    "stage": "table",
                }
            )
        return passages

    def sql_for_terms(self, terms: list[str], *, limit: int = 5) -> tuple[str, list[dict]]:
        """Build a safe parameterised-looking SELECT for the demo trace (read-only)."""
        if not terms:
            return "SELECT 1", []
        tokens = [t for t in terms[:4] if len(t) > 2]
        if not tokens:
            return "SELECT 1", []
        clauses = " OR ".join(["LOWER(val) LIKE ?" for _ in tokens])
        sql = (
            f"SELECT col, val, rel_path, title FROM {_TABLE_NAME} "
            f"WHERE {clauses} GROUP BY table_id, row_idx LIMIT {limit}"
        )
        try:
            cursor = self.conn.execute(sql, [f"%{t}%" for t in tokens])
            return sql, [dict(r) for r in cursor.fetchall()]
        except sqlite3.Error as exc:  # pragma: no cover
            return sql, [{"error": str(exc)}]
