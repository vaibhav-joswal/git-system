"""Build + validate ``golden.jsonl``.

Run: ``python -m evals.build_golden``

A golden row is a question plus a **gold passage** = ``(document, section)``. Section is
the unit a human would cite ("Pod lifecycle > Pod phase") and it is 1-4 chunks, which is
what makes recall@k a sharp measurement rather than a doc-level formality.

Validation per row:
  * the gold document must exist in the corpus;
  * an evidence group (2-3 rare tokens written from the real text) must appear inside one
    section of that document — that is how the section is located and verified;
  * the located section, the question and the reference answer are printed for review;
  * ``leak_ratio`` reports how much of an evidence group appears in the question verbatim,
    so obvious self-answering questions can be spotted.

Exit code is non-zero if any row fails, so CI cannot ship a broken benchmark.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.rag.corpus import chunk_documents, load_documents  # noqa: E402
from evals.evidence import is_relevant, normalize, question_leaks  # noqa: E402
from evals.golden_source import ROWS  # noqa: E402


def main() -> int:
    settings = get_settings()
    docs = load_documents(settings.corpus_dir)
    chunks = chunk_documents(
        docs,
        strategy=settings.chunk_strategy,
        max_chars=settings.chunk_chars,
        overlap=settings.chunk_overlap,
    )
    by_doc: dict[str, list] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.rel_path, []).append(chunk)
    print(f"corpus: {len(docs)} documents, {len(chunks)} chunks ({settings.chunk_strategy}, {settings.chunk_chars} chars)")

    rows: list[dict] = []
    problems: list[tuple[str, str]] = []

    for rid, question, category, difficulty, path, groups, reference, answerable in ROWS:
        if not answerable:
            rows.append(
                {
                    "id": rid,
                    "question": question,
                    "category": category,
                    "difficulty": difficulty,
                    "gold_path": None,
                    "gold_section": None,
                    "gold_chunks": 0,
                    "gold_chunk_ids": [],
                    "evidence": [],
                    "reference_answer": reference,
                    "answerable": False,
                    "leak_ratio": 0.0,
                }
            )
            continue

        if path not in by_doc:
            problems.append((rid, f"gold document not found: {path}"))
            continue

        section_text: dict[str, str] = {}
        section_chunks: dict[str, list] = {}
        for chunk in by_doc[path]:
            section_chunks.setdefault(chunk.section, []).append(chunk)
            section_text[chunk.section] = section_text.get(chunk.section, "") + "\n" + chunk.text

        candidates = [section for section, text in section_text.items() if is_relevant(text, groups)]
        if not candidates:
            hits = [
                (token, sum(1 for text in section_text.values() if token.lower() in normalize(text)))
                for group in groups
                for token in group
            ]
            problems.append((rid, f"no section in {path} matches {groups}; token hits: {hits}"))
            continue

        question_terms = [w for w in question.lower().replace("?", " ").split() if len(w) > 3]

        def section_score(section: str) -> tuple:
            text = normalize(section_text[section])
            rare_hits = sum(1 for group in groups for token in group if token.lower() in text)
            question_hits = sum(1 for term in question_terms if term in section.lower())
            return (-(rare_hits * 3 + question_hits), len(section_chunks[section]))

        gold_section = sorted(candidates, key=section_score)[0]
        # every chunk whose section holds the evidence is a valid gold retrieval target
        gold_chunk_ids = sorted(
            chunk.chunk_id
            for section in candidates
            for chunk in section_chunks[section]
        )
        rows.append(
            {
                "id": rid,
                "question": question,
                "category": category,
                "difficulty": difficulty,
                "gold_path": path,
                "gold_section": gold_section,
                "gold_chunks": len(section_chunks[gold_section]),
                "gold_chunk_ids": gold_chunk_ids,
                "evidence": groups,
                "reference_answer": reference,
                "answerable": True,
                "leak_ratio": round(question_leaks(question, groups), 3),
            }
        )

    out = Path(__file__).resolve().parent / "golden.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    answerable = [r for r in rows if r["answerable"]]
    print(f"wrote {len(rows)} rows -> {out}")
    print(f"  answerable: {len(answerable)}   expected refusals: {len(rows) - len(answerable)}")
    print(f"  categories: {dict(Counter(r['category'] for r in rows))}")
    if answerable:
        sizes = sorted(r["gold_chunks"] for r in answerable)
        print(f"  gold passage size (chunks): min {sizes[0]} median {sizes[len(sizes)//2]} max {sizes[-1]}")
        print(f"  gold passages spanning > 4 chunks: {sum(1 for s in sizes if s > 4)}")

    print("\nreview table (id | section | question):")
    for row in answerable:
        print(f"  {row['id']:5s} {row['gold_section'][:58]:58s} | {row['question'][:62]}")

    if problems:
        print(f"\n{len(problems)} rows FAILED validation:")
        for rid, message in problems:
            print(f"  {rid}: {message}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
