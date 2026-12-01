"""Feature probe for the refusal gate: which signals actually separate answerable
questions from off-topic ones on the current index?"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.rag.agent import DocPilotAgent  # noqa: E402
from app.rag.retrieve import Retriever  # noqa: E402
from app.rag.tokenize import STOPWORDS  # noqa: E402
from app.rag.tokenize import tokenize  # noqa: E402

settings = get_settings()
agent = DocPilotAgent(retriever=Retriever.build(settings), settings=settings)
_bm25 = agent.retriever.bm25


def idf(term: str) -> float:
    """Smoothed IDF; unseen terms get the maximum weight (they are maximally informative)."""
    value = _bm25.idf(term)
    return max(value, 4.5)


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2]


def weighted_coverage(question: str, text: str) -> float:
    q = content_tokens(question)
    if not q:
        return 0.0
    hay = set(tokenize(text))
    total = sum(idf(t) for t in q)
    seen = sum(idf(t) for t in q if t in hay)
    return seen / total if total else 0.0


def sentence_coverage(question: str, text: str) -> float:
    best = 0.0
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        if len(sentence) < 40:
            continue
        best = max(best, weighted_coverage(question, sentence))
    return best


rows = []
path = Path(__file__).with_name("golden.jsonl")
for line in path.read_text().splitlines():
    row = json.loads(line)
    answer = agent.answer(row["question"])
    passages = answer.passages
    best = passages[0]["text"] if passages else ""
    content = content_tokens(row["question"])
    rarest = sorted(content, key=idf, reverse=True)[:3]
    best_tokens = set(tokenize(best))
    title_tokens = set(tokenize(passages[0]["title"] + " " + passages[0].get("path", ""))) if passages else set()
    numeric_question = bool(re.search(r"\b(how many|how much|what percentage|what is the default|how long|how old|what port|which port)\b", row["question"], re.I))
    num_hit = 1.0
    if numeric_question:
        num_hit = 0.0
        for passage in passages:
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", passage["text"]):
                if not re.search(r"\d", sentence):
                    continue
                if weighted_coverage(row["question"], sentence) >= 0.45:
                    num_hit = 1.0
                    break
            if num_hit:
                break
    feats = {
        "num_q": float(numeric_question),
        "num_hit": num_hit,
        "rare3": sum(1 for t in rarest if t in best_tokens) / max(len(rarest), 1),
        "rare3_title": sum(1 for t in rarest if t in title_tokens) / max(len(rarest), 1),
        "cov_all": sum(1 for t in content if t in best_tokens) / max(len(content), 1),
        "conf": answer.confidence,
        "cov": weighted_coverage(row["question"], best),
        "sent": sentence_coverage(row["question"], best),
        "n_cov": sum(1 for p in passages if weighted_coverage(row["question"], p["text"]) >= 0.5),
        "doc_cov": max((weighted_coverage(row["question"], p["text"]) for p in passages), default=0.0),
        "refused": answer.refused,
    }
    rows.append({"id": row["id"], "answerable": row["answerable"], "q": row["question"], **feats})

out = Path("/tmp/refusal_features.json")
out.write_text(json.dumps(rows, indent=1))

for key in ("conf", "cov", "sent", "doc_cov"):
    answerable = sorted(r[key] for r in rows if r["answerable"])
    unanswerable = sorted(r[key] for r in rows if not r["answerable"])
    def quantile(values, q):
        return values[min(len(values) - 1, int(q * len(values)))] if values else 0.0
    print(
        f"{key:8s} answerable p10/p50/p90 = {quantile(answerable,0.1):.2f}/{quantile(answerable,0.5):.2f}/{quantile(answerable,0.9):.2f}"
        f"   unanswerable p10/p50/p90 = {quantile(unanswerable,0.1):.2f}/{quantile(unanswerable,0.5):.2f}/{quantile(unanswerable,0.9):.2f}"
    )

print("\ncurrent gate: refused", sum(1 for r in rows if r["refused"]), "of", len(rows))
print("unanswerable rows:")
for r in rows:
    if not r["answerable"]:
        print(f"  {r['id']} conf={r['conf']:.2f} cov={r['cov']:.2f} sent={r['sent']:.2f} {r['q'][:64]}")
