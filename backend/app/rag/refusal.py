"""The refusal gate.

A grounded agent is only trustworthy if it knows when *not* to answer. A single retrieval
score is a poor signal: an off-topic question can score highly because the retriever matched
generic vocabulary ("install", "node", "cluster"), while a genuinely answerable question can
score low simply because the user phrased it in their own words.

The gate therefore looks at three properties of the *evidence*, and refuses when any of them
says the evidence cannot support a grounded answer:

1. ``confidence``  — fused retrieval confidence. A weak ranking cannot be rescued by one
   coincidental sentence match.
2. ``sentence_coverage`` — the share of the question's IDF mass covered by the single best
   sentence of the top passage. If no sentence covers the question, the extractive composer
   would have to stitch together text that never addresses it: that is a topical match, not
   an answer.
3. The gray band — when the best sentence covers only a little (``< gray_coverage``), the
   passage as a whole must still cover at least half the question, otherwise the sentence is
   a fragment that happens to share vocabulary.

Every threshold below was measured on the 141-question golden set (123 answerable, 18
designed to be unanswerable); see ``results/latest.json`` for the resulting
``refusal_accuracy`` and ``false_refusal_rate`` and the README for the failure analysis.
Nothing here is a hard-coded list of topics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .tokenize import STOPWORDS, tokenize

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_FLOOR_IDF = 4.5  # unseen terms carry maximum weight: they are maximally informative


def content_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS and len(token) > 2]


def _weight(idf, term: str) -> float:
    return max(idf(term), _FLOOR_IDF)


def weighted_coverage(question: str, text: str, idf) -> float:
    """Share of the question's IDF mass that appears in ``text`` (0..1)."""
    terms = content_tokens(question)
    if not terms:
        return 0.0
    haystack = set(tokenize(text))
    total = sum(_weight(idf, term) for term in terms)
    if not total:
        return 0.0
    return sum(_weight(idf, term) for term in terms if term in haystack) / total


def best_sentence_coverage(question: str, text: str, idf) -> float:
    best = 0.0
    for sentence in _SENTENCE_SPLIT.split(text):
        if len(sentence) < 40:
            continue
        best = max(best, weighted_coverage(question, sentence, idf))
    return best


@dataclass
class RefusalVerdict:
    refuse: bool
    confidence: float
    passage_coverage: float
    sentence_coverage: float
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "refuse": self.refuse,
            "confidence": round(self.confidence, 4),
            "passage_coverage": round(self.passage_coverage, 4),
            "sentence_coverage": round(self.sentence_coverage, 4),
            "reasons": self.reasons,
        }


def gate(
    question: str,
    passages: list[dict],
    confidence: float,
    *,
    idf,
    min_confidence: float,
    min_sentence_coverage: float,
    gray_sentence_coverage: float,
    min_passage_coverage: float,
) -> RefusalVerdict:
    if not passages:
        return RefusalVerdict(True, confidence, 0.0, 0.0, ["no passages retrieved"])

    top_text = passages[0].get("text", "")
    passage_cov = weighted_coverage(question, top_text, idf)
    sentence_cov = best_sentence_coverage(question, top_text, idf)

    reasons: list[str] = []
    if confidence < min_confidence:
        reasons.append(f"evidence confidence {confidence:.2f} < {min_confidence:.2f}")
    if sentence_cov < min_sentence_coverage:
        reasons.append(f"best sentence covers {sentence_cov:.0%} of the question")
    elif sentence_cov < gray_sentence_coverage and passage_cov < min_passage_coverage:
        reasons.append(
            f"best sentence covers {sentence_cov:.0%} and the passage {passage_cov:.0%} of the question"
        )

    return RefusalVerdict(bool(reasons), confidence, passage_cov, sentence_cov, reasons)
