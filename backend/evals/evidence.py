"""Ground-truth matching and metric primitives (shared by the eval harness and the API)."""

from __future__ import annotations

import math
import re

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_.\-]*")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def group_match(text_norm: str, group: list[str]) -> bool:
    """A group matches when every token appears in the chunk text."""
    return all(token.lower() in text_norm for token in group)


def is_relevant(chunk_text: str, evidence: list[list[str]]) -> bool:
    if not evidence:
        return False
    text_norm = normalize(chunk_text)
    return any(group_match(text_norm, group) for group in evidence)


def first_relevant_rank(ranked_texts: list[str], evidence: list[list[str]]) -> int | None:
    for rank, text in enumerate(ranked_texts, start=1):
        if is_relevant(text, evidence):
            return rank
    return None


def recall_at_k(ranked_texts: list[str], evidence: list[list[str]], k: int) -> float:
    rank = first_relevant_rank(ranked_texts[:k], evidence)
    return 1.0 if rank else 0.0


def reciprocal_rank(ranked_texts: list[str], evidence: list[list[str]]) -> float:
    rank = first_relevant_rank(ranked_texts, evidence)
    return 1.0 / rank if rank else 0.0


def ndcg_at_k(ranked_texts: list[str], evidence: list[list[str]], k: int) -> float:
    """Binary-relevance nDCG@k (one relevant chunk is enough to answer)."""
    if not evidence:
        return 0.0
    dcg = 0.0
    seen = False
    for rank, text in enumerate(ranked_texts[:k], start=1):
        if is_relevant(text, evidence):
            dcg += 1.0 / math.log2(rank + 1)
            seen = True
    if not seen:
        return 0.0
    ideal = 1.0  # best possible: single relevant chunk at rank 1
    return dcg / ideal


def question_leaks(question: str, evidence: list[list[str]]) -> float:
    """Fraction of the rarest evidence group's tokens that appear verbatim in the question."""
    if not evidence:
        return 0.0
    q = normalize(question)
    worst = 0.0
    for group in evidence:
        present = sum(1 for token in group if token.lower() in q)
        worst = max(worst, present / len(group))
    return worst


def citation_support(answer: str, passages: dict[int, str]) -> dict:
    """Share of answer sentences whose citation actually contains the sentence's content words.

    This is a *lexical entailment proxy*, not an NLI model: a sentence is "supported" when
    the cited passage contains at least 60% of the sentence's content tokens. It is
    deterministic, cheap enough to run in CI, and honest about what it measures (see the
    limitations section of the README). With `LLM_PROVIDER=openai` the harness additionally
    runs an LLM-judge on the same sentences.
    """
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.split()) > 3]
    if not sentences:
        return {"sentences": 0, "supported": 0, "support_rate": 0.0}
    supported = 0
    for sentence in sentences:
        ids = [int(m) for m in re.findall(r"\[(\d{1,2})\]", sentence)]
        if not ids:
            continue
        target_tokens = set(_TOKEN.findall(normalize(sentence))) - _STOP
        if not target_tokens:
            continue
        corpus_text = normalize(" ".join(passages.get(i, "") for i in ids))
        present = sum(1 for token in target_tokens if token in corpus_text)
        if present / len(target_tokens) >= 0.6:
            supported += 1
    return {
        "sentences": len(sentences),
        "supported": supported,
        "support_rate": round(supported / len(sentences), 4),
    }


_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "be", "for", "on", "with", "as",
    "that", "this", "it", "by", "from", "at", "you", "your", "can", "will", "not", "if", "when",
    "which", "use", "used", "using", "must", "should", "there", "they", "them", "their", "has",
    "have", "was", "were", "into", "than", "then", "so", "also", "any", "all", "each", "one",
}


def reference_recall(answer: str, reference: str) -> float:
    """Share of the reference answer's content tokens that appear in the generated answer.

    More interpretable than F1 for "did the answer contain the key facts", because a correct
    answer is usually longer than the one-line reference.
    """
    a = set(_TOKEN.findall(normalize(answer))) - _STOP
    r = set(_TOKEN.findall(normalize(reference))) - _STOP
    if not r:
        return 0.0
    return round(len(a & r) / len(r), 4)


def answer_overlap(answer: str, reference: str) -> float:
    """Cheap answer-relevance proxy: content-token F1 against the reference answer."""
    a = set(_TOKEN.findall(normalize(answer))) - _STOP
    r = set(_TOKEN.findall(normalize(reference))) - _STOP
    if not a or not r:
        return 0.0
    inter = len(a & r)
    if inter == 0:
        return 0.0
    precision = inter / len(a)
    recall = inter / len(r)
    return round(2 * precision * recall / (precision + recall), 4)


def question_coverage(question: str, answer: str, idf_lookup=None) -> float:
    """IDF-weighted share of the question's content terms that the answer actually addresses.

    A cheap but surprisingly effective answerability verifier: an answer that never mentions
    "iops" or "gp3" is not answering a question about EBS IOPS, however confident retrieval was.
    """
    q_terms = set(_TOKEN.findall(normalize(question))) - _STOP
    a_terms = set(_TOKEN.findall(normalize(answer)))
    if not q_terms:
        return 1.0
    total = 0.0
    covered = 0.0
    for term in q_terms:
        weight = idf_lookup(term) if idf_lookup else 1.0
        total += weight
        if term in a_terms:
            covered += weight
    return round(covered / total, 4) if total else 1.0
