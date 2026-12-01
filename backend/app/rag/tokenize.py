"""Deterministic tokenizer used by BM25, the lexical reranker and the hashing encoder.

Written by hand (no NLTK/spaCy at runtime) so that:
  * indexing is reproducible across machines and CI,
  * the API boots in <1s on a free tier box,
  * every scoring decision is explainable in an interview.

Domain specifics that matter for technical docs: identifiers such as
``kube-apiserver``, ``readinessProbe``, ``/etc/kubernetes/manifests`` and
``v1.29`` are preserved instead of being shredded by whitespace splitting.
"""

from __future__ import annotations

import re
from functools import lru_cache

STOPWORDS = frozenset(
    """
a about above after again against all am an and any are aren't as at be because been before being below
between both but by can cannot could couldn't did didn't do does doesn't doing don't down during each few
for from further had hadn't has hasn't have haven't having he her here hers herself him himself his how
i if in into is isn't it it's its itself just me more most mustn't my myself no nor not of off on once
only or other ought our ours ourselves out over own same shan't she should shouldn't so some such than
that that's the their theirs them themselves then there these they this those through to too under until
up very was wasn't we were weren't what when where which while who whom why with won't would wouldn't you
your yours yourself yourselves also may might many much using use used one two get got make made like
""".split()
)

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-./:*+=]*")
_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)(?:\.(\d+))?$")


def _simple_stem(token: str) -> str:
    """Very small Porter-ish suffix stripper. Cheap, deterministic, good enough for BM25."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix, repl in (
        ("ational", "ate"),
        ("izations", "ize"),
        ("ization", "ize"),
        ("ations", "ate"),
        ("ation", "ate"),
        ("ements", "ement"),
        ("ies", "y"),
        ("sses", "ss"),
        ("ing", ""),
        ("edly", ""),
        ("ers", "er"),
        ("ed", ""),
        ("es", ""),
        ("s", ""),
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: len(token) - len(suffix)] + repl
    return token


def _expand(term: str) -> list[str]:
    """Expand compound identifiers so both ``kube-apiserver`` and ``apiserver`` match."""
    out = [term]
    if _CAMEL_BOUNDARY.search(term):
        out.extend(part for part in _CAMEL_BOUNDARY.sub(" ", term).lower().split() if len(part) > 1)
        out.append(_CAMEL_BOUNDARY.sub("", term).lower())
    if any(sep in term for sep in "-_/.:"):
        parts = [p for p in re.split(r"[-_/.:]+", term) if len(p) > 1]
        out.extend(parts)
        joined = "".join(parts)
        if joined != term:
            out.append(joined)
    return out


@lru_cache(maxsize=200_000)
def normalize_token(raw: str) -> str:
    return _simple_stem(raw.lower())


def tokenize(text: str, *, keep_stopwords: bool = False, expand: bool = True) -> list[str]:
    """Tokenize into normalised terms. Repeated terms are preserved (BM25 needs raw tf)."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        low = raw.lower().strip("._-/:")
        if not low:
            continue
        if not keep_stopwords and low in STOPWORDS:
            continue
        candidates = _expand(low) if expand else [low]
        seen: set[str] = set()
        for cand in candidates:
            if cand in STOPWORDS or len(cand) < 2:
                continue
            norm = normalize_token(cand)
            if norm in seen:
                continue
            seen.add(norm)
            tokens.append(norm)
    return tokens


def query_terms(text: str) -> list[str]:
    """Unique terms for query analysis (used for scoring heuristics and routing)."""
    seen: dict[str, None] = {}
    for tok in tokenize(text):
        seen.setdefault(tok, None)
    return list(seen)


def ngrams(tokens: list[str], n: int = 2) -> list[str]:
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def approx_tokens(text: str) -> int:
    """~4 chars/token heuristic; avoids shipping a BPE table for a cost estimate."""
    return max(1, round(len(text) / 4))
