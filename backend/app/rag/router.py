"""Model routing: spend the expensive model only on questions that need it.

The router is a transparent, explainable heuristic (no ML), which is what you want
in front of a cost lever: you must be able to explain every routing decision in a
review. Features:

* lexical complexity (length, rare-token density, conjunctions implying multi-hop)
* retrieval signal (top rerank score, score gap, retrieval entropy)
* structural markers ("compare", "why", "trade-off", "which is better for")

Outcome: ``tier`` in {cheap, strong} plus the reason strings that produced it, all of
which are surfaced in the UI and recorded in the eval run so the routing experiment is
reproducible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .embed import entropy

_MULTIHOP = re.compile(
    r"\b(compare|versus|vs\.?|difference between|trade-?offs?|both|and also|"
    r"which is better|pros and cons|interact|combine|together with)\b",
    re.I,
)
_CAUSAL = re.compile(r"\b(why|how does .* work|explain|reason|because|under what conditions)\b", re.I)
_MULTI_QUESTION = re.compile(r"\?.*\?", re.DOTALL)


@dataclass
class RouteDecision:
    tier: str
    model: str
    difficulty: float
    reasons: list[str] = field(default_factory=list)
    projected_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0

    @property
    def savings_pct(self) -> float:
        if self.baseline_cost_usd <= 0:
            return 0.0
        return round(100 * (1 - self.projected_cost_usd / self.baseline_cost_usd), 1)

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "model": self.model,
            "difficulty": round(self.difficulty, 3),
            "reasons": self.reasons,
            "projected_cost_usd": round(self.projected_cost_usd, 6),
            "baseline_cost_usd": round(self.baseline_cost_usd, 6),
            "savings_pct": self.savings_pct,
        }


def route(
    query: str,
    *,
    confidence: float,
    score_mass: np.ndarray | None,
    cheap_model: str,
    strong_model: str,
    prompt_tokens: int = 1200,
    completion_tokens: int = 320,
    threshold: float = 0.5,
) -> RouteDecision:
    from .llm import estimate_cost

    reasons: list[str] = []
    difficulty = 0.0

    words = len(query.split())
    if words > 22:
        difficulty += 0.22
        reasons.append(f"long query ({words} words)")
    if _MULTIHOP.search(query):
        difficulty += 0.3
        reasons.append("multi-hop phrasing")
    if _CAUSAL.search(query):
        difficulty += 0.22
        reasons.append("explanatory intent")
    if _MULTI_QUESTION.search(query):
        difficulty += 0.18
        reasons.append("multiple questions in one turn")

    if confidence < 0.6:
        difficulty += 0.28
        reasons.append(f"weak evidence (confidence {confidence:.2f})")
    elif confidence > 0.85:
        difficulty -= 0.12
        reasons.append(f"strong evidence (confidence {confidence:.2f})")

    if score_mass is not None and score_mass.size > 1:
        ent = entropy(score_mass / (score_mass.sum() + 1e-9))
        if ent > 0.75:
            difficulty += 0.12
            reasons.append(f"flat retrieval distribution (entropy {ent:.2f})")

    difficulty = float(max(0.0, min(1.0, difficulty)))
    tier = "strong" if difficulty >= threshold else "cheap"
    model = strong_model if tier == "strong" else cheap_model
    projected = estimate_cost(model, prompt_tokens, completion_tokens)
    baseline = estimate_cost(strong_model, prompt_tokens, completion_tokens)
    return RouteDecision(
        tier=tier,
        model=model,
        difficulty=difficulty,
        reasons=reasons or ["default path: short, well-supported question"],
        projected_cost_usd=projected,
        baseline_cost_usd=baseline,
    )
