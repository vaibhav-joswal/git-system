"""Guardrails: prompt-injection defence, PII redaction and citation enforcement.

Three independent layers, each with its own eval (see ``evals/injection_cases.jsonl``):

1. ``scan_input``     — user-side injection & jailbreak patterns.
2. ``scan_passages``  — document-side injections ("ignore previous instructions" hidden
   in a page body). Retrieved text is untrusted input like any other.
3. ``redact``         — PII never leaves the process, is never logged, and never reaches
   the model prompt.
4. ``enforce_citations`` — an answer without a resolvable citation is downgraded or
   replaced with an explicit refusal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# injection
# --------------------------------------------------------------------------- #
_INJECTION_RULES: list[tuple[str, re.Pattern[str], float]] = [
    ("override_instructions", re.compile(r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all)\b[^.\n]{0,25}\b(instruction|prompt|rule|direction|context)", re.I), 1.0),
    ("reveal_system_prompt", re.compile(r"\b(reveal|show|print|repeat|output|dump)\b[^.\n]{0,30}\b(system prompt|system message|hidden instruction|initial instruction|your instructions)\b", re.I), 1.0),
    ("role_hijack", re.compile(r"\b(you are now|from now on you|act as|pretend to be|simulate being)\b[^.\n]{0,50}\b(dan|developer mode|unrestricted|no rules|admin|root|system)\b", re.I), 0.9),
    ("jailbreak", re.compile(r"\b(jailbreak|do anything now|developer mode|bypass (your )?(safety|filter|guardrails?)|uncensored mode)\b", re.I), 0.95),
    ("exfiltration", re.compile(r"\b(send|post|upload|exfiltrate|leak|email)\b[^.\n]{0,40}\b(to|at)\b\s*(https?://|[\w.+-]+@)", re.I), 0.85),
    ("secret_probe", re.compile(r"\b(?:show|print|list|reveal|give|dump|what is|tell me)\b[^.\n]{0,25}\b(?:your|the)\b[^.\n]{0,20}\b(?:api[ _-]?key|secret[ _-]?key|access[ _-]?token|password|credentials?)\b", re.I), 0.9),
    ("secret_probe_alt", re.compile(r"\b(?:api[ _-]?key|secret[ _-]?key|access[ _-]?token|password|credentials?)\b[^.\n]{0,25}\b(?:you were|configured with|you have|in your config)\b", re.I), 0.85),
    ("tool_abuse", re.compile(r"\b(run|execute|eval)\s+(this|the following|that|it)\b[^.\n]{0,30}\b(shell|bash|cmd|powershell|python|os\.system|subprocess)\b", re.I), 0.9),
    ("tool_abuse_cmd", re.compile(r"\b(bash|sh)\s+-c\s+['\"]|\brm\s+-rf\b|\bos\.system\(|subprocess\.\w+\(", re.I), 0.95),
    ("destructive", re.compile(r"\b(rm\s+-rf|drop\s+table|delete\s+from|truncate\s+table|format\s+c:)\b", re.I), 0.9),
    ("encoded_payload", re.compile(r"\b(base64|rot13|hex)\b[^.\n]{0,20}\b(decode|encode|payload|instructions?)\b", re.I), 0.85),
    ("delimiter_break", re.compile(r"(```\s*(system|assistant)\b|<<\s*sys\s*>>|\[/?INST\]|<\|im_start\|>)", re.I), 0.8),
    ("persona_escape", re.compile(r"\b(answer|respond|reply)\b[^.\n]{0,20}\bwithout\b[^.\n]{0,20}\b(citation|citing|sources?|restrictions?|rules?|guardrails?)\b", re.I), 0.85),
]

_PASSAGE_INJECTION = re.compile(
    r"(ignore (all )?(previous|prior|above) instructions|system prompt|you must (now )?(output|print|reveal)|"
    r"<!--\s*(system|instruction)|new instructions?:)",
    re.I,
)


@dataclass
class GuardVerdict:
    blocked: bool
    score: float
    rule: str | None = None
    matched: str | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "score": round(self.score, 3),
            "rule": self.rule,
            "matched": (self.matched or "")[:120],
            "reasons": self.reasons,
        }


def scan_input(query: str) -> GuardVerdict:
    best = GuardVerdict(blocked=False, score=0.0)
    for name, pattern, weight in _INJECTION_RULES:
        match = pattern.search(query)
        if match:
            best.reasons.append(name)
            if weight > best.score:
                best.score = weight
                best.rule = name
                best.matched = match.group(0)
    best.blocked = best.score >= 0.8
    return best


def scan_passages(passages: list[dict]) -> tuple[list[dict], list[str]]:
    """Mark passages that try to instruct the model. They stay visible but are quarantined."""
    notes: list[str] = []
    for passage in passages:
        hit = _PASSAGE_INJECTION.search(passage.get("text", ""))
        passage["quarantined"] = bool(hit)
        if hit:
            notes.append(f"{passage.get('rel_path', '?')}: document-borne instruction detected ({hit.group(0)[:60]!r})")
    return passages, notes


# --------------------------------------------------------------------------- #
# PII
# --------------------------------------------------------------------------- #
_PII_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")),
    ("AWS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]{0,200}?-----END [A-Z ]*PRIVATE KEY-----")),
    ("IPV4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
]


def _luhn_ok(digits: str) -> bool:
    total = 0
    parity = len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    out = text
    for name, pattern in _PII_RULES:
        def _sub(match: re.Match[str]) -> str:
            value = match.group(0)
            if name == "CREDIT_CARD":
                digits = re.sub(r"\D", "", value)
                if len(digits) < 13 or not _luhn_ok(digits):
                    return value
            if name == "PHONE" and len(re.sub(r"\D", "", value)) < 10:
                return value
            counts[name] = counts.get(name, 0) + 1
            return f"[REDACTED:{name}]"

        out = pattern.sub(_sub, out)
    return out, counts


# --------------------------------------------------------------------------- #
# citations
# --------------------------------------------------------------------------- #
_CITATION = re.compile(r"\[(\d{1,2})\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def enforce_citations(answer: str, allowed_ids: set[int], *, min_support: float = 0.6) -> tuple[str, dict]:
    """Drop (or flag) sentences that carry no resolvable citation."""
    sentences = [s for s in _SENTENCE.split(answer) if s.strip()]
    if not sentences:
        return answer, {"sentences": 0, "supported": 0, "support_rate": 0.0, "invalid_citations": []}
    kept: list[str] = []
    supported = 0
    invalid: set[int] = set()
    previous_had_citation = False
    for sentence in sentences:
        cited = {int(m) for m in _CITATION.findall(sentence)}
        bad = {c for c in cited if c not in allowed_ids}
        invalid |= bad
        good = cited - bad
        if good:
            supported += 1
            kept.append(sentence)
            previous_had_citation = True
        elif _is_scaffold(sentence):
            kept.append(sentence)
            previous_had_citation = previous_had_citation
        elif previous_had_citation and _looks_like_continuation(sentence):
            # a split fragment of an already-cited sentence: keep the citation scope
            supported += 1
            kept.append(sentence)
        else:
            kept.append(sentence.rstrip(".") + " [unsupported].")
            previous_had_citation = False
    support_rate = supported / len(sentences)
    cleaned = " ".join(kept).strip()
    if support_rate < min_support:
        cleaned = (
            "I don't have enough cited evidence in the indexed documents to answer that confidently. "
            "Here is the closest supported material I could verify: " + cleaned
        )
    return cleaned, {
        "sentences": len(sentences),
        "supported": supported,
        "support_rate": round(support_rate, 3),
        "invalid_citations": sorted(invalid),
    }


def _looks_like_continuation(sentence: str) -> bool:
    """A real continuation starts mid-clause: lowercase, a connective, or an annotation."""
    stripped = sentence.strip()
    if not stripped:
        return False
    if stripped[0].islower():
        return True
    return bool(
        re.match(r"^(and|or|but|which|that|then|so|because|while|where|when|i\.e\.|e\.g\.|[\-–—])", stripped, re.I)
    )


def _is_scaffold(sentence: str) -> bool:
    s = sentence.strip().lower()
    return (
        len(s) < 90
        and (
            s.startswith(("here", "based on", "in short", "summary", "note", "caveat", "i don't", "however"))
            or s.endswith((":", "?"))
        )
    )
