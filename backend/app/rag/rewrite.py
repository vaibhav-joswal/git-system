"""Query understanding: normalisation + domain-aware expansion.

Two cheap, high-leverage steps that run before retrieval:

1. **Canonicalisation** — users type "how do I make sure my pod gets enough CPU"
   and expect the "resource requests/limits" pages. We strip conversational
   scaffolding and keep the content words.
2. **Acronym expansion** — technical corpora are full of initialisms that BM25
   cannot match ("HPA" vs "HorizontalPodAutoscaler"). The expansion map is data,
   not magic, and it is measured in the eval suite (ablation: rewrite on/off).
"""

from __future__ import annotations

import re

from .tokenize import query_terms

# Acronym / alias -> canonical expansion. Kept small and domain-specific on purpose.
ALIASES: dict[str, str] = {
    "hpa": "horizontal pod autoscaler",
    "vpa": "vertical pod autoscaler",
    "pdb": "poddisruptionbudget pod disruption budget",
    "rbac": "role based access control rolebinding clusterrole",
    "pvc": "persistentvolumeclaim persistent volume claim",
    "pv": "persistentvolume persistent volume",
    "csi": "container storage interface",
    "cni": "container network interface",
    "cri": "container runtime interface",
    "qos": "quality of service qos class",
    "kubelet": "kubelet node agent",
    "kubeadm": "kubeadm bootstrap",
    "crd": "customresourcedefinition custom resource definition",
    "operator": "operator custom controller",
    "slo": "service level objective",
    "sla": "service level agreement",
    "ingress": "ingress ingresscontroller",
    "netpol": "networkpolicy network policy",
    "psp": "podsecuritypolicy pod security policy",
    "psa": "pod security admission",
    "ephemeral": "ephemeral container ephemeral storage",
    "oom": "out of memory oomkilled",
    "obs": "monitoring logging observability",
    "ttl": "ttl time to live",
    "cronjob": "cronjob scheduled job",
    "hpa/vpa": "autoscaling",
}

_SCAFFOLDING = re.compile(
    r"^(hey|hi|hello|please|can you|could you|would you|i want to know|i need to know|"
    r"tell me|explain to me|do you know|help me understand)\b[\s,:]*",
    re.IGNORECASE,
)
_QUESTION_TAIL = re.compile(r"\b(please|thanks|thank you)\b[.!?]*$", re.IGNORECASE)


def canonical_query(query: str) -> str:
    q = query.strip()
    q = _SCAFFOLDING.sub("", q)
    q = _QUESTION_TAIL.sub("", q)
    return re.sub(r"\s{2,}", " ", q).strip() or query.strip()


def expand_query(query: str) -> tuple[str, list[str]]:
    """Return (expanded query text, list of expansions applied)."""
    q = canonical_query(query)
    applied: list[str] = []
    for term in query_terms(q):
        expansion = ALIASES.get(term)
        if expansion:
            applied.append(f"{term} -> {expansion}")
            q = f"{q} {expansion}"
    # Compound identifiers: "horizontal-pod-autoscaler" also matches "horizontalpodautoscaler"
    for token in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)+", q):
        q = f"{q} {token.replace('-', '')}"
    return q, applied


def rewrite_variants(query: str, *, max_variants: int = 3) -> list[str]:
    """Deterministic query rewrites used by the agent's ``rewrite_query`` tool."""
    base = canonical_query(query)
    variants = [base]
    expanded, applied = expand_query(base)
    if applied and expanded != base:
        variants.append(expanded)
    # "how do I X with Y" -> "X Y" style keyword form for the sparse retriever
    keywords = " ".join(query_terms(base)[:12])
    if keywords and keywords not in variants:
        variants.append(keywords)
    return variants[:max_variants]
