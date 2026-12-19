"""Deterministic eval metrics (stdlib only — no model downloads).

Implements P0.3 metric layer:
- Retrieval: Recall@k, MRR, nDCG@k, Hit@1 from ranked chunk-id lists + graded relevance.
- Generation (no-LLM heuristics, clearly labelled as proxies):
  citation precision/recall (chunk-id/doc-name matching), nugget coverage
  (normalised token overlap), language fidelity (script heuristic),
  numeric-support rate (numbers+units vs evidence/tool text).
- Statistics: bootstrap 95% CIs, paired difference with CI.

These are PROXIES, not substitutes for NLI/HHEM + human calibration (P2).
The harness reports them as `proxy_*` and refuses to present them as faithfulness.
"""
import math
from decimal import Decimal
import random
import re
from typing import Dict, List, Sequence

METRICS_VERSION = "2.0"

AR_RE = re.compile(r"[\u0600-\u06FF]")
NUM_RE = re.compile(
    r"(?<![\w.,])(?P<value>[+-]?\d+(?:[.,]\d+)?)"
    r"(?:[ \t]*(?P<unit>m[3³]/ha|kg/m[3³]|g/m[2²]|ml/l|mg/l|kg/ha|"
    r"l/day|l/ha|l/h|g/l|ds/m|kpa|ppm|mm|cm|m[3³]|ha|°c|%|m))?(?!\w|[.,]\d)",
    re.I,
)
CITE_RE = re.compile(r"\[Source:\s*([^\]]+)\]", re.I)


def recall_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if not relevant:
        return 1.0
    return len(set(ranked[:k]) & set(relevant)) / len(set(relevant))


def mrr(ranked: Sequence[str], relevant: Sequence[str]) -> float:
    rel = set(relevant)
    for i, doc_id in enumerate(ranked, 1):
        if doc_id in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], graded: Dict[str, int], k: int) -> float:
    """Compute conventional nDCG; duplicate results have zero additional gain."""
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    if any(type(grade) is not int or grade < 0 for grade in graded.values()):
        raise ValueError("relevance grades must be non-negative integers")

    def dcg(ids):
        seen = set()
        total = 0.0
        for rank, doc_id in enumerate(ids[:k], 1):
            if doc_id not in seen:
                total += (2 ** graded.get(doc_id, 0) - 1) / math.log2(rank + 1)
                seen.add(doc_id)
        return total

    ideal = sorted(graded, key=lambda doc_id: graded[doc_id], reverse=True)
    denom = dcg(ideal)
    return dcg(ranked) / denom if denom > 0 else 0.0


def _norm_tokens(s: str) -> List[str]:
    return re.findall(r"[\w\u0600-\u06FF]+", s.lower())


def nugget_coverage(answer: str, nuggets: Sequence[str], threshold: float = 0.5) -> float:
    """Fraction of nuggets with >=threshold token overlap in the answer (proxy)."""
    if not nuggets:
        return 1.0
    ans = set(_norm_tokens(answer))
    hit = 0
    for n in nuggets:
        toks = set(_norm_tokens(n))
        if not toks:
            continue
        if len(toks & ans) / len(toks) >= threshold:
            hit += 1
    return hit / len(nuggets)


def citation_stats(answer: str, retrieved_ids: Sequence[str]) -> Dict[str, float]:
    """Exact citation-ID overlap with retrieved IDs; this is not entailment."""
    cited = {c.strip() for c in CITE_RE.findall(answer)}
    if not cited:
        return {"citation_precision": 0.0, "citation_recall": 0.0, "num_citations": 0}
    retrieved = set(retrieved_ids)
    matched = cited & retrieved
    return {
        "citation_precision": len(matched) / len(cited),
        "citation_recall": len(matched) / max(1, len(retrieved)),
        "num_citations": len(cited),
    }


def language_fidelity(question: str, answer: str, language: str) -> float:
    """Proxy: answer script matches query language family. 1.0/0.0 (UNKNOWN→0.5 for Darija-latn)."""
    if language in ("ar", "darija_arab"):
        return 1.0 if AR_RE.search(answer) else 0.0
    if language in ("fr", "en"):
        # answer should be dominantly Latin script
        latin = len(re.findall(r"[A-Za-zÀ-ÿ]", answer))
        return 1.0 if latin > 0 and not AR_RE.search(answer) else 0.0
    return 0.5  # darija_latn / unknown


def numeric_support(answer: str, evidence_texts: Sequence[str]) -> Dict[str, float | None]:
    """Lexical value/unit support only; no unit conversion or entailment claims.

    No numeric claims means this metric is inapplicable, represented by None.
    Complete decimal values and known units must match; integer prefixes cannot
    establish support. Equivalent decimal formatting is normalized.
    """
    def quantities(text):
        return {
            (
                Decimal(match.group("value").replace(",", ".")),
                (match.group("unit") or "").lower().replace("³", "3").replace("²", "2"),
            )
            for match in NUM_RE.finditer(text.replace("−", "-"))
        }

    claims = quantities(answer)
    evidence = set().union(*(quantities(text) for text in evidence_texts))
    return {
        "numeric_claims": len(claims),
        "numeric_supported_rate": len(claims & evidence) / len(claims) if claims else None,
    }


def mean_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Dict[str, float | None]:
    """Bootstrap 95% CI for the mean; empty samples return null bounds/mean."""
    vals = list(values)
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if any(not math.isfinite(value) for value in vals):
        raise ValueError("samples must be finite")
    if not vals:
        return {"mean": None, "lo": None, "hi": None}
    rng = random.Random(seed)
    n = len(vals)
    mean = sum(vals) / n
    if n == 1:
        return {"mean": mean, "lo": mean, "hi": mean}
    boots = []
    for _ in range(n_boot):
        s = sum(rng.choice(vals) for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    return {"mean": mean, "lo": boots[int(0.025 * n_boot)], "hi": boots[int(0.975 * n_boot) - 1]}


def paired_diff_ci(
    a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 42,
    *, case_ids_a: Sequence[str] | None = None, case_ids_b: Sequence[str] | None = None,
) -> Dict[str, float | None]:
    """Bootstrap mean(a-b), rejecting truncated or misaligned paired samples.

    Existing positional arguments remain supported. Supply both case-ID lists
    when available to verify identity/order, not only the sample counts.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have equal lengths")
    if case_ids_a is not None or case_ids_b is not None:
        if case_ids_a is None or case_ids_b is None:
            raise ValueError("both case-ID lists are required")
        if (len(case_ids_a) != len(a) or len(case_ids_b) != len(b)
                or list(case_ids_a) != list(case_ids_b)):
            raise ValueError("paired case IDs must match sample lengths and order")
        if len(set(case_ids_a)) != len(case_ids_a):
            raise ValueError("paired case IDs must be unique")
    if any(not math.isfinite(value) for value in (*a, *b)):
        raise ValueError("samples must be finite")
    out = mean_ci([x - y for x, y in zip(a, b)], n_boot=n_boot, seed=seed)
    return {"mean_diff": out["mean"], "lo": out["lo"], "hi": out["hi"]}
