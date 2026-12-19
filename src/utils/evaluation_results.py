"""Explicit metric outcomes shared by legacy and application DeepEval adapters.

No evaluator dependency or provider calls occur when this module is imported.
Errors and inapplicable metrics have no numerical quality score.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any


def measure_metric(
    metric: Any,
    test_case: Any,
    *,
    requires_reference: bool = False,
    has_reference: bool = True,
) -> dict[str, Any]:
    """Measure a normalized metric without substituting scores for failures."""
    if requires_reference and not has_reference:
        return {
            "status": "not_applicable", "score": None,
            "reason": "A reviewed expected output is required for this metric.",
        }
    try:
        metric.measure(test_case)
        score = metric.score
        if (isinstance(score, bool) or not isinstance(score, Real)
                or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("Metric must return a finite score between 0 and 1")
        return {"status": "ok", "score": float(score), "reason": metric.reason or ""}
    except Exception as exc:
        return {
            "status": "error", "score": None, "reason": str(exc),
            "error_type": type(exc).__name__,
        }
