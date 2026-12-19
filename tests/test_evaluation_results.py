"""Metric errors stay explicit in both compatibility factories, without DeepEval."""

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from src.utils.evaluation_results import measure_metric


def test_metric_zero_is_a_valid_score():
    metric = SimpleNamespace(measure=Mock(), score=0, reason="Unsupported")
    assert measure_metric(metric, object()) == {"status": "ok", "score": 0, "reason": "Unsupported"}


@pytest.mark.parametrize("score", [None, float("nan"), float("inf"), -.1, 1.1, "0.5", True])
def test_invalid_metric_scores_do_not_turn_into_quality(score):
    metric = SimpleNamespace(measure=Mock(), score=score, reason="")
    result = measure_metric(metric, object())
    assert result["status"] == "error"
    assert result["score"] is None


def test_metric_exception_is_reported_with_no_score():
    metric = SimpleNamespace(measure=Mock(side_effect=TimeoutError("judge timeout")))
    result = measure_metric(metric, object())
    assert result["score"] is None
    assert result["status"] == "error"
    assert result["error_type"] == "TimeoutError"


def test_reference_metric_is_not_called_without_reference():
    metric = Mock()
    result = measure_metric(metric, object(), requires_reference=True, has_reference=False)
    metric.measure.assert_not_called()
    assert result["status"] == "not_applicable" and result["score"] is None


@pytest.mark.parametrize("module_name", ["src.utils.evaluator", "src.application.evaluation.rag_eval"])
@pytest.mark.parametrize("expected", [None, "", "reviewed reference"])
def test_existing_deepeval_factories_share_integrity_semantics(module_name, expected, monkeypatch):
    metrics = ModuleType("deepeval.metrics")
    metric_types = ("FaithfulnessMetric", "AnswerRelevancyMetric", "ContextualRelevancyMetric",
                    "ContextualPrecisionMetric", "ContextualRecallMetric")
    instances = {}
    for name in metric_types:
        metric = SimpleNamespace(measure=Mock(), score=.8, reason="Supported")
        instances[name] = metric
        setattr(metrics, name, lambda metric=metric: metric)
    instances["FaithfulnessMetric"].measure.side_effect = TimeoutError("judge unavailable")
    deepeval = ModuleType("deepeval")
    deepeval.evaluate = Mock()
    test_case = ModuleType("deepeval.test_case")
    test_case.LLMTestCase = lambda **kwargs: SimpleNamespace(**kwargs)
    llms = ModuleType("langchain_community.llms")
    llms.Ollama = Mock()
    stubs = {"deepeval": deepeval, "deepeval.metrics": metrics, "deepeval.test_case": test_case,
             "langchain_community": ModuleType("langchain_community"), "langchain_community.llms": llms}
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    evaluator = importlib.import_module(module_name).create_deepeval_evaluator()
    result = evaluator.evaluate("question", "answer", ["evidence"], expected=expected)
    assert result["faithfulness"]["status"] == "error"
    assert result["faithfulness"]["score"] is None
    assert result["answer_relevancy"]["status"] == "ok"
    for key, metric_type in (("context_precision", "ContextualPrecisionMetric"),
                             ("context_recall", "ContextualRecallMetric")):
        if expected:
            assert result[key]["score"] == .8
            instances[metric_type].measure.assert_called_once()
        else:
            assert result[key]["score"] is None
            assert result[key]["status"] == "not_applicable"
            instances[metric_type].measure.assert_not_called()
