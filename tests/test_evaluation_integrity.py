"""Hand-calculated metric and report-integrity regressions; no model calls."""

import copy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from eval.metrics import (
    METRICS_VERSION, citation_stats, mean_ci, ndcg_at_k, numeric_support, paired_diff_ci,
)
from eval import run_eval


def test_ndcg_uses_conventional_rank_discount():
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k(["useful", "best"], {"best": 2, "useful": 1}, 2) == pytest.approx(expected)
    assert ndcg_at_k(["noise", "best"], {"best": 2}, 2) == pytest.approx(1 / math.log2(3))


def test_ndcg_duplicates_cannot_inflate_gain():
    assert ndcg_at_k(["best", "best", "best"], {"best": 2}, 3) == 1
    assert ndcg_at_k(["noise", "noise"], {"best": 2}, 2) == 0


@pytest.mark.parametrize("cutoff", [0, -1, 1.5, True])
def test_ndcg_rejects_invalid_cutoffs(cutoff):
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 1}, cutoff)


def test_citations_match_exact_ids_and_deduplicate():
    stats = citation_stats("[Source: doc-1] [Source: doc-10] [Source: doc-10]", ["doc-10", "doc-10"])
    assert stats == {"citation_precision": .5, "citation_recall": 1, "num_citations": 2}
    assert citation_stats("[Source: guide.pdf]", ["other-guide.pdf"])["citation_precision"] == 0


@pytest.mark.parametrize("evidence", ["50 mm", "5 cm", "5", "15 mm", "5.5 mm"])
def test_numeric_support_rejects_prefixes_and_wrong_units(evidence):
    assert numeric_support("5 mm", [evidence])["numeric_supported_rate"] == 0


@pytest.mark.parametrize("answer,evidence", [
    ("5.0 mm.", "5 mm"), ("5,5 mm", "5.50 mm"), ("69 m³/ha", "69 m3/ha"),
    ("−2 °C", "-2 °c"), ("5 mm and 5 mm", "5 mm"),
])
def test_numeric_support_normalizes_values_and_known_units(answer, evidence):
    result = numeric_support(answer, [evidence])
    assert result == {"numeric_claims": 1, "numeric_supported_rate": 1}


def test_missing_numeric_claims_and_empty_samples_have_no_score():
    assert numeric_support("No numeric claim.", ["5 mm"])["numeric_supported_rate"] is None
    assert mean_ci([]) == {"mean": None, "lo": None, "hi": None}


def test_pairing_rejects_dropped_or_reordered_samples():
    with pytest.raises(ValueError, match="equal lengths"):
        paired_diff_ci([1, 0], [1])
    with pytest.raises(ValueError, match="order"):
        paired_diff_ci([1, 0], [0, 1], case_ids_a=["a", "b"], case_ids_b=["b", "a"])
    with pytest.raises(ValueError, match="unique"):
        paired_diff_ci([1, 0], [0, 1], case_ids_a=["a", "a"], case_ids_b=["a", "a"])
    with pytest.raises(ValueError, match="both"):
        paired_diff_ci([1], [0], case_ids_a=["a"])
    assert paired_diff_ci([1, 1], [0, 0])["mean_diff"] == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_statistics_reject_nonfinite_samples(bad):
    with pytest.raises(ValueError, match="finite"):
        mean_ci([bad])
    with pytest.raises(ValueError, match="finite"):
        paired_diff_ci([bad], [0])


@pytest.fixture
def scored_run(tmp_path, monkeypatch):
    gold = [
        {"id": "a", "question": "What?", "language": "en", "intent": "factual",
         "answerable": True, "nuggets": ["root"]},
        {"id": "b", "question": "Unknown?", "language": "en", "intent": "unanswerable",
         "answerable": False, "nuggets": []},
    ]
    monkeypatch.setattr(run_eval, "GOLD", tmp_path)
    (tmp_path / "dev.json").write_text(json.dumps(gold))
    records = [
        {"id": "a", "answer": "root [Source: good]", "retrieved_ids": ["bad", "good"],
         "graded_relevance": {"good": 2, "bad": 0}},
        {"id": "b", "answer": "Insufficient evidence.", "relevant_ids": ["good"]},
    ]
    path = tmp_path / "run.json"
    path.write_text(json.dumps(records))
    return path, records


def test_report_denominators_and_relevance_zero_labels(scored_run):
    path, _ = scored_run
    result = run_eval.score_run(path, "dev")
    report = result["report"]
    assert report["metric_version"] == METRICS_VERSION
    assert report["overall"]["recall_at_5"]["mean"] == 1
    assert report["overall"]["recall_at_5"]["n"] == 1
    assert report["overall"]["recall_at_5"]["n_total"] == 2
    assert report["overall"]["ndcg_at_10"]["mean"] == pytest.approx(1 / math.log2(3))
    assert report["overall"]["numeric_supported_rate"]["mean"] is None
    assert result["per_item"][1]["retrieval_status"] == "not_applicable"
    assert report["metric_case_ids"]["ndcg_at_10"] == ["a"]
    rendered = run_eval.to_markdown({"kind": "run-report", "report": report})
    assert "numeric_supported_rate: N/A" in rendered
    assert "(n=1/2)" in rendered


@pytest.mark.parametrize("mutation", ["unknown", "duplicate", "empty", "error", "missing_answer", "contradiction", "bad_latency", "bad_type"])
def test_invalid_runs_are_not_silently_scored(scored_run, mutation):
    path, records = scored_run
    if mutation == "unknown":
        records[0]["id"] = "not-in-gold"
    elif mutation == "duplicate":
        records.append(records[0])
    elif mutation == "empty":
        records = []
    elif mutation == "error":
        records[0]["status"] = "error"
    elif mutation == "missing_answer":
        records[0].pop("answer")
    elif mutation == "contradiction":
        records[0]["relevant_ids"] = ["bad"]
    elif mutation == "bad_latency":
        records[0]["latency_ms"] = float("nan")
    else:
        records[0]["retrieved_ids"] = "good"
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        run_eval.score_run(path, "dev")


@pytest.mark.parametrize("mutation", ["version", "kind", "population", "judgments", "missing_metric", "error", "null_score", "empty"])
def test_gates_reject_incompatible_or_incomplete_measurements(scored_run, mutation):
    path, _ = scored_run
    baseline = run_eval.score_run(path, "dev")["report"]
    current = copy.deepcopy(baseline)
    if mutation == "version":
        baseline.pop("metric_version")
    elif mutation == "kind":
        baseline["kind"] = "static-baseline"
    elif mutation == "population":
        current["case_ids"] = ["changed", "b"]
    elif mutation == "judgments":
        current["provenance"]["judgments_sha256"] = "changed"
    elif mutation == "missing_metric":
        current["overall"].pop("mrr")
    elif mutation in {"error", "null_score"}:
        current["overall"]["mrr"]["mean"] = None
        if mutation == "error":
            current["overall"]["mrr"]["status"] = "error"
    else:
        current["case_ids"] = []
        current["n_scored"] = 0
    assert run_eval.compare_reports(current, baseline)


def test_gate_accepts_equivalent_run_and_detects_regression(scored_run):
    path, records = scored_run
    baseline = run_eval.score_run(path, "dev")["report"]
    assert run_eval.compare_reports(baseline, baseline) == []
    records[0]["retrieved_ids"] = []
    path.write_text(json.dumps(records))
    current = run_eval.score_run(path, "dev")["report"]
    assert any("recall_at_5" in failure for failure in run_eval.compare_reports(current, baseline))


def test_cli_cannot_pass_a_static_baseline_gate(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([
        sys.executable, str(root / "eval/run_eval.py"), "--run", str(root / "eval/sample_run.json"),
        "--gate", str(root / "eval/reports/baseline.json"), "--output-dir", str(tmp_path),
    ], capture_output=True, text=True)
    assert result.returncode == 1
    assert "GATE FAIL" in result.stdout


@pytest.mark.parametrize("arguments", [["--static", "--gate", "unused.json"], ["--gate", "unused.json"]])
def test_cli_rejects_gate_without_a_run(arguments):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / "eval/run_eval.py"), *arguments],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "--gate requires --run" in result.stderr


def test_cli_accepts_compatible_baseline_and_rejects_legacy_version(tmp_path):
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, str(root / "eval/run_eval.py"), "--run", str(root / "eval/sample_run.json"),
               "--output-dir", str(tmp_path / "candidate")]
    baseline_run = subprocess.run(command, capture_output=True, text=True)
    assert baseline_run.returncode == 0, baseline_run.stderr
    baseline = tmp_path / "baseline.json"
    baseline.write_text((tmp_path / "candidate/report.json").read_text())
    gated = subprocess.run([*command, "--gate", str(baseline)], capture_output=True, text=True)
    assert gated.returncode == 0, gated.stdout
    report = json.loads(baseline.read_text())
    report["report"].pop("metric_version")
    baseline.write_text(json.dumps(report))
    gated = subprocess.run([*command, "--gate", str(baseline)], capture_output=True, text=True)
    assert gated.returncode == 1
    assert "metric version" in gated.stdout


def test_gate_rejects_metrics_missing_from_both_reports(scored_run):
    path, _ = scored_run
    report = run_eval.score_run(path, "dev")["report"]
    report["overall"].pop("ndcg_at_10")
    assert run_eval.compare_reports(report, report)


@pytest.mark.parametrize("malformed", [None, [], "report", {"kind": "run-report"}])
def test_gate_rejects_malformed_baseline(scored_run, malformed):
    path, _ = scored_run
    current = run_eval.score_run(path, "dev")["report"]
    assert run_eval.compare_reports(current, malformed)
