"""Paid evaluation requires explicit authorization and valid frozen records."""

import subprocess
import sys

import pytest

from eval.run_judge import validate_records


def record(**changes):
    return {"id": "one", "question": "When?", "answer": "Use soil measurements.",
            "packed_evidence": ["Soil measurements guide irrigation."],
            "data_classification": "public_or_consented", **changes}


def test_valid_records_and_missing_reference_are_supported():
    validate_records([record()])


@pytest.mark.parametrize("changes", [{"id": ""}, {"question": None}, {"answer": 1},
    {"data_classification": "private"}, {"packed_evidence": "unpacked"},
    {"packed_evidence": [None]}, {"expected_output": {"unreviewed": True}}])
def test_invalid_records_are_rejected_before_dispatch(changes):
    with pytest.raises(ValueError):
        validate_records([record(**changes)])


def test_empty_and_duplicate_populations_are_rejected():
    for rows in ([], [record(), record()]):
        with pytest.raises(ValueError):
            validate_records(rows)


def test_paid_runner_refuses_without_explicit_opt_in(tmp_path):
    result = subprocess.run([sys.executable, "-m", "eval.run_judge", "--records", "absent.jsonl",
        "--judge-config", "absent.json", "--ledger", str(tmp_path / "budget.sqlite"),
        "--run-id", "one", "--run-budget-usd", "1", "--trial-namespace", "one",
        "--region", "us-east-1", "--output", str(tmp_path / "report.jsonl")],
        capture_output=True, text=True)
    assert result.returncode == 2
    assert "Paid evaluation is disabled" in result.stderr
    assert not list(tmp_path.iterdir())
