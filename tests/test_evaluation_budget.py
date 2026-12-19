"""Atomic budget/caching checks with simulated provider responses only."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import json
from unittest.mock import Mock

import pytest

from eval.budget import BudgetExceeded, BudgetLedger
from eval.adapters.deepeval_adapter import BudgetedJudgeGateway, JudgeConfig


def ledger(tmp_path, limit="1"):
    return BudgetLedger(tmp_path / "budget.sqlite", monthly_usd=limit,
                        clock=lambda: datetime(2026, 12, 18, tzinfo=UTC))


def config(**kwargs):
    return JudgeConfig("fixture-judge", "r1", "rubric-1", "fixture-date", "1", "2", **kwargs)


def test_atomic_reservations_cannot_overspend_under_concurrency(tmp_path):
    db = ledger(tmp_path)
    db.begin_run("one", "1")
    def reserve(_):
        try:
            return db.reserve("one", ".1")
        except BudgetExceeded:
            return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        tickets = list(pool.map(reserve, range(30)))
    assert len([ticket for ticket in tickets if ticket]) == 10
    assert db.summary("one")["charged_or_reserved_usd"] == 1


def test_monthly_budget_is_shared_across_runs(tmp_path):
    db = ledger(tmp_path)
    db.begin_run("one", "1")
    db.begin_run("two", "1")
    db.reserve("one", ".8")
    with pytest.raises(BudgetExceeded):
        db.reserve("two", ".3")


def test_settlement_and_unknown_failures_are_not_double_refunded(tmp_path):
    db = ledger(tmp_path)
    db.begin_run("one", "1")
    ticket = db.reserve("one", ".2")
    db.settle(ticket, ".1")
    assert db.summary("one")["charged_or_reserved_usd"] == .1
    with pytest.raises(ValueError):
        db.settle(ticket, 0)
    db.reserve("one", ".2")
    assert db.summary("one")["charged_or_reserved_usd"] == .3
    assert db.summary("one")["unresolved_reservations"] == 1


def test_overrun_is_recorded_and_halts_further_calls(tmp_path):
    db = ledger(tmp_path)
    db.begin_run("one", "1")
    ticket = db.reserve("one", ".1")
    with pytest.raises(BudgetExceeded):
        db.settle(ticket, ".2")
    assert db.summary("one")["charged_or_reserved_usd"] == .2
    with pytest.raises(BudgetExceeded):
        db.reserve("one", ".1")


def test_gateway_caches_exact_input_and_revision(tmp_path):
    db = ledger(tmp_path)
    db.begin_run("one", "1")
    call = Mock(return_value={"text": '{"score":1}', "input_tokens": 5, "output_tokens": 5})
    gateway = BudgetedJudgeGateway(config(), db, "one", call)
    assert gateway.generate("same") == gateway.generate("same")
    assert call.call_count == 1
    other_config = JudgeConfig("fixture-judge", "r2", "rubric-1", "fixture-date", "1", "2")
    BudgetedJudgeGateway(other_config, db, "one", call).generate("same")
    assert call.call_count == 2
    BudgetedJudgeGateway(config(), db, "one", call, cache_namespace="independent-trial-2").generate("same")
    assert call.call_count == 3


def test_exhausted_budget_never_dispatches_provider(tmp_path):
    db = ledger(tmp_path)
    db.begin_run("one", 0)
    call = Mock()
    with pytest.raises(BudgetExceeded):
        BudgetedJudgeGateway(config(), db, "one", call).generate("question")
    call.assert_not_called()


def test_provider_failure_retains_possible_bill(tmp_path):
    db = ledger(tmp_path)
    db.begin_run("one", 1)
    with pytest.raises(TimeoutError):
        BudgetedJudgeGateway(config(), db, "one", Mock(side_effect=TimeoutError())).generate("question")
    assert db.summary("one")["unresolved_reservations"] == 1
    assert db.summary("one")["charged_or_reserved_usd"] > 0


def test_schema_output_is_validated_without_a_model_sdk(tmp_path):
    from pydantic import BaseModel
    class Result(BaseModel):
        score: int
    db = ledger(tmp_path)
    db.begin_run("one", 1)
    call = Mock(return_value={"text": '{"score":1}', "input_tokens": 5, "output_tokens": 5})
    result = BudgetedJudgeGateway(config(), db, "one", call).generate("question", Result)
    assert result.score == 1
    assert call.call_args.kwargs["schema"]["type"] == "object"


def test_run_ceiling_cannot_be_increased(tmp_path):
    db = ledger(tmp_path)
    db.begin_run("one", ".1")
    with pytest.raises(ValueError):
        db.begin_run("one", ".2")


@pytest.mark.parametrize("value", ["91", "100", "0", "NaN"])
def test_monthly_limit_stays_below_user_ceiling(tmp_path, value):
    with pytest.raises(ValueError):
        ledger(tmp_path, value)
