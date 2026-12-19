"""Explicit opt-in budgeted evaluation of frozen public/consented run records."""

import argparse
from dataclasses import fields
import json
import os
from pathlib import Path

from eval.adapters.deepeval_adapter import BudgetedJudgeGateway, JudgeConfig, bedrock_call, evaluate_record
from eval.budget import BudgetLedger


def validate_records(records):
    """Validate all records before any potentially billable request is dispatched."""
    if not records:
        raise ValueError("At least one run record is required")
    seen = set()
    for record in records:
        for key in ("id", "question", "answer"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f"Nonempty {key} required")
        if record["id"] in seen:
            raise ValueError("Duplicate record ID")
        seen.add(record["id"])
        if record.get("data_classification") != "public_or_consented":
            raise ValueError("Every record needs explicit public/consented classification")
        evidence = record.get("packed_evidence")
        if not isinstance(evidence, list) or not all(isinstance(value, str) for value in evidence):
            raise ValueError("Exact packed evidence must be a list of strings")
        if record.get("expected_output") is not None and not isinstance(record["expected_output"], str):
            raise ValueError("Expected output must be a reviewed reference string")


def main():
    """Default to refusing paid calls; require identity, prices, run cap and shared ledger."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--judge-config", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-budget-usd", required=True)
    parser.add_argument("--monthly-budget-usd", default="90")
    parser.add_argument("--trial-namespace", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args()
    if not args.allow_paid:
        parser.error("Paid evaluation is disabled. --allow-paid requires an explicitly authorized budget.")
    records = [json.loads(line) for line in args.records.read_text().splitlines() if line.strip()]
    validate_records(records)
    raw_config = json.loads(args.judge_config.read_text())
    if set(raw_config) - {field.name for field in fields(JudgeConfig)}:
        parser.error("Unknown judge configuration fields")
    config = JudgeConfig(**raw_config)
    if any(float(rate) <= 0 for rate in (config.input_per_million, config.output_per_million)):
        parser.error("Paid judge pricing must be strictly positive")
    ledger = BudgetLedger(args.ledger, monthly_usd=args.monthly_budget_usd)
    ledger.begin_run(args.run_id, args.run_budget_usd)
    gateway = BudgetedJudgeGateway(config, ledger, args.run_id, bedrock_call(args.region),
                                   cache_namespace=args.trial_namespace)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite a prior report; retain completed records if a later case fails.
    descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as output:
        for record in records:
            result = evaluate_record(record, gateway)
            output.write(json.dumps(result, allow_nan=False) + "\n")
            output.flush()
            if any(item["status"] != "ok" and item["status"] != "not_applicable"
                   for item in result["metrics"].values()):
                raise SystemExit("Evaluation stopped on an error/budget limit; inspect the private report and ledger")


if __name__ == "__main__":
    main()
