"""Exercise the real locked DeepEval SDK using a deterministic fake judge only.

This checks adapter compatibility, never model quality or judge calibration.
Run in the isolated evaluation profile: python scripts/smoke_evaluation.py.
"""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.adapters.deepeval_adapter import BudgetedJudgeGateway, JudgeConfig, evaluate_record
from eval.budget import BudgetLedger


def main():
    """Validate schema-based SDK calls, cache reuse and explicit missing references."""
    calls = []

    def fake_call(*, prompt, schema, config):
        calls.append(schema)
        properties = schema["properties"]
        if "verdicts" in properties:
            payload = {"verdicts": [{"verdict": "yes", "reason": "Synthetic SDK fixture."}]}
        elif "reason" in properties:
            payload = {"reason": "Synthetic SDK fixture; no quality claim."}
        else:
            key = next(iter(properties))
            if key not in {"claims", "truths", "statements"}:
                raise AssertionError(f"Unexpected SDK schema: {key}")
            payload = {key: ["Soil moisture guides irrigation timing."]}
        return {"text": json.dumps(payload), "input_tokens": 1, "output_tokens": 1}

    with TemporaryDirectory() as directory:
        ledger = BudgetLedger(Path(directory) / "budget.sqlite")
        ledger.begin_run("offline-sdk-contract", ".1")
        config = JudgeConfig("fake-offline-judge", "fixture-1", "fixture-rubric", "fixture-only", "1", "1")
        gateway = BudgetedJudgeGateway(config, ledger, "offline-sdk-contract", fake_call)
        record = {"id": "sdk-fixture", "question": "What guides irrigation timing?",
                  "answer": "Soil moisture guides irrigation timing.",
                  "packed_evidence": ["Soil moisture guides irrigation timing."],
                  "data_classification": "public_or_consented"}
        result = evaluate_record(record, gateway)
        assert result["metrics"]["faithfulness"]["status"] == "ok", result
        assert result["metrics"]["answer_relevancy"]["status"] == "ok", result
        assert result["metrics"]["context_recall"]["status"] == "not_applicable", result
        assert not result["calibrated"]
        count = len(calls)
        evaluate_record(record, gateway)
        assert len(calls) == count, "Exact fixture judgments must use the cache"
        assert count > 0
        print(json.dumps({"status": "passed", "deepeval_version": result["deepeval_version"],
                          "fake_judge_calls": count, "provider_calls": 0,
                          "quality_or_calibration_benchmark": False}))


if __name__ == "__main__":
    main()
