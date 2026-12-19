"""Explicit, budgeted DeepEval adapter for frozen public/consented run records.

Install the isolated evaluation profile. Construction and imports make no paid
requests. The caller must inject an explicitly configured provider callable.
"""

import asyncio
from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
from importlib.metadata import version
import json
import os
import math

from eval.budget import BudgetLedger, BudgetExceeded
from src.utils.evaluation_results import measure_metric


@dataclass(frozen=True)
class JudgeConfig:
    """Versioned identity/pricing; rates are provided by the operator, not guessed."""

    model_id: str
    revision: str
    rubric_version: str
    pricing_date: str
    input_per_million: str
    output_per_million: str
    max_output_tokens: int = 1024
    timeout_seconds: float = 30

    def __post_init__(self):
        if not all((self.model_id, self.revision, self.rubric_version, self.pricing_date)):
            raise ValueError("Explicit judge identity, rubric and pricing snapshot are required")
        if (type(self.max_output_tokens) is not int or not 1 <= self.max_output_tokens <= 4096
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0):
            raise ValueError("Judge output/time budget is invalid")
        for rate in (self.input_per_million, self.output_per_million):
            if not Decimal(rate).is_finite() or Decimal(rate) < 0:
                raise ValueError("Pricing rates must be finite and non-negative")


class BudgetedJudgeGateway:
    """Meter every internal SDK model call, not merely each high-level metric."""

    def __init__(self, config: JudgeConfig, ledger: BudgetLedger, run_id: str, call, *, cache_namespace="default"):
        self.config, self.ledger, self.run_id, self.call = config, ledger, run_id, call
        self.cache_namespace = cache_namespace

    def generate(self, prompt: str, schema=None):
        """Cache exact requests and conservatively reserve before provider invocation."""
        schema_data = schema.model_json_schema() if schema else None
        request = {"config": asdict(self.config), "prompt": prompt, "schema": schema_data,
                   "cache_namespace": self.cache_namespace,
                   "settings": {"temperature": 0, "max_output_tokens": self.config.max_output_tokens}}
        encoded = json.dumps(request, sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(encoded.encode()).hexdigest()
        cached = self.ledger.cached(key)
        if cached is not None:
            text = cached["text"]
        else:
            # Byte count is deliberately conservative, with room for schema/system text.
            input_bound = len(encoded.encode("utf-8")) + 512
            maximum = (Decimal(input_bound) * Decimal(self.config.input_per_million)
                       + Decimal(self.config.max_output_tokens) * Decimal(self.config.output_per_million)) / 1_000_000
            ticket = self.ledger.reserve(self.run_id, maximum)
            # On a timeout/exception retain the full reservation: the request may be billable.
            response = self.call(prompt=prompt, schema=schema_data, config=self.config)
            tokens = [response.get("input_tokens"), response.get("output_tokens")]
            if any(type(value) is not int or value < 0 for value in tokens):
                raise ValueError("Provider usage is missing/invalid; reservation remains unresolved")
            actual = (Decimal(tokens[0]) * Decimal(self.config.input_per_million)
                      + Decimal(tokens[1]) * Decimal(self.config.output_per_million)) / 1_000_000
            self.ledger.settle(ticket, actual)
            text = response["text"]
            if not isinstance(text, str):
                raise ValueError("Provider returned non-text output")
            self.ledger.cache(key, {"text": text})
        return schema.model_validate_json(text) if schema else text


def evaluate_record(record: dict, gateway: BudgetedJudgeGateway) -> dict:
    """Score the exact packed evidence, returning error/null outcomes and provenance."""
    if record.get("data_classification") != "public_or_consented":
        raise ValueError("External evaluation requires explicit public/consented data classification")
    if not isinstance(record.get("packed_evidence"), list) or not all(isinstance(x, str) for x in record["packed_evidence"]):
        raise ValueError("Record the exact packed evidence as a list of text strings")
    if os.getenv("DEEPEVAL_EVAL_MODE", "llm") != "llm":
        raise ValueError("This versioned adapter requires DeepEval llm mode")
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase
    from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric, ContextualRecallMetric

    class ExplicitJudge(DeepEvalBaseLLM):
        def __init__(self):
            self.model_name = gateway.config.model_id

        def load_model(self):
            return gateway

        def get_model_name(self):
            return self.model_name

        def generate(self, prompt, schema=None):
            return gateway.generate(prompt, schema)

        async def a_generate(self, prompt, schema=None):
            return await asyncio.to_thread(self.generate, prompt, schema)

    judge = ExplicitJudge()
    case = LLMTestCase(input=record["question"], actual_output=record["answer"],
                       retrieval_context=record["packed_evidence"], expected_output=record.get("expected_output"))
    results = {}
    for name, metric_type in (("faithfulness", FaithfulnessMetric), ("answer_relevancy", AnswerRelevancyMetric),
                              ("context_recall", ContextualRecallMetric)):
        requires_reference = name == "context_recall"
        if requires_reference and not record.get("expected_output"):
            results[name] = {"status": "not_applicable", "score": None, "reason": "Reviewed reference required"}
            continue
        try:
            metric = metric_type(model=judge, async_mode=False)
            results[name] = measure_metric(metric, case)
            if results[name].get("error_type") == "BudgetExceeded":
                results[name]["status"] = "budget_exhausted"
        except BudgetExceeded as exc:
            results[name] = {"status": "budget_exhausted", "score": None, "reason": str(exc)}
        except Exception as exc:
            results[name] = {"status": "error", "score": None, "reason": type(exc).__name__}
    return {"id": record["id"], "metrics": results, "deepeval_version": version("deepeval"),
            "judge": asdict(gateway.config), "record_sha256": hashlib.sha256(
                json.dumps(record, sort_keys=True).encode()).hexdigest(),
            "budget": gateway.ledger.summary(gateway.run_id), "trial_namespace": gateway.cache_namespace, "calibrated": False}


def bedrock_call(region: str):
    """Create an explicit judge transport with no hidden SDK request retries.

    The operator supplies model/pricing revisions. No provider request occurs
    until the returned callable is invoked through the budgeted gateway.
    """
    import boto3
    from botocore.config import Config

    def call(*, prompt, schema, config):
        instructions = "Return only JSON satisfying this schema: " + json.dumps(schema) if schema else "Return the requested evaluation."
        client = boto3.client("bedrock-runtime", region_name=region,
                              config=Config(read_timeout=config.timeout_seconds, connect_timeout=config.timeout_seconds,
                                            retries={"total_max_attempts": 1}))
        try:
            response = client.converse(modelId=config.model_id, system=[{"text": instructions}],
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"temperature": 0, "maxTokens": config.max_output_tokens})
            text = "".join(block.get("text", "") for block in response["output"]["message"]["content"])
            return {"text": text, "input_tokens": response.get("usage", {}).get("inputTokens"),
                    "output_tokens": response.get("usage", {}).get("outputTokens")}
        finally:
            client.close()
    return call
