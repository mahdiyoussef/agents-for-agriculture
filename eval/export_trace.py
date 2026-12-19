"""Export a metadata-only trace using a strict attribute allowlist."""

import argparse
import json
import math
import os
from pathlib import Path
import re

SAFE_ATTRIBUTES = {"mode", "top_k", "selected_count", "dropped_count", "prompt_units",
                   "budget_method", "input_tokens", "output_tokens", "total_tokens",
                   "inputTokens", "outputTokens", "totalTokens",
                   "http_status", "method", "error_type", "question_chars", "num_variants",
                   "num_candidates", "est_prompt_tokens", "est_total_tokens"}
SAFE_SPANS = {"http.request", "query", "retrieve", "pack_evidence", "generate",
              "legacy_generate", "route", "rerank", "field.tool", "model.tool", "agriculture.agent"}


def export_trace(source: Path, destination: Path, trace_id: str) -> int:
    """Reject invalid records and drop unknown fields; never copy prompt/source text."""
    if not re.fullmatch(r"[0-9a-f]{32}", trace_id):
        raise ValueError("Expected a server-generated trace ID")
    rows = []
    for line in Path(source).read_text().splitlines():
        row = json.loads(line)
        if row.get("trace_id") != trace_id:
            continue
        if row.get("span") not in SAFE_SPANS or row.get("status") not in {"ok", "error"}:
            raise ValueError("Unexpected trace stage/status")
        for key in ("span_id", "parent_span_id"):
            value = row.get(key)
            if value is not None and not re.fullmatch(r"[0-9a-f]{16}", value):
                raise ValueError("Unexpected span identity")
        duration = row.get("t_ms")
        if type(duration) not in {float, int} or not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid trace duration")
        attrs = {}
        for key, value in row.get("attrs", {}).items():
            if key in SAFE_ATTRIBUTES and type(value) in {int, float, bool}:
                if not isinstance(value, float) or math.isfinite(value):
                    attrs[key] = value
        # String attributes require enum validation rather than accepting free text.
        allowed_strings = {"mode": {"default", "rag", "direct"},
                           "budget_method": {"provider-tokenizer", "utf8-byte-upper-bound"},
                           "method": {"GET", "POST", "PATCH", "DELETE", "OPTIONS", "HEAD"}}
        for key, values in allowed_strings.items():
            if row.get("attrs", {}).get(key) in values:
                attrs[key] = row["attrs"][key]
        rows.append({key: row.get(key) for key in
                     ("trace_id", "span_id", "parent_span_id", "span", "status", "t_ms")}
                    | {"attrs": attrs})
    if not rows:
        raise ValueError("No matching trace records")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as target:
        for row in rows:
            target.write(json.dumps(row, allow_nan=False) + "\n")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trace-id", required=True)
    args = parser.parse_args()
    print(f"Exported {export_trace(args.source, args.output, args.trace_id)} metadata spans")
