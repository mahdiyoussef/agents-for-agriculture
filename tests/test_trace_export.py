"""Trace exports omit text and preserve request correlation."""

import json

import pytest

from eval.export_trace import export_trace


def test_export_only_copies_safe_typed_metadata(tmp_path):
    source, destination = tmp_path / "trace.jsonl", tmp_path / "export.jsonl"
    trace_id = "a" * 32
    row = {"trace_id": trace_id, "span_id": "b" * 16, "parent_span_id": None,
           "span": "generate", "status": "error", "t_ms": 12,
           "private": "farm coordinates", "attrs": {"input_tokens": 20, "question": "private question",
            "source": "private.pdf", "error_type": "private exception", "mode": "rag",
            "method": "secret text", "top_k": "arbitrary sensitive text"}}
    source.write_text(json.dumps(row) + "\n" + json.dumps({**row, "trace_id": "c" * 32}))
    assert export_trace(source, destination, trace_id) == 1
    result = json.loads(destination.read_text())
    assert result["attrs"] == {"input_tokens": 20, "mode": "rag"}
    assert "private" not in destination.read_text()
    assert destination.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        export_trace(source, destination, trace_id)


def test_export_rejects_unexpected_trace_stage(tmp_path):
    source = tmp_path / "trace.jsonl"
    source.write_text(json.dumps({"trace_id": "a" * 32, "span": "private-user-input"}))
    with pytest.raises(ValueError):
        export_trace(source, tmp_path / "out.jsonl", "a" * 32)
