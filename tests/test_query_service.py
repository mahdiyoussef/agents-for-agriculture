"""Shared evidence/query contracts; no model downloads or inference calls."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.settings import APISettings
from src.api.providers import Generation, LocalProvider
from src.application.services.query_service import QueryService
from src.core.entities.evidence import QueryContext
from src.utils import tracing

DOC = {"id": "chunk-1", "text": "Irrigation timing depends on soil measurements.",
       "metadata": {"source": "guide.md", "page": 2}}


def context(mode="rag", top_k=5):
    return QueryContext("alice", "request-1", top_k, mode)


def service_for(documents=None, answer="Use measurements. [Source: chunk-1]"):
    retriever = SimpleNamespace(retrieve=Mock(return_value=[DOC] if documents is None else documents))
    provider = SimpleNamespace(generate=Mock(return_value=Generation(answer, "test", "local")))
    return QueryService(provider_factory=lambda: provider, retriever_factory=lambda: retriever), provider, retriever


def test_same_packed_evidence_reaches_different_generators():
    first, provider_a, _ = service_for()
    second, provider_b, _ = service_for()
    a = first.run("When?", context())
    b = second.run("When?", context())
    assert provider_a.generate.call_args == provider_b.generate.call_args
    assert a.sources == b.sources == ["guide.md"]
    assert asdict(a.evidence[0]) == asdict(b.evidence[0])
    assert a.evidence[0].page == 2


def test_empty_or_private_evidence_never_calls_provider():
    for documents in ([], [{**DOC, "metadata": {"farm_id": "bob-farm"}}],
                       [{**DOC, "metadata": {"visibility": "private"}}]):
        service, provider, _ = service_for(documents)
        assert service.run("When?", context()).status == "abstained"
        provider.generate.assert_not_called()


def test_packing_drops_whole_documents_before_budget_overflow():
    service, provider, _ = service_for([DOC, {"id": "large", "text": "x" * 5000}])
    service.prompt_budget = 1024
    result = service.run("When?", context())
    assert result.sources == ["guide.md"]
    assert "evidence_dropped_for_budget_or_limit" in result.warnings
    assert "x" * 100 not in provider.generate.call_args.args[0]


def test_token_counter_is_explicit_and_budgeted():
    service = QueryService(provider_factory=Mock(), prompt_budget=256, token_counter=lambda _: 300)
    with pytest.raises(ValueError, match="budget"):
        service.pack("question", [DOC], 5)


@pytest.mark.parametrize("answer", ["No citations", "Wrong [Source: invented]", "Wrong [Source: chunk-1] [Source: invented]"])
def test_invalid_citation_does_not_become_an_evidence_backed_answer(answer):
    service, _, _ = service_for(answer=answer)
    result = service.run("When?", context())
    assert result.status == "abstained"
    assert result.evidence == ()
    assert "missing_or_invalid_citation" in result.warnings


def test_conflicting_evidence_identity_is_rejected():
    service, _, _ = service_for([DOC, {**DOC, "text": "Conflicting text"}])
    with pytest.raises(ValueError, match="Conflicting"):
        service.run("When?", context())


def test_chemical_dose_does_not_trigger_a_model_call():
    service, provider, _ = service_for()
    assert service.run("What glyphosate dose?", context()).status == "escalated"
    provider.generate.assert_not_called()


def test_local_adapter_preserves_sources_and_requested_depth():
    rag = SimpleNamespace(query=Mock(return_value={"answer": "answer", "sources": ["one", None, "one", "two"]}))
    result = LocalProvider(rag).generate("question", top_k=3, use_memory=False)
    rag.query.assert_called_once_with("question", top_k=3, use_memory=False)
    assert result.sources == ["one", "two"]


def test_legacy_runtime_initializes_once_without_shared_conversation():
    instances = []
    lock = Lock()
    def factory():
        with lock:
            instance = SimpleNamespace(generate=Mock(side_effect=lambda q, **kwargs: Generation(q, "test", "local")))
            instances.append(instance)
            return instance
    service = QueryService(provider_factory=Mock(), legacy_factory=factory)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda i: service.run(f"q{i}", QueryContext(str(i), str(i))), range(8)))
    assert len(instances) == 1
    assert [result.answer for result in results] == [f"q{i}" for i in range(8)]
    assert all(call.kwargs["use_memory"] is False for call in instances[0].generate.call_args_list)


def test_api_returns_sources_and_trace_with_same_shared_service(tmp_path):
    service, provider, retriever = service_for()
    settings = APISettings(require_auth=False, agent_memory_db=str(tmp_path / "memory.sqlite3"))
    with TestClient(create_app(settings, query_service=service)) as client:
        for _ in range(2):
            response = client.post("/query", json={"question": "When?", "mode": "rag", "top_k": 2})
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["sources"] == ["guide.md"]
            assert payload["evidence"][0]["evidence_id"] == "chunk-1"
            assert payload["trace_id"] == response.headers["X-Request-ID"]
    assert retriever.retrieve.call_count == 2
    assert provider.generate.call_count == 2
    assert retriever.retrieve.call_args.kwargs["top_k"] == 4


def test_api_maps_provider_error_to_503_without_leaking_exception(tmp_path):
    service, provider, _ = service_for()
    provider.generate.side_effect = RuntimeError("secret-value")
    with TestClient(create_app(APISettings(require_auth=False, agent_memory_db=str(tmp_path / "m.sqlite")),
                               query_service=service)) as client:
        response = client.post("/query", json={"question": "When?", "mode": "rag"})
    assert response.status_code == 503
    assert "secret-value" not in response.text
    assert response.headers["X-Request-ID"]


def test_rate_limit_responses_keep_request_correlation(tmp_path):
    settings = APISettings(require_auth=False, rate_limit_per_minute=1,
                           agent_memory_db=str(tmp_path / "m.sqlite"))
    with TestClient(create_app(settings)) as client:
        first = client.get("/health")
        limited = client.get("/health")
    assert limited.status_code == 429
    assert limited.headers["X-Request-ID"] != first.headers["X-Request-ID"]


def test_resources_are_closed_once_when_initialized():
    provider = SimpleNamespace(generate=Mock(return_value=Generation("answer", "test", "local")), close=Mock())
    service = QueryService(provider_factory=lambda: provider)
    service.run("question", context("direct"))
    service.close()
    service.close()
    provider.close.assert_called_once()


def test_concurrent_traces_do_not_cross_request_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(tracing, "LOG_DIR", tmp_path)
    def request(index):
        with tracing.trace_scope() as trace_id, tracing.span("query", {"top_k": index + 1}):
            with tracing.span("generate"):
                assert tracing.current_trace_id() == trace_id
            return trace_id
    with ThreadPoolExecutor(max_workers=4) as pool:
        identifiers = list(pool.map(request, range(8)))
    rows = [json.loads(line) for line in tracing.get_trace_path().read_text().splitlines()]
    assert len(set(identifiers)) == 8
    for identifier in identifiers:
        stages = [row for row in rows if row["trace_id"] == identifier]
        assert len(stages) == 2
        assert stages[0]["parent_span_id"] == stages[1]["span_id"]


def test_traces_keep_parent_ids_and_finalize_errors(tmp_path, monkeypatch):
    from contextlib import nullcontext
    monkeypatch.setattr(tracing, "LOG_DIR", tmp_path)
    for otel in (None, SimpleNamespace(start_as_current_span=lambda *a, **k: nullcontext())):
        monkeypatch.setattr(tracing, "_OTEL", otel)
        with pytest.raises(RuntimeError):
            with tracing.trace_scope() as trace_id, tracing.span("parent"):
                with tracing.span("child"):
                    raise RuntimeError("private exception text")
        rows = [json.loads(line) for line in tracing.get_trace_path().read_text().splitlines()][-2:]
        child, parent = rows
        assert child["trace_id"] == parent["trace_id"] == trace_id
        assert child["parent_span_id"] == parent["span_id"]
        assert child["status"] == parent["status"] == "error"
        assert "private exception text" not in json.dumps(rows)
    assert tracing.current_trace_id() is None


def test_specialist_and_field_tools_share_safe_request_traces(tmp_path, monkeypatch):
    from src.application.services.farm_monitor import FieldMonitorTools
    monkeypatch.setattr(tracing, "LOG_DIR", tmp_path)
    settings = APISettings(require_auth=False, agent_memory_db=str(tmp_path / "m.sqlite"))
    with TestClient(create_app(settings)) as client:
        response = client.post("/agents/irrigation/run", json={"question": "Estimate irrigation",
            "context": {"evapotranspiration_mm": 5, "rainfall_mm": 1, "efficiency": .8}})
    assert response.status_code == 200
    identifier = response.headers["X-Request-ID"]
    rows = [json.loads(line) for line in tracing.get_trace_path().read_text().splitlines()]
    assert {row["span"] for row in rows if row["trace_id"] == identifier} == {"http.request", "agriculture.agent"}
    tools = FieldMonitorTools.__new__(FieldMonitorTools)
    tools.get_field_summary = Mock(return_value={"summary": "private measurement"})
    with tracing.trace_scope() as tool_trace:
        assert tools.execute("get_field_summary", {"start": "private date"})["summary"] == "private measurement"
    row = json.loads(tracing.get_trace_path().read_text().splitlines()[-1])
    assert row["trace_id"] == tool_trace and row["span"] == "field.tool"
    assert "private" not in json.dumps(row)


def test_bedrock_tool_rounds_record_usage_without_arguments(tmp_path, monkeypatch):
    from src.api.providers import BedrockProvider, ToolSpec
    monkeypatch.setattr(tracing, "LOG_DIR", tmp_path)
    provider = BedrockProvider.__new__(BedrockProvider)
    provider.model_id, provider.guardrail_id, provider.guardrail_version = "fixture", "", "DRAFT"
    provider.client = SimpleNamespace(converse=Mock(side_effect=[
        {"output": {"message": {"role": "assistant", "content": [{"toolUse": {
            "name": "summary", "input": {"private": "field details"}, "toolUseId": "one"}}]}},
         "stopReason": "tool_use", "usage": {"inputTokens": 10, "outputTokens": 5}},
        {"output": {"message": {"role": "assistant", "content": [{"text": "Supported answer"}]}},
         "stopReason": "end_turn", "usage": {"inputTokens": 20, "outputTokens": 8}}]))
    with tracing.trace_scope() as identifier:
        result, _ = provider.converse_with_tools("question", "system", (ToolSpec("summary", "summary", {}),),
                                                lambda *_: {"measurement": 5})
    assert result.answer == "Supported answer"
    assert result.usage == {"inputTokens": 30, "outputTokens": 13}
    rows = [json.loads(line) for line in tracing.get_trace_path().read_text().splitlines()]
    assert {row["trace_id"] for row in rows} == {identifier}
    assert [row["span"] for row in rows] == ["generate", "model.tool", "generate"]
    assert "field details" not in json.dumps(rows)


def test_query_admission_times_out_without_dispatching_extra_work(tmp_path):
    entered, release = Event(), Event()
    def blocked_run(question, context):
        entered.set()
        assert release.wait(5), "Fixture worker was not released"
        return Generation("answer", "fixture", "local")
    service = SimpleNamespace(run=Mock(side_effect=blocked_run), close=Mock())
    settings = APISettings(require_auth=False, agent_memory_db=str(tmp_path / "m.sqlite"),
                           query_max_inflight=1, request_timeout_seconds=.02)
    with TestClient(create_app(settings, query_service=service)) as client:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(client.post, "/query", json={"question": "first", "mode": "direct"})
            try:
                assert entered.wait(5)
                limited = client.post("/query", json={"question": "second", "mode": "direct"})
                assert limited.status_code == 503
                assert service.run.call_count == 1
            finally:
                release.set()
            assert first.result(timeout=5).status_code == 200
        assert client.post("/query", json={"question": "third", "mode": "direct"}).status_code == 200
    service.close.assert_called_once()


def test_failed_factory_can_recover_without_retaining_bad_state():
    provider = SimpleNamespace(generate=Mock(return_value=Generation("answer", "fixture", "local")))
    factory = Mock(side_effect=[RuntimeError("initialization failed"), provider])
    service = QueryService(provider_factory=factory)
    with pytest.raises(RuntimeError):
        service.run("first", context("direct"))
    assert service.run("retry", context("direct")).answer == "answer"
    assert factory.call_count == 2
