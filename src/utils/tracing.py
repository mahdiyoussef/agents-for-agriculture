"""Request-scoped, privacy-conscious JSONL spans with optional OpenTelemetry."""

import json
import os
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent.parent
LOG_DIR = Path(os.getenv("GA_RAG_TRACE_DIR", BASE_DIR / "logs" / "traces"))
LOG_DIR.mkdir(parents=True, exist_ok=True)
_TRACE = ContextVar("agriculture_trace_id", default=None)
_PARENT = ContextVar("agriculture_parent_span", default=None)
try:
    from opentelemetry import trace as _otel_trace
    _OTEL = _otel_trace.get_tracer("ga-rag")
except ImportError:
    _OTEL = None


@contextmanager
def trace_scope(trace_id: str | None = None):
    """Create an isolated execution trace; HTTP assigns its own ID, not user input."""
    token = _TRACE.set(trace_id or uuid.uuid4().hex)
    parent = _PARENT.set(None)
    try:
        yield _TRACE.get()
    finally:
        _PARENT.reset(parent)
        _TRACE.reset(token)


def current_trace_id() -> str | None:
    """Return this execution's trace ID for response and evaluation correlation."""
    return _TRACE.get()


class Span:
    """One timed stage; attributes must contain safe metadata, not private text."""

    def __init__(self, name: str, attrs: dict | None = None):
        self.name = name
        self.attrs = dict(attrs or {})
        self.trace_id = _TRACE.get() or os.getenv("GA_RAG_TRACE_ID") or uuid.uuid4().hex
        self.span_id = uuid.uuid4().hex[:16]
        self.parent_span_id = _PARENT.get()
        self.t0 = time.monotonic()
        self.status = "ok"
        self._done = False

    def set(self, key: str, value):
        """Add a caller-approved metadata attribute."""
        self.attrs[key] = value

    def _write(self):
        rec = {"trace_id": self.trace_id, "span_id": self.span_id,
               "parent_span_id": self.parent_span_id, "span": self.name,
               "status": self.status, "t_ms": round((time.monotonic() - self.t0) * 1000, 1),
               "attrs": self.attrs}
        try:
            with open(LOG_DIR / "trace.jsonl", "a", encoding="utf-8") as target:
                target.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass

    def done(self):
        """Finalize once, retaining the original public return value."""
        if not self._done:
            self._write()
            self._done = True
        return self.attrs


@contextmanager
def span(name: str, attrs: dict | None = None):
    """Record successful and failed spans identically with and without OTel."""
    stage = Span(name, attrs)
    trace_token = _TRACE.set(stage.trace_id)
    parent_token = _PARENT.set(stage.span_id)
    try:
        if _OTEL is not None:
            with _OTEL.start_as_current_span(name, attributes={k: str(v) for k, v in stage.attrs.items()},
                                            record_exception=False, set_status_on_exception=False):
                yield stage
        else:
            yield stage
    except BaseException as exc:
        stage.status = "error"
        stage.set("error_type", type(exc).__name__)
        raise
    finally:
        stage.done()
        _PARENT.reset(parent_token)
        _TRACE.reset(trace_token)


def get_trace_path() -> Path:
    """Return the local portable trace export path."""
    return LOG_DIR / "trace.jsonl"
