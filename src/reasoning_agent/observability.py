"""Safe JSON logging and OpenTelemetry tracing adapters.

Traces and logs deliberately carry structural metadata only (names, counts, codes,
latencies, sizes), never raw model text, tool arguments/results, or exception strings.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime
from typing import TextIO

from opentelemetry import trace as otel_trace
from opentelemetry.trace import StatusCode

from reasoning_agent.config import Settings
from reasoning_agent.ports import Span, SpanValue, Tracer

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+")
_TOKEN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|sk_live_[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{16})\b"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(?P<key>api[_-]?key|password|passwd|secret|token|authorization)\s*[:=]\s*[^\s,;\"']+"
)
_SAFE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_SAFE_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SAFE_EXTRA_FIELDS = frozenset(
    {
        "run_id",
        "tool_name",
        "status",
        "stop_reason",
        "step",
        "iteration",
        "duration_ms",
        "error_code",
        "error_type",
        "attempt",
        "count",
    }
)


def redact_text(text: str) -> str:
    """Best-effort defense-in-depth scrubber; primary policy is never logging raw data."""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _TOKEN_RE.sub("[REDACTED_TOKEN]", cleaned)
    cleaned = _KV_SECRET_RE.sub(lambda m: f"{m.group('key')}=[REDACTED]", cleaned)
    return cleaned[:1_000]


class SafeJsonFormatter(logging.Formatter):
    """Whitelist formatter: unknown ``extra`` fields and traceback text are never emitted."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }
        for key in _SAFE_EXTRA_FIELDS:
            if not hasattr(record, key):
                continue
            value = getattr(record, key)
            if isinstance(value, str):
                payload[key] = redact_text(value)
            elif isinstance(value, (int, float, bool)):
                payload[key] = value
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class _AgentStreamHandler(logging.StreamHandler[TextIO]):
    pass


def configure_logging(settings: Settings) -> logging.Logger:
    logger = logging.getLogger("reasoning_agent")
    logger.setLevel(settings.log_level)
    logger.propagate = False
    for handler in list(logger.handlers):
        if isinstance(handler, _AgentStreamHandler):
            logger.removeHandler(handler)
            handler.close()
    handler = _AgentStreamHandler()
    if settings.log_json:
        handler.setFormatter(SafeJsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    logger.addHandler(handler)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("reasoning_agent")


class _NoOpSpan:
    def set_attribute(self, key: str, value: SpanValue) -> None:
        return None

    def record_error(self, error_code: str) -> None:
        return None

    def end(self) -> None:
        return None


class NoOpTracer:
    """Default zero-overhead tracer."""

    _SPAN = _NoOpSpan()

    def start_span(self, name: str, attributes: Mapping[str, SpanValue] | None = None) -> Span:
        return self._SPAN


class _OpenTelemetrySpan:
    """Owns an entered OTel span context manager so context tokens end in the same task."""

    def __init__(
        self, manager: AbstractContextManager[otel_trace.Span], span: otel_trace.Span
    ) -> None:
        self._manager = manager
        self._span = span
        self._ended = False

    def set_attribute(self, key: str, value: SpanValue) -> None:
        safe_key = key if _SAFE_KEY_RE.fullmatch(key) else "custom.attribute"
        safe_value: SpanValue = redact_text(value) if isinstance(value, str) else value
        self._span.set_attribute(safe_key, safe_value)

    def record_error(self, error_code: str) -> None:
        code = error_code if _SAFE_CODE_RE.fullmatch(error_code) else "unspecified_error"
        self._span.set_attribute("error.code", code)
        self._span.set_status(StatusCode.ERROR)

    def end(self) -> None:
        if self._ended:
            return
        self._ended = True
        # Always exit without exception details: OTel must never serialize exception messages.
        self._manager.__exit__(None, None, None)


class OpenTelemetryTracer:
    """Adapter over an OpenTelemetry tracer with explicit context attachment."""

    def __init__(
        self, tracer: otel_trace.Tracer, *, shutdown_hook: Callable[[], None] | None = None
    ) -> None:
        self._tracer = tracer
        self._shutdown_hook = shutdown_hook

    def start_span(self, name: str, attributes: Mapping[str, SpanValue] | None = None) -> Span:
        safe_attributes: dict[str, SpanValue] | None = None
        if attributes:
            safe_attributes = {
                (key if _SAFE_KEY_RE.fullmatch(key) else "custom.attribute"): (
                    redact_text(value) if isinstance(value, str) else value
                )
                for key, value in attributes.items()
            }
        manager = self._tracer.start_as_current_span(
            name,
            attributes=safe_attributes,
            record_exception=False,
            set_status_on_exception=False,
        )
        span = manager.__enter__()
        return _OpenTelemetrySpan(manager, span)

    def shutdown(self) -> None:
        if self._shutdown_hook is not None:
            self._shutdown_hook()


@contextmanager
def span_scope(
    tracer: Tracer, name: str, attributes: Mapping[str, SpanValue] | None = None
) -> Generator[Span, None, None]:
    span = tracer.start_span(name, attributes)
    try:
        yield span
    finally:
        span.end()


def build_tracer(settings: Settings) -> Tracer:
    """Create a no-op tracer by default or an OTLP-backed SDK tracer when enabled."""
    if not settings.otel_enabled:
        return NoOpTracer()

    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name})
    )
    if settings.otel_exporter_endpoint is not None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(endpoint=str(settings.otel_exporter_endpoint))
        provider.add_span_processor(BatchSpanProcessor(exporter))

    return OpenTelemetryTracer(
        provider.get_tracer("reasoning_agent", instrumenting_library_version="0.1.0"),
        shutdown_hook=provider.shutdown,
    )
