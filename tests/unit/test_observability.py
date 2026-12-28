from __future__ import annotations

import json
import logging
import sys

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from tests.conftest import ScriptedLLM, final_response, make_settings, tool_call, tool_response

from reasoning_agent.agent.loop import ReasoningAgent
from reasoning_agent.observability import (
    NoOpTracer,
    OpenTelemetryTracer,
    SafeJsonFormatter,
    build_tracer,
    configure_logging,
    redact_text,
    span_scope,
)
from reasoning_agent.schemas import AgentInput, StopReason
from reasoning_agent.tools.calculator import CalculatorTool


def test_redact_text_strips_common_secret_shapes() -> None:
    raw = (
        "Contact alice@example.com Bearer tok_live_abcdef123456 "
        "sk-abcdef123456789 password=hunter2 api_key: xyz-secret"
    )
    cleaned = redact_text(raw)
    assert "alice@example.com" not in cleaned
    assert "tok_live_abcdef123456" not in cleaned
    assert "sk-abcdef123456789" not in cleaned
    assert "hunter2" not in cleaned
    assert "xyz-secret" not in cleaned


def test_safe_json_formatter_whitelists_extras_and_drops_tracebacks() -> None:
    formatter = SafeJsonFormatter()
    try:
        raise RuntimeError("traceback-secret-token sk-1234567890abcdefghij alice@example.com")
    except RuntimeError:
        record = logging.LogRecord(
            name="reasoning_agent.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="failed for user@example.com password=supersecret",
            args=(),
            exc_info=sys.exc_info(),
        )
    record.__dict__.update(
        {
            "run_id": "run_safe_1",
            "error_type": "RuntimeError",
            "duration_ms": 42,
            "ssn": "123-45-6789-secret",
            "prompt": "user private prompt text",
        }
    )

    formatted = formatter.format(record)
    payload = json.loads(formatted)
    assert set(payload) <= {
        "timestamp",
        "level",
        "logger",
        "message",
        "run_id",
        "error_type",
        "duration_ms",
    }
    assert payload["run_id"] == "run_safe_1"
    assert payload["error_type"] == "RuntimeError"
    assert payload["duration_ms"] == 42
    assert "123-45-6789" not in formatted
    assert "user private prompt" not in formatted
    assert "traceback-secret" not in formatted
    assert "sk-1234567890" not in formatted
    assert "user@example.com" not in formatted
    assert "supersecret" not in formatted


def test_configure_logging_installs_managed_handler_and_respects_json_flag() -> None:
    settings = make_settings().model_copy(update={"log_json": True, "log_level": "WARNING"})
    logger = configure_logging(settings)
    assert logger.propagate is False
    assert logger.level == logging.WARNING
    handlers_before = list(logger.handlers)
    assert any(isinstance(h.formatter, SafeJsonFormatter) for h in handlers_before)
    # Calling twice replaces only managed handlers rather than stacking duplicates.
    logger_again = configure_logging(settings)
    managed = [h for h in logger_again.handlers if type(h).__name__ == "_AgentStreamHandler"]
    assert len(managed) == 1

    plain_settings = make_settings().model_copy(update={"log_json": False})
    plain_logger = configure_logging(plain_settings)
    plain_managed = [h for h in plain_logger.handlers if type(h).__name__ == "_AgentStreamHandler"]
    assert len(plain_managed) == 1
    assert not isinstance(plain_managed[0].formatter, SafeJsonFormatter)


def _otel_tracer() -> tuple[OpenTelemetryTracer, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return OpenTelemetryTracer(provider.get_tracer("test")), exporter


async def test_opentelemetry_spans_capture_codes_and_status_without_payloads() -> None:
    tracer, exporter = _otel_tracer()
    canary = "top-secret-tool-input-canary-42"
    llm = ScriptedLLM(
        [
            tool_response(tool_call("calculator", {"expression": canary}, call_id="call_otel_1")),
            tool_response(tool_call("calculator", {"expression": "2 + 3"}, call_id="call_otel_2")),
            # Third turn finishes cleanly.
            final_response("5"),
        ]
    )
    agent = ReasoningAgent(llm=llm, tools=[CalculatorTool()], tracer=tracer)
    result = await agent.run(AgentInput(prompt="otel prompt PII", run_id="run_otel_ok"))
    assert result.stop_reason is StopReason.FINAL_ANSWER

    spans = exporter.get_finished_spans()
    names = [s.name for s in spans]
    assert "agent.run" in names
    assert "agent.llm" in names
    assert "agent.tool" in names

    dumped = json.dumps(
        [
            {
                "attributes": dict(s.attributes or {}),
                "events": [e.name for e in s.events],
            }
            for s in spans
        ]
    )
    assert canary not in dumped
    assert "otel prompt PII" not in dumped
    assert "2 + 3" not in dumped

    error_spans = [s for s in spans if s.status.status_code is StatusCode.ERROR]
    assert len(error_spans) == 1  # The invalid tool call span, not the whole run.
    assert error_spans[0].name == "agent.tool"
    assert error_spans[0].attributes is not None
    assert error_spans[0].attributes.get("error.code") == "domain_error"


def test_otel_span_never_records_raised_exception_details() -> None:
    tracer, exporter = _otel_tracer()
    canary = "exception-canary-secret-sk-abcdef123456"
    with (
        pytest.raises(ValueError),
        span_scope(tracer, "manual.span", {"user.email": "alice@example.com"}),
    ):
        raise ValueError(f"boom {canary}")

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code is StatusCode.UNSET
    assert len(span.events) == 0
    assert span.attributes is not None
    # Initial attributes were redacted by OpenTelemetryTracer.start_span.
    assert "alice@example.com" not in json.dumps(dict(span.attributes))


def test_otel_span_sanitizes_attribute_keys_and_error_codes() -> None:
    tracer, exporter = _otel_tracer()
    span = tracer.start_span("sanitized", {"bad key with spaces": "password=secret123"})
    span.set_attribute("tool.name", "calculator")
    span.record_error("Bad Code With Spaces!!")
    span.end()
    span.end()  # Idempotent.

    exported = exporter.get_finished_spans()[0]
    assert exported.attributes is not None
    assert exported.attributes["tool.name"] == "calculator"
    assert exported.attributes["error.code"] == "unspecified_error"
    assert "secret123" not in json.dumps(dict(exported.attributes))


def test_build_tracer_defaults_to_noop_and_builds_sdk_when_enabled() -> None:
    off = build_tracer(make_settings())
    assert isinstance(off, NoOpTracer)

    settings_on = make_settings().model_copy(update={"otel_enabled": True})
    on = build_tracer(settings_on)
    assert isinstance(on, OpenTelemetryTracer)
    on.shutdown()

    settings_otlp = make_settings().model_copy(
        update={
            "otel_enabled": True,
            "otel_exporter_endpoint": "http://127.0.0.1:9/v1/traces",
        }
    )
    otlp_tracer = build_tracer(settings_otlp)
    assert isinstance(otlp_tracer, OpenTelemetryTracer)
    otlp_tracer.shutdown()
