from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from reasoning_agent.config import Settings
from reasoning_agent.schemas import (
    AgentInput,
    PayloadKind,
    ToolCall,
    ToolError,
    ToolMetadata,
    ToolResult,
    ToolStatus,
    summarize_payload,
)
from reasoning_agent.tools.calculator import CalculatorTool


def test_settings_load_env_prefix_and_secret_str(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_LLM_API_KEY", "env-secret-key-123456")
    monkeypatch.setenv("AGENT_AGENT_MAX_STEPS", "11")
    monkeypatch.setenv("AGENT_AGENT_REQUIRE_APPROVAL_FOR_WRITES", "true")

    settings = Settings(_env_file=None)
    assert settings.agent_max_steps == 11
    assert settings.agent_require_approval_for_writes is True
    assert settings.llm_api_key.get_secret_value() == "env-secret-key-123456"
    assert "env-secret-key-123456" not in repr(settings)
    assert "env-secret-key-123456" not in settings.model_dump_json()


def test_settings_fail_fast_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENT_LLM_API_KEY", raising=False)
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)
    assert "llm_api_key" in str(exc_info.value)


def test_validation_errors_hide_input_values() -> None:
    canary = "sk-live-super-secret-abcdef123456"
    with pytest.raises(ValidationError) as exc_info:
        AgentInput.model_validate({"prompt": "hello", "unexpected_field": canary})
    message = str(exc_info.value)
    assert canary not in message
    assert "extra_forbidden" in message

    with pytest.raises(ValidationError) as timeout_exc:
        Settings(
            _env_file=None,
            llm_api_key=SecretStr(canary),
            llm_timeout_seconds=1.0,
            llm_connect_timeout_seconds=5.0,
        )
    assert canary not in str(timeout_exc.value)


@pytest.mark.parametrize(
    "metadata_kwargs",
    [
        {"read_only": False, "idempotent": False, "requires_approval": False},
        {"read_only": False, "idempotent": True, "requires_approval": False, "max_retries": 2},
        {"read_only": True, "idempotent": False, "requires_approval": False, "max_retries": 1},
    ],
)
def test_tool_metadata_rejects_unsafe_policy(metadata_kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ToolMetadata.model_validate(metadata_kwargs)


def test_strict_types_and_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        ToolCall.model_validate({"id": "call_1", "name": "calculator", "arguments": [], "x": 1})
    with pytest.raises(ValidationError):
        ToolMetadata.model_validate({"timeout_seconds": "5"})
    with pytest.raises(ValidationError):
        ToolCall.model_validate({"id": "call 1 with spaces", "name": "calculator"})


def test_tool_result_status_payload_invariant() -> None:
    with pytest.raises(ValidationError):
        ToolResult(tool_call_id="call_1", tool_name="calculator", status=ToolStatus.OK)
    with pytest.raises(ValidationError):
        ToolResult(
            tool_call_id="call_1",
            tool_name="calculator",
            status=ToolStatus.ERROR,
            error=ToolError(code="bad_input", message="bad"),
            output={"value": 1},
        )


def test_payload_summary_never_contains_values_or_keys() -> None:
    summary = summarize_payload({"email": "alice@example.com", "token": "tok-secret-123"})
    encoded = summary.model_dump_json()
    assert summary.kind is PayloadKind.OBJECT
    assert summary.item_count == 2
    assert summary.byte_count > 0
    assert "email" not in encoded
    assert "alice" not in encoded
    assert "tok-secret" not in encoded


def test_tool_spec_schema_forbids_additional_properties() -> None:
    tool = CalculatorTool()
    assert tool.spec.input_schema.get("additionalProperties") is False
    # Returned specs cannot mutate shared tool metadata/schema.
    tool.spec.input_schema["x_injected"] = True
    assert "x_injected" not in tool.spec.input_schema
