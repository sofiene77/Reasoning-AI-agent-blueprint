from __future__ import annotations

import asyncio
import logging

import pytest
from pydantic import Field
from tests.conftest import tool_call

from reasoning_agent.errors import ToolExecutionError
from reasoning_agent.schemas import StrictModel, ToolContext, ToolMetadata, ToolStatus
from reasoning_agent.tools.base import BaseTool
from reasoning_agent.tools.calculator import CalculatorTool


class OpInput(StrictModel):
    value: int = Field(ge=0, le=10_000)


class OpOutput(StrictModel):
    value: int
    attempts: int


class FlakyOpTool(BaseTool[OpInput, OpOutput]):
    def __init__(
        self,
        *,
        name: str = "flaky_op",
        metadata: ToolMetadata,
        failures_before_success: int = 0,
        retryable_failure: bool = True,
        crash_with_secret: bool = False,
    ) -> None:
        super().__init__(
            name=name,
            description="Test tool with scripted transient failures.",
            input_model=OpInput,
            output_model=OpOutput,
            metadata=metadata,
        )
        self._failures_before_success = failures_before_success
        self._retryable_failure = retryable_failure
        self._crash_with_secret = crash_with_secret
        self.calls = 0
        self.contexts: list[ToolContext] = []

    async def _execute(self, arguments: OpInput, context: ToolContext) -> OpOutput:
        self.calls += 1
        self.contexts.append(context)
        if self._crash_with_secret:
            raise RuntimeError("password=super-secret-pii alice@example.com")
        if self.calls <= self._failures_before_success:
            raise ToolExecutionError(
                code="temporary_upstream",
                message="Temporary upstream failure; safe to retry reads.",
                retryable=self._retryable_failure,
            )
        return OpOutput(value=arguments.value * 2, attempts=self.calls)


class SlowTool(BaseTool[OpInput, OpOutput]):
    def __init__(self) -> None:
        super().__init__(
            name="slow_tool",
            description="Sleeps beyond its tool timeout.",
            input_model=OpInput,
            output_model=OpOutput,
            metadata=ToolMetadata(timeout_seconds=0.02),
        )

    async def _execute(self, arguments: OpInput, context: ToolContext) -> OpOutput:
        del arguments, context
        await asyncio.sleep(1.0)
        return OpOutput(value=1, attempts=1)


class BigOutput(StrictModel):
    payload: str


class BigTool(BaseTool[OpInput, BigOutput]):
    def __init__(self) -> None:
        super().__init__(
            name="big_tool",
            description="Produces output over the byte limit.",
            input_model=OpInput,
            output_model=BigOutput,
            metadata=ToolMetadata(max_output_bytes=256),
        )

    async def _execute(self, arguments: OpInput, context: ToolContext) -> BigOutput:
        del arguments, context
        return BigOutput(payload="x" * 1_000)


def _context() -> ToolContext:
    return ToolContext(
        run_id="run_tools",
        tool_call_id="call_1",
        idempotency_key="a" * 64,
        depth=0,
    )


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14.0),
        ("(2 + 3) * 4", 20.0),
        ("-2 ** 2", -4.0),
        ("7 % 3", 1.0),
        ("7 // 2", 3.0),
        ("+5 - -3", 8.0),
    ],
)
async def test_calculator_valid_expressions(expression: str, expected: float) -> None:
    result = await CalculatorTool().invoke(
        tool_call("calculator", {"expression": expression}), _context()
    )
    assert result.status is ToolStatus.OK
    assert result.output == {"value": expected}


@pytest.mark.parametrize(
    "expression",
    [
        "1 / 0",
        "7 // 0",
        "7 % 0",
        "1 << 2",
        "9e99 ** 2",
        "2 ** 100",
        "__import__('os').system('echo pwned')",
        "True + 1",
        "[1, 2]",
        "password=secret-canary-123",
        "-" * 20 + "1",
        "9" * 200 + " ** 2",
    ],
)
async def test_calculator_rejects_unsafe_or_invalid_expressions(expression: str) -> None:
    result = await CalculatorTool().invoke(
        tool_call("calculator", {"expression": expression}), _context()
    )
    assert result.status is ToolStatus.ERROR
    assert result.error is not None
    assert "secret-canary" not in result.model_dump_json()
    assert expression not in result.model_dump_json()


async def test_tool_validation_errors_do_not_echo_argument_values() -> None:
    secret_value = "ssn-123-45-6789-secret"
    result = await CalculatorTool().invoke(
        tool_call("calculator", {"expression": "2+2", "ssn_field": secret_value}),
        _context(),
    )
    assert result.status is ToolStatus.ERROR
    assert result.error is not None
    assert result.error.code == "validation_error"
    assert result.error.issues[0].path == "ssn_field"
    assert result.error.issues[0].type == "extra_forbidden"
    assert secret_value not in result.model_dump_json()


async def test_read_only_idempotent_tool_retries_transient_errors() -> None:
    tool = FlakyOpTool(
        metadata=ToolMetadata(read_only=True, idempotent=True, max_retries=2),
        failures_before_success=2,
    )
    result = await tool.invoke(tool_call("flaky_op", {"value": 5}), _context())
    assert result.status is ToolStatus.OK
    assert result.output == {"value": 10, "attempts": 3}
    assert tool.calls == 3
    assert len(tool.contexts[0].idempotency_key) == 64


async def test_side_effecting_tool_never_auto_retries_even_if_error_says_retryable() -> None:
    tool = FlakyOpTool(
        name="side_effect_op",
        metadata=ToolMetadata(
            read_only=False, idempotent=False, requires_approval=True, max_retries=0
        ),
        failures_before_success=5,
        retryable_failure=True,
    )
    result = await tool.invoke(tool_call("side_effect_op", {"value": 5}), _context())
    assert result.status is ToolStatus.ERROR
    assert result.error is not None
    assert result.error.retryable is True
    assert tool.calls == 1


async def test_unexpected_tool_exception_is_sanitized(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tool = FlakyOpTool(
        metadata=ToolMetadata(read_only=True, idempotent=True),
        crash_with_secret=True,
    )
    with caplog.at_level(logging.WARNING, logger="reasoning_agent"):
        result = await tool.invoke(tool_call("flaky_op", {"value": 1}), _context())
    assert result.error is not None
    assert result.error.code == "internal_error"
    assert "super-secret-pii" not in result.model_dump_json()
    assert "super-secret-pii" not in caplog.text
    assert "alice@example.com" not in caplog.text
    assert any(getattr(record, "error_type", None) == "RuntimeError" for record in caplog.records)


async def test_tool_name_mismatch_is_rejected_without_execution() -> None:
    tool = CalculatorTool()
    result = await tool.invoke(tool_call("other_tool", {"expression": "1+1"}), _context())
    assert result.error is not None and result.error.code == "tool_name_mismatch"


async def test_tool_timeout_and_output_size_limits_become_structured_errors() -> None:
    timeout_result = await SlowTool().invoke(tool_call("slow_tool", {"value": 1}), _context())
    assert timeout_result.error is not None
    assert timeout_result.error.code == "timeout"

    big_result = await BigTool().invoke(tool_call("big_tool", {"value": 1}), _context())
    assert big_result.error is not None
    assert big_result.error.code == "output_too_large"
