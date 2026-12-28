"""Tool base class, retry/timeout policy, structured errors, and name registry."""

from __future__ import annotations

import asyncio
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import cast

from pydantic import BaseModel, JsonValue, ValidationError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from reasoning_agent.errors import ToolExecutionError
from reasoning_agent.observability import get_logger, redact_text
from reasoning_agent.ports import Tool
from reasoning_agent.schemas import (
    FieldIssue,
    ToolCall,
    ToolContext,
    ToolError,
    ToolMetadata,
    ToolResult,
    ToolSpec,
    ToolStatus,
    validation_issues,
)


class _OutputTooLargeError(Exception):
    pass


def _is_retryable_tool_error(exc: BaseException) -> bool:
    return isinstance(exc, ToolExecutionError) and exc.retryable


def error_tool_result(
    call: ToolCall,
    *,
    code: str,
    message: str,
    status: ToolStatus = ToolStatus.ERROR,
    retryable: bool = False,
    issues: tuple[FieldIssue, ...] = (),
    duration_ms: int = 0,
) -> ToolResult:
    return ToolResult(
        tool_call_id=call.id,
        tool_name=call.name,
        status=status,
        error=ToolError(
            code=code,
            message=redact_text(message),
            retryable=retryable,
            issues=issues,
        ),
        duration_ms=duration_ms,
    )


class BaseTool[InputT: BaseModel, OutputT: BaseModel](ABC):
    """Implements schema validation, timeouts, safe retries, and output bounds once."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        input_model: type[InputT],
        output_model: type[OutputT],
        metadata: ToolMetadata,
    ) -> None:
        self.input_model = input_model
        self.output_model = output_model
        schema = cast("dict[str, JsonValue]", input_model.model_json_schema())
        self._spec = ToolSpec(
            name=name,
            description=description,
            input_schema=schema,
            metadata=metadata,
        )

    @property
    def spec(self) -> ToolSpec:
        # Prevent callers from mutating the shared input schema dict across runs.
        return self._spec.model_copy(deep=True)

    async def invoke(self, call: ToolCall, context: ToolContext) -> ToolResult:
        started = time.monotonic()
        metadata = self._spec.metadata
        if call.name != self._spec.name:
            return self._finish_error(
                call,
                started,
                code="tool_name_mismatch",
                message="Tool call name does not match the target tool.",
            )
        try:
            arguments = self.input_model.model_validate(call.arguments)
        except ValidationError as exc:
            return self._finish_error(
                call,
                started,
                code="validation_error",
                message="Tool arguments failed schema validation.",
                issues=validation_issues(exc),
            )

        try:
            async with asyncio.timeout(metadata.timeout_seconds):
                raw_output = await self._execute_with_retries(arguments, context)
                output = self.output_model.model_validate(raw_output)
                dumped = cast("dict[str, JsonValue]", output.model_dump(mode="json"))
                size = len(
                    json.dumps(
                        dumped, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                    ).encode("utf-8")
                )
                if size > metadata.max_output_bytes:
                    raise _OutputTooLargeError
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            return self._finish_error(
                call,
                started,
                code="timeout",
                message="Tool timed out before completing.",
                retryable=metadata.read_only and metadata.idempotent,
            )
        except _OutputTooLargeError:
            return self._finish_error(
                call,
                started,
                code="output_too_large",
                message="Tool output exceeded the configured size limit.",
            )
        except ToolExecutionError as exc:
            return self._finish_error(
                call,
                started,
                code=exc.code,
                message=exc.message,
                retryable=exc.retryable,
            )
        except Exception as exc:
            # Never log exception strings: URLs/messages can carry credentials or PII.
            get_logger().warning(
                "tool_unexpected_error",
                extra={
                    "run_id": context.run_id,
                    "tool_name": self._spec.name,
                    "error_type": type(exc).__name__,
                    "status": ToolStatus.ERROR.value,
                },
            )
            return self._finish_error(
                call,
                started,
                code="internal_error",
                message="Tool failed with an internal error.",
            )

        elapsed_ms = max(0, int((time.monotonic() - started) * 1_000))
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            status=ToolStatus.OK,
            output=dumped,
            duration_ms=elapsed_ms,
        )

    async def _execute_with_retries(self, arguments: InputT, context: ToolContext) -> OutputT:
        metadata = self._spec.metadata
        # Defense-in-depth: metadata validation already forbids this configuration.
        if metadata.max_retries == 0 or not (metadata.read_only and metadata.idempotent):
            return await self._execute(arguments, context)

        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_is_retryable_tool_error),
            stop=stop_after_attempt(metadata.max_retries + 1),
            wait=wait_exponential_jitter(multiplier=0.05, max=1.0, jitter=0.05),
            reraise=True,
        ):
            with attempt:
                return await self._execute(arguments, context)
        raise ToolExecutionError(  # Unreachable: AsyncRetrying yields or reraises.
            code="tool_retry_exhausted", message="Tool retry budget was exhausted.", retryable=False
        )

    def _finish_error(
        self,
        call: ToolCall,
        started: float,
        *,
        code: str,
        message: str,
        retryable: bool = False,
        issues: tuple[FieldIssue, ...] = (),
    ) -> ToolResult:
        elapsed_ms = max(0, int((time.monotonic() - started) * 1_000))
        return error_tool_result(
            call,
            code=code,
            message=message,
            retryable=retryable,
            issues=issues,
            duration_ms=elapsed_ms,
        )

    @abstractmethod
    async def _execute(self, arguments: InputT, context: ToolContext) -> OutputT:
        """Implement domain logic; raise ``ToolExecutionError`` for expected domain failures."""


class ToolRegistry:
    """Immutable-by-convention lookup of uniquely named tools for a run."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        mapping: dict[str, Tool] = {}
        for tool in tools:
            name = tool.spec.name
            if name in mapping:
                raise ValueError(f"duplicate tool name: {name}")
            mapping[name] = tool
        self._tools = mapping

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(tool.spec for tool in self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
