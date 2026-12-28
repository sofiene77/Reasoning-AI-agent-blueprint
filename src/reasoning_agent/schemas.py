"""Strict, JSON-serializable domain schemas shared by every adapter."""

from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from typing import Annotated, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

_TOOL_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
_SAFE_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,128}$"
_ERROR_CODE_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
_SHA256_PATTERN = r"^[0-9a-f]{64}$"
_SAFE_PATH_PART = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

ToolName = Annotated[str, Field(pattern=_TOOL_NAME_PATTERN)]
SafeId = Annotated[str, Field(pattern=_SAFE_ID_PATTERN)]
ErrorCode = Annotated[str, Field(pattern=_ERROR_CODE_PATTERN)]
Sha256Digest = Annotated[str, Field(pattern=_SHA256_PATTERN)]


class StrictModel(BaseModel):
    """Immutable, extra-forbidding, strict base model with non-leaking validation errors."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        validate_default=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    DENIED = "denied"


class StopReason(StrEnum):
    FINAL_ANSWER = "final_answer"
    MAX_STEPS = "max_steps"
    WALL_CLOCK_BUDGET = "wall_clock_budget"
    TOOL_CALL_BUDGET = "tool_call_budget"
    TOKEN_BUDGET = "token_budget"  # noqa: S105 - enum label, not a credential
    REFLECTION_LIMIT = "reflection_limit"
    REFLECTION_ERROR = "reflection_error"
    INVALID_OUTPUT = "invalid_output"
    LLM_ERROR = "llm_error"
    CHECKPOINT_ERROR = "checkpoint_error"


class StepKind(StrEnum):
    MODEL = "model"
    REFLECTION = "reflection"
    MEMORY = "memory"
    SYSTEM = "system"


class PayloadKind(StrEnum):
    OBJECT = "object"
    ARRAY = "array"
    SCALAR = "scalar"
    NULL = "null"


class MemoryKind(StrEnum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class TokenUsage(StrictModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def plus(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class ToolCall(StrictModel):
    id: SafeId
    name: ToolName
    arguments: dict[str, JsonValue] = Field(default_factory=dict, max_length=128)


class ToolMetadata(StrictModel):
    read_only: bool = True
    idempotent: bool = True
    requires_approval: bool = False
    timeout_seconds: float = Field(default=10.0, gt=0, le=300)
    max_retries: int = Field(default=0, ge=0, le=5)
    max_output_bytes: int = Field(default=32_768, ge=256, le=1_048_576)

    @model_validator(mode="after")
    def validate_safety_invariants(self) -> ToolMetadata:
        if not self.read_only and not self.idempotent and not self.requires_approval:
            raise ValueError("non-idempotent side-effecting tools must require approval")
        if self.max_retries > 0 and (not self.read_only or not self.idempotent):
            raise ValueError("automatic retries are only allowed for read-only, idempotent tools")
        return self


class ToolSpec(StrictModel):
    name: ToolName
    description: str = Field(min_length=1, max_length=4_000)
    input_schema: dict[str, JsonValue]
    metadata: ToolMetadata = Field(default_factory=ToolMetadata)


class ToolContext(StrictModel):
    run_id: SafeId
    tool_call_id: SafeId
    idempotency_key: Sha256Digest
    depth: int = Field(default=0, ge=0, le=16)


class FieldIssue(StrictModel):
    path: str = Field(min_length=1, max_length=200)
    type: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")


class ToolError(StrictModel):
    code: ErrorCode
    message: str = Field(min_length=1, max_length=500)
    retryable: bool = False
    issues: tuple[FieldIssue, ...] = Field(default=(), max_length=16)


class ToolResult(StrictModel):
    tool_call_id: SafeId
    tool_name: ToolName
    status: ToolStatus
    output: dict[str, JsonValue] | None = None
    error: ToolError | None = None
    duration_ms: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_status_payload(self) -> ToolResult:
        if self.status is ToolStatus.OK:
            if self.output is None or self.error is not None:
                raise ValueError("ok tool results require output and forbid error")
        elif self.error is None or self.output is not None:
            raise ValueError("non-ok tool results require error and forbid output")
        return self


class LLMMessage(StrictModel):
    role: MessageRole
    content: str | None = Field(default=None, max_length=2_000_000)
    tool_calls: tuple[ToolCall, ...] = Field(default=(), max_length=64)
    tool_call_id: SafeId | None = None
    name: ToolName | None = None

    @model_validator(mode="after")
    def validate_role_shape(self) -> LLMMessage:
        if self.role is MessageRole.TOOL:
            if self.content is None or self.tool_call_id is None or self.tool_calls:
                raise ValueError("tool messages require content and tool_call_id and no tool_calls")
            return self
        if self.tool_call_id is not None or self.name is not None:
            raise ValueError("tool_call_id and name are only valid on tool messages")
        if self.role is not MessageRole.ASSISTANT and self.tool_calls:
            raise ValueError("only assistant messages may contain tool_calls")
        if self.content is None and not self.tool_calls:
            raise ValueError("messages without tool_calls require content")
        return self


class LLMRequest(StrictModel):
    model: str = Field(min_length=1, max_length=200)
    messages: tuple[LLMMessage, ...] = Field(min_length=1)
    tools: tuple[ToolSpec, ...] = Field(default=(), max_length=128)
    output_schema: dict[str, JsonValue]
    temperature: float = Field(default=0.0, ge=0, le=2)


class LLMResponse(StrictModel):
    model: str = Field(min_length=1, max_length=200)
    content: str | None = Field(default=None, max_length=2_000_000)
    tool_calls: tuple[ToolCall, ...] = Field(default=(), max_length=64)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def validate_response_shape(self) -> LLMResponse:
        if not self.tool_calls and (self.content is None or not self.content.strip()):
            raise ValueError("response without tool_calls must contain non-empty content")
        return self


class FinalAnswer(StrictModel):
    answer: str = Field(min_length=1, max_length=50_000)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class AgentInput(StrictModel):
    prompt: str = Field(min_length=1, max_length=32_000)
    run_id: SafeId = Field(default_factory=lambda: uuid4().hex)
    context: dict[str, JsonValue] = Field(default_factory=dict, max_length=32)
    # resume=True is idempotent: continue from a saved snapshot if one exists, else start fresh.
    resume: bool = False


class PayloadSummary(StrictModel):
    """Structural payload metadata only: never values, raw text, or dictionary keys."""

    kind: PayloadKind
    byte_count: int = Field(ge=0)
    item_count: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_item_count(self) -> PayloadSummary:
        container = self.kind in (PayloadKind.OBJECT, PayloadKind.ARRAY)
        if container != (self.item_count is not None):
            raise ValueError("item_count is required for containers and forbidden for scalars")
        return self


class ToolEvent(StrictModel):
    tool_call_id: SafeId
    tool_name: ToolName
    status: ToolStatus
    duration_ms: int = Field(ge=0)
    input_summary: PayloadSummary
    output_summary: PayloadSummary
    error_code: ErrorCode | None = None

    @model_validator(mode="after")
    def validate_error_code(self) -> ToolEvent:
        if (self.status is ToolStatus.OK) == (self.error_code is not None):
            raise ValueError("error_code must be present exactly when status is not ok")
        return self


class ReasoningStep(StrictModel):
    index: int = Field(ge=0)
    iteration: int = Field(ge=0)
    kind: StepKind
    decision: ErrorCode
    summary: str = Field(min_length=1, max_length=500)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    duration_ms: int = Field(ge=0)
    tool_events: tuple[ToolEvent, ...] = Field(default=(), max_length=64)


class ReasoningTrace(StrictModel):
    """Structured operational trace; deliberately separate from ``FinalAnswer.answer``."""

    run_id: SafeId
    steps: tuple[ReasoningStep, ...] = Field(default=(), max_length=512)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    stop_reason: StopReason | None = None
    duration_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_step_indexes(self) -> ReasoningTrace:
        if any(step.index != position for position, step in enumerate(self.steps)):
            raise ValueError("trace step indexes must be contiguous starting at zero")
        return self


class ApprovalDecision(StrictModel):
    approved: bool
    reason: str | None = Field(default=None, max_length=2_000)


class Reflection(StrictModel):
    approved: bool
    feedback: str = Field(default="", max_length=4_000)
    usage: TokenUsage = Field(default_factory=TokenUsage)

    @model_validator(mode="after")
    def rejection_requires_feedback(self) -> Reflection:
        if not self.approved and not self.feedback.strip():
            raise ValueError("rejected candidates require actionable feedback")
        return self


class MemoryItem(StrictModel):
    id: SafeId
    kind: MemoryKind
    content: str = Field(min_length=1, max_length=16_000)
    metadata: dict[str, JsonValue] = Field(default_factory=dict, max_length=32)


class MemoryMatch(StrictModel):
    item: MemoryItem
    score: float = Field(ge=0.0, le=1.0)


class Checkpoint(StrictModel):
    schema_version: int = Field(default=1, ge=1, le=1)
    run_id: SafeId
    input_digest: Sha256Digest
    iteration: int = Field(ge=0)
    tool_calls_used: int = Field(ge=0)
    reflections_used: int = Field(ge=0)
    invalid_outputs: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    messages: tuple[LLMMessage, ...] = Field(min_length=2)
    trace: ReasoningTrace
    stop_reason: StopReason | None = None
    final_answer: FinalAnswer | None = None

    @model_validator(mode="after")
    def validate_terminal_state(self) -> Checkpoint:
        if self.trace.run_id != self.run_id or self.trace.stop_reason is not self.stop_reason:
            raise ValueError("checkpoint and trace run_id/stop_reason must match")
        if (self.stop_reason is StopReason.FINAL_ANSWER) != (self.final_answer is not None):
            raise ValueError("final_answer is present exactly when stop_reason is final_answer")
        return self


class AgentResult(StrictModel):
    run_id: SafeId
    stop_reason: StopReason
    iterations: int = Field(default=0, ge=0)
    tool_calls_used: int = Field(default=0, ge=0)
    final_answer: FinalAnswer | None = None
    trace: ReasoningTrace
    resumed_from_checkpoint: bool = False

    @model_validator(mode="after")
    def validate_terminal_result(self) -> AgentResult:
        if self.trace.run_id != self.run_id or self.trace.stop_reason is not self.stop_reason:
            raise ValueError("result and trace run_id/stop_reason must match")
        if (self.stop_reason is StopReason.FINAL_ANSWER) != (self.final_answer is not None):
            raise ValueError("final_answer is present exactly when stop_reason is final_answer")
        return self


class DelegationTask(StrictModel):
    task: str = Field(min_length=1, max_length=32_000)
    context: dict[str, JsonValue] = Field(default_factory=dict, max_length=32)


class DelegationResult(StrictModel):
    completed: bool
    answer: str = Field(min_length=1, max_length=50_000)


class EvalCase(StrictModel):
    id: SafeId
    input: AgentInput
    expected_answer: str | None = Field(default=None, min_length=1, max_length=50_000)
    expected_tools: tuple[ToolName, ...] = Field(default=(), max_length=32)


class Score(StrictModel):
    name: ErrorCode
    value: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(default=1.0, ge=0.0, le=1.0)
    passed: bool

    @model_validator(mode="after")
    def validate_passed(self) -> Score:
        if self.passed != (self.value >= self.threshold):
            raise ValueError("passed must equal value >= threshold")
        return self


def input_fingerprint(request: AgentInput) -> str:
    canonical = json.dumps(
        {"prompt": request.prompt, "context": request.context},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def summarize_payload(value: object) -> PayloadSummary:
    try:
        size = len(
            json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
                "utf-8"
            )
        )
    except (TypeError, ValueError):
        size = len(b'"<non-json>"')
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        return PayloadSummary(kind=PayloadKind.OBJECT, byte_count=size, item_count=len(mapping))
    if isinstance(value, list):
        items = cast("list[object]", value)
        return PayloadSummary(kind=PayloadKind.ARRAY, byte_count=size, item_count=len(items))
    if isinstance(value, tuple):
        values = cast("tuple[object, ...]", value)
        return PayloadSummary(kind=PayloadKind.ARRAY, byte_count=size, item_count=len(values))
    if value is None:
        return PayloadSummary(kind=PayloadKind.NULL, byte_count=4, item_count=None)
    return PayloadSummary(kind=PayloadKind.SCALAR, byte_count=size, item_count=None)


def validation_issues(exc: ValidationError, *, limit: int = 8) -> tuple[FieldIssue, ...]:
    """Extract locations/types only; Pydantic's raw ``input`` and ``ctx`` are never exposed."""
    issues: list[FieldIssue] = []
    for detail in exc.errors(include_url=False, include_input=False, include_context=False)[:limit]:
        parts: list[str] = []
        loc = detail["loc"]
        for part in loc[:8]:
            if isinstance(part, int):
                parts.append(str(part))
            elif _SAFE_PATH_PART.fullmatch(part):
                parts.append(part)
            else:
                parts.append("*")
        issue_type = detail["type"]
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", issue_type) is None:
            issue_type = "invalid_value"
        issues.append(FieldIssue(path=".".join(parts) or "$", type=issue_type))
    return tuple(issues)
