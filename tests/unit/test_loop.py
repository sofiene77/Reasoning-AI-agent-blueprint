from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence

import pytest
from pydantic import Field
from tests.conftest import ScriptedLLM, final_response, tool_call, tool_response

from reasoning_agent.agent.loop import ReasoningAgent
from reasoning_agent.config import Budget
from reasoning_agent.errors import (
    CheckpointConflictError,
    CheckpointMismatchError,
    LLMRateLimitError,
    LLMResponseError,
)
from reasoning_agent.persistence import InMemoryCheckpointer
from reasoning_agent.ports import SpanValue
from reasoning_agent.schemas import (
    AgentInput,
    ApprovalDecision,
    Checkpoint,
    FinalAnswer,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ReasoningTrace,
    Reflection,
    StepKind,
    StopReason,
    StrictModel,
    ToolCall,
    ToolContext,
    ToolMetadata,
    ToolResult,
    ToolSpec,
    ToolStatus,
)
from reasoning_agent.tools.base import BaseTool
from reasoning_agent.tools.calculator import CalculatorInput, CalculatorOutput, CalculatorTool


class _SimulatedProcessCrash(BaseException):
    """Simulates abrupt process death (not Exception/CancelledError) for crash-resume tests."""


class RecordingSpan:
    def __init__(self, name: str, attributes: Mapping[str, SpanValue]) -> None:
        self.name = name
        self.attributes = dict(attributes)
        self.errors: list[str] = []
        self.ended = False

    def set_attribute(self, key: str, value: SpanValue) -> None:
        self.attributes[key] = value

    def record_error(self, error_code: str) -> None:
        self.errors.append(error_code)

    def end(self) -> None:
        self.ended = True


class RecordingTracer:
    def __init__(self) -> None:
        self.spans: list[RecordingSpan] = []

    def start_span(
        self, name: str, attributes: Mapping[str, SpanValue] | None = None
    ) -> RecordingSpan:
        span = RecordingSpan(name, attributes if attributes is not None else {})
        self.spans.append(span)
        return span


class StaticApprovalGate:
    def __init__(self, *, approved: bool = True, crash: bool = False) -> None:
        self._approved = approved
        self._crash = crash
        self.seen: list[tuple[ToolCall, ToolContext]] = []

    async def approve(
        self, call: ToolCall, metadata: ToolMetadata, context: ToolContext
    ) -> ApprovalDecision:
        del metadata
        self.seen.append((call, context))
        if self._crash:
            raise RuntimeError("approval backend secret alice@example.com")
        return ApprovalDecision(
            approved=self._approved, reason="human PII reason: jane@example.com"
        )


class WriteInput(StrictModel):
    text: str = Field(min_length=1, max_length=200)


class WriteOutput(StrictModel):
    written: bool
    length: int


class WriteTool(BaseTool[WriteInput, WriteOutput]):
    def __init__(
        self,
        *,
        name: str = "write_note",
        read_only: bool = False,
        idempotent: bool = True,
        requires_approval: bool = False,
    ) -> None:
        super().__init__(
            name=name,
            description="Test write-capable tool.",
            input_model=WriteInput,
            output_model=WriteOutput,
            metadata=ToolMetadata(
                read_only=read_only,
                idempotent=idempotent,
                requires_approval=requires_approval,
            ),
        )
        self.calls = 0
        self.contexts: list[ToolContext] = []

    async def _execute(self, arguments: WriteInput, context: ToolContext) -> WriteOutput:
        self.calls += 1
        self.contexts.append(context)
        return WriteOutput(written=True, length=len(arguments.text))


class CountingCalculatorTool(CalculatorTool):
    def __init__(self) -> None:
        super().__init__()
        self.executions = 0

    async def _execute(self, arguments: CalculatorInput, context: ToolContext) -> CalculatorOutput:
        self.executions += 1
        return await super()._execute(arguments, context)


class ConcurrencyInput(StrictModel):
    label: str = Field(min_length=1, max_length=32)
    delay_ms: int = Field(ge=1, le=500)


class ConcurrencyOutput(StrictModel):
    label: str


class ConcurrencyTool(BaseTool[ConcurrencyInput, ConcurrencyOutput]):
    def __init__(self) -> None:
        super().__init__(
            name="concurrency_probe",
            description="Tracks peak concurrent executions.",
            input_model=ConcurrencyInput,
            output_model=ConcurrencyOutput,
            metadata=ToolMetadata(read_only=True, idempotent=True),
        )
        self.active = 0
        self.max_active = 0

    async def _execute(
        self, arguments: ConcurrencyInput, context: ToolContext
    ) -> ConcurrencyOutput:
        del context
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(arguments.delay_ms / 1_000)
            return ConcurrencyOutput(label=arguments.label)
        finally:
            self.active -= 1


class BlockingTool(BaseTool[WriteInput, WriteOutput]):
    def __init__(self, entered: asyncio.Event) -> None:
        super().__init__(
            name="blocking_tool",
            description="Blocks until cancelled.",
            input_model=WriteInput,
            output_model=WriteOutput,
            metadata=ToolMetadata(read_only=True, idempotent=True, timeout_seconds=60.0),
        )
        self._entered = entered

    async def _execute(self, arguments: WriteInput, context: ToolContext) -> WriteOutput:
        del arguments, context
        self._entered.set()
        await asyncio.sleep(30)
        return WriteOutput(written=True, length=0)


class BadEnvelopeTool:
    """Custom Tool protocol implementation returning a mismatched envelope."""

    def __init__(self) -> None:
        self._inner = WriteTool(name="custom_echo", read_only=True, idempotent=True)
        self._spec: ToolSpec = self._inner.spec

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    async def invoke(self, call: ToolCall, context: ToolContext) -> ToolResult:
        del context
        return ToolResult(
            tool_call_id="call_other",
            tool_name=call.name,
            status=ToolStatus.OK,
            output={"written": True, "length": 1},
        )


class CrashingTool:
    def __init__(self) -> None:
        self._spec = WriteTool(name="crashing_tool", read_only=True, idempotent=True).spec

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    async def invoke(self, call: ToolCall, context: ToolContext) -> ToolResult:
        del call, context
        raise RuntimeError("adapter crash carrying password=hunter2-secret")


class ScriptedReflector:
    def __init__(self, reviews: Sequence[Reflection | BaseException]) -> None:
        self._reviews = list(reviews)
        self.calls = 0
        self.seen_traces: list[ReasoningTrace] = []

    async def review(
        self, request: AgentInput, candidate: FinalAnswer, trace: ReasoningTrace
    ) -> Reflection:
        del request, candidate
        self.seen_traces.append(trace)
        index = self.calls
        self.calls += 1
        if index >= len(self._reviews):
            raise RuntimeError("unexpected extra review")
        item = self._reviews[index]
        if isinstance(item, BaseException):
            raise item
        return item


class FlakyCheckpointer:
    def __init__(self, inner: InMemoryCheckpointer) -> None:
        self._inner = inner
        self.fail_at_call: int | None = None
        self.save_calls = 0

    async def load(self, run_id: str) -> Checkpoint | None:
        return await self._inner.load(run_id)

    async def save(self, checkpoint: Checkpoint) -> None:
        self.save_calls += 1
        if self.fail_at_call is not None and self.save_calls == self.fail_at_call:
            raise RuntimeError("disk failure with secret path /home/alice/token.txt")
        await self._inner.save(checkpoint)


def _tool_results(request: LLMRequest) -> list[ToolResult]:
    return [
        ToolResult.model_validate_json(message.content)
        for message in request.messages
        if message.role is MessageRole.TOOL and message.content is not None
    ]


def _assert_not_in_trace(trace: ReasoningTrace, *forbidden: str) -> None:
    serialized = trace.model_dump_json()
    for value in forbidden:
        assert value not in serialized


async def test_minimal_final_answer_separates_trace_from_answer() -> None:
    secret_email = "alice.private@example.com"
    answer_text = f"Contact {secret_email} with reference ZEBRA-991"
    llm = ScriptedLLM([final_response(answer_text, confidence=0.9)])
    tracer = RecordingTracer()
    agent = ReasoningAgent(llm=llm, tracer=tracer)

    result = await agent.run(AgentInput(prompt="Find alice's contact", run_id="run_minimal"))

    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert result.final_answer is not None
    assert result.final_answer.answer == answer_text
    assert result.final_answer.confidence == 0.9
    assert result.trace.stop_reason is StopReason.FINAL_ANSWER
    assert result.iterations == 1
    _assert_not_in_trace(result.trace, secret_email, "ZEBRA-991", "Find alice")
    all_span_data = repr([(s.name, s.attributes, s.errors) for s in tracer.spans])
    assert secret_email not in all_span_data
    assert "Find alice" not in all_span_data
    assert all(s.ended for s in tracer.spans)


async def test_tool_loop_dispatches_and_keeps_payloads_out_of_trace() -> None:
    llm = ScriptedLLM(
        [
            tool_response(tool_call("calculator", {"expression": "6 * 7"}, call_id="call_calc")),
            final_response("42"),
        ]
    )
    agent = ReasoningAgent(llm=llm, tools=[CalculatorTool()])

    result = await agent.run(AgentInput(prompt="Compute six times seven", run_id="run_calc"))

    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert result.final_answer is not None and result.final_answer.answer == "42"
    assert result.tool_calls_used == 1
    assert len(llm.requests) == 2
    tool_results = _tool_results(llm.requests[1])
    assert len(tool_results) == 1
    assert tool_results[0].status is ToolStatus.OK
    assert tool_results[0].output == {"value": 42.0}

    _assert_not_in_trace(result.trace, "6 * 7", "expression", "Compute six times")
    tool_events = [e for s in result.trace.steps for e in s.tool_events]
    assert len(tool_events) == 1
    assert tool_events[0].tool_name == "calculator"
    assert tool_events[0].input_summary.item_count == 1


async def test_tool_validation_failure_returns_safe_structured_error_to_llm() -> None:
    canary = "123-45-6789-secret-ssn"
    llm = ScriptedLLM(
        [
            tool_response(
                tool_call("calculator", {"expression": "2+2", "ssn": canary}, call_id="call_bad")
            ),
            final_response("could not calculate"),
        ]
    )
    agent = ReasoningAgent(llm=llm, tools=[CalculatorTool()])

    result = await agent.run(AgentInput(prompt="Calculate", run_id="run_validation"))

    assert result.stop_reason is StopReason.FINAL_ANSWER
    tool_results = _tool_results(llm.requests[1])
    assert tool_results[0].error is not None
    assert tool_results[0].error.code == "validation_error"
    assert tool_results[0].error.issues[0].path == "ssn"
    assert canary not in tool_results[0].model_dump_json()
    _assert_not_in_trace(result.trace, canary)


async def test_unknown_tool_is_nonfatal_and_reported_to_model() -> None:
    llm = ScriptedLLM(
        [
            tool_response(tool_call("nonexistent_tool", {"x": 1})),
            final_response("fallback"),
        ]
    )
    agent = ReasoningAgent(llm=llm, tools=[CalculatorTool()])
    result = await agent.run(AgentInput(prompt="Try unknown", run_id="run_unknown"))
    assert result.stop_reason is StopReason.FINAL_ANSWER
    error = _tool_results(llm.requests[1])[0].error
    assert error is not None and error.code == "unknown_tool"


async def test_custom_adapter_exception_does_not_leak_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = ScriptedLLM(
        [
            tool_response(tool_call("crashing_tool", {"text": "hi"})),
            final_response("recovered"),
        ]
    )
    result = await ReasoningAgent(llm=llm, tools=[CrashingTool()]).run(
        AgentInput(prompt="Run crashing adapter", run_id="run_adapter_crash")
    )
    assert result.stop_reason is StopReason.FINAL_ANSWER
    tool_result = _tool_results(llm.requests[1])[0]
    assert tool_result.error is not None and tool_result.error.code == "internal_error"
    assert "hunter2" not in tool_result.model_dump_json()
    assert "hunter2" not in caplog.text


async def test_write_tool_requires_approval_by_default_fail_closed() -> None:
    write_tool = WriteTool()
    llm = ScriptedLLM(
        [
            tool_response(tool_call("write_note", {"text": "hello secret"})),
            final_response("acknowledged denial"),
        ]
    )
    agent = ReasoningAgent(llm=llm, tools=[write_tool])
    result = await agent.run(AgentInput(prompt="Write note", run_id="run_no_gate"))

    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert write_tool.calls == 0
    denied = _tool_results(llm.requests[1])[0]
    assert denied.status is ToolStatus.DENIED
    assert denied.error is not None and denied.error.code == "approval_required"
    _assert_not_in_trace(result.trace, "hello secret")


async def test_approved_write_runs_with_idempotency_context_and_private_reason() -> None:
    write_tool = WriteTool()
    gate = StaticApprovalGate(approved=True)
    llm = ScriptedLLM(
        [
            tool_response(tool_call("write_note", {"text": "private note body"}, call_id="call_w")),
            final_response("written"),
        ]
    )
    agent = ReasoningAgent(llm=llm, tools=[write_tool], approval_gate=gate)
    result = await agent.run(AgentInput(prompt="Write", run_id="run_approved"))

    assert write_tool.calls == 1
    assert _tool_results(llm.requests[1])[0].status is ToolStatus.OK
    assert gate.seen[0][1].idempotency_key == write_tool.contexts[0].idempotency_key
    assert len(write_tool.contexts[0].idempotency_key) == 64
    _assert_not_in_trace(result.trace, "private note body", "jane@example.com")


async def test_rejected_or_failing_approval_gate_fails_closed_without_leaking(
    caplog: pytest.LogCaptureFixture,
) -> None:
    for crash in (False, True):
        write_tool = WriteTool()
        gate = StaticApprovalGate(approved=False, crash=crash)
        llm = ScriptedLLM(
            [
                tool_response(tool_call("write_note", {"text": "blocked content"})),
                final_response("done"),
            ]
        )
        agent = ReasoningAgent(llm=llm, tools=[write_tool], approval_gate=gate)
        result = await agent.run(AgentInput(prompt="Write", run_id=f"run_denied_{int(crash)}"))
        assert write_tool.calls == 0
        denied = _tool_results(llm.requests[1])[0]
        assert denied.status is ToolStatus.DENIED
        assert denied.error is not None
        assert denied.error.code == ("approval_error" if crash else "approval_denied")
        _assert_not_in_trace(result.trace, "alice@example.com")
        assert "alice@example.com" not in caplog.text


async def test_require_approval_for_writes_can_be_relaxed_explicitly() -> None:
    write_tool = WriteTool()
    llm = ScriptedLLM(
        [tool_response(tool_call("write_note", {"text": "allowed"})), final_response("ok")]
    )
    agent = ReasoningAgent(
        llm=llm,
        tools=[write_tool],
        budget=Budget(require_approval_for_writes=False),
    )
    result = await agent.run(AgentInput(prompt="Write", run_id="run_relaxed_policy"))
    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert write_tool.calls == 1


async def test_read_only_tool_with_requires_approval_still_gated() -> None:
    sensitive_read = WriteTool(read_only=True, idempotent=True, requires_approval=True)
    llm = ScriptedLLM(
        [tool_response(tool_call("write_note", {"text": "pii"})), final_response("ok")]
    )
    result = await ReasoningAgent(llm=llm, tools=[sensitive_read]).run(
        AgentInput(prompt="Read", run_id="run_sensitive_read")
    )
    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert sensitive_read.calls == 0


async def test_mismatched_custom_tool_envelope_is_rejected() -> None:
    llm = ScriptedLLM(
        [
            tool_response(tool_call("custom_echo", {"text": "hi"}, call_id="call_expected")),
            final_response("handled"),
        ]
    )
    result = await ReasoningAgent(llm=llm, tools=[BadEnvelopeTool()]).run(
        AgentInput(prompt="Use custom tool", run_id="run_spoof")
    )
    assert result.stop_reason is StopReason.FINAL_ANSWER
    tool_result = _tool_results(llm.requests[1])[0]
    assert tool_result.tool_call_id == "call_expected"
    assert tool_result.error is not None and tool_result.error.code == "tool_protocol_error"


async def test_max_steps_budget_has_explicit_stop_reason() -> None:
    llm = ScriptedLLM(
        [
            tool_response(tool_call("calculator", {"expression": "1+1"}, call_id="c1")),
            tool_response(tool_call("calculator", {"expression": "2+2"}, call_id="c2")),
            tool_response(tool_call("calculator", {"expression": "3+3"}, call_id="c3")),
        ]
    )
    agent = ReasoningAgent(llm=llm, tools=[CalculatorTool()], budget=Budget(max_steps=3))
    result = await agent.run(AgentInput(prompt="Never finish", run_id="run_max_steps"))
    assert result.stop_reason is StopReason.MAX_STEPS
    assert result.final_answer is None
    assert result.iterations == 3
    assert result.trace.stop_reason is StopReason.MAX_STEPS


async def test_tool_call_budget_blocks_entire_batch_and_closes_tool_messages() -> None:
    calculator = CountingCalculatorTool()
    store = InMemoryCheckpointer()
    llm = ScriptedLLM(
        [
            tool_response(
                tool_call("calculator", {"expression": "1+1"}, call_id="c1"),
                tool_call("calculator", {"expression": "2+2"}, call_id="c2"),
            )
        ]
    )
    agent = ReasoningAgent(
        llm=llm,
        tools=[calculator],
        checkpointer=store,
        budget=Budget(max_tool_calls=1, max_steps=5),
    )
    result = await agent.run(AgentInput(prompt="Two calls", run_id="run_tool_budget"))

    assert result.stop_reason is StopReason.TOOL_CALL_BUDGET
    assert calculator.executions == 0
    checkpoint = await store.load("run_tool_budget")
    assert checkpoint is not None and checkpoint.stop_reason is StopReason.TOOL_CALL_BUDGET
    tool_messages = [m for m in checkpoint.messages if m.role is MessageRole.TOOL]
    assert len(tool_messages) == 2
    codes: list[str] = []
    for message in tool_messages:
        assert message.content is not None
        parsed = ToolResult.model_validate_json(message.content)
        assert parsed.error is not None
        codes.append(parsed.error.code)
    assert codes == ["tool_budget_exceeded", "tool_budget_exceeded"]


async def test_token_budget_blocks_tool_execution() -> None:
    calculator = CountingCalculatorTool()
    llm = ScriptedLLM(
        [
            tool_response(
                tool_call("calculator", {"expression": "1+1"}),
                input_tokens=30,
                output_tokens=10,
            )
        ]
    )
    agent = ReasoningAgent(
        llm=llm,
        tools=[calculator],
        budget=Budget(max_total_tokens=20, max_tool_calls=10),
    )
    result = await agent.run(AgentInput(prompt="Expensive", run_id="run_tokens"))
    assert result.stop_reason is StopReason.TOKEN_BUDGET
    assert calculator.executions == 0
    assert result.trace.usage.total_tokens == 40


async def test_wall_clock_budget_bounds_uncooperative_llm() -> None:
    async def handler(request: LLMRequest) -> LLMResponse:
        del request
        await asyncio.sleep(10)
        return final_response("too late")

    llm = ScriptedLLM([handler])
    agent = ReasoningAgent(
        llm=llm,
        budget=Budget(wall_clock_seconds=0.08, step_timeout_seconds=10.0),
    )
    started = time.monotonic()
    result = await agent.run(AgentInput(prompt="Slow", run_id="run_wall_budget"))
    elapsed = time.monotonic() - started

    assert result.stop_reason is StopReason.WALL_CLOCK_BUDGET
    assert result.final_answer is None
    assert elapsed < 1.5


async def test_per_step_timeout_stops_llm_without_consuming_wall_budget() -> None:
    async def slow_llm(request: LLMRequest) -> LLMResponse:
        del request
        await asyncio.sleep(10)
        return final_response("late")

    llm = ScriptedLLM([slow_llm])
    agent = ReasoningAgent(
        llm=llm,
        budget=Budget(wall_clock_seconds=5.0, step_timeout_seconds=0.03),
    )
    result = await agent.run(AgentInput(prompt="Slow", run_id="run_step_timeout"))
    assert result.stop_reason is StopReason.LLM_ERROR
    assert any(step.decision == "llm_timeout" for step in result.trace.steps)


async def test_typed_provider_error_after_retries_stops_cleanly() -> None:
    llm = ScriptedLLM([LLMRateLimitError(429)])
    result = await ReasoningAgent(llm=llm).run(
        AgentInput(prompt="Rate limited", run_id="run_rate_limit")
    )
    assert result.stop_reason is StopReason.LLM_ERROR
    assert result.final_answer is None


async def test_parallel_tools_are_bounded_and_results_stay_ordered() -> None:
    probe = ConcurrencyTool()
    calls = (
        tool_call("concurrency_probe", {"label": "first", "delay_ms": 80}, call_id="call_1"),
        tool_call("concurrency_probe", {"label": "second", "delay_ms": 10}, call_id="call_2"),
        tool_call("concurrency_probe", {"label": "third", "delay_ms": 10}, call_id="call_3"),
        tool_call("concurrency_probe", {"label": "fourth", "delay_ms": 10}, call_id="call_4"),
    )
    llm = ScriptedLLM([tool_response(*calls), final_response("parallel done")])
    agent = ReasoningAgent(llm=llm, tools=[probe], budget=Budget(max_parallel_tools=2, max_steps=4))
    result = await agent.run(AgentInput(prompt="Run parallel", run_id="run_parallel"))

    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert probe.max_active == 2
    tool_results = _tool_results(llm.requests[1])
    assert [r.tool_call_id for r in tool_results] == ["call_1", "call_2", "call_3", "call_4"]
    model_steps = [s for s in result.trace.steps if s.kind is StepKind.MODEL]
    assert [e.tool_call_id for e in model_steps[0].tool_events] == [
        "call_1",
        "call_2",
        "call_3",
        "call_4",
    ]


async def test_reflection_revises_once_then_accepts_without_feedback_in_trace() -> None:
    llm = ScriptedLLM([final_response("draft answer"), final_response("better answer")])
    reflector = ScriptedReflector(
        [
            Reflection(
                approved=False,
                feedback="Add detail for alice@example.com and secret code FEEDBACK-CANARY-1",
            ),
            Reflection(approved=True),
        ]
    )
    agent = ReasoningAgent(llm=llm, reflector=reflector, budget=Budget(max_reflections=1))

    result = await agent.run(AgentInput(prompt="Draft", run_id="run_reflect"))

    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert result.final_answer is not None and result.final_answer.answer == "better answer"
    assert reflector.calls == 2
    assert all(t.steps[-1].decision == "final_candidate" for t in reflector.seen_traces)
    revision_messages = [m.content for m in llm.requests[1].messages if m.role is MessageRole.USER]
    assert any("FEEDBACK-CANARY-1" in (content or "") for content in revision_messages)
    _assert_not_in_trace(result.trace, "FEEDBACK-CANARY-1", "alice@example.com", "draft answer")
    reflection_steps = [s for s in result.trace.steps if s.kind is StepKind.REFLECTION]
    assert len(reflection_steps) == 2


async def test_reflection_limit_and_reflection_failure_are_explicit() -> None:
    rejecting = ScriptedReflector([Reflection(approved=False, feedback="Not good enough")])
    limited = await ReasoningAgent(
        llm=ScriptedLLM([final_response("one shot")]),
        reflector=rejecting,
        budget=Budget(max_reflections=0),
    ).run(AgentInput(prompt="Strict", run_id="run_reflection_limit"))
    assert limited.stop_reason is StopReason.REFLECTION_LIMIT
    assert limited.final_answer is None

    failing = ScriptedReflector([RuntimeError("critic secret token sk-live-99999999")])
    errored = await ReasoningAgent(
        llm=ScriptedLLM([final_response("unreviewed")]),
        reflector=failing,
    ).run(AgentInput(prompt="Strict", run_id="run_reflection_error"))
    assert errored.stop_reason is StopReason.REFLECTION_ERROR
    assert errored.final_answer is None
    _assert_not_in_trace(errored.trace, "sk-live-99999999")


async def test_invalid_final_outputs_self_correct_then_hit_explicit_limit() -> None:
    llm = ScriptedLLM(['{"answer": 123, "extra": "PII-CANARY-77"}', final_response("fixed")])
    recovered = await ReasoningAgent(llm=llm).run(
        AgentInput(prompt="Fix format", run_id="run_invalid_recover")
    )
    assert recovered.stop_reason is StopReason.FINAL_ANSWER
    assert recovered.final_answer is not None and recovered.final_answer.answer == "fixed"
    last_user = [m for m in llm.requests[1].messages if m.role is MessageRole.USER][-1]
    assert last_user.content is not None and "answer" in last_user.content
    assert "PII-CANARY-77" not in last_user.content
    _assert_not_in_trace(recovered.trace, "PII-CANARY-77")

    failing_llm = ScriptedLLM(["not json 1", "not json 2"])
    failed = await ReasoningAgent(
        llm=failing_llm, budget=Budget(max_invalid_outputs=2, max_steps=5)
    ).run(AgentInput(prompt="Bad twice", run_id="run_invalid_limit"))
    assert failed.stop_reason is StopReason.INVALID_OUTPUT
    assert failed.iterations == 2
    assert failed.final_answer is None


async def test_llm_response_error_from_adapter_is_correctable() -> None:
    llm = ScriptedLLM([LLMResponseError("invalid_tool_arguments"), final_response("ok now")])
    result = await ReasoningAgent(llm=llm).run(
        AgentInput(prompt="Malformed tool args", run_id="run_llm_response_error")
    )
    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert len(llm.requests) == 2


async def test_crash_resume_skips_completed_tool_batches_and_terminal_replay_is_pure() -> None:
    store = InMemoryCheckpointer()
    calculator = CountingCalculatorTool()
    prompt = "Compute then finish"

    async def crash_on_second_llm(request: LLMRequest) -> LLMResponse:
        del request
        raise _SimulatedProcessCrash

    first_llm = ScriptedLLM(
        [
            tool_response(tool_call("calculator", {"expression": "6*7"}, call_id="c_resume")),
            crash_on_second_llm,
        ]
    )
    first_agent = ReasoningAgent(llm=first_llm, tools=[calculator], checkpointer=store)
    request = AgentInput(prompt=prompt, run_id="run_crash_resume")
    with pytest.raises(_SimulatedProcessCrash):
        await first_agent.run(request)
    assert calculator.executions == 1

    # Snapshot was saved at the completed tool boundary before the crash.
    durable = await store.load("run_crash_resume")
    assert durable is not None
    assert durable.iteration == 1
    assert durable.stop_reason is None
    assert durable.messages[-1].role is MessageRole.TOOL

    # Non-resume cannot clobber an existing run ID.
    with pytest.raises(CheckpointConflictError):
        await first_agent.run(AgentInput(prompt=prompt, run_id="run_crash_resume"))

    # Resume with mismatched user input is rejected.
    with pytest.raises(CheckpointMismatchError):
        await ReasoningAgent(llm=ScriptedLLM([]), tools=[calculator], checkpointer=store).run(
            AgentInput(prompt="DIFFERENT prompt", run_id="run_crash_resume", resume=True)
        )

    resume_llm = ScriptedLLM([final_response("42 from resumed context")])
    resumed_agent = ReasoningAgent(llm=resume_llm, tools=[calculator], checkpointer=store)
    resumed = await resumed_agent.run(
        AgentInput(prompt=prompt, run_id="run_crash_resume", resume=True)
    )
    assert resumed.stop_reason is StopReason.FINAL_ANSWER
    assert resumed.resumed_from_checkpoint is True
    assert resume_llm.requests[0].messages[-1].role is MessageRole.TOOL
    assert calculator.executions == 1

    # Terminal checkpoint replay is pure: zero LLM calls and zero tool executions.
    replay_llm = ScriptedLLM([])
    replayed = await ReasoningAgent(llm=replay_llm, tools=[calculator], checkpointer=store).run(
        AgentInput(prompt=prompt, run_id="run_crash_resume", resume=True)
    )
    assert replayed.stop_reason is StopReason.FINAL_ANSWER
    assert replayed.final_answer == resumed.final_answer
    assert replayed.resumed_from_checkpoint is True
    assert len(replay_llm.requests) == 0
    assert calculator.executions == 1


async def test_checkpoint_save_failure_reports_error_and_preserves_prior_snapshot(
    caplog: pytest.LogCaptureFixture,
) -> None:
    inner = InMemoryCheckpointer()
    flaky = FlakyCheckpointer(inner)
    flaky.fail_at_call = 2  # Initial snapshot succeeds; post-tool checkpoint fails atomically.
    calculator = CountingCalculatorTool()
    llm = ScriptedLLM(
        [tool_response(tool_call("calculator", {"expression": "6*7"}, call_id="c_resume"))]
    )
    agent = ReasoningAgent(llm=llm, tools=[calculator], checkpointer=flaky)
    interrupted = await agent.run(AgentInput(prompt="Compute then finish", run_id="run_ckpt_fail"))
    assert interrupted.stop_reason is StopReason.CHECKPOINT_ERROR
    assert interrupted.final_answer is None
    assert "alice/token.txt" not in caplog.text

    durable = await inner.load("run_ckpt_fail")
    assert durable is not None
    assert durable.iteration == 0  # Uncommitted step 1 was not partially persisted.
    assert durable.stop_reason is None

    # Resume from last durable boundary (step 1 re-executes from its LLM boundary).
    flaky.fail_at_call = None
    resume_llm = ScriptedLLM(
        [
            tool_response(tool_call("calculator", {"expression": "6*7"}, call_id="c_resume2")),
            final_response("42"),
        ]
    )
    resumed = await ReasoningAgent(llm=resume_llm, tools=[calculator], checkpointer=flaky).run(
        AgentInput(prompt="Compute then finish", run_id="run_ckpt_fail", resume=True)
    )
    assert resumed.stop_reason is StopReason.FINAL_ANSWER


async def test_resume_without_existing_checkpoint_starts_fresh() -> None:
    store = InMemoryCheckpointer()
    agent = ReasoningAgent(llm=ScriptedLLM([final_response("fresh")]), checkpointer=store)
    result = await agent.run(AgentInput(prompt="New", run_id="run_resume_empty", resume=True))
    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert result.resumed_from_checkpoint is False


async def test_external_cancellation_propagates_without_becoming_tool_error() -> None:
    entered = asyncio.Event()
    blocking = BlockingTool(entered)
    llm = ScriptedLLM([tool_response(tool_call("blocking_tool", {"text": "x"}))])
    agent = ReasoningAgent(llm=llm, tools=[blocking], budget=Budget(wall_clock_seconds=10.0))
    task = asyncio.create_task(agent.run(AgentInput(prompt="Block", run_id="run_cancel")))
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert task.cancelled()
