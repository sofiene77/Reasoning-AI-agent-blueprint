"""Structural interfaces (Protocols) for providers, tools, state, and orchestration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from reasoning_agent.schemas import (
    AgentInput,
    AgentResult,
    ApprovalDecision,
    Checkpoint,
    DelegationResult,
    DelegationTask,
    EvalCase,
    FinalAnswer,
    LLMRequest,
    LLMResponse,
    MemoryItem,
    MemoryKind,
    MemoryMatch,
    ReasoningTrace,
    Reflection,
    Score,
    ToolCall,
    ToolContext,
    ToolMetadata,
    ToolResult,
    ToolSpec,
)

type SpanValue = str | int | float | bool


class Span(Protocol):
    """A tracing span that accepts only non-PII, caller-curated attributes."""

    def set_attribute(self, key: str, value: SpanValue) -> None: ...

    def record_error(self, error_code: str) -> None: ...

    def end(self) -> None: ...


@runtime_checkable
class Tracer(Protocol):
    def start_span(self, name: str, attributes: Mapping[str, SpanValue] | None = None) -> Span: ...


@runtime_checkable
class LLMClient(Protocol):
    async def complete(self, request: LLMRequest) -> LLMResponse: ...


@runtime_checkable
class Tool(Protocol):
    @property
    def spec(self) -> ToolSpec: ...

    async def invoke(self, call: ToolCall, context: ToolContext) -> ToolResult: ...


class ApprovalGate(Protocol):
    """HITL or policy-based approval seam. Implementations must not log raw arguments."""

    async def approve(
        self, call: ToolCall, metadata: ToolMetadata, context: ToolContext
    ) -> ApprovalDecision: ...


class Checkpointer(Protocol):
    """Atomic snapshot store keyed by ``run_id``.

    ``save`` must be atomic for a single run. Production adapters should additionally use
    optimistic concurrency on ``iteration`` to prevent concurrent resumes of the same run.
    """

    async def load(self, run_id: str) -> Checkpoint | None: ...

    async def save(self, checkpoint: Checkpoint) -> None: ...


class MemoryStore(Protocol):
    async def search(
        self,
        query: str,
        *,
        limit: int,
        kinds: frozenset[MemoryKind] | None = None,
    ) -> list[MemoryMatch]: ...

    async def put(self, items: Sequence[MemoryItem]) -> None: ...


class Reflector(Protocol):
    """Critique hook invoked on candidate final answers before they are emitted."""

    async def review(
        self, request: AgentInput, candidate: FinalAnswer, trace: ReasoningTrace
    ) -> Reflection: ...


class SubAgent(Protocol):
    async def delegate(self, task: DelegationTask, *, context: ToolContext) -> DelegationResult: ...


class Scorer(Protocol):
    async def score(self, case: EvalCase, result: AgentResult) -> Score: ...
