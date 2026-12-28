"""Expose any ``SubAgent`` behind the standard safety-bounded ``Tool`` interface."""

from __future__ import annotations

from pydantic import Field, JsonValue

from reasoning_agent.errors import ToolExecutionError
from reasoning_agent.ports import SubAgent
from reasoning_agent.schemas import DelegationTask, StrictModel, ToolContext, ToolMetadata
from reasoning_agent.tools.base import BaseTool


class SubAgentToolInput(StrictModel):
    task: str = Field(min_length=1, max_length=32_000)
    context: dict[str, JsonValue] = Field(default_factory=dict, max_length=32)


class SubAgentToolOutput(StrictModel):
    completed: bool
    answer: str = Field(min_length=1, max_length=50_000)


class SubAgentTool(BaseTool[SubAgentToolInput, SubAgentToolOutput]):
    def __init__(
        self,
        subagent: SubAgent,
        *,
        name: str = "delegate_task",
        description: str = "Delegate a bounded subtask to a specialist sub-agent.",
        requires_approval: bool = True,
        max_depth: int = 1,
        timeout_seconds: float = 60.0,
    ) -> None:
        if not 1 <= max_depth <= 8:
            raise ValueError("max_depth must be between 1 and 8")
        self._subagent = subagent
        self._max_depth = max_depth
        super().__init__(
            name=name,
            description=description,
            input_model=SubAgentToolInput,
            output_model=SubAgentToolOutput,
            # Sub-agents can indirectly invoke side-effecting tools: non-idempotent + gated.
            metadata=ToolMetadata(
                read_only=False,
                idempotent=False,
                requires_approval=requires_approval,
                timeout_seconds=timeout_seconds,
                max_retries=0,
            ),
        )

    async def _execute(
        self, arguments: SubAgentToolInput, context: ToolContext
    ) -> SubAgentToolOutput:
        if context.depth >= self._max_depth:
            raise ToolExecutionError(
                code="delegation_depth_exceeded",
                message="Sub-agent delegation depth limit reached.",
                retryable=False,
            )
        result = await self._subagent.delegate(
            DelegationTask(task=arguments.task, context=arguments.context),
            context=context,
        )
        return SubAgentToolOutput(completed=result.completed, answer=result.answer)
