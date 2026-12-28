"""Adapter turning a ``ReasoningAgent`` into a budget-bounded child ``SubAgent``."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from reasoning_agent.schemas import (
    AgentInput,
    DelegationResult,
    DelegationTask,
    StopReason,
    ToolContext,
)

if TYPE_CHECKING:
    from reasoning_agent.agent.loop import ReasoningAgent


class ReasoningSubAgent:
    """Runs child tasks in fresh child run IDs derived deterministically from tool calls."""

    def __init__(self, agent: ReasoningAgent) -> None:
        self._agent = agent

    async def delegate(self, task: DelegationTask, *, context: ToolContext) -> DelegationResult:
        digest = hashlib.sha256(f"{context.run_id}:{context.tool_call_id}".encode()).hexdigest()[
            :32
        ]
        child_input = AgentInput(
            prompt=task.task,
            context=task.context,
            run_id=f"sub_{digest}",
            # Idempotent resume: retries of the same parent tool call resume the child snapshot.
            resume=True,
        )
        result = await self._agent.run(child_input, depth=context.depth + 1)
        if result.stop_reason is StopReason.FINAL_ANSWER and result.final_answer is not None:
            return DelegationResult(completed=True, answer=result.final_answer.answer)
        return DelegationResult(
            completed=False,
            answer=f"Sub-agent did not complete (stop reason: {result.stop_reason.value}).",
        )
