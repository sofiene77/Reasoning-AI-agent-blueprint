"""Deterministic offline eval scorers implementing the ``Scorer`` protocol."""

from __future__ import annotations

from reasoning_agent.schemas import AgentResult, EvalCase, Score, ToolStatus


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


class ExactAnswerScorer:
    """Normalized exact-match scorer (1.0 or 0.0)."""

    def __init__(self, *, threshold: float = 1.0) -> None:
        self._threshold = threshold

    async def score(self, case: EvalCase, result: AgentResult) -> Score:
        expected = case.expected_answer
        actual = result.final_answer.answer if result.final_answer is not None else None
        matched = (
            expected is not None
            and actual is not None
            and _normalize(actual) == _normalize(expected)
        )
        value = 1.0 if matched else 0.0
        return Score(
            name="exact_answer",
            value=value,
            threshold=self._threshold,
            passed=value >= self._threshold,
        )


class ToolUsageScorer:
    """Fraction of required tools observed in trace events; default threshold requires all."""

    def __init__(self, *, threshold: float = 1.0) -> None:
        self._threshold = threshold

    async def score(self, case: EvalCase, result: AgentResult) -> Score:
        expected = set(case.expected_tools)
        if not expected:
            value = 1.0
        else:
            observed = {
                event.tool_name
                for step in result.trace.steps
                for event in step.tool_events
                if event.status is ToolStatus.OK
            }
            value = len(expected & observed) / len(expected)
        return Score(
            name="tool_usage",
            value=value,
            threshold=self._threshold,
            passed=value >= self._threshold,
        )
