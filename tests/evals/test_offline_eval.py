from __future__ import annotations

import pytest
from tests.conftest import ScriptedLLM, ScriptItem, final_response, tool_call, tool_response

from reasoning_agent.agent.loop import ReasoningAgent
from reasoning_agent.config import Settings
from reasoning_agent.evals.scorers import ExactAnswerScorer, ToolUsageScorer
from reasoning_agent.llm.openai_compatible import OpenAICompatibleLLM
from reasoning_agent.schemas import AgentInput, EvalCase, StopReason
from reasoning_agent.tools.calculator import CalculatorTool


@pytest.mark.eval
@pytest.mark.parametrize(
    ("case", "script"),
    [
        (
            EvalCase(
                id="eval_math_42",
                input=AgentInput(prompt="What is 6*7?", run_id="eval_case_math_input"),
                expected_answer="42",
                expected_tools=("calculator",),
            ),
            [
                tool_response(tool_call("calculator", {"expression": "6*7"})),
                final_response("42"),
            ],
        ),
        (
            EvalCase(
                id="eval_direct_hello",
                input=AgentInput(prompt="Say hello", run_id="eval_case_hello_input"),
                expected_answer="hello world",
                expected_tools=(),
            ),
            [final_response("Hello World")],
        ),
    ],
)
async def test_offline_eval_suite(case: EvalCase, script: list[ScriptItem]) -> None:
    llm = ScriptedLLM(script)
    agent = ReasoningAgent(llm=llm, tools=[CalculatorTool()])
    result = await agent.run(case.input)
    assert result.stop_reason is StopReason.FINAL_ANSWER
    exact = await ExactAnswerScorer().score(case, result)
    usage = await ToolUsageScorer().score(case, result)
    assert exact.passed, f"{case.id}: exact_answer failed"
    assert usage.passed, f"{case.id}: tool_usage failed"


@pytest.mark.eval
@pytest.mark.live
async def test_live_provider_smoke_eval() -> None:
    # Only constructed when --run-live is passed (skipped during normal runs).
    settings = Settings(_env_file=None)
    async with OpenAICompatibleLLM(settings) as llm:
        agent = ReasoningAgent(
            llm=llm,
            tools=[CalculatorTool()],
            model=settings.llm_model,
            budget=settings.budget(),
        )
        case = EvalCase(
            id="live_math_smoke",
            input=AgentInput(
                prompt="Use the calculator tool to compute 17 * 3, then give the numeric answer.",
                run_id="live_case_math_input",
            ),
            expected_answer="51",
            expected_tools=("calculator",),
        )
        result = await agent.run(case.input)
        score = await ExactAnswerScorer().score(case, result)
        assert result.stop_reason is StopReason.FINAL_ANSWER
        assert score.passed
