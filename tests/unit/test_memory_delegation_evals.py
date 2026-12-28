from __future__ import annotations

from collections.abc import Sequence

import pytest
from tests.conftest import ScriptedLLM, final_response, tool_call, tool_response

from reasoning_agent.agent.delegation import ReasoningSubAgent
from reasoning_agent.agent.loop import ReasoningAgent
from reasoning_agent.config import Budget
from reasoning_agent.evals.scorers import ExactAnswerScorer, ToolUsageScorer
from reasoning_agent.memory import InMemoryMemoryStore
from reasoning_agent.schemas import (
    AgentInput,
    AgentResult,
    ApprovalDecision,
    DelegationTask,
    EvalCase,
    MemoryItem,
    MemoryKind,
    MemoryMatch,
    MessageRole,
    StepKind,
    StopReason,
    ToolCall,
    ToolContext,
    ToolMetadata,
    ToolResult,
    ToolStatus,
)
from reasoning_agent.tools.calculator import CalculatorTool
from reasoning_agent.tools.delegation import SubAgentTool


class FailingMemoryStore:
    def __init__(self, *, fail_search: bool, fail_put: bool) -> None:
        self._fail_search = fail_search
        self._fail_put = fail_put
        self.put_calls = 0

    async def search(
        self,
        query: str,
        *,
        limit: int,
        kinds: frozenset[MemoryKind] | None = None,
    ) -> list[MemoryMatch]:
        del query, limit, kinds
        if self._fail_search:
            raise RuntimeError("memory DB password=mem-secret-pw")
        return []

    async def put(self, items: Sequence[MemoryItem]) -> None:
        del items
        self.put_calls += 1
        if self._fail_put:
            raise RuntimeError("memory write password=mem-secret-pw")


class AllowAllGate:
    async def approve(
        self, call: ToolCall, metadata: ToolMetadata, context: ToolContext
    ) -> ApprovalDecision:
        del call, metadata, context
        return ApprovalDecision(approved=True)


def _context(depth: int = 0) -> ToolContext:
    return ToolContext(
        run_id="run_parent_mem",
        tool_call_id="call_delegate_1",
        idempotency_key="b" * 64,
        depth=depth,
    )


async def test_memory_store_lexical_ranking_and_kind_filter() -> None:
    store = InMemoryMemoryStore()
    await store.put(
        [
            MemoryItem(
                id="m1",
                kind=MemoryKind.EPISODIC,
                content="Project Atlas budget is 42 dollars",
            ),
            MemoryItem(
                id="m2",
                kind=MemoryKind.SEMANTIC,
                content="Atlas is a Greek titan holding the sky",
            ),
            MemoryItem(
                id="m3",
                kind=MemoryKind.SEMANTIC,
                content="Completely unrelated cooking recipe",
            ),
        ]
    )
    matches = await store.search("Atlas budget", limit=5)
    assert [m.item.id for m in matches] == ["m1", "m2"]  # Higher overlap ranks first.
    semantic_only = await store.search("Atlas", limit=5, kinds=frozenset({MemoryKind.SEMANTIC}))
    assert [m.item.id for m in semantic_only] == ["m2"]
    assert await store.search("Atlas", limit=0) == []


async def test_loop_retrieves_memory_into_context_but_never_into_trace() -> None:
    canary = "MEM-EPISODIC-CANARY-9911"
    store = InMemoryMemoryStore(
        [
            MemoryItem(
                id="mem_secret",
                kind=MemoryKind.SEMANTIC,
                content=f"Project Atlas launch code is {canary}",
            )
        ]
    )
    llm = ScriptedLLM([final_response("I recalled the launch code.")])
    agent = ReasoningAgent(llm=llm, memory_store=store, memory_top_k=3)

    result = await agent.run(
        AgentInput(prompt="What is the Project Atlas launch code?", run_id="run_mem_read")
    )
    assert result.stop_reason is StopReason.FINAL_ANSWER
    system_messages = [m for m in llm.requests[0].messages if m.role is MessageRole.SYSTEM]
    assert any("<memory_data>" in (m.content or "") for m in system_messages)
    assert any(canary in (m.content or "") for m in system_messages)
    assert canary not in result.trace.model_dump_json()
    assert "Project Atlas" not in result.trace.model_dump_json()
    memory_steps = [s for s in result.trace.steps if s.kind is StepKind.MEMORY]
    assert len(memory_steps) == 1 and memory_steps[0].decision == "memory_loaded"


async def test_loop_episodic_write_opt_in_and_memory_failures_are_nonfatal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = InMemoryMemoryStore()
    agent = ReasoningAgent(
        llm=ScriptedLLM([final_response("Stored answer body")]),
        memory_store=store,
        write_episodic_memory=True,
        memory_top_k=0,
    )
    result = await agent.run(AgentInput(prompt="Store this result", run_id="run_mem_write"))
    assert result.stop_reason is StopReason.FINAL_ANSWER
    stored = await store.search("Stored answer body", limit=5)
    assert len(stored) == 1
    assert stored[0].item.kind is MemoryKind.EPISODIC
    assert stored[0].item.content == "Stored answer body"
    assert any(s.decision == "episodic_memory_written" for s in result.trace.steps)

    search_fail_agent = ReasoningAgent(
        llm=ScriptedLLM([final_response("still ok")]),
        memory_store=FailingMemoryStore(fail_search=True, fail_put=False),
        memory_top_k=3,
        write_episodic_memory=False,
    )
    r2 = await search_fail_agent.run(AgentInput(prompt="Query", run_id="run_mem_sfail"))
    assert r2.stop_reason is StopReason.FINAL_ANSWER
    assert any(s.decision == "memory_unavailable" for s in r2.trace.steps)

    put_fail_store = FailingMemoryStore(fail_search=False, fail_put=True)
    put_fail_agent = ReasoningAgent(
        llm=ScriptedLLM([final_response("still ok after put failure")]),
        memory_store=put_fail_store,
        memory_top_k=0,
        write_episodic_memory=True,
    )
    r3 = await put_fail_agent.run(AgentInput(prompt="Query", run_id="run_mem_pfail"))
    assert r3.stop_reason is StopReason.FINAL_ANSWER
    assert put_fail_store.put_calls == 1
    assert any(s.decision == "episodic_memory_failed" for s in r3.trace.steps)
    assert "mem-secret-pw" not in caplog.text
    assert "mem-secret-pw" not in r2.trace.model_dump_json()
    assert "mem-secret-pw" not in r3.trace.model_dump_json()


async def test_subagent_tool_requires_approval_and_respects_depth_limit() -> None:
    child_llm = ScriptedLLM([final_response("child answer")])
    child_agent = ReasoningAgent(llm=child_llm)
    subagent = ReasoningSubAgent(child_agent)
    sub_tool = SubAgentTool(subagent)

    # Parent has no approval gate -> sub-agent is never invoked.
    parent_no_gate = ReasoningAgent(
        llm=ScriptedLLM(
            [
                tool_response(tool_call("delegate_task", {"task": "child job"})),
                final_response("denied gracefully"),
            ]
        ),
        tools=[sub_tool],
    )
    r_denied = await parent_no_gate.run(AgentInput(prompt="Delegate", run_id="run_parent_deny"))
    assert r_denied.stop_reason is StopReason.FINAL_ANSWER
    assert len(child_llm.requests) == 0

    # Depth limit enforced by SubAgentTool metadata policy.
    depth_result = await sub_tool.invoke(
        tool_call("delegate_task", {"task": "deep task"}), _context(depth=1)
    )
    assert depth_result.error is not None
    assert depth_result.error.code == "delegation_depth_exceeded"


async def test_subagent_end_to_end_delegates_with_deterministic_child_run_id() -> None:
    child_llm = ScriptedLLM([final_response("Subtask computed: 42")])
    child_agent = ReasoningAgent(llm=child_llm)
    parent_llm = ScriptedLLM(
        [
            tool_response(
                tool_call("delegate_task", {"task": "compute the subtask"}, call_id="call_sub_1")
            ),
            final_response("Parent used subtask result"),
        ]
    )
    parent_agent = ReasoningAgent(
        llm=parent_llm,
        tools=[SubAgentTool(ReasoningSubAgent(child_agent))],
        approval_gate=AllowAllGate(),
    )
    result = await parent_agent.run(AgentInput(prompt="Use a subagent", run_id="run_parent_ok"))

    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert len(child_llm.requests) == 1
    child_input_message = child_llm.requests[0].messages[-1]
    assert child_input_message.content is not None
    assert "compute the subtask" in child_input_message.content

    tool_messages = [m for m in parent_llm.requests[1].messages if m.role is MessageRole.TOOL]
    assert len(tool_messages) == 1 and tool_messages[0].content is not None
    tool_payload = ToolResult.model_validate_json(tool_messages[0].content)
    assert tool_payload.status is ToolStatus.OK
    assert tool_payload.output is not None
    assert tool_payload.output["completed"] is True
    assert tool_payload.output["answer"] == "Subtask computed: 42"
    # Subtask prompt must not leak into parent trace summaries.
    assert "compute the subtask" not in result.trace.model_dump_json()


async def test_reasoning_subagent_reports_incomplete_child_runs() -> None:
    child_agent = ReasoningAgent(
        llm=ScriptedLLM(
            [
                tool_response(tool_call("calculator", {"expression": "1+1"}, call_id=f"call_{c1}"))
                for c1 in ("a", "b")
            ]
        ),
        tools=[CalculatorTool()],
        budget=Budget(max_steps=2),
    )
    outcome = await ReasoningSubAgent(child_agent).delegate(
        DelegationTask(task="loop forever"), context=_context(depth=0)
    )
    assert outcome.completed is False
    assert "max_steps" in outcome.answer


async def test_scorers_exact_match_and_tool_usage() -> None:
    exact = ExactAnswerScorer()
    tool_usage = ToolUsageScorer()

    trace_events_result: AgentResult = await ReasoningAgent(
        llm=ScriptedLLM(
            [
                tool_response(tool_call("calculator", {"expression": "2+2"}, call_id="c_ok")),
                final_response("  The   Answer "),
            ]
        ),
        tools=[CalculatorTool()],
    ).run(AgentInput(prompt="Score me", run_id="run_scorer"))

    case_pass = EvalCase(
        id="case_1",
        input=AgentInput(prompt="Score me", run_id="case_input_1"),
        expected_answer="the answer",
        expected_tools=("calculator",),
    )
    s1 = await exact.score(case_pass, trace_events_result)
    s2 = await tool_usage.score(case_pass, trace_events_result)
    assert s1.passed and s1.value == 1.0
    assert s2.passed and s2.value == 1.0

    case_miss = EvalCase(
        id="case_2",
        input=AgentInput(prompt="Score me", run_id="case_input_2"),
        expected_answer="different",
        expected_tools=("calculator", "web_search"),
    )
    s3 = await exact.score(case_miss, trace_events_result)
    s4 = await ToolUsageScorer(threshold=0.5).score(case_miss, trace_events_result)
    assert not s3.passed and s3.value == 0.0
    assert s4.value == 0.5 and s4.passed  # 1 of 2 expected tools used.

    no_tools_expected = EvalCase(
        id="case_3",
        input=AgentInput(prompt="No tools", run_id="case_input_3"),
        expected_answer="The Answer",
    )
    assert (await tool_usage.score(no_tools_expected, trace_events_result)).value == 1.0
