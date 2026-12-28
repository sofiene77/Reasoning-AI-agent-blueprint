"""Run a task against a local Ollama server via its OpenAI-compatible endpoint.

Start Ollama (`ollama serve`), pull a tool-capable model (e.g. `ollama pull qwen3.5:4b`),
copy `.env.example` to `.env` (or export the AGENT_* variables), then run:

    uv run python examples/ollama_task.py "Use the calculator to compute (37 * 41) + 19"
"""

from __future__ import annotations

import argparse
import asyncio

from pydantic import ValidationError

from reasoning_agent import AgentInput, ReasoningAgent, Settings
from reasoning_agent.llm.openai_compatible import OpenAICompatibleLLM
from reasoning_agent.observability import build_tracer, configure_logging
from reasoning_agent.schemas import StopReason
from reasoning_agent.tools.calculator import CalculatorTool

DEFAULT_TASK = "Use the calculator tool to compute (37 * 41) + 19, then give only the final number."


async def main(task: str, run_id: str, *, dump_json: bool = False, json_only: bool = False) -> int:
    try:
        settings = Settings()  # Reads AGENT_* env vars / .env; fails fast on invalid config.
    except ValidationError as exc:
        fields = ", ".join(".".join(str(part) for part in err["loc"]) for err in exc.errors())
        raise SystemExit(
            f"Invalid or missing AGENT_* configuration ({fields}). For local Ollama: "
            "copy .env.example to .env, or export AGENT_LLM_API_KEY=ollama and "
            "AGENT_LLM_BASE_URL=http://127.0.0.1:11434/v1."
        ) from None
    configure_logging(settings)

    async with OpenAICompatibleLLM(settings) as llm:
        agent = ReasoningAgent(
            llm=llm,
            tools=[CalculatorTool()],
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            budget=settings.budget(),
            tracer=build_tracer(settings),
        )
        result = await agent.run(AgentInput(prompt=task, run_id=run_id))

    if json_only:
        # Stdout is pure JSON (log lines go to stderr), so `> result.json` works directly.
        print(result.model_dump_json(indent=2))
        return 0 if result.stop_reason is StopReason.FINAL_ANSWER else 1

    print(f"stop_reason : {result.stop_reason.value}")
    print(f"iterations  : {result.iterations} | tool_calls: {result.tool_calls_used}")
    print(
        f"tokens      : {result.trace.usage.total_tokens} | duration: {result.trace.duration_ms} ms"
    )
    answer = result.final_answer.answer if result.final_answer is not None else "<none>"
    print(f"answer      : {answer}")
    print("trace steps :")
    for step in result.trace.steps:
        print(f"  [{step.index}] {step.kind.value}/{step.decision}: {step.summary}")
    if dump_json:
        # Safe to persist: trace summaries contain only static metadata, never raw payloads.
        print("full result :")
        print(result.model_dump_json(indent=2))
    return 0 if result.stop_reason is StopReason.FINAL_ANSWER else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default=DEFAULT_TASK)
    parser.add_argument("--run-id", default="ollama_local_demo")
    parser.add_argument("--json", dest="dump_json", action="store_true", help="Append full JSON")
    parser.add_argument(
        "--json-only", dest="json_only", action="store_true", help="Print only JSON to stdout"
    )
    args = parser.parse_args()
    raise SystemExit(
        asyncio.run(
            main(args.task, args.run_id, dump_json=args.dump_json, json_only=args.json_only)
        )
    )
