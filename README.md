# Reasoning Agent Blueprint

A Python 3.12+ async reasoning-agent blueprint built around strict Pydantic v2 schemas, explicit budgets and stop reasons, protocol-based provider/orchestrator seams, fail-closed safety controls, and secret-free observability.

## Quickstart

Requires [`uv`](https://docs.astral.sh/uv/). `src/reasoning_agent/config.py` is the only place environment variables are read; all settings use the `AGENT_` prefix.

```bash
uv sync --frozen
uv run pytest
```

```python
import asyncio

from reasoning_agent import AgentInput, ReasoningAgent, Settings
from reasoning_agent.llm.openai_compatible import OpenAICompatibleLLM
from reasoning_agent.observability import build_tracer, configure_logging
from reasoning_agent.tools.calculator import CalculatorTool


async def main() -> None:
    settings = Settings()  # Reads AGENT_* env vars (e.g. AGENT_LLM_API_KEY); fails fast if invalid.
    configure_logging(settings)

    async with OpenAICompatibleLLM(settings) as llm:
        agent = ReasoningAgent(
            llm=llm,
            tools=[CalculatorTool()],
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            budget=settings.budget(),
            tracer=build_tracer(settings),  # NoOpTracer unless AGENT_OTEL_ENABLED=true.
        )
        result = await agent.run(AgentInput(prompt="What is (37 * 41) + 19?"))
        if result.final_answer is not None:
            print(result.final_answer.answer)
        print("Stopped because:", result.stop_reason, "steps:", len(result.trace.steps))


asyncio.run(main())
```

To enable OpenTelemetry OTLP export, install the extra (`uv sync --extra otel` or `uv add "reasoning-agent[otel]"` when embedding), then set `AGENT_OTEL_ENABLED=true` and optionally `AGENT_OTEL_EXPORTER_ENDPOINT=http://localhost:4318/v1/traces`.

### Local Ollama

```bash
ollama serve                 # if not already running (default http://127.0.0.1:11434)
ollama pull qwen3.5:4b       # any tool-capable model, e.g. qwen2.5:3b, llama3.2:3b
cp .env.example .env         # preconfigured for Ollama (AGENT_LLM_API_KEY=ollama placeholder)
uv run python examples/ollama_task.py "Use the calculator tool to compute (37 * 41) + 19"
uv run python examples/ollama_task.py --json                    # human summary + full JSON
uv run python examples/ollama_task.py --json-only > result.json # pure JSON on stdout (logs go to stderr)
```

Keep `AGENT_LLM_STRUCTURED_OUTPUT_MODE=none` for Ollama: its `/v1/chat/completions` endpoint suppresses `tool_calls` whenever `response_format` is set. The loop still enforces the `FinalAnswer` schema and repairs malformed candidates via corrective feedback. See `.env.example` for all settings (timeouts, budgets, logging).

## Layout

- `config.py`, `schemas.py`, `errors.py`, `ports.py`: fail-fast `Settings`/`Budget`, frozen strict models (`AgentInput`, `ToolCall`, `ToolResult`, `ReasoningTrace`, `FinalAnswer`, `Checkpoint`, `EvalCase`), static typed errors, and `@runtime_checkable` `Protocol` interfaces (`LLMClient`, `Tool`, `Checkpointer`, `MemoryStore`, `Tracer`, plus `ApprovalGate`, `Reflector`, `SubAgent`, `Scorer`).
- `agent/loop.py`: `ReasoningAgent` — bounded step loop, wall/step timeouts, token/tool budgets, JSON-schema tool validation, HITL approval, bounded parallel tool execution, step-boundary checkpoint/resume, memory retrieval, and fail-closed critique via `Reflector`.
- `tools/`: `BaseTool[InputT, OutputT]` (tenacity retries for read-only idempotent tools only, timeouts, output size caps), AST-only `CalculatorTool` (no `eval`), and `SubAgentTool` for delegation.
- `agent/delegation.py`, `memory.py`, `persistence.py`: `ReasoningSubAgent`, lexical `InMemoryMemoryStore`, and `InMemoryCheckpointer` minimal reference adapters.
- `llm/openai_compatible.py`: `httpx` Chat Completions adapter (`follow_redirects=False`) with `tenacity` retries for retryable errors only and typed `LLMError` subclasses.
- `observability.py`: whitelisted `SafeJsonFormatter`, best-effort `redact_text`, and `OpenTelemetryTracer` configured never to record exception details.
- `evals/scorers.py` and `tests/evals/`: offline `ExactAnswerScorer` / `ToolUsageScorer` plus `@pytest.mark.eval` and opt-in `@pytest.mark.live` suites.

See **`AGENTS.md`** for exact `uv run ...` verification commands and the architectural invariants that changes must preserve.
