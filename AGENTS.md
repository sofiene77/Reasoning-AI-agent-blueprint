# AGENTS.md

## Commands (run from repo root)

All commands run through `uv` against the committed `uv.lock` and default `dev` dependency group.

| Purpose | Exact command |
| --- | --- |
| Install/sync locked environment | `uv sync --frozen` (or `uv sync` after editing deps) |
| Verify lockfile matches `pyproject.toml` | `uv lock --check` |
| Format code | `uv run ruff format src tests` |
| Check formatting (CI gate) | `uv run ruff format --check src tests` |
| Lint | `uv run ruff check src tests` |
| Auto-fix safe lint issues | `uv run ruff check --fix src tests` |
| Static types (mypy strict, `src` + `tests`) | `uv run mypy` |
| Static types (pyright strict, `src` + `tests`) | `uv run pyright` |
| Unit + offline eval tests | `uv run pytest` |
| Offline evaluation cases only | `uv run pytest -m "eval and not live"` |
| Tests with branch coverage | `uv run pytest --cov --cov-report=term-missing` |
| Live provider smoke eval (opt-in) | `uv run pytest --run-live -m live` |

For `uv run pytest --run-live -m live`, set `AGENT_LLM_API_KEY` (and optionally `AGENT_LLM_BASE_URL`, `AGENT_LLM_MODEL`) in the environment or an untracked `.env` file.

## Architectural Invariants

### Configuration and secrets
- `src/reasoning_agent/config.py` is the **only** module that reads environment variables (`pydantic-settings`, `AGENT_` prefix, `SecretStr` for `llm_api_key`, `hide_input_in_errors=True`). Never call `os.environ` / `os.getenv` in `src/` or `tests/`.
- Unit tests construct `Settings(_env_file=None, llm_api_key="...")` (via `tests.conftest.make_settings`) so developer `.env` files never leak into tests.
- Domain schemas inherit `StrictModel` (`extra="forbid"`, `strict=True`, `frozen=True`, `allow_inf_nan=False`, `hide_input_in_errors=True`).

### Bounded loop and stop reasons
- Every `ReasoningAgent.run` terminates with an explicit `StopReason` (`final_answer`, `max_steps`, `wall_clock_budget`, `tool_call_budget`, `token_budget`, `reflection_limit`, `reflection_error`, `invalid_output`, `llm_error`, `checkpoint_error`) bounded by `Budget` (`max_steps`, `wall_clock_seconds`, `step_timeout_seconds`, `max_tool_calls`, `max_total_tokens`, `max_reflections`, `max_invalid_outputs`).
- `ReasoningTrace` is separate from `FinalAnswer`; `AgentResult.final_answer` and `Checkpoint` enforce `final_answer` is present **iff** `stop_reason is StopReason.FINAL_ANSWER`.
- `asyncio.CancelledError` is always re-raised. Only ordinary `Exception`s at provider/tool boundaries are translated to structured errors; `CheckpointConflictError` and `CheckpointMismatchError` propagate to the caller rather than becoming stop reasons.

### Tool safety and HITL
- `ToolMetadata` forbids `max_retries > 0` on anything except read-only **and** idempotent tools, and requires `requires_approval=True` for tools that are neither read-only nor idempotent. Do not weaken these checks.
- The loop also gates **all** `not read_only` tools when `Budget.require_approval_for_writes` is `True` (default). Missing gate, denial, gate exception, or non-`ApprovalDecision` return **fail closed** with `ToolStatus.DENIED` and never crash the run.
- Tool arguments are JSON-schema validated before execution. A `ToolResult` must match its call's `id` and `name` (`tool_protocol_error` otherwise). Budget-overflowed batches never execute; synthetic error `ToolResult`s are appended for **every** call to preserve assistant/tool message pairing.

### Checkpoints and resume
- Checkpoints are saved atomically **only at step boundaries** (initial setup, after a complete tool batch is appended, after invalid-output feedback, after reflection revision feedback). Never save mid-tool-batch.
- `AgentInput.resume=True` is idempotent (`load` if present, else fresh). `resume=False` with an existing checkpoint raises `CheckpointConflictError`; an `input_fingerprint` mismatch raises `CheckpointMismatchError`.
- Terminal checkpoints are saved outside the run wall budget (2s timeout) unless checkpointing is already broken. If terminal save fails, suppress the uncommitted answer and return `StopReason.CHECKPOINT_ERROR`.

### Privacy, untrusted data, and observability
- Never log or trace raw prompts, model chain-of-thought text, tool arguments/results, memory contents, or exception messages/tracebacks. Logs pass only `type(exc).__name__` for exceptions; `SafeJsonFormatter` emits whitelisted `extra` fields only and never formats `exc_info`.
- `ReasoningStep.summary` and `ToolError.message` must be static or sanitized strings (`redact_text` is defense-in-depth, not a license to pass raw payloads). Payloads in traces are represented by `PayloadSummary` (`kind`, `byte_count`, `item_count`).
- OpenTelemetry spans use `record_exception=False`, `set_status_on_exception=False`, and always exit with `(None, None, None)`. Span attribute keys and `error.code` values are regex-validated.
- Untrusted context (`AgentInput.context`), memory entries, and critique feedback are JSON-serialized with `<`/`>` escaped as `\u003c`/`\u003e` (`.replace("<", "\\u003c").replace(">", "\\u003e")`) inside `<context_data>` / `<memory_data>` blocks or user-role feedback messages — never interpolated raw into system instructions. Keep this escaping when adding new untrusted blocks.

### Memory, reflection, and delegation
- Memory retrieval (`memory_top_k`) and episodic writes are non-fatal on backend errors. Episodic writes happen only on an accepted `FINAL_ANSWER` and only when `write_episodic_memory=True` (default `False`).
- A configured `Reflector` reviews **every** candidate `FinalAnswer`: approval emits it; rejection consumes one revision cycle from `max_reflections`; reflector exceptions or non-`Reflection` returns **fail closed** with `StopReason.REFLECTION_ERROR` (an unreviewed answer is never emitted). Reflector token usage counts toward `max_total_tokens`.
- `SubAgentTool` delegates through the `SubAgent` protocol with `depth` tracking (`max_depth` default 1); `ReasoningSubAgent` gives child runs a deterministic ID (`sub_` + first 32 hex chars of SHA-256 of `f"{run_id}:{tool_call_id}"`) and `resume=True` so retries of the same parent tool call reuse child state.

### Code and test quality
- Ruff, mypy (`strict`, `warn_unreachable`, `ignore-without-code`), and pyright (`strict`) must all pass on **both `src` and `tests`**. Every `# type: ignore[...]` must carry a specific error code and be strictly necessary (pyright flags unnecessary ignores). Avoid `Any` leaks and `# type: ignore` without codes.
- Prefer PEP 695 generics (`class BaseTool[InputT, OutputT]`) and `collections.abc` imports. Do not leave `TODO`/`FIXME` placeholders.
- Unit tests are offline: use `tests.conftest.ScriptedLLM` (typed fakes implementing Protocols structurally) and `respx.MockRouter` for HTTP. External-provider tests must carry `@pytest.mark.live` so they skip unless `--run-live` is passed, and must construct `Settings()` only inside the test body (after pytest's skip guard).
- When adding dependencies, run `uv add ...` or `uv add --group dev ...` and commit/keep `uv.lock` updated (`uv lock --check`).
