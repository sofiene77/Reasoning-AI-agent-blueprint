from __future__ import annotations

import logging
from collections import deque
from collections.abc import Awaitable, Callable, Iterator, Sequence
from typing import Literal

import pytest
from pydantic import AnyHttpUrl, JsonValue, SecretStr

from reasoning_agent.config import Settings
from reasoning_agent.schemas import (
    FinalAnswer,
    LLMRequest,
    LLMResponse,
    TokenUsage,
    ToolCall,
)

type StructuredOutputMode = Literal["json_schema", "json_object", "none"]
type AsyncLLMHandler = Callable[[LLMRequest], Awaitable[LLMResponse]]
type ScriptItem = LLMResponse | str | BaseException | AsyncLLMHandler


class ScriptedLLM:
    """Deterministic LLM fake supporting queued responses, exceptions, and async handlers."""

    def __init__(self, items: Sequence[ScriptItem] = (), *, repeat_last: bool = False) -> None:
        self._items = deque(items)
        self._repeat_last = repeat_last
        self._last: ScriptItem | None = None
        self.requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self._items:
            item = self._items.popleft()
            self._last = item
        elif self._repeat_last and self._last is not None:
            item = self._last
        else:
            raise RuntimeError("ScriptedLLM exhausted")

        if isinstance(item, BaseException):
            raise item
        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, str):
            return LLMResponse(model="fake-model", content=item)
        return await item(request)


def final_response(
    answer: str,
    *,
    confidence: float | None = None,
    input_tokens: int = 4,
    output_tokens: int = 2,
) -> LLMResponse:
    answer_model = FinalAnswer(answer=answer, confidence=confidence)
    return LLMResponse(
        model="fake-model",
        content=answer_model.model_dump_json(exclude_none=True),
        usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def tool_call(
    name: str,
    arguments: dict[str, JsonValue] | None = None,
    *,
    call_id: str = "call_1",
) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments or {})


def tool_response(
    *calls: ToolCall,
    input_tokens: int = 4,
    output_tokens: int = 2,
) -> LLMResponse:
    return LLMResponse(
        model="fake-model",
        tool_calls=tuple(calls),
        usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def make_settings(
    *,
    max_attempts: int = 3,
    timeout_seconds: float = 5.0,
    mode: StructuredOutputMode = "json_schema",
    max_output_tokens: int | None = None,
) -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key=SecretStr("sk-test-only-1234567890"),
        llm_base_url=AnyHttpUrl("https://llm.test/v1"),
        llm_max_attempts=max_attempts,
        llm_timeout_seconds=timeout_seconds,
        llm_connect_timeout_seconds=min(1.0, timeout_seconds),
        llm_structured_output_mode=mode,
        llm_max_output_tokens=max_output_tokens,
        llm_max_tokens_param="max_completion_tokens",
    )


@pytest.fixture(autouse=True)
def _isolated_agent_logger() -> Iterator[None]:
    logger = logging.getLogger("reasoning_agent")
    old_level = logger.level
    old_propagate = logger.propagate
    old_handlers = list(logger.handlers)
    for handler in old_handlers:
        logger.removeHandler(handler)
    logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.DEBUG)
    logger.propagate = True
    try:
        yield
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        for handler in old_handlers:
            logger.addHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="Run live external-provider eval tests (requires AGENT_LLM_API_KEY).",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if bool(config.getoption("--run-live")):
        return
    skip_live = pytest.mark.skip(reason="live eval disabled; pass --run-live to enable")
    for item in items:
        if item.get_closest_marker("live") is not None:
            item.add_marker(skip_live)
