"""Async OpenAI-compatible Chat Completions adapter (OpenAI, vLLM, Ollama, LiteLLM, ...)."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping
from typing import cast
from uuid import uuid4

import httpx
from pydantic import ValidationError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from reasoning_agent.config import Settings
from reasoning_agent.errors import (
    LLMError,
    LLMRateLimitError,
    LLMRequestError,
    LLMResponseError,
    LLMTimeoutError,
    LLMTransportError,
    LLMUnavailableError,
)
from reasoning_agent.schemas import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
)

_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def _is_retryable_llm_error(exc: BaseException) -> bool:
    return isinstance(exc, LLMError) and exc.retryable


def _as_mapping(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, dict):
        return None
    return cast("Mapping[str, object]", value)


def _nonnegative_int(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def _serialize_message(message: LLMMessage) -> dict[str, object]:
    if message.role is MessageRole.TOOL:
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content or "",
        }
    if message.role is MessageRole.ASSISTANT and message.tool_calls:
        tool_calls: list[dict[str, object]] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(
                        call.arguments, ensure_ascii=False, separators=(",", ":")
                    ),
                },
            }
            for call in message.tool_calls
        ]
        return {"role": "assistant", "content": message.content, "tool_calls": tool_calls}
    return {"role": message.role.value, "content": message.content or ""}


class OpenAICompatibleLLM:
    """Non-streaming Chat Completions client with typed errors and bounded tenacity retries."""

    def __init__(self, settings: Settings, *, client: httpx.AsyncClient | None = None) -> None:
        self._base_url = str(settings.llm_base_url).rstrip("/")
        self._api_key = settings.llm_api_key
        self._timeout_seconds = settings.llm_timeout_seconds
        self._timeout = httpx.Timeout(
            settings.llm_timeout_seconds,
            connect=settings.llm_connect_timeout_seconds,
        )
        self._max_attempts = settings.llm_max_attempts
        self._max_output_tokens = settings.llm_max_output_tokens
        self._max_tokens_param = settings.llm_max_tokens_param
        self._structured_output_mode = settings.llm_structured_output_mode
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=self._timeout, follow_redirects=False)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(base_url={self._base_url!r})"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> OpenAICompatibleLLM:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def complete(self, request: LLMRequest) -> LLMResponse:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_is_retryable_llm_error),
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential_jitter(multiplier=0.05, max=1.0, jitter=0.05),
            reraise=True,
        ):
            with attempt:
                return await self._complete_once(request)
        raise LLMTransportError()  # Unreachable: AsyncRetrying yields or reraises.

    async def _complete_once(self, request: LLMRequest) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        body: dict[str, object] = {
            "model": request.model,
            "messages": [_serialize_message(message) for message in request.messages],
            "temperature": request.temperature,
        }
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in request.tools
            ]
        if self._structured_output_mode == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "final_answer", "schema": request.output_schema},
            }
        elif self._structured_output_mode == "json_object":
            body["response_format"] = {"type": "json_object"}
        if self._max_output_tokens is not None:
            body[self._max_tokens_param] = self._max_output_tokens

        try:
            async with asyncio.timeout(self._timeout_seconds):
                response = await self._client.post(
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=body,
                    timeout=self._timeout,
                    follow_redirects=False,
                )
        except TimeoutError as exc:
            raise LLMTimeoutError() from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError() from exc
        except httpx.TransportError as exc:
            raise LLMTransportError() from exc

        status = response.status_code
        if status == 429:
            raise LLMRateLimitError(status)
        if status in (408, 425) or 500 <= status < 600:
            raise LLMUnavailableError(status)
        if not 200 <= status < 300:
            raise LLMRequestError(status)

        try:
            raw: object = response.json()
        except ValueError as exc:
            # Non-JSON 200 responses are usually transient proxies/gateways; retry boundedly.
            raise LLMTransportError() from exc
        return self._parse_response(raw, default_model=request.model)

    def _parse_response(self, raw: object, *, default_model: str) -> LLMResponse:
        root = _as_mapping(raw)
        if root is None:
            raise LLMResponseError("invalid_envelope")
        choices = root.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseError("invalid_envelope")
        choices_list = cast("list[object]", choices)
        choice = _as_mapping(choices_list[0])
        if choice is None:
            raise LLMResponseError("invalid_envelope")
        message = _as_mapping(choice.get("message"))
        if message is None:
            raise LLMResponseError("invalid_envelope")

        content_obj = message.get("content")
        if content_obj is not None and not isinstance(content_obj, str):
            raise LLMResponseError("invalid_envelope")
        content = content_obj if isinstance(content_obj, str) else None

        raw_calls = message.get("tool_calls")
        if raw_calls is None:
            raw_calls = []
        if not isinstance(raw_calls, list):
            raise LLMResponseError("invalid_envelope")
        raw_calls_list = cast("list[object]", raw_calls)

        calls: list[ToolCall] = []
        for index, raw_call in enumerate(raw_calls_list):
            item = _as_mapping(raw_call)
            function = _as_mapping(item.get("function")) if item is not None else None
            if item is None or function is None:
                raise LLMResponseError("invalid_envelope")
            name = function.get("name")
            if not isinstance(name, str) or _TOOL_NAME_RE.fullmatch(name) is None:
                raise LLMResponseError("invalid_tool_name")
            raw_args = function.get("arguments", {})
            arguments: object = raw_args
            if isinstance(raw_args, str):
                if not raw_args.strip():
                    arguments = {}
                else:
                    try:
                        arguments = json.loads(raw_args)
                    except json.JSONDecodeError:
                        raise LLMResponseError("invalid_tool_arguments") from None
            if not isinstance(arguments, dict):
                raise LLMResponseError("invalid_tool_arguments")
            raw_id = item.get("id")
            call_id = (
                raw_id if isinstance(raw_id, str) and raw_id else f"call_{index}_{uuid4().hex}"
            )
            try:
                calls.append(
                    ToolCall.model_validate({"id": call_id, "name": name, "arguments": arguments})
                )
            except ValidationError:
                raise LLMResponseError("invalid_tool_arguments") from None

        finish_reason_obj = choice.get("finish_reason")
        if finish_reason_obj is not None and not isinstance(finish_reason_obj, str):
            raise LLMResponseError("invalid_envelope")
        model_obj = root.get("model")
        model = model_obj if isinstance(model_obj, str) and model_obj else default_model

        usage_map = _as_mapping(root.get("usage")) or {}
        usage = TokenUsage(
            input_tokens=_nonnegative_int(usage_map.get("prompt_tokens")),
            output_tokens=_nonnegative_int(usage_map.get("completion_tokens")),
        )
        try:
            return LLMResponse(
                model=model,
                content=content,
                tool_calls=tuple(calls),
                usage=usage,
                finish_reason=finish_reason_obj if isinstance(finish_reason_obj, str) else None,
            )
        except ValidationError as exc:
            if content is None and not calls:
                raise LLMResponseError("missing_content") from None
            raise LLMResponseError("invalid_envelope") from exc
