from __future__ import annotations

import json

import httpx
import pytest
import respx
from tests.conftest import StructuredOutputMode, make_settings

from reasoning_agent.agent.loop import ReasoningAgent
from reasoning_agent.errors import (
    LLMRequestError,
    LLMResponseError,
    LLMTimeoutError,
    LLMTransportError,
    LLMUnavailableError,
)
from reasoning_agent.llm.openai_compatible import OpenAICompatibleLLM
from reasoning_agent.schemas import (
    AgentInput,
    LLMMessage,
    LLMRequest,
    MessageRole,
    StopReason,
    ToolCall,
)
from reasoning_agent.tools.calculator import CalculatorTool

URL = "https://llm.test/v1/chat/completions"
SECRET = "sk-test-only-1234567890"


def _request() -> LLMRequest:
    return LLMRequest(
        model="test-model",
        messages=(
            LLMMessage(role=MessageRole.SYSTEM, content="System prompt"),
            LLMMessage(role=MessageRole.USER, content="User prompt"),
        ),
        tools=(CalculatorTool().spec,),
        output_schema={"type": "object"},
    )


def _chat_body(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, object]] | None = None,
    model: str = "test-model",
) -> dict[str, object]:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
    }


async def test_happy_path_tool_calls_and_headers() -> None:
    async with (
        respx.MockRouter(base_url="https://llm.test/v1", assert_all_called=True) as router,
        OpenAICompatibleLLM(make_settings()) as llm,
    ):
        route = router.post("/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json=_chat_body(
                    tool_calls=[
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression":"2+2"}',
                            },
                        }
                    ]
                ),
            )
        )
        response = await llm.complete(_request())

    assert response.tool_calls == (
        ToolCall(id="call_abc", name="calculator", arguments={"expression": "2+2"}),
    )
    assert response.usage.input_tokens == 12
    assert response.usage.output_tokens == 5
    assert route.call_count == 1
    http_request = route.calls.last.request
    assert http_request.headers["authorization"] == f"Bearer {SECRET}"
    sent = json.loads(http_request.content)
    assert sent["model"] == "test-model"
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["tools"][0]["function"]["name"] == "calculator"
    assert SECRET not in repr(llm)


async def test_rate_limit_429_retries_then_succeeds() -> None:
    async with (
        respx.MockRouter(base_url="https://llm.test/v1") as router,
        OpenAICompatibleLLM(make_settings(max_attempts=3)) as llm,
    ):
        route = router.post("/chat/completions").mock(
            side_effect=[
                httpx.Response(429, text="quota detail secret-body-canary"),
                httpx.Response(429, text="quota detail secret-body-canary"),
                httpx.Response(200, json=_chat_body(content='{"answer": "ok"}')),
            ]
        )
        response = await llm.complete(_request())

    assert response.content == '{"answer": "ok"}'
    assert route.call_count == 3


async def test_400_client_error_is_not_retried_and_never_leaks_body() -> None:
    body_secret = "provider-body-secret-XYZ-999 alice@example.com"
    async with (
        respx.MockRouter(base_url="https://llm.test/v1") as router,
        OpenAICompatibleLLM(make_settings(max_attempts=3)) as llm,
    ):
        route = router.post("/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": {"message": body_secret}})
        )
        with pytest.raises(LLMRequestError) as exc_info:
            await llm.complete(_request())

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert body_secret not in str(exc_info.value)
    assert body_secret not in repr(exc_info.value)
    assert route.call_count == 1


async def test_timeout_retries_and_exhausts_as_typed_timeout_error() -> None:
    async with (
        respx.MockRouter(base_url="https://llm.test/v1") as router,
        OpenAICompatibleLLM(make_settings(max_attempts=2)) as llm,
    ):
        route = router.post("/chat/completions").mock(
            side_effect=httpx.ReadTimeout("timeout secret alice@example.com")
        )
        with pytest.raises(LLMTimeoutError) as exc_info:
            await llm.complete(_request())

    assert route.call_count == 2
    assert "alice@example.com" not in str(exc_info.value)


async def test_503_unavailable_exhausts_and_non_json_200_retries() -> None:
    async with (
        respx.MockRouter(base_url="https://llm.test/v1") as router,
        OpenAICompatibleLLM(make_settings(max_attempts=2)) as llm,
    ):
        route_503 = router.post("/chat/completions").mock(
            return_value=httpx.Response(503, text="bad gateway canary-503")
        )
        with pytest.raises(LLMUnavailableError) as exc_info:
            await llm.complete(_request())
        assert exc_info.value.status_code == 503
        assert "canary-503" not in str(exc_info.value)
        assert route_503.call_count == 2

    async with (
        respx.MockRouter(base_url="https://llm.test/v1") as router,
        OpenAICompatibleLLM(make_settings(max_attempts=2)) as llm,
    ):
        route_html = router.post("/chat/completions").mock(
            return_value=httpx.Response(200, content=b"<html>proxy error canary</html>")
        )
        with pytest.raises(LLMTransportError):
            await llm.complete(_request())
        assert route_html.call_count == 2


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({"unexpected": []}, "invalid_envelope"),
        (
            _chat_body(
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "BAD NAME", "arguments": "{}"},
                    }
                ]
            ),
            "invalid_tool_name",
        ),
        (
            _chat_body(
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "calculator",
                            "arguments": "{broken-args-secret",
                        },
                    }
                ]
            ),
            "invalid_tool_arguments",
        ),
        (_chat_body(content=None), "missing_content"),
    ],
)
async def test_malformed_model_responses_raise_correctable_llm_response_error(
    body: dict[str, object], code: str
) -> None:
    async with (
        respx.MockRouter(base_url="https://llm.test/v1") as router,
        OpenAICompatibleLLM(make_settings(max_attempts=3)) as llm,
    ):
        route = router.post("/chat/completions").mock(return_value=httpx.Response(200, json=body))
        with pytest.raises(LLMResponseError) as exc_info:
            await llm.complete(_request())

    assert exc_info.value.code == code
    assert "broken-args-secret" not in str(exc_info.value)
    # Model output errors are NOT retried at the HTTP transport layer.
    assert route.call_count == 1


async def test_json_object_and_none_modes_and_max_tokens_param() -> None:
    expected_formats: list[tuple[StructuredOutputMode, dict[str, str] | None]] = [
        ("json_object", {"type": "json_object"}),
        ("none", None),
    ]
    for mode, expected_format in expected_formats:
        settings_max = make_settings(mode=mode, max_output_tokens=256)
        async with (
            respx.MockRouter(base_url="https://llm.test/v1") as router,
            OpenAICompatibleLLM(settings_max) as llm,
        ):
            route = router.post("/chat/completions").mock(
                return_value=httpx.Response(200, json=_chat_body(content='{"answer":"ok"}'))
            )
            await llm.complete(_request())
            sent = json.loads(route.calls.last.request.content)
            assert sent.get("response_format") == expected_format
            assert sent["max_completion_tokens"] == 256
            assert "max_tokens" not in sent


async def test_full_loop_through_openai_adapter_with_respx() -> None:
    tool_turn = _chat_body(
        tool_calls=[
            {
                "id": "call_http_1",
                "type": "function",
                "function": {
                    "name": "calculator",
                    "arguments": json.dumps({"expression": "19 + 23"}),
                },
            }
        ]
    )
    final_turn = _chat_body(content='{"answer": "42", "confidence": 0.95}')
    async with (
        respx.MockRouter(base_url="https://llm.test/v1", assert_all_called=True) as router,
        OpenAICompatibleLLM(make_settings()) as llm,
    ):
        route = router.post("/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json=tool_turn),
                httpx.Response(200, json=final_turn),
            ]
        )
        agent = ReasoningAgent(llm=llm, tools=[CalculatorTool()], model="test-model")
        result = await agent.run(AgentInput(prompt="What is 19 + 23?", run_id="run_http_e2e"))

        assert result.stop_reason is StopReason.FINAL_ANSWER
        assert result.final_answer is not None and result.final_answer.answer == "42"
        assert route.call_count == 2
        second_payload = json.loads(route.calls.last.request.content)
        roles = [m["role"] for m in second_payload["messages"]]
        assert roles[-2:] == ["assistant", "tool"]
        tool_message = second_payload["messages"][-1]
        assert tool_message["role"] == "tool"
        assert tool_message["tool_call_id"] == "call_http_1"
        assert '"value":42.0' in tool_message["content"].replace(" ", "")
