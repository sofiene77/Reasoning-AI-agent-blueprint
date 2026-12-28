"""Typed, safe-to-report error hierarchy.

Exception messages in this module are static and never embed provider bodies, headers,
tool arguments, or user input. Only ``ToolExecutionError.message`` is intended to be
returned to a model, and tool authors must keep it free of secrets and PII.
"""

from __future__ import annotations

import re
from typing import Literal

_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

ResponseCode = Literal[
    "invalid_envelope",
    "invalid_tool_arguments",
    "invalid_tool_name",
    "missing_content",
]


class AgentError(Exception):
    """Base class for typed agent boundary failures."""


class LLMError(AgentError):
    """Transport, timeout, rate-limit, or non-2xx provider failure."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class LLMTimeoutError(LLMError):
    def __init__(self) -> None:
        super().__init__("LLM request timed out.", retryable=True)


class LLMTransportError(LLMError):
    def __init__(self, *, retryable: bool = True) -> None:
        super().__init__("LLM transport failed.", retryable=retryable)


class LLMRateLimitError(LLMError):
    def __init__(self, status_code: int = 429) -> None:
        super().__init__(
            "LLM rate limit or quota exceeded.", retryable=True, status_code=status_code
        )


class LLMUnavailableError(LLMError):
    def __init__(self, status_code: int) -> None:
        super().__init__(
            "LLM provider is temporarily unavailable.",
            retryable=True,
            status_code=status_code,
        )


class LLMRequestError(LLMError):
    def __init__(self, status_code: int) -> None:
        super().__init__(
            "LLM request was rejected by the provider.",
            retryable=False,
            status_code=status_code,
        )


class LLMResponseError(AgentError):
    """A syntactically received model response violated the expected response contract."""

    def __init__(self, code: ResponseCode) -> None:
        self.code: str = code
        super().__init__("Model response could not be parsed.")


class ToolExecutionError(AgentError):
    """Expected tool-domain failure whose safe message can be returned to the model."""

    def __init__(self, *, code: str, message: str, retryable: bool = False) -> None:
        if _CODE_RE.fullmatch(code) is None:
            raise ValueError("ToolExecutionError.code must be a lowercase snake_case identifier")
        cleaned = " ".join(message.split())[:500] or "Tool execution failed."
        self.code = code
        self.message = cleaned
        self.retryable = retryable
        super().__init__(cleaned)


class CheckpointError(AgentError):
    """Persistence failure or invalid checkpoint transition."""


class CheckpointNotFoundError(CheckpointError):
    def __init__(self) -> None:
        super().__init__("No checkpoint exists for the requested run_id.")


class CheckpointConflictError(CheckpointError):
    def __init__(self) -> None:
        super().__init__(
            "A checkpoint already exists for this run_id; set resume=True to continue."
        )


class CheckpointMismatchError(CheckpointError):
    def __init__(self) -> None:
        super().__init__("Checkpoint input fingerprint does not match this request.")


class MemoryStoreError(AgentError):
    """Optional memory backend failure."""


class ObservabilityError(AgentError):
    """Observability backend could not be configured."""
