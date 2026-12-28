"""Fail-fast environment configuration (the only place environment variables are read)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AnyHttpUrl, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from reasoning_agent.schemas import StrictModel


class Budget(StrictModel):
    """Runtime execution limits, independent of environment loading for tests/embedding."""

    max_steps: int = Field(default=8, ge=1, le=100)
    wall_clock_seconds: float = Field(default=60.0, gt=0, le=3_600)
    step_timeout_seconds: float = Field(default=45.0, gt=0, le=600)
    max_tool_calls: int = Field(default=24, ge=0, le=1_000)
    max_parallel_tools: int = Field(default=4, ge=1, le=32)
    # Max critique-requested revision cycles; a configured reflector reviews every final candidate.
    max_reflections: int = Field(default=1, ge=0, le=20)
    max_invalid_outputs: int = Field(default=2, ge=1, le=10)
    max_total_tokens: int | None = Field(default=None, ge=1, le=10_000_000)
    require_approval_for_writes: bool = True


class Settings(BaseSettings):
    """Process configuration.

    Uses ``AGENT_`` prefixed variables (e.g. ``AGENT_LLM_API_KEY``). ``SecretStr`` prevents
    accidental serialization in reprs, and ``hide_input_in_errors`` prevents secrets from
    appearing in startup ValidationError messages. Pass ``_env_file=None`` in tests.
    """

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,
    )

    llm_base_url: AnyHttpUrl = Field(
        default_factory=lambda: AnyHttpUrl("https://api.openai.com/v1")
    )
    llm_api_key: SecretStr = Field(min_length=1)
    llm_model: str = Field(default="gpt-4o-mini", min_length=1, max_length=200)
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    llm_connect_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    llm_max_attempts: int = Field(default=3, ge=1, le=8)
    llm_max_output_tokens: int | None = Field(default=None, ge=1, le=128_000)
    llm_max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    llm_temperature: float = Field(default=0.0, ge=0, le=2)
    llm_structured_output_mode: Literal["json_schema", "json_object", "none"] = "json_schema"

    agent_max_steps: int = Field(default=8, ge=1, le=100)
    agent_wall_clock_seconds: float = Field(default=60.0, gt=0, le=3_600)
    agent_step_timeout_seconds: float = Field(default=45.0, gt=0, le=600)
    agent_max_tool_calls: int = Field(default=24, ge=0, le=1_000)
    agent_max_parallel_tools: int = Field(default=4, ge=1, le=32)
    agent_max_reflections: int = Field(default=1, ge=0, le=20)
    agent_max_invalid_outputs: int = Field(default=2, ge=1, le=10)
    agent_max_total_tokens: int | None = Field(default=None, ge=1, le=10_000_000)
    agent_require_approval_for_writes: bool = True

    memory_top_k: int = Field(default=5, ge=0, le=50)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = True

    otel_enabled: bool = False
    otel_service_name: str = Field(default="reasoning-agent", min_length=1, max_length=100)
    otel_exporter_endpoint: AnyHttpUrl | None = None

    def __init__(self, **data: Any) -> None:
        # Mirrors BaseSettings.__init__(**values: Any) including private kwargs like _env_file.
        # Explicit __init__ keeps pyright strict from dropping BaseSettings-only keyword args.
        super().__init__(**data)

    @model_validator(mode="after")
    def validate_timeout_relationships(self) -> Settings:
        if self.llm_connect_timeout_seconds > self.llm_timeout_seconds:
            raise ValueError("llm_connect_timeout_seconds cannot exceed llm_timeout_seconds")
        return self

    def budget(self) -> Budget:
        return Budget(
            max_steps=self.agent_max_steps,
            wall_clock_seconds=self.agent_wall_clock_seconds,
            step_timeout_seconds=self.agent_step_timeout_seconds,
            max_tool_calls=self.agent_max_tool_calls,
            max_parallel_tools=self.agent_max_parallel_tools,
            max_reflections=self.agent_max_reflections,
            max_invalid_outputs=self.agent_max_invalid_outputs,
            max_total_tokens=self.agent_max_total_tokens,
            require_approval_for_writes=self.agent_require_approval_for_writes,
        )
