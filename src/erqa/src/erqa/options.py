"""Shared single-turn generation options for Harbor and the reference runner."""

from typing import Annotated, Self

from harbor.agents.options import AgentOptions
from pydantic import BaseModel, ConfigDict, Field, model_validator

TokenLimit = Annotated[int, Field(strict=True, gt=0)]
Rate = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_input_tokens: TokenLimit | None = None
    max_output_tokens: TokenLimit | None = None
    input_cost_per_token: Rate | None = None
    output_cost_per_token: Rate | None = None

    @model_validator(mode="after")
    def validate_rates(self) -> Self:
        if (self.input_cost_per_token is None) != (self.output_cost_per_token is None):
            raise ValueError("Supply both input and output costs per token")
        return self


class ErqaOptions(AgentOptions):
    model_info: ModelInfo = Field(
        default_factory=ModelInfo,
        description="Input and output token limits and optional flat USD rates per token.",
    )
    temperature: float | None = Field(default=None, strict=True, ge=0, le=2)
    reasoning_effort: str | None = Field(
        default=None,
        pattern=r"^(none|minimal|low|medium|high|xhigh|max|default)$",
        description="Use default to omit the effort field.",
    )
    max_thinking_tokens: TokenLimit | None = Field(
        default=None, description="Explicit thinking budget for Messages or Gemini."
    )

    @model_validator(mode="after")
    def validate_budget(self) -> Self:
        if self.max_thinking_tokens is not None and self.reasoning_effort not in (
            None,
            "default",
        ):
            raise ValueError("Choose either reasoning_effort or max_thinking_tokens")
        return self
