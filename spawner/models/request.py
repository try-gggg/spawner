"""SpawnerRequest model."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ModelConfig(BaseModel):
    """Optional model configuration for run_once."""

    model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


class SpawnerRequest(BaseModel):
    """Unified request model for spawn_agent and run_once."""

    mode: Literal["agent", "oneshot"] = "agent"
    instruction: str = Field(..., description="The instruction or prompt to execute")
    context: Optional[str] = Field(None, description="Additional context for the execution")

    # Agent-mode fields
    scope: Optional[list[str]] = Field(None, description="File or module scope restrictions")
    allowed_skills: Optional[list[str]] = Field(None, description="Skills the agent may use")
    timeout_min: int = Field(30, description="Timeout in minutes for agent mode")

    # Shared fields
    expected_outputs: Optional[dict[str, str]] = Field(
        None, description="Expected output schema: key -> type description (e.g. {'plan': 'str', 'root_cause': 'str'})"
    )

    # Oneshot-mode fields
    llm_config: Optional[ModelConfig] = Field(
        None, description="Model config for oneshot mode"
    )

    model_config = ConfigDict(populate_by_name=True)
