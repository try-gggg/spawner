"""SpawnerRequest model."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .context_policy import ContextPolicy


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
    allowed_skills: Optional[list[str]] = Field(
        None,
        description="[Deprecated] Skills the agent may use. Use context_policy.skills_allowlist instead.",
    )
    timeout_min: int = Field(30, description="Timeout in minutes for agent mode")

    # Context policy
    context_policy: ContextPolicy = Field(
        default_factory=ContextPolicy,
        description="Controls context isolation and skill allowlist for the spawned agent.",
    )

    # Shared fields
    expected_outputs: Optional[dict[str, str]] = Field(
        None, description="Expected output schema: key -> type description (e.g. {'plan': 'str', 'root_cause': 'str'})"
    )

    # Oneshot-mode fields
    llm_config: Optional[ModelConfig] = Field(
        None, description="Model config for oneshot mode"
    )

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="after")
    def _migrate_allowed_skills(self) -> "SpawnerRequest":
        if self.allowed_skills:
            import warnings
            warnings.warn(
                "SpawnerRequest.allowed_skills is deprecated. Use context_policy.skills_allowlist.",
                DeprecationWarning,
                stacklevel=2,
            )
            if not self.context_policy.skills_allowlist:
                self.context_policy = self.context_policy.model_copy(
                    update={"skills_allowlist": self.allowed_skills}
                )
        return self
