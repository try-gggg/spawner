"""ContextPolicy — controls what context a spawned child session receives."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

ContextIsolation = Literal["full", "task-only", "inherit"]


class ContextPolicy(BaseModel):
    """Controls what context a spawned child session receives.

    Attributes:
        isolation:
            "full"      — child gets no parent context; only instruction + skills_allowlist.
            "task-only" — child gets the current task node and its direct inputs only.
                          Aligns with the OpenClaw gateway default when contextPolicy is absent.
            "inherit"   — legacy behavior: child inherits assembled parent context.

        skills_allowlist:
            Explicit list of skill names the child may load.
            Empty list = no skills loaded.
            None = inherit from parent (only meaningful with isolation="inherit").

        system_prompt_override:
            Replace the child's entire system prompt.
            None = use OpenClaw default.

        max_context_tokens:
            Hard cap on tokens injected into the child context.
            None = no explicit cap (OpenClaw default budget applies).
    """

    isolation: ContextIsolation = "task-only"
    skills_allowlist: Optional[list[str]] = Field(default_factory=list)
    system_prompt_override: Optional[str] = None
    max_context_tokens: Optional[int] = None
