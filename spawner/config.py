"""SpawnerConfig — configuration with env var overrides."""

import os
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class SpawnerConfig(BaseSettings):
    """Configuration for the Spawner.

    All fields can be overridden via environment variables with the
    SPAWNER_ prefix, e.g. SPAWNER_BACKEND_URL, SPAWNER_MODEL.
    """

    # OpenClaw gateway URL
    backend_url: str = Field(
        default=os.getenv("SPAWNER_BACKEND_URL", "http://localhost:18789"),
        description="Base URL of the OpenClaw gateway",
    )

    # Default model for run_once
    model: str = Field(
        default="default",
        description="Model identifier for oneshot calls. Use 'default' to let OpenClaw resolve the model via its routing config.",
    )

    # Adapter to use: "mock" or "openclaw"
    adapter: str = Field(
        default="openclaw",
        description="Execution adapter: 'mock' or 'openclaw'",
    )

    # HTTP timeout in seconds
    http_timeout: float = Field(
        default=60.0,
        description="HTTP timeout in seconds for adapter calls",
    )

    # Default agent task timeout in minutes
    default_timeout_min: int = Field(
        default=30,
        description="Default agent task timeout in minutes",
    )

    # Auth token for the OpenClaw gateway
    # Can also be set via OPENCLAW_GATEWAY_TOKEN env var (checked in adapter)
    token: str = Field(
        default="",
        description="Bearer token for OpenClaw gateway authentication. "
        "Also read from OPENCLAW_GATEWAY_TOKEN env var if not set here.",
    )

    model_config = {"env_prefix": "SPAWNER_", "case_sensitive": False}
