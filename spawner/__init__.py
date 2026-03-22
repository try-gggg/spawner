"""Spawner — execution adapter layer for ClawTower.

Provides a unified interface for launching agent work:
- spawn_agent: Full agent session via OpenClaw
- run_once: Single LLM call (OpenAI-compatible)
- get_status: Check execution status
- get_final_result: Retrieve normalized final result
"""

from .config import SpawnerConfig
from .models import ExecutionStatus, ModelConfig, SpawnResult, SpawnerRequest, StatusResult
from .spawner import Spawner

__all__ = [
    "ExecutionStatus",
    "ModelConfig",
    "SpawnResult",
    "Spawner",
    "SpawnerConfig",
    "SpawnerRequest",
    "StatusResult",
]

__version__ = "0.1.0"
