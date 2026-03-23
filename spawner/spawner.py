"""Spawner — main facade class."""

from typing import Optional

from .config import SpawnerConfig
from .execution_adapter import AbstractAdapter, MockAdapter, OpenClawAdapter
from .models import ExecutionStatus, SpawnResult, SpawnerRequest, StatusResult
from .session_bridge import SessionBridge
from .status_manager import StatusManager

_TERMINAL = {
    ExecutionStatus.COMPLETED,
    ExecutionStatus.FAILED,
    ExecutionStatus.CANCELLED,
    ExecutionStatus.TIMEOUT,
}


class Spawner:
    """Main facade for launching agent work.

    Provides a unified interface for:
    - spawn_agent: Launch a long-running agent session
    - run_once: Execute a single LLM call
    - get_status: Check current execution status
    - get_final_result: Retrieve normalized final result

    Usage::

        config = SpawnerConfig(adapter="mock")
        spawner = Spawner(config=config)

        result = spawner.spawn_agent(SpawnerRequest(
            mode="agent",
            instruction="Write a hello world script",
        ))
        print(result.status)
    """

    def __init__(
        self,
        config: Optional[SpawnerConfig] = None,
        adapter: Optional[AbstractAdapter] = None,
        skip_probe: bool = False,
    ) -> None:
        """Create a Spawner.

        Args:
            config: SpawnerConfig (loaded from env if not provided)
            adapter: Explicit adapter override (skips config.adapter selection)
            skip_probe: If True, skip the gateway capability probe when building
                an OpenClawAdapter.  Useful in test/CI environments without a
                live gateway.
        """
        self._config = config or SpawnerConfig()
        self._skip_probe = skip_probe
        self._adapter = adapter or self._build_adapter()
        self._status_manager = StatusManager()
        self._bridge = SessionBridge()

    def close(self) -> None:
        """Close the adapter and release any held resources."""
        if hasattr(self._adapter, "close"):
            self._adapter.close()

    def __enter__(self) -> "Spawner":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _build_adapter(self) -> AbstractAdapter:
        """Build adapter from config."""
        if self._config.adapter == "mock":
            return MockAdapter()
        return OpenClawAdapter(config=self._config, skip_probe=self._skip_probe)

    def spawn_agent(self, request: SpawnerRequest) -> SpawnResult:
        """Launch a long-running agent session.

        Args:
            request: SpawnerRequest with mode="agent"

        Returns:
            SpawnResult with execution_id and initial status
        """
        self._bridge.log_spawn_requested(
            execution_id="pending",
            mode="agent",
            instruction=request.instruction,
        )

        result = self._adapter.spawn_agent(request)

        self._bridge.log_execution_started(result.execution_id, "agent")
        self._status_manager.from_spawn_result(result)
        if result.status in _TERMINAL:
            self._bridge.log_execution_completed(result)

        return result

    def run_once(self, request: SpawnerRequest) -> SpawnResult:
        """Execute a single LLM call.

        Args:
            request: SpawnerRequest with mode="oneshot"

        Returns:
            SpawnResult with the LLM response
        """
        self._bridge.log_spawn_requested(
            execution_id="pending",
            mode="oneshot",
            instruction=request.instruction,
        )

        result = self._adapter.run_once(request)

        self._bridge.log_execution_started(result.execution_id, "oneshot")
        self._status_manager.from_spawn_result(result)
        if result.status in _TERMINAL:
            self._bridge.log_execution_completed(result)

        return result

    def get_status(self, execution_id: str) -> StatusResult:
        """Get current status of an execution.

        First checks local status_manager cache, then queries the adapter.

        Args:
            execution_id: The execution identifier

        Returns:
            StatusResult with current status
        """
        # Check cache first for terminal states
        cached = self._status_manager.get(execution_id)
        if cached and self._status_manager.is_terminal(execution_id):
            return cached

        status = self._adapter.get_status(execution_id)
        self._status_manager.update(status)
        self._bridge.log_status_update(status)
        return status

    def get_final_result(self, execution_id: str) -> SpawnResult:
        """Get the final result of a completed execution.

        Args:
            execution_id: The execution identifier

        Returns:
            SpawnResult with final status and outputs
        """
        result = self._adapter.get_final_result(execution_id)
        self._status_manager.from_spawn_result(result)
        self._bridge.log_execution_completed(result)
        return result
