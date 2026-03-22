"""Abstract base class for execution adapters."""

from abc import ABC, abstractmethod

from spawner.models import SpawnResult, SpawnerRequest, StatusResult


class AbstractAdapter(ABC):
    """Base interface all execution adapters must implement."""

    @abstractmethod
    def spawn_agent(self, request: SpawnerRequest) -> SpawnResult:
        """Launch a long-running agent session.

        Args:
            request: SpawnerRequest with mode="agent"

        Returns:
            SpawnResult with execution_id and initial status
        """

    @abstractmethod
    def run_once(self, request: SpawnerRequest) -> SpawnResult:
        """Execute a single LLM call (oneshot).

        Args:
            request: SpawnerRequest with mode="oneshot"

        Returns:
            SpawnResult with completed result
        """

    @abstractmethod
    def get_status(self, execution_id: str) -> StatusResult:
        """Get current status of an execution.

        Args:
            execution_id: The execution identifier

        Returns:
            StatusResult with current status and progress
        """

    @abstractmethod
    def get_final_result(self, execution_id: str) -> SpawnResult:
        """Get the final result of a completed execution.

        Args:
            execution_id: The execution identifier

        Returns:
            SpawnResult with final status and outputs
        """
