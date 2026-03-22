"""MockAdapter — deterministic fake results for testing."""

import uuid
from datetime import datetime, timezone
from typing import Optional

from spawner.models import ExecutionStatus, SpawnResult, SpawnerRequest, StatusResult

from .base import AbstractAdapter


class MockAdapter(AbstractAdapter):
    """Mock adapter that returns deterministic fake results immediately.

    Useful for unit tests and local development without a running
    OpenClaw gateway.
    """

    def __init__(self, fail: bool = False, delay_status: bool = False) -> None:
        """Create a MockAdapter.

        Args:
            fail: If True, all calls return FAILED status
            delay_status: If True, get_status returns RUNNING on first call
        """
        self._fail = fail
        self._delay_status = delay_status
        self._status_call_counts: dict[str, int] = {}
        self._store: dict[str, SpawnResult] = {}

    def spawn_agent(self, request: SpawnerRequest) -> SpawnResult:
        """Return a fake COMPLETED (or FAILED) agent spawn result."""
        execution_id = f"mock-agent-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc)
        status = ExecutionStatus.FAILED if self._fail else ExecutionStatus.COMPLETED

        result = SpawnResult(
            execution_id=execution_id,
            mode="agent",
            status=status,
            summary="Mock agent completed successfully" if not self._fail else None,
            outputs={"artifact": "mock_output.txt"} if not self._fail else None,
            error="Mock failure" if self._fail else None,
            started_at=now,
            ended_at=now,
        )
        self._store[execution_id] = result
        return result

    def run_once(self, request: SpawnerRequest) -> SpawnResult:
        """Return a fake COMPLETED (or FAILED) oneshot result."""
        execution_id = f"mock-oneshot-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc)
        status = ExecutionStatus.FAILED if self._fail else ExecutionStatus.COMPLETED

        result = SpawnResult(
            execution_id=execution_id,
            mode="oneshot",
            status=status,
            summary="Mock response: " + request.instruction[:50] if not self._fail else None,
            outputs=None,
            error="Mock failure" if self._fail else None,
            started_at=now,
            ended_at=now,
        )
        self._store[execution_id] = result
        return result

    def get_status(self, execution_id: str) -> StatusResult:
        """Return RUNNING on first call (if delay_status), COMPLETED after."""
        call_count = self._status_call_counts.get(execution_id, 0)
        self._status_call_counts[execution_id] = call_count + 1

        if self._fail:
            return StatusResult(
                run_id=execution_id,
                status=ExecutionStatus.FAILED,
                progress=None,
                latest_message="Mock failure",
                started_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            )

        if self._delay_status and call_count == 0:
            return StatusResult(
                run_id=execution_id,
                status=ExecutionStatus.RUNNING,
                progress=0.5,
                latest_message="Mock agent is running",
                started_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            )

        return StatusResult(
            run_id=execution_id,
            status=ExecutionStatus.COMPLETED,
            progress=1.0,
            latest_message="Mock completed",
            started_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
        )

    def get_final_result(self, execution_id: str) -> SpawnResult:
        """Return the stored result or a default completed result."""
        if execution_id in self._store:
            return self._store[execution_id]

        now = datetime.now(timezone.utc)
        return SpawnResult(
            execution_id=execution_id,
            mode="agent",
            status=ExecutionStatus.FAILED if self._fail else ExecutionStatus.COMPLETED,
            summary="Mock result",
            outputs=None,
            error="Mock failure" if self._fail else None,
            started_at=now,
            ended_at=now,
        )
