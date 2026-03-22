"""StatusManager — tracks and normalizes execution status."""

from datetime import datetime, timezone
from typing import Optional

from spawner.models import ExecutionStatus, SpawnResult, StatusResult


class StatusManager:
    """In-memory status tracker for executions.

    Stores status records keyed by execution_id and provides
    normalization between different backend status representations.
    """

    def __init__(self) -> None:
        self._records: dict[str, StatusResult] = {}

    def update(self, status: StatusResult) -> None:
        """Store or update a status record."""
        self._records[status.run_id] = status

    def get(self, execution_id: str) -> Optional[StatusResult]:
        """Retrieve a stored status record."""
        return self._records.get(execution_id)

    def mark_completed(self, execution_id: str, message: Optional[str] = None) -> StatusResult:
        """Mark an execution as completed."""
        now = datetime.now(timezone.utc)
        existing = self._records.get(execution_id)
        started = existing.started_at if existing else now

        record = StatusResult(
            run_id=execution_id,
            status=ExecutionStatus.COMPLETED,
            progress=1.0,
            latest_message=message or "Completed",
            started_at=started,
            updated_at=now,
            ended_at=now,
        )
        self._records[execution_id] = record
        return record

    def mark_failed(self, execution_id: str, message: Optional[str] = None) -> StatusResult:
        """Mark an execution as failed."""
        now = datetime.now(timezone.utc)
        existing = self._records.get(execution_id)
        started = existing.started_at if existing else now

        record = StatusResult(
            run_id=execution_id,
            status=ExecutionStatus.FAILED,
            progress=None,
            latest_message=message or "Failed",
            started_at=started,
            updated_at=now,
            ended_at=now,
        )
        self._records[execution_id] = record
        return record

    def is_terminal(self, execution_id: str) -> bool:
        """Return True if the execution is in a terminal state."""
        record = self._records.get(execution_id)
        if not record:
            return False
        return record.status in (
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
            ExecutionStatus.TIMEOUT,
        )

    def from_spawn_result(self, result: SpawnResult) -> StatusResult:
        """Create a StatusResult from a SpawnResult."""
        now = datetime.now(timezone.utc)
        ended = result.ended_at if result.status in (
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
            ExecutionStatus.TIMEOUT,
        ) else None

        progress = 1.0 if result.status == ExecutionStatus.COMPLETED else None

        record = StatusResult(
            run_id=result.execution_id,
            status=result.status,
            progress=progress,
            latest_message=result.summary or result.error,
            started_at=result.started_at,
            updated_at=now,
            ended_at=ended,
        )
        self._records[result.execution_id] = record
        return record
