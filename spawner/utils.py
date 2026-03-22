"""Shared utilities for spawner internals."""

from datetime import datetime
from typing import Optional

from spawner.models.status import ExecutionStatus


def _map_status(raw: str) -> ExecutionStatus:
    """Map raw string status to ExecutionStatus.

    Uses the extended alias set (done, success, error) for maximum
    backend compatibility.
    """
    mapping = {
        "pending": ExecutionStatus.PENDING,
        "running": ExecutionStatus.RUNNING,
        "completed": ExecutionStatus.COMPLETED,
        "done": ExecutionStatus.COMPLETED,
        "success": ExecutionStatus.COMPLETED,
        "failed": ExecutionStatus.FAILED,
        "error": ExecutionStatus.FAILED,
        "cancelled": ExecutionStatus.CANCELLED,
        "canceled": ExecutionStatus.CANCELLED,
        "timeout": ExecutionStatus.TIMEOUT,
        "timed_out": ExecutionStatus.TIMEOUT,
        "timedout": ExecutionStatus.TIMEOUT,
    }
    return mapping.get(raw, ExecutionStatus.FAILED)


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 datetime string."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
