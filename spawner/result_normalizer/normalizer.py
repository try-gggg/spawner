"""ResultNormalizer — converts backend output to standard SpawnResult shape."""

from datetime import datetime, timezone
from typing import Any, Optional

from spawner.models import ExecutionStatus, SpawnResult


class ResultNormalizer:
    """Converts raw backend API responses into normalized SpawnResult objects.

    Different backends return different shapes. This class provides
    a single normalization layer so the rest of the system works
    with a consistent SpawnResult regardless of which backend was used.
    """

    def normalize_agent_response(
        self,
        raw: dict[str, Any],
        execution_id: str,
        started_at: Optional[datetime] = None,
    ) -> SpawnResult:
        """Normalize an agent spawn response from any backend.

        Args:
            raw: Raw response dict from the backend
            execution_id: The assigned execution ID
            started_at: When the execution started

        Returns:
            Normalized SpawnResult
        """
        now = datetime.now(timezone.utc)
        raw_status = raw.get("status", "running").lower()
        status = _map_status(raw_status)

        return SpawnResult(
            execution_id=execution_id,
            mode="agent",
            status=status,
            summary=raw.get("summary") or raw.get("message"),
            outputs=raw.get("outputs") or raw.get("artifacts"),
            error=raw.get("error"),
            started_at=started_at or _parse_dt(raw.get("startedAt")) or now,
            ended_at=_parse_dt(raw.get("endedAt")) or (now if _is_terminal(status) else None),
        )

    def normalize_oneshot_response(
        self,
        raw: dict[str, Any],
        execution_id: str,
        started_at: Optional[datetime] = None,
    ) -> SpawnResult:
        """Normalize an OpenAI-compatible chat completion response.

        Args:
            raw: Raw response dict (OpenAI chat completions format)
            execution_id: The assigned execution ID
            started_at: When the execution started

        Returns:
            Normalized SpawnResult
        """
        now = datetime.now(timezone.utc)
        choices = raw.get("choices", [])
        content = None
        if choices:
            content = choices[0].get("message", {}).get("content")

        error = raw.get("error")
        status = ExecutionStatus.FAILED if error else ExecutionStatus.COMPLETED

        return SpawnResult(
            execution_id=execution_id,
            mode="oneshot",
            status=status,
            summary=content,
            outputs=None,
            error=str(error) if error else None,
            started_at=started_at or now,
            ended_at=now,
        )

    def normalize_final_result(
        self,
        raw: dict[str, Any],
        execution_id: str,
    ) -> SpawnResult:
        """Normalize a final result response (from get_final_result endpoint).

        Args:
            raw: Raw response dict
            execution_id: The execution identifier

        Returns:
            Normalized SpawnResult
        """
        raw_status = raw.get("status", "completed").lower()
        status = _map_status(raw_status)
        now = datetime.now(timezone.utc)

        return SpawnResult(
            execution_id=execution_id,
            mode=raw.get("mode", "agent"),
            status=status,
            summary=raw.get("summary") or raw.get("result") or raw.get("message"),
            outputs=raw.get("outputs") or raw.get("artifacts"),
            error=raw.get("error"),
            started_at=_parse_dt(raw.get("startedAt") or raw.get("started_at")),
            ended_at=_parse_dt(raw.get("endedAt") or raw.get("ended_at")) or now,
        )


def _map_status(raw: str) -> ExecutionStatus:
    """Map raw string status to ExecutionStatus."""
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


def _is_terminal(status: ExecutionStatus) -> bool:
    """Return True if status is a terminal state."""
    return status in (
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.TIMEOUT,
    )


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 datetime string."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
