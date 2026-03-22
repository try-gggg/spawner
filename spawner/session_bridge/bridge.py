"""SessionBridge — structured JSON log emitter.

Emits structured JSON log records via Python's standard logging module.
No database or external dependencies — purely log-based.
"""

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from spawner.models import ExecutionStatus, SpawnResult, StatusResult

logger = logging.getLogger("spawner.session_bridge")


class SessionBridge:
    """Emits structured JSON logs for spawner lifecycle events.

    All events are serialized as JSON dicts and emitted via the
    standard logging module. Consumers can attach log handlers
    (e.g. file handler, structured handler) to capture them.

    Log levels:
        DEBUG  — verbose internal events
        INFO   — lifecycle milestones (started, completed)
        WARNING — transient issues
        ERROR  — failures
    """

    def __init__(self, source: str = "spawner") -> None:
        """Create a SessionBridge.

        Args:
            source: Source identifier included in every log record
        """
        self._source = source

    def emit(
        self,
        event: str,
        level: str = "info",
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """Emit a structured JSON log record.

        Args:
            event: Event name (e.g. "spawn_requested", "execution_completed")
            level: Log level string: debug, info, warning, error
            data: Additional data to include in the log record
        """
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "source": self._source,
            "event": event,
            **(data or {}),
        }
        log_fn = getattr(logger, level.lower(), logger.info)
        log_fn(json.dumps(record))

    def log_spawn_requested(self, execution_id: str, mode: str, instruction: str) -> None:
        """Log a spawn request."""
        self.emit(
            "spawn_requested",
            level="info",
            data={
                "execution_id": execution_id,
                "mode": mode,
                "instruction_preview": instruction[:100],
            },
        )

    def log_execution_started(self, execution_id: str, mode: str) -> None:
        """Log that execution has started."""
        self.emit(
            "execution_started",
            level="info",
            data={"execution_id": execution_id, "mode": mode},
        )

    def log_status_update(self, status: StatusResult) -> None:
        """Log a status update."""
        level = "error" if status.status == ExecutionStatus.FAILED else "info"
        self.emit(
            "status_update",
            level=level,
            data={
                "execution_id": status.run_id,
                "status": status.status.value,
                "progress": status.progress,
                "message": status.latest_message,
            },
        )

    def log_execution_completed(self, result: SpawnResult) -> None:
        """Log a completed execution."""
        level = "error" if result.status in (
            ExecutionStatus.FAILED,
            ExecutionStatus.TIMEOUT,
        ) else "info"

        data: dict[str, Any] = {
            "execution_id": result.execution_id,
            "mode": result.mode,
            "status": result.status.value,
        }
        if result.summary:
            data["summary_preview"] = result.summary[:100]
        if result.error:
            data["error"] = result.error
        if result.outputs:
            data["output_count"] = len(result.outputs)
        if result.started_at and result.ended_at:
            duration = (result.ended_at - result.started_at).total_seconds()
            data["duration_seconds"] = round(duration, 2)

        self.emit("execution_completed", level=level, data=data)

    def log_error(self, execution_id: str, error: str, context: Optional[str] = None) -> None:
        """Log an error."""
        data: dict[str, Any] = {"execution_id": execution_id, "error": error}
        if context:
            data["context"] = context
        self.emit("execution_error", level="error", data=data)
