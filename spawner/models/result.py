"""SpawnResult and StatusResult models."""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

from .status import ExecutionStatus


class SpawnResult(BaseModel):
    """Result of a spawn_agent or run_once call."""

    execution_id: str = Field(..., description="Unique execution identifier")
    mode: str = Field(..., description="Execution mode: agent or oneshot")
    status: ExecutionStatus = Field(..., description="Final execution status")
    summary: Optional[str] = Field(None, description="Short summary of what was done")
    outputs: Optional[dict[str, Any]] = Field(None, description="Output artifacts as key-value pairs")
    error: Optional[str] = Field(None, description="Error message if failed")
    started_at: Optional[datetime] = Field(None, description="When execution started")
    ended_at: Optional[datetime] = Field(None, description="When execution ended")


class StatusResult(BaseModel):
    """Current status of a running or completed execution."""

    run_id: str = Field(..., description="Execution identifier")
    status: ExecutionStatus = Field(..., description="Current status")
    progress: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Progress as fraction 0.0-1.0"
    )
    latest_message: Optional[str] = Field(None, description="Most recent status message")
    started_at: Optional[datetime] = Field(None, description="When execution started")
    updated_at: Optional[datetime] = Field(None, description="Last status update time")
    ended_at: Optional[datetime] = Field(None, description="When execution ended (if done)")
