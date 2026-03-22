"""ExecutionStatus enum for spawner."""

from enum import Enum


class ExecutionStatus(str, Enum):
    """Status of a spawner execution."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
