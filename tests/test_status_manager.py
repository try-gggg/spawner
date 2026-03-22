"""Tests for StatusManager."""

from datetime import datetime, timezone

import pytest

from spawner.models import ExecutionStatus, SpawnResult, StatusResult
from spawner.status_manager.manager import StatusManager


@pytest.fixture
def manager() -> StatusManager:
    return StatusManager()


def make_status(run_id: str = "run-1", status: ExecutionStatus = ExecutionStatus.RUNNING) -> StatusResult:
    now = datetime.now(timezone.utc)
    return StatusResult(
        run_id=run_id,
        status=status,
        progress=0.5,
        latest_message="In progress",
        started_at=now,
        updated_at=now,
    )


def make_spawn_result(
    execution_id: str = "exec-1",
    status: ExecutionStatus = ExecutionStatus.COMPLETED,
) -> SpawnResult:
    now = datetime.now(timezone.utc)
    return SpawnResult(
        execution_id=execution_id,
        mode="agent",
        status=status,
        summary="Done",
        started_at=now,
        ended_at=now,
    )


class TestStatusManagerUpdate:
    def test_stores_status(self, manager: StatusManager) -> None:
        s = make_status("run-1", ExecutionStatus.RUNNING)
        manager.update(s)
        retrieved = manager.get("run-1")
        assert retrieved is not None
        assert retrieved.status == ExecutionStatus.RUNNING

    def test_returns_none_for_unknown(self, manager: StatusManager) -> None:
        assert manager.get("nonexistent") is None

    def test_overwrites_existing(self, manager: StatusManager) -> None:
        s1 = make_status("run-1", ExecutionStatus.RUNNING)
        s2 = make_status("run-1", ExecutionStatus.COMPLETED)
        manager.update(s1)
        manager.update(s2)
        assert manager.get("run-1").status == ExecutionStatus.COMPLETED


class TestStatusManagerMarkCompleted:
    def test_marks_as_completed(self, manager: StatusManager) -> None:
        record = manager.mark_completed("exec-1", "All done!")
        assert record.status == ExecutionStatus.COMPLETED
        assert record.latest_message == "All done!"
        assert record.progress == 1.0
        assert record.ended_at is not None

    def test_default_message(self, manager: StatusManager) -> None:
        record = manager.mark_completed("exec-2")
        assert record.latest_message == "Completed"

    def test_persists_in_store(self, manager: StatusManager) -> None:
        manager.mark_completed("exec-3")
        assert manager.get("exec-3").status == ExecutionStatus.COMPLETED


class TestStatusManagerMarkFailed:
    def test_marks_as_failed(self, manager: StatusManager) -> None:
        record = manager.mark_failed("exec-1", "Crashed!")
        assert record.status == ExecutionStatus.FAILED
        assert record.latest_message == "Crashed!"
        assert record.ended_at is not None

    def test_default_message(self, manager: StatusManager) -> None:
        record = manager.mark_failed("exec-2")
        assert record.latest_message == "Failed"


class TestStatusManagerIsTerminal:
    @pytest.mark.parametrize("status", [
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.TIMEOUT,
    ])
    def test_terminal_statuses(self, manager: StatusManager, status: ExecutionStatus) -> None:
        s = make_status("run-x", status)
        manager.update(s)
        assert manager.is_terminal("run-x") is True

    @pytest.mark.parametrize("status", [
        ExecutionStatus.PENDING,
        ExecutionStatus.RUNNING,
    ])
    def test_non_terminal_statuses(self, manager: StatusManager, status: ExecutionStatus) -> None:
        s = make_status("run-y", status)
        manager.update(s)
        assert manager.is_terminal("run-y") is False

    def test_unknown_id_not_terminal(self, manager: StatusManager) -> None:
        assert manager.is_terminal("does-not-exist") is False


class TestStatusManagerFromSpawnResult:
    def test_completed_result(self, manager: StatusManager) -> None:
        result = make_spawn_result("exec-1", ExecutionStatus.COMPLETED)
        status = manager.from_spawn_result(result)
        assert status.run_id == "exec-1"
        assert status.status == ExecutionStatus.COMPLETED
        assert status.progress == 1.0

    def test_failed_result(self, manager: StatusManager) -> None:
        result = make_spawn_result("exec-2", ExecutionStatus.FAILED)
        status = manager.from_spawn_result(result)
        assert status.status == ExecutionStatus.FAILED
        assert status.progress is None

    def test_running_result(self, manager: StatusManager) -> None:
        now = datetime.now(timezone.utc)
        result = SpawnResult(
            execution_id="exec-3",
            mode="agent",
            status=ExecutionStatus.RUNNING,
            started_at=now,
        )
        status = manager.from_spawn_result(result)
        assert status.status == ExecutionStatus.RUNNING
        assert status.ended_at is None

    def test_stores_in_manager(self, manager: StatusManager) -> None:
        result = make_spawn_result("exec-4")
        manager.from_spawn_result(result)
        assert manager.get("exec-4") is not None
