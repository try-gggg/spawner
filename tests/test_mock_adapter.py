"""Tests for MockAdapter."""

import pytest

from spawner.execution_adapter.mock_adapter import MockAdapter
from spawner.models import ExecutionStatus, SpawnerRequest


@pytest.fixture
def adapter() -> MockAdapter:
    return MockAdapter()


@pytest.fixture
def failing_adapter() -> MockAdapter:
    return MockAdapter(fail=True)


@pytest.fixture
def delayed_adapter() -> MockAdapter:
    return MockAdapter(delay_status=True)


def make_agent_request(**kwargs) -> SpawnerRequest:
    return SpawnerRequest(
        mode="agent",
        instruction="Write a hello world script",
        **kwargs,
    )


def make_oneshot_request(instruction: str = "What is 2 + 2?", **kwargs) -> SpawnerRequest:
    return SpawnerRequest(
        mode="oneshot",
        instruction=instruction,
        **kwargs,
    )


class TestMockAdapterSpawnAgent:
    def test_returns_completed_status(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        assert result.status == ExecutionStatus.COMPLETED

    def test_returns_agent_mode(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        assert result.mode == "agent"

    def test_execution_id_has_prefix(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        assert result.execution_id.startswith("mock-agent-")

    def test_has_summary(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        assert result.summary is not None

    def test_has_outputs(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        assert result.outputs is not None
        assert len(result.outputs) > 0

    def test_has_timestamps(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        assert result.started_at is not None
        assert result.ended_at is not None

    def test_no_error_on_success(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        assert result.error is None

    def test_failing_adapter_returns_failed(self, failing_adapter: MockAdapter) -> None:
        result = failing_adapter.spawn_agent(make_agent_request())
        assert result.status == ExecutionStatus.FAILED

    def test_failing_adapter_has_error(self, failing_adapter: MockAdapter) -> None:
        result = failing_adapter.spawn_agent(make_agent_request())
        assert result.error is not None

    def test_failing_adapter_no_outputs(self, failing_adapter: MockAdapter) -> None:
        result = failing_adapter.spawn_agent(make_agent_request())
        assert result.outputs is None

    def test_unique_execution_ids(self, adapter: MockAdapter) -> None:
        r1 = adapter.spawn_agent(make_agent_request())
        r2 = adapter.spawn_agent(make_agent_request())
        assert r1.execution_id != r2.execution_id


class TestMockAdapterRunOnce:
    def test_returns_completed_status(self, adapter: MockAdapter) -> None:
        result = adapter.run_once(make_oneshot_request())
        assert result.status == ExecutionStatus.COMPLETED

    def test_returns_oneshot_mode(self, adapter: MockAdapter) -> None:
        result = adapter.run_once(make_oneshot_request())
        assert result.mode == "oneshot"

    def test_execution_id_has_prefix(self, adapter: MockAdapter) -> None:
        result = adapter.run_once(make_oneshot_request())
        assert result.execution_id.startswith("mock-oneshot-")

    def test_summary_includes_instruction(self, adapter: MockAdapter) -> None:
        request = make_oneshot_request("What is 2 + 2?")
        result = adapter.run_once(request)
        assert result.summary is not None
        assert "What is 2 + 2?" in result.summary

    def test_failing_adapter_returns_failed(self, failing_adapter: MockAdapter) -> None:
        result = failing_adapter.run_once(make_oneshot_request())
        assert result.status == ExecutionStatus.FAILED


class TestMockAdapterGetStatus:
    def test_returns_completed_for_known_id(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        status = adapter.get_status(result.execution_id)
        assert status.status == ExecutionStatus.COMPLETED

    def test_returns_run_id(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        status = adapter.get_status(result.execution_id)
        assert status.run_id == result.execution_id

    def test_delay_mode_first_call_running(self, delayed_adapter: MockAdapter) -> None:
        result = delayed_adapter.spawn_agent(make_agent_request())
        status = delayed_adapter.get_status(result.execution_id)
        assert status.status == ExecutionStatus.RUNNING

    def test_delay_mode_second_call_completed(self, delayed_adapter: MockAdapter) -> None:
        result = delayed_adapter.spawn_agent(make_agent_request())
        delayed_adapter.get_status(result.execution_id)  # first call -> RUNNING
        status = delayed_adapter.get_status(result.execution_id)  # second -> COMPLETED
        assert status.status == ExecutionStatus.COMPLETED

    def test_failing_adapter_returns_failed(self, failing_adapter: MockAdapter) -> None:
        status = failing_adapter.get_status("some-id")
        assert status.status == ExecutionStatus.FAILED


class TestMockAdapterGetFinalResult:
    def test_returns_stored_result(self, adapter: MockAdapter) -> None:
        result = adapter.spawn_agent(make_agent_request())
        final = adapter.get_final_result(result.execution_id)
        assert final.execution_id == result.execution_id
        assert final.status == ExecutionStatus.COMPLETED

    def test_unknown_id_returns_completed(self, adapter: MockAdapter) -> None:
        final = adapter.get_final_result("unknown-id")
        assert final.status == ExecutionStatus.COMPLETED

    def test_failing_unknown_id_returns_failed(self, failing_adapter: MockAdapter) -> None:
        final = failing_adapter.get_final_result("unknown-id")
        assert final.status == ExecutionStatus.FAILED
