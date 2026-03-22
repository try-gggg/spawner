"""Integration tests for the Spawner facade."""

import logging
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from spawner import ExecutionStatus, SpawnResult, Spawner, SpawnerConfig, SpawnerRequest
from spawner.execution_adapter.mock_adapter import MockAdapter


@pytest.fixture
def mock_adapter() -> MockAdapter:
    return MockAdapter()


@pytest.fixture
def failing_adapter() -> MockAdapter:
    return MockAdapter(fail=True)


@pytest.fixture
def delayed_adapter() -> MockAdapter:
    return MockAdapter(delay_status=True)


@pytest.fixture
def spawner(mock_adapter: MockAdapter) -> Spawner:
    return Spawner(adapter=mock_adapter)


@pytest.fixture
def failing_spawner(failing_adapter: MockAdapter) -> Spawner:
    return Spawner(adapter=failing_adapter)


def agent_request(**kwargs) -> SpawnerRequest:
    return SpawnerRequest(
        mode="agent",
        instruction="Build a Python CLI tool",
        **kwargs,
    )


def oneshot_request(instruction: str = "Summarize this text in one sentence.", **kwargs) -> SpawnerRequest:
    return SpawnerRequest(
        mode="oneshot",
        instruction=instruction,
        **kwargs,
    )


class TestSpawnerSpawnAgent:
    def test_returns_spawn_result(self, spawner: Spawner) -> None:
        result = spawner.spawn_agent(agent_request())
        assert isinstance(result, SpawnResult)

    def test_completed_status(self, spawner: Spawner) -> None:
        result = spawner.spawn_agent(agent_request())
        assert result.status == ExecutionStatus.COMPLETED

    def test_agent_mode(self, spawner: Spawner) -> None:
        result = spawner.spawn_agent(agent_request())
        assert result.mode == "agent"

    def test_has_execution_id(self, spawner: Spawner) -> None:
        result = spawner.spawn_agent(agent_request())
        assert result.execution_id

    def test_failing_adapter(self, failing_spawner: Spawner) -> None:
        result = failing_spawner.spawn_agent(agent_request())
        assert result.status == ExecutionStatus.FAILED

    def test_logs_emitted(self, spawner: Spawner, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger="spawner.session_bridge"):
            spawner.spawn_agent(agent_request())
        # Should have at least spawn_requested and execution_completed events
        log_text = caplog.text
        assert "spawn_requested" in log_text
        assert "execution_completed" in log_text


class TestSpawnerRunOnce:
    def test_returns_spawn_result(self, spawner: Spawner) -> None:
        result = spawner.run_once(oneshot_request())
        assert isinstance(result, SpawnResult)

    def test_completed_status(self, spawner: Spawner) -> None:
        result = spawner.run_once(oneshot_request())
        assert result.status == ExecutionStatus.COMPLETED

    def test_oneshot_mode(self, spawner: Spawner) -> None:
        result = spawner.run_once(oneshot_request())
        assert result.mode == "oneshot"

    def test_summary_includes_instruction(self, spawner: Spawner) -> None:
        result = spawner.run_once(oneshot_request("What is 1+1?"))
        assert result.summary is not None
        assert "What is 1+1?" in result.summary

    def test_failing_adapter(self, failing_spawner: Spawner) -> None:
        result = failing_spawner.run_once(oneshot_request())
        assert result.status == ExecutionStatus.FAILED


class TestSpawnerGetStatus:
    def test_returns_status_result_for_known_id(self, spawner: Spawner) -> None:
        from spawner.models import StatusResult
        result = spawner.spawn_agent(agent_request())
        status = spawner.get_status(result.execution_id)
        assert isinstance(status, StatusResult)
        assert status.run_id == result.execution_id

    def test_terminal_uses_cache(self, spawner: Spawner) -> None:
        """After a completed spawn, get_status should return cached result."""
        result = spawner.spawn_agent(agent_request())
        # First call
        s1 = spawner.get_status(result.execution_id)
        # Second call (should use cache since terminal)
        s2 = spawner.get_status(result.execution_id)
        assert s1.status == s2.status == ExecutionStatus.COMPLETED

    def test_delayed_adapter_hits_adapter(self) -> None:
        """Non-terminal status should query the live adapter, not the cache."""
        adapter = MockAdapter(delay_status=True)
        sp = Spawner(adapter=adapter)
        # Use an ID that was never spawned through the Spawner, so nothing is
        # cached as terminal. The status_manager has no entry for this ID, so
        # get_status() falls through to the live adapter, which returns RUNNING
        # on the first call (delay_status=True).
        unknown_id = "mock-agent-not-in-cache"
        status = sp.get_status(unknown_id)
        assert status.status == ExecutionStatus.RUNNING


class TestSpawnerGetFinalResult:
    def test_returns_spawn_result(self, spawner: Spawner) -> None:
        result = spawner.spawn_agent(agent_request())
        final = spawner.get_final_result(result.execution_id)
        assert isinstance(final, SpawnResult)
        assert final.execution_id == result.execution_id

    def test_completed_status(self, spawner: Spawner) -> None:
        result = spawner.spawn_agent(agent_request())
        final = spawner.get_final_result(result.execution_id)
        assert final.status == ExecutionStatus.COMPLETED


class TestSpawnerConfig:
    def test_mock_config_uses_mock_adapter(self) -> None:
        config = SpawnerConfig(adapter="mock")
        sp = Spawner(config=config)
        result = sp.spawn_agent(agent_request())
        assert result.status == ExecutionStatus.COMPLETED

    def test_adapter_override_takes_precedence(self) -> None:
        config = SpawnerConfig(adapter="openclaw")  # would use OpenClawAdapter
        mock = MockAdapter()
        sp = Spawner(config=config, adapter=mock)
        # Should use mock, not openclaw
        result = sp.spawn_agent(agent_request())
        assert result.execution_id.startswith("mock-agent-")


class TestSpawnerClose:
    def test_close_without_adapter_close_does_not_raise(self) -> None:
        """Spawner.close() should be callable even if adapter has no close() method."""
        sp = Spawner(adapter=MockAdapter())
        sp.close()  # MockAdapter has no close(); should not raise

    def test_context_manager_returns_valid_result(self) -> None:
        """Spawner used as context manager should work and spawn_agent should return a valid result."""
        with Spawner(adapter=MockAdapter()) as sp:
            result = sp.spawn_agent(agent_request())
        assert isinstance(result, SpawnResult)
        assert result.status == ExecutionStatus.COMPLETED

    def test_close_calls_adapter_close_if_present(self) -> None:
        """If the adapter has a close() method, Spawner.close() should call it."""
        mock_adapter = MagicMock()
        sp = Spawner(adapter=mock_adapter)
        sp.close()
        assert mock_adapter.close.called


class TestContextPolicy:
    """Tests for ContextPolicy model and SpawnerRequest integration."""

    def test_spawner_request_default_context_policy(self) -> None:
        """SpawnerRequest defaults to task-only isolation with empty skills_allowlist."""
        from spawner.models import SpawnerRequest

        req = SpawnerRequest(instruction="do something")
        assert req.context_policy.isolation == "task-only"
        assert req.context_policy.skills_allowlist == []

    def test_spawner_request_allowed_skills_deprecated(self) -> None:
        """allowed_skills triggers DeprecationWarning and migrates to context_policy."""
        import warnings

        from spawner.models import SpawnerRequest

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            req = SpawnerRequest(instruction="do something", allowed_skills=["skill-a"])

        assert any(issubclass(warning.category, DeprecationWarning) for warning in w)
        assert req.context_policy.skills_allowlist == ["skill-a"]

    def test_context_policy_full_isolation(self) -> None:
        """ContextPolicy with isolation=full is valid and has empty skills by default."""
        from spawner.models import ContextPolicy

        policy = ContextPolicy(isolation="full")
        assert policy.isolation == "full"
        assert policy.skills_allowlist == []

    def test_context_policy_inherit_isolation(self) -> None:
        """ContextPolicy with isolation=inherit is valid."""
        from spawner.models import ContextPolicy

        policy = ContextPolicy(isolation="inherit")
        assert policy.isolation == "inherit"

    def test_allowed_skills_not_migrated_when_context_policy_already_set(self) -> None:
        """allowed_skills does not overwrite an explicitly set skills_allowlist."""
        import warnings

        from spawner.models import ContextPolicy, SpawnerRequest

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            req = SpawnerRequest(
                instruction="do something",
                allowed_skills=["old-skill"],
                context_policy=ContextPolicy(skills_allowlist=["new-skill"]),
            )

        # Warning still fires (deprecated field was provided)
        assert any(issubclass(warning.category, DeprecationWarning) for warning in w)
        # But existing explicit value wins — not overwritten
        assert req.context_policy.skills_allowlist == ["new-skill"]

    def test_context_policy_system_prompt_override(self) -> None:
        """ContextPolicy stores system_prompt_override correctly."""
        from spawner.models import ContextPolicy

        policy = ContextPolicy(system_prompt_override="You are a validator.")
        assert policy.system_prompt_override == "You are a validator."
        assert policy.isolation == "task-only"
