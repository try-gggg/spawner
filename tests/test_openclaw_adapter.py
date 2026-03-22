"""Tests for OpenClawAdapter with mocked HTTP calls."""

import json
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from spawner.config import SpawnerConfig
from spawner.execution_adapter.openclaw_adapter import OpenClawAdapter, _map_status, _parse_dt
from spawner.models import ExecutionStatus, SpawnerRequest


def make_config(model: str = "test-model", **kwargs) -> SpawnerConfig:
    return SpawnerConfig(
        backend_url="http://localhost:4717",
        model=model,
        **kwargs,
    )


def make_agent_request(**kwargs) -> SpawnerRequest:
    return SpawnerRequest(
        mode="agent",
        instruction="Do something useful",
        **kwargs,
    )


def make_oneshot_request(**kwargs) -> SpawnerRequest:
    return SpawnerRequest(
        mode="oneshot",
        instruction="What is the capital of France?",
        **kwargs,
    )


def mock_response(status_code: int = 200, json_data: Any = None) -> MagicMock:
    """Create a mock httpx Response."""
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.text = json.dumps(json_data or {})
    if status_code >= 400:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            message=f"HTTP {status_code}",
            request=MagicMock(),
            response=resp,
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


class TestOpenClawAdapterSpawnAgent:
    def test_successful_spawn(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        response_data = {"sessionId": "sess-abc123", "status": "running"}
        with patch.object(adapter._client, "post", return_value=mock_response(200, response_data)):
            result = adapter.spawn_agent(make_agent_request())

        assert result.execution_id == "sess-abc123"
        assert result.mode == "agent"
        assert result.status == ExecutionStatus.RUNNING

    def test_spawn_uses_id_fallback(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        response_data = {"id": "fallback-id", "status": "running"}
        with patch.object(adapter._client, "post", return_value=mock_response(200, response_data)):
            result = adapter.spawn_agent(make_agent_request())

        assert result.execution_id == "fallback-id"

    def test_spawn_with_context(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        response_data = {"sessionId": "sess-ctx", "status": "running"}
        captured = {}

        def capture_post(url, json=None, headers=None):
            captured["payload"] = json
            return mock_response(200, response_data)

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(make_agent_request(context="Use Python 3.12"))

        assert "Use Python 3.12" in captured["payload"]["task"]

    def test_http_error_returns_failed(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        with patch.object(adapter._client, "post", return_value=mock_response(500, {})):
            result = adapter.spawn_agent(make_agent_request())

        assert result.status == ExecutionStatus.FAILED
        assert result.error is not None
        assert "500" in result.error

    def test_request_error_returns_failed(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        with patch.object(
            adapter._client, "post", side_effect=httpx.ConnectError("Connection refused")
        ):
            result = adapter.spawn_agent(make_agent_request())

        assert result.status == ExecutionStatus.FAILED
        assert "Request error" in result.error

    def test_timeout_exception_returns_failed(self) -> None:
        """httpx.TimeoutException is a subclass of RequestError and should be caught."""
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        with patch.object(
            adapter._client, "post", side_effect=httpx.TimeoutException("Request timed out")
        ):
            result = adapter.spawn_agent(make_agent_request())

        assert result.status == ExecutionStatus.FAILED
        assert "Request error" in result.error


class TestOpenClawAdapterRunOnce:
    def test_successful_run_once(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        response_data = {
            "id": "chatcmpl-123",
            "choices": [{"message": {"content": "Paris is the capital of France."}}],
        }
        with patch.object(adapter._client, "post", return_value=mock_response(200, response_data)):
            result = adapter.run_once(make_oneshot_request())

        assert result.execution_id == "chatcmpl-123"
        assert result.mode == "oneshot"
        assert result.status == ExecutionStatus.COMPLETED
        assert "Paris" in result.summary

    def test_uses_default_model(self) -> None:
        config = make_config("my-model")
        adapter = OpenClawAdapter(config=config)

        response_data = {"id": "r1", "choices": [{"message": {"content": "ok"}}]}
        captured = {}

        def capture_post(url, json=None, headers=None):
            captured["payload"] = json
            return mock_response(200, response_data)

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.run_once(make_oneshot_request())

        assert captured["payload"]["model"] == "my-model"

    def test_uses_model_config_override(self) -> None:
        from spawner.models import ModelConfig

        config = make_config("default-model")
        adapter = OpenClawAdapter(config=config)

        response_data = {"id": "r2", "choices": [{"message": {"content": "ok"}}]}
        captured = {}

        def capture_post(url, json=None, headers=None):
            captured["payload"] = json
            return mock_response(200, response_data)

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.run_once(
                make_oneshot_request(
                    llm_config=ModelConfig(model="override-model", temperature=0.5)
                )
            )

        assert captured["payload"]["model"] == "override-model"
        assert captured["payload"]["temperature"] == 0.5

    def test_system_message_added_from_context(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        response_data = {"id": "r3", "choices": [{"message": {"content": "ok"}}]}
        captured = {}

        def capture_post(url, json=None, headers=None):
            captured["payload"] = json
            return mock_response(200, response_data)

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.run_once(make_oneshot_request(context="You are a geography expert."))

        messages = captured["payload"]["messages"]
        assert messages[0]["role"] == "system"
        assert "geography" in messages[0]["content"]

    def test_http_error_returns_failed(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        with patch.object(adapter._client, "post", return_value=mock_response(429, {})):
            result = adapter.run_once(make_oneshot_request())

        assert result.status == ExecutionStatus.FAILED

    def test_empty_choices_returns_none_summary(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        response_data = {"id": "r4", "choices": []}
        with patch.object(adapter._client, "post", return_value=mock_response(200, response_data)):
            result = adapter.run_once(make_oneshot_request())

        assert result.summary is None

    def test_timeout_exception_returns_failed(self) -> None:
        """httpx.TimeoutException is a subclass of RequestError and should be caught by run_once."""
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        with patch.object(
            adapter._client, "post", side_effect=httpx.TimeoutException("Request timed out")
        ):
            result = adapter.run_once(make_oneshot_request())

        assert result.status == ExecutionStatus.FAILED
        assert "Request error" in result.error


class TestOpenClawAdapterGetStatus:
    def test_successful_status(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        response_data = {
            "status": "running",
            "progress": 0.6,
            "latestMessage": "Working on step 3",
        }
        with patch.object(adapter._client, "get", return_value=mock_response(200, response_data)):
            status = adapter.get_status("exec-123")

        assert status.run_id == "exec-123"
        assert status.status == ExecutionStatus.RUNNING
        assert status.progress == 0.6
        assert status.latest_message == "Working on step 3"

    def test_error_returns_failed(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        with patch.object(adapter._client, "get", return_value=mock_response(404, {})):
            status = adapter.get_status("missing-id")

        assert status.status == ExecutionStatus.FAILED


class TestOpenClawAdapterGetFinalResult:
    def test_successful_final_result(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        response_data = {
            "status": "completed",
            "mode": "agent",
            "summary": "All done!",
            "outputs": {"result": "result.txt"},
        }
        with patch.object(adapter._client, "get", return_value=mock_response(200, response_data)):
            result = adapter.get_final_result("exec-456")

        assert result.execution_id == "exec-456"
        assert result.status == ExecutionStatus.COMPLETED
        assert result.summary == "All done!"
        assert result.outputs == {"result": "result.txt"}

    def test_error_returns_failed(self) -> None:
        config = make_config()
        adapter = OpenClawAdapter(config=config)

        with patch.object(adapter._client, "get", return_value=mock_response(500, {})):
            result = adapter.get_final_result("bad-id")

        assert result.status == ExecutionStatus.FAILED


class TestOpenClawAdapterContextPolicy:
    """Tests for ContextPolicy integration in spawn_agent()."""

    def _make_capture_adapter(self):
        config = make_config()
        adapter = OpenClawAdapter(config=config)
        response_data = {"sessionId": "sess-ctx-policy", "status": "running"}
        captured = {}

        def capture_post(url, json=None, headers=None):
            captured["payload"] = json
            return mock_response(200, response_data)

        return adapter, captured, capture_post

    def test_spawn_agent_sends_context_policy_isolation(self) -> None:
        """spawn_agent() includes contextPolicy.isolation in the payload."""
        from spawner.models import ContextPolicy, SpawnerRequest

        adapter, captured, capture_post = self._make_capture_adapter()
        req = SpawnerRequest(
            mode="agent",
            instruction="Do something",
            context_policy=ContextPolicy(isolation="full"),
        )

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        assert "contextPolicy" in captured["payload"]
        assert captured["payload"]["contextPolicy"]["isolation"] == "full"
        assert captured["payload"]["contextPolicy"]["skillsAllowlist"] == []

    def test_spawn_agent_sends_skills_allowlist(self) -> None:
        """spawn_agent() includes skillsAllowlist from context_policy."""
        from spawner.models import ContextPolicy, SpawnerRequest

        adapter, captured, capture_post = self._make_capture_adapter()
        req = SpawnerRequest(
            mode="agent",
            instruction="Do something",
            context_policy=ContextPolicy(isolation="task-only", skills_allowlist=["state-logger"]),
        )

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        assert captured["payload"]["contextPolicy"]["skillsAllowlist"] == ["state-logger"]

    def test_spawn_agent_sends_system_prompt_override(self) -> None:
        """spawn_agent() includes systemPrompt when system_prompt_override is set."""
        from spawner.models import ContextPolicy, SpawnerRequest

        adapter, captured, capture_post = self._make_capture_adapter()
        req = SpawnerRequest(
            mode="agent",
            instruction="Do something",
            context_policy=ContextPolicy(
                isolation="task-only",
                system_prompt_override="You are a validator.",
            ),
        )

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        assert "systemPrompt" in captured["payload"]
        assert captured["payload"]["systemPrompt"] == "You are a validator."

    def test_spawn_agent_omits_system_prompt_when_none(self) -> None:
        """spawn_agent() does not include systemPrompt when system_prompt_override is None."""
        from spawner.models import ContextPolicy, SpawnerRequest

        adapter, captured, capture_post = self._make_capture_adapter()
        req = SpawnerRequest(
            mode="agent",
            instruction="Do something",
            context_policy=ContextPolicy(isolation="task-only"),
        )

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        assert "systemPrompt" not in captured["payload"]

    def test_spawn_agent_default_context_policy_is_task_only(self) -> None:
        """spawn_agent() default ContextPolicy sends isolation=task-only."""
        adapter, captured, capture_post = self._make_capture_adapter()
        req = make_agent_request()  # no context_policy specified

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        assert "contextPolicy" in captured["payload"]
        assert captured["payload"]["contextPolicy"]["isolation"] == "task-only"

    def test_spawn_agent_does_not_send_allowed_skills_key(self) -> None:
        """spawn_agent() no longer sends legacy allowedSkills key."""
        adapter, captured, capture_post = self._make_capture_adapter()
        req = make_agent_request()

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        payload = captured["payload"]
        assert "allowedSkills" not in payload
        assert "contextPolicy" in payload
        assert "isolation" in payload["contextPolicy"]
        assert "skillsAllowlist" in payload["contextPolicy"]

    def test_spawn_agent_sends_max_context_tokens_when_set(self) -> None:
        """spawn_agent() includes maxContextTokens in payload when max_context_tokens is set."""
        from spawner.models import ContextPolicy, SpawnerRequest

        adapter, captured, capture_post = self._make_capture_adapter()
        req = SpawnerRequest(
            mode="agent",
            instruction="Do something",
            context_policy=ContextPolicy(isolation="task-only", max_context_tokens=512),
        )

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        assert captured["payload"]["maxContextTokens"] == 512

    def test_spawn_agent_omits_max_context_tokens_when_none(self) -> None:
        """spawn_agent() does not include maxContextTokens when max_context_tokens is None."""
        from spawner.models import ContextPolicy, SpawnerRequest

        adapter, captured, capture_post = self._make_capture_adapter()
        req = SpawnerRequest(
            mode="agent",
            instruction="Do something",
            context_policy=ContextPolicy(isolation="task-only", max_context_tokens=None),
        )

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        assert "maxContextTokens" not in captured["payload"]

    def test_spawn_agent_full_isolation_with_skills(self) -> None:
        """spawn_agent() correctly sends full isolation with a non-empty skillsAllowlist."""
        from spawner.models import ContextPolicy, SpawnerRequest

        adapter, captured, capture_post = self._make_capture_adapter()
        req = SpawnerRequest(
            mode="agent",
            instruction="Do something",
            context_policy=ContextPolicy(
                isolation="full",
                skills_allowlist=["state-logger", "flow-core"],
            ),
        )

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        assert captured["payload"]["contextPolicy"]["isolation"] == "full"
        assert captured["payload"]["contextPolicy"]["skillsAllowlist"] == ["state-logger", "flow-core"]

    def test_spawn_agent_inherit_isolation_with_none_allowlist(self) -> None:
        """spawn_agent() sends empty skillsAllowlist when skills_allowlist is None (inherit mode)."""
        from spawner.models import ContextPolicy, SpawnerRequest

        adapter, captured, capture_post = self._make_capture_adapter()
        # isolation="inherit" with skills_allowlist=None: validator does NOT coerce None → []
        # The adapter coerces None → [] when building the payload.
        req = SpawnerRequest(
            mode="agent",
            instruction="Do something",
            context_policy=ContextPolicy(isolation="inherit", skills_allowlist=None),
        )

        with patch.object(adapter._client, "post", side_effect=capture_post):
            adapter.spawn_agent(req)

        assert captured["payload"]["contextPolicy"]["skillsAllowlist"] == []


class TestHelperFunctions:
    def test_map_status_known_values(self) -> None:
        assert _map_status("pending") == ExecutionStatus.PENDING
        assert _map_status("running") == ExecutionStatus.RUNNING
        assert _map_status("completed") == ExecutionStatus.COMPLETED
        assert _map_status("failed") == ExecutionStatus.FAILED
        assert _map_status("cancelled") == ExecutionStatus.CANCELLED
        assert _map_status("canceled") == ExecutionStatus.CANCELLED
        assert _map_status("timeout") == ExecutionStatus.TIMEOUT
        assert _map_status("timed_out") == ExecutionStatus.TIMEOUT

    def test_map_status_unknown_defaults_to_failed(self) -> None:
        assert _map_status("unknown_xyz") == ExecutionStatus.FAILED

    def test_parse_dt_valid_iso(self) -> None:
        dt = _parse_dt("2026-03-22T10:00:00Z")
        assert dt is not None
        assert dt.year == 2026

    def test_parse_dt_none(self) -> None:
        assert _parse_dt(None) is None

    def test_parse_dt_invalid(self) -> None:
        assert _parse_dt("not-a-date") is None
