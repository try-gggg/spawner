"""Tests for OpenClawAdapter using respx to mock HTTP calls.

The real gateway API uses:
- POST /v1/chat/completions  — run_once
- POST /tools/invoke         — spawn_agent / get_status / get_final_result
"""

import json
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest
import respx

from spawner.config import SpawnerConfig
from spawner.execution_adapter.openclaw_adapter import OpenClawAdapter
from spawner.models import ExecutionStatus, SpawnerRequest, StatusResult
from spawner.utils import _map_status, _parse_dt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BASE_URL = "http://localhost:18789"


def make_config(model: str = "openclaw:main", token: str = "test-token", **kwargs) -> SpawnerConfig:
    return SpawnerConfig(
        backend_url=BASE_URL,
        model=model,
        token=token,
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


def completions_response(content: str = "Paris is the capital of France.") -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}]
    }


def spawn_response(run_id: str = "run-abc123", child_key: str = "child-sess-1") -> dict:
    return {
        "ok": True,
        "result": {
            "details": {
                "childSessionKey": child_key,
                "runId": run_id,
            }
        },
    }


def sessions_list_response(sessions: list) -> dict:
    """Real gateway format: details.sessions (not result directly as list)."""
    return {
        "ok": True,
        "result": {
            "content": [],
            "details": {
                "count": len(sessions),
                "sessions": sessions,
            },
        },
    }


# ---------------------------------------------------------------------------
# TestOpenClawAdapterRunOnce
# ---------------------------------------------------------------------------

class TestOpenClawAdapterRunOnce:
    @respx.mock
    def test_successful_run_once(self) -> None:
        """run_once returns COMPLETED with summary from choices[0].message.content."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response("Paris."))
        )

        result = adapter.run_once(make_oneshot_request())

        assert result.mode == "oneshot"
        assert result.status == ExecutionStatus.COMPLETED
        assert result.summary == "Paris."
        assert result.execution_id is not None
        assert result.started_at is not None
        assert result.ended_at is not None

    @respx.mock
    def test_run_once_uses_default_model(self) -> None:
        """run_once sends config.model in the request body."""
        config = make_config(model="my-custom-model")
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response())
        )

        adapter.run_once(make_oneshot_request())

        sent = json.loads(route.calls[0].request.content)
        assert sent["model"] == "my-custom-model"

    @respx.mock
    def test_run_once_default_model_falls_back_to_openclaw_main(self) -> None:
        """When config.model == 'default', adapter uses 'openclaw:main'."""
        config = make_config(model="default")
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response())
        )

        adapter.run_once(make_oneshot_request())

        sent = json.loads(route.calls[0].request.content)
        assert sent["model"] == "openclaw:main"

    @respx.mock
    def test_run_once_llm_config_overrides_model(self) -> None:
        """llm_config.model overrides config.model."""
        from spawner.models import ModelConfig

        config = make_config(model="default-model")
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response())
        )

        adapter.run_once(make_oneshot_request(llm_config=ModelConfig(model="override-model")))

        sent = json.loads(route.calls[0].request.content)
        assert sent["model"] == "override-model"

    @respx.mock
    def test_run_once_llm_config_temperature_and_max_tokens(self) -> None:
        """llm_config.temperature and max_tokens are forwarded to the payload."""
        from spawner.models import ModelConfig

        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response())
        )

        adapter.run_once(
            make_oneshot_request(llm_config=ModelConfig(temperature=0.7, max_tokens=512))
        )

        sent = json.loads(route.calls[0].request.content)
        assert sent["temperature"] == 0.7
        assert sent["max_tokens"] == 512

    @respx.mock
    def test_run_once_context_becomes_system_message(self) -> None:
        """When context is set, it becomes a system message before the user message."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response())
        )

        adapter.run_once(make_oneshot_request(context="You are a geography expert."))

        sent = json.loads(route.calls[0].request.content)
        messages = sent["messages"]
        assert messages[0]["role"] == "system"
        assert "geography" in messages[0]["content"]
        assert messages[1]["role"] == "user"

    @respx.mock
    def test_run_once_system_prompt_override_replaces_context(self) -> None:
        """system_prompt_override replaces context-derived system message."""
        from spawner.models import ContextPolicy

        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response())
        )

        adapter.run_once(
            make_oneshot_request(
                context="Original context",
                context_policy=ContextPolicy(system_prompt_override="Override prompt"),
            )
        )

        sent = json.loads(route.calls[0].request.content)
        messages = sent["messages"]
        system_msgs = [m for m in messages if m["role"] == "system"]
        assert len(system_msgs) == 1
        assert system_msgs[0]["content"] == "Override prompt"

    @respx.mock
    def test_run_once_no_context_no_system_message(self) -> None:
        """When no context is set, no system message is added."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response())
        )

        adapter.run_once(make_oneshot_request())

        sent = json.loads(route.calls[0].request.content)
        system_msgs = [m for m in sent["messages"] if m["role"] == "system"]
        assert system_msgs == []

    @respx.mock
    def test_run_once_empty_choices_returns_none_summary(self) -> None:
        """When choices is empty, summary is None."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json={"choices": []})
        )

        result = adapter.run_once(make_oneshot_request())

        assert result.status == ExecutionStatus.COMPLETED
        assert result.summary is None

    @respx.mock
    def test_run_once_http_error_returns_failed(self) -> None:
        """HTTP error from gateway returns FAILED status without raising."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )

        result = adapter.run_once(make_oneshot_request())

        assert result.status == ExecutionStatus.FAILED
        assert result.error is not None
        assert "500" in result.error
        assert result.mode == "oneshot"

    @respx.mock
    def test_run_once_429_returns_failed(self) -> None:
        """429 rate limit returns FAILED."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(429, text="Rate limited")
        )

        result = adapter.run_once(make_oneshot_request())
        assert result.status == ExecutionStatus.FAILED

    def test_run_once_network_error_returns_failed(self) -> None:
        """Network-level error returns FAILED without raising."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        with respx.mock:
            respx.post(f"{BASE_URL}/v1/chat/completions").mock(
                side_effect=httpx.ConnectError("Connection refused")
            )
            result = adapter.run_once(make_oneshot_request())

        assert result.status == ExecutionStatus.FAILED
        assert "Request error" in result.error

    def test_run_once_timeout_returns_failed(self) -> None:
        """Timeout exception returns FAILED without raising."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        with respx.mock:
            respx.post(f"{BASE_URL}/v1/chat/completions").mock(
                side_effect=httpx.TimeoutException("Timed out")
            )
            result = adapter.run_once(make_oneshot_request())

        assert result.status == ExecutionStatus.FAILED
        assert "Request error" in result.error

    @respx.mock
    def test_run_once_sends_auth_header(self) -> None:
        """run_once sends Authorization header with token."""
        config = make_config(token="my-secret-token")
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response())
        )

        adapter.run_once(make_oneshot_request())

        req = route.calls[0].request
        assert req.headers.get("authorization") == "Bearer my-secret-token"

    @respx.mock
    def test_run_once_parses_json_outputs_when_expected_outputs_set(self) -> None:
        """When expected_outputs is set and content is JSON, outputs is populated."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        content = json.dumps({"capital": "Paris", "country": "France"})
        respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response(content))
        )

        result = adapter.run_once(
            make_oneshot_request(expected_outputs={"capital": "str", "country": "str"})
        )

        assert result.status == ExecutionStatus.COMPLETED
        assert result.outputs == {"capital": "Paris", "country": "France"}

    @respx.mock
    def test_run_once_no_outputs_when_expected_outputs_not_set(self) -> None:
        """When expected_outputs is not set, outputs is None even if content is JSON."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response('{"key": "val"}'))
        )

        result = adapter.run_once(make_oneshot_request())
        assert result.outputs is None

    @respx.mock
    def test_run_once_outputs_none_when_non_json_content(self) -> None:
        """When content is not JSON, outputs is None even with expected_outputs."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response("plain text answer"))
        )

        result = adapter.run_once(
            make_oneshot_request(expected_outputs={"answer": "str"})
        )
        assert result.outputs is None
        assert result.summary == "plain text answer"


# ---------------------------------------------------------------------------
# TestOpenClawAdapterSpawnAgent
# ---------------------------------------------------------------------------

class TestOpenClawAdapterSpawnAgent:
    @respx.mock
    def test_successful_spawn(self) -> None:
        """spawn_agent returns RUNNING with execution_id = label UUID (not runId).

        The label UUID is used as execution_id so that get_status() can find the
        session by matching label == execution_id in sessions_list.
        """
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=spawn_response("run-abc123"))
        )

        result = adapter.spawn_agent(make_agent_request())

        # execution_id is the label UUID, NOT the gateway's runId
        assert result.execution_id is not None
        assert result.execution_id != "run-abc123"
        assert len(result.execution_id) == 36  # UUID format

        # The label in the request body must match the execution_id returned
        sent = json.loads(route.calls[0].request.content)
        assert sent["args"]["label"] == result.execution_id

        assert result.mode == "agent"
        assert result.status == ExecutionStatus.RUNNING
        assert result.summary is None

    @respx.mock
    def test_spawn_uses_uuid_when_run_id_missing(self) -> None:
        """When runId is absent, execution_id falls back to generated UUID."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json={"ok": True, "result": {"details": {}}})
        )

        result = adapter.spawn_agent(make_agent_request())

        assert result.execution_id is not None
        assert len(result.execution_id) > 0
        assert result.status == ExecutionStatus.RUNNING

    @respx.mock
    def test_spawn_sends_correct_tool_and_args(self) -> None:
        """spawn_agent POSTs sessions_spawn tool with correct args."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=spawn_response("run-1"))
        )

        req = make_agent_request(timeout_min=45)
        adapter.spawn_agent(req)

        sent = json.loads(route.calls[0].request.content)
        assert sent["tool"] == "sessions_spawn"
        assert sent["args"]["task"] == "Do something useful"
        assert sent["args"]["mode"] == "run"
        assert sent["args"]["runTimeoutSeconds"] == 45 * 60
        assert "label" in sent["args"]

    @respx.mock
    def test_spawn_label_matches_execution_id(self) -> None:
        """The label in the spawn args matches the generated execution_id."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=spawn_response("run-99"))
        )

        adapter.spawn_agent(make_agent_request())

        sent = json.loads(route.calls[0].request.content)
        label = sent["args"]["label"]
        assert label is not None and len(label) > 0

    @respx.mock
    def test_spawn_with_context_prepends_to_task(self) -> None:
        """context is prepended to instruction in the task field."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=spawn_response())
        )

        adapter.spawn_agent(make_agent_request(context="Use Python 3.12"))

        sent = json.loads(route.calls[0].request.content)
        task = sent["args"]["task"]
        assert "Use Python 3.12" in task
        assert "Do something useful" in task

    @respx.mock
    def test_spawn_http_error_returns_failed(self) -> None:
        """HTTP error returns FAILED SpawnResult without raising."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(500, text="Server Error")
        )

        result = adapter.spawn_agent(make_agent_request())

        assert result.status == ExecutionStatus.FAILED
        assert "500" in result.error
        assert result.mode == "agent"

    def test_spawn_network_error_returns_failed(self) -> None:
        """Network-level error returns FAILED without raising."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        with respx.mock:
            respx.post(f"{BASE_URL}/tools/invoke").mock(
                side_effect=httpx.ConnectError("Connection refused")
            )
            result = adapter.spawn_agent(make_agent_request())

        assert result.status == ExecutionStatus.FAILED
        assert "Request error" in result.error

    def test_spawn_timeout_returns_failed(self) -> None:
        """Timeout exception returns FAILED without raising."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        with respx.mock:
            respx.post(f"{BASE_URL}/tools/invoke").mock(
                side_effect=httpx.TimeoutException("Timed out")
            )
            result = adapter.spawn_agent(make_agent_request())

        assert result.status == ExecutionStatus.FAILED
        assert "Request error" in result.error

    @respx.mock
    def test_spawn_sends_auth_header(self) -> None:
        """spawn_agent sends Authorization header with token."""
        config = make_config(token="agent-token")
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=spawn_response())
        )

        adapter.spawn_agent(make_agent_request())

        req = route.calls[0].request
        assert req.headers.get("authorization") == "Bearer agent-token"

    @respx.mock
    def test_spawn_default_timeout(self) -> None:
        """Default timeout_min=30 becomes 1800 runTimeoutSeconds."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=spawn_response())
        )

        adapter.spawn_agent(make_agent_request())

        sent = json.loads(route.calls[0].request.content)
        assert sent["args"]["runTimeoutSeconds"] == 1800

    @respx.mock
    def test_spawn_result_started_at_is_set(self) -> None:
        """spawn_agent result has started_at set."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=spawn_response())
        )

        result = adapter.spawn_agent(make_agent_request())
        assert result.started_at is not None


# ---------------------------------------------------------------------------
# TestOpenClawAdapterGetStatus
# ---------------------------------------------------------------------------

class TestOpenClawAdapterGetStatus:
    @respx.mock
    def test_found_running_session(self) -> None:
        """get_status finds session by label and returns RUNNING (not aborted)."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        execution_id = "exec-run-001"
        sessions = [
            {"label": "other-exec", "abortedLastRun": False},
            {"label": execution_id, "abortedLastRun": False, "progress": 0.5, "latestMessage": "In progress"},
        ]

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response(sessions))
        )

        result = adapter.get_status(execution_id)

        assert result.run_id == execution_id
        assert result.status == ExecutionStatus.RUNNING
        assert result.progress == 0.5
        assert result.latest_message == "In progress"

    @respx.mock
    def test_found_completed_session(self) -> None:
        """get_status returns RUNNING when session is found (active) and not aborted.

        Sessions are only in sessions_list while active. A 'completed' session
        would have been removed. Found + not aborted = RUNNING.
        """
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        execution_id = "exec-done-001"
        # Session still in list but with abortedLastRun=False → still RUNNING
        sessions = [
            {"label": execution_id, "abortedLastRun": False, "latestMessage": "Still active"},
        ]

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response(sessions))
        )

        result = adapter.get_status(execution_id)
        # Found in list = still running
        assert result.status == ExecutionStatus.RUNNING

    @respx.mock
    def test_not_found_returns_completed(self) -> None:
        """When session is not found by label, returns COMPLETED.

        Sessions are removed from sessions_list when they finish. Not-found
        means the subagent completed and was cleaned up.
        """
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response([]))
        )

        result = adapter.get_status("missing-exec")
        assert result.run_id == "missing-exec"
        assert result.status == ExecutionStatus.COMPLETED

    def test_network_error_returns_running(self) -> None:
        """Network error returns RUNNING (optimistic) without raising."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        with respx.mock:
            respx.post(f"{BASE_URL}/tools/invoke").mock(
                side_effect=httpx.ConnectError("Connection refused")
            )
            result = adapter.get_status("exec-net-err")

        assert result.run_id == "exec-net-err"
        assert result.status == ExecutionStatus.RUNNING

    @respx.mock
    def test_http_error_returns_running(self) -> None:
        """HTTP error on sessions_list returns RUNNING (optimistic) without raising."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(500, text="Server Error")
        )

        result = adapter.get_status("exec-http-err")
        assert result.status == ExecutionStatus.RUNNING

    @respx.mock
    def test_sends_sessions_list_tool(self) -> None:
        """get_status sends sessions_list tool to /tools/invoke."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response([]))
        )

        adapter.get_status("some-exec")

        sent = json.loads(route.calls[0].request.content)
        assert sent["tool"] == "sessions_list"
        assert sent["args"]["limit"] == 200

    @respx.mock
    def test_sends_auth_header(self) -> None:
        """get_status sends Authorization header."""
        config = make_config(token="status-token")
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response([]))
        )

        adapter.get_status("some-exec")

        req = route.calls[0].request
        assert req.headers.get("authorization") == "Bearer status-token"

    @respx.mock
    def test_failed_session(self) -> None:
        """get_status returns FAILED when session has abortedLastRun=True."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        execution_id = "exec-fail-001"
        # abortedLastRun=True indicates the session failed/was aborted
        sessions = [{"label": execution_id, "abortedLastRun": True}]

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response(sessions))
        )

        result = adapter.get_status(execution_id)
        assert result.status == ExecutionStatus.FAILED

    @respx.mock
    def test_cancelled_session(self) -> None:
        """get_status returns FAILED when session has abortedLastRun=True (cancelled maps to FAILED)."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        execution_id = "exec-cancel-001"
        sessions = [{"label": execution_id, "abortedLastRun": True}]

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response(sessions))
        )

        result = adapter.get_status(execution_id)
        # abortedLastRun=True → FAILED (cancelled sessions are treated as failed)
        assert result.status == ExecutionStatus.FAILED

    @respx.mock
    def test_timestamps_parsed_from_session(self) -> None:
        """get_status parses ISO timestamps from session data."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        execution_id = "exec-ts-001"
        sessions = [
            {
                "label": execution_id,
                "abortedLastRun": False,
                "startedAt": "2026-03-22T10:00:00Z",
                "updatedAt": "2026-03-22T10:05:00Z",
                "endedAt": "2026-03-22T10:10:00Z",
            }
        ]

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response(sessions))
        )

        result = adapter.get_status(execution_id)
        assert result.started_at is not None
        assert result.started_at.year == 2026
        assert result.ended_at is not None

    @respx.mock
    def test_snake_case_timestamps_parsed(self) -> None:
        """get_status also handles snake_case timestamp keys."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        execution_id = "exec-snake-001"
        sessions = [
            {
                "label": execution_id,
                "abortedLastRun": False,
                "started_at": "2026-03-22T10:00:00Z",
                "ended_at": "2026-03-22T10:10:00Z",
            }
        ]

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response(sessions))
        )

        result = adapter.get_status(execution_id)
        assert result.started_at is not None


# ---------------------------------------------------------------------------
# TestOpenClawAdapterGetFinalResult
# ---------------------------------------------------------------------------

class TestOpenClawAdapterGetFinalResult:
    @respx.mock
    def test_completed_result_no_transcript(self, tmp_path) -> None:
        """get_final_result falls back to COMPLETED via get_status when no transcript path."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        execution_id = "exec-final-001"
        # Session without transcriptPath — triggers fallback to get_status
        sessions = [
            {
                "label": execution_id,
                "abortedLastRun": False,
                "startedAt": "2026-03-22T10:00:00Z",
            }
        ]

        # First call: sessions_list (for transcript path lookup)
        # Second call: sessions_list (for get_status fallback) — not found = COMPLETED
        respx.post(f"{BASE_URL}/tools/invoke").mock(
            side_effect=[
                httpx.Response(200, json=sessions_list_response(sessions)),
                httpx.Response(200, json=sessions_list_response([])),  # not found → COMPLETED
            ]
        )

        result = adapter.get_final_result(execution_id)

        assert result.execution_id == execution_id
        assert result.mode == "agent"
        assert result.status == ExecutionStatus.COMPLETED

    @respx.mock
    def test_completed_result_with_transcript(self, tmp_path) -> None:
        """get_final_result reads transcript and extracts last assistant message."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        # Create a mock transcript
        transcript_file = tmp_path / "session.jsonl"
        entries = [
            {"type": "session", "id": "sess-1", "timestamp": "2026-03-22T10:00:00Z"},
            {
                "type": "message",
                "id": "msg-1",
                "timestamp": "2026-03-22T10:05:00Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Do the task."}],
                },
            },
            {
                "type": "message",
                "id": "msg-2",
                "timestamp": "2026-03-22T10:05:30Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": '{"result": "done"}'}],
                },
            },
        ]
        transcript_file.write_text("\n".join(json.dumps(e) for e in entries))

        execution_id = "exec-final-transcript"
        sessions = [
            {
                "label": execution_id,
                "abortedLastRun": False,
                "transcriptPath": str(transcript_file),
                "startedAt": "2026-03-22T10:00:00Z",
            }
        ]

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            return_value=httpx.Response(200, json=sessions_list_response(sessions))
        )

        result = adapter.get_final_result(execution_id)

        assert result.execution_id == execution_id
        assert result.status == ExecutionStatus.COMPLETED
        assert result.summary == '{"result": "done"}'
        assert result.outputs == {"result": "done"}

    @respx.mock
    def test_failed_result(self) -> None:
        """get_final_result returns FAILED when session has abortedLastRun=True."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        execution_id = "exec-final-fail"
        # Session with abortedLastRun=True but no transcriptPath → fallback to get_status
        sessions_with_aborted = [{"label": execution_id, "abortedLastRun": True}]

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            side_effect=[
                httpx.Response(200, json=sessions_list_response(sessions_with_aborted)),
                httpx.Response(200, json=sessions_list_response(sessions_with_aborted)),
            ]
        )

        result = adapter.get_final_result(execution_id)
        assert result.execution_id == execution_id
        assert result.status == ExecutionStatus.FAILED

    @respx.mock
    def test_still_running_returns_running(self) -> None:
        """get_final_result returns RUNNING when session is still active (not aborted)."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        execution_id = "exec-still-run"
        sessions = [{"label": execution_id, "abortedLastRun": False}]

        respx.post(f"{BASE_URL}/tools/invoke").mock(
            side_effect=[
                httpx.Response(200, json=sessions_list_response(sessions)),  # transcript lookup
                httpx.Response(200, json=sessions_list_response(sessions)),  # get_status fallback
            ]
        )

        result = adapter.get_final_result(execution_id)
        assert result.status == ExecutionStatus.RUNNING

    def test_network_error_returns_agent_result(self) -> None:
        """Network error returns a result (COMPLETED or FAILED) without raising."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        with respx.mock:
            respx.post(f"{BASE_URL}/tools/invoke").mock(
                side_effect=httpx.ConnectError("Connection refused")
            )
            result = adapter.get_final_result("exec-net-fail")

        assert result.execution_id == "exec-net-fail"
        assert result.mode == "agent"

    @respx.mock
    def test_not_found_returns_completed(self) -> None:
        """When session is not found (never had transcriptPath), falls back to get_status.

        get_status returns COMPLETED for not-found sessions (they've finished).
        """
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        # First call: sessions_list for transcript lookup → session with no transcript
        # get_status fallback → session not found → COMPLETED
        respx.post(f"{BASE_URL}/tools/invoke").mock(
            side_effect=[
                httpx.Response(200, json=sessions_list_response([])),  # no transcript
                httpx.Response(200, json=sessions_list_response([])),  # not found → COMPLETED
            ]
        )

        result = adapter.get_final_result("exec-missing")
        assert result.execution_id == "exec-missing"
        assert result.status == ExecutionStatus.COMPLETED


# ---------------------------------------------------------------------------
# TestOpenClawAdapterAuth
# ---------------------------------------------------------------------------

class TestOpenClawAdapterAuth:
    @respx.mock
    def test_no_auth_header_when_no_token(self, monkeypatch) -> None:
        """When token is empty and env var is absent, no Authorization header is sent."""
        monkeypatch.delenv("OPENCLAW_GATEWAY_TOKEN", raising=False)
        config = make_config(token="")
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        route = respx.post(f"{BASE_URL}/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completions_response())
        )

        adapter.run_once(make_oneshot_request())

        req = route.calls[0].request
        assert "authorization" not in req.headers

    def test_env_var_token_used_when_config_empty(self, monkeypatch) -> None:
        """When config.token is empty, OPENCLAW_GATEWAY_TOKEN env var is used."""
        monkeypatch.setenv("OPENCLAW_GATEWAY_TOKEN", "env-token-123")
        config = make_config(token="")
        adapter = OpenClawAdapter(config=config, skip_probe=True)
        assert adapter._token == "env-token-123"

    def test_config_token_overrides_env_var(self, monkeypatch) -> None:
        """Config token takes priority over env var."""
        monkeypatch.setenv("OPENCLAW_GATEWAY_TOKEN", "env-token")
        config = make_config(token="config-token")
        adapter = OpenClawAdapter(config=config, skip_probe=True)
        assert adapter._token == "config-token"


# ---------------------------------------------------------------------------
# TestOpenClawAdapterClose
# ---------------------------------------------------------------------------

class TestOpenClawAdapterClose:
    def test_close_closes_client(self) -> None:
        """close() closes the underlying httpx client."""
        config = make_config()
        adapter = OpenClawAdapter(config=config, skip_probe=True)
        # Should not raise
        adapter.close()

    def test_context_manager(self) -> None:
        """Can be used as a context manager."""
        config = make_config()
        with OpenClawAdapter(config=config, skip_probe=True) as adapter:
            assert adapter is not None


# ---------------------------------------------------------------------------
# TestCapabilityProbe
# ---------------------------------------------------------------------------

class TestCapabilityProbe:
    def test_probe_succeeds_when_gateway_healthy(self) -> None:
        """Probe passes when /health returns 200."""
        config = SpawnerConfig(backend_url="http://test-gateway:18789", token="tok")
        with respx.mock:
            respx.get("http://test-gateway:18789/health").mock(
                return_value=httpx.Response(200, json={"status": "ok"})
            )
            adapter = OpenClawAdapter(config)  # no skip_probe — probe runs
        assert adapter is not None

    def test_probe_raises_when_gateway_unreachable(self) -> None:
        """Probe raises RuntimeError when gateway is unreachable."""
        config = SpawnerConfig(backend_url="http://nowhere:19999", token="tok")
        with respx.mock:
            respx.get("http://nowhere:19999/health").mock(
                side_effect=httpx.ConnectError("refused")
            )
            with pytest.raises(RuntimeError, match="unreachable"):
                OpenClawAdapter(config)

    def test_probe_raises_on_non_200(self) -> None:
        """Probe raises RuntimeError when /health returns non-200."""
        config = SpawnerConfig(backend_url="http://test-gateway:18789", token="tok")
        with respx.mock:
            respx.get("http://test-gateway:18789/health").mock(
                return_value=httpx.Response(503, json={"status": "degraded"})
            )
            with pytest.raises(RuntimeError, match="health check failed"):
                OpenClawAdapter(config)

    def test_skip_probe_bypasses_health_check(self) -> None:
        """skip_probe=True bypasses the health check entirely."""
        config = SpawnerConfig(backend_url="http://nowhere:19999", token="tok")
        # Should NOT raise even though gateway is unreachable
        adapter = OpenClawAdapter(config, skip_probe=True)
        assert adapter is not None


# ---------------------------------------------------------------------------
# TestHelperFunctions
# ---------------------------------------------------------------------------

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
