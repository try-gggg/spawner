"""OpenClawAdapter — real HTTP calls to the OpenClaw gateway.

Endpoints used:
- POST /v1/chat/completions  — oneshot LLM calls (run_once)
- POST /tools/invoke         — agent spawning / status polling (spawn_agent, get_status)
"""

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from spawner.config import SpawnerConfig
from spawner.models import ExecutionStatus, SpawnResult, SpawnerRequest, StatusResult
from spawner.utils import _map_status, _parse_dt

from .base import AbstractAdapter

# Default model used for /v1/chat/completions
_DEFAULT_OPENCLAW_MODEL = "openclaw:main"


class OpenClawAdapter(AbstractAdapter):
    """Adapter that calls the OpenClaw gateway REST API.

    - run_once     -> POST /v1/chat/completions
    - spawn_agent  -> POST /tools/invoke  (tool=sessions_spawn)
    - get_status   -> POST /tools/invoke  (tool=sessions_list)
    - get_final_result -> get_status + transcript fetch
    """

    def __init__(self, config: Optional[SpawnerConfig] = None) -> None:
        self._config = config or SpawnerConfig()
        self._client = httpx.Client(
            base_url=self._config.backend_url,
            timeout=self._config.http_timeout,
        )
        # Resolve auth token: config field takes priority, then env var
        token = getattr(self._config, "token", None)
        if not token:
            token = os.environ.get("OPENCLAW_GATEWAY_TOKEN", "")
        self._token: str = token or ""

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _new_execution_id(self) -> str:
        return str(uuid.uuid4())

    # ------------------------------------------------------------------
    # run_once — POST /v1/chat/completions
    # ------------------------------------------------------------------

    def run_once(self, request: SpawnerRequest) -> SpawnResult:
        """POST /v1/chat/completions and return SpawnResult (synchronous)."""
        # Resolve model: llm_config overrides SpawnerConfig which overrides default
        model = _DEFAULT_OPENCLAW_MODEL
        cfg_model = getattr(self._config, "model", None)
        if cfg_model and cfg_model != "default":
            model = cfg_model
        if request.llm_config and request.llm_config.model:
            model = request.llm_config.model

        messages: list[dict[str, str]] = []

        # system_prompt_override replaces context-based system message
        policy = request.context_policy
        if policy.system_prompt_override is not None:
            messages.append({"role": "system", "content": policy.system_prompt_override})
        elif request.context:
            messages.append({"role": "system", "content": request.context})

        messages.append({"role": "user", "content": request.instruction})

        payload: dict[str, Any] = {"model": model, "messages": messages}

        if request.llm_config:
            if request.llm_config.temperature is not None:
                payload["temperature"] = request.llm_config.temperature
            if request.llm_config.max_tokens is not None:
                payload["max_tokens"] = request.llm_config.max_tokens

        execution_id = self._new_execution_id()
        started_at = datetime.now(timezone.utc)
        try:
            resp = self._client.post(
                "/v1/chat/completions", json=payload, headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            return SpawnResult(
                execution_id=execution_id,
                mode="oneshot",
                status=ExecutionStatus.FAILED,
                error=f"HTTP {exc.response.status_code}: {exc.response.text}",
                started_at=started_at,
                ended_at=datetime.now(timezone.utc),
            )
        except Exception as exc:  # noqa: BLE001 — never raises guarantee
            return SpawnResult(
                execution_id=execution_id,
                mode="oneshot",
                status=ExecutionStatus.FAILED,
                error=f"Request error: {exc}",
                started_at=started_at,
                ended_at=datetime.now(timezone.utc),
            )

        ended_at = datetime.now(timezone.utc)

        choices = data.get("choices", [])
        content: Optional[str] = None
        if choices:
            content = choices[0].get("message", {}).get("content")

        # Attempt to parse JSON outputs if expected_outputs was specified
        outputs: Optional[dict[str, Any]] = None
        if request.expected_outputs and content:
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    outputs = parsed
            except (json.JSONDecodeError, TypeError):
                pass

        return SpawnResult(
            execution_id=execution_id,
            mode="oneshot",
            status=ExecutionStatus.COMPLETED,
            summary=content,
            outputs=outputs,
            started_at=started_at,
            ended_at=ended_at,
        )

    # ------------------------------------------------------------------
    # spawn_agent — POST /tools/invoke (tool=sessions_spawn)
    # ------------------------------------------------------------------

    def spawn_agent(self, request: SpawnerRequest) -> SpawnResult:
        """POST /tools/invoke with sessions_spawn and return SpawnResult (async)."""
        execution_id = self._new_execution_id()
        started_at = datetime.now(timezone.utc)

        task = request.instruction
        if request.context:
            task = f"{request.context}\n\n{request.instruction}"

        invoke_args: dict[str, Any] = {
            "task": task,
            "mode": "run",
            "runTimeoutSeconds": request.timeout_min * 60,
            "label": execution_id,
        }

        payload: dict[str, Any] = {
            "tool": "sessions_spawn",
            "args": invoke_args,
        }

        try:
            resp = self._client.post(
                "/tools/invoke", json=payload, headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            return SpawnResult(
                execution_id=execution_id,
                mode="agent",
                status=ExecutionStatus.FAILED,
                error=f"HTTP {exc.response.status_code}: {exc.response.text}",
                started_at=started_at,
                ended_at=datetime.now(timezone.utc),
            )
        except Exception as exc:  # noqa: BLE001 — never raises guarantee
            return SpawnResult(
                execution_id=execution_id,
                mode="agent",
                status=ExecutionStatus.FAILED,
                error=f"Request error: {exc}",
                started_at=started_at,
                ended_at=datetime.now(timezone.utc),
            )

        # Extract runId from response: result.details.runId
        result_data = data.get("result", {})
        details = result_data.get("details", {})
        run_id: str = details.get("runId") or execution_id

        return SpawnResult(
            execution_id=run_id,
            mode="agent",
            status=ExecutionStatus.RUNNING,
            summary=None,
            started_at=started_at,
        )

    # ------------------------------------------------------------------
    # get_status — POST /tools/invoke (tool=sessions_list)
    # ------------------------------------------------------------------

    def get_status(self, execution_id: str) -> StatusResult:
        """POST /tools/invoke with sessions_list and search for execution_id by label."""
        payload: dict[str, Any] = {
            "tool": "sessions_list",
            "args": {"limit": 200},
        }

        try:
            resp = self._client.post(
                "/tools/invoke", json=payload, headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # noqa: BLE001 — never raises guarantee
            # Cannot determine status — treat as still running (optimistic)
            return StatusResult(
                run_id=execution_id,
                status=ExecutionStatus.RUNNING,
                latest_message=f"Status check error: {exc}",
                updated_at=datetime.now(timezone.utc),
            )

        # sessions_list result is a list of session objects
        sessions = []
        result_data = data.get("result", data)
        if isinstance(result_data, list):
            sessions = result_data
        elif isinstance(result_data, dict):
            # May be wrapped: {"sessions": [...]} or {"result": [...]}
            sessions = (
                result_data.get("sessions")
                or result_data.get("items")
                or result_data.get("data")
                or []
            )

        # Search for session whose label matches execution_id
        session = None
        for s in sessions:
            if isinstance(s, dict) and s.get("label") == execution_id:
                session = s
                break

        if session is None:
            # Not found — assume still running (per contract)
            return StatusResult(
                run_id=execution_id,
                status=ExecutionStatus.RUNNING,
                updated_at=datetime.now(timezone.utc),
            )

        raw_status = str(session.get("status", "running")).lower()
        status = _map_status(raw_status)

        return StatusResult(
            run_id=execution_id,
            status=status,
            progress=session.get("progress"),
            latest_message=session.get("latestMessage") or session.get("latest_message"),
            started_at=_parse_dt(session.get("startedAt") or session.get("started_at")),
            updated_at=_parse_dt(session.get("updatedAt") or session.get("updated_at"))
            or datetime.now(timezone.utc),
            ended_at=_parse_dt(session.get("endedAt") or session.get("ended_at")),
        )

    # ------------------------------------------------------------------
    # get_final_result — get_status + optional transcript
    # ------------------------------------------------------------------

    def get_final_result(self, execution_id: str) -> SpawnResult:
        """Get final result for a completed agent execution.

        Calls get_status first; if terminal, returns the SpawnResult.
        Summary is derived from latest_message in the StatusResult.
        """
        try:
            status_result = self.get_status(execution_id)
        except Exception as exc:  # noqa: BLE001 — never raises guarantee
            return SpawnResult(
                execution_id=execution_id,
                mode="agent",
                status=ExecutionStatus.FAILED,
                error=f"get_status error: {exc}",
                ended_at=datetime.now(timezone.utc),
            )

        summary: Optional[str] = status_result.latest_message

        return SpawnResult(
            execution_id=execution_id,
            mode="agent",
            status=status_result.status,
            summary=summary,
            started_at=status_result.started_at,
            ended_at=status_result.ended_at,
        )

    # ------------------------------------------------------------------
    # close
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> "OpenClawAdapter":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
