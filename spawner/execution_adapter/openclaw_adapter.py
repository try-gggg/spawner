"""OpenClawAdapter — real HTTP calls to the OpenClaw gateway."""

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from spawner.config import SpawnerConfig
from spawner.models import ExecutionStatus, SpawnResult, SpawnerRequest, StatusResult
from spawner.utils import _map_status, _parse_dt

from .base import AbstractAdapter


class OpenClawAdapter(AbstractAdapter):
    """Adapter that calls the OpenClaw gateway REST API.

    - spawn_agent  -> POST /api/sessions/spawn
    - run_once     -> POST /api/chat/completions (OpenAI-compatible)
    - get_status   -> GET  /api/sessions/{execution_id}/status
    - get_final_result -> GET /api/sessions/{execution_id}
    """

    def __init__(self, config: Optional[SpawnerConfig] = None) -> None:
        self._config = config or SpawnerConfig()
        self._client = httpx.Client(
            base_url=self._config.backend_url,
            timeout=self._config.http_timeout,
        )

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "Accept": "application/json"}

    def spawn_agent(self, request: SpawnerRequest) -> SpawnResult:
        """POST /api/sessions/spawn and return normalized SpawnResult."""
        payload: dict[str, Any] = {
            "task": request.instruction,
            "runTimeoutSeconds": request.timeout_min * 60,
        }
        if request.context:
            payload["task"] = f"{request.context}\n\n{request.instruction}"
        policy = request.context_policy
        payload["contextPolicy"] = {
            "isolation": policy.isolation,
            "skillsAllowlist": policy.skills_allowlist if policy.skills_allowlist is not None else [],
        }
        if policy.system_prompt_override is not None:
            payload["systemPrompt"] = policy.system_prompt_override
        if policy.max_context_tokens is not None:
            payload["maxContextTokens"] = policy.max_context_tokens
        if request.scope:
            payload["scope"] = request.scope
        if request.expected_outputs:
            payload["expectedOutputs"] = request.expected_outputs

        started_at = datetime.now(timezone.utc)
        try:
            resp = self._client.post(
                "/api/sessions/spawn", json=payload, headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            return SpawnResult(
                execution_id=f"err-{uuid.uuid4().hex[:8]}",
                mode="agent",
                status=ExecutionStatus.FAILED,
                error=f"HTTP {exc.response.status_code}: {exc.response.text}",
                started_at=started_at,
                ended_at=datetime.now(timezone.utc),
            )
        except httpx.RequestError as exc:
            return SpawnResult(
                execution_id=f"err-{uuid.uuid4().hex[:8]}",
                mode="agent",
                status=ExecutionStatus.FAILED,
                error=f"Request error: {exc}",
                started_at=started_at,
                ended_at=datetime.now(timezone.utc),
            )

        execution_id = data.get("sessionId") or data.get("id") or f"oc-{uuid.uuid4().hex[:8]}"
        return SpawnResult(
            execution_id=execution_id,
            mode="agent",
            status=ExecutionStatus.RUNNING,
            summary=data.get("summary"),
            outputs=data.get("outputs"),
            started_at=started_at,
        )

    def run_once(self, request: SpawnerRequest) -> SpawnResult:
        """POST /api/chat/completions (OpenAI-compatible) and return SpawnResult."""
        model = self._config.model
        if request.llm_config and request.llm_config.model:
            model = request.llm_config.model

        messages: list[dict[str, str]] = []
        if request.context:
            messages.append({"role": "system", "content": request.context})
        messages.append({"role": "user", "content": request.instruction})

        payload: dict[str, Any] = {"model": model, "messages": messages}

        policy = request.context_policy

        # Apply system_prompt_override if set (replaces context-based system message)
        if policy.system_prompt_override is not None:
            # Replace any existing system message
            messages = [m for m in messages if m["role"] != "system"]
            messages.insert(0, {"role": "system", "content": policy.system_prompt_override})
            payload["messages"] = messages

        # skills_allowlist and isolation are informational for one-shot (no session to isolate),
        # but include them in payload for gateway awareness
        payload["contextPolicy"] = {
            "isolation": policy.isolation,
            "skillsAllowlist": policy.skills_allowlist if policy.skills_allowlist is not None else [],
        }
        if policy.max_context_tokens is not None:
            payload["maxContextTokens"] = policy.max_context_tokens

        if request.llm_config:
            if request.llm_config.temperature is not None:
                payload["temperature"] = request.llm_config.temperature
            if request.llm_config.max_tokens is not None:
                payload["max_tokens"] = request.llm_config.max_tokens

        started_at = datetime.now(timezone.utc)
        try:
            resp = self._client.post(
                "/api/chat/completions", json=payload, headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            return SpawnResult(
                execution_id=f"err-{uuid.uuid4().hex[:8]}",
                mode="oneshot",
                status=ExecutionStatus.FAILED,
                error=f"HTTP {exc.response.status_code}: {exc.response.text}",
                started_at=started_at,
                ended_at=datetime.now(timezone.utc),
            )
        except httpx.RequestError as exc:
            return SpawnResult(
                execution_id=f"err-{uuid.uuid4().hex[:8]}",
                mode="oneshot",
                status=ExecutionStatus.FAILED,
                error=f"Request error: {exc}",
                started_at=started_at,
                ended_at=datetime.now(timezone.utc),
            )

        execution_id = data.get("id") or f"oc-oneshot-{uuid.uuid4().hex[:8]}"
        choices = data.get("choices", [])
        content = None
        if choices:
            content = choices[0].get("message", {}).get("content")

        return SpawnResult(
            execution_id=execution_id,
            mode="oneshot",
            status=ExecutionStatus.COMPLETED,
            summary=content,
            outputs=None,
            started_at=started_at,
            ended_at=datetime.now(timezone.utc),
        )

    def get_status(self, execution_id: str) -> StatusResult:
        """GET /api/sessions/{execution_id}/status."""
        try:
            resp = self._client.get(
                f"/api/sessions/{execution_id}/status", headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPStatusError, httpx.RequestError) as exc:
            return StatusResult(
                run_id=execution_id,
                status=ExecutionStatus.FAILED,
                latest_message=str(exc),
                updated_at=datetime.now(timezone.utc),
            )

        raw_status = data.get("status", "running").lower()
        status = _map_status(raw_status)

        return StatusResult(
            run_id=execution_id,
            status=status,
            progress=data.get("progress"),
            latest_message=data.get("latestMessage") or data.get("latest_message"),
            started_at=_parse_dt(data.get("startedAt") or data.get("started_at")),
            updated_at=_parse_dt(data.get("updatedAt") or data.get("updated_at"))
            or datetime.now(timezone.utc),
            ended_at=_parse_dt(data.get("endedAt") or data.get("ended_at")),
        )

    def get_final_result(self, execution_id: str) -> SpawnResult:
        """GET /api/sessions/{execution_id} for final result."""
        try:
            resp = self._client.get(
                f"/api/sessions/{execution_id}", headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPStatusError, httpx.RequestError) as exc:
            # Use "unknown" because we cannot determine the mode (agent vs oneshot)
            # from an error response — the gateway never confirmed the execution mode.
            return SpawnResult(
                execution_id=execution_id,
                mode="unknown",
                status=ExecutionStatus.FAILED,
                error=str(exc),
                ended_at=datetime.now(timezone.utc),
            )

        raw_status = data.get("status", "completed").lower()
        status = _map_status(raw_status)

        return SpawnResult(
            execution_id=execution_id,
            mode=data.get("mode", "agent"),
            status=status,
            summary=data.get("summary"),
            outputs=data.get("outputs"),
            error=data.get("error"),
            started_at=_parse_dt(data.get("startedAt") or data.get("started_at")),
            ended_at=_parse_dt(data.get("endedAt") or data.get("ended_at")),
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> "OpenClawAdapter":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()



