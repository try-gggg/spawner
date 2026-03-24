"""OpenClawAdapter — real HTTP calls to the OpenClaw gateway.

Endpoints used:
- POST /v1/chat/completions  — oneshot LLM calls (run_once)
- POST /tools/invoke         — agent spawning / status polling (spawn_agent, get_status)
"""

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from spawner.config import SpawnerConfig
from spawner.models import ExecutionStatus, SpawnResult, SpawnerRequest, StatusResult
from spawner.utils import _map_status, _parse_dt

from .base import AbstractAdapter

# Default model used for /v1/chat/completions
_DEFAULT_OPENCLAW_MODEL = "openclaw:main"


def _parse_sessions_from_response(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract session list from a /tools/invoke → sessions_list response.

    The gateway wraps the result in:
        {"ok": true, "result": {"content": [...], "details": {"count": N, "sessions": [...]}}}

    We also handle a few legacy shapes for robustness.
    """
    result = data.get("result", data)

    # Primary path: result.details.sessions
    if isinstance(result, dict):
        details = result.get("details", {})
        if isinstance(details, dict):
            sessions = details.get("sessions")
            if isinstance(sessions, list):
                return sessions

        # Secondary: result.sessions (flat)
        sessions = result.get("sessions")
        if isinstance(sessions, list):
            return sessions

        # Tertiary: result.content[i].text → JSON with sessions
        content = result.get("content", [])
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                try:
                    parsed = json.loads(item["text"])
                    if isinstance(parsed, dict):
                        sessions = parsed.get("sessions") or parsed.get("items") or []
                        if isinstance(sessions, list):
                            return sessions
                    if isinstance(parsed, list):
                        return parsed
                except (json.JSONDecodeError, KeyError):
                    pass

    # If result is already a list
    if isinstance(result, list):
        return result

    return []


class OpenClawAdapter(AbstractAdapter):
    """Adapter that calls the OpenClaw gateway REST API.

    - run_once     -> POST /v1/chat/completions
    - spawn_agent  -> POST /tools/invoke  (tool=sessions_spawn)
    - get_status   -> POST /tools/invoke  (tool=sessions_list)
    - get_final_result -> reads transcript to extract last assistant message
    """

    def __init__(self, config: Optional[SpawnerConfig] = None, *, skip_probe: bool = False) -> None:
        """Initialize the OpenClaw adapter.

        Args:
            config: SpawnerConfig with backend_url and token.
            skip_probe: If True, skip the gateway health check on init.
                Set to True in unit tests or environments without a live gateway.
                Defaults to False (probe runs in production).

        Raises:
            RuntimeError: If skip_probe is False and the gateway is unreachable
                or returns a non-200 health response.
        """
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
        if not skip_probe:
            self._probe_capabilities()

    def _probe_capabilities(self) -> None:
        """Verify gateway is reachable via GET /health.

        Raises:
            RuntimeError: If the gateway is unreachable or returns non-200.
        """
        probe_url = self._config.backend_url.rstrip("/") + "/health"
        try:
            resp = self._client.get(
                probe_url,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=5.0,
            )
        except httpx.RequestError as exc:
            raise RuntimeError(
                f"OpenClaw gateway unreachable at {self._config.backend_url}: {exc}"
            ) from exc
        if resp.status_code != 200:
            raise RuntimeError(
                f"OpenClaw gateway health check failed: HTTP {resp.status_code}"
            )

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
        """POST /tools/invoke with sessions_spawn and return SpawnResult (async).

        IMPORTANT: We use the label UUID as the execution_id that callers will
        pass to get_status() / get_final_result(). The gateway's runId is a
        different UUID and is NOT used as the execution_id. This ensures that
        get_status() can find the session by matching label == execution_id.
        """
        # This UUID becomes both the label for the spawned session AND the
        # execution_id returned to callers. Do NOT replace it with runId.
        execution_id = self._new_execution_id()
        started_at = datetime.now(timezone.utc)

        task = request.instruction
        if request.context:
            task = f"{request.context}\n\n{request.instruction}"

        invoke_args: dict[str, Any] = {
            "task": task,
            "mode": "run",
            "runTimeoutSeconds": request.timeout_min * 60,
            "label": execution_id,  # label == execution_id so get_status() can match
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

        # Return the label UUID as execution_id — NOT the gateway's runId.
        # get_status() will search for label == execution_id in sessions_list.
        return SpawnResult(
            execution_id=execution_id,
            mode="agent",
            status=ExecutionStatus.RUNNING,
            summary=None,
            started_at=started_at,
        )

    # ------------------------------------------------------------------
    # get_status — POST /tools/invoke (tool=sessions_list)
    # ------------------------------------------------------------------

    def get_status(self, execution_id: str) -> StatusResult:
        """POST /tools/invoke with sessions_list and search for execution_id by label.

        Status determination:
        - Not found in sessions_list → COMPLETED (session was cleaned up)
        - Found + abortedLastRun=True → FAILED
        - Found + transcript ends with assistant message → COMPLETED
        - Found + abortedLastRun=False + no terminal transcript → RUNNING

        OpenClaw subagents linger in sessions_list after completion. We detect
        completion by reading the last message in the transcript: if the last
        message is from the assistant, the agent turn is done.
        """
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

        sessions = _parse_sessions_from_response(data)

        # Search for session whose label matches execution_id
        session = None
        for s in sessions:
            if isinstance(s, dict) and s.get("label") == execution_id:
                session = s
                break

        if session is None:
            # Not found in active sessions list.
            # Treat as COMPLETED so caller proceeds to get_final_result().
            return StatusResult(
                run_id=execution_id,
                status=ExecutionStatus.COMPLETED,
                updated_at=datetime.now(timezone.utc),
            )

        # Session found — check abortedLastRun first
        aborted = session.get("abortedLastRun", False)
        if aborted:
            return StatusResult(
                run_id=execution_id,
                status=ExecutionStatus.FAILED,
                progress=session.get("progress"),
                updated_at=_parse_dt(session.get("updatedAt") or session.get("updated_at"))
                or datetime.now(timezone.utc),
            )

        # Session is active (not aborted). Check transcript to determine if
        # the agent's last turn is complete (last message is from assistant).
        transcript_path = session.get("transcriptPath") or session.get("sessionFile")
        if transcript_path:
            last_role = self._get_last_transcript_role(transcript_path)
            if last_role == "assistant":
                # Agent has responded — its turn is complete
                return StatusResult(
                    run_id=execution_id,
                    status=ExecutionStatus.COMPLETED,
                    progress=session.get("progress"),
                    started_at=_parse_dt(
                        session.get("startedAt") or session.get("started_at")
                    ),
                    updated_at=_parse_dt(
                        session.get("updatedAt") or session.get("updated_at")
                    )
                    or datetime.now(timezone.utc),
                    ended_at=_parse_dt(
                        session.get("updatedAt") or session.get("updated_at")
                    ),
                )

        # Still running: either no transcript yet or last message is not from assistant
        return StatusResult(
            run_id=execution_id,
            status=ExecutionStatus.RUNNING,
            progress=session.get("progress"),
            latest_message=session.get("latestMessage") or session.get("latest_message"),
            started_at=_parse_dt(session.get("startedAt") or session.get("started_at")),
            updated_at=_parse_dt(session.get("updatedAt") or session.get("updated_at"))
            or datetime.now(timezone.utc),
            ended_at=_parse_dt(session.get("endedAt") or session.get("ended_at")),
        )

    def _get_last_transcript_role(self, transcript_path: str) -> Optional[str]:
        """Read the last message type from a JSONL transcript file.

        Returns the role of the last message entry ("assistant" or "user"),
        or None if the transcript is unreadable or has no message entries.
        """
        try:
            path = Path(transcript_path)
            if not path.exists():
                return None
            with path.open() as f:
                lines = f.readlines()
            for line in reversed(lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("type") != "message":
                    continue
                return entry.get("message", {}).get("role")
        except Exception:  # noqa: BLE001
            pass
        return None

    # ------------------------------------------------------------------
    # get_final_result — read transcript to extract last assistant message
    # ------------------------------------------------------------------

    def get_final_result(self, execution_id: str) -> SpawnResult:
        """Get final result by reading the session transcript.

        1. Call sessions_list to find the session transcript path by label.
        2. If session still active (found in list), get_status to check completion.
        3. Read the JSONL transcript and extract the last assistant message.
        4. Parse JSON outputs from the content if possible.
        """
        started_at: Optional[datetime] = None
        ended_at: Optional[datetime] = None

        # Step 1: Find session info from sessions_list
        transcript_path: Optional[str] = None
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
            sessions = _parse_sessions_from_response(data)
            for s in sessions:
                if isinstance(s, dict) and s.get("label") == execution_id:
                    transcript_path = s.get("transcriptPath") or s.get("sessionFile")
                    started_at = _parse_dt(
                        s.get("startedAt") or s.get("started_at")
                    )
                    break
        except Exception:
            pass  # Will try without transcript path

        # Step 2: If transcript_path not found, check for pattern-based path
        # Sessions have transcript at /root/.openclaw/agents/main/sessions/<sessionId>.jsonl
        # We can scan the sessions directory for recently modified files if needed.
        if not transcript_path:
            # Fall back to get_status approach (legacy)
            try:
                status_result = self.get_status(execution_id)
                summary: Optional[str] = status_result.latest_message
                return SpawnResult(
                    execution_id=execution_id,
                    mode="agent",
                    status=status_result.status,
                    summary=summary,
                    started_at=status_result.started_at,
                    ended_at=status_result.ended_at,
                )
            except Exception as exc:
                return SpawnResult(
                    execution_id=execution_id,
                    mode="agent",
                    status=ExecutionStatus.FAILED,
                    error=f"get_final_result error: {exc}",
                    ended_at=datetime.now(timezone.utc),
                )

        # Step 3: Read the JSONL transcript and extract the last assistant message
        summary: Optional[str] = None
        outputs: Optional[dict[str, Any]] = None

        try:
            path = Path(transcript_path)
            if path.exists():
                with path.open() as f:
                    lines = f.readlines()

                # Walk backwards to find the last assistant message
                for line in reversed(lines):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if entry.get("type") != "message":
                        continue

                    msg = entry.get("message", {})
                    if msg.get("role") != "assistant":
                        continue

                    content = msg.get("content", "")
                    if isinstance(content, list):
                        # Extract text from content blocks
                        text_parts = [
                            block.get("text", "")
                            for block in content
                            if isinstance(block, dict) and block.get("type") == "text"
                        ]
                        content = "\n".join(text_parts)

                    summary = content.strip()

                    # Try to parse JSON outputs
                    if summary:
                        # Strip markdown fences if present
                        stripped = summary
                        if stripped.startswith("```"):
                            stripped_lines = stripped.splitlines()
                            start = 1
                            end = len(stripped_lines)
                            if stripped_lines[-1].strip() == "```":
                                end -= 1
                            stripped = "\n".join(stripped_lines[start:end]).strip()

                        try:
                            parsed = json.loads(stripped)
                            if isinstance(parsed, dict):
                                outputs = parsed
                            elif isinstance(parsed, list):
                                # Wrap list under a key if we can infer it
                                outputs = {"result": parsed}
                        except (json.JSONDecodeError, TypeError):
                            pass

                    ended_at = _parse_dt(entry.get("timestamp"))
                    break

        except Exception as exc:
            return SpawnResult(
                execution_id=execution_id,
                mode="agent",
                status=ExecutionStatus.FAILED,
                error=f"Transcript read error: {exc}",
                started_at=started_at,
                ended_at=datetime.now(timezone.utc),
            )

        return SpawnResult(
            execution_id=execution_id,
            mode="agent",
            status=ExecutionStatus.COMPLETED,
            summary=summary,
            outputs=outputs,
            started_at=started_at,
            ended_at=ended_at or datetime.now(timezone.utc),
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
