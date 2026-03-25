"""Live spawner tests — require a running OpenClaw gateway.

Run with:
    python3 -m pytest tests/live/ -m live -v --timeout=300

These tests are excluded from normal CI:
    python3 -m pytest tests/ -m "not live"
"""
import time
from typing import Optional

import pytest

from spawner.config import SpawnerConfig
from spawner.execution_adapter.openclaw_adapter import OpenClawAdapter
from spawner.models import ExecutionStatus

from .conftest import GATEWAY_TOKEN, GATEWAY_URL

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_live_config(timeout: float = 60.0) -> SpawnerConfig:
    return SpawnerConfig(
        backend_url=GATEWAY_URL,
        token=GATEWAY_TOKEN,
        http_timeout=timeout,
    )


def make_live_adapter(timeout: float = 60.0) -> OpenClawAdapter:
    """Create an OpenClawAdapter against the live gateway (probe skipped — conftest already checked)."""
    return OpenClawAdapter(config=make_live_config(timeout), skip_probe=True)


def poll_until_done(adapter: OpenClawAdapter, execution_id: str, timeout_s: int = 120) -> None:
    """Poll get_status() until COMPLETED or FAILED, or raise TimeoutError."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        status = adapter.get_status(execution_id)
        if status.status in (ExecutionStatus.COMPLETED, ExecutionStatus.FAILED):
            return
        time.sleep(5)
    raise TimeoutError(f"Execution {execution_id} did not complete within {timeout_s}s")


# ---------------------------------------------------------------------------
# Issue 4a — get_final_result() reads transcript correctly
# ---------------------------------------------------------------------------

@pytest.mark.live
class TestLiveGetFinalResult:
    def test_live_get_final_result_populates_summary_from_transcript(self) -> None:
        """Spawn a real sub-agent with a simple JSON instruction and verify
        get_final_result() correctly extracts the last assistant message.

        Pins that the transcript reader works under normal conditions.
        If get_final_result() starts returning summary='' for completed sessions,
        this breaks and surfaces the bug immediately.
        """
        adapter = make_live_adapter()
        from spawner.models import SpawnerRequest

        request = SpawnerRequest(
            mode="agent",
            instruction='Reply with exactly this JSON and nothing else: {"status": "ok"}',
            timeout_min=5,
        )

        spawn_result = adapter.spawn_agent(request)
        assert spawn_result.status == ExecutionStatus.RUNNING, (
            f"spawn_agent returned unexpected status: {spawn_result.status}, error: {spawn_result.error}"
        )

        execution_id = spawn_result.execution_id

        # Wait for completion (up to 120s)
        poll_until_done(adapter, execution_id, timeout_s=110)

        result = adapter.get_final_result(execution_id)

        assert result.summary, (
            "get_final_result() returned empty summary — transcript reader failed or "
            "sub-agent produced no output."
        )
        assert "status" in result.summary, (
            f"Expected 'status' in summary, got: {result.summary!r}"
        )

    def test_live_agent_node_json_output_flows_into_state(self) -> None:
        """Full end-to-end chain: gateway -> sub-agent -> transcript -> get_final_result() -> outputs.

        Verifies that JSON output from a sub-agent is correctly parsed into
        result.outputs by get_final_result().
        """
        adapter = make_live_adapter()
        from spawner.models import SpawnerRequest

        request = SpawnerRequest(
            mode="agent",
            instruction='Return ONLY this JSON: {"result": "live_ok", "count": 7}',
            timeout_min=5,
        )

        spawn_result = adapter.spawn_agent(request)
        assert spawn_result.status == ExecutionStatus.RUNNING, (
            f"spawn_agent failed: {spawn_result.error}"
        )

        poll_until_done(adapter, spawn_result.execution_id, timeout_s=110)

        result = adapter.get_final_result(spawn_result.execution_id)

        assert result.summary, "get_final_result() returned empty summary."
        assert result.outputs is not None, (
            f"Expected parsed JSON outputs, got None. Summary was: {result.summary!r}"
        )
        assert result.outputs.get("result") == "live_ok", (
            f"Unexpected outputs: {result.outputs}"
        )
        assert result.outputs.get("count") == 7, (
            f"Unexpected outputs: {result.outputs}"
        )


# ---------------------------------------------------------------------------
# Issue 3 — heavy instruction fails gracefully (context exhaustion)
# ---------------------------------------------------------------------------

@pytest.mark.live
class TestLiveHeavyInstruction:
    def test_live_agent_node_heavy_instruction_fails_gracefully(self) -> None:
        """Spawn a sub-agent with a deliberately heavy instruction that may exhaust context.

        Expected outcome (either is acceptable):
        - result.status == COMPLETED with non-empty summary (agent managed)
        - result.summary == '' (agent ran out of context) — documents the failure mode

        The test does NOT assert COMPLETED with outputs — it only asserts that
        get_final_result() returns a SpawnResult and does not raise.
        The assertion on empty summary is informational and documents the bug.
        """
        adapter = make_live_adapter()
        from spawner.models import SpawnerRequest

        heavy_instruction = (
            "You are a code analysis agent. Read the following 15 Python standard library modules "
            "one by one: os, sys, json, pathlib, typing, collections, itertools, functools, "
            "re, hashlib, base64, datetime, math, string, random. "
            "For each module, describe its top 3 most commonly used functions with one sentence each. "
            "Then produce a JSON summary with exactly these 5 fields: "
            '{"modules_analyzed": <int>, "total_functions_described": <int>, '
            '"most_complex_module": "<name>", "simplest_module": "<name>", "summary": "<one sentence>"}'
        )

        request = SpawnerRequest(
            mode="agent",
            instruction=heavy_instruction,
            timeout_min=10,
        )

        spawn_result = adapter.spawn_agent(request)
        assert spawn_result.status == ExecutionStatus.RUNNING, (
            f"spawn_agent failed: {spawn_result.error}"
        )

        poll_until_done(adapter, spawn_result.execution_id, timeout_s=290)

        result = adapter.get_final_result(spawn_result.execution_id)

        # get_final_result must not raise and must return a SpawnResult
        assert result is not None, "get_final_result() returned None — should never happen."
        assert result.execution_id == spawn_result.execution_id

        if not result.summary:
            # Document the failure mode — sub-agent ran out of context
            pytest.xfail(
                "Sub-agent produced no output (possible context exhaustion). "
                f"Status: {result.status}, error: {result.error!r}. "
                "This is the failure mode documented in Issue 3."
            )
