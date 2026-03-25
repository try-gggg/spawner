"""Live timeout tests — require a running OpenClaw gateway.

Run with:
    python3 -m pytest tests/live/ -m live -v --timeout=300

These tests verify that SpawnerConfig.http_timeout behaves correctly
under real gateway load.
"""
import time

import pytest

from spawner.config import SpawnerConfig
from spawner.execution_adapter.openclaw_adapter import OpenClawAdapter
from spawner.models import ExecutionStatus, SpawnerRequest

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
    return OpenClawAdapter(config=make_live_config(timeout), skip_probe=True)


def poll_until_done(adapter: OpenClawAdapter, execution_id: str, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        status = adapter.get_status(execution_id)
        if status.status in (ExecutionStatus.COMPLETED, ExecutionStatus.FAILED):
            return
        time.sleep(5)
    raise TimeoutError(f"Execution {execution_id} did not complete within {timeout_s}s")


# ---------------------------------------------------------------------------
# Issue 5a — default timeout sufficient for simple agents
# ---------------------------------------------------------------------------

@pytest.mark.live
class TestLiveDefaultTimeout:
    def test_live_default_timeout_sufficient_for_simple_agent(self) -> None:
        """Verify that the default http_timeout=60s does not break simple agent calls.

        Uses DEFAULT SpawnerConfig (no timeout override). The spawn_agent() call
        is fire-and-forget (single POST), and get_status() polls are fast —
        neither should be affected by the 60s timeout under normal gateway load.

        If this breaks, it means either:
        - The gateway is taking >60s to respond to individual HTTP calls, or
        - The default timeout was changed to something pathologically short.
        """
        # Use DEFAULT config — do not override http_timeout
        config = SpawnerConfig(
            backend_url=GATEWAY_URL,
            token=GATEWAY_TOKEN,
            # http_timeout intentionally NOT set — uses default 60.0
        )
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        request = SpawnerRequest(
            mode="agent",
            instruction='Reply with exactly: {"done": true}',
            timeout_min=5,
        )

        spawn_result = adapter.spawn_agent(request)
        assert spawn_result.status == ExecutionStatus.RUNNING, (
            f"spawn_agent failed with default timeout: {spawn_result.error}"
        )

        poll_until_done(adapter, spawn_result.execution_id, timeout_s=110)

        result = adapter.get_final_result(spawn_result.execution_id)
        assert result.status == ExecutionStatus.COMPLETED, (
            f"Agent did not complete: status={result.status}, error={result.error!r}"
        )
        assert result.summary, (
            "Default timeout caused premature failure — summary is empty."
        )


# ---------------------------------------------------------------------------
# Issue 5b — heavy agent behaviour under default timeout
# ---------------------------------------------------------------------------

@pytest.mark.live
class TestLiveHeavyAgentTimeout:
    def test_live_heavy_agent_requires_extended_timeout(self) -> None:
        """Verify that a heavier agent task still completes with default config.

        spawn_agent() is fire-and-forget — the 60s timeout only applies to
        the single POST that spawns the session, not to the overall task duration.
        Subsequent get_status() polls each complete in <1s under normal load.

        If this test fails due to TimeoutError from our poll loop (not httpx):
        - The gateway poll loop itself is unexpectedly slow
        - Document as confirmed bug in get_status() timeout handling

        If it fails due to httpx.ReadTimeout on spawn_agent() or get_status():
        - The gateway is responding slowly to individual HTTP requests
        - Document as confirmed gateway performance bug
        """
        config = SpawnerConfig(
            backend_url=GATEWAY_URL,
            token=GATEWAY_TOKEN,
            # http_timeout intentionally NOT set — uses default 60.0
        )
        adapter = OpenClawAdapter(config=config, skip_probe=True)

        # A moderately heavy task — read a real file and summarise it
        request = SpawnerRequest(
            mode="agent",
            instruction=(
                "Read the file at /root/.openclaw/workspace/projects/clawtower/spawner/README.md "
                "and produce a JSON summary with exactly these fields: "
                '{"title": "<string>", "section_count": <int>, "one_sentence_summary": "<string>"}'
            ),
            timeout_min=10,
        )

        spawn_result = adapter.spawn_agent(request)
        assert spawn_result.status == ExecutionStatus.RUNNING, (
            f"spawn_agent failed: {spawn_result.error}"
        )

        try:
            poll_until_done(adapter, spawn_result.execution_id, timeout_s=280)
        except TimeoutError:
            pytest.fail(
                "poll_until_done timed out — either the gateway is slow to respond "
                "to get_status() polls (httpx timeout issue) or the sub-agent ran too long. "
                "If caused by httpx.ReadTimeout, document as confirmed Issue 5b bug."
            )

        result = adapter.get_final_result(spawn_result.execution_id)
        assert result.status == ExecutionStatus.COMPLETED, (
            f"Heavy agent did not complete: status={result.status}, error={result.error!r}"
        )
        assert result.summary, "Heavy agent produced no output."
