"""Tests for ResultNormalizer."""

import pytest

from spawner.models import ExecutionStatus
from spawner.result_normalizer.normalizer import ResultNormalizer, _map_status, _parse_dt


@pytest.fixture
def normalizer() -> ResultNormalizer:
    return ResultNormalizer()


class TestNormalizeAgentResponse:
    def test_completed_status(self, normalizer: ResultNormalizer) -> None:
        raw = {"status": "completed", "summary": "Done!", "outputs": {"file": "file.txt"}}
        result = normalizer.normalize_agent_response(raw, "exec-1")
        assert result.status == ExecutionStatus.COMPLETED
        assert result.summary == "Done!"
        assert result.outputs == {"file": "file.txt"}
        assert result.execution_id == "exec-1"
        assert result.mode == "agent"

    def test_running_status(self, normalizer: ResultNormalizer) -> None:
        raw = {"status": "running"}
        result = normalizer.normalize_agent_response(raw, "exec-2")
        assert result.status == ExecutionStatus.RUNNING
        assert result.ended_at is None  # not terminal

    def test_failed_status(self, normalizer: ResultNormalizer) -> None:
        raw = {"status": "failed", "error": "Something broke"}
        result = normalizer.normalize_agent_response(raw, "exec-3")
        assert result.status == ExecutionStatus.FAILED
        assert result.error == "Something broke"

    def test_uses_message_as_summary_fallback(self, normalizer: ResultNormalizer) -> None:
        raw = {"status": "completed", "message": "Fallback message"}
        result = normalizer.normalize_agent_response(raw, "exec-4")
        assert result.summary == "Fallback message"

    def test_uses_artifacts_as_outputs_fallback(self, normalizer: ResultNormalizer) -> None:
        raw = {"status": "completed", "artifacts": {"image": "art.png"}}
        result = normalizer.normalize_agent_response(raw, "exec-5")
        assert result.outputs == {"image": "art.png"}


class TestNormalizeOneshotResponse:
    def test_successful_completion(self, normalizer: ResultNormalizer) -> None:
        raw = {
            "id": "chatcmpl-1",
            "choices": [{"message": {"content": "The answer is 42."}}],
        }
        result = normalizer.normalize_oneshot_response(raw, "oneshot-1")
        assert result.status == ExecutionStatus.COMPLETED
        assert result.summary == "The answer is 42."
        assert result.mode == "oneshot"

    def test_empty_choices(self, normalizer: ResultNormalizer) -> None:
        raw = {"id": "chatcmpl-2", "choices": []}
        result = normalizer.normalize_oneshot_response(raw, "oneshot-2")
        assert result.summary is None
        assert result.status == ExecutionStatus.COMPLETED

    def test_error_field_triggers_failed(self, normalizer: ResultNormalizer) -> None:
        raw = {"error": {"message": "Rate limit exceeded"}}
        result = normalizer.normalize_oneshot_response(raw, "oneshot-3")
        assert result.status == ExecutionStatus.FAILED
        assert result.error is not None


class TestNormalizeFinalResult:
    def test_completed_result(self, normalizer: ResultNormalizer) -> None:
        raw = {
            "status": "completed",
            "mode": "agent",
            "summary": "All done",
            "outputs": {"result": "output.json"},
        }
        result = normalizer.normalize_final_result(raw, "final-1")
        assert result.status == ExecutionStatus.COMPLETED
        assert result.mode == "agent"
        assert result.summary == "All done"
        assert result.outputs == {"result": "output.json"}

    def test_failed_result(self, normalizer: ResultNormalizer) -> None:
        raw = {"status": "failed", "error": "Timeout exceeded"}
        result = normalizer.normalize_final_result(raw, "final-2")
        assert result.status == ExecutionStatus.FAILED
        assert result.error == "Timeout exceeded"

    def test_result_field_as_summary_fallback(self, normalizer: ResultNormalizer) -> None:
        raw = {"status": "completed", "result": "Use the result field"}
        result = normalizer.normalize_final_result(raw, "final-3")
        assert result.summary == "Use the result field"

    def test_default_mode_is_agent(self, normalizer: ResultNormalizer) -> None:
        raw = {"status": "completed"}
        result = normalizer.normalize_final_result(raw, "final-4")
        assert result.mode == "agent"


class TestHelperFunctions:
    def test_map_status_all_known(self) -> None:
        cases = {
            "pending": ExecutionStatus.PENDING,
            "running": ExecutionStatus.RUNNING,
            "completed": ExecutionStatus.COMPLETED,
            "done": ExecutionStatus.COMPLETED,
            "success": ExecutionStatus.COMPLETED,
            "failed": ExecutionStatus.FAILED,
            "error": ExecutionStatus.FAILED,
            "cancelled": ExecutionStatus.CANCELLED,
            "canceled": ExecutionStatus.CANCELLED,
            "timeout": ExecutionStatus.TIMEOUT,
            "timed_out": ExecutionStatus.TIMEOUT,
            "timedout": ExecutionStatus.TIMEOUT,
        }
        for raw, expected in cases.items():
            assert _map_status(raw) == expected, f"Failed for {raw!r}"

    def test_map_status_unknown(self) -> None:
        assert _map_status("mystery") == ExecutionStatus.FAILED

    def test_parse_dt_z_suffix(self) -> None:
        dt = _parse_dt("2026-01-15T09:30:00Z")
        assert dt is not None
        assert dt.month == 1
        assert dt.day == 15

    def test_parse_dt_offset(self) -> None:
        dt = _parse_dt("2026-01-15T09:30:00+08:00")
        assert dt is not None

    def test_parse_dt_none(self) -> None:
        assert _parse_dt(None) is None

    def test_parse_dt_empty_string(self) -> None:
        assert _parse_dt("") is None

    def test_parse_dt_invalid(self) -> None:
        assert _parse_dt("garbage") is None
