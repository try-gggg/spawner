# Spawner — Stable Contracts

**Contract version:** 1.0 (stabilized 2026-03-22)

This document defines the stable public interface of the `spawner` package. Any change to this document is a **breaking change** and requires a version bump.

Callers (e.g. `flow-core`, workflow nodes) must depend only on what is specified here — not on internal implementation details.

---

## Schema Contracts

### SpawnerRequest

Input model for both `spawn_agent` and `run_once`.

```python
class SpawnerRequest(BaseModel):
    mode: Literal["agent", "oneshot"] = "agent"
    instruction: str                               # REQUIRED — the task or prompt
    context: Optional[str] = None                  # Background context / system prompt
    scope: Optional[list[str]] = None              # File/module scope restrictions (agent mode)
    allowed_skills: Optional[list[str]] = None     # Skills the agent may use (agent mode)
    timeout_min: int = 30                          # Agent execution timeout in minutes
    expected_outputs: Optional[dict[str, str]] = None  # Output schema: {key -> type_description}
    llm_config: Optional[ModelConfig] = None       # Model override for oneshot mode
```

#### ModelConfig (nested)

```python
class ModelConfig(BaseModel):
    model: Optional[str] = None           # Model identifier (overrides SPAWNER_MODEL)
    temperature: Optional[float] = None   # Sampling temperature
    max_tokens: Optional[int] = None      # Max output tokens
```

---

### SpawnResult

Return type of `spawn_agent`, `run_once`, and `get_final_result`.

```python
class SpawnResult(BaseModel):
    execution_id: str                        # Unique execution identifier
    mode: str                                # "agent" or "oneshot"
    status: ExecutionStatus                  # Final or current status
    summary: Optional[str] = None            # Short human-readable summary of outcome
    outputs: Optional[dict[str, Any]] = None # Structured outputs: {key -> value}
    error: Optional[str] = None              # Error message if status is FAILED
    started_at: Optional[datetime] = None    # Execution start time (UTC)
    ended_at: Optional[datetime] = None      # Execution end time (UTC); None if still running
```

---

### StatusResult

Return type of `get_status`.

```python
class StatusResult(BaseModel):
    run_id: str                              # Execution identifier
    status: ExecutionStatus                  # Current status
    progress: Optional[float] = None         # 0.0–1.0 progress fraction; None if unknown
    latest_message: Optional[str] = None     # Most recent status message
    started_at: Optional[datetime] = None    # Execution start time (UTC)
    updated_at: Optional[datetime] = None    # Last status update time (UTC)
    ended_at: Optional[datetime] = None      # Completion time (UTC); None if still running
```

---

### ExecutionStatus

```python
class ExecutionStatus(str, Enum):
    PENDING   = "pending"    # Queued, not yet started
    RUNNING   = "running"    # Currently executing
    COMPLETED = "completed"  # Finished successfully
    FAILED    = "failed"     # Finished with error
    CANCELLED = "cancelled"  # Cancelled before completion
    TIMEOUT   = "timeout"    # Exceeded time limit
```

Terminal states: `COMPLETED`, `FAILED`, `CANCELLED`, `TIMEOUT`. Once in a terminal state, status will not change.

---

## Method Contracts

### `Spawner.spawn_agent(request: SpawnerRequest) -> SpawnResult`

Launches a long-running agent session.

- `request.mode` should be `"agent"` (not enforced at this layer — adapter decides)
- Returns immediately with an initial `SpawnResult`
- For `OpenClawAdapter`: `status` will be `RUNNING` on return; poll with `get_status` / `get_final_result`
- For `MockAdapter`: `status` will be `COMPLETED` on return (synchronous fake)
- Logs: emits `spawn_requested` and `execution_started` events; `execution_completed` only if terminal on return

**Guarantees:**
- Always returns a `SpawnResult` — never raises (errors are captured in `status=FAILED, error=...`)
- `execution_id` is always a non-empty string

---

### `Spawner.run_once(request: SpawnerRequest) -> SpawnResult`

Executes a single LLM call (oneshot mode).

- `request.mode` should be `"oneshot"`
- Returns with `status=COMPLETED` and `summary` containing the model response text
- `outputs` is always `None` for oneshot calls
- Model used: `request.llm_config.model` if set, else `SpawnerConfig.model` (default: `"default"`)

**Guarantees:**
- Always returns a `SpawnResult` — never raises
- `ended_at` is always set on return (synchronous call)

---

### `Spawner.get_status(execution_id: str) -> StatusResult`

Returns current execution status.

- Checks in-memory cache first for terminal states (avoids redundant backend calls)
- For non-cached or non-terminal states, queries the adapter
- Updates cache with the result

**Guarantees:**
- Always returns a `StatusResult` — never raises
- `run_id` matches the provided `execution_id`

---

### `Spawner.get_final_result(execution_id: str) -> SpawnResult`

Fetches the normalized final result of a completed execution.

- Should be called after `get_status` returns a terminal status
- Calling it on a still-running execution is valid but may return non-terminal status

**Guarantees:**
- Always returns a `SpawnResult` — never raises
- For `MockAdapter`: returns the stored result from the original spawn call

---

### `Spawner.close()`

Closes the adapter and releases held resources (e.g. httpx.Client connections).

- Safe to call multiple times
- Also triggered by `__exit__` (context manager) and `__del__`

---

## Configuration Contract

`SpawnerConfig` can be constructed directly or read from environment:

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `backend_url` | `SPAWNER_BACKEND_URL` | `http://localhost:4717` | OpenClaw gateway URL |
| `model` | `SPAWNER_MODEL` | `"default"` | Default model for `run_once`; `"default"` lets OpenClaw resolve via its routing config |
| `adapter` | `SPAWNER_ADAPTER` | `"openclaw"` | `"mock"` or `"openclaw"` |
| `http_timeout` | `SPAWNER_HTTP_TIMEOUT` | `60.0` | HTTP timeout in seconds |
| `default_timeout_min` | `SPAWNER_DEFAULT_TIMEOUT_MIN` | `30` | Default agent timeout in minutes |

---

## Error Handling Contract

Spawner **never raises** from its public methods. All errors are captured and returned as:

```python
SpawnResult(
    execution_id="err-<random>",
    mode="agent",  # or "oneshot"
    status=ExecutionStatus.FAILED,
    error="<error description>",
    started_at=<when the call started>,
    ended_at=<when the error was captured>,
)
```

Callers must always check `result.status` before using `result.summary` or `result.outputs`.

**Exception:** `OpenClawAdapter.__init__` raises `RuntimeError` when `skip_probe=False`
(the default) and the gateway is unreachable or returns a non-200 health response.
This is intentional — misconfiguration surfaces at construction time, not during
workflow execution. Pass `skip_probe=True` to suppress the probe in test environments.

---

## Stability Guarantees

The following are **stable** and will not change without a version bump:

- Field names on `SpawnerRequest`, `SpawnResult`, `StatusResult`
- `ExecutionStatus` enum values
- Method signatures on `Spawner`
- The "never raises" contract on all public methods
- The `execution_id` format contract (non-empty string; prefix convention is internal)

The following are **internal** and may change:

- `_map_status`, `_parse_dt` in `spawner/utils.py`
- `_TERMINAL` constant in `spawner/spawner.py`
- Adapter-specific response parsing logic
- Log event names in `session_bridge`
- `ResultNormalizer` (internal utility, not part of public surface)

---

## OpenClawAdapter Constructor Probe

When `OpenClawAdapter` is instantiated with `skip_probe=False` (the default),
it performs a liveness check against `GET {backend_url}/health`.

**Behavior:**
- If the gateway responds with HTTP 200: initialization succeeds
- If the gateway is unreachable (network error): raises `RuntimeError`
- If the gateway responds with non-200: raises `RuntimeError`
- If `skip_probe=True`: no HTTP call is made; initialization always succeeds

**Usage in tests:** Always pass `skip_probe=True` to avoid requiring a live gateway.

**Usage in production:** `Spawner(config)` passes `skip_probe` through to the adapter.
Pass `Spawner(config, skip_probe=True)` only in integration test fixtures.
