# spawner

Execution adapter layer for ClawTower. Provides a unified interface for launching agent work — either a full agent session or a one-shot LLM call.

## Overview

Spawner sits between `flow-core` (workflow nodes) and actual execution backends. It abstracts over:

- **OpenClaw adapter** — calls the OpenClaw gateway REST API to spawn real agent sessions or run LLM completions
- **Mock adapter** — returns deterministic fake results for testing and local development

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```python
from spawner import Spawner, SpawnerConfig, SpawnerRequest

# Use mock adapter (no OpenClaw gateway required)
config = SpawnerConfig(adapter="mock")
spawner = Spawner(config=config)

# Spawn a long-running agent
result = spawner.spawn_agent(SpawnerRequest(
    mode="agent",
    instruction="Write a Python CLI tool that echoes its arguments",
    timeout_min=10,
))
print(result.status)   # ExecutionStatus.COMPLETED
print(result.summary)  # "Mock agent completed successfully"

# One-shot LLM call
result = spawner.run_once(SpawnerRequest(
    mode="oneshot",
    instruction="What is the capital of France?",
    context="You are a helpful geography assistant.",
))
print(result.summary)  # LLM response text

# One-shot with explicit model config (llm_config)
from spawner.models.request import ModelConfig
result = spawner.run_once(SpawnerRequest(
    mode="oneshot",
    instruction="Summarise this in one sentence.",
    llm_config=ModelConfig(model="claude-3-5-sonnet-latest", temperature=0.3),
))
print(result.summary)

# Check status
status = spawner.get_status(result.execution_id)
print(status.progress)  # 0.0 – 1.0

# Get final result
final = spawner.get_final_result(result.execution_id)
print(final.outputs)
```

### Context Manager

`Spawner` supports context manager usage for automatic resource cleanup:

```python
from spawner import Spawner, SpawnerConfig, SpawnerRequest

config = SpawnerConfig(adapter="mock")
with Spawner(config=config) as sp:
    result = sp.run_once(SpawnerRequest(
        mode="oneshot",
        instruction="What is 2 + 2?",
    ))
    print(result.summary)
# HTTP client is automatically closed on exit
```

## Configuration

All config values can be overridden via environment variables:

| Env var | Default | Description |
|---|---|---|
| `SPAWNER_BACKEND_URL` | `http://localhost:4717` | OpenClaw gateway URL |
| `SPAWNER_MODEL` | `default` | Default model for `run_once`; use `default` to let OpenClaw resolve via routing config |
| `SPAWNER_ADAPTER` | `openclaw` | Adapter: `mock` or `openclaw` |
| `SPAWNER_HTTP_TIMEOUT` | `60.0` | HTTP timeout in seconds |
| `SPAWNER_DEFAULT_TIMEOUT_MIN` | `30` | Default agent timeout in minutes |

## Architecture

```
Spawner (facade)
├── execution_adapter/
│   ├── AbstractAdapter       # Interface
│   ├── MockAdapter           # Deterministic fake results
│   └── OpenClawAdapter       # Real HTTP calls to OpenClaw
├── status_manager/
│   └── StatusManager         # In-memory status tracking
├── result_normalizer/
│   └── ResultNormalizer      # Converts backend responses to SpawnResult
├── session_bridge/
│   └── SessionBridge         # Structured JSON log emitter
└── models/
    ├── SpawnerRequest        # Input model
    ├── SpawnResult           # Output model
    ├── StatusResult          # Status model
    └── ExecutionStatus       # Enum: PENDING, RUNNING, COMPLETED, FAILED, CANCELLED, TIMEOUT
```

## Testing

```bash
pytest tests/ -v
```

## OpenClaw API Endpoints

| Operation | Method | Path |
|---|---|---|
| `spawn_agent` | POST | `/api/sessions/spawn` |
| `run_once` | POST | `/api/chat/completions` |
| `get_status` | GET | `/api/sessions/{id}/status` |
| `get_final_result` | GET | `/api/sessions/{id}` |
