"""Live test infrastructure — requires a running OpenClaw gateway."""
import pytest
import httpx

GATEWAY_URL = "http://localhost:18789"

def _read_gateway_token() -> str:
    """Read the gateway auth token from ~/.openclaw/openclaw.json."""
    import json
    from pathlib import Path

    config_path = Path.home() / ".openclaw" / "openclaw.json"
    if not config_path.exists():
        return ""
    try:
        data = json.loads(config_path.read_text())
        # Try gateway.auth.token path
        return data.get("gateway", {}).get("auth", {}).get("token", "")
    except Exception:
        return ""


GATEWAY_TOKEN = _read_gateway_token()


@pytest.fixture(scope="session", autouse=True)
def require_gateway():
    """Skip all live tests if the gateway is not running."""
    try:
        r = httpx.get(
            f"{GATEWAY_URL}/health",
            headers={"Authorization": f"Bearer {GATEWAY_TOKEN}"},
            timeout=5,
        )
        r.raise_for_status()
    except Exception as exc:
        pytest.skip(f"Live gateway not running at {GATEWAY_URL}: {exc}")
