"""Integration tests verifying Spawner._build_adapter() behaviour.

These tests focus on the skip_probe path that prevents RuntimeError when
constructing an OpenClawAdapter in environments without a live gateway.
"""

import pytest

from spawner import Spawner, SpawnerConfig


class TestSpawnerBuildAdapter:
    def test_spawner_with_openclaw_adapter_respects_skip_probe(self):
        """Spawner(config, skip_probe=True) must not call _probe_capabilities."""
        config = SpawnerConfig(backend_url="http://nowhere:9999", token="tok", adapter="openclaw")
        # Should NOT raise — skip_probe=True bypasses the gateway health check
        spawner = Spawner(config=config, skip_probe=True)
        assert spawner is not None

    def test_spawner_with_mock_adapter_ignores_skip_probe(self):
        """MockAdapter never makes HTTP calls regardless of skip_probe."""
        config = SpawnerConfig(backend_url="http://nowhere:9999", token="tok", adapter="mock")
        spawner = Spawner(config=config)  # no skip_probe needed for mock
        assert spawner is not None
