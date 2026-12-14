"""Shared pytest fixtures for Stylus tests (isolating user config from host environment)."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_stylus_user_config(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent tests from reading/mutating the host user's persistent Stylus config.json."""
    cfg_dir = tmp_path_factory.mktemp("stylus_user_cfg")
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(cfg_dir))
    monkeypatch.delenv("PLUGIN_DATA", raising=False)
