"""Persistent cross-workspace user and plugin configuration for Stylus (ASR).

Stores absolute paths to local Comet-12B GGUF weights, `llama-server`, calibrated
GPU serving profiles (`--device`, `--n-gpu-layers`, `--ctx-size`, `--parallel`),
and preferred Phase-2 backend settings so `stylus serve`, `stylus detect-env`,
and `stylus draft` work seamlessly from any paper workspace without re-specifying
paths or hitting the 8 GB Windows WDDM swap cliff.

Resolution order (`resolve_user_config_path`):
1. `$STYLUS_CONFIG_DIR/config.json` (if `STYLUS_CONFIG_DIR` is non-empty)
2. `$PLUGIN_DATA/config.json` (if `PLUGIN_DATA` is non-empty — Antigravity/Codex plugin data dir)
3. On read (`for_write=False`): `~/.gemini/antigravity/plugin_data/stylus/config.json`
   if it exists; otherwise platform user config (`%APPDATA%\\stylus\\config.json`
   on Windows when `APPDATA` is set, else `~/.config/stylus/config.json`).
4. On write (`for_write=True`): prefers `$STYLUS_CONFIG_DIR/config.json` ->
   `$PLUGIN_DATA/config.json` -> `~/.gemini/antigravity/plugin_data/stylus/config.json`
   (when `~/.gemini/antigravity/plugin_data` already exists) -> platform user config.

Optional per-workspace overrides (`.stylus.yaml`, `.stylus.yml`, or `.stylus.json`
in the active workspace or cwd) are deep-merged cleanly on top of the persistent
user config when reading.
"""

from __future__ import annotations

import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

USER_CONFIG_FILENAME = "config.json"
WORKSPACE_OVERRIDE_FILENAMES: tuple[str, ...] = (".stylus.yaml", ".stylus.yml", ".stylus.json")

_DEFAULT_BASE_FILENAME = "base.gguf"
_DEFAULT_PRL_LORA_REL = Path("loras") / "comet-4.1-prelude-f16.gguf"
_DEFAULT_PRB_LORA_REL = Path("loras") / "comet-4.1-fugue-f16.gguf"


class CalibratedServingProfile(BaseModel):
    """Calibrated local `llama-server` hardware & context profile."""

    preset: str | None = None
    device: str | None = None
    n_gpu_layers: int | None = None
    ctx_size: int | None = None
    parallel: int | None = None
    flash_attn: str = "on"
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    host: str = "127.0.0.1"
    port: int = 8080


class UserConfig(BaseModel):
    """Persistent cross-workspace Stylus user / plugin configuration."""

    schema_version: int = 1
    models_dir: str | None = None
    base_model_gguf: str | None = None
    prl_lora_path: str | None = None
    prb_lora_path: str | None = None
    llama_server_path: str | None = None
    preferred_backend: Literal["local", "colab", "hf_space", "phase1_only"] | None = None
    serving_profile: CalibratedServingProfile | None = None
    calibration_meta: dict[str, Any] = Field(default_factory=dict)
    colab: dict[str, Any] = Field(default_factory=dict)

    def resolved_base_model_gguf(self) -> str | None:
        if self.base_model_gguf and self.base_model_gguf.strip():
            return self.base_model_gguf.strip()
        if self.models_dir and self.models_dir.strip():
            return str(Path(self.models_dir).expanduser() / _DEFAULT_BASE_FILENAME)
        return None

    def resolved_prl_lora_path(self) -> str | None:
        if self.prl_lora_path and self.prl_lora_path.strip():
            return self.prl_lora_path.strip()
        if self.models_dir and self.models_dir.strip():
            return str(Path(self.models_dir).expanduser() / _DEFAULT_PRL_LORA_REL)
        return None

    def resolved_prb_lora_path(self) -> str | None:
        if self.prb_lora_path and self.prb_lora_path.strip():
            return self.prb_lora_path.strip()
        if self.models_dir and self.models_dir.strip():
            return str(Path(self.models_dir).expanduser() / _DEFAULT_PRB_LORA_REL)
        return None


def _platform_user_config_path(home: Path) -> Path:
    if platform.system().lower() == "windows":
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            return Path(appdata).expanduser() / "stylus" / USER_CONFIG_FILENAME
    return home / ".config" / "stylus" / USER_CONFIG_FILENAME


def resolve_user_config_path(
    *,
    for_write: bool = False,
    home_dir: Path | None = None,
) -> Path:
    """Resolve the persistent Stylus `config.json` path across plugin & platform locations."""
    stylus_cfg_dir = os.environ.get("STYLUS_CONFIG_DIR", "").strip()
    if stylus_cfg_dir:
        return Path(stylus_cfg_dir).expanduser() / USER_CONFIG_FILENAME

    plugin_data = os.environ.get("PLUGIN_DATA", "").strip()
    if plugin_data:
        return Path(plugin_data).expanduser() / USER_CONFIG_FILENAME

    home = (home_dir or Path.home()).expanduser()
    ag_plugin_root = home / ".gemini" / "antigravity" / "plugin_data"
    ag_config_path = ag_plugin_root / "stylus" / USER_CONFIG_FILENAME

    if for_write:
        if ag_plugin_root.is_dir() or ag_config_path.is_file():
            return ag_config_path
        return _platform_user_config_path(home)

    if ag_config_path.is_file():
        return ag_config_path
    return _platform_user_config_path(home)


def find_workspace_override_path(workspace_dir: Path | str | None = None) -> Path | None:
    """Locate an optional `.stylus.yaml` / `.stylus.yml` / `.stylus.json` in workspace or cwd."""
    try:
        base = Path(workspace_dir).expanduser().resolve() if workspace_dir is not None else Path.cwd()
        if base.is_file():
            base = base.parent
    except OSError:
        return None

    for filename in WORKSPACE_OVERRIDE_FILENAMES:
        candidate = base / filename
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _read_mapping_file(file_path: Path) -> dict[str, Any] | None:
    """Safely parse a JSON or YAML file into a dict; returns `None` on any error."""
    try:
        if not file_path.is_file():
            return None
        text = file_path.read_text(encoding="utf-8-sig")
    except OSError:
        return None

    try:
        if file_path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            data = yaml.safe_load(text)
    except (ValueError, yaml.YAMLError):
        return None

    return data if isinstance(data, dict) else None


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_user_config_with_source(
    *,
    path: Path | str | None = None,
    workspace_dir: Path | str | None = None,
    home_dir: Path | None = None,
) -> tuple[UserConfig | None, Path | None]:
    """Load persistent `UserConfig` (plus optional workspace override) and return `(cfg, source_path)`.

    Never raises on absent, unreadable, or malformed config files.
    """
    base_path = (
        Path(path).expanduser()
        if path is not None
        else resolve_user_config_path(for_write=False, home_dir=home_dir)
    )
    base_data = _read_mapping_file(base_path)
    source_path: Path | None = base_path if base_data is not None else None

    ws_data: dict[str, Any] | None = None
    ws_path: Path | None = None
    if path is None or workspace_dir is not None:
        ws_path = find_workspace_override_path(workspace_dir)
        if ws_path is not None and ws_path.resolve() != base_path.resolve():
            ws_data = _read_mapping_file(ws_path)

    if base_data is None and ws_data is None:
        return None, None

    if base_data is not None and ws_data is not None:
        merged = _deep_merge_dicts(base_data, ws_data)
    elif base_data is not None:
        merged = base_data
    else:
        assert ws_data is not None
        merged = ws_data
        source_path = ws_path

    try:
        return UserConfig.model_validate(merged), source_path
    except ValidationError:
        # If workspace override caused schema error, fall back to base config cleanly.
        if base_data is not None and ws_data is not None:
            try:
                return UserConfig.model_validate(base_data), base_path
            except ValidationError:
                return None, None
        return None, None


def load_user_config(
    *,
    path: Path | str | None = None,
    workspace_dir: Path | str | None = None,
    home_dir: Path | None = None,
) -> UserConfig | None:
    """Load persistent `UserConfig` cleanly, returning `None` if absent or unreadable."""
    cfg, _source = load_user_config_with_source(
        path=path,
        workspace_dir=workspace_dir,
        home_dir=home_dir,
    )
    return cfg


def save_user_config(
    cfg: UserConfig,
    path: Path | str | None = None,
    *,
    home_dir: Path | None = None,
) -> Path:
    """Atomically write `UserConfig` as JSON, creating parent directories as needed."""
    target = (
        Path(path).expanduser()
        if path is not None
        else resolve_user_config_path(for_write=True, home_dir=home_dir)
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cfg.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp.write(payload)
            tmp.flush()
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    return target
