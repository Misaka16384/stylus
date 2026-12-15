"""Configuration models and loader for Stylus (ASR) styles and serving backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


_PACKAGE_DIR = Path(__file__).resolve().parent
_PACKAGED_CONFIG_PATH = _PACKAGE_DIR / "_data" / "styles.yaml"
_REPO_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "styles.yaml"
    if len(Path(__file__).resolve().parents) >= 3
    else _PACKAGED_CONFIG_PATH
)

DEFAULT_CONFIG_PATH: Path = (
    _REPO_CONFIG_PATH if _REPO_CONFIG_PATH.is_file() else _PACKAGED_CONFIG_PATH
)


def resolve_default_config_path() -> Path:
    """Resolve `styles.yaml` across env overrides, git checkouts, and installed wheels.

    Resolution order:
    1. Non-empty `STYLUS_CONFIG` or `ASR_CONFIG` environment variable.
    2. Editable / git-checkout `configs/styles.yaml` (if present).
    3. Wheel-packaged `asr/_data/styles.yaml`.
    """
    for env_var in ("STYLUS_CONFIG", "ASR_CONFIG"):
        raw = os.environ.get(env_var, "").strip()
        if raw:
            return Path(raw).expanduser()
    if _REPO_CONFIG_PATH.is_file():
        return _REPO_CONFIG_PATH
    return _PACKAGED_CONFIG_PATH


class SamplingConfig(BaseModel):
    n: int = Field(default=4, ge=1, le=16)
    temperature: float = Field(default=0.45, ge=0.0, le=2.0)
    top_p: float = Field(default=0.88, gt=0.0, le=1.0)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    repeat_penalty: float = Field(default=1.05, ge=1.0, le=2.0)
    max_tokens: int = Field(default=640, ge=64, le=4096)


class ValidationConfig(BaseModel):
    min_word_ratio: float = Field(default=0.65, gt=0.0)
    max_word_ratio: float = Field(default=2.60, gt=0.0)
    allow_multi_paragraph: bool = False


class CorpusConfig(BaseModel):
    pre_date_cutoff: str = "2022-01-01"
    journal_ref_patterns: list[str] = Field(default_factory=list)
    arxiv_categories: list[str] = Field(default_factory=list)
    group_tex_dir: str = ""
    target_train_paragraphs: int = 1500
    blind_eval_paragraphs: int = 80


class LoraAdapterWeight(BaseModel):
    """Single LoRA adapter weight entry for llama-server additive multi-LoRA blending."""

    id: int = Field(default=0, ge=0)
    scale: float = 1.0


class StyleProfile(BaseModel):
    display_name: str
    description: str
    lora_id: int = 0
    lora_path: str = ""
    lora_scale: float = 1.0
    lora_adapters: list[LoraAdapterWeight] = Field(default_factory=list)
    mix_styles: dict[str, int] = Field(default_factory=dict)
    model_name: str | None = None  # Optional override when using OpenAI-compat merged models
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    corpus: CorpusConfig = Field(default_factory=CorpusConfig)

    @field_validator("mix_styles")
    @classmethod
    def _validate_mix_styles(cls, value: dict[str, int]) -> dict[str, int]:
        for style_name, count in value.items():
            stripped = style_name.strip()
            if not stripped or any(ch.isspace() for ch in stripped):
                raise ValueError(f"Invalid style name in mix_styles: {style_name!r}")
            if count <= 0:
                raise ValueError(
                    f"Mix count for style '{style_name}' must be a positive integer, got {count}."
                )
        return value

    def resolved_lora_payload(self) -> list[dict[str, float | int]]:
        """Return the `llama-server` `/completion` `lora` payload list.

        When `lora_adapters` is non-empty, enables native runtime additive
        multi-LoRA blending (`s1*B1*A1*x + s2*B2*A2*x`, zero cross-terms);
        otherwise falls back to the single `(lora_id, lora_scale)` adapter.
        """
        if self.lora_adapters:
            return [{"id": a.id, "scale": a.scale} for a in self.lora_adapters]
        return [{"id": self.lora_id, "scale": self.lora_scale}]


class ServingConfig(BaseModel):
    backend: Literal["llama_server", "openai_compat", "hf_space"] = "llama_server"
    base_url: str = "http://127.0.0.1:8080"
    base_model_gguf: str = "models/base.gguf"
    parallel_slots: int = 4
    ctx_size: int = 4096
    timeout_seconds: float = 240.0
    candidate_base_models: list[str] = Field(default_factory=list)


class AppConfig(BaseModel):
    serving: ServingConfig = Field(default_factory=ServingConfig)
    styles: dict[str, StyleProfile] = Field(default_factory=dict)

    def get_style(self, style: str) -> StyleProfile:
        if style not in self.styles:
            available = ", ".join(sorted(self.styles.keys()))
            raise KeyError(f"Unknown style '{style}'. Available styles: {available}")
        return self.styles[style]


def _should_apply_persisted_path(persisted: str | None, current: str | None) -> bool:
    if not persisted or not persisted.strip():
        return False
    persisted_path = Path(persisted).expanduser()
    if persisted_path.is_file():
        return True
    if not current or not current.strip():
        return True
    return not Path(current).expanduser().is_file()


def apply_user_config_overrides(cfg: AppConfig, user_cfg: object) -> AppConfig:
    """Apply persisted `UserConfig` model/LoRA paths and `host`/`port` into `AppConfig`."""
    from asr.user_config import UserConfig

    if not isinstance(user_cfg, UserConfig):
        return cfg

    base_persisted = user_cfg.resolved_base_model_gguf()
    if _should_apply_persisted_path(base_persisted, cfg.serving.base_model_gguf):
        assert base_persisted is not None
        cfg.serving.base_model_gguf = base_persisted

    if "prl" in cfg.styles:
        prl_persisted = user_cfg.resolved_prl_lora_path()
        if _should_apply_persisted_path(prl_persisted, cfg.styles["prl"].lora_path):
            assert prl_persisted is not None
            cfg.styles["prl"].lora_path = prl_persisted

    if "prb_prx" in cfg.styles:
        prb_persisted = user_cfg.resolved_prb_lora_path()
        if _should_apply_persisted_path(prb_persisted, cfg.styles["prb_prx"].lora_path):
            assert prb_persisted is not None
            cfg.styles["prb_prx"].lora_path = prb_persisted

    profile = user_cfg.serving_profile
    if profile is not None and cfg.serving.backend == "llama_server":
        host = (profile.host or "").strip()
        port = profile.port
        if host and port:
            cfg.serving.base_url = f"http://{host}:{port}"
        if profile.parallel is not None and profile.parallel > 0:
            cfg.serving.parallel_slots = profile.parallel
        if profile.ctx_size is not None and profile.ctx_size > 0:
            cfg.serving.ctx_size = profile.ctx_size

    return cfg


def load_config(
    config_path: Path | str | None = None,
    *,
    apply_user_config: bool = True,
) -> AppConfig:
    path = Path(config_path) if config_path else resolve_default_config_path()
    with path.open("r", encoding="utf-8-sig") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = AppConfig.model_validate(raw)
    if not config_path and apply_user_config:
        from asr.user_config import load_user_config

        user_cfg = load_user_config()
        if user_cfg is not None:
            apply_user_config_overrides(cfg, user_cfg)
    return cfg

