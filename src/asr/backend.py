"""Local inference backend clients (llama-server multi-LoRA best practice + OpenAI-compat).

Late-2026 best practice:
- `llama-server` loads ONE shared base GGUF plus all style LoRA GGUF adapters with
  `--lora-init-without-apply` and `--parallel 4` (continuous batching for Best-of-4).
- Each `/completion` request dynamically selects the requested style adapter (or
  additive multi-LoRA blend) via `lora: style.resolved_lora_payload()`.
- `OpenAICompatBackend` is provided as a drop-in fallback for vLLM / SGLang / merged GGUFs.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import platform
import re
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urlparse

import httpx

from asr.config import AppConfig, ServingConfig, StyleProfile
from asr.masker import extract_placeholders
from asr.prompting import STOP_SEQUENCES, strip_completion_markers
from asr.validator import prose_word_count

if TYPE_CHECKING:
    from asr.user_config import UserConfig


@dataclass
class RawCandidate:
    index: int
    seed: int
    raw_text: str
    cleaned_text: str
    adapter_label: str = ""


class InferenceBackend(Protocol):
    async def generate_candidates(
        self,
        prompt: str,
        style: StyleProfile,
        *,
        n: int | None = None,
        base_seed: int = 42,
        max_tokens_override: int | None = None,
    ) -> list[RawCandidate]: ...


def compute_dynamic_max_tokens(masked_skeleton: str, style_max_tokens: int) -> int:
    """Compute a safe dynamic `n_predict` ceiling from masked skeleton word & placeholder counts.

    Prevents short paragraphs (e.g. SM bridges or brief derivations) from reserving a full
    640-768 token decode slot while keeping generous headroom so prose never truncates.
    """
    words = prose_word_count(masked_skeleton)
    placeholders = len(extract_placeholders(masked_skeleton))
    est_tokens = words * 1.3 + placeholders * 4.5
    dynamic_cap = max(192, int(est_tokens * 2.1 + 64))
    return min(style_max_tokens, dynamic_cap)


def _supports_kwarg(fn: object, kwarg: str) -> bool:
    """Return True if callable `fn` accepts keyword argument `kwarg` (explicitly or via **kwargs)."""
    try:
        sig = inspect.signature(fn)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


async def call_generate_candidates(
    backend: InferenceBackend,
    prompt: str,
    style: StyleProfile,
    *,
    n: int | None = None,
    base_seed: int = 42,
    max_tokens_override: int | None = None,
) -> list[RawCandidate]:
    """Invoke `backend.generate_candidates`, passing `max_tokens_override` only if accepted."""
    if max_tokens_override is not None and _supports_kwarg(
        backend.generate_candidates, "max_tokens_override"
    ):
        return await backend.generate_candidates(
            prompt,
            style,
            n=n,
            base_seed=base_seed,
            max_tokens_override=max_tokens_override,
        )
    return await backend.generate_candidates(
        prompt,
        style,
        n=n,
        base_seed=base_seed,
    )


class LlamaServerBackend:
    """Native `llama-server` `/completion` backend with per-request LoRA hot-swapping."""

    def __init__(
        self,
        serving: ServingConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.serving = serving
        self.base_url = serving.base_url.rstrip("/")
        self._transport = transport
        self._slot_semaphores: dict[int, asyncio.Semaphore] = {}

    def _get_slot_semaphore(self) -> asyncio.Semaphore:
        """Return an event-loop-local semaphore capping in-flight requests to `parallel_slots`."""
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        sem = self._slot_semaphores.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(max(1, int(self.serving.parallel_slots)))
            self._slot_semaphores = {loop_id: sem}
        return sem

    def compute_request_timeout(self, effective_max_tokens: int) -> float:
        """Compute per-request HTTP read timeout (seconds) for local `llama-server`."""
        return max(
            float(self.serving.timeout_seconds),
            180.0,
            float(max(0, effective_max_tokens)) * 0.6,
        )

    def _make_client(self, *, timeout: float) -> httpx.AsyncClient:
        if self._transport is not None:
            return httpx.AsyncClient(timeout=timeout, transport=self._transport)
        return httpx.AsyncClient(timeout=timeout)

    async def _sample_one(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        style: StyleProfile,
        index: int,
        seed: int,
        *,
        adapter_label: str | None = None,
        max_tokens_override: int | None = None,
    ) -> RawCandidate:
        s = style.sampling
        effective_max_tokens = (
            max_tokens_override if max_tokens_override is not None else s.max_tokens
        )
        payload = {
            "prompt": prompt,
            "n_predict": effective_max_tokens,
            "temperature": s.temperature,
            "top_p": s.top_p,
            "min_p": s.min_p,
            "repeat_penalty": s.repeat_penalty,
            "seed": seed,
            "stop": list(STOP_SEQUENCES),
            "cache_prompt": True,
            "lora": style.resolved_lora_payload(),
        }
        async with self._get_slot_semaphore():
            resp = await client.post(f"{self.base_url}/completion", json=payload)
        resp.raise_for_status()
        data = resp.json()
        raw = data.get("content", "")
        label = adapter_label if adapter_label is not None else style.display_name
        return RawCandidate(
            index=index,
            seed=seed,
            raw_text=raw,
            cleaned_text=strip_completion_markers(raw),
            adapter_label=label,
        )

    async def generate_candidates(
        self,
        prompt: str,
        style: StyleProfile,
        *,
        n: int | None = None,
        base_seed: int = 42,
        max_tokens_override: int | None = None,
    ) -> list[RawCandidate]:
        count = n if n is not None else style.sampling.n
        effective_max_tokens = (
            max_tokens_override if max_tokens_override is not None else style.sampling.max_tokens
        )
        req_timeout = self.compute_request_timeout(effective_max_tokens)
        async with self._make_client(timeout=req_timeout) as client:
            tasks = [
                self._sample_one(
                    client,
                    prompt,
                    style,
                    idx,
                    base_seed + idx,
                    max_tokens_override=max_tokens_override,
                )
                for idx in range(count)
            ]
            return list(await asyncio.gather(*tasks))

    async def health(self) -> dict:
        async with self._make_client(timeout=10.0) as client:
            resp = await client.get(f"{self.base_url}/health")
            resp.raise_for_status()
            return resp.json()

    async def list_lora_adapters(self) -> list[dict]:
        async with self._make_client(timeout=10.0) as client:
            resp = await client.get(f"{self.base_url}/lora-adapters")
            resp.raise_for_status()
            return resp.json()


class OpenAICompatBackend:
    """OpenAI-compatible `/v1/completions` backend (vLLM, SGLang, or merged GGUF servers)."""

    def __init__(
        self,
        serving: ServingConfig,
        *,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.serving = serving
        self.base_url = serving.base_url.rstrip("/")
        self.api_key = api_key
        self._transport = transport

    def _make_client(self, *, timeout: float) -> httpx.AsyncClient:
        if self._transport is not None:
            return httpx.AsyncClient(timeout=timeout, transport=self._transport)
        return httpx.AsyncClient(timeout=timeout)

    async def _sample_one(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        style: StyleProfile,
        index: int,
        seed: int,
        *,
        max_tokens_override: int | None = None,
    ) -> RawCandidate:
        s = style.sampling
        effective_max_tokens = (
            max_tokens_override if max_tokens_override is not None else s.max_tokens
        )
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": style.model_name or style.lora_path,
            "prompt": prompt,
            "max_tokens": effective_max_tokens,
            "temperature": s.temperature,
            "top_p": s.top_p,
            "seed": seed,
            "stop": list(STOP_SEQUENCES),
        }
        resp = await client.post(f"{self.base_url}/v1/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        raw = choices[0].get("text", "") if choices else ""
        return RawCandidate(
            index=index,
            seed=seed,
            raw_text=raw,
            cleaned_text=strip_completion_markers(raw),
        )

    async def generate_candidates(
        self,
        prompt: str,
        style: StyleProfile,
        *,
        n: int | None = None,
        base_seed: int = 42,
        max_tokens_override: int | None = None,
    ) -> list[RawCandidate]:
        count = n if n is not None else style.sampling.n
        async with self._make_client(timeout=self.serving.timeout_seconds) as client:
            tasks = [
                self._sample_one(
                    client,
                    prompt,
                    style,
                    idx,
                    base_seed + idx,
                    max_tokens_override=max_tokens_override,
                )
                for idx in range(count)
            ]
            return list(await asyncio.gather(*tasks))


class MockBackend:
    """Deterministic in-memory backend for unit tests and offline dry-runs."""

    def __init__(self, outputs: list[str]) -> None:
        self._outputs = outputs
        self.last_max_tokens_override: int | None = None
        self.calls: list[dict[str, object]] = []

    async def generate_candidates(
        self,
        prompt: str,
        style: StyleProfile,
        *,
        n: int | None = None,
        base_seed: int = 42,
        max_tokens_override: int | None = None,
    ) -> list[RawCandidate]:
        count = n if n is not None else style.sampling.n
        self.last_max_tokens_override = max_tokens_override
        self.calls.append(
            {
                "prompt": prompt,
                "style": style.display_name,
                "n": count,
                "base_seed": base_seed,
                "max_tokens_override": max_tokens_override,
            }
        )
        res: list[RawCandidate] = []
        for idx in range(count):
            raw = self._outputs[idx % len(self._outputs)]
            res.append(
                RawCandidate(
                    index=idx,
                    seed=base_seed + idx,
                    raw_text=raw,
                    cleaned_text=strip_completion_markers(raw),
                )
            )
        return res


def create_backend(serving: ServingConfig, *, api_key: str | None = None) -> InferenceBackend:
    if serving.backend == "llama_server":
        return LlamaServerBackend(serving)
    if serving.backend == "openai_compat":
        return OpenAICompatBackend(serving, api_key=api_key)
    if serving.backend == "hf_space":
        from asr.hf_space import HfSpaceBackend

        token = (api_key or "").strip() or (os.environ.get("HF_TOKEN") or "").strip() or None
        return HfSpaceBackend(serving, api_key=token)
    raise ValueError(f"Unsupported backend: {serving.backend}")


def parse_mix_spec(mix_spec: str, *, total_n: int = 4) -> list[tuple[str, int]]:
    """Parse a compact mixed-adapter specification into `(style_name, count)` pairs.

    Supported formats:
    - Explicit counts: `"prb_prx:2,prl:2"` -> `[("prb_prx", 2), ("prl", 2)]`
    - Count-free (even split of `total_n`, front-loaded remainder):
      `"prb_prx,prl"` with `total_n=4` -> `[("prb_prx", 2), ("prl", 2)]`
      `"prb_prx,prl"` with `total_n=5` -> `[("prb_prx", 3), ("prl", 2)]`
    """
    if not isinstance(mix_spec, str) or not mix_spec.strip():
        raise ValueError("Mix specification must be a non-empty string.")
    if isinstance(total_n, bool) or not isinstance(total_n, int) or total_n <= 0:
        raise ValueError(f"total_n must be a positive integer, got {total_n!r}.")

    raw_items = mix_spec.split(",")
    parsed_explicit: list[tuple[str, int]] = []
    parsed_implicit: list[str] = []

    for raw_item in raw_items:
        item = raw_item.strip()
        if not item:
            raise ValueError(f"Empty entry in mix specification: {mix_spec!r}")
        if ":" in item:
            parts = item.split(":")
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid mix entry {item!r} in {mix_spec!r}; expected 'style:count'."
                )
            style_name = parts[0].strip()
            count_str = parts[1].strip()
            if not style_name or any(ch.isspace() for ch in style_name):
                raise ValueError(f"Invalid style name in mix entry {item!r}.")
            if not re.fullmatch(r"\d+", count_str):
                raise ValueError(
                    f"Count for style '{style_name}' must be a positive integer, got {count_str!r}."
                )
            count = int(count_str)
            if count <= 0:
                raise ValueError(
                    f"Count for style '{style_name}' must be a positive integer, got {count}."
                )
            parsed_explicit.append((style_name, count))
        else:
            style_name = item
            if any(ch.isspace() for ch in style_name):
                raise ValueError(f"Invalid style name in mix entry {item!r}.")
            parsed_implicit.append(style_name)

    if parsed_explicit and parsed_implicit:
        raise ValueError(
            "Cannot mix counted ('style:count') and count-free ('style') entries "
            f"in mix specification: {mix_spec!r}"
        )

    if parsed_explicit:
        return parsed_explicit

    if total_n < len(parsed_implicit):
        raise ValueError(
            f"total_n ({total_n}) must be at least the number of styles ({len(parsed_implicit)}) "
            f"in count-free mix specification: {mix_spec!r}"
        )

    base, rem = divmod(total_n, len(parsed_implicit))
    return [
        (style_name, base + (1 if idx < rem else 0))
        for idx, style_name in enumerate(parsed_implicit)
    ]


async def generate_mixed_candidates(
    backend: InferenceBackend,
    prompt_by_style: dict[str, str] | str,
    config: AppConfig,
    mix_plan: list[tuple[str, int]],
    *,
    base_seed: int = 42,
    max_tokens_override: int | None = None,
) -> list[RawCandidate]:
    """Generate Best-of-N candidates concurrently across multiple style adapters.

    Each `(style_name, count)` slice in `mix_plan` runs concurrently against `backend`
    with non-overlapping seeds (`base_seed + offset`). Returned `RawCandidate` objects
    are re-indexed sequentially `0..total-1` and tagged with `adapter_label=style_name`.
    """
    if not mix_plan:
        raise ValueError("mix_plan must contain at least one (style_name, count) entry.")
    if not isinstance(prompt_by_style, (str, dict)):
        raise TypeError(
            f"prompt_by_style must be a str or dict[str, str], got {type(prompt_by_style).__name__}."
        )

    plan_entries: list[tuple[str, str, StyleProfile, int, int]] = []
    offset = 0
    for style_name, count in mix_plan:
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(
                f"Mix count for style '{style_name}' must be a positive integer, got {count!r}."
            )
        profile = config.get_style(style_name)
        if isinstance(prompt_by_style, dict):
            if style_name not in prompt_by_style:
                available = ", ".join(sorted(prompt_by_style.keys()))
                raise KeyError(
                    f"Missing prompt for style '{style_name}' in prompt_by_style. "
                    f"Available keys: {available}"
                )
            prompt = prompt_by_style[style_name]
        else:
            prompt = prompt_by_style
        plan_entries.append((style_name, prompt, profile, count, base_seed + offset))
        offset += count

    tasks = [
        call_generate_candidates(
            backend,
            prompt,
            profile,
            n=count,
            base_seed=slice_seed,
            max_tokens_override=max_tokens_override,
        )
        for _style_name, prompt, profile, count, slice_seed in plan_entries
    ]
    groups = await asyncio.gather(*tasks)

    merged: list[RawCandidate] = []
    next_index = 0
    for (style_name, _prompt, _profile, _count, _slice_seed), candidates in zip(
        plan_entries, groups, strict=True
    ):
        for cand in candidates:
            merged.append(
                RawCandidate(
                    index=next_index,
                    seed=cand.seed,
                    raw_text=cand.raw_text,
                    cleaned_text=cand.cleaned_text,
                    adapter_label=style_name,
                )
            )
            next_index += 1
    return merged


SERVE_PRESETS: dict[str, dict[str, int | None]] = {
    "default": {"ctx_size": None, "parallel": None, "n_gpu_layers": 99},
    "8gb": {"ctx_size": 2048, "parallel": 2, "n_gpu_layers": 36},
    "12gb": {"ctx_size": 4096, "parallel": 4, "n_gpu_layers": 99},
    "apple-16gb": {"ctx_size": 2048, "parallel": 2, "n_gpu_layers": 99},
    "cpu": {"ctx_size": 2048, "parallel": 1, "n_gpu_layers": 0},
}
SERVE_SHELLS: tuple[str, ...] = ("auto", "posix", "powershell")
_PS_SAFE_RE = re.compile(r"^[A-Za-z0-9_./:\\-]+$")


def _quote_powershell(token: str) -> str:
    """Quote a command token safely for PowerShell (double quotes, escaping `, \", $)."""
    if token and _PS_SAFE_RE.match(token):
        return token
    escaped = token.replace("`", "``").replace('"', '`"').replace("$", "`$")
    return f'"{escaped}"'


def _group_command_lines(cmd: list[str], quote_fn) -> list[str]:
    if not cmd:
        return []
    lines = [quote_fn(cmd[0])]
    i = 1
    while i < len(cmd):
        tok = cmd[i]
        if tok.startswith("-") and i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
            lines.append(f"{quote_fn(tok)} {quote_fn(cmd[i + 1])}")
            i += 2
        else:
            lines.append(quote_fn(tok))
            i += 1
    return lines


def build_llama_server_command(
    config: AppConfig,
    *,
    preset: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    n_gpu_layers: int | None = None,
    ctx_size: int | None = None,
    parallel: int | None = None,
    flash_attn: str | None = None,
    cache_type_k: str | None = None,
    cache_type_v: str | None = None,
    host: str | None = None,
    port: int | None = None,
    llama_server_bin: str | None = None,
    user_config: UserConfig | None = None,
) -> list[str]:
    """Build the best-practice `llama-server` command for shared base + multi-LoRA serving."""
    if preset is not None and preset not in SERVE_PRESETS:
        valid = ", ".join(SERVE_PRESETS.keys())
        raise ValueError(f"Unknown preset '{preset}'. Expected one of: {valid}")

    sp = user_config.serving_profile if user_config is not None else None
    if preset is not None:
        effective_preset = preset
    elif sp is not None and sp.preset in SERVE_PRESETS:
        effective_preset = sp.preset
    else:
        effective_preset = "default"

    use_profile_tuning = (
        sp is not None
        and effective_preset != "cpu"
        and (preset is None or preset == sp.preset or (preset == "default" and sp.preset is None))
    )

    spec = SERVE_PRESETS[effective_preset]
    srv = config.serving

    eff_bin = (
        (llama_server_bin or "").strip()
        or ((user_config.llama_server_path or "").strip() if user_config is not None else "")
        or "llama-server"
    )
    eff_model = (
        (model_path or "").strip()
        or (user_config.resolved_base_model_gguf() if user_config is not None else None)
        or srv.base_model_gguf
    )

    if device is not None:
        eff_device: str | None = device.strip() or None
    elif effective_preset == "cpu":
        eff_device = None
    elif sp is not None and sp.device:
        eff_device = sp.device.strip() or None
    else:
        eff_device = None

    if n_gpu_layers is not None:
        eff_ngl: int | None = n_gpu_layers
    elif use_profile_tuning and sp is not None and sp.n_gpu_layers is not None:
        eff_ngl = sp.n_gpu_layers
    else:
        eff_ngl = spec["n_gpu_layers"]

    if ctx_size is not None:
        eff_ctx = ctx_size
    elif use_profile_tuning and sp is not None and sp.ctx_size is not None:
        eff_ctx = sp.ctx_size
    elif spec["ctx_size"] is not None:
        eff_ctx = spec["ctx_size"]
    else:
        eff_ctx = srv.ctx_size

    if parallel is not None:
        eff_parallel = parallel
    elif use_profile_tuning and sp is not None and sp.parallel is not None:
        eff_parallel = sp.parallel
    elif spec["parallel"] is not None:
        eff_parallel = spec["parallel"]
    else:
        eff_parallel = srv.parallel_slots

    # Enforce per-slot context floor (>= 1024 tokens/slot) for GPU presets
    if effective_preset != "cpu" and eff_parallel > 0 and eff_ctx < eff_parallel * 1024:
        eff_ctx = eff_parallel * 1024

    eff_flash_attn = (
        flash_attn
        if flash_attn is not None
        else (sp.flash_attn if (sp is not None and sp.flash_attn) else "on")
    )
    eff_cache_k = (
        cache_type_k
        if cache_type_k is not None
        else (sp.cache_type_k if (sp is not None and sp.cache_type_k is not None) else "q8_0")
    )
    eff_cache_v = (
        cache_type_v
        if cache_type_v is not None
        else (sp.cache_type_v if (sp is not None and sp.cache_type_v is not None) else "q8_0")
    )

    ordered_styles = sorted(config.styles.items(), key=lambda kv: kv[1].lora_id)
    cmd = [
        eff_bin,
        "--model",
        eff_model,
    ]
    if eff_device:
        cmd.extend(["--device", eff_device])
    if eff_ngl is not None:
        cmd.extend(["--n-gpu-layers", str(eff_ngl)])
    cmd.extend(
        [
            "--ctx-size",
            str(eff_ctx),
            "--parallel",
            str(eff_parallel),
        ]
    )
    if eff_flash_attn:
        cmd.extend(["--flash-attn", eff_flash_attn])
    if eff_cache_k:
        cmd.extend(["--cache-type-k", eff_cache_k])
    if eff_cache_v:
        cmd.extend(["--cache-type-v", eff_cache_v])
    cmd.append("--lora-init-without-apply")

    # Collect unique physical LoRA adapter paths ordered by `lora_id`.
    # Single-adapter profiles establish canonical `(lora_id -> lora_path)` slots first
    # so composite `lora_adapters` profiles never duplicate a GGUF or shift adapter IDs.
    user_lora_overrides: dict[str, str | None] = {}
    if user_config is not None:
        user_lora_overrides = {
            "prl": user_config.resolved_prl_lora_path(),
            "prb_prx": user_config.resolved_prb_lora_path(),
        }

    lora_by_id: dict[int, str] = {}
    seen_paths: set[str] = set()
    for style_name, profile in ordered_styles:
        path = (user_lora_overrides.get(style_name) or profile.lora_path or "").strip()
        if not path or profile.lora_adapters:
            continue
        if path not in seen_paths and profile.lora_id not in lora_by_id:
            lora_by_id[profile.lora_id] = path
            seen_paths.add(path)
    for style_name, profile in ordered_styles:
        path = (user_lora_overrides.get(style_name) or profile.lora_path or "").strip()
        if not path or not profile.lora_adapters:
            continue
        if path not in seen_paths and profile.lora_id not in lora_by_id:
            lora_by_id[profile.lora_id] = path
            seen_paths.add(path)
    lora_paths = [path for _lid, path in sorted(lora_by_id.items())]
    if lora_paths:
        cmd.extend(["--lora", ",".join(lora_paths)])

    # Extract host & port cleanly from base_url (handles paths like http://127.0.0.1:8080/v1)
    url_host: str | None = None
    url_port: int | None = None
    raw_url = (srv.base_url or "").strip()
    if raw_url:
        parsed = urlparse(raw_url if "://" in raw_url else f"http://{raw_url}")
        url_host = parsed.hostname
        url_port = parsed.port

    eff_host = (
        (host.strip() if host else None)
        or (sp.host.strip() if (sp is not None and sp.host) else None)
        or url_host
    )
    eff_port = (
        port
        if port is not None
        else (sp.port if (sp is not None and sp.port is not None) else url_port)
    )
    if eff_host:
        cmd.extend(["--host", eff_host])
    if eff_port is not None:
        cmd.extend(["--port", str(eff_port)])
    return cmd


def format_llama_server_shell(
    config: AppConfig,
    *,
    preset: str | None = None,
    shell: str = "auto",
    model_path: str | None = None,
    device: str | None = None,
    n_gpu_layers: int | None = None,
    ctx_size: int | None = None,
    parallel: int | None = None,
    flash_attn: str | None = None,
    cache_type_k: str | None = None,
    cache_type_v: str | None = None,
    host: str | None = None,
    port: int | None = None,
    llama_server_bin: str | None = None,
    user_config: UserConfig | None = None,
) -> str:
    if shell not in SERVE_SHELLS:
        valid = ", ".join(SERVE_SHELLS)
        raise ValueError(f"Unknown shell '{shell}'. Expected one of: {valid}")

    resolved_shell = shell
    if resolved_shell == "auto":
        resolved_shell = "powershell" if platform.system().lower() == "windows" else "posix"

    cmd = build_llama_server_command(
        config,
        preset=preset,
        model_path=model_path,
        device=device,
        n_gpu_layers=n_gpu_layers,
        ctx_size=ctx_size,
        parallel=parallel,
        flash_attn=flash_attn,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        host=host,
        port=port,
        llama_server_bin=llama_server_bin,
        user_config=user_config,
    )
    if resolved_shell == "powershell":
        return " `\n  ".join(_group_command_lines(cmd, _quote_powershell))
    return " \\\n  ".join(_group_command_lines(cmd, shlex.quote))
