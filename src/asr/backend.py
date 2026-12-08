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
import os
import platform
import re
import shlex
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

import httpx

from asr.config import AppConfig, ServingConfig, StyleProfile
from asr.prompting import STOP_SEQUENCES, strip_completion_markers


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
    ) -> list[RawCandidate]: ...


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
    ) -> RawCandidate:
        s = style.sampling
        payload = {
            "prompt": prompt,
            "n_predict": s.max_tokens,
            "temperature": s.temperature,
            "top_p": s.top_p,
            "min_p": s.min_p,
            "repeat_penalty": s.repeat_penalty,
            "seed": seed,
            "stop": list(STOP_SEQUENCES),
            "cache_prompt": True,
            "lora": style.resolved_lora_payload(),
        }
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
    ) -> list[RawCandidate]:
        count = n if n is not None else style.sampling.n
        async with self._make_client(timeout=self.serving.timeout_seconds) as client:
            tasks = [
                self._sample_one(client, prompt, style, idx, base_seed + idx)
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

    def __init__(self, serving: ServingConfig, *, api_key: str | None = None) -> None:
        self.serving = serving
        self.base_url = serving.base_url.rstrip("/")
        self.api_key = api_key

    async def _sample_one(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        style: StyleProfile,
        index: int,
        seed: int,
    ) -> RawCandidate:
        s = style.sampling
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": style.model_name or style.lora_path,
            "prompt": prompt,
            "max_tokens": s.max_tokens,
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
    ) -> list[RawCandidate]:
        count = n if n is not None else style.sampling.n
        async with httpx.AsyncClient(timeout=self.serving.timeout_seconds) as client:
            tasks = [
                self._sample_one(client, prompt, style, idx, base_seed + idx)
                for idx in range(count)
            ]
            return list(await asyncio.gather(*tasks))


class MockBackend:
    """Deterministic in-memory backend for unit tests and offline dry-runs."""

    def __init__(self, outputs: list[str]) -> None:
        self._outputs = outputs

    async def generate_candidates(
        self,
        prompt: str,
        style: StyleProfile,
        *,
        n: int | None = None,
        base_seed: int = 42,
    ) -> list[RawCandidate]:
        count = n if n is not None else style.sampling.n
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
        backend.generate_candidates(prompt, profile, n=count, base_seed=slice_seed)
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
    "8gb": {"ctx_size": 2048, "parallel": 2, "n_gpu_layers": 99},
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
    preset: str = "default",
    model_path: str | None = None,
) -> list[str]:
    """Build the best-practice `llama-server` command for shared base + multi-LoRA serving."""
    if preset not in SERVE_PRESETS:
        valid = ", ".join(SERVE_PRESETS.keys())
        raise ValueError(f"Unknown preset '{preset}'. Expected one of: {valid}")

    spec = SERVE_PRESETS[preset]
    srv = config.serving
    ctx_size = spec["ctx_size"] if spec["ctx_size"] is not None else srv.ctx_size
    parallel = spec["parallel"] if spec["parallel"] is not None else srv.parallel_slots
    n_gpu_layers = spec["n_gpu_layers"]

    # Enforce per-slot context floor (>= 1024 tokens/slot) for GPU presets
    if preset != "cpu" and parallel > 0 and ctx_size < parallel * 1024:
        ctx_size = parallel * 1024

    ordered_styles = sorted(config.styles.items(), key=lambda kv: kv[1].lora_id)
    cmd = [
        "llama-server",
        "--model",
        model_path or srv.base_model_gguf,
    ]
    if n_gpu_layers is not None:
        cmd.extend(["--n-gpu-layers", str(n_gpu_layers)])
    cmd.extend(
        [
            "--ctx-size",
            str(ctx_size),
            "--parallel",
            str(parallel),
            "--flash-attn",
            "on",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "--lora-init-without-apply",
        ]
    )
    # Collect unique physical LoRA adapter paths ordered by `lora_id`.
    # Single-adapter profiles establish canonical `(lora_id -> lora_path)` slots first
    # so composite `lora_adapters` profiles never duplicate a GGUF or shift adapter IDs.
    lora_by_id: dict[int, str] = {}
    seen_paths: set[str] = set()
    for _style_name, profile in ordered_styles:
        path = (profile.lora_path or "").strip()
        if not path or profile.lora_adapters:
            continue
        if path not in seen_paths and profile.lora_id not in lora_by_id:
            lora_by_id[profile.lora_id] = path
            seen_paths.add(path)
    for _style_name, profile in ordered_styles:
        path = (profile.lora_path or "").strip()
        if not path or not profile.lora_adapters:
            continue
        if path not in seen_paths and profile.lora_id not in lora_by_id:
            lora_by_id[profile.lora_id] = path
            seen_paths.add(path)
    lora_paths = [path for _lid, path in sorted(lora_by_id.items())]
    if lora_paths:
        cmd.extend(["--lora", ",".join(lora_paths)])

    # Extract host & port cleanly from base_url (handles paths like http://127.0.0.1:8080/v1)
    raw_url = (srv.base_url or "").strip()
    if raw_url:
        parsed = urlparse(raw_url if "://" in raw_url else f"http://{raw_url}")
        if parsed.hostname:
            cmd.extend(["--host", parsed.hostname])
        if parsed.port is not None:
            cmd.extend(["--port", str(parsed.port)])
    return cmd


def format_llama_server_shell(
    config: AppConfig,
    *,
    preset: str = "default",
    shell: str = "auto",
    model_path: str | None = None,
) -> str:
    if shell not in SERVE_SHELLS:
        valid = ", ".join(SERVE_SHELLS)
        raise ValueError(f"Unknown shell '{shell}'. Expected one of: {valid}")

    resolved_shell = shell
    if resolved_shell == "auto":
        resolved_shell = "powershell" if platform.system().lower() == "windows" else "posix"

    cmd = build_llama_server_command(config, preset=preset, model_path=model_path)
    if resolved_shell == "powershell":
        return " `\n  ".join(_group_command_lines(cmd, _quote_powershell))
    return " \\\n  ".join(_group_command_lines(cmd, shlex.quote))
