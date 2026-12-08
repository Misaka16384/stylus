"""Deterministic workspace and serving-environment detection for Stylus (ASR).

Auto-detects whether the user is operating in:
- `draft_only`: Default raw paper-draft mode (no `physanchor.toml`; zero PhysAnchor dependency).
- `physanchor_static`: `physanchor.toml` found, but `physanchor` CLI is not installed on PATH.
- `physanchor_full`: Both `physanchor.toml` and `physanchor` CLI are available.

Also detects cross-platform OS/architecture (`platform_os`, `arch`), local `llama-server`
binary availability, a zero-dependency hardware/backend hint, and optionally probes the
configured local inference server (`/health` and `/lora-adapters`) without ever raising.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from asr.colab import detect_colab_cli
from asr.config import AppConfig, load_config, resolve_default_config_path
from asr.hf_space import DEFAULT_API_NAME, normalize_space_url
from asr.pdf_render import detect_pdf_renderer
from asr.rules import find_project_rules


@dataclass
class EnvReport:
    mode: str  # "draft_only" | "physanchor_static" | "physanchor_full"
    workspace_dir: str
    physanchor_toml: str | None
    physanchor_cli_installed: bool
    physanchor_cli_path: str | None
    physanchor_version: str | None
    server_url: str
    server_reachable: bool
    server_lora_adapters: list[dict[str, Any]] = field(default_factory=list)
    recommended_workflow: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    platform_os: str = ""
    arch: str = ""
    llama_server_path: str | None = None
    hardware_backend_hint: str = ""
    serving_backend: str = "llama_server"
    project_rules_path: str | None = None
    pdf_renderer: str | None = None
    colab_cli_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _find_physanchor_toml(start_dir: Path) -> Path | None:
    """Walk upward from `start_dir` to filesystem root looking for `physanchor.toml`."""
    cur = start_dir
    while True:
        candidate = cur / "physanchor.toml"
        if candidate.is_file():
            return candidate
        parent = cur.parent
        if parent == cur:
            return None
        cur = parent


def _detect_hardware_backend_hint(platform_os: str, arch: str) -> str:
    """Return a lightweight zero-dependency hardware/backend serving hint for the current host."""
    os_low = platform_os.lower()
    arch_low = arch.lower()

    if os_low == "darwin":
        if arch_low in ("arm64", "aarch64"):
            return (
                "macOS Apple Silicon -> Metal (unified memory; use IQ4_XS on 16 GB or "
                "Q4_K_M on 24 GB+ with `stylus serve-cmd --preset apple-16gb`)"
            )
        return "macOS x86_64 -> CPU/Metal (consider `stylus serve-cmd --preset cpu` or remote server)"

    if os_low == "windows":
        if shutil.which("nvidia-smi"):
            return (
                "Windows -> CUDA (NVIDIA GPU detected via nvidia-smi; use official llama.cpp CUDA "
                "release, or Vulkan/CPU fallback; pass `--shell powershell` to `stylus serve-cmd`)"
            )
        return (
            "Windows -> Vulkan / CUDA / CPU (use official llama.cpp Vulkan release for AMD/Intel GPUs, "
            "CUDA for NVIDIA, or CPU `-ngl 0`; pass `--shell powershell` to `stylus serve-cmd`)"
        )

    if os_low == "linux":
        if shutil.which("nvidia-smi") or Path("/dev/nvidia0").exists():
            return (
                "Linux -> CUDA (NVIDIA GPU detected; use llama.cpp CUDA build with "
                "`--preset 8gb` or `--preset 12gb` depending on VRAM)"
            )
        if Path("/dev/kfd").exists() or shutil.which("rocminfo") or shutil.which("vulkaninfo"):
            return (
                "Linux -> Vulkan / ROCm (AMD/Vulkan GPU environment detected; official llama.cpp "
                "Vulkan build works without ROCm setup; use `--preset 8gb` or `--preset 12gb`)"
            )
        return (
            "Linux -> CUDA / Vulkan / CPU (install llama.cpp CUDA or Vulkan build for GPU "
            "acceleration, or use `--preset cpu` / remote server)"
        )

    return f"{platform_os or 'Unknown OS'} ({arch or 'unknown arch'}) -> CUDA / Vulkan / CPU"


def _probe_physanchor_version(cli_path: str, timeout: float = 2.0) -> tuple[str | None, str | None]:
    """Try `physanchor --version` safely; return `(version_str, warning_note)`."""
    try:
        proc = subprocess.run(
            [cli_path, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"physanchor --version timed out after {timeout:.1f}s."
    except OSError as exc:
        return None, f"Failed to execute physanchor --version: {exc}"

    raw = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode == 0 and raw:
        first_line = next((line.strip() for line in raw.splitlines() if line.strip()), None)
        return first_line, None
    if raw:
        first_line = next((line.strip() for line in raw.splitlines() if line.strip()), None)
        return first_line, f"physanchor --version exited with code {proc.returncode}."
    return None, f"physanchor --version returned no output (exit code {proc.returncode})."


def _probe_server(server_url: str, timeout: float) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Probe `{server_url}/health` and `{server_url}/lora-adapters` without raising."""
    notes: list[str] = []
    adapters: list[dict[str, Any]] = []
    reachable = False

    try:
        with httpx.Client(timeout=timeout) as client:
            health_resp = client.get(f"{server_url}/health")
            if health_resp.status_code == 200:
                reachable = True
                try:
                    health_data = health_resp.json()
                    if isinstance(health_data, dict) and health_data.get("status"):
                        notes.append(
                            f"Inference server reachable at {server_url} (status: {health_data['status']})."
                        )
                    else:
                        notes.append(f"Inference server reachable at {server_url}.")
                except ValueError:
                    notes.append(f"Inference server reachable at {server_url}.")
            else:
                notes.append(
                    f"Inference server at {server_url}/health returned HTTP {health_resp.status_code}."
                )

            if reachable:
                try:
                    lora_resp = client.get(f"{server_url}/lora-adapters")
                    if lora_resp.status_code == 200:
                        payload = lora_resp.json()
                        if isinstance(payload, list):
                            adapters = [item for item in payload if isinstance(item, dict)]
                        elif isinstance(payload, dict) and isinstance(payload.get("data"), list):
                            adapters = [item for item in payload["data"] if isinstance(item, dict)]
                        notes.append(f"Detected {len(adapters)} LoRA adapter(s) on server.")
                    else:
                        notes.append(
                            f"Endpoint {server_url}/lora-adapters returned HTTP {lora_resp.status_code}."
                        )
                except (httpx.HTTPError, ValueError, OSError) as exc:
                    notes.append(f"Could not query {server_url}/lora-adapters: {exc}")
    except (httpx.HTTPError, OSError) as exc:
        notes.append(
            f"Local inference server not reachable at {server_url} ({exc.__class__.__name__}); "
            "run `stylus serve-cmd` to start llama-server before drafting."
        )

    return reachable, adapters, notes


def _probe_hf_space(server_url: str, timeout: float) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Probe a Gradio 5+ Hugging Face Space (`/gradio_api/info`, fallback `/config`) without raising."""
    notes: list[str] = []
    adapters: list[dict[str, Any]] = []
    reachable = False

    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            info_resp = client.get(f"{server_url}/gradio_api/info", headers=headers)
            if info_resp.status_code == 200:
                reachable = True
                try:
                    data = info_resp.json()
                except ValueError:
                    data = {}
                named = data.get("named_endpoints", {}) if isinstance(data, dict) else {}
                ep_key = f"/{DEFAULT_API_NAME}"
                if isinstance(named, dict) and (ep_key in named or DEFAULT_API_NAME in named):
                    notes.append(
                        f"Hugging Face Space reachable at {server_url} (endpoint `{ep_key}` ready)."
                    )
                else:
                    notes.append(f"Hugging Face Space reachable at {server_url} (/gradio_api/info OK).")
            elif info_resp.status_code == 404:
                cfg_resp = client.get(f"{server_url}/config", headers=headers)
                if cfg_resp.status_code == 200:
                    reachable = True
                    notes.append(f"Hugging Face Space reachable at {server_url} (/config OK).")
                elif cfg_resp.status_code in (401, 403):
                    notes.append(
                        f"Hugging Face Space at {server_url} returned HTTP {cfg_resp.status_code}; "
                        "set HF_TOKEN if this Space is private."
                    )
                else:
                    notes.append(
                        f"Hugging Face Space at {server_url} returned HTTP {cfg_resp.status_code} on /config."
                    )
            elif info_resp.status_code in (401, 403):
                notes.append(
                    f"Hugging Face Space at {server_url} returned HTTP {info_resp.status_code}; "
                    "set HF_TOKEN if this Space is private."
                )
            else:
                notes.append(
                    f"Hugging Face Space at {server_url}/gradio_api/info returned HTTP {info_resp.status_code} "
                    "(Space may be sleeping or building)."
                )
    except (httpx.HTTPError, OSError) as exc:
        notes.append(
            f"Hugging Face Space not reachable at {server_url} ({exc.__class__.__name__}); "
            "verify Space URL, wake the Space, or set HF_TOKEN for private Spaces."
        )

    return reachable, adapters, notes


def _build_recommended_workflow(mode: str, physanchor_toml: str | None) -> list[str]:
    if mode == "physanchor_full":
        toml_ref = physanchor_toml or "physanchor.toml"
        return [
            f"1. Compute authoritative dynamic grades: `physanchor frontier --manifest {toml_ref} --json > frontier.json`.",
            f"2. Export Paragraph Skeleton IR: `stylus from-physanchor {toml_ref} --eval-json frontier.json --nodes <IDS>` (or mask/distill an existing draft and run `stylus check-skeleton`).",
            "3. Draft Best-of-N candidates: `stylus draft --style prl|prb_prx --input <skeleton.txt>` (alias: `asr draft --style prl|prb_prx --input <skeleton.txt>`).",
            f"4. Audit fidelity and ledger alignment: `stylus audit --original <orig.tex> --candidate <cand.tex> --skeleton <skel.txt> --physanchor {toml_ref}` (alias: `asr audit`).",
        ]
    if mode == "physanchor_static":
        toml_ref = physanchor_toml or "physanchor.toml"
        return [
            f"1. Export Paragraph Skeleton IR statically: `stylus from-physanchor {toml_ref} --nodes <IDS>` (or mask/distill an existing draft with `stylus mask` -> `stylus check-skeleton`).",
            "2. Draft Best-of-N candidates: `stylus draft --style prl|prb_prx --input <skeleton.txt>` (alias: `asr draft --style prl|prb_prx --input <skeleton.txt>`).",
            f"3. Audit candidate against source: `stylus audit --original <orig.tex> --candidate <cand.tex> --skeleton <skel.txt> --physanchor {toml_ref}` (alias: `asr audit`; dynamic physanchor lint will be skipped gracefully until `physanchor` CLI is installed).",
        ]
    return [
        "1. Mask original draft to lock LaTeX/citations/numbers: `stylus mask <orig.tex>`.",
        "2. Distill into a Paragraph Skeleton IR (`[ROLE]`, `[POINTS]`, `[CONDITIONS]`, `[CAVEATS]`) preserving all entities, polarity, and caveats.",
        "3. Gate Step-1 fidelity: `stylus check-skeleton --original <orig.tex> --skeleton <skel.txt>`.",
        "4. Draft Best-of-N candidates in target journal style: `stylus draft --style prl|prb_prx --input <skel.txt>` (alias: `asr draft --style prl|prb_prx --input <skel.txt>`).",
        "5. Audit final candidate vs original draft: `stylus audit --original <orig.tex> --candidate <cand.tex> --skeleton <skel.txt>` (alias: `asr audit`) and verify every checklist claim is ENTAILED.",
    ]


def detect_environment(
    workspace_dir: Path | str = ".",
    *,
    config_path: Path | str | None = None,
    check_server: bool = True,
    server_timeout: float = 2.0,
) -> EnvReport:
    """Detect workspace PhysAnchor availability, host platform/backend, and inference server status."""
    ws_path = Path(workspace_dir).resolve()
    search_start = ws_path.parent if ws_path.is_file() else ws_path

    platform_os = platform.system()
    arch = platform.machine()
    llama_server_path = shutil.which("llama-server")
    hardware_backend_hint = _detect_hardware_backend_hint(platform_os, arch)

    found_toml = _find_physanchor_toml(search_start)
    toml_str = str(found_toml) if found_toml is not None else None

    found_rules = find_project_rules(search_start)
    rules_str = str(found_rules) if found_rules is not None else None

    pdf_renderer_name, _pdf_renderer_target = detect_pdf_renderer()

    cli_path = shutil.which("physanchor")
    cli_installed = cli_path is not None
    cli_version: str | None = None
    notes: list[str] = []

    if cli_installed and cli_path is not None:
        cli_version, version_note = _probe_physanchor_version(cli_path, timeout=2.0)
        if version_note:
            notes.append(version_note)

    if toml_str is not None and cli_installed:
        mode = "physanchor_full"
        ver_label = cli_version or "version unavailable"
        notes.insert(
            0,
            f"Detected PhysAnchor manifest at {toml_str} and `physanchor` CLI ({ver_label}); "
            "full dynamic frontier and lint integration enabled.",
        )
    elif toml_str is not None:
        mode = "physanchor_static"
        notes.insert(
            0,
            f"Detected PhysAnchor manifest at {toml_str}, but `physanchor` CLI is not installed on PATH; "
            "static manifest export works and dynamic lint is gracefully skipped.",
        )
    else:
        mode = "draft_only"
        notes.insert(
            0,
            "No physanchor.toml found; running in default paper-draft mode (PhysAnchor is strictly optional).",
        )

    if rules_str is not None:
        notes.append(f"Detected project rulebook `.asr-rules.yaml` at {rules_str}.")
    if pdf_renderer_name is not None:
        notes.append(f"Detected PDF renderer backend `{pdf_renderer_name}` for `stylus render-pages`.")
    else:
        notes.append(
            "No PDF renderer (`pdftoppm`, `mutool`, `pypdfium2`, `fitz`) detected; "
            "install Poppler or `pypdfium2` to enable `stylus render-pages` visual typesetting review."
        )

    if config_path is not None:
        cfg = load_config(config_path)
    else:
        default_cfg_path = resolve_default_config_path()
        if default_cfg_path.is_file():
            cfg = load_config(default_cfg_path)
        else:
            cfg = AppConfig()

    colab_cli_path = detect_colab_cli()
    backend_type = cfg.serving.backend
    notes.append(f"Host: {platform_os} ({arch}); backend hint: {hardware_backend_hint}.")
    if backend_type == "hf_space":
        notes.append(
            "Configured serving backend: hf_space (remote Hugging Face Space; local llama-server is optional)."
        )
    elif llama_server_path:
        notes.append(f"Found `llama-server` on PATH at {llama_server_path}.")
    elif colab_cli_path:
        notes.append(
            f"`llama-server` not found locally, but `colab` CLI detected at {colab_cli_path} — "
            "Gemini/Colab subscribers can run `stylus colab-serve start --gpu T4` (or `--gpu L4`) + `stylus colab-serve tunnel`."
        )
    else:
        notes.append(
            "`llama-server` not found on PATH (install llama.cpp, use `stylus colab-serve` with a Gemini/Colab subscription, "
            "or use `--backend hf_space`)."
        )
    if colab_cli_path and llama_server_path:
        notes.append(f"Detected `colab` CLI at {colab_cli_path} (on-demand Colab GPU serving via `stylus colab-serve`).")

    if backend_type == "hf_space":
        try:
            server_url = normalize_space_url(cfg.serving.base_url)
        except ValueError:
            server_url = cfg.serving.base_url.rstrip("/")
    else:
        server_url = cfg.serving.base_url.rstrip("/")

    server_reachable = False
    server_lora_adapters: list[dict[str, Any]] = []

    if check_server:
        if backend_type == "hf_space":
            server_reachable, server_lora_adapters, probe_notes = _probe_hf_space(
                server_url, timeout=server_timeout
            )
        else:
            server_reachable, server_lora_adapters, probe_notes = _probe_server(
                server_url, timeout=server_timeout
            )
        notes.extend(probe_notes)
    else:
        notes.append("Skipped inference server health check (check_server=False).")

    return EnvReport(
        mode=mode,
        workspace_dir=str(ws_path),
        physanchor_toml=toml_str,
        physanchor_cli_installed=cli_installed,
        physanchor_cli_path=cli_path,
        physanchor_version=cli_version,
        server_url=server_url,
        server_reachable=server_reachable,
        server_lora_adapters=server_lora_adapters,
        recommended_workflow=_build_recommended_workflow(mode, toml_str),
        notes=notes,
        platform_os=platform_os,
        arch=arch,
        llama_server_path=llama_server_path,
        hardware_backend_hint=hardware_backend_hint,
        serving_backend=backend_type,
        project_rules_path=rules_str,
        pdf_renderer=pdf_renderer_name,
        colab_cli_path=colab_cli_path,
    )
