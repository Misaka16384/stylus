"""Active local GPU device enumeration, `llama-bench` micro-calibration, and `llama.cpp` release fetcher.

Eliminates two major real-world Windows/multi-GPU failure modes:
1. Dual-GPU Vulkan laptops (e.g. AMD Radeon RX 7600M XT + Intel Arc iGPU) where
   `llama-server` without `--device` spills across UMA shared memory and drops throughput 7.6x.
2. 8 GB Windows WDDM swap cliffs where `--n-gpu-layers 99` exceeds the WDDM physical VRAM
   eviction threshold (~42+ layers on Gemma-4-12B IQ4_XS + 2x125 MiB LoRAs + 2-slot q8_0 KV),
   collapsing prefill/generation speed compared to the empirically verified `ngl=38` sweet spot.
3. GitHub `ggml-org/llama.cpp/releases/latest` pointing to empty tag `v1.1.1` instead of the
   rolling `bXXXX` binary releases (queries `/releases?per_page=10` instead).
"""

from __future__ import annotations

import json
import platform
import re
import shutil
import socket
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from asr import __version__
from asr.backend import SERVE_PRESETS
from asr.user_config import CalibratedServingProfile

LLAMA_CPP_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"

_DEFAULT_IQ4_XS_MIB = 6328.0  # ~6.18 GiB (gemma-4-12B-IQ4_XS.gguf)
_GEMMA4_12B_CPU_EMBD_MIB = 788.0  # CPU-mapped token_embd/output tensors
_MIN_REAL_GGUF_BYTES = 256 * 1024 * 1024  # 256 MiB threshold to distinguish real GGUFs from test stubs
_WINDOWS_8GB_EXTRA_RESERVE_MIB = 700.0  # 2x125 MiB f16 LoRA buffers + 2-slot q8_0 KV + desktop VRAM jitter
_WINDOWS_8GB_MAX_SAFE_NGL = 36
_WINDOWS_8GB_BENCH_EXTRA_DROP = 3
_SERVER_PROBE_MIN_PP_TPS = 35.0
_SERVER_PROBE_STEP = 2
_SERVER_PROBE_MAX_RETRIES = 3
_SERVER_PROBE_PROMPT = (
    "### STYLE: prl\n"
    "### SKELETON\n"
    "[ROLE] result\n"
    "[POINTS]\n"
    "- [rigor: derivation] Analyze the effective lattice Hamiltonian <MATH_1> on periodic chains of length <MATH_2> "
    "under local interactions and uniform coupling <MATH_3>.\n"
    "- [rigor: numerical] Finite-size scaling indicates a nonzero spectral gap <MATH_4> consistent with "
    "perturbation theory <CITE_1> and Eq.~<REF_1>.\n"
    "[CONDITIONS]\n"
    "- Valid for sufficiently large system sizes <MATH_2> in the weak-coupling regime.\n"
    "[CAVEATS]\n"
    "- Finite-size numerical evidence only; higher-order corrections are deferred to future work.\n"
    "### PARAGRAPH\n"
)

_VULKAN_INIT_RE = re.compile(
    r"ggml_vulkan:\s*(?P<idx>\d+)\s*=\s*(?P<rest>.+)$",
    re.IGNORECASE,
)
_DEVICE_LINE_RE = re.compile(
    r"^\s*(?P<dev_id>(?:Vulkan|CUDA|ROCm|HIP|MTL|Metal|SYCL|OpenCL|Kompute|CPU|BLAS)\d*)\s*:\s*"
    r"(?P<name>.+?)\s*"
    r"\(\s*(?P<total>\d+)\s*MiB(?:\s*,\s*(?P<free>\d+)\s*MiB\s+free)?\s*\)"
    r"(?:\s*\[(?P<meta>[^\]]+)\])?\s*$",
    re.IGNORECASE,
)
_ROLLING_TAG_RE = re.compile(r"^b\d+$", re.IGNORECASE)
_DISCRETE_INTEL_ARC_RE = re.compile(r"\barc(?:\(tm\)|™)?\s+(?:[ab]\d{3}|pro)\b", re.IGNORECASE)
_INTEGRATED_AMD_APU_RE = re.compile(
    r"\b(?:radeon(?:\(tm\)|™)?\s+graphics|radeon(?:\(tm\)|™)?\s+(?:[678]\d0m|vega\s*\d+|vega\s+graphics))\b",
    re.IGNORECASE,
)
_DISCRETE_AMD_RE = re.compile(
    r"\b(?:rx\s*\d+|radeon\s+pro|instinct|firepro|wx\s*\d+|r9\s|r7\s)\b",
    re.IGNORECASE,
)
_SOFTWARE_DEVICE_TOKENS: tuple[str, ...] = (
    "llvmpipe",
    "lavapipe",
    "swiftshader",
    "microsoft basic render",
    "virtual display",
    "software rasterizer",
)


@dataclass
class LlamaDevice:
    """Single compute device reported by `llama-server --list-devices`."""

    device_id: str
    backend: str
    name: str
    total_vram_mib: int
    free_vram_mib: int
    uma: bool | None = None
    rebar: bool | None = None
    vendor: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchPoint:
    """Single `llama-bench` throughput sample at a specific `n_gpu_layers`."""

    n_gpu_layers: int
    pp_tps: float
    tg_tps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ServerProbePoint:
    """Single real `llama-server` dual-LoRA probe sample at a specific `n_gpu_layers`."""

    n_gpu_layers: int
    pp_tps: float
    tg_tps: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationResult:
    """Outcome of local device selection and WDDM-safe `n_gpu_layers` calibration."""

    method: str  # "llama_server_probe" | "llama_bench" | "vram_heuristic" | "preset_fallback"
    devices: list[LlamaDevice] = field(default_factory=list)
    selected_device: LlamaDevice | None = None
    recommended_device_id: str | None = None
    recommended_preset: str = "default"
    estimated_ngl: int | None = None
    calibrated_ngl: int | None = None
    ctx_size: int = 4096
    parallel: int = 4
    flash_attn: str = "on"
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    bench_points: list[BenchPoint] = field(default_factory=list)
    server_probe_points: list[ServerProbePoint] = field(default_factory=list)
    cliff_detected_at: int | None = None
    notes: list[str] = field(default_factory=list)

    def to_serving_profile(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> CalibratedServingProfile:
        return CalibratedServingProfile(
            preset=self.recommended_preset,
            device=self.recommended_device_id,
            n_gpu_layers=self.calibrated_ngl,
            ctx_size=self.ctx_size,
            parallel=self.parallel,
            flash_attn=self.flash_attn,
            cache_type_k=self.cache_type_k,
            cache_type_v=self.cache_type_v,
            host=host,
            port=port,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "devices": [d.to_dict() for d in self.devices],
            "selected_device": self.selected_device.to_dict() if self.selected_device else None,
            "recommended_device_id": self.recommended_device_id,
            "recommended_preset": self.recommended_preset,
            "estimated_ngl": self.estimated_ngl,
            "calibrated_ngl": self.calibrated_ngl,
            "ctx_size": self.ctx_size,
            "parallel": self.parallel,
            "flash_attn": self.flash_attn,
            "cache_type_k": self.cache_type_k,
            "cache_type_v": self.cache_type_v,
            "bench_points": [bp.to_dict() for bp in self.bench_points],
            "server_probe_points": [sp.to_dict() for sp in self.server_probe_points],
            "cliff_detected_at": self.cliff_detected_at,
            "notes": list(self.notes),
        }


def _infer_vendor(name: str) -> str | None:
    low = name.lower()
    if any(tok in low for tok in ("nvidia", "geforce", "quadro", "tesla", "rtx", "gtx")):
        return "nvidia"
    if any(tok in low for tok in ("amd", "radeon", "firepro", "instinct")):
        return "amd"
    if any(tok in low for tok in ("intel", "arc", "iris", "uhd")):
        return "intel"
    if "apple" in low:
        return "apple"
    return None


def _normalize_backend(dev_id: str) -> str:
    low = dev_id.lower()
    if low.startswith("vulkan"):
        return "vulkan"
    if low.startswith("cuda"):
        return "cuda"
    if low.startswith(("rocm", "hip")):
        return "rocm"
    if low.startswith(("mtl", "metal")):
        return "metal"
    if low.startswith("sycl"):
        return "sycl"
    if low.startswith("opencl"):
        return "opencl"
    if low.startswith("cpu"):
        return "cpu"
    if low.startswith("blas"):
        return "blas"
    return re.sub(r"\d+$", "", low) or low


def _parse_bool_flag(meta: str, key: str) -> bool | None:
    m = re.search(rf"\b{re.escape(key)}\s*[:=]\s*([01]|true|false)\b", meta, re.IGNORECASE)
    if not m:
        return None
    return m.group(1).lower() in ("1", "true")


def parse_llama_list_devices(output: str) -> list[LlamaDevice]:
    """Parse `llama-server --list-devices` stdout/stderr into structured `LlamaDevice` records."""
    if not output or not output.strip():
        return []

    vk_uma_by_idx: dict[int, bool] = {}
    vk_rebar_by_idx: dict[int, bool] = {}
    for raw_line in output.splitlines():
        vk_match = _VULKAN_INIT_RE.search(raw_line)
        if vk_match:
            idx = int(vk_match.group("idx"))
            rest = vk_match.group("rest")
            uma_val = _parse_bool_flag(rest, "uma")
            rebar_val = _parse_bool_flag(rest, "rebar")
            if uma_val is not None:
                vk_uma_by_idx[idx] = uma_val
            if rebar_val is not None:
                vk_rebar_by_idx[idx] = rebar_val

    devices: list[LlamaDevice] = []
    seen_ids: set[str] = set()
    for raw_line in output.splitlines():
        match = _DEVICE_LINE_RE.match(raw_line)
        if not match:
            continue
        dev_id = match.group("dev_id").strip()
        if dev_id in seen_ids:
            continue
        seen_ids.add(dev_id)

        name = match.group("name").strip()
        total_mib = int(match.group("total"))
        free_raw = match.group("free")
        free_mib = int(free_raw) if free_raw is not None else total_mib
        meta = match.group("meta") or ""

        uma = _parse_bool_flag(meta, "uma") if meta else None
        rebar = _parse_bool_flag(meta, "rebar") if meta else None

        backend = _normalize_backend(dev_id)
        if backend == "vulkan":
            idx_match = re.search(r"(\d+)$", dev_id)
            if idx_match:
                vk_idx = int(idx_match.group(1))
                if uma is None and vk_idx in vk_uma_by_idx:
                    uma = vk_uma_by_idx[vk_idx]
                if rebar is None and vk_idx in vk_rebar_by_idx:
                    rebar = vk_rebar_by_idx[vk_idx]

        devices.append(
            LlamaDevice(
                device_id=dev_id,
                backend=backend,
                name=name,
                total_vram_mib=total_mib,
                free_vram_mib=free_mib,
                uma=uma,
                rebar=rebar,
                vendor=_infer_vendor(name),
            )
        )
    return devices


def _resolve_binary(binary: str | None) -> str | None:
    if not binary or not binary.strip():
        return None
    raw = binary.strip()
    cand = Path(raw).expanduser()
    if cand.is_file():
        return str(cand)
    return shutil.which(raw)


def list_llama_devices(
    llama_server_bin: str = "llama-server",
    *,
    timeout: float = 3.0,
) -> list[LlamaDevice]:
    """Run `llama-server --list-devices` safely and return parsed `LlamaDevice` entries."""
    resolved = _resolve_binary(llama_server_bin)
    if not resolved:
        return []
    try:
        proc = subprocess.run(
            [resolved, "--list-devices"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return []

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    return parse_llama_list_devices(combined)


def _is_software_or_cpu_device(dev: LlamaDevice) -> bool:
    if dev.backend in ("cpu", "blas"):
        return True
    low = dev.name.lower()
    if any(tok in low for tok in _SOFTWARE_DEVICE_TOKENS):
        return True
    return False


def _is_integrated_or_uma_device(dev: LlamaDevice) -> bool:
    if dev.uma is True:
        return True
    if dev.uma is False:
        return False
    if dev.backend == "metal":
        return True

    low = dev.name.lower()
    if "intel" in low:
        if _DISCRETE_INTEL_ARC_RE.search(dev.name):
            return False
        if any(tok in low for tok in ("uhd", "iris", "hd graphics", "integrated")):
            return True
        if "arc" in low and "graphics" in low:
            # Meteor Lake / Arrow Lake / Lunar Lake integrated GPUs identify as "Intel(R) Arc(TM) Graphics"
            return True

    if any(tok in low for tok in ("amd", "radeon")):
        if _DISCRETE_AMD_RE.search(dev.name):
            return False
        if _INTEGRATED_AMD_APU_RE.search(dev.name):
            return True

    return False


def select_best_discrete_device(devices: Sequence[LlamaDevice]) -> LlamaDevice | None:
    """Pick the best discrete GPU device (highest free/total VRAM), excluding CPU/software/UMA iGPUs.

    On dual-GPU laptops (e.g., `Vulkan0: AMD Radeon RX 7600M XT` + `Vulkan1: Intel(R) Arc(TM) Graphics`),
    deterministically selects the discrete GPU (`Vulkan0`) even when the iGPU advertises larger
    shared system memory. Falls back to Apple Silicon Metal when no discrete GPU is present.
    """
    hardware = [d for d in devices if not _is_software_or_cpu_device(d)]
    if not hardware:
        return None

    discrete = [d for d in hardware if not _is_integrated_or_uma_device(d)]
    if discrete:
        return max(discrete, key=lambda d: (d.free_vram_mib, d.total_vram_mib))

    metal = [d for d in hardware if d.backend == "metal"]
    if metal:
        return max(metal, key=lambda d: (d.free_vram_mib, d.total_vram_mib))

    return None


def _is_windows_8gb_tier(
    *,
    is_windows: bool,
    total_vram_mib: int | None = None,
    free_vram_mib: int | None = None,
    preset: str | None = None,
) -> bool:
    """Return True for Windows 8 GB VRAM GPUs requiring dual-LoRA + 2-slot KV WDDM reserve."""
    if not is_windows:
        return False
    if preset == "8gb":
        return True
    if total_vram_mib is not None:
        return total_vram_mib <= 9000
    if preset is None and free_vram_mib is not None:
        return free_vram_mib <= 8500
    return False


def estimate_safe_ngl(
    base_gguf_path: Path | None,
    free_vram_mib: int,
    *,
    total_layers: int = 49,
    is_windows: bool | None = None,
    lora_mib: int = 260,
    kv_compute_mib: int = 500,
    total_vram_mib: int | None = None,
    preset: str | None = None,
    extra_reserve_mib: float | None = None,
) -> int:
    """Estimate a safe `--n-gpu-layers` avoiding Windows WDDM shared-RAM eviction cliffs.

    Accounts for base GGUF layer size (minus ~788 MiB CPU-mapped embeddings for Gemma-4-12B),
    2x125 MiB LoRA adapters, KV + compute buffers, OS/driver headroom (~1,100 MiB and
    85% WDDM eviction budget on Windows vs ~600 MiB and 95% budget on Linux/macOS), plus
    an extra 700 MiB reserve (and <=36 layer cap) on Windows 8 GB GPUs to cover dual-LoRA
    runtime buffers, 2-slot `q8_0` KV cache, and desktop VRAM jitter.
    Returns `99` when all layers comfortably fit, otherwise clamps cleanly to `[16, 99]`.
    """
    win = (platform.system().lower() == "windows") if is_windows is None else bool(is_windows)
    win_8gb = _is_windows_8gb_tier(
        is_windows=win,
        total_vram_mib=total_vram_mib,
        free_vram_mib=free_vram_mib,
        preset=preset,
    )

    file_mib = _DEFAULT_IQ4_XS_MIB
    if base_gguf_path is not None:
        try:
            p = Path(base_gguf_path).expanduser()
            if p.is_file():
                size_bytes = p.stat().st_size
                if size_bytes >= _MIN_REAL_GGUF_BYTES:
                    file_mib = size_bytes / (1024.0 * 1024.0)
        except OSError:
            pass

    offloadable_mib = max(file_mib - _GEMMA4_12B_CPU_EMBD_MIB, file_mib * 0.80)
    per_layer_mib = offloadable_mib / max(total_layers, 1)

    os_overhead_mib = 1100.0 if win else 600.0
    usable_ratio = 0.85 if win else 0.95
    win_extra_mib = (
        float(extra_reserve_mib)
        if extra_reserve_mib is not None
        else (_WINDOWS_8GB_EXTRA_RESERVE_MIB if win_8gb else 0.0)
    )
    effective_free_mib = max(0.0, float(free_vram_mib) - win_extra_mib)
    usable_for_layers = (effective_free_mib * usable_ratio) - (
        lora_mib + kv_compute_mib + os_overhead_mib
    )

    if usable_for_layers >= offloadable_mib:
        return 99

    estimated = int(usable_for_layers / per_layer_mib) if per_layer_mib > 0 else 16
    upper = min(max(total_layers - 1, 16), 99)
    if win_8gb:
        upper = min(upper, _WINDOWS_8GB_MAX_SAFE_NGL)
    return max(16, min(upper, estimated))


def _coerce_bench_points(points: Sequence[BenchPoint | dict[str, Any]]) -> list[BenchPoint]:
    parsed: list[BenchPoint] = []
    for item in points:
        if isinstance(item, BenchPoint):
            parsed.append(item)
        elif isinstance(item, dict):
            raw_ngl = item.get("n_gpu_layers", item.get("ngl"))
            if raw_ngl is None:
                continue
            try:
                ngl = int(raw_ngl)
                pp = float(item.get("pp_tps", item.get("pp", 0.0)) or 0.0)
                tg = float(item.get("tg_tps", item.get("tg", 0.0)) or 0.0)
            except (TypeError, ValueError):
                continue
            parsed.append(BenchPoint(n_gpu_layers=ngl, pp_tps=pp, tg_tps=tg))
    parsed.sort(key=lambda bp: bp.n_gpu_layers)
    return parsed


def _analyze_bench_points(
    points: Sequence[BenchPoint | dict[str, Any]],
    *,
    lora_layer_headroom: int = 3,
    total_layers: int = 49,
) -> tuple[int | None, int | None]:
    """Return `(calibrated_ngl, cliff_detected_at)` from ordered `llama-bench` points."""
    ordered = [bp for bp in _coerce_bench_points(points) if bp.pp_tps > 0 or bp.tg_tps > 0]
    if not ordered:
        return None, None

    pre_cliff: list[BenchPoint] = [ordered[0]]
    peak_pp = ordered[0].pp_tps
    peak_tg = ordered[0].tg_tps
    cliff_at: int | None = None

    for pt in ordered[1:]:
        pp_drop = (
            peak_pp > 0
            and (pt.pp_tps <= 0 or ((peak_pp - pt.pp_tps) / peak_pp) > 0.35)
        )
        tg_drop = (
            peak_tg > 0
            and (pt.tg_tps <= 0 or ((peak_tg - pt.tg_tps) / peak_tg) > 0.25)
        )
        if pp_drop or tg_drop:
            cliff_at = pt.n_gpu_layers
            break
        pre_cliff.append(pt)
        peak_pp = max(peak_pp, pt.pp_tps)
        peak_tg = max(peak_tg, pt.tg_tps)

    best_point = max(pre_cliff, key=lambda bp: (bp.n_gpu_layers, bp.tg_tps))
    best_ngl = best_point.n_gpu_layers
    if best_ngl >= total_layers:
        return 99, cliff_at
    calibrated = max(16, best_ngl - max(0, lora_layer_headroom))
    return calibrated, cliff_at


def _select_calibrated_ngl_from_bench(
    points: Sequence[BenchPoint | dict[str, Any]],
    *,
    lora_layer_headroom: int = 3,
    total_layers: int = 49,
) -> int | None:
    """Select the highest pre-cliff `n_gpu_layers` minus LoRA/KV safety headroom.

    Detects WDDM/VRAM swap cliffs when prompt processing (`pp_tps`) drops > 35% or
    token generation (`tg_tps`) drops > 25% as `n_gpu_layers` increases, and subtracts
    `lora_layer_headroom` (default 3 layers when `best_ngl < 49`) so 2x125 MiB Comet
    LoRAs + 2-slot q8_0 KV cache never push over the cliff.
    """
    calibrated, _cliff_at = _analyze_bench_points(
        points,
        lora_layer_headroom=lora_layer_headroom,
        total_layers=total_layers,
    )
    return calibrated


def _find_llama_bench_bin(
    llama_server_bin: str | None,
    llama_bench_bin: str | None = None,
) -> str | None:
    if llama_bench_bin:
        return _resolve_binary(llama_bench_bin)
    resolved_server = _resolve_binary(llama_server_bin)
    if resolved_server:
        srv_path = Path(resolved_server)
        bench_name = "llama-bench.exe" if srv_path.suffix.lower() == ".exe" else "llama-bench"
        sibling = srv_path.parent / bench_name
        if sibling.is_file():
            return str(sibling)
    return shutil.which("llama-bench")


def _parse_llama_bench_json(stdout: str, *, expected_ngl: int) -> BenchPoint | None:
    if not stdout or not stdout.strip():
        return None
    start = stdout.find("[")
    end = stdout.rfind("]")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        entries = json.loads(stdout[start : end + 1])
    except ValueError:
        return None
    if not isinstance(entries, list):
        return None

    pp_tps = 0.0
    tg_tps = 0.0
    ngl_seen = expected_ngl
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            avg_ts = float(entry.get("avg_ts", 0.0) or 0.0)
            n_prompt = int(entry.get("n_prompt", 0) or 0)
            n_gen = int(entry.get("n_gen", 0) or 0)
            if "n_gpu_layers" in entry and entry["n_gpu_layers"] is not None:
                ngl_seen = int(entry["n_gpu_layers"])
        except (TypeError, ValueError):
            continue
        if n_prompt > 0 and n_gen == 0 and avg_ts > 0:
            pp_tps = avg_ts
        elif n_gen > 0 and n_prompt == 0 and avg_ts > 0:
            tg_tps = avg_ts

    if pp_tps <= 0 and tg_tps <= 0:
        return None
    return BenchPoint(n_gpu_layers=ngl_seen, pp_tps=round(pp_tps, 2), tg_tps=round(tg_tps, 2))


def _preset_for_device(device: LlamaDevice) -> tuple[str, int, int]:
    total_gb = device.total_vram_mib / 1024.0
    if device.backend == "metal":
        if total_gb >= 22.0:
            return "default", 4096, 4
        return "apple-16gb", 2048, 2
    if total_gb >= 11.0:
        return "12gb", 4096, 4
    return "8gb", 2048, 2


def _pick_free_local_port() -> int:
    """Bind an ephemeral loopback port and return it for a short-lived local probe server."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _terminate_process_safely(proc: subprocess.Popen[Any] | None) -> None:
    """Terminate and reap a child process without ever raising."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
    except OSError:
        pass


def _resolve_probe_lora_paths(
    base_gguf_path: Path | None,
    lora_paths: Sequence[Path | str] | None = None,
) -> list[Path]:
    """Resolve existing LoRA GGUF paths for the live dual-LoRA `llama-server` probe."""
    if lora_paths is not None:
        resolved: list[Path] = []
        for raw in lora_paths:
            if not raw or not str(raw).strip():
                continue
            cand = Path(raw).expanduser()
            if cand.is_file():
                resolved.append(cand)
        return resolved

    if base_gguf_path is None:
        return []
    base_dir = Path(base_gguf_path).expanduser().parent
    prl = base_dir / "loras" / "comet-4.1-prelude-f16.gguf"
    prb = base_dir / "loras" / "comet-4.1-fugue-f16.gguf"
    if prl.is_file() and prb.is_file():
        return [prl, prb]
    # Graceful fallback for existing Comet 4.0 local checkpoints
    legacy_prl = base_dir / "loras" / "comet-4.0-L-12B-f16.gguf"
    legacy_prb = base_dir / "loras" / "comet-4.0-B-12B-f16.gguf"
    if legacy_prl.is_file() and legacy_prb.is_file():
        return [legacy_prl, legacy_prb]
    return []


def _extract_completion_timings(data: dict[str, Any]) -> tuple[float, float]:
    """Extract `(prompt_per_second, predicted_per_second)` from a `llama-server /completion` JSON payload."""
    timings = data.get("timings")
    if not isinstance(timings, dict):
        return 0.0, 0.0
    try:
        pp_tps = float(timings.get("prompt_per_second") or 0.0)
    except (TypeError, ValueError):
        pp_tps = 0.0
    if pp_tps <= 0.0:
        try:
            prompt_n = float(timings.get("prompt_n") or 0.0)
            prompt_ms = float(timings.get("prompt_ms") or 0.0)
            if prompt_n > 0.0 and prompt_ms > 0.0:
                pp_tps = prompt_n / (prompt_ms / 1000.0)
        except (TypeError, ValueError):
            pp_tps = 0.0

    try:
        tg_tps = float(timings.get("predicted_per_second") or 0.0)
    except (TypeError, ValueError):
        tg_tps = 0.0
    if tg_tps <= 0.0:
        try:
            pred_n = float(timings.get("predicted_n") or 0.0)
            pred_ms = float(timings.get("predicted_ms") or 0.0)
            if pred_n > 0.0 and pred_ms > 0.0:
                tg_tps = pred_n / (pred_ms / 1000.0)
        except (TypeError, ValueError):
            tg_tps = 0.0

    return pp_tps, tg_tps


def _probe_single_llama_server_ngl(
    *,
    llama_server_bin: str,
    base_gguf_path: Path,
    lora_paths: Sequence[Path],
    n_gpu_layers: int,
    device_id: str | None = None,
    backend: str | None = None,
    ctx_size: int = 2048,
    parallel: int = 2,
    flash_attn: str = "on",
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
    timeout: float = 45.0,
    transport: httpx.BaseTransport | None = None,
) -> tuple[float, float] | None:
    """Boot a temporary dual-LoRA `llama-server`, measure 1 short prompt's `pp_tps`, and terminate cleanly."""
    resolved_server = _resolve_binary(llama_server_bin)
    if not resolved_server:
        return None

    port = _pick_free_local_port()
    cmd: list[str] = [
        resolved_server,
        "--model",
        str(base_gguf_path),
    ]
    if device_id and backend != "metal":
        cmd.extend(["--device", device_id])
    cmd.extend(
        [
            "--n-gpu-layers",
            str(n_gpu_layers),
            "--ctx-size",
            str(ctx_size),
            "--parallel",
            str(parallel),
            "--flash-attn",
            flash_attn,
            "--cache-type-k",
            cache_type_k,
            "--cache-type-v",
            cache_type_v,
            "--lora-init-without-apply",
            "--lora",
            ",".join(str(p) for p in lora_paths),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
    )

    proc: subprocess.Popen[Any] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base_url = f"http://127.0.0.1:{port}"
        client_kwargs: dict[str, Any] = {"timeout": timeout}
        if transport is not None:
            client_kwargs["transport"] = transport

        with httpx.Client(**client_kwargs) as client:
            startup_deadline = time.monotonic() + max(25.0, timeout)
            healthy = False
            while time.monotonic() < startup_deadline:
                if proc.poll() is not None:
                    return None
                try:
                    health_resp = client.get(f"{base_url}/health", timeout=2.0)
                    if health_resp.status_code == 200:
                        healthy = True
                        break
                except (httpx.HTTPError, OSError):
                    pass
                time.sleep(0.25)

            if not healthy or proc.poll() is not None:
                return None

            payload = {
                "prompt": _SERVER_PROBE_PROMPT,
                "n_predict": 16,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": False,
                "lora": [{"id": 0, "scale": 1.0}],
            }
            comp_resp = client.post(f"{base_url}/completion", json=payload, timeout=timeout)
            if comp_resp.status_code != 200:
                return None
            data = comp_resp.json()
            if not isinstance(data, dict):
                return None
            pp_tps, tg_tps = _extract_completion_timings(data)
            if pp_tps <= 0.0:
                return None
            return pp_tps, tg_tps
    except (httpx.HTTPError, OSError, ValueError):
        return None
    finally:
        _terminate_process_safely(proc)


def probe_llama_server_ngl(
    *,
    start_ngl: int,
    base_gguf_path: Path,
    lora_paths: Sequence[Path],
    llama_server_bin: str,
    device_id: str | None = None,
    backend: str | None = None,
    ctx_size: int = 2048,
    parallel: int = 2,
    flash_attn: str = "on",
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
    min_pp_tps: float = _SERVER_PROBE_MIN_PP_TPS,
    step: int = _SERVER_PROBE_STEP,
    max_retries: int = _SERVER_PROBE_MAX_RETRIES,
    total_layers: int = 49,
    timeout: float = 45.0,
    transport: httpx.BaseTransport | None = None,
) -> tuple[int, list[ServerProbePoint], int | None, list[str]]:
    """Run a live dual-LoRA `llama-server` prompt-eval probe, stepping down `ngl` when `pp_tps < min_pp_tps`."""
    probe_points: list[ServerProbePoint] = []
    probe_notes: list[str] = []
    probe_cliff_at: int | None = None

    current_ngl = start_ngl
    eff_step = max(1, step)
    eff_retries = max(0, max_retries)

    for attempt in range(eff_retries + 1):
        res = _probe_single_llama_server_ngl(
            llama_server_bin=llama_server_bin,
            base_gguf_path=base_gguf_path,
            lora_paths=lora_paths,
            n_gpu_layers=current_ngl,
            device_id=device_id,
            backend=backend,
            ctx_size=ctx_size,
            parallel=parallel,
            flash_attn=flash_attn,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            timeout=timeout,
            transport=transport,
        )
        if res is not None:
            pp_tps, tg_tps = res
            passed = pp_tps >= min_pp_tps
            probe_points.append(
                ServerProbePoint(
                    n_gpu_layers=current_ngl,
                    pp_tps=round(pp_tps, 2),
                    tg_tps=round(tg_tps, 2),
                    passed=passed,
                )
            )
            if passed:
                probe_notes.append(
                    f"Live dual-LoRA `llama-server` probe passed at ngl={current_ngl} "
                    f"(pp={pp_tps:.1f} t/s >= {min_pp_tps:.1f} t/s, tg={tg_tps:.1f} t/s)."
                )
                return current_ngl, probe_points, probe_cliff_at, probe_notes

            if probe_cliff_at is None:
                probe_cliff_at = current_ngl
            probe_notes.append(
                f"Live dual-LoRA `llama-server` probe at ngl={current_ngl} hit WDDM/VRAM slowdown "
                f"(pp={pp_tps:.1f} t/s < {min_pp_tps:.1f} t/s, tg={tg_tps:.1f} t/s)."
            )
        else:
            probe_points.append(
                ServerProbePoint(
                    n_gpu_layers=current_ngl,
                    pp_tps=0.0,
                    tg_tps=0.0,
                    passed=False,
                )
            )
            if probe_cliff_at is None:
                probe_cliff_at = current_ngl
            probe_notes.append(
                f"Live dual-LoRA `llama-server` probe at ngl={current_ngl} failed or timed out."
            )

        base_for_step = min(current_ngl, total_layers)
        next_ngl = max(16, base_for_step - eff_step)
        if attempt >= eff_retries or next_ngl == current_ngl:
            break
        probe_notes.append(f"Stepping down `n_gpu_layers` {current_ngl} -> {next_ngl} and retrying probe.")
        current_ngl = next_ngl

    valid_pts = [pt for pt in probe_points if pt.pp_tps > 0.0]
    if valid_pts:
        best_pt = max(valid_pts, key=lambda pt: (pt.pp_tps, -pt.n_gpu_layers))
        probe_notes.append(
            f"All live probe attempts stayed below {min_pp_tps:.1f} t/s; selected safest probed "
            f"ngl={best_pt.n_gpu_layers} (pp={best_pt.pp_tps:.1f} t/s)."
        )
        return best_pt.n_gpu_layers, probe_points, probe_cliff_at, probe_notes

    probe_notes.append(
        f"Live dual-LoRA `llama-server` probe did not complete; keeping pre-probe ngl={start_ngl}."
    )
    return start_ngl, probe_points, None, probe_notes


def calibrate_local_serving(
    *,
    base_gguf_path: Path | None,
    llama_server_bin: str | None = "llama-server",
    llama_bench_bin: str | None = None,
    lora_paths: Sequence[Path | str] | None = None,
    run_bench: bool = True,
    run_server_probe: bool = True,
    server_probe_min_pp_tps: float = _SERVER_PROBE_MIN_PP_TPS,
    server_probe_step: int = _SERVER_PROBE_STEP,
    server_probe_max_retries: int = _SERVER_PROBE_MAX_RETRIES,
    server_probe_timeout: float = 45.0,
    is_windows: bool | None = None,
    timeout_per_point: float = 25.0,
    fallback_preset: str | None = None,
    fallback_vram_mib: int | None = None,
) -> CalibrationResult:
    """Enumerate `llama-server` devices, run `llama-bench` micro-calibration, and optionally probe live dual-LoRA serving.

    Gracefully falls back to `"vram_heuristic"` when `llama-bench` or `base.gguf` is
    absent or a benchmark point times out, and to `"preset_fallback"` when no GPU device
    can be enumerated. When local dual LoRA GGUFs are available, runs a short live
    `llama-server` prompt-eval probe and automatically steps down `n_gpu_layers` if
    `pp_tps < server_probe_min_pp_tps`.
    """
    notes: list[str] = []
    win_flag = (platform.system().lower() == "windows") if is_windows is None else bool(is_windows)
    devices = list_llama_devices(llama_server_bin) if llama_server_bin else []
    selected = select_best_discrete_device(devices)

    if selected is None:
        preset_key = fallback_preset if fallback_preset in SERVE_PRESETS else "default"
        spec = SERVE_PRESETS[preset_key]
        ctx_val = spec["ctx_size"] if spec["ctx_size"] is not None else 4096
        par_val = spec["parallel"] if spec["parallel"] is not None else 4
        ngl_val = spec["n_gpu_layers"]
        method = "preset_fallback"
        if fallback_vram_mib is not None and fallback_vram_mib > 0 and preset_key != "cpu":
            ngl_val = estimate_safe_ngl(
                base_gguf_path,
                fallback_vram_mib,
                is_windows=win_flag,
                preset=preset_key,
            )
            method = "vram_heuristic"
            notes.append(
                f"No discrete `llama-server` device enumerated; used VRAM heuristic "
                f"(free~{fallback_vram_mib} MiB -> ngl={ngl_val}, preset={preset_key})."
            )
        else:
            notes.append(
                f"No discrete `llama-server` device enumerated; using preset `{preset_key}` "
                f"(ngl={ngl_val}, ctx={ctx_val}, parallel={par_val})."
            )
        return CalibrationResult(
            method=method,
            devices=devices,
            selected_device=None,
            recommended_device_id=None,
            recommended_preset=preset_key,
            estimated_ngl=ngl_val,
            calibrated_ngl=ngl_val,
            ctx_size=ctx_val,
            parallel=par_val,
            notes=notes,
        )

    rec_preset, rec_ctx, rec_parallel = _preset_for_device(selected)
    win_8gb = _is_windows_8gb_tier(
        is_windows=win_flag,
        total_vram_mib=selected.total_vram_mib,
        free_vram_mib=selected.free_vram_mib,
        preset=rec_preset,
    )
    est_ngl = estimate_safe_ngl(
        base_gguf_path,
        selected.free_vram_mib,
        is_windows=win_flag,
        total_vram_mib=selected.total_vram_mib,
        preset=rec_preset,
    )
    reserve_note = (
        f" (Windows 8 GB dual-LoRA + 2-slot KV reserve={int(_WINDOWS_8GB_EXTRA_RESERVE_MIB)} MiB)"
        if win_8gb
        else ""
    )
    notes.append(
        f"Selected device `{selected.device_id}` ({selected.name}, "
        f"{selected.total_vram_mib} MiB total / {selected.free_vram_mib} MiB free); "
        f"VRAM heuristic estimated ngl={est_ngl} (preset={rec_preset}){reserve_note}."
    )

    bench_points: list[BenchPoint] = []
    bench_bin = _find_llama_bench_bin(llama_server_bin, llama_bench_bin)
    base_exists = base_gguf_path is not None and Path(base_gguf_path).expanduser().is_file()
    method = "vram_heuristic"
    cal_ngl = est_ngl
    cliff_at: int | None = None

    if run_bench and base_exists and bench_bin:
        assert base_gguf_path is not None
        base_str = str(Path(base_gguf_path).expanduser())
        if est_ngl >= 49:
            sweep_ngls = [44, 99]
        elif win_8gb:
            sweep_ngls = sorted(
                {max(20, est_ngl), min(49, max(est_ngl + 4, 38)), min(49, max(est_ngl + 8, 42))}
            )
        else:
            sweep_ngls = sorted({max(20, est_ngl - 2), est_ngl, min(49, est_ngl + 4)})

        for ngl in sweep_ngls:
            cmd = [
                bench_bin,
                "-m",
                base_str,
                "-p",
                "128",
                "-n",
                "32",
                "-r",
                "1",
                "-fa",
                "1",
                "-ngl",
                str(ngl),
            ]
            if selected.device_id and selected.backend != "metal":
                cmd.extend(["-dev", selected.device_id])
            cmd.extend(["-o", "json"])
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_per_point,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
                notes.append(f"`llama-bench` at ngl={ngl} stopped ({exc.__class__.__name__}).")
                break
            if proc.returncode != 0:
                notes.append(f"`llama-bench` at ngl={ngl} exited with code {proc.returncode}.")
                continue
            pt = _parse_llama_bench_json(proc.stdout, expected_ngl=ngl)
            if pt is not None:
                bench_points.append(pt)

        if bench_points:
            bench_ngl, cliff_at = _analyze_bench_points(bench_points, lora_layer_headroom=3)
            if bench_ngl is not None:
                method = "llama_bench"
                if win_8gb:
                    cal_ngl = max(
                        16,
                        min(bench_ngl - _WINDOWS_8GB_BENCH_EXTRA_DROP, _WINDOWS_8GB_MAX_SAFE_NGL),
                    )
                    notes.append(
                        f"Bare `llama-bench` yielded ngl={bench_ngl} (cliff={cliff_at}); "
                        f"applied Windows 8 GB dual-LoRA + 2-slot KV safety margin -> ngl={cal_ngl}."
                    )
                else:
                    cal_ngl = bench_ngl
                    if cliff_at is not None:
                        notes.append(
                            f"WDDM/VRAM swap cliff detected at ngl={cliff_at}; "
                            f"calibrated ngl={cal_ngl} (includes 3-layer LoRA/KV safety headroom)."
                        )
                    else:
                        notes.append(f"`llama-bench` micro-calibration verified ngl={cal_ngl}.")
        if method != "llama_bench":
            notes.append("`llama-bench` produced no usable points; falling back to VRAM heuristic.")
    elif run_bench and not base_exists:
        notes.append("Base GGUF not present yet; skipped `llama-bench` and used VRAM heuristic.")
    elif run_bench and not bench_bin:
        notes.append("`llama-bench` binary not found alongside `llama-server` or on PATH; used VRAM heuristic.")

    server_probe_points: list[ServerProbePoint] = []
    resolved_loras = _resolve_probe_lora_paths(base_gguf_path, lora_paths)
    if (
        run_server_probe
        and base_exists
        and llama_server_bin
        and len(resolved_loras) >= 1
        and (lora_paths is not None or len(resolved_loras) >= 2)
    ):
        assert base_gguf_path is not None
        probed_ngl, server_probe_points, probe_cliff_at, probe_notes = probe_llama_server_ngl(
            start_ngl=cal_ngl,
            base_gguf_path=Path(base_gguf_path).expanduser(),
            lora_paths=resolved_loras,
            llama_server_bin=llama_server_bin,
            device_id=selected.device_id,
            backend=selected.backend,
            ctx_size=rec_ctx,
            parallel=rec_parallel,
            min_pp_tps=server_probe_min_pp_tps,
            step=server_probe_step,
            max_retries=server_probe_max_retries,
            timeout=server_probe_timeout,
        )
        notes.extend(probe_notes)
        if any(pt.pp_tps > 0.0 for pt in server_probe_points):
            cal_ngl = probed_ngl
            method = "llama_server_probe"
            if probe_cliff_at is not None and cliff_at is None:
                cliff_at = probe_cliff_at

    return CalibrationResult(
        method=method,
        devices=devices,
        selected_device=selected,
        recommended_device_id=selected.device_id,
        recommended_preset=rec_preset,
        estimated_ngl=est_ngl,
        calibrated_ngl=cal_ngl,
        ctx_size=rec_ctx,
        parallel=rec_parallel,
        bench_points=bench_points,
        server_probe_points=server_probe_points,
        cliff_detected_at=cliff_at,
        notes=notes,
    )


def _normalize_arch(arch: str) -> str:
    low = (arch or "").strip().lower()
    if low in ("arm64", "aarch64"):
        return "arm64"
    return "x64"


def _match_release_asset_for_platform(
    assets: Sequence[dict[str, Any]],
    *,
    os_low: str,
    arch_norm: str,
    vendor_low: str | None,
) -> dict[str, Any] | None:
    eligible: list[dict[str, Any]] = []
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "").strip()
        url = str(asset.get("browser_download_url") or "").strip()
        if not name or not url:
            continue
        name_low = name.lower()
        if not name_low.startswith("llama-"):
            continue
        if name_low.endswith((".sha256", ".sig", ".asc")) or "xcframework" in name_low:
            continue
        eligible.append(asset)

    def _find(pred) -> dict[str, Any] | None:
        for asset in eligible:
            if pred(str(asset["name"]).lower()):
                return asset
        return None

    if os_low == "windows":
        if arch_norm == "arm64":
            return _find(lambda n: "win" in n and "arm64" in n and n.endswith(".zip"))
        if vendor_low == "nvidia":
            return (
                _find(lambda n: "win-cuda-12" in n and "x64" in n and n.endswith(".zip"))
                or _find(lambda n: "win-cuda-" in n and "x64" in n and n.endswith(".zip"))
                or _find(lambda n: "win-vulkan-x64" in n and n.endswith(".zip"))
            )
        if vendor_low in ("amd", "intel"):
            return _find(lambda n: "win-vulkan-x64" in n and n.endswith(".zip"))
        return (
            _find(lambda n: "win-vulkan-x64" in n and n.endswith(".zip"))
            or _find(lambda n: "win-cpu-x64" in n and n.endswith(".zip"))
            or _find(lambda n: "win-" in n and "x64" in n and n.endswith(".zip"))
        )

    if os_low == "linux":
        is_archive = lambda n: n.endswith((".tar.gz", ".zip"))  # noqa: E731
        if arch_norm == "arm64":
            return _find(lambda n: "ubuntu" in n and "arm64" in n and is_archive(n))
        if vendor_low == "nvidia":
            return (
                _find(lambda n: "ubuntu" in n and "cuda-12" in n and "x64" in n and is_archive(n))
                or _find(lambda n: "ubuntu" in n and "cuda" in n and "x64" in n and is_archive(n))
                or _find(lambda n: "ubuntu" in n and "vulkan" in n and "x64" in n and is_archive(n))
                or _find(lambda n: "ubuntu-x64" in n and is_archive(n))
            )
        if vendor_low in ("amd", "intel"):
            return (
                _find(lambda n: "ubuntu" in n and "vulkan" in n and "x64" in n and is_archive(n))
                or _find(lambda n: "ubuntu-x64" in n and is_archive(n))
            )
        return (
            _find(lambda n: "ubuntu-x64" in n and is_archive(n))
            or _find(lambda n: "ubuntu" in n and "x64" in n and is_archive(n))
        )

    if os_low in ("darwin", "macos"):
        is_archive = lambda n: n.endswith((".tar.gz", ".zip"))  # noqa: E731
        if arch_norm == "arm64":
            return _find(lambda n: "macos-arm64" in n and is_archive(n))
        return _find(lambda n: "macos-x64" in n and is_archive(n))

    return None


def _pick_llama_release_asset(
    releases_json: Sequence[dict[str, Any]],
    *,
    os_name: str,
    arch: str,
    gpu_vendor: str | None = None,
) -> dict[str, str] | None:
    """Pick the newest rolling `bXXXX` `llama.cpp` release asset matching OS/arch/GPU vendor.

    Skips draft releases and empty/non-binary tags such as `v1.1.1`.
    """
    if not isinstance(releases_json, Sequence):
        return None

    os_low = (os_name or "").strip().lower()
    arch_norm = _normalize_arch(arch)
    vendor_low = (gpu_vendor or "").strip().lower() or None

    # Prefer rolling `bXXXX` builds first, then fall back to any non-empty release.
    rolling: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []
    for rel in releases_json:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        tag = str(rel.get("tag_name") or "").strip()
        assets = rel.get("assets")
        if not tag or not isinstance(assets, list) or not assets:
            continue
        if _ROLLING_TAG_RE.match(tag):
            rolling.append(rel)
        else:
            other.append(rel)

    for rel in (*rolling, *other):
        matched = _match_release_asset_for_platform(
            rel["assets"],
            os_low=os_low,
            arch_norm=arch_norm,
            vendor_low=vendor_low,
        )
        if matched is not None:
            return {
                "tag": str(rel["tag_name"]).strip(),
                "asset_name": str(matched["name"]).strip(),
                "download_url": str(matched["browser_download_url"]).strip(),
            }
    return None


def fetch_latest_llama_cpp_release(
    *,
    os_name: str,
    arch: str,
    gpu_vendor: str | None = None,
    timeout: float = 15.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, str] | None:
    """Query `ggml-org/llama.cpp/releases?per_page=10` and pick the latest matching binary asset.

    Never queries `/releases/latest` (which points to empty tag `v1.1.1`) and never raises on
    network or API errors.
    """
    client_kwargs: dict[str, Any] = {
        "timeout": timeout,
        "follow_redirects": True,
        "headers": {
            "User-Agent": f"stylus-asr/{__version__}",
            "Accept": "application/vnd.github+json",
        },
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        with httpx.Client(**client_kwargs) as client:
            resp = client.get(LLAMA_CPP_RELEASES_API)
            if resp.status_code != 200:
                return None
            payload = resp.json()
    except (httpx.HTTPError, ValueError, OSError):
        return None

    if not isinstance(payload, list):
        return None
    return _pick_llama_release_asset(
        payload,
        os_name=os_name,
        arch=arch,
        gpu_vendor=gpu_vendor,
    )
