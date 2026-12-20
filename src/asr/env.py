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

import ctypes
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from asr import __version__
from asr.calibration import list_llama_devices
from asr.colab import detect_colab_cli
from asr.config import (
    AppConfig,
    apply_user_config_overrides,
    load_config,
    resolve_default_config_path,
)
from asr.hf_space import DEFAULT_API_NAME, normalize_space_url
from asr.pdf_render import detect_pdf_renderer
from asr.rules import find_project_rules
from asr.updater import check_for_update
from asr.user_config import UserConfig, load_user_config_with_source

_PCI_VENDOR_MAP: dict[int, str] = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x8086: "intel",
}
_MIN_DISCRETE_VRAM_BYTES = 512 * 1024 * 1024  # 512 MiB
_DXGI_ADAPTER_FLAG_SOFTWARE = 0x2
_DXGI_ERROR_NOT_FOUND = -2005270526  # 0x887A0002 as signed 32-bit HRESULT
_DRM_CARD_RE = re.compile(r"^card\d+$")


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
    os_name: str = ""
    arch: str = ""
    llama_server_path: str | None = None
    hardware_backend_hint: str = ""
    serving_backend: str = "llama_server"
    project_rules_path: str | None = None
    pdf_renderer: str | None = None
    colab_cli_path: str | None = None
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    gpu_vendor: str | None = None  # "nvidia" | "amd" | "intel" | "apple" | None
    system_ram_gb: float | None = None
    llama_install_hint: str = ""
    local_models: dict[str, bool] = field(default_factory=dict)
    phase1_ready: bool = True
    recommended_backend: str = ""
    recommended_quant: str = "Q4_K_M"
    recommended_preset: str = "default"
    user_config_path: str | None = None
    calibrated_device: str | None = None
    calibrated_ngl: int | None = None
    preferred_backend: str | None = None
    llama_devices: list[dict[str, Any]] = field(default_factory=list)
    stylus_version: str = __version__
    latest_version: str | None = None
    update_available: bool = False
    update_release_url: str | None = None
    upgrade_command: str = ""
    update_check_source: str = "disabled"

    def __post_init__(self) -> None:
        if not self.os_name and self.platform_os:
            self.os_name = self.platform_os
        elif not self.platform_os and self.os_name:
            self.platform_os = self.os_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EnvironmentReport = EnvReport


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


def _infer_gpu_vendor_from_name(name: str) -> str | None:
    """Best-effort vendor classification from a GPU device name string."""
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


def _detect_hardware_backend_hint(
    platform_os: str,
    arch: str,
    *,
    gpu_vendor: str | None = None,
) -> str:
    """Return a lightweight hardware/backend serving hint for the current host."""
    os_low = platform_os.lower()
    arch_low = arch.lower()
    vendor_low = (gpu_vendor or "").strip().lower() or None

    if os_low == "darwin":
        if arch_low in ("arm64", "aarch64") or vendor_low == "apple":
            return (
                "macOS Apple Silicon -> Metal (unified memory; use IQ4_XS on 16 GB or "
                "Q4_K_M on 24 GB+ with `stylus serve-cmd --preset apple-16gb`)"
            )
        return "macOS x86_64 -> CPU/Metal (consider `stylus serve-cmd --preset cpu` or remote server)"

    if os_low == "windows":
        if vendor_low in ("amd", "intel"):
            vendor_label = "AMD" if vendor_low == "amd" else "Intel"
            return (
                f"Windows -> Vulkan ({vendor_label} discrete GPU detected; use official llama.cpp "
                "Vulkan release `win-vulkan-x64` — works out of the box without CUDA/ROCm; "
                "pass `--shell powershell` to `stylus serve-cmd`)"
            )
        if vendor_low == "nvidia" or shutil.which("nvidia-smi"):
            return (
                "Windows -> CUDA (NVIDIA GPU detected via nvidia-smi; use official llama.cpp CUDA "
                "release, or Vulkan/CPU fallback; pass `--shell powershell` to `stylus serve-cmd`)"
            )
        return (
            "Windows -> Vulkan / CUDA / CPU (use official llama.cpp Vulkan release `win-vulkan-x64` "
            "for AMD/Intel GPUs, CUDA for NVIDIA, or CPU `-ngl 0`; pass `--shell powershell` to `stylus serve-cmd`)"
        )

    if os_low == "linux":
        if vendor_low in ("amd", "intel"):
            vendor_label = "AMD" if vendor_low == "amd" else "Intel"
            return (
                f"Linux -> Vulkan ({vendor_label} discrete GPU detected; official llama.cpp "
                "Vulkan build works without ROCm setup; use `--preset 8gb` or `--preset 12gb`)"
            )
        if vendor_low == "nvidia" or shutil.which("nvidia-smi") or Path("/dev/nvidia0").exists():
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


def _probe_nvidia_gpu(timeout: float = 3.0) -> tuple[str | None, float | None]:
    """Probe NVIDIA GPU name and max VRAM (GB) via `nvidia-smi` without ever raising."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None, None

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None, None

    if proc.returncode != 0 or not proc.stdout:
        return None, None

    best_name: str | None = None
    best_vram_gb: float | None = None
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line or "," not in line:
            continue
        name_part, mem_part = line.rsplit(",", 1)
        gpu_name = name_part.strip()
        mem_text = mem_part.strip()
        try:
            mem_mib = float(mem_text)
        except ValueError:
            continue
        if mem_mib <= 0:
            continue
        vram_gb = round(mem_mib / 1024.0, 2)
        if best_vram_gb is None or vram_gb > best_vram_gb:
            best_name = gpu_name or None
            best_vram_gb = vram_gb

    return best_name, best_vram_gb


def _select_best_dxgi_adapter(
    adapters: list[dict[str, Any]],
) -> tuple[str | None, float | None, str | None]:
    """Pick the discrete hardware GPU with largest 64-bit `DedicatedVideoMemory` (>= 512 MiB).

    Filters out software renderers (`Flags & 0x2`) as well as integrated GPUs (~128 MiB
    dedicated + shared RAM) and virtual display adapters (0 B dedicated).
    """
    best_name: str | None = None
    best_vram_bytes = 0
    best_vendor: str | None = None

    for adapter in adapters:
        if not isinstance(adapter, dict):
            continue
        try:
            flags = int(adapter.get("flags", adapter.get("Flags", 0)) or 0)
            vram_bytes = int(
                adapter.get(
                    "dedicated_video_memory",
                    adapter.get("DedicatedVideoMemory", 0),
                )
                or 0
            )
            vendor_id = int(adapter.get("vendor_id", adapter.get("VendorId", 0)) or 0)
        except (TypeError, ValueError):
            continue

        if flags & _DXGI_ADAPTER_FLAG_SOFTWARE:
            continue
        if vram_bytes < _MIN_DISCRETE_VRAM_BYTES:
            continue

        raw_name = adapter.get("description", adapter.get("Description", "")) or ""
        name = str(raw_name).strip("\x00 ").strip()
        vendor = _PCI_VENDOR_MAP.get(vendor_id)
        if vendor is None and name:
            vendor = _infer_gpu_vendor_from_name(name)

        if vram_bytes > best_vram_bytes:
            best_vram_bytes = vram_bytes
            best_name = name or None
            best_vendor = vendor

    if best_vram_bytes < _MIN_DISCRETE_VRAM_BYTES or best_name is None:
        return None, None, None
    return best_name, round(best_vram_bytes / (1024.0**3), 2), best_vendor


def _probe_windows_dxgi_gpu() -> tuple[str | None, float | None, str | None]:
    """Probe Windows discrete GPU via pure-stdlib `ctypes` DXGI (`IDXGIFactory1::EnumAdapters1`).

    Uses 64-bit `DXGI_ADAPTER_DESC1.DedicatedVideoMemory` (avoiding 32-bit WMI AdapterRAM
    truncation) and always releases all COM interfaces cleanly without ever raising.
    """
    if platform.system().lower() != "windows":
        return None, None, None

    win_functype = getattr(ctypes, "WINFUNCTYPE", None)
    win_dll_cls = getattr(ctypes, "WinDLL", None)
    if win_functype is None or win_dll_cls is None:
        return None, None, None

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _LUID(ctypes.Structure):
        _fields_ = [
            ("LowPart", ctypes.c_uint32),
            ("HighPart", ctypes.c_int32),
        ]

    class _DXGIAdapterDesc1(ctypes.Structure):
        _fields_ = [
            ("Description", ctypes.c_wchar * 128),
            ("VendorId", ctypes.c_uint),
            ("DeviceId", ctypes.c_uint),
            ("SubSysId", ctypes.c_uint),
            ("Revision", ctypes.c_uint),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", _LUID),
            ("Flags", ctypes.c_uint),
        ]

    release_proto = win_functype(ctypes.c_ulong, ctypes.c_void_p)
    enum_adapters1_proto = win_functype(
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_void_p),
    )
    get_desc1_proto = win_functype(
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.POINTER(_DXGIAdapterDesc1),
    )

    def _com_vtable(com_ptr: ctypes.c_void_p) -> Any:
        return ctypes.cast(com_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents

    def _com_release(com_ptr: ctypes.c_void_p) -> None:
        if com_ptr and com_ptr.value:
            try:
                vtable = _com_vtable(com_ptr)
                release_proto(vtable[2])(com_ptr)
            except Exception:
                pass

    factory_ptr = ctypes.c_void_p()
    adapters: list[dict[str, Any]] = []
    try:
        dxgi = win_dll_cls("dxgi.dll")
        create_factory = dxgi.CreateDXGIFactory1
        create_factory.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        create_factory.restype = ctypes.c_long

        # IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
        iid_factory1 = _GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        hr = create_factory(ctypes.byref(iid_factory1), ctypes.byref(factory_ptr))
        if hr < 0 or not factory_ptr.value:
            return None, None, None

        factory_vtable = _com_vtable(factory_ptr)
        enum_adapters1 = enum_adapters1_proto(factory_vtable[12])

        for idx in range(64):
            adapter_ptr = ctypes.c_void_p()
            hr_enum = enum_adapters1(factory_ptr, idx, ctypes.byref(adapter_ptr))
            if hr_enum == _DXGI_ERROR_NOT_FOUND or hr_enum < 0 or not adapter_ptr.value:
                break
            try:
                adapter_vtable = _com_vtable(adapter_ptr)
                get_desc1 = get_desc1_proto(adapter_vtable[10])
                desc = _DXGIAdapterDesc1()
                if get_desc1(adapter_ptr, ctypes.byref(desc)) >= 0:
                    adapters.append(
                        {
                            "description": desc.Description,
                            "vendor_id": int(desc.VendorId),
                            "device_id": int(desc.DeviceId),
                            "dedicated_video_memory": int(desc.DedicatedVideoMemory),
                            "dedicated_system_memory": int(desc.DedicatedSystemMemory),
                            "shared_system_memory": int(desc.SharedSystemMemory),
                            "flags": int(desc.Flags),
                        }
                    )
            finally:
                _com_release(adapter_ptr)
    except Exception:
        return None, None, None
    finally:
        _com_release(factory_ptr)

    return _select_best_dxgi_adapter(adapters)


def _parse_vulkaninfo_summary(text: str) -> tuple[str | None, float | None, str | None]:
    """Parse `vulkaninfo --summary` (or extended `vulkaninfo`) output for discrete GPUs."""
    if not text or not text.strip():
        return None, None, None

    blocks: list[list[str]] = []
    current: list[str] = []
    gpu_header_re = re.compile(r"^\s*(?:GPU\d+:|VkPhysicalDeviceProperties:)\s*$")
    for raw_line in text.splitlines():
        if gpu_header_re.match(raw_line):
            if current:
                blocks.append(current)
            current = [raw_line]
        else:
            current.append(raw_line)
    if current:
        blocks.append(current)

    discrete_candidates: list[tuple[str, float | None, str | None]] = []
    kv_re = re.compile(r"^\s*(deviceType|deviceName|vendorID)\s*=\s*(.+?)\s*$")
    heap_size_re = re.compile(r"^\s*size\s*=\s*(\d+)")

    for block in blocks:
        device_type: str | None = None
        device_name: str | None = None
        vendor: str | None = None
        device_local_bytes = 0
        pending_heap_size: int | None = None
        in_memory_heaps = False

        for line in block:
            stripped = line.strip()
            kv_match = kv_re.match(line)
            if kv_match:
                key, val = kv_match.group(1), kv_match.group(2).strip()
                if key == "deviceType":
                    device_type = val
                elif key == "deviceName":
                    device_name = val
                elif key == "vendorID":
                    try:
                        vid = int(val.split()[0], 0)
                        vendor = _PCI_VENDOR_MAP.get(vid)
                    except ValueError:
                        pass
                continue

            if "memoryHeaps" in stripped:
                in_memory_heaps = True
                pending_heap_size = None
                continue
            if in_memory_heaps:
                size_match = heap_size_re.match(line)
                if size_match:
                    try:
                        pending_heap_size = int(size_match.group(1))
                    except ValueError:
                        pending_heap_size = None
                    continue
                if "MEMORY_HEAP_DEVICE_LOCAL_BIT" in stripped and pending_heap_size is not None:
                    if pending_heap_size >= _MIN_DISCRETE_VRAM_BYTES:
                        device_local_bytes = max(device_local_bytes, pending_heap_size)
                    pending_heap_size = None
                elif stripped.startswith("memoryTypes"):
                    in_memory_heaps = False

        if device_type != "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" or not device_name:
            continue
        if vendor is None:
            vendor = _infer_gpu_vendor_from_name(device_name)
        vram_gb = (
            round(device_local_bytes / (1024.0**3), 2)
            if device_local_bytes >= _MIN_DISCRETE_VRAM_BYTES
            else None
        )
        discrete_candidates.append((device_name, vram_gb, vendor))

    if not discrete_candidates:
        return None, None, None

    # Prefer the discrete GPU with largest known VRAM; preserve first discrete GPU if VRAM is unknown.
    best = max(
        discrete_candidates,
        key=lambda item: item[1] if item[1] is not None else -1.0,
    )
    return best


def _probe_linux_drm_gpu(
    drm_root: Path = Path("/sys/class/drm"),
    *,
    preferred_vendor: str | None = None,
) -> tuple[str | None, float | None, str | None]:
    """Inspect Linux `/sys/class/drm/card*/device/{vendor,mem_info_vram_total}` for discrete GPUs."""
    try:
        if not drm_root.is_dir():
            return None, None, None
        entries = sorted(drm_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return None, None, None

    candidates: list[tuple[str, int, str | None]] = []
    for entry in entries:
        if not _DRM_CARD_RE.match(entry.name):
            continue
        dev_dir = entry / "device"
        vram_file = dev_dir / "mem_info_vram_total"
        if not vram_file.is_file():
            continue
        try:
            vram_bytes = int(vram_file.read_text(encoding="utf-8", errors="replace").strip(), 0)
        except (OSError, ValueError):
            continue
        if vram_bytes < _MIN_DISCRETE_VRAM_BYTES:
            continue

        vendor: str | None = None
        vendor_file = dev_dir / "vendor"
        if vendor_file.is_file():
            try:
                vid = int(vendor_file.read_text(encoding="utf-8", errors="replace").strip(), 0)
                vendor = _PCI_VENDOR_MAP.get(vid)
            except (OSError, ValueError):
                vendor = None

        gpu_name: str | None = None
        product_file = dev_dir / "product_name"
        if product_file.is_file():
            try:
                text = product_file.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    gpu_name = text
            except OSError:
                pass
        if not gpu_name:
            dev_id_str = ""
            dev_id_file = dev_dir / "device"
            if dev_id_file.is_file():
                try:
                    dev_id_str = dev_id_file.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    dev_id_str = ""
            vendor_prefix = {
                "amd": "AMD",
                "nvidia": "NVIDIA",
                "intel": "Intel",
            }.get(vendor or "", "Discrete")
            gpu_name = f"{vendor_prefix} GPU ({dev_id_str})" if dev_id_str else f"{vendor_prefix} Discrete GPU"

        candidates.append((gpu_name, vram_bytes, vendor))

    if not candidates:
        return None, None, None

    pool = (
        [c for c in candidates if c[2] == preferred_vendor]
        if preferred_vendor is not None
        else []
    )
    chosen_pool = pool or candidates
    best_name, best_bytes, best_vendor = max(chosen_pool, key=lambda item: item[1])
    return best_name, round(best_bytes / (1024.0**3), 2), best_vendor


def _probe_vulkan_gpu(
    platform_os: str,
    timeout: float = 3.0,
) -> tuple[str | None, float | None, str | None]:
    """Probe discrete GPU via `vulkaninfo --summary` (pairing Linux sysfs VRAM if needed)."""
    vulkaninfo = shutil.which("vulkaninfo")
    if not vulkaninfo:
        return None, None, None

    try:
        proc = subprocess.run(
            [vulkaninfo, "--summary"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None, None, None

    if proc.returncode != 0 or not proc.stdout:
        return None, None, None

    name, vram_gb, vendor = _parse_vulkaninfo_summary(proc.stdout)
    if name is None:
        return None, None, None

    if vram_gb is None and platform_os.lower() == "linux":
        _drm_name, drm_vram, drm_vendor = _probe_linux_drm_gpu(preferred_vendor=vendor)
        if drm_vram is not None:
            vram_gb = drm_vram
            if vendor is None:
                vendor = drm_vendor

    return name, vram_gb, vendor


def _probe_gpu(
    platform_os: str | None = None,
    arch: str | None = None,
    *,
    timeout: float = 3.0,
) -> tuple[str | None, float | None, str | None]:
    """Probe discrete/accelerated GPU `(gpu_name, gpu_vram_gb, gpu_vendor)` without ever raising.

    Order:
    1. `nvidia-smi` (NVIDIA CUDA, cross-platform)
    2. Windows DXGI via pure-stdlib `ctypes` (`DedicatedVideoMemory`, 64-bit)
    3. `vulkaninfo --summary` (Windows / Linux discrete GPU, paired with Linux DRM VRAM if needed)
    4. Linux `/sys/class/drm/card*/device/{vendor,mem_info_vram_total}` (amdgpu / discrete)
    5. Apple Silicon (`Darwin` + `arm64`) unified Metal GPU
    """
    os_name = (platform_os or platform.system()).strip()
    arch_name = (arch or platform.machine()).strip()
    os_low = os_name.lower()
    arch_low = arch_name.lower()

    # 1. NVIDIA CUDA via nvidia-smi
    nv_name, nv_vram = _probe_nvidia_gpu(timeout=timeout)
    if nv_name is not None or nv_vram is not None:
        return nv_name, nv_vram, "nvidia"

    # 2. Windows DXGI (64-bit DedicatedVideoMemory; never WMI AdapterRAM)
    if os_low == "windows":
        dxgi_name, dxgi_vram, dxgi_vendor = _probe_windows_dxgi_gpu()
        if dxgi_name is not None or dxgi_vram is not None:
            return dxgi_name, dxgi_vram, dxgi_vendor

    # 3. Vulkan discrete GPU fallback (Windows / Linux)
    if os_low in ("windows", "linux"):
        vk_name, vk_vram, vk_vendor = _probe_vulkan_gpu(os_name, timeout=timeout)
        if vk_name is not None or vk_vram is not None:
            return vk_name, vk_vram, vk_vendor

    # 4. Linux sysfs DRM (amdgpu / discrete VRAM) fallback
    if os_low == "linux":
        drm_name, drm_vram, drm_vendor = _probe_linux_drm_gpu()
        if drm_name is not None or drm_vram is not None:
            return drm_name, drm_vram, drm_vendor

    # 5. Apple Silicon unified Metal GPU
    if os_low == "darwin" and arch_low in ("arm64", "aarch64"):
        return "Apple Silicon (Metal)", None, "apple"

    return None, None, None


def _probe_system_ram_gb(platform_os: str, timeout: float = 3.0) -> float | None:
    """Probe total physical system RAM (GB) using stdlib-only OS interfaces without ever raising."""
    os_low = platform_os.lower()
    try:
        if os_low == "linux":
            meminfo = Path("/proc/meminfo")
            if not meminfo.is_file():
                return None
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_kb = int(parts[1])
                        if mem_kb > 0:
                            return round(mem_kb / (1024.0 * 1024.0), 2)
            return None

        if os_low == "darwin":
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                mem_bytes = int(proc.stdout.strip())
                if mem_bytes > 0:
                    return round(mem_bytes / (1024.0**3), 2)
            return None

        if os_low == "windows":
            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return None

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)) and stat.ullTotalPhys > 0:
                return round(stat.ullTotalPhys / (1024.0**3), 2)
            return None
    except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired):
        return None

    return None


def _build_llama_install_hint(
    platform_os: str,
    *,
    gpu_vendor: str | None = None,
) -> str:
    """Return an OS- and GPU-vendor-specific install hint for `llama-server` (`ggml-org/llama.cpp`)."""
    os_low = platform_os.lower()
    vendor_low = (gpu_vendor or "").strip().lower() or None

    if os_low == "darwin":
        return "brew install llama.cpp"
    if os_low == "windows":
        if vendor_low in ("amd", "intel"):
            return (
                "Download the prebuilt Vulkan release (`win-vulkan-x64`) from "
                "https://github.com/ggml-org/llama.cpp/releases (or `winget install ggml.llamacpp`)"
            )
        if vendor_low == "nvidia":
            return (
                "winget install ggml.llamacpp  (or download a prebuilt CUDA zip from "
                "https://github.com/ggml-org/llama.cpp/releases)"
            )
        return (
            "winget install ggml.llamacpp  (or download a prebuilt CUDA/Vulkan zip from "
            "https://github.com/ggml-org/llama.cpp/releases)"
        )
    if os_low == "linux":
        if vendor_low in ("amd", "intel"):
            return (
                "Download a prebuilt Vulkan tarball from "
                "https://github.com/ggml-org/llama.cpp/releases and add `llama-server` to PATH"
            )
        if vendor_low == "nvidia":
            return (
                "Download a prebuilt CUDA tarball from "
                "https://github.com/ggml-org/llama.cpp/releases and add `llama-server` to PATH"
            )
        return (
            "Download a prebuilt CUDA/Vulkan tarball from "
            "https://github.com/ggml-org/llama.cpp/releases and add `llama-server` to PATH"
        )
    return "Download a prebuilt binary from https://github.com/ggml-org/llama.cpp/releases"


def _check_local_models(
    cfg: AppConfig,
    workspace_dir: Path,
    *,
    user_config: UserConfig | None = None,
) -> dict[str, bool]:
    """Check whether configured base GGUF and Comet LoRA GGUFs exist locally or in persistent UserConfig."""
    cwd = Path.cwd()

    def _exists(path_str: str | None) -> bool:
        if not path_str or not path_str.strip():
            return False
        candidate = Path(path_str).expanduser()
        if candidate.is_absolute():
            return candidate.is_file()
        return (workspace_dir / candidate).is_file() or (cwd / candidate).is_file()

    prl_path = cfg.styles["prl"].lora_path if "prl" in cfg.styles else None
    prb_path = cfg.styles["prb_prx"].lora_path if "prb_prx" in cfg.styles else None

    persisted_base = user_config.resolved_base_model_gguf() if user_config is not None else None
    persisted_prl = user_config.resolved_prl_lora_path() if user_config is not None else None
    persisted_prb = user_config.resolved_prb_lora_path() if user_config is not None else None

    return {
        "base_gguf": _exists(cfg.serving.base_model_gguf) or _exists(persisted_base),
        "prl_lora": _exists(prl_path) or _exists(persisted_prl),
        "prb_lora": _exists(prb_path) or _exists(persisted_prb),
    }


def _recommend_compute_profile(
    platform_os: str,
    arch: str,
    *,
    gpu_vram_gb: float | None,
    system_ram_gb: float | None,
    colab_cli_path: str | None,
    gpu_vendor: str | None = None,
) -> tuple[str, str, str]:
    """Return `(recommended_backend, recommended_quant, recommended_preset)` from probed hardware."""
    os_low = platform_os.lower()
    arch_low = arch.lower()
    vendor_low = (gpu_vendor or "").strip().lower() or None

    if gpu_vram_gb is not None and gpu_vram_gb >= 11.0:
        recommended_backend = "local_gpu_12gb"
    elif gpu_vram_gb is not None and gpu_vram_gb >= 7.0:
        recommended_backend = "local_gpu_8gb"
    elif (
        (os_low == "darwin" and arch_low in ("arm64", "aarch64") or vendor_low == "apple")
        and system_ram_gb is not None
        and system_ram_gb >= 23.0
    ):
        recommended_backend = "apple_silicon_24gb"
    elif (
        (os_low == "darwin" and arch_low in ("arm64", "aarch64") or vendor_low == "apple")
        and system_ram_gb is not None
        and system_ram_gb >= 15.0
    ):
        recommended_backend = "apple_silicon_16gb"
    elif colab_cli_path is not None:
        recommended_backend = "colab"
    else:
        recommended_backend = "colab_or_hf_space"

    if recommended_backend in ("local_gpu_12gb", "apple_silicon_24gb", "colab"):
        recommended_quant = "Q4_K_M"
    else:
        recommended_quant = "IQ4_XS"

    preset_map = {
        "local_gpu_12gb": "12gb",
        "local_gpu_8gb": "8gb",
        "apple_silicon_24gb": "default",
        "apple_silicon_16gb": "apple-16gb",
    }
    recommended_preset = preset_map.get(recommended_backend, "cpu")
    return recommended_backend, recommended_quant, recommended_preset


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
    check_updates: bool | None = None,
) -> EnvReport:
    """Detect workspace PhysAnchor availability, host platform/backend, and inference server status."""
    ws_path = Path(workspace_dir).resolve()
    search_start = ws_path.parent if ws_path.is_file() else ws_path

    user_cfg, user_cfg_source = load_user_config_with_source(workspace_dir=search_start)
    user_config_path = str(user_cfg_source) if user_cfg_source is not None else None
    calibrated_device = (
        user_cfg.serving_profile.device
        if (user_cfg is not None and user_cfg.serving_profile is not None)
        else None
    )
    calibrated_ngl = (
        user_cfg.serving_profile.n_gpu_layers
        if (user_cfg is not None and user_cfg.serving_profile is not None)
        else None
    )
    preferred_backend = user_cfg.preferred_backend if user_cfg is not None else None

    platform_os = platform.system()
    arch = platform.machine()
    llama_server_path = shutil.which("llama-server")
    if (
        llama_server_path is None
        and user_cfg is not None
        and user_cfg.llama_server_path
        and Path(user_cfg.llama_server_path).expanduser().is_file()
    ):
        llama_server_path = user_cfg.llama_server_path

    llama_devices: list[dict[str, Any]] = []
    if llama_server_path:
        try:
            llama_devices = [
                dev.to_dict() for dev in list_llama_devices(llama_server_path, timeout=3.0)
            ]
        except Exception:
            llama_devices = []

    gpu_name, gpu_vram_gb, gpu_vendor = _probe_gpu(platform_os, arch, timeout=3.0)
    system_ram_gb = _probe_system_ram_gb(platform_os, timeout=3.0)
    llama_install_hint = _build_llama_install_hint(platform_os, gpu_vendor=gpu_vendor)
    hardware_backend_hint = _detect_hardware_backend_hint(
        platform_os, arch, gpu_vendor=gpu_vendor
    )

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
            cfg = load_config(default_cfg_path, apply_user_config=False)
        else:
            cfg = AppConfig()
        if user_cfg is not None:
            apply_user_config_overrides(cfg, user_cfg)

    colab_cli_path = detect_colab_cli()
    local_models = _check_local_models(cfg, search_start, user_config=user_cfg)
    recommended_backend, recommended_quant, recommended_preset = _recommend_compute_profile(
        platform_os,
        arch,
        gpu_vram_gb=gpu_vram_gb,
        system_ram_gb=system_ram_gb,
        colab_cli_path=colab_cli_path,
        gpu_vendor=gpu_vendor,
    )
    backend_type = cfg.serving.backend
    notes.append(f"Host: {platform_os} ({arch}); backend hint: {hardware_backend_hint}.")
    if gpu_name and gpu_vram_gb is not None:
        vendor_label = {
            "nvidia": "NVIDIA",
            "amd": "AMD",
            "intel": "Intel",
            "apple": "Apple",
        }.get(gpu_vendor or "", "")
        vendor_prefix = f"{vendor_label} " if vendor_label else ""
        notes.append(f"Detected {vendor_prefix}GPU: {gpu_name} ({gpu_vram_gb:.1f} GB VRAM).")
    elif gpu_name:
        notes.append(f"Detected GPU: {gpu_name}.")
    if system_ram_gb is not None:
        notes.append(f"Detected system RAM: {system_ram_gb:.1f} GB.")
    if user_config_path:
        calib_parts: list[str] = []
        if preferred_backend:
            calib_parts.append(f"backend={preferred_backend}")
        if calibrated_device:
            calib_parts.append(f"device={calibrated_device}")
        if calibrated_ngl is not None:
            calib_parts.append(f"ngl={calibrated_ngl}")
        calib_suffix = f" ({', '.join(calib_parts)})" if calib_parts else ""
        notes.append(f"Loaded persistent Stylus user config at {user_config_path}{calib_suffix}.")
    if backend_type == "hf_space":
        notes.append(
            "Configured serving backend: hf_space (remote Hugging Face Space; local llama-server is optional)."
        )
    elif llama_server_path:
        notes.append(f"Found `llama-server` at {llama_server_path}.")
        if llama_devices:
            dev_labels = ", ".join(
                f"{d['device_id']}={d['name']} ({d['free_vram_mib']}/{d['total_vram_mib']} MiB free)"
                for d in llama_devices
            )
            notes.append(f"Enumerated `llama-server --list-devices`: {dev_labels}.")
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

    # Throttled (24h cached) non-blocking release check; skipped under pytest unless explicitly requested.
    run_upd_check = (
        (not bool(os.environ.get("PYTEST_CURRENT_TEST")))
        if check_updates is None
        else bool(check_updates)
    )
    if run_upd_check:
        upd = check_for_update(current_version=__version__)
        latest_version = upd.latest_version
        update_available = upd.update_available
        update_release_url = upd.release_url
        upgrade_command = upd.upgrade_command
        update_check_source = upd.source
        if upd.update_available and upd.latest_version:
            rel_hint = f" ({upd.release_url})" if upd.release_url else ""
            notes.append(
                f"Stylus update available: {__version__} -> {upd.latest_version}{rel_hint}. "
                f"Run `{upd.upgrade_command}` to upgrade CLI, plugins, and skills "
                "(local Comet weights and GPU calibration are preserved)."
            )
    else:
        latest_version = None
        update_available = False
        update_release_url = None
        upgrade_command = "stylus upgrade"
        update_check_source = "disabled"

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
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        gpu_vendor=gpu_vendor,
        system_ram_gb=system_ram_gb,
        llama_install_hint=llama_install_hint,
        local_models=local_models,
        phase1_ready=True,
        recommended_backend=recommended_backend,
        recommended_quant=recommended_quant,
        recommended_preset=recommended_preset,
        user_config_path=user_config_path,
        calibrated_device=calibrated_device,
        calibrated_ngl=calibrated_ngl,
        preferred_backend=preferred_backend,
        llama_devices=llama_devices,
        stylus_version=__version__,
        latest_version=latest_version,
        update_available=update_available,
        update_release_url=update_release_url,
        upgrade_command=upgrade_command,
        update_check_source=update_check_source,
    )


def format_environment_human(report: EnvReport, *, check_server: bool = True) -> str:
    """Format `EnvReport` concisely for interactive CLI users (`stylus detect-env --no-json`)."""
    lines: list[str] = []
    serving_backend = getattr(report, "serving_backend", "llama_server")
    lines.append(f"stylus: {getattr(report, 'stylus_version', __version__)}")
    if getattr(report, "update_available", False) and getattr(report, "latest_version", None):
        cmd_hint = getattr(report, "upgrade_command", "stylus upgrade") or "stylus upgrade"
        lines.append(
            f"update available: {getattr(report, 'stylus_version', __version__)} -> {report.latest_version} "
            f"(run `{cmd_hint}`)"
        )
    lines.append(f"mode: {report.mode}")
    lines.append(f"workspace: {report.workspace_dir}")
    if report.platform_os or report.arch:
        lines.append(f"platform: {' '.join(p for p in (report.platform_os, report.arch) if p)}")

    gpu_vendor = getattr(report, "gpu_vendor", None)
    vendor_tag = f" [{gpu_vendor}]" if gpu_vendor else ""
    gpu_str = (
        f"{report.gpu_name} ({report.gpu_vram_gb:.1f} GB VRAM){vendor_tag}"
        if report.gpu_name and report.gpu_vram_gb is not None
        else (f"{report.gpu_name}{vendor_tag}" if report.gpu_name else "none detected")
    )
    ram_str = f"{report.system_ram_gb:.1f} GB" if report.system_ram_gb is not None else "unknown"
    lines.append(f"hardware: GPU={gpu_str} | RAM={ram_str}")

    if report.hardware_backend_hint:
        lines.append(f"backend hint: {report.hardware_backend_hint}")
    if serving_backend != "hf_space":
        lines.append(f"llama-server: {report.llama_server_path or 'not found on PATH'}")
        if not report.llama_server_path and report.llama_install_hint:
            lines.append(f"llama install hint: {report.llama_install_hint}")
        if report.llama_devices:
            dev_str = ", ".join(
                f"{d.get('device_id')} ({d.get('name')}, {d.get('free_vram_mib')} MiB free)"
                for d in report.llama_devices
            )
            lines.append(f"llama devices: {dev_str}")
    lines.append(f"colab CLI: {report.colab_cli_path or 'not installed'}")

    if report.local_models:
        model_parts = [
            f"{key}={'present' if present else 'missing'}"
            for key, present in report.local_models.items()
        ]
        lines.append(f"local models: {', '.join(model_parts)}")

    if report.user_config_path:
        lines.append(f"user config: {report.user_config_path}")
    if report.calibrated_device or report.calibrated_ngl is not None:
        cal_parts: list[str] = []
        if report.calibrated_device:
            cal_parts.append(f"device={report.calibrated_device}")
        if report.calibrated_ngl is not None:
            cal_parts.append(f"ngl={report.calibrated_ngl}")
        if report.preferred_backend:
            cal_parts.append(f"backend={report.preferred_backend}")
        lines.append(f"calibrated profile: {', '.join(cal_parts)}")

    phase1_label = "ready" if report.phase1_ready else "unavailable"
    lines.append(f"Phase 1 (Zero-GPU Review): {phase1_label}")
    if report.recommended_backend:
        lines.append(
            f"Recommended Phase 2 backend: {report.recommended_backend} "
            f"(quant={report.recommended_quant}, preset={report.recommended_preset})"
        )

    lines.append(f"project rules: {report.project_rules_path or 'none'}")
    lines.append(f"pdf renderer: {report.pdf_renderer or 'not installed'}")
    lines.append(f"physanchor.toml: {report.physanchor_toml or 'none'}")
    if report.physanchor_cli_installed:
        ver = f" ({report.physanchor_version})" if report.physanchor_version else ""
        lines.append(f"physanchor CLI: {report.physanchor_cli_path or 'installed'}{ver}")
    else:
        lines.append("physanchor CLI: not installed")

    if check_server:
        status = "reachable" if report.server_reachable else "unreachable"
        if report.server_reachable and serving_backend == "hf_space":
            extra = ", hf_space"
        elif report.server_reachable and serving_backend == "openai_compat":
            extra = ", openai_compat"
        elif report.server_reachable:
            extra = f", {len(report.server_lora_adapters)} LoRA(s)"
        else:
            extra = f", {serving_backend}" if serving_backend != "llama_server" else ""
        lines.append(f"server: {report.server_url} ({status}{extra})")
    else:
        backend_note = f", {serving_backend}" if serving_backend != "llama_server" else ""
        lines.append(f"server: {report.server_url} (not checked{backend_note})")

    lines.append(
        "next step: Run `stylus setup` for interactive agent & Phase 2 compute setup "
        "(or `stylus serve` if already calibrated)."
    )

    if report.recommended_workflow:
        lines.append("recommended workflow:")
        for idx, step in enumerate(report.recommended_workflow, 1):
            stripped = step.lstrip()
            if stripped.startswith(f"{idx}."):
                lines.append(f"  {stripped}")
            else:
                lines.append(f"  {idx}. {stripped}")
    if report.notes:
        lines.append("notes:")
        for note in report.notes:
            lines.append(f"  - {note}")
    return "\n".join(lines)
