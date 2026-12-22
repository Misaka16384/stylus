"""Comprehensive tests for hardware/readiness probing (`asr.env`), pure-Python model
downloader (`asr.models_dl`), companion onboarding skill installer (`asr.installer`),
and interactive/non-interactive first-time setup wizard (`asr.setup_wizard` & CLI).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import types
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from asr import env as asr_env
from asr import installer as asr_installer
from asr import models_dl as asr_models_dl
from asr.cli import app
from asr.env import (
    EnvironmentReport,
    EnvReport,
    _build_llama_install_hint,
    _check_local_models,
    _detect_hardware_backend_hint,
    _parse_vulkaninfo_summary,
    _probe_gpu,
    _probe_linux_drm_gpu,
    _probe_nvidia_gpu,
    _probe_system_ram_gb,
    _probe_vulkan_gpu,
    _recommend_compute_profile,
    _select_best_dxgi_adapter,
    detect_environment,
    format_environment_human,
)
from asr.installer import (
    install_agent_integrations,
    resolve_packaged_setup_skill_path,
)
from asr.models_dl import (
    PRB_LORA_SHA256,
    PRL_LORA_SHA256,
    download_models,
)
from asr.setup_wizard import run_setup_wizard

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolate_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "_stylus_user_cfg"))
    monkeypatch.delenv("PLUGIN_DATA", raising=False)


# ---------------------------------------------------------------------------
# 1. Hardware, RAM, Local-Model & Readiness Probing (`asr.env`)
# ---------------------------------------------------------------------------


def test_probe_nvidia_gpu_single_multi_and_failure_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Missing nvidia-smi -> clean (None, None)
    monkeypatch.setattr("asr.env.shutil.which", lambda _name: None)
    assert _probe_nvidia_gpu() == (None, None)

    # Multi-GPU: must pick the max-VRAM GPU
    monkeypatch.setattr("asr.env.shutil.which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(
        "asr.env.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            ["nvidia-smi"],
            0,
            stdout="NVIDIA GeForce RTX 3070, 8192\nNVIDIA GeForce RTX 4090, 24564\n",
            stderr="",
        ),
    )
    name, vram = _probe_nvidia_gpu()
    assert name == "NVIDIA GeForce RTX 4090"
    assert vram == round(24564 / 1024.0, 2)

    # Timeout -> clean (None, None), never raises
    def _raise_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=3.0)

    monkeypatch.setattr("asr.env.subprocess.run", _raise_timeout)
    assert _probe_nvidia_gpu() == (None, None)

    # Non-zero exit / unparseable output -> clean (None, None)
    monkeypatch.setattr(
        "asr.env.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess(["nvidia-smi"], 1, stdout="error", stderr=""),
    )
    assert _probe_nvidia_gpu() == (None, None)


def test_probe_system_ram_gb_darwin_windows_and_linux_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Linux real host probe never crashes and returns positive GB on Linux
    lin_ram = _probe_system_ram_gb("Linux")
    assert lin_ram is None or lin_ram > 0

    # macOS sysctl hw.memsize (24 GiB)
    monkeypatch.setattr(
        "asr.env.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            ["sysctl"], 0, stdout=str(24 * 1024**3) + "\n", stderr=""
        ),
    )
    assert _probe_system_ram_gb("Darwin") == 24.0

    # macOS timeout -> clean None
    def _raise_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="sysctl", timeout=3.0)

    monkeypatch.setattr("asr.env.subprocess.run", _raise_timeout)
    assert _probe_system_ram_gb("Darwin") is None

    # Windows GlobalMemoryStatusEx mocked via ctypes.windll
    class _FakeKernel32:
        @staticmethod
        def GlobalMemoryStatusEx(ref) -> int:
            ref._obj.ullTotalPhys = 32 * 1024**3
            return 1

    fake_windll = types.SimpleNamespace(kernel32=_FakeKernel32())
    monkeypatch.setattr(asr_env.ctypes, "windll", fake_windll, raising=False)
    assert _probe_system_ram_gb("Windows") == 32.0

    # Unknown OS -> clean None
    assert _probe_system_ram_gb("FreeBSD") is None


def test_llama_install_hints_and_compute_recommendations() -> None:
    assert "brew install llama.cpp" in _build_llama_install_hint("Darwin")
    win_hint = _build_llama_install_hint("Windows")
    assert "winget install ggml.llamacpp" in win_hint
    assert "ggml-org/llama.cpp/releases" in win_hint
    assert "ggml-org/llama.cpp/releases" in _build_llama_install_hint("Linux")

    assert _recommend_compute_profile(
        "Linux", "x86_64", gpu_vram_gb=12.0, system_ram_gb=32.0, colab_cli_path=None
    ) == ("local_gpu_12gb", "Q4_K_M", "12gb")

    assert _recommend_compute_profile(
        "Windows", "AMD64", gpu_vram_gb=8.0, system_ram_gb=16.0, colab_cli_path=None
    ) == ("local_gpu_8gb", "IQ4_XS", "8gb")

    assert _recommend_compute_profile(
        "Darwin", "arm64", gpu_vram_gb=None, system_ram_gb=24.0, colab_cli_path=None
    ) == ("apple_silicon_24gb", "Q4_K_M", "default")

    assert _recommend_compute_profile(
        "Darwin", "arm64", gpu_vram_gb=None, system_ram_gb=16.0, colab_cli_path=None
    ) == ("apple_silicon_16gb", "IQ4_XS", "apple-16gb")

    assert _recommend_compute_profile(
        "Linux", "x86_64", gpu_vram_gb=None, system_ram_gb=16.0, colab_cli_path="/usr/local/bin/colab"
    ) == ("colab", "Q4_K_M", "cpu")

    assert _recommend_compute_profile(
        "Linux", "x86_64", gpu_vram_gb=None, system_ram_gb=8.0, colab_cli_path=None
    ) == ("colab_or_hf_space", "IQ4_XS", "cpu")


def test_detect_environment_local_models_and_human_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert EnvironmentReport is EnvReport

    # Create base_gguf and prl_lora inside workspace, leave prb_lora missing
    (tmp_path / "models" / "loras").mkdir(parents=True)
    (tmp_path / "models" / "base.gguf").write_bytes(b"base")
    (tmp_path / "models" / "loras" / "comet-4.1-prelude-f16.gguf").write_bytes(b"prl")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("asr.env._probe_nvidia_gpu", lambda timeout=3.0: ("RTX 4070", 12.0))
    monkeypatch.setattr("asr.env._probe_system_ram_gb", lambda _os, timeout=3.0: 32.0)
    monkeypatch.setattr("asr.env.detect_colab_cli", lambda: None)
    monkeypatch.setattr("asr.env.shutil.which", lambda _name: None)

    rep = detect_environment(tmp_path, check_server=False)
    assert rep.phase1_ready is True
    assert rep.os_name == rep.platform_os
    assert rep.gpu_name == "RTX 4070"
    assert rep.gpu_vram_gb == 12.0
    assert rep.system_ram_gb == 32.0
    assert rep.local_models == {"base_gguf": True, "prl_lora": True, "prb_lora": False}
    assert rep.recommended_backend == "local_gpu_12gb"
    assert rep.recommended_quant == "Q4_K_M"
    assert rep.recommended_preset == "12gb"
    assert rep.llama_install_hint != ""

    human = format_environment_human(rep, check_server=False)
    assert "RTX 4070 (12.0 GB VRAM)" in human
    assert "RAM=32.0 GB" in human
    assert "llama-server: not found on PATH" in human
    assert "base_gguf=present" in human
    assert "prl_lora=present" in human
    assert "prb_lora=missing" in human
    assert "Phase 1 (Zero-GPU Review): ready" in human
    assert "Recommended Phase 2 backend: local_gpu_12gb" in human
    assert "stylus setup" in human

    # Direct check of _check_local_models with empty config
    from asr.config import AppConfig

    assert _check_local_models(AppConfig(), tmp_path) == {
        "base_gguf": True,
        "prl_lora": False,
        "prb_lora": False,
    }


def test_windows_dxgi_adapter_selection_and_amd_8gb_vulkan_recommendation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real-world Windows multi-adapter laptop scenario:
    # - AMD Radeon RX 7600M XT discrete 8 GB (~7.98 GiB = 8573157376 bytes)
    # - Intel(R) Arc(TM) integrated GPU (128 MiB dedicated + 18 GiB shared RAM -> must ignore!)
    # - GameViewer Virtual Display Adapter (0 B dedicated -> must ignore!)
    # - Microsoft Basic Render Driver (software flag 0x2 -> must ignore even if VRAM nonzero!)
    adapters = [
        {
            "description": "Intel(R) Arc(TM) Graphics",
            "vendor_id": 0x8086,
            "dedicated_video_memory": 128 * 1024 * 1024,
            "shared_system_memory": 18 * 1024**3,
            "flags": 0,
        },
        {
            "description": "GameViewer Virtual Display Adapter",
            "vendor_id": 0x0000,
            "dedicated_video_memory": 0,
            "shared_system_memory": 16 * 1024**3,
            "flags": 0,
        },
        {
            "description": "AMD Radeon RX 7600M XT",
            "vendor_id": 0x1002,
            "dedicated_video_memory": 8_573_157_376,
            "shared_system_memory": 16 * 1024**3,
            "flags": 0,
        },
        {
            "description": "Microsoft Basic Render Driver",
            "vendor_id": 0x1414,
            "dedicated_video_memory": 16 * 1024**3,
            "shared_system_memory": 16 * 1024**3,
            "flags": 0x2,
        },
    ]
    name, vram_gb, vendor = _select_best_dxgi_adapter(adapters)
    assert name == "AMD Radeon RX 7600M XT"
    assert vram_gb == 7.98
    assert vendor == "amd"

    # End-to-end detect_environment on Windows with RX 7600M XT -> local_gpu_8gb, IQ4_XS, 8gb, Vulkan hint!
    monkeypatch.setattr("asr.env.platform.system", lambda: "Windows")
    monkeypatch.setattr("asr.env.platform.machine", lambda: "AMD64")
    monkeypatch.setattr("asr.env._probe_nvidia_gpu", lambda timeout=3.0: (None, None))
    monkeypatch.setattr("asr.env._probe_windows_dxgi_gpu", lambda: (name, vram_gb, vendor))
    monkeypatch.setattr("asr.env._probe_system_ram_gb", lambda _os, timeout=3.0: 32.0)
    monkeypatch.setattr("asr.env.detect_colab_cli", lambda: None)
    monkeypatch.setattr("asr.env.shutil.which", lambda _name: None)

    rep = detect_environment(tmp_path, check_server=False)
    assert rep.gpu_name == "AMD Radeon RX 7600M XT"
    assert rep.gpu_vram_gb == 7.98
    assert rep.gpu_vendor == "amd"
    assert rep.recommended_backend == "local_gpu_8gb"
    assert rep.recommended_quant == "IQ4_XS"
    assert rep.recommended_preset == "8gb"
    assert "Vulkan" in rep.hardware_backend_hint
    assert "win-vulkan-x64" in rep.hardware_backend_hint
    assert "win-vulkan-x64" in rep.llama_install_hint
    assert any("Detected AMD GPU: AMD Radeon RX 7600M XT" in n for n in rep.notes)
    human = format_environment_human(rep, check_server=False)
    assert "AMD Radeon RX 7600M XT (8.0 GB VRAM) [amd]" in human

    # 12 GB+ Intel Arc discrete GPU recommends local_gpu_12gb + Q4_K_M + 12gb + Vulkan
    intel_adapters = [
        {
            "Description": "Intel(R) Arc(TM) A770 Graphics",
            "VendorId": 0x8086,
            "DedicatedVideoMemory": 16 * 1024**3,
            "Flags": 0,
        }
    ]
    assert _select_best_dxgi_adapter(intel_adapters) == ("Intel(R) Arc(TM) A770 Graphics", 16.0, "intel")
    assert _recommend_compute_profile(
        "Windows", "AMD64", gpu_vram_gb=16.0, system_ram_gb=32.0, colab_cli_path=None, gpu_vendor="intel"
    ) == ("local_gpu_12gb", "Q4_K_M", "12gb")
    assert "Vulkan" in _detect_hardware_backend_hint("Linux", "x86_64", gpu_vendor="intel")
    assert "Vulkan" in _build_llama_install_hint("Linux", gpu_vendor="amd")

    # Integrated-only / virtual / software adapters -> clean (None, None, None)
    assert _select_best_dxgi_adapter([adapters[0], adapters[1], adapters[3]]) == (None, None, None)


def test_vulkaninfo_summary_and_linux_drm_sysfs_and_apple_silicon_probing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. vulkaninfo --summary without memoryHeaps picks discrete GPU over integrated/CPU
    vk_summary_no_heaps = """
Devices:
========
GPU0:
        apiVersion         = 1.3.280
        vendorID           = 0x8086
        deviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
        deviceName         = Intel(R) Arc(TM) Graphics
GPU1:
        apiVersion         = 1.3.296
        vendorID           = 0x1002
        deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
        deviceName         = AMD Radeon RX 7600M XT
GPU2:
        vendorID           = 0x10005
        deviceType         = PHYSICAL_DEVICE_TYPE_CPU
        deviceName         = llvmpipe
"""
    assert _parse_vulkaninfo_summary(vk_summary_no_heaps) == ("AMD Radeon RX 7600M XT", None, "amd")

    # 2. vulkaninfo with memoryHeaps extracts exact DEVICE_LOCAL GiB
    vk_with_heaps = """
GPU0:
        vendorID           = 0x1002
        deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
        deviceName         = AMD Radeon RX 7900 XTX
        memoryHeaps: count = 2
                memoryHeaps[0]:
                        size = 25769803776 (0x600000000) (24.00 GiB)
                        flags: count = 1
                                MEMORY_HEAP_DEVICE_LOCAL_BIT
                memoryHeaps[1]:
                        size = 34359738368 (0x800000000) (32.00 GiB)
                        flags: None
        memoryTypes: count = 1
"""
    assert _parse_vulkaninfo_summary(vk_with_heaps) == ("AMD Radeon RX 7900 XTX", 24.0, "amd")

    # 3. Mocked Linux /sys/class/drm sysfs probing (amdgpu 64-bit bytes, ignores <512 MiB & connectors)
    drm_dir = tmp_path / "drm"
    (drm_dir / "card0-DP-1" / "device").mkdir(parents=True)
    (drm_dir / "card0-DP-1" / "device" / "mem_info_vram_total").write_text(str(16 * 1024**3), encoding="utf-8")

    # Integrated card0 (< 512 MiB) -> ignored
    (drm_dir / "card0" / "device").mkdir(parents=True)
    (drm_dir / "card0" / "device" / "vendor").write_text("0x8086\n", encoding="utf-8")
    (drm_dir / "card0" / "device" / "mem_info_vram_total").write_text(str(128 * 1024 * 1024), encoding="utf-8")

    # Discrete AMD card1 (8 GB exact 64-bit bytes)
    (drm_dir / "card1" / "device").mkdir(parents=True)
    (drm_dir / "card1" / "device" / "vendor").write_text("0x1002\n", encoding="utf-8")
    (drm_dir / "card1" / "device" / "device").write_text("0x7480\n", encoding="utf-8")
    (drm_dir / "card1" / "device" / "mem_info_vram_total").write_text("8573157376\n", encoding="utf-8")

    drm_name, drm_vram, drm_vendor = _probe_linux_drm_gpu(drm_root=drm_dir)
    assert drm_name == "AMD GPU (0x7480)"
    assert drm_vram == 7.98
    assert drm_vendor == "amd"
    assert _probe_linux_drm_gpu(drm_root=tmp_path / "missing_drm") == (None, None, None)

    # 4. _probe_vulkan_gpu pairs vulkaninfo --summary name with Linux sysfs VRAM
    monkeypatch.setattr("asr.env.shutil.which", lambda name: "/usr/bin/vulkaninfo" if name == "vulkaninfo" else None)
    monkeypatch.setattr(
        "asr.env.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess(["vulkaninfo"], 0, stdout=vk_summary_no_heaps, stderr=""),
    )
    monkeypatch.setattr(
        "asr.env._probe_linux_drm_gpu",
        lambda drm_root=drm_dir, preferred_vendor=None: _probe_linux_drm_gpu(
            drm_root=drm_dir, preferred_vendor=preferred_vendor
        ),
    )
    assert _probe_vulkan_gpu("Linux") == ("AMD Radeon RX 7600M XT", 7.98, "amd")

    # 5. Apple Silicon (Darwin + arm64) returns gpu_vendor="apple"
    monkeypatch.setattr("asr.env._probe_nvidia_gpu", lambda timeout=3.0: (None, None))
    assert _probe_gpu("Darwin", "arm64") == ("Apple Silicon (Metal)", None, "apple")


# ---------------------------------------------------------------------------
# 2. Pure-Python Cross-Platform Model Downloader (`asr.models_dl`)
# ---------------------------------------------------------------------------


def test_download_models_dry_run_auto_quant_and_canonical_assets(tmp_path: Path) -> None:
    models_dir = tmp_path / "models_dry"

    # 8 GB GPU -> auto resolves to IQ4_XS; touches zero files/directories
    env_8gb = EnvReport(
        mode="draft_only",
        workspace_dir=str(tmp_path),
        physanchor_toml=None,
        physanchor_cli_installed=False,
        physanchor_cli_path=None,
        physanchor_version=None,
        server_url="http://127.0.0.1:8080",
        server_reachable=False,
        recommended_backend="local_gpu_8gb",
        recommended_quant="IQ4_XS",
        recommended_preset="8gb",
    )
    rep = download_models(models_dir, quant="auto", dry_run=True, env_report=env_8gb)

    assert rep.dry_run is True
    assert rep.resolved_quant == "IQ4_XS"
    assert not models_dir.exists()
    assert len(rep.items) == 3

    by_asset = {item.asset: item for item in rep.items}
    assert by_asset["prl"].status == "dry_run"
    assert by_asset["prl"].expected_sha256 == PRL_LORA_SHA256
    assert by_asset["prl"].url.endswith("/v5.5.0/comet-4.1-prelude-f16.gguf")
    assert Path(by_asset["prl"].target_path) == models_dir / "loras" / "comet-4.1-prelude-f16.gguf"

    assert by_asset["prb_prx"].expected_sha256 == PRB_LORA_SHA256
    assert by_asset["prb_prx"].url.endswith("/v5.5.0/comet-4.1-fugue-f16.gguf")
    assert Path(by_asset["prb_prx"].target_path) == models_dir / "loras" / "comet-4.1-fugue-f16.gguf"

    assert by_asset["base"].quant == "IQ4_XS"
    assert by_asset["base"].url == "https://huggingface.co/Xylolabs/gemma-4-12B-GGUF/resolve/main/gemma-4-12B-IQ4_XS.gguf"
    assert "-it" not in by_asset["base"].url
    assert Path(by_asset["base"].target_path) == models_dir / "base.gguf"


def test_download_models_streaming_sha256_skip_force_and_mismatch_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prl_bytes = b"GGUF-COMET-4.0-L-12B-PAYLOAD"
    prb_bytes = b"GGUF-COMET-4.0-B-12B-PAYLOAD"
    base_bytes = b"GGUF-GEMMA-4-12B-BASE-PAYLOAD-Q4_K_M"
    prl_sha = hashlib.sha256(prl_bytes).hexdigest()
    prb_sha = hashlib.sha256(prb_bytes).hexdigest()

    monkeypatch.setattr(
        asr_models_dl,
        "LORA_ASSETS",
        (
            {
                "asset": "prl",
                "filename": "comet-4.1-prelude-f16.gguf",
                "url": "https://example.test/comet-4.1-prelude-f16.gguf",
                "sha256": prl_sha,
            },
            {
                "asset": "prb_prx",
                "filename": "comet-4.1-fugue-f16.gguf",
                "url": "https://example.test/comet-4.1-fugue-f16.gguf",
                "sha256": prb_sha,
            },
        ),
    )

    requests_seen: list[str] = []
    corrupt_prl = {"flag": False}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requests_seen.append(url)
        if url.endswith("comet-4.1-prelude-f16.gguf"):
            body = b"CORRUPTED-BYTES" if corrupt_prl["flag"] else prl_bytes
            return httpx.Response(200, content=body, headers={"Content-Length": str(len(body))})
        if url.endswith("comet-4.1-fugue-f16.gguf"):
            return httpx.Response(200, content=prb_bytes, headers={"Content-Length": str(len(prb_bytes))})
        if url.endswith("gemma-4-12B-Q4_K_M.gguf"):
            return httpx.Response(200, content=base_bytes, headers={"Content-Length": str(len(base_bytes))})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    progress_events: list[tuple[str, int, int | None]] = []

    models_dir = tmp_path / "models"
    rep1 = download_models(
        models_dir,
        quant="Q4_K_M",
        progress_cb=lambda asset, written, total: progress_events.append((asset, written, total)),
        transport=transport,
    )
    assert len(requests_seen) == 3
    assert all(item.status == "downloaded" for item in rep1.items)
    assert (models_dir / "loras" / "comet-4.1-prelude-f16.gguf").read_bytes() == prl_bytes
    assert (models_dir / "loras" / "comet-4.1-fugue-f16.gguf").read_bytes() == prb_bytes
    assert (models_dir / "base.gguf").read_bytes() == base_bytes
    # No stray .part files left behind
    assert list(models_dir.rglob("*.part")) == []
    assert len(progress_events) >= 3

    # Second run without --force skips all 3 with ZERO network calls
    requests_seen.clear()
    rep2 = download_models(models_dir, quant="Q4_K_M", transport=transport)
    assert requests_seen == []
    statuses = {item.asset: item.status for item in rep2.items}
    assert statuses == {
        "prl": "already_verified",
        "prb_prx": "already_verified",
        "base": "already_exists",
    }

    # --force re-downloads all 3
    rep3 = download_models(models_dir, quant="Q4_K_M", force=True, transport=transport)
    assert len(requests_seen) == 3
    assert all(item.status == "downloaded" for item in rep3.items)

    # SHA-256 mismatch raises ValueError and deletes .part without creating target
    bad_dir = tmp_path / "models_bad"
    corrupt_prl["flag"] = True
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_models(bad_dir, quant="Q4_K_M", include_base=False, transport=transport)
    assert not (bad_dir / "loras" / "comet-4.1-prelude-f16.gguf").exists()
    assert list(bad_dir.rglob("*.part")) == []


# ---------------------------------------------------------------------------
# 3. Companion Onboarding Skill Installer (`asr.installer`)
# ---------------------------------------------------------------------------


def test_installer_installs_companion_setup_skill_and_respects_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_path = resolve_packaged_setup_skill_path()
    assert setup_path is not None and setup_path.is_file()

    # Wheel fallback when repo path is absent
    fake_packaged = tmp_path / "site-packages" / "asr" / "_data" / "SKILL_SETUP.md"
    fake_packaged.parent.mkdir(parents=True)
    fake_packaged.write_text("---\nname: stylus-setup\n---\n# Setup\n", encoding="utf-8")

    monkeypatch.setattr(asr_installer, "_REPO_SETUP_SKILL_PATH", tmp_path / "absent" / "SKILL.md")
    monkeypatch.setattr(asr_installer, "_PACKAGED_SETUP_SKILL_PATH", fake_packaged)
    assert resolve_packaged_setup_skill_path() == fake_packaged

    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    # Dry-run writes 0 files
    rep_dry = install_agent_integrations(
        agent="claude", scope="project", workspace=ws, home_dir=home, dry_run=True
    )
    assert list(ws.iterdir()) == []
    assert rep_dry.actions[0].skill_path == str(ws / ".claude" / "skills" / "stylus" / "SKILL.md")
    assert rep_dry.actions[0].extra_skill_paths == [
        str(ws / ".claude" / "skills" / "stylus-setup" / "SKILL.md")
    ]

    # Real install writes both stylus/SKILL.md and stylus-setup/SKILL.md side by side
    rep_real = install_agent_integrations(
        agent="claude,antigravity", scope="user", workspace=ws, home_dir=home
    )
    assert (home / ".claude" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (home / ".claude" / "skills" / "stylus-setup" / "SKILL.md").is_file()
    assert (home / ".gemini" / "config" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (home / ".gemini" / "config" / "skills" / "stylus-setup" / "SKILL.md").is_file()
    assert all(len(a.extra_skill_paths) == 1 for a in rep_real.actions)

    # Absent in both repo and wheel -> returns None gracefully
    monkeypatch.setattr(asr_installer, "_PACKAGED_SETUP_SKILL_PATH", tmp_path / "also_missing.md")
    assert resolve_packaged_setup_skill_path() is None


# ---------------------------------------------------------------------------
# 4. Interactive & Non-Interactive Setup Wizard (`asr.setup_wizard` & CLI)
# ---------------------------------------------------------------------------


def test_setup_wizard_interactive_local_gpu_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "paper_repo"
    models_dir = tmp_path / "models"
    (home / ".claude").mkdir(parents=True)
    ws.mkdir()

    prl_bytes = b"PRL-LORA-BYTES"
    prb_bytes = b"PRB-LORA-BYTES"
    base_bytes = b"BASE-GGUF-BYTES"
    monkeypatch.setattr(
        asr_models_dl,
        "LORA_ASSETS",
        (
            {
                "asset": "prl",
                "filename": "comet-4.1-prelude-f16.gguf",
                "url": "https://example.test/prl.gguf",
                "sha256": hashlib.sha256(prl_bytes).hexdigest(),
            },
            {
                "asset": "prb_prx",
                "filename": "comet-4.1-fugue-f16.gguf",
                "url": "https://example.test/prb.gguf",
                "sha256": hashlib.sha256(prb_bytes).hexdigest(),
            },
        ),
    )

    def _dl_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("prl.gguf"):
            return httpx.Response(200, content=prl_bytes)
        if u.endswith("prb.gguf"):
            return httpx.Response(200, content=prb_bytes)
        return httpx.Response(200, content=base_bytes)

    env_12gb = EnvReport(
        mode="draft_only",
        workspace_dir=str(ws),
        physanchor_toml=None,
        physanchor_cli_installed=False,
        physanchor_cli_path=None,
        physanchor_version=None,
        server_url="http://127.0.0.1:8080",
        server_reachable=False,
        platform_os="Linux",
        arch="x86_64",
        llama_server_path=None,
        llama_install_hint="Download prebuilt Linux tarball from ggml-org/llama.cpp/releases",
        gpu_name="NVIDIA GeForce RTX 4070",
        gpu_vram_gb=12.0,
        system_ram_gb=32.0,
        local_models={"base_gguf": False, "prl_lora": False, "prb_lora": False},
        phase1_ready=True,
        recommended_backend="local_gpu_12gb",
        recommended_quant="Q4_K_M",
        recommended_preset="12gb",
    )

    # Drive interactive prompts:
    # 1. Agent selection: "1,2" (antigravity, claude)
    # 2. Scope: "project"
    # 3. MCP: "y"
    # 4. Backend: "1" (local)
    # 5. Download now: "y"
    answers = iter(["1,2", "project", "y", "1", "y"])
    echoed: list[str] = []

    report = run_setup_wizard(
        interactive=True,
        workspace=ws,
        models_dir=models_dir,
        home_dir=home,
        env_report=env_12gb,
        prompt_fn=lambda _p: next(answers),
        echo_fn=echoed.append,
        transport=httpx.MockTransport(_dl_handler),
    )

    transcript = "\n".join(echoed)
    assert "Phase 1 Whole-Manuscript Review works immediately with 0 GPU!" in transcript
    assert "1. local" in transcript and "[Recommended]" in transcript
    assert "agy plugin install https://github.com/Misaka16384/stylus" in transcript
    assert "claude plugin marketplace add Misaka16384/stylus" in transcript
    assert "Open your agent and run /stylus or /stylus-setup" in transcript

    assert report.selected_agents == ["antigravity", "claude"]
    assert report.scope == "project"
    assert report.with_mcp is True
    assert report.selected_backend == "local"
    assert report.resolved_quant == "Q4_K_M"
    assert report.recommended_preset == "12gb"
    assert report.agent_install is not None
    assert report.model_download is not None
    assert (ws / ".claude" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (ws / ".claude" / "skills" / "stylus-setup" / "SKILL.md").is_file()
    assert (ws / ".mcp.json").is_file()
    assert (ws / ".agents" / "mcp_config.json").is_file()
    assert (models_dir / "base.gguf").read_bytes() == base_bytes
    assert (models_dir / "loras" / "comet-4.1-prelude-f16.gguf").read_bytes() == prl_bytes
    assert any("stylus serve" in s for s in report.next_steps)
    assert any("stylus serve-cmd --preset 12gb" in s for s in report.next_steps)
    assert report.user_config_path is not None
    assert Path(report.user_config_path).is_file()


def test_setup_wizard_interactive_colab_and_skip_phase1_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    monkeypatch.setattr(
        "asr.colab.preflight_colab_cli",
        lambda: {
            "colab_cli_path": None,
            "authenticated": False,
            "usage": "",
            "error": "`colab` CLI not found on PATH.",
        },
    )

    env_cpu = EnvReport(
        mode="draft_only",
        workspace_dir=str(ws),
        physanchor_toml=None,
        physanchor_cli_installed=False,
        physanchor_cli_path=None,
        physanchor_version=None,
        server_url="http://127.0.0.1:8080",
        server_reachable=False,
        platform_os="Linux",
        arch="x86_64",
        llama_server_path=None,
        colab_cli_path=None,
        system_ram_gb=16.0,
        local_models={"base_gguf": False, "prl_lora": False, "prb_lora": False},
        phase1_ready=True,
        recommended_backend="colab_or_hf_space",
        recommended_quant="IQ4_XS",
        recommended_preset="cpu",
    )

    # Scenario A: skip agents + choose colab (option 2)
    ans_colab = iter(["skip", "2"])
    out_colab: list[str] = []
    rep_colab = run_setup_wizard(
        interactive=True,
        workspace=ws,
        home_dir=home,
        env_report=env_cpu,
        prompt_fn=lambda _p: next(ans_colab),
        echo_fn=out_colab.append,
    )
    assert rep_colab.selected_agents == []
    assert rep_colab.agent_install is None
    assert rep_colab.selected_backend == "colab"
    assert any("google-colab-cli" in s for s in rep_colab.next_steps)
    assert any("stylus colab-serve start --gpu T4" in s for s in rep_colab.next_steps)
    assert any("stylus colab-serve stop" in s for s in rep_colab.next_steps)

    # Scenario B: invalid input retries cleanly -> picks phase1_only (option 4)
    ans_p1 = iter(["not_valid_agent", "skip", "99", "4"])
    out_p1: list[str] = []
    rep_p1 = run_setup_wizard(
        interactive=True,
        workspace=ws,
        home_dir=home,
        env_report=env_cpu,
        prompt_fn=lambda _p: next(ans_p1),
        echo_fn=out_p1.append,
    )
    assert rep_p1.selected_backend == "phase1_only"
    assert any("stylus scan-paper" in s for s in rep_p1.next_steps)


def test_cli_setup_and_download_models_non_interactive_json_human_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "cli_home"
    ws = tmp_path / "cli_ws"
    fake_home.mkdir()
    ws.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))

    # 1. `stylus setup --non-interactive --dry-run --json` writes zero files
    res_setup_json = runner.invoke(
        app,
        [
            "setup",
            "--non-interactive",
            "--agent",
            "cursor",
            "--scope",
            "project",
            "--workspace",
            str(ws),
            "--backend",
            "hf_space",
            "--dry-run",
            "--json",
        ],
    )
    assert res_setup_json.exit_code == 0, res_setup_json.output
    data = json.loads(res_setup_json.output)
    assert data["interactive"] is False
    assert data["dry_run"] is True
    assert data["selected_agents"] == ["cursor"]
    assert data["selected_backend"] == "hf_space"
    assert data["with_mcp"] is True
    assert data["user_config_path"] is None
    assert list(ws.iterdir()) == []

    # 2. Real non-interactive human run installs skill + setup skill + MCP config
    res_setup_human = runner.invoke(
        app,
        [
            "setup",
            "--non-interactive",
            "--agent",
            "cursor",
            "--scope",
            "project",
            "--workspace",
            str(ws),
            "--backend",
            "phase1_only",
            "--with-mcp",
            "--no-json",
        ],
    )
    assert res_setup_human.exit_code == 0, res_setup_human.output
    assert "Phase 1 Whole-Manuscript Review: ready immediately (0 GPU)" in res_setup_human.output
    assert "Open your agent and run /stylus or /stylus-setup" in res_setup_human.output
    assert (ws / ".cursor" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (ws / ".cursor" / "skills" / "stylus-setup" / "SKILL.md").is_file()
    assert (ws / ".cursor" / "mcp.json").is_file()

    # 3. `stylus download-models --dry-run --json` & `--no-json`
    dl_dir = tmp_path / "dl_dry"
    res_dl_json = runner.invoke(
        app,
        ["download-models", "--models-dir", str(dl_dir), "--quant", "Q4_K_M", "--dry-run", "--json"],
    )
    assert res_dl_json.exit_code == 0, res_dl_json.output
    dl_data = json.loads(res_dl_json.output)
    assert dl_data["dry_run"] is True
    assert dl_data["resolved_quant"] == "Q4_K_M"
    assert len(dl_data["items"]) == 3
    assert not dl_dir.exists()

    res_dl_human = runner.invoke(
        app,
        ["download-models", "--models-dir", str(dl_dir), "--quant", "IQ4_XS", "--dry-run", "--no-json"],
    )
    assert res_dl_human.exit_code == 0, res_dl_human.output
    assert "DRY RUN" in res_dl_human.output
    assert "gemma-4-12B-IQ4_XS.gguf" in res_dl_human.output

    # 4. Invalid CLI flags exit cleanly with code 2 (no traceback)
    for bad_args in [
        ["setup", "--backend", "quantum_tpu", "--non-interactive"],
        ["setup", "--quant", "FP8", "--non-interactive"],
        ["setup", "--scope", "global", "--non-interactive"],
        ["setup", "--agent", "skip,claude", "--non-interactive"],
        ["download-models", "--quant", "INT2", "--dry-run"],
    ]:
        res_bad = runner.invoke(app, bad_args)
        assert res_bad.exit_code == 2, f"args={bad_args} output={res_bad.output}"
        assert "Error:" in res_bad.output
        assert "Traceback" not in res_bad.output


def test_setup_skips_duplicate_when_antigravity_native_plugin_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    ws = tmp_path / "paper_ws"
    ws.mkdir()

    # Simulate an existing Antigravity native plugin installation at user scope
    native_plugin_dir = fake_home / ".gemini" / "config" / "plugins" / "stylus"
    native_plugin_dir.mkdir(parents=True)
    (native_plugin_dir / "plugin.json").write_text('{"name":"stylus","version":"5.0.0"}\n', encoding="utf-8")

    # 1. Interactive setup wizard displays native plugin status in Step 1 & Step 3 recap,
    #    skips duplicate loose skill/MCP, and proceeds cleanly to Phase-2 AMD Vulkan setup
    env_amd_8gb = EnvReport(
        mode="draft_only",
        workspace_dir=str(ws),
        physanchor_toml=None,
        physanchor_cli_installed=False,
        physanchor_cli_path=None,
        physanchor_version=None,
        server_url="http://127.0.0.1:8080",
        server_reachable=False,
        platform_os="Windows",
        arch="AMD64",
        llama_server_path=None,
        hardware_backend_hint="Windows -> Vulkan (AMD discrete GPU detected; win-vulkan-x64)",
        llama_install_hint="Download the prebuilt Vulkan release (`win-vulkan-x64`) from https://github.com/ggml-org/llama.cpp/releases",
        gpu_name="AMD Radeon RX 7600M XT",
        gpu_vram_gb=7.98,
        gpu_vendor="amd",
        system_ram_gb=32.0,
        local_models={"base_gguf": False, "prl_lora": False, "prb_lora": False},
        phase1_ready=True,
        recommended_backend="local_gpu_8gb",
        recommended_quant="IQ4_XS",
        recommended_preset="8gb",
    )

    answers = iter(["auto", "user", "y", "1", "n"])
    echoed: list[str] = []
    rep_interactive = run_setup_wizard(
        interactive=True,
        workspace=ws,
        home_dir=fake_home,
        env_report=env_amd_8gb,
        prompt_fn=lambda _p: next(answers),
        echo_fn=echoed.append,
    )
    transcript = "\n".join(echoed)
    expected_notice = (
        f"already managed by native plugin at {native_plugin_dir} — skipping duplicate loose skill/MCP"
    )
    assert transcript.count(expected_notice) >= 2  # Once in Step 1, once in Step 3 recap
    assert "Vulkan" in transcript
    assert "win-vulkan-x64" in transcript
    assert rep_interactive.selected_agents == ["antigravity"]
    assert rep_interactive.selected_backend == "local"
    assert rep_interactive.resolved_quant == "IQ4_XS"
    assert rep_interactive.recommended_preset == "8gb"
    assert rep_interactive.agent_install is not None
    action = rep_interactive.agent_install["actions"][0]
    assert action["skill_status"] == "managed_by_native_plugin"
    assert action["mcp_status"] == "managed_by_native_plugin"
    assert action["native_plugin_path"] == str(native_plugin_dir)
    assert not (fake_home / ".gemini" / "config" / "skills" / "stylus" / "SKILL.md").exists()
    assert not (fake_home / ".gemini" / "config" / "mcp_config.json").exists()

    # 2. Non-interactive CLI `stylus setup` reports managed_by_native_plugin cleanly in JSON & human modes
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    res_json = runner.invoke(
        app,
        [
            "setup",
            "--non-interactive",
            "--agent",
            "antigravity",
            "--scope",
            "user",
            "--backend",
            "phase1_only",
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    act_json = payload["agent_install"]["actions"][0]
    assert act_json["skill_status"] == "managed_by_native_plugin"
    assert act_json["mcp_status"] == "managed_by_native_plugin"
    assert act_json["native_plugin_path"] == str(native_plugin_dir)
    assert not (fake_home / ".gemini" / "config" / "mcp_config.json").exists()

    res_human = runner.invoke(
        app,
        [
            "setup",
            "--non-interactive",
            "--agent",
            "antigravity",
            "--scope",
            "user",
            "--backend",
            "phase1_only",
            "--no-json",
        ],
    )
    assert res_human.exit_code == 0, res_human.output
    assert expected_notice in res_human.output

    # 3. `--force` overrides native plugin guard and installs loose files cleanly
    res_force = runner.invoke(
        app,
        [
            "setup",
            "--non-interactive",
            "--agent",
            "antigravity",
            "--scope",
            "user",
            "--backend",
            "phase1_only",
            "--force",
            "--json",
        ],
    )
    assert res_force.exit_code == 0, res_force.output
    forced_payload = json.loads(res_force.output)
    assert forced_payload["agent_install"]["actions"][0]["skill_status"] == "installed"
    assert forced_payload["agent_install"]["actions"][0]["mcp_status"] == "created"
    assert (fake_home / ".gemini" / "config" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (fake_home / ".gemini" / "config" / "mcp_config.json").is_file()


# ---------------------------------------------------------------------------
# 5. P0-2: Windows 8 GB VRAM Reserve & Dual-LoRA Live `llama-server` Probe
# ---------------------------------------------------------------------------


def test_windows_8gb_vram_reserve_and_bare_bench_conservative_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.backend import SERVE_PRESETS
    from asr.calibration import calibrate_local_serving, estimate_safe_ngl

    # 1) 8gb preset defaults conservatively to ngl=36
    assert SERVE_PRESETS["8gb"]["n_gpu_layers"] == 36

    # 2) Windows 8 GB VRAM heuristic deducts extra 700 MiB reserve vs Linux 8 GB & stays <= 36
    est_win = estimate_safe_ngl(None, 7355, is_windows=True, total_vram_mib=8176, preset="8gb")
    est_win_no_extra = estimate_safe_ngl(
        None, 7355, is_windows=True, total_vram_mib=8176, preset="8gb", extra_reserve_mib=0.0
    )
    est_linux = estimate_safe_ngl(None, 7355, is_windows=False, total_vram_mib=8176, preset="8gb")
    assert est_win <= 36
    assert est_win < est_win_no_extra
    assert est_win < est_linux
    # Even with completely empty 8 GB VRAM on Windows, heuristic caps <= 36
    assert estimate_safe_ngl(None, 8100, is_windows=True, total_vram_mib=8176, preset="8gb") <= 36

    # 3) Bare `llama-bench` with no cliff up to 42 (raw bench_ngl=39) conservatively drops to <= 36
    bin_dir = tmp_path / "llama_bin"
    bin_dir.mkdir()
    fake_server = bin_dir / "llama-server.exe"
    fake_bench = bin_dir / "llama-bench.exe"
    fake_server.write_text("stub", encoding="utf-8")
    fake_bench.write_text("stub", encoding="utf-8")
    fake_base = tmp_path / "base.gguf"
    fake_base.write_bytes(b"GGUF-STUB")

    devices_stdout = (
        "Available devices:\n"
        "  Vulkan0: AMD Radeon RX 7600M XT (8176 MiB, 7355 MiB free) [uma: 0, rebar: 0]\n"
        "  Vulkan1: Intel(R) Arc(TM) Graphics (18015 MiB, 18015 MiB free) [uma: 1, rebar: 0]\n"
    )

    def _fake_bare_bench_no_cliff(cmd, **_kw):
        if "--list-devices" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=devices_stdout, stderr="")
        ngl = int(cmd[cmd.index("-ngl") + 1])
        # Reproduce real field log: bare llama-bench stays fast all the way to ngl=42
        curve = {33: (84.0, 13.5), 38: (95.0, 15.19), 42: (122.95, 15.23)}
        pp, tg = curve.get(ngl, (90.0, 14.0))
        payload = json.dumps(
            [
                {"n_gpu_layers": ngl, "n_prompt": 128, "n_gen": 0, "avg_ts": pp},
                {"n_gpu_layers": ngl, "n_prompt": 0, "n_gen": 32, "avg_ts": tg},
            ]
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")

    monkeypatch.setattr("asr.calibration.subprocess.run", _fake_bare_bench_no_cliff)
    res = calibrate_local_serving(
        base_gguf_path=fake_base,
        llama_server_bin=str(fake_server),
        run_bench=True,
        run_server_probe=False,
        is_windows=True,
    )
    assert res.method == "llama_bench"
    assert res.calibrated_ngl == 36
    assert res.cliff_detected_at is None


def test_dual_lora_llama_server_probe_stepdown_pass_and_guaranteed_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.calibration import _probe_single_llama_server_ngl, calibrate_local_serving

    bin_dir = tmp_path / "llama_bin"
    bin_dir.mkdir()
    fake_server = bin_dir / "llama-server.exe"
    fake_server.write_text("stub", encoding="utf-8")

    models_dir = tmp_path / "models"
    (models_dir / "loras").mkdir(parents=True)
    fake_base = models_dir / "base.gguf"
    prl_lora = models_dir / "loras" / "comet-4.1-prelude-f16.gguf"
    prb_lora = models_dir / "loras" / "comet-4.1-fugue-f16.gguf"
    fake_base.write_bytes(b"GGUF-BASE")
    prl_lora.write_bytes(b"GGUF-PRL")
    prb_lora.write_bytes(b"GGUF-PRB")

    devices_stdout = (
        "Available devices:\n"
        "  Vulkan0: AMD Radeon RX 7600M XT (8176 MiB, 7355 MiB free) [uma: 0, rebar: 0]\n"
    )
    monkeypatch.setattr(
        "asr.calibration.subprocess.run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=devices_stdout, stderr=""),
    )

    spawned_procs: list[object] = []
    spawned_cmds: list[list[str]] = []
    active_ngl_holder: dict[str, int] = {"ngl": 0}

    class _FakePopen:
        def __init__(self, cmd, **_kw) -> None:
            self.cmd = list(cmd)
            self.alive = True
            self.terminated = False
            self.killed = False
            self.waited = False
            spawned_cmds.append(self.cmd)
            spawned_procs.append(self)
            if "--n-gpu-layers" in self.cmd:
                active_ngl_holder["ngl"] = int(self.cmd[self.cmd.index("--n-gpu-layers") + 1])

        def poll(self) -> int | None:
            return None if self.alive else 0

        def terminate(self) -> None:
            self.terminated = True
            self.alive = False

        def kill(self) -> None:
            self.killed = True
            self.alive = False

        def wait(self, timeout: float | None = None) -> int:
            self.waited = True
            self.alive = False
            return 0

    monkeypatch.setattr("asr.calibration.subprocess.Popen", _FakePopen)

    # Scenario A: pp_tps < 35.0 at starting ngl=33 & 31 -> auto step-down by 2 layers until >= 35 passes!
    pp_by_ngl_slow = {
        33: (9.1, 3.0),
        31: (22.4, 3.3),
        29: (68.5, 4.1),
    }

    def _make_fake_client(pp_map: dict[int, tuple[float, float]], *, raise_on_comp: bool = False):
        class _FakeClient:
            def __init__(self, **_kw) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc) -> None:
                pass

            def get(self, url: str, **_kw) -> httpx.Response:
                assert url.endswith("/health")
                return httpx.Response(200, json={"status": "ok"})

            def post(self, url: str, json=None, **_kw) -> httpx.Response:
                assert url.endswith("/completion")
                if raise_on_comp:
                    raise httpx.ReadTimeout("simulated probe timeout")
                pp, tg = pp_map[active_ngl_holder["ngl"]]
                return httpx.Response(
                    200,
                    json={
                        "content": "Probed output.",
                        "timings": {
                            "prompt_per_second": pp,
                            "predicted_per_second": tg,
                        },
                    },
                )

        return _FakeClient

    monkeypatch.setattr("asr.calibration.httpx.Client", _make_fake_client(pp_by_ngl_slow))

    res_step = calibrate_local_serving(
        base_gguf_path=fake_base,
        llama_server_bin=str(fake_server),
        lora_paths=[prl_lora, prb_lora],
        run_bench=False,
        run_server_probe=True,
        is_windows=True,
    )
    assert res_step.method == "llama_server_probe"
    assert res_step.calibrated_ngl == 29
    assert res_step.cliff_detected_at == 33
    assert [p.n_gpu_layers for p in res_step.server_probe_points] == [33, 31, 29]
    assert [p.passed for p in res_step.server_probe_points] == [False, False, True]
    assert res_step.server_probe_points[-1].pp_tps == pytest.approx(68.5)
    assert len(spawned_procs) == 3
    assert all(p.terminated and p.waited for p in spawned_procs)
    # Verify exact dual-LoRA + 2-slot q8_0 flags on every spawned server
    for cmd in spawned_cmds:
        assert "--lora-init-without-apply" in cmd
        assert f"{prl_lora},{prb_lora}" in cmd
        assert "--parallel" in cmd and cmd[cmd.index("--parallel") + 1] == "2"
        assert "--ctx-size" in cmd and cmd[cmd.index("--ctx-size") + 1] == "2048"
        assert "--cache-type-k" in cmd and cmd[cmd.index("--cache-type-k") + 1] == "q8_0"
        assert "--cache-type-v" in cmd and cmd[cmd.index("--cache-type-v") + 1] == "q8_0"

    # Scenario B: Healthy pp_tps >= 50 passes immediately on attempt 1 with zero retries
    spawned_procs.clear()
    spawned_cmds.clear()
    monkeypatch.setattr("asr.calibration.httpx.Client", _make_fake_client({33: (76.2, 4.2)}))

    res_fast = calibrate_local_serving(
        base_gguf_path=fake_base,
        llama_server_bin=str(fake_server),
        lora_paths=[prl_lora, prb_lora],
        run_bench=False,
        run_server_probe=True,
        is_windows=True,
    )
    assert res_fast.method == "llama_server_probe"
    assert res_fast.calibrated_ngl == 33
    assert res_fast.cliff_detected_at is None
    assert len(res_fast.server_probe_points) == 1
    assert res_fast.server_probe_points[0].passed is True
    assert res_fast.server_probe_points[0].pp_tps == pytest.approx(76.2)
    assert len(spawned_procs) == 1
    assert spawned_procs[0].terminated and spawned_procs[0].waited

    # Scenario C: Timeout/error during /completion still guarantees subprocess termination in finally
    spawned_procs.clear()
    monkeypatch.setattr("asr.calibration.httpx.Client", _make_fake_client({}, raise_on_comp=True))
    out_err = _probe_single_llama_server_ngl(
        llama_server_bin=str(fake_server),
        base_gguf_path=fake_base,
        lora_paths=[prl_lora, prb_lora],
        n_gpu_layers=36,
        device_id="Vulkan0",
        backend="vulkan",
    )
    assert out_err is None
    assert len(spawned_procs) == 1
    assert spawned_procs[0].terminated and spawned_procs[0].waited


def test_setup_wizard_native_plugin_cli_install_and_failure_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`stylus setup` offers/invokes native plugin CLIs directly at user scope without writing loose duplicates."""
    home = tmp_path / "home"
    ws = tmp_path / "paper_ws"
    home.mkdir()
    ws.mkdir()

    env_phase1 = EnvReport(
        mode="draft_only",
        workspace_dir=str(ws),
        physanchor_toml=None,
        physanchor_cli_installed=False,
        physanchor_cli_path=None,
        physanchor_version=None,
        server_url="http://127.0.0.1:8080",
        server_reachable=False,
        platform_os="Windows",
        arch="AMD64",
        llama_server_path=None,
        colab_cli_path=None,
        system_ram_gb=32.0,
        local_models={"base_gguf": False, "prl_lora": False, "prb_lora": False},
        phase1_ready=True,
        recommended_backend="colab_or_hf_space",
        recommended_quant="IQ4_XS",
        recommended_preset="cpu",
    )

    monkeypatch.setattr(
        "asr.setup_wizard.detect_native_plugin_clis",
        lambda: {"agy": "/usr/bin/agy", "claude": None, "codex": None, "gemini": None},
    )

    # 1. Interactive user-scope install accepts native plugin manager (default Y) and skips loose files
    called_cmds: list[list[str]] = []

    def _ok_runner(argv: list[str]) -> tuple[int, str, str]:
        called_cmds.append(list(argv))
        return 0, "Installed stylus\n", ""

    # Prompts: agents="antigravity", scope="user", mcp="y", native_plugin="" (default Y), backend="4" (phase1_only)
    answers = iter(["antigravity", "user", "y", "", "4"])
    echoed: list[str] = []
    rep_int = run_setup_wizard(
        interactive=True,
        workspace=ws,
        home_dir=home,
        env_report=env_phase1,
        prompt_fn=lambda _p: next(answers),
        echo_fn=echoed.append,
        run_native_cmd=_ok_runner,
    )
    assert called_cmds == [["agy", "plugin", "install", "https://github.com/Misaka16384/stylus"]]
    assert len(rep_int.native_plugin_installs) == 1
    assert rep_int.native_plugin_installs[0]["status"] == "installed"
    assert rep_int.native_plugin_installs[0]["agent"] == "antigravity"
    assert rep_int.agent_install is None
    assert not (home / ".gemini" / "config" / "skills" / "stylus" / "SKILL.md").exists()
    assert not (home / ".gemini" / "config" / "mcp_config.json").exists()
    assert "native plugin (installed)" in "\n".join(echoed)

    # 2. Non-interactive `--native-plugin --dry-run` previews without executing or writing loose files
    called_cmds.clear()
    rep_dry = run_setup_wizard(
        interactive=False,
        agent="antigravity,cursor",
        scope="user",
        workspace=ws,
        backend="phase1_only",
        prefer_native_plugin=True,
        dry_run=True,
        home_dir=home,
        env_report=env_phase1,
        run_native_cmd=_ok_runner,
    )
    assert called_cmds == []
    assert len(rep_dry.native_plugin_installs) == 1
    assert rep_dry.native_plugin_installs[0]["status"] == "dry_run"
    assert rep_dry.agent_install is not None
    assert rep_dry.agent_install["resolved_agents"] == ["cursor"]

    # 3. Failed native plugin CLI reports clean failure without writing duplicate loose files
    def _fail_runner(argv: list[str]) -> tuple[int, str, str]:
        return 1, "", "rename failed: Access is denied"

    rep_fail = run_setup_wizard(
        interactive=False,
        agent="antigravity",
        scope="user",
        workspace=ws,
        backend="phase1_only",
        prefer_native_plugin=True,
        home_dir=home,
        env_report=env_phase1,
        run_native_cmd=_fail_runner,
    )
    assert len(rep_fail.native_plugin_installs) == 1
    assert rep_fail.native_plugin_installs[0]["status"] == "failed"
    assert "Access is denied" in rep_fail.native_plugin_installs[0]["detail"]
    assert rep_fail.agent_install is None
    assert not (home / ".gemini" / "config" / "skills" / "stylus" / "SKILL.md").exists()

    # 4. CLI `--native-plugin --dry-run --json` round-trip
    runner = CliRunner()
    monkeypatch.setattr("asr.setup_wizard.detect_environment", lambda *_a, **_kw: env_phase1)
    monkeypatch.setattr("asr.installer.Path.home", classmethod(lambda cls: home))
    monkeypatch.setattr("asr.setup_wizard.Path.home", classmethod(lambda cls: home))
    res_cli = runner.invoke(
        app,
        [
            "setup",
            "--non-interactive",
            "--native-plugin",
            "--agent",
            "antigravity",
            "--scope",
            "user",
            "--backend",
            "phase1_only",
            "--dry-run",
            "--json",
        ],
    )
    assert res_cli.exit_code == 0, res_cli.output
    data = json.loads(res_cli.output)
    assert len(data["native_plugin_installs"]) == 1
    assert data["native_plugin_installs"][0]["agent"] == "antigravity"
    assert data["native_plugin_installs"][0]["status"] == "dry_run"


