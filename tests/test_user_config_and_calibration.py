"""Comprehensive tests for Stylus v5.0.0 persistent user/plugin config,
dual-GPU `--device` pinning, WDDM swap-cliff calibration (`asr.calibration`),
`/releases?per_page=10` llama.cpp fetcher, and 1-command `stylus serve`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from asr import colab as asr_colab
from asr.backend import SERVE_PRESETS, build_llama_server_command, format_llama_server_shell
from asr.calibration import (
    BenchPoint,
    LlamaDevice,
    _pick_llama_release_asset,
    _select_calibrated_ngl_from_bench,
    calibrate_local_serving,
    estimate_safe_ngl,
    fetch_latest_llama_cpp_release,
    parse_llama_list_devices,
    select_best_discrete_device,
)
from asr.cli import app
from asr.config import load_config
from asr.env import EnvReport, detect_environment, format_environment_human
from asr.setup_wizard import run_setup_wizard
from asr.user_config import (
    CalibratedServingProfile,
    UserConfig,
    load_user_config,
    resolve_user_config_path,
    save_user_config,
)

runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_config_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "_isolated_stylus_cfg"))
    monkeypatch.delenv("PLUGIN_DATA", raising=False)


# ---------------------------------------------------------------------------
# 1. Persistent User / Plugin Configuration & Cross-Workspace Resolution
# ---------------------------------------------------------------------------


def test_user_config_resolution_priority_and_atomic_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.delenv("STYLUS_CONFIG_DIR", raising=False)
    monkeypatch.delenv("PLUGIN_DATA", raising=False)
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setattr("asr.user_config.platform.system", lambda: "Linux")

    # 1) Default POSIX platform path when no env vars or Antigravity plugin_data exist
    assert resolve_user_config_path(for_write=False, home_dir=fake_home) == (
        fake_home / ".config" / "stylus" / "config.json"
    )
    assert resolve_user_config_path(for_write=True, home_dir=fake_home) == (
        fake_home / ".config" / "stylus" / "config.json"
    )

    # 2) Windows %APPDATA%\stylus\config.json when APPDATA is set
    win_appdata = tmp_path / "AppData" / "Roaming"
    monkeypatch.setattr("asr.user_config.platform.system", lambda: "Windows")
    monkeypatch.setenv("APPDATA", str(win_appdata))
    assert resolve_user_config_path(for_write=False, home_dir=fake_home) == (
        win_appdata / "stylus" / "config.json"
    )
    assert resolve_user_config_path(for_write=True, home_dir=fake_home) == (
        win_appdata / "stylus" / "config.json"
    )

    # 3) Antigravity plugin_data dir takes precedence over platform dir on write (when root dir exists)
    #    and on read (when config.json exists)
    ag_root = fake_home / ".gemini" / "antigravity" / "plugin_data"
    ag_root.mkdir(parents=True)
    ag_cfg = ag_root / "stylus" / "config.json"
    assert resolve_user_config_path(for_write=True, home_dir=fake_home) == ag_cfg
    # Before file exists, read still falls back to platform path
    assert resolve_user_config_path(for_write=False, home_dir=fake_home) == (
        win_appdata / "stylus" / "config.json"
    )
    ag_cfg.parent.mkdir(parents=True, exist_ok=True)
    ag_cfg.write_text('{"preferred_backend": "local"}\n', encoding="utf-8")
    assert resolve_user_config_path(for_write=False, home_dir=fake_home) == ag_cfg

    # 4) PLUGIN_DATA beats Antigravity & platform paths
    plugin_data = tmp_path / "plugin_data_env"
    monkeypatch.setenv("PLUGIN_DATA", str(plugin_data))
    assert resolve_user_config_path(for_write=False, home_dir=fake_home) == plugin_data / "config.json"
    assert resolve_user_config_path(for_write=True, home_dir=fake_home) == plugin_data / "config.json"

    # 5) STYLUS_CONFIG_DIR beats PLUGIN_DATA
    stylus_dir = tmp_path / "stylus_cfg_env"
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(stylus_dir))
    assert resolve_user_config_path(for_write=False, home_dir=fake_home) == stylus_dir / "config.json"
    assert resolve_user_config_path(for_write=True, home_dir=fake_home) == stylus_dir / "config.json"

    # 6) Save & load round-trip + atomic write leaves no .tmp files
    cfg = UserConfig(
        models_dir=str(tmp_path / "shared_models"),
        base_model_gguf=str(tmp_path / "shared_models" / "base.gguf"),
        prl_lora_path=str(tmp_path / "shared_models" / "loras" / "comet-4.1-prelude-f16.gguf"),
        prb_lora_path=str(tmp_path / "shared_models" / "loras" / "comet-4.1-fugue-f16.gguf"),
        llama_server_path="/opt/llama/llama-server",
        preferred_backend="local",
        serving_profile=CalibratedServingProfile(
            preset="8gb",
            device="Vulkan0",
            n_gpu_layers=38,
            ctx_size=2048,
            parallel=2,
            host="127.0.0.1",
            port=8081,
        ),
        calibration_meta={"method": "llama_bench", "cliff_detected_at": 42},
    )
    saved = save_user_config(cfg)
    assert saved == stylus_dir / "config.json"
    assert saved.is_file()
    assert list(stylus_dir.glob("*.tmp")) == []

    loaded = load_user_config()
    assert loaded is not None
    assert loaded.preferred_backend == "local"
    assert loaded.serving_profile is not None
    assert loaded.serving_profile.device == "Vulkan0"
    assert loaded.serving_profile.n_gpu_layers == 38
    assert loaded.serving_profile.port == 8081

    # 7) Workspace override (.stylus.yaml) deep-merges cleanly without clobbering sibling keys
    ws = tmp_path / "my_paper"
    ws.mkdir()
    (ws / ".stylus.yaml").write_text(
        "serving_profile:\n  port: 8099\n",
        encoding="utf-8",
    )
    merged = load_user_config(workspace_dir=ws)
    assert merged is not None
    assert merged.serving_profile is not None
    assert merged.serving_profile.port == 8099
    assert merged.serving_profile.device == "Vulkan0"
    assert merged.serving_profile.n_gpu_layers == 38

    # 8) Corrupt JSON never crashes load_user_config
    saved.write_text("{corrupt-json", encoding="utf-8")
    assert load_user_config(workspace_dir=tmp_path) is None


def test_load_config_applies_user_config_only_on_default_and_cross_workspace_detect_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_root = tmp_path / "global_models"
    (models_root / "loras").mkdir(parents=True)
    base_gguf = models_root / "base.gguf"
    prl_lora = models_root / "loras" / "comet-4.1-prelude-f16.gguf"
    prb_lora = models_root / "loras" / "comet-4.1-fugue-f16.gguf"
    base_gguf.write_bytes(b"GGUF-BASE")
    prl_lora.write_bytes(b"GGUF-PRL")
    prb_lora.write_bytes(b"GGUF-PRB")

    save_user_config(
        UserConfig(
            models_dir=str(models_root),
            base_model_gguf=str(base_gguf),
            prl_lora_path=str(prl_lora),
            prb_lora_path=str(prb_lora),
            preferred_backend="local",
            serving_profile=CalibratedServingProfile(
                preset="8gb",
                device="Vulkan0",
                n_gpu_layers=38,
                ctx_size=2048,
                parallel=2,
                host="127.0.0.1",
                port=8085,
            ),
        )
    )

    # Empty paper workspace completely separate from models_root
    empty_paper_ws = tmp_path / "other_paper_repo"
    empty_paper_ws.mkdir()
    monkeypatch.chdir(empty_paper_ws)

    # 1) Default load_config() applies persisted absolute paths + port + parallel_slots + ctx_size
    cfg_default = load_config()
    assert cfg_default.serving.base_model_gguf == str(base_gguf)
    assert cfg_default.styles["prl"].lora_path == str(prl_lora)
    assert cfg_default.styles["prb_prx"].lora_path == str(prb_lora)
    assert cfg_default.serving.base_url == "http://127.0.0.1:8085"
    assert cfg_default.serving.parallel_slots == 2
    assert cfg_default.serving.ctx_size == 2048

    # 2) Explicit config_path OR apply_user_config=False MUST NOT be mutated
    repo_styles = Path(__file__).resolve().parents[1] / "configs" / "styles.yaml"
    cfg_explicit = load_config(repo_styles)
    assert cfg_explicit.serving.base_model_gguf == "models/base.gguf"
    assert cfg_explicit.serving.base_url == "http://127.0.0.1:8080"
    assert cfg_explicit.serving.parallel_slots == 4
    assert cfg_explicit.serving.timeout_seconds == 240.0

    cfg_optout = load_config(apply_user_config=False)
    assert cfg_optout.serving.base_model_gguf == "models/base.gguf"

    # 3) detect_environment in empty paper workspace sees local_models={true, true, true}
    monkeypatch.setattr("asr.env._probe_gpu", lambda *_a, **_kw: ("AMD Radeon RX 7600M XT", 7.98, "amd"))
    monkeypatch.setattr("asr.env._probe_system_ram_gb", lambda *_a, **_kw: 32.0)
    monkeypatch.setattr("asr.env.detect_colab_cli", lambda: None)
    monkeypatch.setattr(
        "asr.env.shutil.which",
        lambda name: "/opt/llama/llama-server" if name == "llama-server" else None,
    )
    monkeypatch.setattr(
        "asr.env.list_llama_devices",
        lambda _bin, timeout=3.0: [
            LlamaDevice("Vulkan0", "vulkan", "AMD Radeon RX 7600M XT", 8176, 7355, uma=False, rebar=False, vendor="amd"),
            LlamaDevice("Vulkan1", "vulkan", "Intel(R) Arc(TM) Graphics", 18015, 18015, uma=True, rebar=False, vendor="intel"),
        ],
    )

    rep = detect_environment(empty_paper_ws, check_server=False)
    assert rep.local_models == {"base_gguf": True, "prl_lora": True, "prb_lora": True}
    assert rep.user_config_path is not None
    assert rep.calibrated_device == "Vulkan0"
    assert rep.calibrated_ngl == 38
    assert rep.preferred_backend == "local"
    assert len(rep.llama_devices) == 2
    assert rep.llama_devices[0]["device_id"] == "Vulkan0"

    human = format_environment_human(rep, check_server=False)
    assert "base_gguf=present, prl_lora=present, prb_lora=present" in human
    assert "device=Vulkan0, ngl=38" in human
    assert "Vulkan0 (AMD Radeon RX 7600M XT, 7355 MiB free)" in human


# ---------------------------------------------------------------------------
# 2. Active Device Enumeration & Dual-GPU Selection (`asr.calibration`)
# ---------------------------------------------------------------------------


def test_parse_llama_list_devices_and_dual_gpu_discrete_selection() -> None:
    # Exact Windows dual-GPU laptop output with [uma: 0/1, rebar: 0] suffix
    dual_gpu_with_uma = """
Available devices:
  Vulkan0: AMD Radeon RX 7600M XT (8176 MiB, 7355 MiB free) [uma: 0, rebar: 0]
  Vulkan1: Intel(R) Arc(TM) Graphics (18015 MiB, 18015 MiB free) [uma: 1, rebar: 0]
"""
    devices = parse_llama_list_devices(dual_gpu_with_uma)
    assert len(devices) == 2
    assert devices[0].device_id == "Vulkan0"
    assert devices[0].backend == "vulkan"
    assert devices[0].name == "AMD Radeon RX 7600M XT"
    assert devices[0].total_vram_mib == 8176
    assert devices[0].free_vram_mib == 7355
    assert devices[0].uma is False
    assert devices[0].rebar is False
    assert devices[0].vendor == "amd"
    assert devices[1].device_id == "Vulkan1"
    assert devices[1].uma is True

    best = select_best_discrete_device(devices)
    assert best is not None
    assert best.device_id == "Vulkan0"

    # Also handles output WITHOUT [uma: ...] suffix (ggml_vulkan init log OR pure name heuristic)
    dual_gpu_no_brackets = """
ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = AMD Radeon RX 7600M XT (AMD proprietary driver) | uma: 0 | fp16: 1
ggml_vulkan: 1 = Intel(R) Arc(TM) Graphics (Intel Corporation) | uma: 1 | fp16: 1
Available devices:
  Vulkan0: AMD Radeon RX 7600M XT (8176 MiB, 7355 MiB free)
  Vulkan1: Intel(R) Arc(TM) Graphics (18015 MiB, 18015 MiB free)
"""
    devs_log = parse_llama_list_devices(dual_gpu_no_brackets)
    assert devs_log[0].uma is False and devs_log[1].uma is True
    assert select_best_discrete_device(devs_log).device_id == "Vulkan0"

    # Pure name heuristic when neither brackets nor ggml_vulkan log lines are present
    dual_gpu_bare = """
  Vulkan0: AMD Radeon RX 7600M XT (8176 MiB, 7355 MiB free)
  Vulkan1: Intel(R) Arc(TM) Graphics (18015 MiB, 18015 MiB free)
"""
    devs_bare = parse_llama_list_devices(dual_gpu_bare)
    assert devs_bare[0].uma is None and devs_bare[1].uma is None
    assert select_best_discrete_device(devs_bare).device_id == "Vulkan0"

    # Discrete Intel Arc A770 + multi-GPU CUDA picks highest free VRAM discrete GPU
    multi_cuda = parse_llama_list_devices(
        "  CUDA0: NVIDIA GeForce RTX 3070 (8192 MiB, 7500 MiB free)\n"
        "  CUDA1: NVIDIA GeForce RTX 4090 (24564 MiB, 23800 MiB free)\n"
    )
    assert select_best_discrete_device(multi_cuda).device_id == "CUDA1"

    arc_discrete = parse_llama_list_devices(
        "  SYCL0: Intel(R) Arc(TM) A770 Graphics (16384 MiB, 15800 MiB free)\n"
        "  Vulkan1: Intel(R) UHD Graphics 770 (16384 MiB, 16000 MiB free)\n"
    )
    assert select_best_discrete_device(arc_discrete).device_id == "SYCL0"

    # Integrated-only + CPU/software -> returns None
    igpu_only = parse_llama_list_devices(
        "  Vulkan0: Intel(R) Arc(TM) Graphics (18015 MiB, 18015 MiB free) [uma: 1, rebar: 0]\n"
        "  Vulkan1: llvmpipe (LLVM 17.0.6, 256 bits) (32768 MiB, 32768 MiB free)\n"
    )
    assert select_best_discrete_device(igpu_only) is None


# ---------------------------------------------------------------------------
# 3. WDDM Swap Cliff Heuristic & `llama-bench` Micro-Calibration
# ---------------------------------------------------------------------------


def test_estimate_safe_ngl_and_rx7600m_xt_empirical_wddm_cliff_curve(tmp_path: Path) -> None:
    # 1) SERVE_PRESETS["8gb"] defaults to WDDM-safe ngl=36 (dual-LoRA + 2-slot q8_0 KV headroom)
    assert SERVE_PRESETS["8gb"]["n_gpu_layers"] == 36
    assert SERVE_PRESETS["12gb"]["n_gpu_layers"] == 99
    assert SERVE_PRESETS["default"]["n_gpu_layers"] == 99
    assert SERVE_PRESETS["apple-16gb"]["n_gpu_layers"] == 99
    assert SERVE_PRESETS["cpu"]["n_gpu_layers"] == 0

    # 2) estimate_safe_ngl on RX 7600M XT Windows (7355 MiB free) deducts extra 700 MiB reserve -> 33 (<= 36)
    est_win_8gb = estimate_safe_ngl(None, 7355, is_windows=True)
    assert 30 <= est_win_8gb <= 36
    assert est_win_8gb == 33

    # 3) Comfortable 12 GB+ free VRAM returns 99
    assert estimate_safe_ngl(None, 10_000, is_windows=True) == 99
    # Simulate Q4_K_M file (~6.87 GiB = 7035 MiB) via sparse file
    q4_stub = tmp_path / "gemma-4-12B-Q4_K_M.gguf"
    with q4_stub.open("wb") as fh:
        fh.truncate(int(6.87 * 1024 * 1024 * 1024))
    assert estimate_safe_ngl(q4_stub, 11_500, is_windows=True) == 99
    assert estimate_safe_ngl(q4_stub, 7355, is_windows=True) < est_win_8gb

    # 4) Low VRAM clamps cleanly to >= 16
    assert estimate_safe_ngl(None, 2048, is_windows=True) == 16

    # 5) Exact empirical RX 7600M XT WDDM swap cliff curve: 36, 38, 41 -> cliff at 42, 48, 99
    rx7600m_cliff_points = [
        BenchPoint(n_gpu_layers=36, pp_tps=96.0, tg_tps=11.4),
        BenchPoint(n_gpu_layers=38, pp_tps=112.0, tg_tps=13.2),
        BenchPoint(n_gpu_layers=41, pp_tps=126.0, tg_tps=14.8),  # highest pre-cliff peak
        BenchPoint(n_gpu_layers=42, pp_tps=48.0, tg_tps=5.2),    # WDDM swap cliff! (>60% drop)
        BenchPoint(n_gpu_layers=48, pp_tps=22.0, tg_tps=2.6),
        BenchPoint(n_gpu_layers=99, pp_tps=16.5, tg_tps=1.9),    # 7.6x collapse
    ]
    selected_ngl = _select_calibrated_ngl_from_bench(rx7600m_cliff_points, lora_layer_headroom=3)
    assert selected_ngl == 38  # 41 - 3 LoRA/KV headroom, avoiding the 42+ WDDM cliff!

    # 6) 12 GB GPU with no cliff up to 99 stays at 99 (no headroom subtracted)
    no_cliff_points = [
        {"n_gpu_layers": 44, "pp_tps": 310.0, "tg_tps": 28.5},
        {"n_gpu_layers": 99, "pp_tps": 355.0, "tg_tps": 34.0},
    ]
    assert _select_calibrated_ngl_from_bench(no_cliff_points, lora_layer_headroom=3) == 99
    assert _select_calibrated_ngl_from_bench([]) is None


def test_calibrate_local_serving_bench_and_heuristic_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "llama_bin"
    bin_dir.mkdir()
    fake_server = bin_dir / "llama-server"
    fake_bench = bin_dir / "llama-bench"
    fake_server.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bench.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_base = tmp_path / "base.gguf"
    fake_base.write_bytes(b"GGUF-STUB")

    devices_stdout = (
        "Available devices:\n"
        "  Vulkan0: AMD Radeon RX 7600M XT (8176 MiB, 7355 MiB free) [uma: 0, rebar: 0]\n"
        "  Vulkan1: Intel(R) Arc(TM) Graphics (18015 MiB, 18015 MiB free) [uma: 1, rebar: 0]\n"
    )
    bench_curve = {
        33: (92.0, 11.2),
        38: (118.0, 13.6),
        42: (41.0, 4.9),  # cliff!
    }

    def _fake_run(cmd, **_kw):
        if "--list-devices" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=devices_stdout, stderr="")
        assert "-dev" in cmd and cmd[cmd.index("-dev") + 1] == "Vulkan0"
        ngl = int(cmd[cmd.index("-ngl") + 1])
        pp, tg = bench_curve.get(ngl, (100.0, 12.0))
        payload = json.dumps(
            [
                {"n_gpu_layers": ngl, "n_prompt": 128, "n_gen": 0, "avg_ts": pp},
                {"n_gpu_layers": ngl, "n_prompt": 0, "n_gen": 32, "avg_ts": tg},
            ]
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")

    monkeypatch.setattr("asr.calibration.subprocess.run", _fake_run)

    res = calibrate_local_serving(
        base_gguf_path=fake_base,
        llama_server_bin=str(fake_server),
        run_bench=True,
        is_windows=True,
    )
    assert res.method == "llama_bench"
    assert res.recommended_device_id == "Vulkan0"
    assert res.recommended_preset == "8gb"
    assert res.estimated_ngl == 33
    assert res.cliff_detected_at == 42
    assert res.calibrated_ngl == 32  # 38 pre-cliff -> 35 bench -> min(35 - 3, 36) = 32 on Windows 8 GB
    assert res.ctx_size == 2048 and res.parallel == 2

    # Fallback to vram_heuristic when llama-bench times out
    def _fake_timeout(cmd, **_kw):
        if "--list-devices" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=devices_stdout, stderr="")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=25.0)

    monkeypatch.setattr("asr.calibration.subprocess.run", _fake_timeout)
    res_fb = calibrate_local_serving(
        base_gguf_path=fake_base,
        llama_server_bin=str(fake_server),
        run_bench=True,
        is_windows=True,
    )
    assert res_fb.method == "vram_heuristic"
    assert res_fb.recommended_device_id == "Vulkan0"
    assert res_fb.calibrated_ngl == 33


# ---------------------------------------------------------------------------
# 4. `/releases?per_page=10` llama.cpp Release Fetcher (Skipping empty `v1.1.1`)
# ---------------------------------------------------------------------------


def test_pick_llama_release_asset_skips_empty_v111_and_fetches_per_page_10() -> None:
    releases_fixture = [
        {"tag_name": "v1.1.1", "draft": False, "assets": []},
        {
            "tag_name": "b13096",
            "draft": True,
            "assets": [
                {
                    "name": "llama-b13096-bin-win-vulkan-x64.zip",
                    "browser_download_url": "https://example.test/draft.zip",
                }
            ],
        },
        {
            "tag_name": "b13095",
            "draft": False,
            "assets": [
                {
                    "name": "cudart-llama-bin-win-cuda-12.4-x64.zip",
                    "browser_download_url": "https://example.test/cudart.zip",
                },
                {
                    "name": "llama-b13095-bin-win-vulkan-x64.zip",
                    "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13095/llama-b13095-bin-win-vulkan-x64.zip",
                },
                {
                    "name": "llama-b13095-bin-win-cuda-12.4-x64.zip",
                    "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13095/llama-b13095-bin-win-cuda-12.4-x64.zip",
                },
                {
                    "name": "llama-b13095-bin-ubuntu-x64.tar.gz",
                    "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13095/llama-b13095-bin-ubuntu-x64.tar.gz",
                },
                {
                    "name": "llama-b13095-bin-macos-arm64.tar.gz",
                    "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13095/llama-b13095-bin-macos-arm64.tar.gz",
                },
            ],
        },
    ]

    win_amd = _pick_llama_release_asset(releases_fixture, os_name="Windows", arch="AMD64", gpu_vendor="amd")
    assert win_amd is not None
    assert win_amd["tag"] == "b13095"
    assert win_amd["asset_name"] == "llama-b13095-bin-win-vulkan-x64.zip"

    win_nv = _pick_llama_release_asset(releases_fixture, os_name="Windows", arch="AMD64", gpu_vendor="nvidia")
    assert win_nv is not None
    assert win_nv["asset_name"] == "llama-b13095-bin-win-cuda-12.4-x64.zip"

    lin = _pick_llama_release_asset(releases_fixture, os_name="Linux", arch="x86_64", gpu_vendor=None)
    assert lin is not None
    assert lin["asset_name"] == "llama-b13095-bin-ubuntu-x64.tar.gz"

    mac = _pick_llama_release_asset(releases_fixture, os_name="Darwin", arch="arm64", gpu_vendor="apple")
    assert mac is not None
    assert mac["asset_name"] == "llama-b13095-bin-macos-arm64.tar.gz"

    seen_urls: list[str] = []

    def _gh_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json=releases_fixture)

    fetched = fetch_latest_llama_cpp_release(
        os_name="Windows",
        arch="AMD64",
        gpu_vendor="amd",
        transport=httpx.MockTransport(_gh_handler),
    )
    assert fetched == win_amd
    assert len(seen_urls) == 1
    assert seen_urls[0].endswith("/repos/ggml-org/llama.cpp/releases?per_page=10")
    assert "/releases/latest" not in seen_urls[0]


# ---------------------------------------------------------------------------
# 5. 1-Command `stylus serve`, `stylus serve-cmd`, and Setup Persistence
# ---------------------------------------------------------------------------


def test_cli_serve_dry_run_and_serve_cmd_from_empty_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_root = tmp_path / "central_models"
    (models_root / "loras").mkdir(parents=True)
    base_gguf = models_root / "base.gguf"
    prl_lora = models_root / "loras" / "comet-4.1-prelude-f16.gguf"
    prb_lora = models_root / "loras" / "comet-4.1-fugue-f16.gguf"
    base_gguf.write_bytes(b"base")
    prl_lora.write_bytes(b"prl")
    prb_lora.write_bytes(b"prb")
    fake_bin = tmp_path / "bin" / "llama-server"
    fake_bin.parent.mkdir()
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    save_user_config(
        UserConfig(
            models_dir=str(models_root),
            base_model_gguf=str(base_gguf),
            prl_lora_path=str(prl_lora),
            prb_lora_path=str(prb_lora),
            llama_server_path=str(fake_bin),
            preferred_backend="local",
            serving_profile=CalibratedServingProfile(
                preset="8gb",
                device="Vulkan0",
                n_gpu_layers=38,
                ctx_size=2048,
                parallel=2,
                host="127.0.0.1",
                port=8088,
            ),
        )
    )

    # Completely different empty workspace directory
    empty_ws = tmp_path / "unrelated_manuscript"
    empty_ws.mkdir()
    monkeypatch.chdir(empty_ws)

    # 1) `stylus serve --dry-run` picks up calibrated device, ngl=38, absolute model & LoRA paths, port
    res_dry = runner.invoke(app, ["serve", "--dry-run", "--shell", "posix"])
    assert res_dry.exit_code == 0, res_dry.output
    assert str(fake_bin) in res_dry.output
    assert str(base_gguf) in res_dry.output
    assert "--device Vulkan0" in res_dry.output
    assert "--n-gpu-layers 38" in res_dry.output
    assert "--ctx-size 2048" in res_dry.output
    assert "--parallel 2" in res_dry.output
    assert "--port 8088" in res_dry.output
    assert f"{prl_lora},{prb_lora}" in res_dry.output

    # 2) `stylus serve` live execution invokes subprocess.run with calibrated command
    launched: list[list[str]] = []
    monkeypatch.setattr(
        "asr.cli.subprocess.run",
        lambda cmd, **_kw: (launched.append(list(cmd)), subprocess.CompletedProcess(cmd, 0))[1],
    )
    res_live = runner.invoke(app, ["serve", "--port", "9090"])
    assert res_live.exit_code == 0, res_live.output
    assert len(launched) == 1
    assert launched[0][0] == str(fake_bin)
    assert "--device" in launched[0] and launched[0][launched[0].index("--device") + 1] == "Vulkan0"
    assert "--n-gpu-layers" in launched[0] and launched[0][launched[0].index("--n-gpu-layers") + 1] == "38"
    assert "--port" in launched[0] and launched[0][launched[0].index("--port") + 1] == "9090"

    # 3) Missing base.gguf gives clean exit 1 with actionable hint
    res_missing_model = runner.invoke(app, ["serve", "--model", str(tmp_path / "nonexistent.gguf")])
    assert res_missing_model.exit_code == 1
    assert "stylus setup" in res_missing_model.output.lower()
    assert "stylus download-models" in res_missing_model.output.lower()

    # 4) `stylus serve-cmd --device Vulkan0 --n-gpu-layers 38 --preset 8gb`
    res_sc = runner.invoke(
        app,
        ["serve-cmd", "--device", "Vulkan0", "--n-gpu-layers", "38", "--preset", "8gb", "--shell", "posix"],
    )
    assert res_sc.exit_code == 0, res_sc.output
    assert "--device Vulkan0" in res_sc.output
    assert "--n-gpu-layers 38" in res_sc.output
    assert "--ctx-size 2048" in res_sc.output
    assert "--parallel 2" in res_sc.output

    # 5) `stylus serve-cmd` without --preset uses calibrated UserConfig automatically
    res_sc_default = runner.invoke(app, ["serve-cmd", "--shell", "posix"])
    assert res_sc_default.exit_code == 0, res_sc_default.output
    assert "--device Vulkan0" in res_sc_default.output
    assert "--n-gpu-layers 38" in res_sc_default.output
    assert "--port 8088" in res_sc_default.output

    # 6) Direct backend helper with explicit CPU preset omits --device
    cfg = load_config()
    cmd_cpu = build_llama_server_command(cfg, preset="cpu", user_config=load_user_config())
    assert "--device" not in cmd_cpu
    assert cmd_cpu[cmd_cpu.index("--n-gpu-layers") + 1] == "0"
    ps_out = format_llama_server_shell(cfg, preset="8gb", shell="powershell", device="Vulkan0", n_gpu_layers=38)
    assert "--device Vulkan0" in ps_out
    assert "--n-gpu-layers 38" in ps_out


def test_setup_wizard_persists_colab_preflight_and_local_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    ws = tmp_path / "ws"
    fake_home.mkdir()
    ws.mkdir()

    # 1) Colab setup invokes preflight_colab_cli (0 CU billed) and saves preferred_backend="colab"
    preflight_called = {"count": 0}

    def _fake_preflight() -> dict[str, object]:
        preflight_called["count"] += 1
        return {
            "colab_cli_path": "/usr/local/bin/colab",
            "authenticated": True,
            "usage": "48.2 CU available",
            "error": None,
        }

    monkeypatch.setattr(asr_colab, "preflight_colab_cli", _fake_preflight, raising=False)
    env_colab = EnvReport(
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
        colab_cli_path="/usr/local/bin/colab",
        recommended_backend="colab",
        recommended_quant="Q4_K_M",
        recommended_preset="cpu",
    )

    rep_colab = run_setup_wizard(
        interactive=False,
        agent="skip",
        workspace=ws,
        backend="colab",
        home_dir=fake_home,
        env_report=env_colab,
    )
    assert preflight_called["count"] == 1
    assert rep_colab.colab_preflight is not None
    assert rep_colab.colab_preflight["authenticated"] is True
    assert rep_colab.user_config_path is not None
    saved_colab = load_user_config()
    assert saved_colab is not None
    assert saved_colab.preferred_backend == "colab"
    assert saved_colab.colab["authenticated"] is True
    assert "48.2 CU" in saved_colab.colab["usage"]

    # 2) Local setup with dual-GPU llama-server calibrates and persists Vulkan0 + WDDM-safe ngl=33
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(
        "asr.calibration.list_llama_devices",
        lambda _bin, timeout=3.0: [
            LlamaDevice("Vulkan0", "vulkan", "AMD Radeon RX 7600M XT", 8176, 7355, uma=False, rebar=False, vendor="amd"),
            LlamaDevice("Vulkan1", "vulkan", "Intel(R) Arc(TM) Graphics", 18015, 18015, uma=True, rebar=False, vendor="intel"),
        ],
    )
    env_win_amd = EnvReport(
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
        llama_server_path=str(fake_bin),
        gpu_name="AMD Radeon RX 7600M XT",
        gpu_vram_gb=7.98,
        gpu_vendor="amd",
        recommended_backend="local_gpu_8gb",
        recommended_quant="IQ4_XS",
        recommended_preset="8gb",
    )
    rep_local = run_setup_wizard(
        interactive=False,
        agent="skip",
        workspace=ws,
        backend="local",
        models_dir=tmp_path / "my_models",
        home_dir=fake_home,
        env_report=env_win_amd,
    )
    assert rep_local.calibration is not None
    assert rep_local.calibration["recommended_device_id"] == "Vulkan0"
    assert rep_local.calibration["calibrated_ngl"] == 33
    assert any("stylus serve" in step for step in rep_local.next_steps)

    saved_local = load_user_config()
    assert saved_local is not None
    assert saved_local.preferred_backend == "local"
    assert saved_local.serving_profile is not None
    assert saved_local.serving_profile.device == "Vulkan0"
    assert saved_local.serving_profile.n_gpu_layers == 33
    assert saved_local.llama_server_path == str(fake_bin)
