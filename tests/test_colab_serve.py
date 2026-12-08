"""Unit tests for Google Colab CLI serving adapter (`asr.colab` & `asr colab-serve`)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from asr.cli import app
from asr.colab import (
    build_colab_tunnel_command,
    build_remote_bootstrap_script,
    detect_colab_cli,
    format_colab_tunnel_shell,
    start_colab_server,
    status_colab_server,
    stop_colab_server,
)
from asr.config import load_config
from asr.env import detect_environment

runner = CliRunner()


def test_colab_tunnel_command_posix_and_powershell() -> None:
    posix_str = format_colab_tunnel_shell(
        session="asr-serve",
        local_port=8080,
        remote_port=18080,
        shell="posix",
    )
    assert "127.0.0.1:8080:127.0.0.1:18080" in posix_str
    assert "colab ssh --proxy-mode -s asr-serve" in posix_str
    assert "UserKnownHostsFile=/dev/null" in posix_str
    assert posix_str.endswith("root@colab")

    ps_str = format_colab_tunnel_shell(
        session="asr-serve",
        local_port=8080,
        remote_port=18080,
        identity=r"C:\Users\Alice\.ssh\id_ed25519",
        shell="powershell",
    )
    assert "UserKnownHostsFile=NUL" in ps_str
    assert "127.0.0.1:8080:127.0.0.1:18080" in ps_str
    assert r"C:\Users\Alice\.ssh\id_ed25519" in ps_str

    args = build_colab_tunnel_command(session="my-sess", local_port=9000, remote_port=18080, shell="posix")
    assert "127.0.0.1:9000:127.0.0.1:18080" in args


def test_colab_bootstrap_script_has_sm75_guard_and_comma_lora() -> None:
    script = build_remote_bootstrap_script(
        quant="IQ4_XS",
        remote_port=18080,
        ctx_size=4096,
        parallel=4,
        prl_url="https://example.com/prl.gguf",
        prb_url="https://example.com/prb.gguf",
    )
    assert "gemma-4-12B-IQ4_XS.gguf" in script
    assert "/usr/lib64-nvidia" in script
    assert '--lora "${PRL_LORA},${PRB_LORA}"' in script
    assert "--lora-init-without-apply" in script
    # Must auto-select --flash-attn off on SM < 8 (T4) and q8_0 KV on SM >= 8 (L4/A100)
    assert "--flash-attn off" in script
    assert "--cache-type-k q8_0 --cache-type-v q8_0" in script
    assert "https://example.com/prl.gguf" in script
    assert "https://example.com/prb.gguf" in script

    with pytest.raises(ValueError, match="quant"):
        build_remote_bootstrap_script(quant="BAD_QUANT")
    with pytest.raises(ValueError, match="1024"):
        build_remote_bootstrap_script(ctx_size=2048, parallel=4)


def test_colab_lifecycle_mocked_start_status_stop_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prl = tmp_path / "asr-prl.gguf"
    prb = tmp_path / "asr-prb_prx.gguf"
    prl.write_bytes(b"GGUF-PRL")
    prb.write_bytes(b"GGUF-PRB")

    calls: list[list[str]] = []

    def _fake_run_colab(colab_bin: str, args: list[str], *, timeout: float = 120.0):
        calls.append(args)
        if args == ["sessions"]:
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="[asr-serve] L4\n", stderr="")
        if args == ["usage"]:
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="Usage rate: 2.73/hr\n", stderr="")
        if args[0] == "ssh" and "lora-adapters" in args[-1]:
            return subprocess.CompletedProcess(
                [colab_bin, *args],
                0,
                stdout='{"status":"ok"}\n[{"id":0,"path":"prl"},{"id":1,"path":"prb"}]\n',
                stderr="",
            )
        if args[0] == "stop":
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="Stopped asr-serve\n", stderr="")
        return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="READY\n", stderr="")

    monkeypatch.setattr("asr.colab.detect_colab_cli", lambda: "/usr/local/bin/colab")
    monkeypatch.setattr("asr.colab._run_colab", _fake_run_colab)
    monkeypatch.setattr("asr.env.detect_colab_cli", lambda: "/usr/local/bin/colab")

    cfg = load_config()
    started = start_colab_server(
        cfg,
        session="asr-serve",
        gpu="L4",
        quant="Q4_K_M",
        prl_lora_path=prl,
        prb_lora_path=prb,
        shell="posix",
    )
    assert started["session"] == "asr-serve"
    assert started["gpu"] == "L4"
    assert started["local_base_url"] == "http://127.0.0.1:8080"
    assert "ProxyCommand=" in started["tunnel_command"]
    assert any(c[0] == "upload" and c[-1] == "/content/models/asr-prl.gguf" for c in calls)
    assert any(c[0] == "upload" and c[-1] == "/content/models/asr-prb_prx.gguf" for c in calls)

    st = status_colab_server(session="asr-serve", local_port=59991)
    assert st.session_active is True
    assert st.remote_healthy is True
    assert len(st.remote_lora_adapters) == 2
    assert st.local_tunnel_reachable is False

    stopped = stop_colab_server(session="asr-serve")
    assert stopped["stopped"] is True

    # detect-env surfaces colab_cli_path cleanly
    env_rep = detect_environment(tmp_path, check_server=False)
    assert env_rep.colab_cli_path == "/usr/local/bin/colab"

    # CLI subcommands: cmd, status, stop
    res_cmd = runner.invoke(app, ["colab-serve", "cmd", "--shell", "powershell"])
    assert res_cmd.exit_code == 0, res_cmd.output
    assert "UserKnownHostsFile=NUL" in res_cmd.output

    res_st = runner.invoke(app, ["colab-serve", "status", "--local-port", "59991", "--no-json"])
    assert res_st.exit_code == 0, res_st.output
    assert "healthy" in res_st.output
    assert "2 LoRA(s)" in res_st.output

    res_stop = runner.invoke(app, ["colab-serve", "stop", "--no-json"])
    assert res_stop.exit_code == 0, res_stop.output
    assert "stopped" in res_stop.output

    # detect_colab_cli doesn't crash on real host
    _ = detect_colab_cli()


def test_colab_start_auto_falls_back_to_release_urls_when_local_ggufs_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.colab import DEFAULT_PRB_LORA_URL, DEFAULT_PRL_LORA_URL

    calls: list[list[str]] = []
    uploaded_scripts: list[str] = []

    def _fake_run_colab(colab_bin: str, args: list[str], *, timeout: float = 120.0):
        calls.append(args)
        if args == ["sessions"]:
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="[asr-serve] T4\n", stderr="")
        if args == ["usage"]:
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="Usage rate: 1.30/hr\n", stderr="")
        if args[0] == "upload" and args[-1].endswith(".sh"):
            uploaded_scripts.append(Path(args[-2]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="READY\n", stderr="")

    monkeypatch.setattr("asr.colab.detect_colab_cli", lambda: "/usr/local/bin/colab")
    monkeypatch.setattr("asr.colab._run_colab", _fake_run_colab)

    cfg = load_config()
    started = start_colab_server(
        cfg,
        session="asr-serve",
        gpu="T4",
        quant="Q4_K_M",
        prl_lora_path=tmp_path / "missing_prl.gguf",
        prb_lora_path=tmp_path / "missing_prb.gguf",
        shell="posix",
    )

    assert started["prl_lora_source"] == DEFAULT_PRL_LORA_URL
    assert started["prb_lora_source"] == DEFAULT_PRB_LORA_URL
    # No local LoRA uploads should occur when falling back to GitHub Release URLs
    assert not any(c[0] == "upload" and c[-1].endswith(".gguf") for c in calls)
    assert len(uploaded_scripts) == 1
    assert DEFAULT_PRL_LORA_URL in uploaded_scripts[0]
    assert DEFAULT_PRB_LORA_URL in uploaded_scripts[0]

