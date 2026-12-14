"""Unit tests for Google Colab CLI serving adapter (`asr.colab` & `asr colab-serve`)."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from asr.cli import app
from asr.colab import (
    BRIDGE_RESP_MARKER,
    COLAB_AUTH_ERROR_MSG,
    DEFAULT_PRB_LORA_URL,
    DEFAULT_PRL_LORA_URL,
    _check_colab_auth_prompt,
    _exec_bash_on_colab,
    _run_colab,
    _upload_file_to_colab,
    build_colab_tunnel_command,
    build_remote_bootstrap_script,
    create_colab_exec_bridge_server,
    detect_colab_cli,
    format_colab_tunnel_shell,
    forward_http_via_colab_exec,
    preflight_colab_cli,
    probe_colab_ssh,
    run_colab_tunnel,
    serve_colab_exec_bridge,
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
    exec_scripts: list[str] = []
    session_created = False

    def _fake_run_colab(colab_bin: str, args: list[str], *, timeout: float = 120.0):
        nonlocal session_created
        calls.append(args)
        if args == ["sessions"]:
            out = "[asr-serve] L4\n" if session_created else "No active sessions.\n"
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout=out, stderr="")
        if args[0] == "new":
            session_created = True
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="Created asr-serve (L4)\n", stderr="")
        if args == ["usage"]:
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="Usage rate: 2.73/hr\n", stderr="")
        if args[0] == "exec":
            f_idx = args.index("-f")
            script_body = Path(args[f_idx + 1]).read_text(encoding="utf-8")
            exec_scripts.append(script_body)
            if "lora-adapters" in script_body:
                return subprocess.CompletedProcess(
                    [colab_bin, *args],
                    0,
                    stdout='{"status":"ok"}\n[{"id":0,"path":"prl"},{"id":1,"path":"prb"}]\n',
                    stderr="",
                )
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="READY\n", stderr="")
        if args[0] == "stop":
            session_created = False
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="Stopped asr-serve\n", stderr="")
        return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="OK\n", stderr="")

    monkeypatch.setattr("asr.colab.detect_colab_cli", lambda: "/usr/local/bin/colab")
    monkeypatch.setattr("asr.colab._run_colab", _fake_run_colab)
    monkeypatch.setattr("asr.colab.probe_colab_ssh", lambda *_a, **_kw: (True, "ok"))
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
    assert started["created_new_session"] is True
    assert started["transport"] == "ssh"
    assert started["local_base_url"] == "http://127.0.0.1:8080"
    assert "ProxyCommand=" in started["tunnel_command"]
    assert "stylus colab-serve tunnel --session asr-serve --local-port 8080" in started["next_steps"][0]

    # Must use `colab new` (never `colab start`), `colab exec` (never `colab ssh -- ...`),
    # and upload bootstrap directly to `/content/run_asr_colab_serve.sh` (never `/content/scripts/...`).
    assert ["new", "-s", "asr-serve", "--gpu", "L4"] in calls
    assert not any(c[0] == "start" for c in calls)
    assert not any(c[0] == "ssh" for c in calls)
    assert any(c[0] == "upload" and c[-1] == "/content/run_asr_colab_serve.sh" for c in calls)
    assert not any(c[0] == "upload" and "/content/scripts/" in c[-1] for c in calls)
    assert any(c[0] == "upload" and c[-1] == "/content/models/asr-prl.gguf" for c in calls)
    assert any(c[0] == "upload" and c[-1] == "/content/models/asr-prb_prx.gguf" for c in calls)
    assert any("mkdir -p /content/models" in s for s in exec_scripts)
    assert any("bash /content/run_asr_colab_serve.sh" in s for s in exec_scripts)

    st = status_colab_server(session="asr-serve", local_port=59991)
    assert st.session_active is True
    assert st.remote_healthy is True
    assert len(st.remote_lora_adapters) == 2
    assert st.local_tunnel_reachable is False
    assert any("lora-adapters" in s for s in exec_scripts)

    # CLI subcommands while session active: cmd, status
    res_cmd = runner.invoke(app, ["colab-serve", "cmd", "--shell", "powershell"])
    assert res_cmd.exit_code == 0, res_cmd.output
    assert "UserKnownHostsFile=NUL" in res_cmd.output

    res_st = runner.invoke(app, ["colab-serve", "status", "--local-port", "59991", "--no-json"])
    assert res_st.exit_code == 0, res_st.output
    assert "healthy" in res_st.output
    assert "2 LoRA(s)" in res_st.output

    stopped = stop_colab_server(session="asr-serve")
    assert stopped["stopped"] is True

    res_stop = runner.invoke(app, ["colab-serve", "stop", "--no-json"])
    assert res_stop.exit_code == 0, res_stop.output
    assert "stopped" in res_stop.output

    # detect-env surfaces colab_cli_path cleanly
    env_rep = detect_environment(tmp_path, check_server=False)
    assert env_rep.colab_cli_path == "/usr/local/bin/colab"

    # detect_colab_cli doesn't crash on real host
    _ = detect_colab_cli()


def test_colab_start_defaults_to_release_urls_even_when_local_loras_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default Colab startup must fetch Release GGUFs on Colab even if local LoRAs exist on disk."""
    local_dir = tmp_path / "models" / "loras"
    local_dir.mkdir(parents=True)
    local_prl = local_dir / "prl.gguf"
    local_prb = local_dir / "prb.gguf"
    local_prl.write_bytes(b"LOCAL-PRL-250MB-PLACEHOLDER")
    local_prb.write_bytes(b"LOCAL-PRB-250MB-PLACEHOLDER")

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
    monkeypatch.setattr("asr.colab.probe_colab_ssh", lambda *_a, **_kw: (True, "ok"))

    cfg = load_config()
    cfg.styles["prl"].lora_path = str(local_prl)
    cfg.styles["prb_prx"].lora_path = str(local_prb)

    # No explicit prl_lora_path / prb_lora_path passed -> MUST use Release URLs & 0 LoRA uploads!
    started = start_colab_server(
        cfg,
        session="asr-serve",
        gpu="T4",
        quant="Q4_K_M",
        shell="posix",
    )

    assert started["prl_lora_source"] == DEFAULT_PRL_LORA_URL
    assert started["prb_lora_source"] == DEFAULT_PRB_LORA_URL
    assert not any(c[0] == "upload" and c[-1].endswith(".gguf") for c in calls)
    assert any(c[0] == "upload" and c[-1] == "/content/run_asr_colab_serve.sh" for c in calls)
    assert len(uploaded_scripts) == 1
    assert DEFAULT_PRL_LORA_URL in uploaded_scripts[0]
    assert DEFAULT_PRB_LORA_URL in uploaded_scripts[0]

    # Also verify non-existent explicit paths gracefully fall back to Release URLs
    calls.clear()
    started_missing = start_colab_server(
        cfg,
        session="asr-serve",
        gpu="T4",
        quant="Q4_K_M",
        prl_lora_path=tmp_path / "missing_prl.gguf",
        prb_lora_path=tmp_path / "missing_prb.gguf",
        shell="posix",
    )
    assert started_missing["prl_lora_source"] == DEFAULT_PRL_LORA_URL
    assert started_missing["prb_lora_source"] == DEFAULT_PRB_LORA_URL
    assert not any(c[0] == "upload" and c[-1].endswith(".gguf") for c in calls)


def test_colab_ssh_403_falls_back_to_exec_bridge_in_start_and_tunnel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_probe_kwargs: dict[str, object] = {}

    def _fake_subprocess_run_403(cmd: list[str], **kwargs: object):
        seen_probe_kwargs.update(kwargs)
        assert kwargs.get("stdin") == subprocess.DEVNULL
        assert "-o" in cmd and "BatchMode=yes" in cmd
        return subprocess.CompletedProcess(
            cmd,
            255,
            stdout="",
            stderr="Error: HTTP 403 Forbidden from proxy-mode endpoint\nkex_exchange_identification: banner closed\n",
        )

    monkeypatch.setattr("asr.colab.shutil.which", lambda name: "/usr/bin/ssh" if name == "ssh" else None)
    monkeypatch.setattr("asr.colab.subprocess.run", _fake_subprocess_run_403)

    ok, reason = probe_colab_ssh("/usr/local/bin/colab", "asr-serve", timeout=10.0)
    assert ok is False
    assert "403" in reason
    assert seen_probe_kwargs.get("stdin") == subprocess.DEVNULL

    # Now test start_colab_server reporting transport == "exec_bridge" on SSH 403
    def _fake_run_colab(colab_bin: str, args: list[str], *, timeout: float = 120.0):
        if args == ["sessions"]:
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="[asr-serve] T4\n", stderr="")
        if args == ["usage"]:
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="Usage rate: 1.30/hr\n", stderr="")
        return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="READY\n", stderr="")

    monkeypatch.setattr("asr.colab.detect_colab_cli", lambda: "/usr/local/bin/colab")
    monkeypatch.setattr("asr.colab._run_colab", _fake_run_colab)
    monkeypatch.setattr("asr.colab.probe_colab_ssh", lambda *_a, **_kw: (False, "HTTP 403 Forbidden"))

    cfg = load_config()
    started = start_colab_server(cfg, session="asr-serve", gpu="T4", quant="Q4_K_M", shell="posix")
    assert started["transport"] == "exec_bridge"
    assert "403" in started["transport_note"]
    assert "exec_bridge" in started["transport_note"]
    assert "stylus colab-serve tunnel --session asr-serve --local-port 8080" in started["next_steps"][0]

    # run_colab_tunnel(transport="auto") falls back to serve_colab_exec_bridge on SSH 403
    bridge_calls: list[dict[str, object]] = []

    def _fake_serve_bridge(
        session: str, *, local_port: int, remote_port: int, colab_bin: str | None = None
    ) -> int:
        bridge_calls.append(
            {"session": session, "local_port": local_port, "remote_port": remote_port, "colab_bin": colab_bin}
        )
        return 0

    monkeypatch.setattr("asr.colab.serve_colab_exec_bridge", _fake_serve_bridge)
    rc = run_colab_tunnel("asr-serve", local_port=18081, remote_port=18080, transport="auto")
    assert rc == 0
    assert bridge_calls == [
        {"session": "asr-serve", "local_port": 18081, "remote_port": 18080, "colab_bin": "/usr/local/bin/colab"}
    ]

    # Explicit transport="exec_bridge" works without probing SSH
    bridge_calls.clear()
    monkeypatch.setattr(
        "asr.colab.probe_colab_ssh",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("probe_colab_ssh must not be called")),
    )
    assert run_colab_tunnel("asr-serve", local_port=18082, transport="exec_bridge") == 0
    assert len(bridge_calls) == 1 and bridge_calls[0]["local_port"] == 18082

    # When SSH succeeds under transport="auto", native ssh runs with stdin=DEVNULL
    ssh_cmds: list[tuple[list[str], object]] = []

    def _fake_ssh_run(cmd: list[str], **kwargs: object):
        ssh_cmds.append((cmd, kwargs.get("stdin")))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("asr.colab.probe_colab_ssh", lambda *_a, **_kw: (True, "ok"))
    monkeypatch.setattr("asr.colab.subprocess.run", _fake_ssh_run)
    assert run_colab_tunnel("asr-serve", local_port=8080, remote_port=18080, transport="auto") == 0
    assert len(ssh_cmds) == 1
    assert ssh_cmds[0][0][0] == "ssh"
    assert ssh_cmds[0][1] == subprocess.DEVNULL

    with pytest.raises(ValueError, match="transport"):
        run_colab_tunnel("asr-serve", transport="invalid_mode")


def test_forward_http_via_colab_exec_and_live_loopback_bridge_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify marker parsing (with noise + wrapping) and a real loopback ThreadingHTTPServer round-trip."""
    # 1. Direct marker parsing test with Jupyter noise, ANSI codes, and soft line-wrapping
    raw_resp = {"status": 200, "content_type": "application/json", "body_b64": base64.b64encode(b'{"status":"ok"}').decode("ascii")}
    b64_payload = base64.b64encode(json.dumps(raw_resp).encode("utf-8")).decode("ascii")
    wrapped_stdout = (
        "\x1b[32mExecuting cell...\x1b[0m\n"
        f"{BRIDGE_RESP_MARKER}{b64_payload[:24]}\n"
        f"{b64_payload[24:]}\n"
        "Execution finished.\n"
    )
    created_tmp_paths: list[Path] = []

    def _fake_noisy_exec(colab_bin: str, args: list[str], *, timeout: float = 120.0):
        assert args[0] == "exec"
        tmp_py = Path(args[args.index("-f") + 1])
        assert tmp_py.is_file()
        created_tmp_paths.append(tmp_py)
        return subprocess.CompletedProcess([colab_bin, *args], 0, stdout=wrapped_stdout, stderr="")

    monkeypatch.setattr("asr.colab._run_colab", _fake_noisy_exec)
    status, ctype, body = forward_http_via_colab_exec(
        "/usr/local/bin/colab",
        "asr-serve",
        method="GET",
        path="/health",
    )
    assert status == 200
    assert ctype == "application/json"
    assert json.loads(body.decode("utf-8")) == {"status": "ok"}
    # Temp .py script must have been cleaned up in finally
    assert len(created_tmp_paths) == 1
    assert not created_tmp_paths[0].exists()

    # 2. Live end-to-end loopback ThreadingHTTPServer test executing the REAL generated bridge snippet
    #    against a local mock "remote llama-server"!
    class _MockRemoteLlamaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, object]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif self.path == "/loading":
                self._send_json(503, {"error": {"message": "Loading model"}})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req_data = json.loads(self.rfile.read(length).decode("utf-8"))
            self._send_json(
                200,
                {
                    "content": f"Drafted for {req_data['prompt']} — Ψ",
                    "lora_seen": req_data.get("lora", []),
                },
            )

    remote_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockRemoteLlamaHandler)
    remote_port = remote_server.server_address[1]
    remote_thread = threading.Thread(target=remote_server.serve_forever, daemon=True)
    remote_thread.start()

    def _exec_real_snippet(colab_bin: str, args: list[str], *, timeout: float = 120.0):
        assert args[0] == "exec"
        script_path = args[args.index("-f") + 1]
        res = subprocess.run(
            [sys.executable, script_path],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            check=False,
        )
        # Wrap with realistic Jupyter output noise before/after marker
        return subprocess.CompletedProcess(
            [colab_bin, *args],
            res.returncode,
            stdout=f"[colab] running cell...\n{res.stdout}[colab] done.\n",
            stderr=res.stderr,
        )

    monkeypatch.setattr("asr.colab._run_colab", _exec_real_snippet)

    bridge_server = create_colab_exec_bridge_server(
        "asr-serve",
        local_port=0,
        remote_port=remote_port,
        colab_bin="/usr/local/bin/colab",
    )
    bridge_port = bridge_server.server_address[1]
    bridge_thread = threading.Thread(target=bridge_server.serve_forever, daemon=True)
    bridge_thread.start()

    try:
        with httpx.Client(timeout=15.0) as client:
            r_health = client.get(f"http://127.0.0.1:{bridge_port}/health")
            assert r_health.status_code == 200
            assert r_health.json() == {"status": "ok"}

            r_comp = client.post(
                f"http://127.0.0.1:{bridge_port}/completion",
                json={"prompt": r"Eq. $\psi_0$", "lora": [{"id": 0, "scale": 1.0}]},
            )
            assert r_comp.status_code == 200
            assert r_comp.json() == {
                "content": r"Drafted for Eq. $\psi_0$ — Ψ",
                "lora_seen": [{"id": 0, "scale": 1.0}],
            }

            r_503 = client.get(f"http://127.0.0.1:{bridge_port}/loading")
            assert r_503.status_code == 503
            assert r_503.json()["error"]["message"] == "Loading model"
    finally:
        bridge_server.shutdown()
        bridge_server.server_close()
        bridge_thread.join(timeout=5.0)
        remote_server.shutdown()
        remote_server.server_close()
        remote_thread.join(timeout=5.0)


def test_status_colab_server_local_port_collision_when_session_inactive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Colab session is inactive, a local llama-server on the same port must NOT be reported as a Colab tunnel."""

    class _LocalLlamaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

    local_srv = ThreadingHTTPServer(("127.0.0.1", 0), _LocalLlamaHandler)
    local_port = local_srv.server_address[1]
    t = threading.Thread(target=local_srv.serve_forever, daemon=True)
    t.start()

    def _fake_run_colab(colab_bin: str, args: list[str], *, timeout: float = 120.0):
        if args == ["sessions"]:
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="No active sessions.\n", stderr="")
        if args == ["usage"]:
            return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="Usage rate: 0.00/hr\n", stderr="")
        raise AssertionError(f"Unexpected colab call when session inactive: {args}")

    monkeypatch.setattr("asr.colab.detect_colab_cli", lambda: "/usr/local/bin/colab")
    monkeypatch.setattr("asr.colab._run_colab", _fake_run_colab)

    try:
        st = status_colab_server(session="asr-serve", local_port=local_port)
        assert st.session_active is False
        assert st.remote_healthy is False
        assert st.local_tunnel_reachable is False
        assert st.local_port_in_use_by_other is True
        expected_note = (
            f"Local port {local_port} is already serving a local llama-server (not this Colab session); "
            "pass --local-port 18081 for Colab to avoid port collision."
        )
        assert expected_note in st.notes
    finally:
        local_srv.shutdown()
        local_srv.server_close()
        t.join(timeout=5.0)


def test_run_colab_devnull_stdin_oauth_fast_fail_and_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. _run_colab MUST pass stdin=subprocess.DEVNULL
    captured_kwargs: dict[str, object] = {}

    def _fake_sp_run(cmd: list[str], **kwargs: object):
        captured_kwargs.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr("asr.colab.subprocess.run", _fake_sp_run)
    res = _run_colab("/usr/local/bin/colab", ["usage"], timeout=15.0)
    assert res.returncode == 0
    assert captured_kwargs.get("stdin") == subprocess.DEVNULL

    # 2. _check_colab_auth_prompt catches all OAuth prompt cues cleanly
    for sample in (
        "Open https://accounts.google.com/o/oauth2/v2/auth?client_id=123",
        "Enter the authorization code: ",
        "Please paste the authorization code below:",
        "Provide your verification code to continue",
        "Please visit this URL to authorize this application",
    ):
        assert _check_colab_auth_prompt(sample) == COLAB_AUTH_ERROR_MSG
    assert _check_colab_auth_prompt("Usage rate: 0.00/hr\nBalance: 98.4 CU\n") is None

    # 3. preflight_colab_cli: missing CLI
    monkeypatch.setattr("asr.colab.detect_colab_cli", lambda: None)
    pf_missing = preflight_colab_cli()
    assert pf_missing["colab_cli_path"] is None
    assert pf_missing["authenticated"] is False
    assert pf_missing["error"] is not None

    # 4. preflight_colab_cli: authenticated (0 CU billed)
    monkeypatch.setattr("asr.colab.detect_colab_cli", lambda: "/usr/local/bin/colab")
    monkeypatch.setattr(
        "asr.colab._run_colab",
        lambda colab_bin, args, *, timeout=120.0: subprocess.CompletedProcess(
            [colab_bin, *args], 0, stdout="Balance: 100.00 CU\nUsage rate: 0.00/hr\n", stderr=""
        ),
    )
    pf_ok = preflight_colab_cli()
    assert pf_ok == {
        "colab_cli_path": "/usr/local/bin/colab",
        "authenticated": True,
        "usage": "Balance: 100.00 CU\nUsage rate: 0.00/hr",
        "error": None,
    }

    # 5. preflight_colab_cli & start_colab_server & status_colab_server on expired OAuth
    oauth_output = (
        "Please visit this URL to authorize this application: "
        "https://accounts.google.com/o/oauth2/auth\nEnter the authorization code: "
    )
    monkeypatch.setattr(
        "asr.colab._run_colab",
        lambda colab_bin, args, *, timeout=120.0: subprocess.CompletedProcess(
            [colab_bin, *args], 1, stdout=oauth_output, stderr="EOFError: EOF when reading a line"
        ),
    )
    pf_expired = preflight_colab_cli()
    assert pf_expired["colab_cli_path"] == "/usr/local/bin/colab"
    assert pf_expired["authenticated"] is False
    assert pf_expired["error"] == COLAB_AUTH_ERROR_MSG

    cfg = load_config()
    with pytest.raises(RuntimeError, match="Colab OAuth session expired or unauthenticated"):
        start_colab_server(cfg, session="asr-serve", gpu="T4")

    st_expired = status_colab_server(session="asr-serve", local_port=59992)
    assert st_expired.session_active is False
    assert st_expired.local_tunnel_reachable is False
    assert COLAB_AUTH_ERROR_MSG in st_expired.notes


def _find_working_gnu_bash_exe() -> str | None:
    """Locate a working GNU bash executable on Windows (Git Bash), or None if unavailable."""
    if os.name != "nt":
        return None
    candidates: list[Path] = []
    for prog_env in ("ProgramFiles", "ProgramFiles(x86)"):
        root = os.environ.get(prog_env, "").strip()
        if root:
            candidates.append(Path(root) / "Git" / "bin" / "bash.exe")
            candidates.append(Path(root) / "Git" / "usr" / "bin" / "bash.exe")
    git_bin = shutil.which("git")
    if git_bin:
        git_root = Path(git_bin).resolve().parent.parent
        candidates.append(git_root / "bin" / "bash.exe")
        candidates.append(git_root / "usr" / "bin" / "bash.exe")
    which_bash = shutil.which("bash")
    if which_bash:
        candidates.append(Path(which_bash))

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).lower()
        if key in seen or not cand.is_file():
            continue
        seen.add(key)
        try:
            probe = subprocess.run(
                [str(cand), "-lc", "echo __STYLUS_BASH_OK__"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                check=False,
            )
            if probe.returncode == 0 and "__STYLUS_BASH_OK__" in probe.stdout:
                return str(cand)
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


def test_exec_bash_snippet_upload_scp_guard_and_bridge_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _exec_bash_on_colab generated Python snippet runs cleanly on rc==0 and propagates non-zero rc
    created_paths: list[Path] = []
    gnu_bash_exe = _find_working_gnu_bash_exe()

    def _run_py_snippet(colab_bin: str, args: list[str], *, timeout: float = 120.0):
        assert args[0] == "exec"
        py_path = Path(args[args.index("-f") + 1])
        created_paths.append(py_path)
        if os.name == "nt":
            # On Windows, CreateProcess searches System32 before PATH for bare `bash`;
            # route `bash` explicitly to the probed Git Bash executable (or mock if absent).
            if gnu_bash_exe is not None:
                shim = (
                    "import runpy, subprocess, sys\n"
                    f"_BASH_EXE = {gnu_bash_exe!r}\n"
                    "_orig_run = subprocess.run\n"
                    "def _win_bash_run(cmd, *a, **kw):\n"
                    "    if isinstance(cmd, list) and cmd and cmd[0] == 'bash':\n"
                    "        cmd = [_BASH_EXE, *cmd[1:]]\n"
                    "    return _orig_run(cmd, *a, **kw)\n"
                    "subprocess.run = _win_bash_run\n"
                    "runpy.run_path(sys.argv[1], run_name='__main__')\n"
                )
            else:
                shim = (
                    "import re, runpy, subprocess, sys\n"
                    "def _mock_run(cmd, **_kw):\n"
                    "    assert cmd[:2] == ['bash', '-lc']\n"
                    "    script = cmd[2]\n"
                    "    m_exit = re.search(r'exit\\s+(\\d+)', script)\n"
                    "    rc = int(m_exit.group(1)) if m_exit else 0\n"
                    "    out = 'HELLO_COLAB\\n' if 'HELLO_COLAB' in script else ''\n"
                    "    err = 'FAIL_STDERR\\n' if 'FAIL_STDERR' in script else ''\n"
                    "    return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err)\n"
                    "subprocess.run = _mock_run\n"
                    "runpy.run_path(sys.argv[1], run_name='__main__')\n"
                )
            return subprocess.run(
                [sys.executable, "-c", shim, str(py_path)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15.0,
                check=False,
            )

        return subprocess.run(
            [sys.executable, str(py_path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            check=False,
        )

    monkeypatch.setattr("asr.colab._run_colab", _run_py_snippet)
    ok_proc = _exec_bash_on_colab("/usr/local/bin/colab", "asr-serve", "echo HELLO_COLAB", timeout=30.0)
    assert ok_proc.returncode == 0
    assert "HELLO_COLAB" in ok_proc.stdout
    assert not created_paths[-1].exists()

    fail_proc = _exec_bash_on_colab("/usr/local/bin/colab", "asr-serve", "echo FAIL_STDERR >&2; exit 7", timeout=30.0)
    assert fail_proc.returncode == 7
    assert "FAIL_STDERR" in fail_proc.stderr
    assert not created_paths[-1].exists()

    # 2. _upload_file_to_colab skips scp when use_scp=False even for large files, and uses scp with DEVNULL when use_scp=True
    big_file = tmp_path / "big.gguf"
    big_file.write_bytes(b"0" * (10 * 1024 * 1024 + 16))
    scp_invoked: list[tuple[list[str], object]] = []
    colab_uploads: list[list[str]] = []

    def _fake_scp_run(cmd: list[str], **kwargs: object):
        scp_invoked.append((cmd, kwargs.get("stdin")))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def _fake_colab_upload(colab_bin: str, args: list[str], *, timeout: float = 120.0):
        colab_uploads.append(args)
        return subprocess.CompletedProcess([colab_bin, *args], 0, stdout="uploaded\n", stderr="")

    monkeypatch.setattr("asr.colab.shutil.which", lambda name: "/usr/bin/scp" if name == "scp" else None)
    monkeypatch.setattr("asr.colab.subprocess.run", _fake_scp_run)
    monkeypatch.setattr("asr.colab._run_colab", _fake_colab_upload)

    _upload_file_to_colab("/usr/local/bin/colab", "asr-serve", big_file, "/content/models/asr-prl.gguf", use_scp=False)
    assert len(scp_invoked) == 0
    assert len(colab_uploads) == 1 and colab_uploads[0][0] == "upload"

    _upload_file_to_colab("/usr/local/bin/colab", "asr-serve", big_file, "/content/models/asr-prl.gguf", use_scp=True)
    assert len(scp_invoked) == 1
    assert scp_invoked[0][1] == subprocess.DEVNULL
    assert "BatchMode=yes" in scp_invoked[0][0]

    # 3. Bridge converts missing marker / exec failure into clean HTTP 502 JSON response
    monkeypatch.setattr(
        "asr.colab._run_colab",
        lambda colab_bin, args, *, timeout=120.0: subprocess.CompletedProcess(
            [colab_bin, *args], 1, stdout="", stderr="session disconnected"
        ),
    )
    err_srv = create_colab_exec_bridge_server("asr-serve", local_port=0, remote_port=18080, colab_bin="/usr/local/bin/colab")
    err_port = err_srv.server_address[1]
    err_thread = threading.Thread(target=err_srv.serve_forever, daemon=True)
    err_thread.start()
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"http://127.0.0.1:{err_port}/health")
            assert resp.status_code == 502
            assert "session disconnected" in resp.json()["error"]
    finally:
        err_srv.shutdown()
        err_srv.server_close()
        err_thread.join(timeout=5.0)

    # 4. serve_colab_exec_bridge catches KeyboardInterrupt cleanly and returns 0
    closed = {"flag": False}

    class _DummyServer:
        server_address = ("127.0.0.1", 18089)

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def server_close(self) -> None:
            closed["flag"] = True

    monkeypatch.setattr("asr.colab.create_colab_exec_bridge_server", lambda *a, **kw: _DummyServer())
    assert serve_colab_exec_bridge("asr-serve", local_port=18089, colab_bin="/usr/local/bin/colab") == 0
    assert closed["flag"] is True



