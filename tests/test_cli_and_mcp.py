"""Tests for ASR/Stylus CLI subcommands (`detect-env`, `check-skeleton`, `audit`, `draft`, `redraft`, `draft-batch`, `check-build`, `styles`, `serve-cmd`) and 13-tool MCP server."""

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import types
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from asr.cli import app
from asr.mcp_server import build_mcp_server

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolate_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "_stylus_user_cfg"))
    monkeypatch.delenv("PLUGIN_DATA", raising=False)


EXPECTED_MCP_TOOLS = {
    "detect_environment",
    "list_styles",
    "scan_latex_paper",
    "render_pdf_for_visual_review",
    "physanchor_to_skeleton",
    "check_skeleton_draft",
    "draft_latex_paragraph",
    "redraft_latex_paragraph",
    "draft_latex_batch",
    "validate_latex_draft",
    "audit_latex_rewrite",
    "mentor_lint_draft",
    "check_latex_build",
}

SAMPLE_ORIGINAL = (
    "Assuming sufficiently large system size $L$, our DMRG calculations suggest that "
    "the non-invertible symmetry does not break in the strong-coupling regime $g \\gg \\Delta$. "
    "The correlation length $\\xi$ remains finite near 1.5\\,meV, consistent with "
    "earlier work~\\cite{wen1990,kitaev2003} and Eq.~\\eqref{eq:gap}."
)

SAMPLE_SKELETON_IR = (
    "[ROLE] result\n"
    "[POINTS]\n"
    "- [rigor: numerical] DMRG calculations suggest the non-invertible symmetry does not break "
    "in the strong-coupling regime $g \\gg \\Delta$.\n"
    "- [rigor: numerical] Correlation length $\\xi$ remains finite near 1.5\\,meV, consistent with "
    "earlier work~\\cite{wen1990,kitaev2003} and Eq.~\\eqref{eq:gap}.\n"
    "[CONDITIONS]\n"
    "- Assuming sufficiently large system size $L$.\n"
)

SAMPLE_CLEAN_CANDIDATE = (
    "Assuming sufficiently large system size $L$, our DMRG data suggest that the non-invertible "
    "symmetry does not break in the strong-coupling regime $g \\gg \\Delta$. The correlation length "
    "$\\xi$ remains finite near 1.5\\,meV, in agreement with Refs.~\\cite{kitaev2003} and "
    "\\cite{wen1990} as well as Eq.~\\eqref{eq:gap}."
)

SAMPLE_DRIFT_CANDIDATE = (
    "Assuming sufficiently large system size $L$, our DMRG calculations conclusively prove that "
    "the non-invertible symmetry breaks in the strong-coupling regime $g \\gg \\Delta$. "
    "The correlation length $\\xi$ remains finite near 1.5\\,meV, consistent with "
    "Refs.~\\cite{wen1990,kitaev2003} and Eq.~\\eqref{eq:gap}."
)

SAMPLE_BROKEN_MATH_CANDIDATE = (
    "Assuming sufficiently large system size $L$, our DMRG data suggest that the non-invertible "
    "symmetry does not break in the strong-coupling regime $g \\ll \\Delta$. The correlation length "
    "$\\xi$ remains finite near 1.5\\,meV, consistent with \\cite{wen1990,kitaev2003} and Eq.~\\eqref{eq:gap}."
)

MINIMAL_PHYSANCHOR_TOML = """
project = "cli-test-demo"
root = "."

[[claims]]
id = "C-demo"
kind = "theorem"
statement = "On an $L \\\\times L$ torus, the gap $\\\\Delta$ remains open."
regime = "finite_uniform"
importance = "core"
"""


def test_cli_styles_and_serve_cmd() -> None:
    res_styles = runner.invoke(app, ["styles"])
    assert res_styles.exit_code == 0, res_styles.output
    assert "prl" in res_styles.output
    assert "prb_prx" in res_styles.output

    res_styles_json = runner.invoke(app, ["styles", "--json"])
    assert res_styles_json.exit_code == 0, res_styles_json.output
    parsed_styles = json.loads(res_styles_json.output)
    assert set(parsed_styles.keys()) >= {"prl", "prb_prx"}
    assert parsed_styles["prl"]["lora_id"] == 0
    assert parsed_styles["prb_prx"]["lora_id"] == 1

    res_serve = runner.invoke(app, ["serve-cmd"])
    assert res_serve.exit_code == 0, res_serve.output
    assert "llama-server" in res_serve.output
    assert "--lora-init-without-apply" in res_serve.output
    assert "models/loras/comet-4.1-prelude-f16.gguf,models/loras/comet-4.1-fugue-f16.gguf" in res_serve.output


@pytest.mark.parametrize(
    ("preset", "expected_ctx", "expected_parallel", "expected_ngl"),
    [
        ("default", "4096", "4", "99"),
        ("8gb", "2048", "2", "36"),
        ("12gb", "4096", "4", "99"),
        ("apple-16gb", "2048", "2", "99"),
        ("cpu", "2048", "1", "0"),
    ],
)
def test_cli_serve_cmd_presets_and_shells(
    preset: str,
    expected_ctx: str,
    expected_parallel: str,
    expected_ngl: str | None,
) -> None:
    res_posix = runner.invoke(app, ["serve-cmd", "--preset", preset, "--shell", "posix"])
    assert res_posix.exit_code == 0, res_posix.output
    assert f"--ctx-size {expected_ctx}" in res_posix.output
    assert f"--parallel {expected_parallel}" in res_posix.output
    assert int(expected_ctx) // int(expected_parallel) >= 1024
    assert " \\\n  " in res_posix.output
    assert " `\n  " not in res_posix.output
    if expected_ngl is not None:
        assert f"--n-gpu-layers {expected_ngl}" in res_posix.output
    else:
        assert "--n-gpu-layers" not in res_posix.output

    res_ps = runner.invoke(app, ["serve-cmd", "--preset", preset, "--shell", "powershell"])
    assert res_ps.exit_code == 0, res_ps.output
    assert " `\n  " in res_ps.output
    assert " \\\n  " not in res_ps.output
    # Comma-separated --lora MUST be double-quoted in PowerShell to prevent array splitting
    assert '"models/loras/comet-4.1-prelude-f16.gguf,models/loras/comet-4.1-fugue-f16.gguf"' in res_ps.output


def test_cli_serve_cmd_auto_shell_and_model_quoting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.system", lambda: "Windows")
    res_win = runner.invoke(
        app,
        ["serve-cmd", "--preset", "8gb", "--shell", "auto", "--model", r"C:\My Models\gemma-4-12B-IQ4_XS.gguf"],
    )
    assert res_win.exit_code == 0, res_win.output
    assert " `\n  " in res_win.output
    assert r'"C:\My Models\gemma-4-12B-IQ4_XS.gguf"' in res_win.output

    monkeypatch.setattr("platform.system", lambda: "Darwin")
    res_mac = runner.invoke(app, ["serve-cmd", "--preset", "apple-16gb", "--shell", "auto"])
    assert res_mac.exit_code == 0, res_mac.output
    assert " \\\n  " in res_mac.output
    assert "--ctx-size 2048" in res_mac.output
    assert "--parallel 2" in res_mac.output

    # Invalid preset / shell exit cleanly with code 2
    assert runner.invoke(app, ["serve-cmd", "--preset", "bogus"]).exit_code == 2
    assert runner.invoke(app, ["serve-cmd", "--shell", "cmd"]).exit_code == 2


def test_cli_crlf_and_utf8_bom_files(tmp_path: Path) -> None:
    orig_crlf = tmp_path / "orig_win.tex"
    skel_crlf = tmp_path / "skel_win.txt"
    cand_crlf = tmp_path / "cand_win.tex"

    orig_crlf.write_bytes(b"\xef\xbb\xbf" + SAMPLE_ORIGINAL.replace("\n", "\r\n").encode("utf-8"))
    skel_crlf.write_bytes(b"\xef\xbb\xbf" + SAMPLE_SKELETON_IR.replace("\n", "\r\n").encode("utf-8"))
    cand_crlf.write_bytes(b"\xef\xbb\xbf" + SAMPLE_CLEAN_CANDIDATE.replace("\n", "\r\n").encode("utf-8"))

    res_mask = runner.invoke(app, ["mask", str(orig_crlf)])
    assert res_mask.exit_code == 0, res_mask.output
    masked_payload = json.loads(res_mask.output)
    assert "\r" not in masked_payload["masked"]
    assert not masked_payload["masked"].startswith("\ufeff")

    res_skel = runner.invoke(app, ["check-skeleton", "-o", str(orig_crlf), "-s", str(skel_crlf)])
    assert res_skel.exit_code == 0, res_skel.output
    assert json.loads(res_skel.output)["passed"] is True

    res_audit = runner.invoke(
        app,
        ["audit", "-o", str(orig_crlf), "-t", str(cand_crlf), "-s", str(skel_crlf), "--known-acronyms", "DMRG"],
    )
    assert res_audit.exit_code == 0, res_audit.output
    assert json.loads(res_audit.output)["hard_passed"] is True


def test_cli_detect_env_draft_only_and_physanchor_static(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: None)

    # 1) draft_only workspace (no physanchor.toml)
    draft_dir = tmp_path / "paper_only"
    draft_dir.mkdir()
    res_json = runner.invoke(app, ["detect-env", str(draft_dir), "--no-check-server"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["mode"] == "draft_only"
    assert payload["physanchor_toml"] is None
    assert payload["physanchor_cli_installed"] is False
    assert payload["server_reachable"] is False
    assert payload["platform_os"]
    assert payload["arch"]
    assert payload["hardware_backend_hint"]
    assert "llama_server_path" in payload

    # Human-readable summary via --no-json
    res_human = runner.invoke(app, ["detect-env", str(draft_dir), "--no-check-server", "--no-json"])
    assert res_human.exit_code == 0, res_human.output
    assert "mode: draft_only" in res_human.output
    assert "platform:" in res_human.output
    assert "backend hint:" in res_human.output
    assert "llama-server:" in res_human.output
    assert "recommended workflow:" in res_human.output
    assert "1. 1." not in res_human.output

    # 2) physanchor_static workspace (physanchor.toml present, CLI absent)
    pa_dir = tmp_path / "with_physanchor"
    nested = pa_dir / "sections"
    nested.mkdir(parents=True)
    toml_file = pa_dir / "physanchor.toml"
    toml_file.write_text(MINIMAL_PHYSANCHOR_TOML, encoding="utf-8")

    res_static = runner.invoke(app, ["detect-env", str(nested), "--no-check-server"])
    assert res_static.exit_code == 0, res_static.output
    payload_static = json.loads(res_static.output)
    assert payload_static["mode"] == "physanchor_static"
    assert Path(payload_static["physanchor_toml"]).resolve() == toml_file.resolve()
    assert payload_static["physanchor_cli_installed"] is False


def test_cli_check_skeleton_pass_and_fail(tmp_path: Path) -> None:
    orig_file = tmp_path / "orig.tex"
    good_skel = tmp_path / "good_skel.txt"
    bad_skel = tmp_path / "bad_skel.txt"

    orig_file.write_text(SAMPLE_ORIGINAL, encoding="utf-8")
    good_skel.write_text(SAMPLE_SKELETON_IR, encoding="utf-8")
    # Missing citation and modified math
    bad_skel.write_text(
        "[ROLE] result\n[POINTS]\n"
        "- [rigor: numerical] Correlation length $\\xi$ stays finite for $L$.\n",
        encoding="utf-8",
    )

    res_pass = runner.invoke(
        app,
        ["check-skeleton", "--original", str(orig_file), "--skeleton", str(good_skel)],
    )
    assert res_pass.exit_code == 0, res_pass.output
    data_pass = json.loads(res_pass.output)
    assert data_pass["passed"] is True
    assert data_pass["detected_variant"] == "physanchor_ir"

    res_fail = runner.invoke(
        app,
        ["check-skeleton", "-o", str(orig_file), "-s", str(bad_skel)],
    )
    assert res_fail.exit_code == 2, res_fail.output
    data_fail = json.loads(res_fail.output)
    assert data_fail["passed"] is False
    assert len(data_fail["hard_errors"]) > 0

    res_bad_variant = runner.invoke(
        app,
        ["check-skeleton", "-o", str(orig_file), "-s", str(good_skel), "--variant", "bogus"],
    )
    assert res_bad_variant.exit_code == 2


def test_cli_audit_pass_broken_math_strict_alerts_and_physanchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: None)

    orig_file = tmp_path / "orig.tex"
    skel_file = tmp_path / "skel.txt"
    clean_file = tmp_path / "clean.tex"
    broken_file = tmp_path / "broken.tex"
    drift_file = tmp_path / "drift.tex"
    toml_file = tmp_path / "physanchor.toml"

    orig_file.write_text(SAMPLE_ORIGINAL, encoding="utf-8")
    skel_file.write_text(SAMPLE_SKELETON_IR, encoding="utf-8")
    clean_file.write_text(SAMPLE_CLEAN_CANDIDATE, encoding="utf-8")
    broken_file.write_text(SAMPLE_BROKEN_MATH_CANDIDATE, encoding="utf-8")
    drift_file.write_text(SAMPLE_DRIFT_CANDIDATE, encoding="utf-8")
    toml_file.write_text(MINIMAL_PHYSANCHOR_TOML, encoding="utf-8")

    # 1) Clean candidate passes (exit 0)
    res_clean = runner.invoke(
        app,
        [
            "audit",
            "--original",
            str(orig_file),
            "--candidate",
            str(clean_file),
            "--skeleton",
            str(skel_file),
            "--style",
            "prl",
            "--known-acronyms",
            "DMRG",
        ],
    )
    assert res_clean.exit_code == 0, res_clean.output
    data_clean = json.loads(res_clean.output)
    assert data_clean["hard_passed"] is True
    assert data_clean["hard_errors"] == []
    assert len(data_clean["claim_checklist"]) >= 2
    assert data_clean["physanchor_lint"] is None

    # 2) Broken math fails hard gate (exit 2)
    res_broken = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(broken_file), "--style", "prl"],
    )
    assert res_broken.exit_code == 2, res_broken.output
    data_broken = json.loads(res_broken.output)
    assert data_broken["hard_passed"] is False
    assert len(data_broken["hard_errors"]) > 0

    # 3) Drift alert: non-strict exits 0 (hard checks pass), --strict-alerts exits 2
    res_drift = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(drift_file)],
    )
    assert res_drift.exit_code == 0, res_drift.output
    data_drift = json.loads(res_drift.output)
    assert data_drift["hard_passed"] is True
    assert any(a["severity"] == "high" for a in data_drift["drift_alerts"])

    res_drift_strict = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(drift_file), "--strict-alerts"],
    )
    assert res_drift_strict.exit_code == 2, res_drift_strict.output

    # 4) Optional --physanchor gracefully skips when CLI is not installed
    res_pa = runner.invoke(
        app,
        [
            "audit",
            "-o",
            str(orig_file),
            "-t",
            str(clean_file),
            "--physanchor",
            str(toml_file),
        ],
    )
    assert res_pa.exit_code == 0, res_pa.output
    data_pa = json.loads(res_pa.output)
    assert data_pa["hard_passed"] is True
    assert data_pa["physanchor_lint"] is not None
    assert data_pa["physanchor_lint"]["ran"] is False


def test_cli_friendly_errors_on_missing_file_bad_style_and_unreachable_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing file gives clean exit 1, not raw traceback
    res_missing = runner.invoke(app, ["audit", "-o", str(tmp_path / "nope.tex"), "-t", str(tmp_path / "also_nope.tex")])
    assert res_missing.exit_code == 1
    assert "file not found" in res_missing.output.lower()

    # Unknown style gives clean exit 1
    orig = tmp_path / "o.tex"
    orig.write_text(SAMPLE_ORIGINAL, encoding="utf-8")
    res_style = runner.invoke(app, ["audit", "-o", str(orig), "-t", str(orig), "--style", "nonexistent_journal"])
    assert res_style.exit_code == 1
    assert "unknown style" in res_style.output.lower()

    # Unreachable llama-server gives actionable hint
    async def _fail_connect(*_args, **_kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("asr.cli.draft_paragraph", _fail_connect)
    skel = tmp_path / "skel.txt"
    skel.write_text(SAMPLE_SKELETON_IR, encoding="utf-8")
    res_draft = runner.invoke(
        app,
        ["draft", "--input", str(skel), "--base-url", "http://127.0.0.1:59999"],
    )
    assert res_draft.exit_code == 1
    assert "asr serve-cmd" in res_draft.output


class _FakeMCPServer:
    """Minimal stand-in for MCPServer (mcp 2.x) / FastMCP (mcp 1.x) for offline unit testing."""

    def __init__(self, name: str, *, instructions: str = "", version: str = "") -> None:
        self.name = name
        self.instructions = instructions
        self.version = version
        self.tools: dict[str, object] = {}

    def tool(self):
        def _decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _decorator

    def run(self) -> None:  # pragma: no cover
        pass


def _install_fake_mcp_modules(monkeypatch: pytest.MonkeyPatch, *, variant: str) -> None:
    mcp_pkg = types.ModuleType("mcp")
    server_pkg = types.ModuleType("mcp.server")
    monkeypatch.setitem(sys.modules, "mcp", mcp_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server", server_pkg)

    if variant == "v2":
        mod = types.ModuleType("mcp.server.mcpserver")
        mod.MCPServer = _FakeMCPServer  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", mod)
        monkeypatch.delitem(sys.modules, "mcp.server.fastmcp", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", types.ModuleType("mcp.server.mcpserver"))
        mod = types.ModuleType("mcp.server.fastmcp")
        mod.FastMCP = _FakeMCPServer  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", mod)


@pytest.mark.asyncio
@pytest.mark.parametrize("sdk_variant", ["v2", "v1"])
async def test_mcp_server_registers_and_executes_all_13_tools_offline(
    sdk_variant: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_mcp_modules(monkeypatch, variant=sdk_variant)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    server = build_mcp_server()
    assert isinstance(server, _FakeMCPServer)
    assert len(server.tools) == 13
    assert set(server.tools.keys()) == EXPECTED_MCP_TOOLS
    for tool_name in EXPECTED_MCP_TOOLS:
        assert tool_name in server.instructions, f"{tool_name!r} missing from MCP server instructions"

    # Execute tools end-to-end (except live LLM draft_latex_paragraph which needs backend)
    env_raw = await server.tools["detect_environment"](workspace_dir=str(tmp_path), check_server=False)
    env_data = json.loads(env_raw)
    assert env_data["mode"] == "draft_only"

    styles_raw = await server.tools["list_styles"]()
    styles_data = json.loads(styles_raw)
    assert "prl" in styles_data and "prb_prx" in styles_data

    skel_raw = await server.tools["check_skeleton_draft"](
        original=SAMPLE_ORIGINAL,
        skeleton=SAMPLE_SKELETON_IR,
        variant="auto",
    )
    skel_data = json.loads(skel_raw)
    assert skel_data["passed"] is True
    assert skel_data["detected_variant"] == "physanchor_ir"

    audit_raw = await server.tools["audit_latex_rewrite"](
        original=SAMPLE_ORIGINAL,
        candidate=SAMPLE_CLEAN_CANDIDATE,
        skeleton=SAMPLE_SKELETON_IR,
        style="prl",
        known_acronyms=["DMRG"],
    )
    audit_data = json.loads(audit_raw)
    assert audit_data["hard_passed"] is True
    assert audit_data["fidelity_passed"] is True
    assert len(audit_data["claim_checklist"]) >= 2

    lint_raw = await server.tools["mentor_lint_draft"](text=SAMPLE_CLEAN_CANDIDATE, known_acronyms=["DMRG"])
    lint_data = json.loads(lint_raw)
    assert "issues" in lint_data or "findings" in lint_data or isinstance(lint_data, dict)

    toml_file = tmp_path / "physanchor.toml"
    toml_file.write_text(MINIMAL_PHYSANCHOR_TOML, encoding="utf-8")
    pa_raw = await server.tools["physanchor_to_skeleton"](toml_path=str(toml_file))
    pa_data = json.loads(pa_raw)
    assert "[POINTS]" in pa_data["skeleton_text"]

    tex_file = tmp_path / "paper.tex"
    tex_file.write_text("\\documentclass{revtex4-2}\\begin{document}Hi\\end{document}\n", encoding="utf-8")
    (tmp_path / "paper.log").write_text(
        "[1]\n[2]\nOutput written on paper.pdf (2 pages, 50000 bytes).\n",
        encoding="utf-8",
    )
    build_raw = await server.tools["check_latex_build"](tex_path=str(tex_file), run_build=False, page_limit=4)
    build_data = json.loads(build_raw)
    assert build_data["status"] == "ok"
    assert build_data["page_count"] == 2
    assert build_data["page_limit"] == 4


@pytest.mark.asyncio
@pytest.mark.skipif(
    importlib.util.find_spec("mcp") is None,
    reason="Optional dependency 'mcp' is not installed in .venv",
)
async def test_mcp_server_live_sdk_registers_all_13_tools() -> None:
    server = build_mcp_server()
    tools_result = server.list_tools()
    if inspect.isawaitable(tools_result):
        tools = await tools_result
    else:
        tools = tools_result
    names = {t.name for t in tools}
    assert len(names) == 13
    assert names == EXPECTED_MCP_TOOLS


def test_create_backend_hf_space_and_env_token_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from asr.backend import create_backend
    from asr.config import ServingConfig
    from asr.hf_space import HfSpaceBackend

    monkeypatch.setenv("HF_TOKEN", "hf_env_secret_token")
    serving = ServingConfig(backend="hf_space", base_url="https://alice-asr.hf.space")
    backend = create_backend(serving)
    assert isinstance(backend, HfSpaceBackend)
    assert backend.api_key == "hf_env_secret_token"


def test_cli_draft_hf_space_end_to_end_and_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from asr.masker import mask_text

    skel_file = tmp_path / "skel.txt"
    skel_file.write_text(SAMPLE_SKELETON_IR, encoding="utf-8")
    skel_mask = mask_text(SAMPLE_SKELETON_IR, mask_numbers=True, preserve_comments=True)
    # Build a valid masked candidate matching all placeholders of SAMPLE_SKELETON_IR
    masked_candidate = (
        "Assuming sufficiently large system size <MATH_3>, our DMRG data suggest that the "
        "non-invertible symmetry does not break in the strong-coupling regime <MATH_1>. "
        "The correlation length <MATH_2> remains finite near <NUM_1>, consistent with "
        "earlier work~<CITE_1> and Eq.~<REF_1>.<|end_paragraph|>"
    )
    assert set(skel_mask.mapping.keys()) == {"<MATH_1>", "<MATH_2>", "<MATH_3>", "<NUM_1>", "<CITE_1>", "<REF_1>"}

    captured: dict[str, object] = {"mode": "ok"}

    class _MockGradioHandler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured["auth"] = self.headers.get("Authorization")
            captured["post_path"] = self.path
            captured["post_data"] = body.get("data", [])
            resp = json.dumps({"event_id": "evt-cli-1"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def do_GET(self) -> None:
            if captured["mode"] == "quota_error":
                sse = 'event: error\ndata: "ZeroGPU quota exceeded for today"\n\n'.encode("utf-8")
            else:
                inner = json.dumps(
                    {
                        "style": "prl",
                        "model": "google/gemma-4-12B",
                        "candidates": [
                            {"index": 0, "seed": 42, "raw_text": masked_candidate},
                            {"index": 1, "seed": 43, "raw_text": masked_candidate},
                        ],
                    }
                )
                sse = f"event: complete\ndata: {json.dumps([inner])}\n\n".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockGradioHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("HF_TOKEN", "hf_cli_test_tok")
        res_ok = runner.invoke(
            app,
            [
                "draft",
                "--backend",
                "hf_space",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--style",
                "prl",
                "--n",
                "2",
                "--input",
                str(skel_file),
            ],
        )
        assert res_ok.exit_code == 0, res_ok.output
        assert captured["auth"] == "Bearer hf_cli_test_tok"
        assert captured["post_path"] == "/gradio_api/call/generate_candidates"
        sent_prompt = str(captured["post_data"][0])  # type: ignore[index]
        # Privacy check: Space ONLY receives masked placeholders, NEVER raw LaTeX/citations!
        assert "<MATH_1>" in sent_prompt
        assert "<CITE_1>" in sent_prompt
        assert "wen1990" not in sent_prompt
        assert r"g \gg \Delta" not in sent_prompt

        payload = json.loads(res_ok.output)
        assert payload["passed_count"] == 2
        unmasked = payload["candidates"][0]["unmasked_text"]
        assert r"$g \gg \Delta$" in unmasked
        assert r"\cite{wen1990,kitaev2003}" in unmasked
        assert r"\eqref{eq:gap}" in unmasked

        # Error case: ZeroGPU quota error produces clean exit 1 (no traceback)
        captured["mode"] = "quota_error"
        res_err = runner.invoke(
            app,
            [
                "draft",
                "--backend",
                "hf_space",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--style",
                "prl",
                "--n",
                "1",
                "--input",
                str(skel_file),
            ],
        )
        assert res_err.exit_code == 1
        assert "Error:" in res_err.output
        assert "Traceback" not in res_err.output
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_serve_cmd_urlparse_with_path_and_empty_hf_token_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asr.backend import build_llama_server_command, create_backend
    from asr.config import ServingConfig, load_config
    from asr.hf_space import HfSpaceBackend

    cfg = load_config()
    cfg.serving.base_url = "http://127.0.0.1:8080/v1"
    cmd = build_llama_server_command(cfg)
    host_idx = cmd.index("--host")
    port_idx = cmd.index("--port")
    assert cmd[host_idx + 1] == "127.0.0.1"
    assert cmd[port_idx + 1] == "8080"
    assert "8080/v1" not in cmd

    # Empty HF_TOKEN="" must still fall back to HUGGING_FACE_HUB_TOKEN
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_hub_fallback_tok")
    serving = ServingConfig(backend="hf_space", base_url="https://alice-asr.hf.space")
    backend = create_backend(serving)
    assert isinstance(backend, HfSpaceBackend)
    assert backend.api_key == "hf_hub_fallback_tok"


def test_cli_no_traceback_on_bad_yaml_and_missing_corpus_files(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("serving:\n  backend: [unclosed\n", encoding="utf-8")

    for args in [
        ["styles", "-c", str(bad_yaml)],
        ["detect-env", str(tmp_path), "-c", str(bad_yaml), "--no-check-server"],
        ["export-aiize", str(tmp_path / "missing.jsonl"), str(tmp_path / "out")],
        ["gate-aiized", str(tmp_path / "missing.jsonl"), str(tmp_path / "out")],
        ["harvest", "--recipe", str(tmp_path / "missing_recipe.yaml")],
    ]:
        res = runner.invoke(app, args)
        assert res.exit_code == 1, f"args={args} output={res.output}"
        assert "Error:" in res.output
        assert "Traceback" not in res.output


def test_cli_audit_no_json_human_readable_summary(tmp_path: Path) -> None:
    orig_file = tmp_path / "orig.tex"
    skel_file = tmp_path / "skel.txt"
    clean_file = tmp_path / "clean.tex"
    broken_file = tmp_path / "broken.tex"
    drift_file = tmp_path / "drift.tex"

    orig_file.write_text(SAMPLE_ORIGINAL, encoding="utf-8")
    skel_file.write_text(SAMPLE_SKELETON_IR, encoding="utf-8")
    clean_file.write_text(SAMPLE_CLEAN_CANDIDATE, encoding="utf-8")
    broken_file.write_text(SAMPLE_BROKEN_MATH_CANDIDATE, encoding="utf-8")
    drift_file.write_text(SAMPLE_DRIFT_CANDIDATE, encoding="utf-8")

    res_pass = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(clean_file), "-s", str(skel_file), "--no-json"],
    )
    assert res_pass.exit_code == 0, res_pass.output
    assert "audit verdict: PASS" in res_pass.output
    assert "claim checklist" in res_pass.output

    res_fail = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(broken_file), "--no-json"],
    )
    assert res_fail.exit_code == 2, res_fail.output
    assert "audit verdict: FAIL" in res_fail.output
    assert "hard errors:" in res_fail.output

    res_strict = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(drift_file), "--strict-alerts", "--no-json"],
    )
    assert res_strict.exit_code == 2, res_strict.output
    assert "audit verdict: FAIL (strict-alerts)" in res_strict.output
    assert "drift alerts" in res_strict.output


def test_cli_detect_env_no_json_hf_space_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.env import EnvReport

    fake_report = EnvReport(
        mode="draft_only",
        workspace_dir=str(tmp_path),
        physanchor_toml=None,
        physanchor_cli_installed=False,
        physanchor_cli_path=None,
        physanchor_version=None,
        server_url="https://alice-asr.hf.space",
        server_reachable=True,
        server_lora_adapters=[],
        recommended_workflow=["1. Run asr draft --backend hf_space"],
        notes=["HF Space reachable."],
        platform_os="Linux",
        arch="x86_64",
        llama_server_path=None,
        hardware_backend_hint="Linux -> CUDA / Vulkan / CPU",
        serving_backend="hf_space",
    )
    monkeypatch.setattr("asr.cli.detect_environment", lambda *_a, **_kw: fake_report)

    res = runner.invoke(app, ["detect-env", str(tmp_path), "--no-json"])
    assert res.exit_code == 0, res.output
    assert "server: https://alice-asr.hf.space (reachable, hf_space)" in res.output
    assert "0 LoRA(s)" not in res.output
    assert "llama-server:" not in res.output


@pytest.mark.asyncio
async def test_mcp_validate_latex_draft_entity_conservation_and_crlf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_mcp_modules(monkeypatch, variant="v2")
    server = build_mcp_server()
    validate_fn = server.tools["validate_latex_draft"]
    lint_fn = server.tools["mentor_lint_draft"]

    # 1) P0 repro: sign corruption -J -> +J MUST FAIL
    skel_sign = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- We consider the ferromagnetic Hamiltonian $H = -J \\sum_i Z_i Z_{i+1}$ on a chain.\n"
    )
    cand_flipped = "We consider the ferromagnetic Hamiltonian $H = +J \\sum_i Z_i Z_{i+1}$ on a chain."
    res_flipped = json.loads(await validate_fn(skeleton=skel_sign, candidate=cand_flipped, style="prl"))
    assert res_flipped["passed"] is False
    assert any("missing_math" in e for e in res_flipped["hard_errors"])
    assert any("extra_math" in e for e in res_flipped["hard_errors"])

    # 2) Valid reordered math + split \cite{a,b} MUST PASS
    skel_ok = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- We study the coupling $g \\gg \\Delta$ and correlation length $\\xi$ following Refs.~\\cite{wen1990,kitaev2003}.\n"
    )
    cand_ok = (
        "Following Ref.~\\cite{kitaev2003} and Ref.~\\cite{wen1990}, we examine the correlation length "
        "$\\xi$ in the strong-coupling regime $g \\gg \\Delta$."
    )
    res_ok = json.loads(await validate_fn(skeleton=skel_ok, candidate=cand_ok, style="prl"))
    assert res_ok["passed"] is True, res_ok

    # 3) CRLF (\r\n) inputs MUST normalize cleanly across MCP tools
    res_crlf = json.loads(
        await validate_fn(
            skeleton=skel_ok.replace("\n", "\r\n"),
            candidate=cand_ok.replace("\n", "\r\n"),
            style="prl",
        )
    )
    assert res_crlf["passed"] is True, res_crlf
    lint_crlf = json.loads(await lint_fn(text=cand_ok + "\r\n"))
    assert isinstance(lint_crlf, dict)


@pytest.mark.asyncio
@pytest.mark.skipif(
    importlib.util.find_spec("mcp") is None,
    reason="Optional dependency 'mcp' is not installed in .venv",
)
async def test_mcp_live_sdk_tool_errors_surface_actionable_messages(
    tmp_path: Path,
) -> None:
    from mcp.server.mcpserver.exceptions import ToolError

    # Point at an unreachable local port so draft_latex_paragraph exercises ConnectError -> ToolError
    custom_cfg = tmp_path / "styles_unreachable.yaml"
    base_cfg_text = (Path(__file__).resolve().parents[1] / "configs" / "styles.yaml").read_text(encoding="utf-8")
    custom_cfg.write_text(
        base_cfg_text.replace("http://127.0.0.1:8080", "http://127.0.0.1:59997"),
        encoding="utf-8",
    )
    server = build_mcp_server(config_path=custom_cfg)

    with pytest.raises(ToolError, match="Unknown style"):
        await server.call_tool("validate_latex_draft", {"skeleton": "a", "candidate": "b", "style": "no_such_style"})

    with pytest.raises(ToolError, match="not found"):
        await server.call_tool("physanchor_to_skeleton", {"toml_path": str(tmp_path / "nope.toml")})

    with pytest.raises(ToolError, match="Invalid variant"):
        await server.call_tool(
            "check_skeleton_draft",
            {"original": "a", "skeleton": "- a", "variant": "bogus"},
        )

    with pytest.raises(ToolError, match="Could not connect"):
        await server.call_tool(
            "draft_latex_paragraph",
            {"skeleton": SAMPLE_SKELETON_IR, "style": "prl", "n": 1},
        )

    with pytest.raises(ToolError, match="Unsupported selection_mode"):
        await server.call_tool(
            "draft_latex_paragraph",
            {"skeleton": SAMPLE_SKELETON_IR, "style": "prl", "selection_mode": "bogus"},
        )

    with pytest.raises(ToolError, match="top_k must be >= 1"):
        await server.call_tool(
            "draft_latex_paragraph",
            {"skeleton": SAMPLE_SKELETON_IR, "style": "prl", "top_k": 0},
        )

    with pytest.raises(ToolError, match="Unsupported LaTeX engine"):
        await server.call_tool(
            "check_latex_build",
            {"tex_path": str(tmp_path / "paper.tex"), "engine": "bogus_tex"},
        )

    with pytest.raises(ToolError, match="LaTeX file not found"):
        await server.call_tool(
            "check_latex_build",
            {"tex_path": str(tmp_path / "missing.tex"), "run_build": True},
        )


def test_cli_scan_paper_render_pages_and_context_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass{revtex4-2}
\begin{document}
\begin{abstract}
We study fractional quantum Hall (FQH) physics where one interaction's geometry encodes $\Delta$.
\end{abstract}
\section{Introduction}
Using FQH states, one interaction's geometry controls a reflection-twisted operator.
\end{document}
""",
        encoding="utf-8",
    )
    ctx_file = tmp_path / "paper_context.json"

    res_scan = runner.invoke(
        app,
        ["scan-paper", str(main_tex), "--export-context", str(ctx_file)],
    )
    assert res_scan.exit_code == 0, res_scan.output
    scan_data = json.loads(res_scan.output)
    assert Path(scan_data["exported_context_path"]).is_file()
    assert any(a["acronym"] == "FQH" for a in scan_data["acronym_issues"])
    assert any(j["term"] == "interaction's geometry" for j in scan_data["jargon_findings"])

    res_scan_human = runner.invoke(app, ["scan-paper", str(main_tex), "--no-json"])
    assert res_scan_human.exit_code == 0, res_scan_human.output
    assert "Layer A" in res_scan_human.output
    assert "Layer B" in res_scan_human.output
    assert "Layer C" in res_scan_human.output

    # Edit exported context to register an approved rephrase and test `asr audit --context`
    ctx_raw = json.loads(ctx_file.read_text(encoding="utf-8"))
    ctx_raw["approved_rephrases"] = {
        "interaction's geometry": "spatial support of a single interaction",
        "reflection-twisted": "twisted by spatial reflection",
    }
    ctx_file.write_text(json.dumps(ctx_raw), encoding="utf-8")

    orig_p = tmp_path / "orig.tex"
    cand_p = tmp_path / "cand.tex"
    orig_p.write_text("One interaction's geometry determines a reflection-twisted operator $O$.", encoding="utf-8")
    cand_p.write_text(
        "The spatial support of a single interaction determines an operator $O$ twisted by spatial reflection.",
        encoding="utf-8",
    )

    res_aud = runner.invoke(
        app,
        ["audit", "-o", str(orig_p), "-t", str(cand_p), "--context", str(ctx_file)],
    )
    assert res_aud.exit_code == 0, res_aud.output
    aud_data = json.loads(res_aud.output)
    assert aud_data["hard_passed"] is True
    assert not any(a["code"] == "MISSING_TERMS" for a in aud_data["drift_alerts"])

    # Test `asr render-pages` with mocked pdftoppm
    fake_pdf = tmp_path / "paper.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    pages_dir = tmp_path / "rendered"
    monkeypatch.setattr("asr.pdf_render.detect_pdf_renderer", lambda: ("pdftoppm", "/usr/bin/pdftoppm"))

    def _fake_pdftoppm(cmd, **_kw):
        prefix = Path(cmd[-1])
        pg = cmd[cmd.index("-f") + 1] if "-f" in cmd else "1"
        Path(f"{prefix}-{pg}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("asr.pdf_render.subprocess.run", _fake_pdftoppm)
    res_ren = runner.invoke(
        app,
        ["render-pages", str(fake_pdf), "--out", str(pages_dir), "--pages", "1"],
    )
    assert res_ren.exit_code == 0, res_ren.output
    ren_data = json.loads(res_ren.output)
    assert ren_data["pages_rendered"] == [1]
    assert len(ren_data["image_paths"]) == 1


@pytest.mark.asyncio
async def test_mcp_scan_latex_paper_and_render_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    _install_fake_mcp_modules(monkeypatch, variant="v2")
    server = build_mcp_server()
    main_tex = tmp_path / "paper.tex"
    main_tex.write_text(
        r"\documentclass{revtex4-2}\begin{document}\section{Intro}One interaction's geometry encodes $H$.\end{document}",
        encoding="utf-8",
    )
    ctx_out = tmp_path / "ctx.json"
    raw = await server.tools["scan_latex_paper"](
        main_tex=str(main_tex),
        export_context=str(ctx_out),
    )
    data = json.loads(raw)
    assert Path(data["exported_context_path"]).is_file()
    assert any(j["term"] == "interaction's geometry" for j in data["jargon_findings"])

    fake_pdf = tmp_path / "paper.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    monkeypatch.setattr("asr.pdf_render.detect_pdf_renderer", lambda: ("pdftoppm", "/usr/bin/pdftoppm"))
    monkeypatch.setattr(
        "asr.pdf_render.subprocess.run",
        lambda cmd, **_kw: (
            Path(f"{cmd[-1]}-{cmd[cmd.index('-f') + 1] if '-f' in cmd else '1'}.png").write_bytes(b"\x89PNG"),
            subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
        )[1],
    )
    ren_raw = await server.tools["render_pdf_for_visual_review"](
        pdf_path=str(fake_pdf),
        out_dir=str(tmp_path / "out_pages"),
        pages="1",
    )
    ren_data = json.loads(ren_raw)
    assert ren_data["pages_rendered"] == [1]


def test_cli_check_build_log_only_ok_warnings_page_limit_errors_and_no_json(
    tmp_path: Path,
) -> None:
    tex_file = tmp_path / "letter.tex"
    log_file = tmp_path / "letter.log"
    tex_file.write_text("\\documentclass{revtex4-2}\\begin{document}Hi\\end{document}\n", encoding="utf-8")

    # 1) Missing .log in default --log-only mode -> exit 1 with structured JSON and clean --no-json
    res_missing = runner.invoke(app, ["check-build", str(tex_file)])
    assert res_missing.exit_code == 1, res_missing.output
    data_missing = json.loads(res_missing.output)
    assert data_missing["status"] == "log_missing"
    assert data_missing["engine"] == "log_only"
    assert data_missing["log_path"] is None

    res_missing_human = runner.invoke(app, ["check-build", str(tex_file), "--log-only", "--no-json"])
    assert res_missing_human.exit_code == 1, res_missing_human.output
    assert "status: log_missing" in res_missing_human.output
    assert "log: missing" in res_missing_human.output

    # 2) Clean 4-page PRL log within --page-limit 4 -> exit 0
    log_file.write_text(
        "[1]\n[2]\n[3]\n[4]\nOutput written on letter.pdf (4 pages, 210000 bytes).\n",
        encoding="utf-8",
    )
    res_ok = runner.invoke(app, ["check-build", str(tex_file), "--log-only", "--page-limit", "4"])
    assert res_ok.exit_code == 0, res_ok.output
    data_ok = json.loads(res_ok.output)
    assert data_ok["status"] == "ok"
    assert data_ok["compiled_ok"] is True
    assert data_ok["page_count"] == 4
    assert data_ok["page_limit"] == 4
    assert data_ok["page_limit_exceeded"] is False

    res_ok_human = runner.invoke(
        app,
        ["check-build", str(tex_file), "--page-limit", "4", "--no-json"],
    )
    assert res_ok_human.exit_code == 0, res_ok_human.output
    assert "status: ok" in res_ok_human.output
    assert "engine: log_only" in res_ok_human.output
    assert "pages: 4/4 (within limit)" in res_ok_human.output
    assert "errors: none" in res_ok_human.output

    # 3) Warnings log (undef ref/cite, multiply-defined label, overfull hbox) -> exit 0
    log_file.write_text(
        "LaTeX Warning: Reference `eq:gap' on page 1 undefined on input line 18.\n"
        "Package natbib Warning: Citation `kitaev2003' on page 1 undefined on input line 22.\n"
        "LaTeX Warning: Label `sec:intro' multiply defined.\n"
        "[1]\n"
        "Overfull \\hbox (11.5pt too wide) in paragraph at lines 40--44\n"
        "[]\\OT1/cmr/m/n/10 VeryLongProtrudingLine|\n"
        "[2]\n"
        "Output written on letter.pdf (2 pages, 120000 bytes).\n",
        encoding="utf-8",
    )
    res_warn = runner.invoke(app, ["check-build", str(tex_file), "--overfull-pt", "5.0"])
    assert res_warn.exit_code == 0, res_warn.output
    data_warn = json.loads(res_warn.output)
    assert data_warn["status"] == "warnings"
    assert data_warn["undefined_refs"] == ["eq:gap"]
    assert data_warn["undefined_citations"] == ["kitaev2003"]
    assert data_warn["multiply_defined_labels"] == ["sec:intro"]
    assert len(data_warn["overfull_hboxes"]) == 1
    assert data_warn["suggested_render_pages"] == [1, 2]

    res_warn_human = runner.invoke(app, ["check-build", str(tex_file), "--no-json"])
    assert res_warn_human.exit_code == 0, res_warn_human.output
    assert "status: warnings" in res_warn_human.output
    assert "undefined_refs (1): eq:gap" in res_warn_human.output
    assert "undefined_citations (1): kitaev2003" in res_warn_human.output
    assert "multiply_defined_labels (1): sec:intro" in res_warn_human.output
    assert "overfull_hboxes (>= 5pt, 1):" in res_warn_human.output
    assert "11.5pt (p.2, L40-44)" in res_warn_human.output
    assert "suggested_render_pages: 1,2" in res_warn_human.output

    # Raising --overfull-pt above 11.5 filters out the box
    res_high_pt = runner.invoke(app, ["check-build", str(tex_file), "--overfull-pt", "15.0"])
    assert res_high_pt.exit_code == 0, res_high_pt.output
    assert json.loads(res_high_pt.output)["overfull_hboxes"] == []

    # 4) Page limit exceeded (5 pages > 4) -> exit 1 with JSON and --no-json
    log_file.write_text(
        "[1]\n[2]\n[3]\n[4]\n[5]\nOutput written on letter.pdf (5 pages, 260000 bytes).\n",
        encoding="utf-8",
    )
    res_limit = runner.invoke(app, ["check-build", str(tex_file), "--page-limit", "4"])
    assert res_limit.exit_code == 1, res_limit.output
    data_limit = json.loads(res_limit.output)
    assert data_limit["status"] == "failed"
    assert data_limit["page_limit_exceeded"] is True
    assert data_limit["suggested_render_pages"] == [4, 5]

    res_limit_human = runner.invoke(
        app,
        ["check-build", str(tex_file), "--page-limit", "4", "--no-json"],
    )
    assert res_limit_human.exit_code == 1, res_limit_human.output
    assert "pages: 5/4 (EXCEEDED)" in res_limit_human.output
    assert "suggested_render_pages: 4,5" in res_limit_human.output

    # 5) TeX compilation error -> exit 1
    log_file.write_text(
        "[1]\n! Undefined control sequence.\nl.12 \\bogusmacro\n",
        encoding="utf-8",
    )
    res_err = runner.invoke(app, ["check-build", str(tex_file), "--no-json"])
    assert res_err.exit_code == 1, res_err.output
    assert "status: failed" in res_err.output
    assert "errors (1):" in res_err.output
    assert "! Undefined control sequence." in res_err.output


def test_cli_check_build_run_build_and_validation_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    tex_file = tmp_path / "main.tex"
    log_file = tmp_path / "main.log"
    tex_file.write_text("\\documentclass{article}\\begin{document}Hi\\end{document}\n", encoding="utf-8")

    # 1) --run-build when engine is missing -> exit 1 with JSON status=engine_missing
    monkeypatch.setattr("asr.build_check.shutil.which", lambda _cmd: None)
    res_no_eng = runner.invoke(app, ["check-build", str(tex_file), "--run-build"])
    assert res_no_eng.exit_code == 1, res_no_eng.output
    data_no_eng = json.loads(res_no_eng.output)
    assert data_no_eng["status"] == "engine_missing"
    assert data_no_eng["engine"] == "unavailable"

    # 2) --run-build with mocked pdflatex -> exit 0 with JSON status=ok
    monkeypatch.setattr(
        "asr.build_check.shutil.which",
        lambda cmd: "/usr/bin/pdflatex" if cmd == "pdflatex" else None,
    )

    def _fake_tex(cmd, **_kwargs):
        log_file.write_text(
            "[1]\n[2]\nOutput written on main.pdf (2 pages, 90000 bytes).\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("asr.build_check.subprocess.run", _fake_tex)
    res_run = runner.invoke(
        app,
        [
            "check-build",
            str(tex_file),
            "--run-build",
            "--engine",
            "pdflatex",
            "--timeout",
            "60",
            "--page-limit",
            "4",
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    data_run = json.loads(res_run.output)
    assert data_run["status"] == "ok"
    assert data_run["engine"] == "pdflatex"
    assert data_run["page_count"] == 2

    # 3) Option validation and filesystem error handling (no tracebacks)
    assert runner.invoke(app, ["check-build", str(tex_file), "--engine", "bogus"]).exit_code == 2
    assert runner.invoke(app, ["check-build", str(tex_file), "--overfull-pt", "-1"]).exit_code == 2
    assert runner.invoke(app, ["check-build", str(tex_file), "--page-limit", "0"]).exit_code == 2
    assert runner.invoke(app, ["check-build", str(tex_file), "--timeout", "0"]).exit_code == 2
    assert runner.invoke(app, ["check-build", str(tmp_path)]).exit_code == 1
    assert runner.invoke(app, ["check-build", str(tmp_path / "missing.tex"), "--run-build"]).exit_code == 1


def test_cli_draft_and_rewrite_v41_selection_mix_locked_terms_top_k_and_no_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.backend import InferenceBackend, RawCandidate

    # Skeleton with display math + parenthesized equation ref + locked term candidate
    skeleton_text = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- The Hamiltonian reads\n"
        "\\[ H = -J \\sum_i Z_i Z_{i+1}. \\]\n"
        "- Our DMRG study shows the [[non-invertible symmetry]] survives near 1.5\\,meV, "
        "following Eq.~(\\ref{eq:gap}) and Ref.~\\cite{wen1990}.\n"
    )
    skel_file = tmp_path / "skel_v41.txt"
    skel_file.write_text(skeleton_text, encoding="utf-8")

    # Candidate A (prb_prx): high style quality, needs auto-repair (DMATH spacing + eqref parens),
    # triggers canonical restoration ("noninvertible symmetry" -> "non-invertible symmetry"),
    # and misses one explicit --locked-term ("correlation length") -> NEEDS_REPAIR
    cand_style_best_needs_repair = (
        "Our DMRG study shows that the non-invertible symmetry survives near <NUM_1> "
        "for the model<DMATH_1>following Eq.~<REF_1> and Ref.~<CITE_1>.<|end_paragraph|>"
    )
    # Candidate B (prl): clean (contains all placeholders + both locked terms, lower case restored)
    # but has adjacent 4-gram repetition + AI-ism so higher style_penalty
    cand_clean_higher_penalty = (
        "Furthermore, it is worth noting that the non-invertible symmetry with correlation length "
        "governs the model <DMATH_1> near <NUM_1>, as shown in Eq.~(<REF_1>) and Ref.~<CITE_1>. "
        "Indeed the non-invertible symmetry with correlation length persists across the phase.<|end_paragraph|>"
    )
    # Candidate C (prb_prx): clean with canonical hyphen restoration ("Non–Invertible Symmetry")
    cand_clean_restored = (
        "In our DMRG analysis, the Non–Invertible Symmetry and correlation length govern "
        "the model <DMATH_1> near <NUM_1>, consistent with Eq.~(<REF_1>) and Ref.~<CITE_1>.<|end_paragraph|>"
    )

    class _MockMixedBackend(InferenceBackend):
        async def generate_candidates(self, prompt, style, *, n, base_seed=42):
            if style.lora_id == 1:
                texts = [cand_style_best_needs_repair, cand_clean_restored]
            else:
                texts = [cand_clean_higher_penalty, cand_clean_higher_penalty]
            return [
                RawCandidate(
                    index=i,
                    seed=base_seed + i,
                    raw_text=texts[i % len(texts)],
                    cleaned_text=texts[i % len(texts)].replace("<|end_paragraph|>", "").strip(),
                    adapter_label=style.display_name,
                )
                for i in range(n)
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _serving: _MockMixedBackend())

    # 1) `asr draft` with --selection-mode style_first, --mix, repeatable --locked-term, --top-k (JSON)
    # Under v4.3 Fidelity-Tiered ranking, Tier-0 clean candidates ALWAYS outrank Tier-2 missing-locked-term
    # candidates, so --top-k 2 returns the 2 clean Tier-0 candidates (with crispest voice first).
    res_json_top2 = runner.invoke(
        app,
        [
            "draft",
            "--input",
            str(skel_file),
            "--style",
            "prl",
            "--selection-mode",
            "style_first",
            "--mix",
            "prb_prx:2,prl:2",
            "--locked-term",
            "non-invertible symmetry",
            "--locked-term",
            "correlation length",
            "--top-k",
            "2",
            "--json",
        ],
    )
    assert res_json_top2.exit_code == 0, res_json_top2.output
    data_top2 = json.loads(res_json_top2.output)
    assert data_top2["selection_mode"] == "style_first"
    assert data_top2["mix_plan"] == [["prb_prx", 2], ["prl", 2]]
    assert data_top2["locked_terms"] == ["non-invertible symmetry", "correlation length"]
    assert len(data_top2["candidates"]) == 2
    assert data_top2["tier0_count"] == 2
    assert data_top2["clean_count"] == 2
    assert data_top2["candidates"][0]["fidelity_tier"] == 0
    assert data_top2["best_style_index"] == 0
    assert data_top2["best_clean_index"] == 0

    # Without --top-k truncation, all 3 unique candidates appear: Tier-0 first, Tier-2 missing-locked-term last
    res_json = runner.invoke(
        app,
        [
            "draft",
            "--input",
            str(skel_file),
            "--style",
            "prl",
            "--selection-mode",
            "style_first",
            "--mix",
            "prb_prx:2,prl:2",
            "--locked-term",
            "non-invertible symmetry",
            "--locked-term",
            "correlation length",
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert len(data["candidates"]) == 3
    assert [c["fidelity_tier"] for c in data["candidates"]] == [0, 0, 2]
    assert data["tier0_count"] == 2
    assert data["clean_count"] == 2
    assert data["repairable_count"] == 1
    assert data["candidates"][2]["needs_redraft"] is True
    # Verify auto-repair, canonical restoration, repair_needed, and adapter_label metadata
    all_auto = [r for c in data["candidates"] for r in c["auto_repairs_applied"]]
    all_canon = [r for c in data["candidates"] for r in c["canonical_restorations"]]
    all_repairs = [r for c in data["candidates"] for r in c["repair_needed"]]
    assert "dmath_spacing" in all_auto
    assert "eqref_parens" in all_auto
    assert any("non-invertible symmetry" in item for item in all_canon)
    assert "missing_locked_term:correlation length" in all_repairs

    # 2) `asr draft --no-json` human output displays all v4.1 + v4.3 diagnostics cleanly
    res_human = runner.invoke(
        app,
        [
            "draft",
            "-i",
            str(skel_file),
            "--selection-mode",
            "style_first",
            "--mix",
            "prb_prx:2,prl:2",
            "--locked-term",
            "non-invertible symmetry",
            "--locked-term",
            "correlation length",
            "--no-json",
        ],
    )
    assert res_human.exit_code == 0, res_human.output
    out = res_human.output
    assert "selection_mode: style_first" in out
    assert "locked_terms: non-invertible symmetry, correlation length" in out
    assert "clean_count=" in out
    assert "repairable_count=" in out
    assert "tier0_count=2" in out
    assert "early_stopped=False" in out
    assert "redraft_rounds_run=0" in out
    assert "fidelity_tier=0" in out
    assert "fidelity_tier=2" in out
    assert "high_drift_count=" in out
    assert "best_style_index:" in out
    assert "best_clean_index:" in out
    assert "adapter_label=prb_prx" in out
    assert "style_penalty=" in out
    assert "adjacent_4gram_repeats=" in out
    assert "NEEDS_REPAIR" in out
    assert "is_clean=False" in out
    assert "is_clean=True" in out
    assert "auto_repairs_applied:" in out
    assert "canonical_restorations:" in out
    assert "repair_needed:" in out
    assert "missing_locked_term:correlation length" in out

    # 3) `asr draft --selection-mode clean_first` drops repairable candidates
    res_clean_first = runner.invoke(
        app,
        [
            "draft",
            "-i",
            str(skel_file),
            "--selection-mode",
            "clean_first",
            "--mix",
            "prb_prx:2,prl:2",
            "--locked-term",
            "correlation length",
        ],
    )
    assert res_clean_first.exit_code == 0, res_clean_first.output
    clean_data = json.loads(res_clean_first.output)
    assert clean_data["selection_mode"] == "clean_first"
    assert clean_data["repairable_count"] == 0
    assert all(c["is_clean"] for c in clean_data["candidates"])

    # 4) `asr rewrite` alias forwards the exact same v4.1 options
    res_alias = runner.invoke(
        app,
        [
            "rewrite",
            "-i",
            str(skel_file),
            "--selection-mode",
            "style_first",
            "--mix",
            "prb_prx,prl",
            "--n",
            "4",
            "--locked-term",
            "correlation length",
            "--top-k",
            "1",
            "--no-json",
        ],
    )
    assert res_alias.exit_code == 0, res_alias.output
    assert "selection_mode: style_first" in res_alias.output
    assert "candidates: 1 returned" in res_alias.output

    # 5) Invalid --selection-mode / --top-k exit 2; unknown style in --mix exits 1 cleanly
    res_bad_mode = runner.invoke(app, ["draft", "-i", str(skel_file), "--selection-mode", "bogus"])
    assert res_bad_mode.exit_code == 2
    assert "Error:" in res_bad_mode.output

    for bad_cmd in [
        ["draft", "-i", str(skel_file), "--top-k", "0"],
        ["draft", "-i", str(skel_file), "--top-k", "-1"],
        ["rewrite", "-i", str(skel_file), "--top-k", "0"],
    ]:
        res_bad_k = runner.invoke(app, bad_cmd)
        assert res_bad_k.exit_code == 2, f"cmd={bad_cmd} output={res_bad_k.output}"
        assert "--top-k must be >= 1" in res_bad_k.output

    res_bad_mix = runner.invoke(app, ["draft", "-i", str(skel_file), "--mix", "no_such_journal:2"])
    assert res_bad_mix.exit_code == 1
    assert "Error:" in res_bad_mix.output
    assert "Traceback" not in res_bad_mix.output


def test_cli_audit_locked_terms_json_and_no_json(tmp_path: Path) -> None:
    orig_file = tmp_path / "orig.tex"
    cand_file = tmp_path / "cand.tex"
    orig_file.write_text(SAMPLE_ORIGINAL, encoding="utf-8")
    cand_file.write_text(SAMPLE_CLEAN_CANDIDATE, encoding="utf-8")

    # 1) Present locked terms pass (exit 0)
    res_pass = runner.invoke(
        app,
        [
            "audit",
            "-o",
            str(orig_file),
            "-t",
            str(cand_file),
            "--known-acronyms",
            "DMRG",
            "--locked-term",
            "non-invertible symmetry",
            "--locked-term",
            "correlation length",
        ],
    )
    assert res_pass.exit_code == 0, res_pass.output
    data_pass = json.loads(res_pass.output)
    assert data_pass["hard_passed"] is True
    assert data_pass["locked_terms"] == ["non-invertible symmetry", "correlation length"]
    assert data_pass["missing_locked_terms"] == []

    # 2) Missing locked term fails hard gate (exit 2) in JSON
    res_miss = runner.invoke(
        app,
        [
            "audit",
            "-o",
            str(orig_file),
            "-t",
            str(cand_file),
            "--locked-term",
            "non-invertible symmetry",
            "--locked-term",
            "topological order",
        ],
    )
    assert res_miss.exit_code == 2, res_miss.output
    data_miss = json.loads(res_miss.output)
    assert data_miss["hard_passed"] is False
    assert data_miss["missing_locked_terms"] == ["topological order"]
    assert "missing_locked_term:topological order" in data_miss["hard_errors"]
    assert any(a["code"] == "MISSING_LOCKED_TERM" for a in data_miss["drift_alerts"])

    # 3) Missing locked term printed cleanly in --no-json output
    res_miss_human = runner.invoke(
        app,
        [
            "audit",
            "-o",
            str(orig_file),
            "-t",
            str(cand_file),
            "--locked-term",
            "non-invertible symmetry",
            "--locked-term",
            "topological order",
            "--no-json",
        ],
    )
    assert res_miss_human.exit_code == 2, res_miss_human.output
    assert "audit verdict: FAIL" in res_miss_human.output
    assert "locked_terms: non-invertible symmetry, topological order" in res_miss_human.output
    assert "missing_locked_terms: topological order" in res_miss_human.output


@pytest.mark.asyncio
async def test_mcp_draft_audit_and_check_build_v41(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from asr.backend import InferenceBackend, RawCandidate
    from asr.mcp_server import _resolve_tool_error_cls

    _install_fake_mcp_modules(monkeypatch, variant="v2")
    tool_error_cls = _resolve_tool_error_cls()
    server = build_mcp_server()

    # 1) MCP draft_latex_paragraph with v4.1 params + backward-compatible call
    masked_clean = (
        "Assuming sufficiently large system size <MATH_3>, our DMRG data suggest that the "
        "non-invertible symmetry does not break in the strong-coupling regime <MATH_1>. "
        "The correlation length <MATH_2> remains finite near <NUM_1>, consistent with "
        "earlier work~<CITE_1> and Eq.~<REF_1>."
    )
    masked_alt = (
        "For sufficiently large <MATH_3>, DMRG calculations indicate that the non-invertible "
        "symmetry persists at <MATH_1>, while the correlation length <MATH_2> stays finite "
        "around <NUM_1>, matching Refs.~<CITE_1> and Eq.~<REF_1>."
    )

    class _MockMCPBackend(InferenceBackend):
        async def generate_candidates(self, prompt, style, *, n, base_seed=42):
            pool = [masked_clean, masked_alt]
            return [
                RawCandidate(
                    index=i,
                    seed=base_seed + i,
                    raw_text=pool[i % len(pool)],
                    cleaned_text=pool[i % len(pool)],
                    adapter_label=style.display_name,
                )
                for i in range(n)
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _serving: _MockMCPBackend())

    # Backward-compatible call (only original args)
    draft_compat_raw = await server.tools["draft_latex_paragraph"](
        skeleton=SAMPLE_SKELETON_IR,
        style="prl",
        n=2,
        seed=42,
    )
    draft_compat = json.loads(draft_compat_raw)
    assert draft_compat["selection_mode"] == "style_first"
    assert draft_compat["passed_count"] == 2

    # Full v4.1 call with selection_mode, mix, locked_terms, top_k
    draft_v41_raw = await server.tools["draft_latex_paragraph"](
        skeleton=SAMPLE_SKELETON_IR,
        style="prl",
        n=4,
        seed=100,
        selection_mode="clean_first",
        mix="prb_prx:2,prl:2",
        locked_terms=["non-invertible symmetry", "correlation length"],
        top_k=1,
    )
    draft_v41 = json.loads(draft_v41_raw)
    assert draft_v41["selection_mode"] == "clean_first"
    assert draft_v41["mix_plan"] == [["prb_prx", 2], ["prl", 2]]
    assert draft_v41["locked_terms"] == ["non-invertible symmetry", "correlation length"]
    assert len(draft_v41["candidates"]) == 1
    assert draft_v41["candidates"][0]["is_clean"] is True
    assert draft_v41["candidates"][0]["adapter_label"] in {"prb_prx", "prl"}

    with pytest.raises(tool_error_cls, match="Unknown style"):
        await server.tools["draft_latex_paragraph"](
            skeleton=SAMPLE_SKELETON_IR,
            style="prl",
            mix="bogus_style:2",
        )

    for bad_k in (0, -2):
        with pytest.raises(tool_error_cls, match="top_k must be >= 1"):
            await server.tools["draft_latex_paragraph"](
                skeleton=SAMPLE_SKELETON_IR,
                style="prl",
                top_k=bad_k,
            )

    # 2) MCP audit_latex_rewrite with locked_terms
    audit_ok_raw = await server.tools["audit_latex_rewrite"](
        original=SAMPLE_ORIGINAL,
        candidate=SAMPLE_CLEAN_CANDIDATE,
        style="prl",
        known_acronyms=["DMRG"],
        locked_terms=["non-invertible symmetry"],
    )
    audit_ok = json.loads(audit_ok_raw)
    assert audit_ok["hard_passed"] is True
    assert audit_ok["locked_terms"] == ["non-invertible symmetry"]
    assert audit_ok["missing_locked_terms"] == []

    audit_miss_raw = await server.tools["audit_latex_rewrite"](
        original=SAMPLE_ORIGINAL,
        candidate=SAMPLE_CLEAN_CANDIDATE,
        style="prl",
        locked_terms=["non-invertible symmetry", "topological order"],
    )
    audit_miss = json.loads(audit_miss_raw)
    assert audit_miss["hard_passed"] is False
    assert audit_miss["missing_locked_terms"] == ["topological order"]
    assert any(a["code"] == "MISSING_LOCKED_TERM" for a in audit_miss["drift_alerts"])

    # 3) MCP check_latex_build (log_missing, log_only ok, page_limit exceeded, run_build mocked)
    tex_file = tmp_path / "manuscript.tex"
    log_file = tmp_path / "manuscript.log"
    tex_file.write_text("\\documentclass{revtex4-2}\\begin{document}Hi\\end{document}\n", encoding="utf-8")

    b_missing = json.loads(await server.tools["check_latex_build"](tex_path=str(tex_file)))
    assert b_missing["status"] == "log_missing"

    log_file.write_text(
        "[1]\n[2]\n[3]\n[4]\nOutput written on manuscript.pdf (4 pages, 180000 bytes).\n",
        encoding="utf-8",
    )
    b_ok = json.loads(
        await server.tools["check_latex_build"](
            tex_path=str(tex_file),
            run_build=False,
            overfull_threshold_pt=5.0,
            page_limit=4,
        )
    )
    assert b_ok["status"] == "ok"
    assert b_ok["page_count"] == 4
    assert b_ok["page_limit_exceeded"] is False

    b_over = json.loads(
        await server.tools["check_latex_build"](
            tex_path=str(tex_file),
            run_build=False,
            page_limit=3,
        )
    )
    assert b_over["status"] == "failed"
    assert b_over["page_limit_exceeded"] is True
    assert b_over["suggested_render_pages"] == [3, 4]

    monkeypatch.setattr(
        "asr.build_check.shutil.which",
        lambda cmd: "/usr/bin/pdflatex" if cmd == "pdflatex" else None,
    )
    monkeypatch.setattr(
        "asr.build_check.subprocess.run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )
    b_run = json.loads(
        await server.tools["check_latex_build"](
            tex_path=str(tex_file),
            run_build=True,
            engine="pdflatex",
            page_limit=4,
            timeout_seconds=60,
        )
    )
    assert b_run["status"] == "ok"
    assert b_run["engine"] == "pdflatex"
    assert b_run["page_count"] == 4

    with pytest.raises(tool_error_cls, match="directory"):
        await server.tools["check_latex_build"](tex_path=str(tmp_path))

    with pytest.raises(tool_error_cls, match="Unsupported LaTeX engine"):
        await server.tools["check_latex_build"](tex_path=str(tex_file), engine="bad_engine")


def test_cli_version_help_panels_and_mcp_help() -> None:
    import re
    import subprocess

    from asr import __version__

    assert __version__ == "5.5.0"
    expected_version = f"Stylus {__version__} (Comet-4.1-Prelude / Comet-4.1-Fugue)"

    for flag in ("--version", "-V"):
        res_ver = runner.invoke(app, [flag])
        assert res_ver.exit_code == 0, res_ver.output
        assert res_ver.output.strip() == expected_version

    res_help = runner.invoke(app, ["--help"], env={"COLUMNS": "120", "NO_COLOR": "1"})
    assert res_help.exit_code == 0, res_help.output
    clean_help = re.sub(r"\x1b\[[0-9;]*m", "", res_help.output)
    for panel in (
        "Manuscript Review (Phase 1)",
        "Style-First Drafting & Audit (Phase 2)",
        "Model Serving & Styles",
        "LaTeX & PhysAnchor Utilities",
        "Corpus & Training Tools",
    ):
        assert panel in clean_help, f"Missing help panel {panel!r} in:\n{clean_help}"
    assert "serve" in clean_help
    assert "redraft" in clean_help
    assert "draft-batch" in clean_help
    assert "Comet-4.1-Prelude" in clean_help
    assert "Comet-4.1-Fugue" in clean_help

    proc_mcp = subprocess.run(
        [sys.executable, "-m", "asr.mcp_server", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_mcp.returncode == 0, proc_mcp.stderr
    mcp_help_flat = " ".join(proc_mcp.stdout.split())
    assert "Stylus MCP server (stdio, 13 tools) — powered by Comet-4.1-Prelude / Comet-4.1-Fugue" in mcp_help_flat


def test_cli_colab_serve_tunnel_transport_delegates_to_run_colab_tunnel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asr import colab as asr_colab

    calls: list[dict[str, object]] = []

    def _fake_run_colab_tunnel(
        session: str = "asr-serve",
        *,
        local_port: int = 8080,
        remote_port: int = 18080,
        transport: str = "auto",
        identity: str | None = None,
    ) -> int:
        calls.append(
            {
                "session": session,
                "local_port": local_port,
                "remote_port": remote_port,
                "transport": transport,
                "identity": identity,
            }
        )
        return 0

    monkeypatch.setattr(asr_colab, "run_colab_tunnel", _fake_run_colab_tunnel, raising=False)

    for transport_val in ("auto", "ssh", "exec_bridge"):
        res = runner.invoke(
            app,
            [
                "colab-serve",
                "tunnel",
                "--session",
                "my-sess",
                "--local-port",
                "8085",
                "--remote-port",
                "18085",
                "--transport",
                transport_val,
            ],
        )
        assert res.exit_code == 0, res.output

    assert [c["transport"] for c in calls] == ["auto", "ssh", "exec_bridge"]
    assert all(c["session"] == "my-sess" and c["local_port"] == 8085 and c["remote_port"] == 18085 for c in calls)

    res_bad = runner.invoke(app, ["colab-serve", "tunnel", "--transport", "carrier_pigeon"])
    assert res_bad.exit_code == 2
    assert "invalid --transport" in res_bad.output.lower()


def test_cli_draft_v43_context_forbidden_terms_adaptive_waves_and_auto_redraft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.backend import InferenceBackend, RawCandidate

    orig_text = (
        "For any multiplicity-free spectrum satisfying $N \\mid L$, the variational upper bound "
        "$E_{\\mathrm{QP}}(0)$ controls the excitation energy in Eq.~\\eqref{eq:bound}."
    )
    skel_text = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: derivation] The variational upper bound $E_{\\mathrm{QP}}(0)$ controls the excitation energy in Eq.~\\eqref{eq:bound}.\n"
        "[CONDITIONS]\n"
        "- Holds for any multiplicity-free spectrum with $N \\mid L$.\n"
    )
    orig_file = tmp_path / "orig.tex"
    skel_file = tmp_path / "skel.txt"
    ctx_file = tmp_path / "paper_context.json"
    rules_file = tmp_path / ".asr-rules.yaml"
    orig_file.write_text(orig_text, encoding="utf-8")
    skel_file.write_text(skel_text, encoding="utf-8")
    ctx_file.write_text(
        json.dumps(
            {
                "approved_rephrases": {"interaction's geometry": "spatial support of a single interaction"},
                "banned_phrases": ["new mechanism"],
                "known_acronyms": ["DMRG"],
            }
        ),
        encoding="utf-8",
    )
    rules_file.write_text("banned_phrases:\n  - 'for the first time'\n", encoding="utf-8")

    # Round 1 uses forbidden phrase "new mechanism" (auto-loaded from context!) and drops multiplicity-free;
    # Round 2 (auto-redraft) preserves everything cleanly without forbidden terms.
    call_log: list[dict[str, object]] = []

    class _MockV43Backend(InferenceBackend):
        async def generate_candidates(
            self, prompt, style, *, n, base_seed=42, max_tokens_override=None
        ):
            call_log.append(
                {"n": n, "base_seed": base_seed, "max_tokens_override": max_tokens_override, "prompt": prompt}
            )
            if base_seed >= 1000 or len(call_log) > 1 and base_seed != 42:
                txt = (
                    "For any multiplicity-free spectrum satisfying <MATH_2>, the variational upper bound "
                    "<MATH_1> controls the excitation energy in Eq.~<REF_1>."
                )
            elif len(call_log) == 1:
                txt = (
                    "Via a new mechanism for <MATH_2>, the variational upper bound "
                    "<MATH_1> controls the excitation energy in Eq.~<REF_1>."
                )
            else:
                txt = (
                    "For any multiplicity-free spectrum satisfying <MATH_2>, the variational upper bound "
                    "<MATH_1> controls the excitation energy in Eq.~<REF_1>."
                )
            return [
                RawCandidate(
                    index=i,
                    seed=base_seed + i,
                    raw_text=txt,
                    cleaned_text=txt,
                    adapter_label=style.display_name,
                )
                for i in range(n)
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _serving: _MockV43Backend())

    # 1) Auto-redraft triggers because Round 1 hit context banned_phrases ("new mechanism") + dropped auto-locked "multiplicity-free"
    res_redraft = runner.invoke(
        app,
        [
            "draft",
            "--input",
            str(skel_file),
            "--original",
            str(orig_file),
            "--must-preserve",
            r"$N \mid L$",
            "--forbidden-term",
            "bulk gap",
            "--max-words",
            "80",
            "--context",
            str(ctx_file),
            "--rules",
            str(rules_file),
            "--n",
            "2",
            "--auto-redraft",
            "--auto-lock-premises",
            "--json",
        ],
    )
    assert res_redraft.exit_code == 0, res_redraft.output
    data = json.loads(res_redraft.output)
    assert data["redraft_rounds_run"] == 1
    assert data["tier0_count"] >= 1
    assert data["candidates"][0]["fidelity_tier"] == 0
    assert data["candidates"][0]["high_drift_count"] == 0
    assert "multiplicity-free" in data["auto_locked_premises"]
    # Verify banned phrase from context was flagged on the Tier-2 candidate
    tier2 = [c for c in data["candidates"] if c["fidelity_tier"] == 2]
    assert tier2 and any("forbidden_term:new mechanism" in r for r in tier2[0]["repair_needed"])

    # 2) Adaptive waves early-stop when wave 1 lands a clean Tier-0 candidate
    call_log.clear()

    class _FastCleanBackend(InferenceBackend):
        async def generate_candidates(
            self, prompt, style, *, n, base_seed=42, max_tokens_override=None
        ):
            call_log.append({"n": n, "base_seed": base_seed})
            txt = (
                "For any multiplicity-free spectrum satisfying <MATH_2>, the variational upper bound "
                "<MATH_1> controls the excitation energy in Eq.~<REF_1>."
            )
            return [
                RawCandidate(
                    index=i,
                    seed=base_seed + i,
                    raw_text=txt,
                    cleaned_text=txt,
                    adapter_label=style.display_name,
                )
                for i in range(n)
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _serving: _FastCleanBackend())
    res_wave = runner.invoke(
        app,
        [
            "draft",
            "-i",
            str(skel_file),
            "--original",
            str(orig_file),
            "--n",
            "4",
            "--adaptive-waves",
            "--no-json",
        ],
    )
    assert res_wave.exit_code == 0, res_wave.output
    assert len(call_log) == 1 and call_log[0]["n"] == 2
    assert "tier0_count=1" in res_wave.output
    assert "early_stopped=True" in res_wave.output
    assert "redraft_rounds_run=0" in res_wave.output
    assert "fidelity_tier=0" in res_wave.output
    assert "high_drift_count=0" in res_wave.output

    # Invalid --max-words exits cleanly with code 2
    assert runner.invoke(app, ["draft", "-i", str(skel_file), "--max-words", "0"]).exit_code == 2


def test_cli_redraft_and_draft_batch_json_jsonl_and_human(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.backend import InferenceBackend, RawCandidate

    skel_text = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        "- [rigor: derivation] The excitation energy satisfies Eq.~\\eqref{eq:bound} for $E_{\\mathrm{QP}}(0)$.\n"
        "[CONDITIONS]\n"
        "- Holds for multiplicity-free spectra with $N \\mid L$.\n"
    )
    orig_text = (
        "For multiplicity-free spectra with $N \\mid L$, the variational upper bound "
        "$E_{\\mathrm{QP}}(0)$ satisfies Eq.~\\eqref{eq:bound}."
    )
    skel_file = tmp_path / "skel.txt"
    orig_file = tmp_path / "orig.tex"
    skel_file.write_text(skel_text, encoding="utf-8")
    orig_file.write_text(orig_text, encoding="utf-8")

    seen_prompts: list[str] = []

    class _MockRedraftBatchBackend(InferenceBackend):
        async def generate_candidates(
            self, prompt, style, *, n, base_seed=42, max_tokens_override=None
        ):
            seen_prompts.append(prompt)
            # Detect which placeholders appear in prompt so both redraft and batch items pass cleanly
            if "<MATH_2>" in prompt and "<REF_1>" in prompt:
                txt = (
                    "For multiplicity-free spectra satisfying <MATH_2>, the variational upper bound "
                    "<MATH_1> obeys Eq.~<REF_1>."
                )
            else:
                txt = "The Hamiltonian <MATH_1> preserves the symmetry in our analysis."
            return [
                RawCandidate(
                    index=i,
                    seed=base_seed + i,
                    raw_text=txt,
                    cleaned_text=txt,
                    adapter_label=style.display_name,
                )
                for i in range(n)
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _serving: _MockRedraftBatchBackend())

    # 1) `stylus redraft` JSON + human output
    res_rd = runner.invoke(
        app,
        [
            "redraft",
            "--input",
            str(skel_file),
            "--original",
            str(orig_file),
            "--missing-premise",
            "multiplicity-free",
            "--missing-premise",
            r"$N \mid L$",
            "--forbidden-term",
            "bulk gap",
            "--locked-term",
            "variational upper bound",
            "--max-words",
            "80",
            "--style",
            "prl",
            "--n",
            "2",
            "--seed",
            "1042",
        ],
    )
    assert res_rd.exit_code == 0, res_rd.output
    rd_data = json.loads(res_rd.output)
    assert rd_data["redraft_rounds_run"] >= 1
    assert rd_data["tier0_count"] >= 1
    assert rd_data["candidates"][0]["fidelity_tier"] == 0
    assert rd_data["candidates"][0]["round_index"] == 2
    # Missing premise promoted into [POINTS] in the prompt sent to Comet
    assert seen_prompts and "multiplicity-free" in seen_prompts[0]

    res_rd_human = runner.invoke(
        app,
        [
            "redraft",
            "-i",
            str(skel_file),
            "--missing-premise",
            "multiplicity-free",
            "--n",
            "2",
            "--no-json",
        ],
    )
    assert res_rd_human.exit_code == 0, res_rd_human.output
    assert "redraft_rounds_run=1" in res_rd_human.output
    assert "fidelity_tier=" in res_rd_human.output

    # Missing required --missing-premise exits 2
    res_rd_bad = runner.invoke(app, ["redraft", "-i", str(skel_file)])
    assert res_rd_bad.exit_code == 2
    assert "--missing-premise" in res_rd_bad.output

    # 2) `stylus draft-batch` with JSON array + --out file
    batch_items = [
        {
            "item_id": "sec1_p1",
            "skeleton": skel_text,
            "original": orig_text,
            "style": "prl",
            "locked_terms": ["variational upper bound"],
            "must_preserve": [r"$N \mid L$"],
            "forbidden_terms": ["bulk gap"],
            "max_words": 80,
        },
        {
            "item_id": "sec1_p2",
            "skeleton": "[ROLE] setup\n[POINTS]\n- [rigor: definition] Hamiltonian $H$ preserves the symmetry.\n",
        },
    ]
    batch_json_file = tmp_path / "batch.json"
    batch_out_file = tmp_path / "out" / "batch_results.json"
    batch_json_file.write_text(json.dumps(batch_items), encoding="utf-8")

    res_batch = runner.invoke(
        app,
        [
            "draft-batch",
            "--input",
            str(batch_json_file),
            "--style",
            "prb_prx",
            "--n",
            "4",
            "--concurrency",
            "2",
            "--adaptive-waves",
            "--auto-redraft",
            "--out",
            str(batch_out_file),
        ],
    )
    assert res_batch.exit_code == 0, res_batch.output
    b_data = json.loads(res_batch.output)
    assert b_data["total_items"] == 2
    assert b_data["tier0_items"] == 2
    assert b_data["failed_items"] == 0
    assert b_data["concurrency"] == 2
    assert batch_out_file.is_file()
    assert json.loads(batch_out_file.read_text(encoding="utf-8"))["total_items"] == 2

    # 3) `stylus draft-batch` with JSONL input + --no-json human summary
    batch_jsonl_file = tmp_path / "batch.jsonl"
    batch_jsonl_file.write_text(
        "\n".join(json.dumps(item) for item in batch_items) + "\n",
        encoding="utf-8",
    )
    res_jsonl = runner.invoke(
        app,
        [
            "draft-batch",
            "-i",
            str(batch_jsonl_file),
            "--style",
            "prb_prx",
            "--concurrency",
            "1",
            "--no-json",
        ],
    )
    assert res_jsonl.exit_code == 0, res_jsonl.output
    assert "batch style: prb_prx" in res_jsonl.output
    assert "tier0_items=2" in res_jsonl.output
    assert "[sec1_p1]" in res_jsonl.output
    assert "[sec1_p2]" in res_jsonl.output

    # Validation error on empty batch / invalid concurrency exits 2
    empty_file = tmp_path / "empty.json"
    empty_file.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["draft-batch", "-i", str(empty_file)]).exit_code == 2
    assert runner.invoke(app, ["draft-batch", "-i", str(batch_json_file), "--concurrency", "0"]).exit_code == 2


def test_cli_audit_v43_human_fidelity_and_scan_paper_sm_human(tmp_path: Path) -> None:
    # 1) `stylus audit --no-json` surfaces fidelity_passed, high_alert_count, missing_premises, redraft hint
    orig_file = tmp_path / "orig.tex"
    cand_file = tmp_path / "cand.tex"
    orig_file.write_text(
        "Whenever the anomaly vanishes on a $\\tau$-invariant chain with $N \\mid L$, "
        "the single-quasiparticle variational upper bound $E_{\\mathrm{QP}}(0)$ holds.",
        encoding="utf-8",
    )
    cand_file.write_text(
        "Under the operator $\\tau$ on a spin chain with $N \\mid L$, "
        "the bulk gap $E_{\\mathrm{QP}}(0)$ holds across the entire lattice.",
        encoding="utf-8",
    )

    res_nonstrict = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(cand_file), "--no-json"],
    )
    assert res_nonstrict.exit_code == 0, res_nonstrict.output
    assert "fidelity_passed=False" in res_nonstrict.output
    assert "high_alert_count=" in res_nonstrict.output
    assert "missing_premises" in res_nonstrict.output
    assert "stylus redraft" in res_nonstrict.output

    res_strict = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(cand_file), "--strict-alerts", "--no-json"],
    )
    assert res_strict.exit_code == 2, res_strict.output
    assert "audit verdict: FAIL (strict-alerts)" in res_strict.output
    assert "fidelity_passed=False" in res_strict.output

    # 2) `stylus scan-paper --sm ... --no-json` displays non_academic_jargon, internal_shorthand, sm_notation_divergences
    main_tex = tmp_path / "main.tex"
    sm_tex = tmp_path / "supplement.tex"
    main_tex.write_text(
        r"""
\documentclass{revtex4-2}
\begin{document}
\section{Introduction}
We study the Hamiltonian $H$ with bulk gap $\Delta$.
\end{document}
""",
        encoding="utf-8",
    )
    sm_tex.write_text(
        r"""
\documentclass{revtex4-2}
\begin{document}
\section{Numerical Details}
Our benchmark pipeline uses a certification protocol for model Ew and E3 top4 checks.
We evaluate $B_m$ first, then tabulate $B_m$, verify $B_m$, and plot $B_m$ across sizes.
\end{document}
""",
        encoding="utf-8",
    )
    res_scan = runner.invoke(
        app,
        ["scan-paper", str(main_tex), "--sm", str(sm_tex), "--no-json"],
    )
    assert res_scan.exit_code == 0, res_scan.output
    assert "non_academic_jargon" in res_scan.output
    assert "internal_shorthand" in res_scan.output
    assert "sm_notation_divergences" in res_scan.output
    assert "[SM_NOTATION] B_m" in res_scan.output


@pytest.mark.asyncio
async def test_mcp_v43_draft_redraft_batch_and_strict_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.backend import InferenceBackend, RawCandidate
    from asr.mcp_server import _resolve_tool_error_cls

    _install_fake_mcp_modules(monkeypatch, variant="v2")
    tool_error_cls = _resolve_tool_error_cls()
    server = build_mcp_server()

    # 1) MCP audit_latex_rewrite defaults to strict_alerts=True (hard-blocks high-severity drift!)
    strict_default = json.loads(
        await server.tools["audit_latex_rewrite"](
            original=SAMPLE_ORIGINAL,
            candidate=SAMPLE_DRIFT_CANDIDATE,
            style="prl",
            known_acronyms=["DMRG"],
        )
    )
    assert strict_default["hard_passed"] is False
    assert strict_default["fidelity_passed"] is False
    assert strict_default["high_alert_count"] >= 1
    assert any(err.startswith("high_drift_alert:") for err in strict_default["hard_errors"])

    # Opting out via strict_alerts=False preserves hard_passed=True while still marking fidelity_passed=False
    non_strict = json.loads(
        await server.tools["audit_latex_rewrite"](
            original=SAMPLE_ORIGINAL,
            candidate=SAMPLE_DRIFT_CANDIDATE,
            style="prl",
            known_acronyms=["DMRG"],
            strict_alerts=False,
        )
    )
    assert non_strict["hard_passed"] is True
    assert non_strict["fidelity_passed"] is False
    assert non_strict["high_alert_count"] >= 1

    # 2) MCP draft_latex_paragraph (v4.3 params + context/rules banned_phrases & approved_rephrases -> forbidden_terms)
    ctx_file = tmp_path / "ctx.json"
    ctx_file.write_text(
        json.dumps(
            {
                "approved_rephrases": {"interaction's geometry": "spatial support of a single interaction"},
                "banned_phrases": ["new mechanism"],
                "known_acronyms": ["DMRG"],
            }
        ),
        encoding="utf-8",
    )
    skel_v43 = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: derivation] The variational upper bound $E_{\\mathrm{QP}}(0)$ controls excitations in Eq.~\\eqref{eq:bound}.\n"
        "[CONDITIONS]\n"
        "- Holds for multiplicity-free spectra with $N \\mid L$.\n"
    )
    orig_v43 = (
        "For multiplicity-free spectra with $N \\mid L$, the variational upper bound "
        "$E_{\\mathrm{QP}}(0)$ controls excitations in Eq.~\\eqref{eq:bound}."
    )

    calls: list[dict[str, object]] = []

    class _MockMCPV43Backend(InferenceBackend):
        async def generate_candidates(
            self, prompt, style, *, n, base_seed=42, max_tokens_override=None
        ):
            calls.append({"n": n, "base_seed": base_seed, "prompt": prompt})
            if base_seed == 42 and len(calls) == 1:
                txt = (
                    "Via a new mechanism for multiplicity-free spectra with <MATH_2>, "
                    "the variational upper bound <MATH_1> controls excitations in Eq.~<REF_1>."
                )
            elif "<MATH_2>" in prompt and "<REF_1>" in prompt:
                txt = (
                    "For multiplicity-free spectra with <MATH_2>, the variational upper bound "
                    "<MATH_1> controls excitations in Eq.~<REF_1>."
                )
            else:
                txt = "The Hamiltonian <MATH_1> exhibits the claimed symmetry."
            return [
                RawCandidate(
                    index=i,
                    seed=base_seed + i,
                    raw_text=txt,
                    cleaned_text=txt,
                    adapter_label=style.display_name,
                )
                for i in range(n)
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _serving: _MockMCPV43Backend())

    draft_res = json.loads(
        await server.tools["draft_latex_paragraph"](
            skeleton=skel_v43,
            style="prl",
            n=2,
            seed=42,
            original=orig_v43,
            must_preserve=[r"$N \mid L$"],
            forbidden_terms=["bulk gap"],
            max_words=80,
            adaptive_waves=False,
            auto_redraft=True,
            auto_lock_premises=True,
            context_path=str(ctx_file),
        )
    )
    assert draft_res["redraft_rounds_run"] == 1
    assert draft_res["tier0_count"] >= 1
    assert draft_res["candidates"][0]["fidelity_tier"] == 0
    assert any(
        "forbidden_term:new mechanism" in r
        for c in draft_res["candidates"]
        for r in c["repair_needed"]
    )

    # 3) MCP redraft_latex_paragraph
    rd_res = json.loads(
        await server.tools["redraft_latex_paragraph"](
            skeleton=skel_v43,
            missing_premises=["multiplicity-free", r"$N \mid L$"],
            style="prl",
            original=orig_v43,
            forbidden_terms=["bulk gap"],
            locked_terms=["variational upper bound"],
            max_words=80,
            n=2,
            seed=1042,
            context_path=str(ctx_file),
        )
    )
    assert rd_res["redraft_rounds_run"] >= 1
    assert rd_res["tier0_count"] >= 1
    assert rd_res["candidates"][0]["fidelity_tier"] == 0

    with pytest.raises(tool_error_cls, match="missing_premises"):
        await server.tools["redraft_latex_paragraph"](
            skeleton=skel_v43,
            missing_premises=[],
        )

    # 4) MCP draft_latex_batch
    batch_res = json.loads(
        await server.tools["draft_latex_batch"](
            items=[
                {
                    "item_id": "p1",
                    "skeleton": skel_v43,
                    "original": orig_v43,
                    "style": "prl",
                    "must_preserve": [r"$N \mid L$"],
                },
                {
                    "item_id": "p2",
                    "skeleton": "[ROLE] setup\n[POINTS]\n- [rigor: definition] Hamiltonian $H$ exhibits the symmetry.\n",
                },
            ],
            style="prb_prx",
            n=4,
            seed=100,
            concurrency=2,
            adaptive_waves=True,
            wave_size=2,
            auto_redraft=True,
            context_path=str(ctx_file),
        )
    )
    assert batch_res["total_items"] == 2
    assert batch_res["tier0_items"] == 2
    assert batch_res["failed_items"] == 0
    assert batch_res["concurrency"] == 2

    with pytest.raises(tool_error_cls, match="non-empty list"):
        await server.tools["draft_latex_batch"](items=[])

    with pytest.raises(tool_error_cls, match="skeleton"):
        await server.tools["draft_latex_batch"](items=[{"item_id": "bad"}])


def test_cli_m5_profiles_extract_text_build_human_and_weight_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from asr.backend import InferenceBackend, RawCandidate

    # 1) scan-paper --profile & --no-json new sections, invalid profile -> exit 2
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\begin{abstract}
We study $\eta(x)$ in $1\mathrm{D}$.
\end{abstract}
\maketitle
\section{Introduction}
We use a zero-spread map $\rho_*$ and raw duality in the setup.
Here we revisit the raw duality again.
\end{document}
""",
        encoding="utf-8",
    )
    res_scan = runner.invoke(
        app,
        ["scan-paper", str(main_tex), "--profile", "prl_main", "--no-json"],
    )
    assert res_scan.exit_code == 0, res_scan.output
    assert "profile=prl_main" in res_scan.output
    assert "once_used=" in res_scan.output
    assert "abstract_symbol_budget:" in res_scan.output
    assert "pdf_sync_issues:" in res_scan.output

    assert runner.invoke(app, ["scan-paper", str(main_tex), "--profile", "bogus"]).exit_code == 2

    # 2) lint --profile, --role, --abstract
    abs_file = tmp_path / "abs.tex"
    abs_file.write_text(r"We study $\eta(x)$ and $\Lambda(w)$ in $1\mathrm{D}$.", encoding="utf-8")
    res_lint = runner.invoke(
        app,
        ["lint", str(abs_file), "--profile", "prl_main", "--role", "abstract", "--abstract"],
    )
    assert res_lint.exit_code == 0, res_lint.output
    lint_data = json.loads(res_lint.output)
    assert any(i["rule_id"] == "ABSTRACT_SYMBOL_BUDGET" for i in lint_data["issues"])
    assert lint_data["metrics"]["profile"] == "prl_main"
    assert runner.invoke(app, ["lint", str(abs_file), "--profile", "bogus"]).exit_code == 2

    # 3) render-pages --extract-text / --no-extract-text
    fitz = pytest.importorskip("pymupdf")
    real_pdf = tmp_path / "demo.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_text((72, 72), "Hello PyMuPDF Page 1")
    doc.save(str(real_pdf))
    doc.close()

    res_ren_txt = runner.invoke(
        app,
        ["render-pages", str(real_pdf), "--out", str(tmp_path / "p_yes"), "--extract-text"],
    )
    assert res_ren_txt.exit_code == 0, res_ren_txt.output
    d_ren_txt = json.loads(res_ren_txt.output)
    assert "Hello PyMuPDF Page 1" in d_ren_txt["extracted_page_texts"]["1"]

    res_ren_notxt = runner.invoke(
        app,
        ["render-pages", str(real_pdf), "--out", str(tmp_path / "p_no"), "--no-extract-text"],
    )
    assert res_ren_notxt.exit_code == 0, res_ren_notxt.output
    d_ren_notxt = json.loads(res_ren_notxt.output)
    assert d_ren_notxt["extracted_page_texts"] == {}

    # 4) check-build --no-json surfaces external_ref_issues & stale_submission_bundles
    cb_dir = tmp_path / "cb_only"
    cb_dir.mkdir()
    b_tex = cb_dir / "b.tex"
    b_tex.write_text(
        "\\documentclass{revtex4-2}\n\\declareexternalref{fig:old}{1}\n\\begin{document}Hi\\end{document}\n",
        encoding="utf-8",
    )
    (cb_dir / "b.aux").write_text("\\relax\n\\newlabel{fig:real}{{1}{1}}\n", encoding="utf-8")
    (cb_dir / "b.log").write_text(
        "[1]\nOutput written on b.pdf (1 page, 1000 bytes).\n",
        encoding="utf-8",
    )
    res_cb = runner.invoke(app, ["check-build", str(b_tex), "--no-json"])
    assert res_cb.exit_code == 0, res_cb.output
    assert "external_ref_issues (1):" in res_cb.output
    assert "orphan_external_ref" in res_cb.output

    # 5) [weight: ...] stripping across mask, validate, check-skeleton, draft, redraft, draft-batch, audit
    skel_w = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: derivation] [weight: core] The coupling $g \\gg \\Delta$ holds.\n"
        "[CONDITIONS]\n"
        "- [weight: cut_candidate] Secondary finite-size note.\n"
    )
    skel_w_file = tmp_path / "skel_w.txt"
    skel_w_file.write_text(skel_w, encoding="utf-8")

    # mask strips [weight: ...]
    res_mask = runner.invoke(app, ["mask", str(skel_w_file)])
    assert res_mask.exit_code == 0, res_mask.output
    assert "[weight:" not in json.loads(res_mask.output)["masked"]

    # validate strips [weight: ...] from source
    cand_m_file = tmp_path / "cand_m.txt"
    cand_m_file.write_text("The coupling <MATH_1> holds.", encoding="utf-8")
    skel_m_file = tmp_path / "skel_m.txt"
    skel_m_file.write_text(
        "[ROLE] result\n[POINTS]\n- [rigor: derivation] [weight: core] The coupling <MATH_1> holds.\n",
        encoding="utf-8",
    )
    res_val = runner.invoke(app, ["validate", "-s", str(skel_m_file), "-t", str(cand_m_file)])
    assert res_val.exit_code == 0, res_val.output
    assert json.loads(res_val.output)["passed"] is True

    # check-skeleton surfaces weight_summary + unpruned_cut_candidates and passes cleanly
    orig_w_file = tmp_path / "orig_w.tex"
    orig_w_file.write_text("The coupling $g \\gg \\Delta$ holds with a secondary finite-size note.", encoding="utf-8")
    res_cs = runner.invoke(app, ["check-skeleton", "-o", str(orig_w_file), "-s", str(skel_w_file)])
    assert res_cs.exit_code == 0, res_cs.output
    cs_data = json.loads(res_cs.output)
    assert cs_data["cut_candidates"] == ["Secondary finite-size note."]
    assert "unpruned_cut_candidates:1" in cs_data["warnings"]

    # draft / redraft / draft-batch strip [weight: ...] prior to prompt
    prompts_seen: list[str] = []

    class _WeightCheckBackend(InferenceBackend):
        async def generate_candidates(self, prompt, style, *, n, base_seed=42, max_tokens_override=None):
            prompts_seen.append(prompt)
            txt = "The coupling <MATH_1> holds in 1D with a secondary finite-size note."
            return [
                RawCandidate(index=i, seed=base_seed + i, raw_text=txt, cleaned_text=txt, adapter_label=style.display_name)
                for i in range(n)
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _s: _WeightCheckBackend())
    res_dr = runner.invoke(app, ["draft", "-i", str(skel_w_file), "--n", "1", "--no-auto-redraft"])
    assert res_dr.exit_code == 0, res_dr.output
    res_rd = runner.invoke(
        app,
        ["redraft", "-i", str(skel_w_file), "--missing-premise", "in 1D", "--n", "1"],
    )
    assert res_rd.exit_code == 0, res_rd.output
    batch_w = tmp_path / "batch_w.json"
    batch_w.write_text(json.dumps([{"item_id": "w1", "skeleton": skel_w}]), encoding="utf-8")
    res_db = runner.invoke(app, ["draft-batch", "-i", str(batch_w), "--n", "1"])
    assert res_db.exit_code == 0, res_db.output
    assert prompts_seen and all("[weight:" not in p for p in prompts_seen)

    # audit with weighted skeleton
    cand_w_file = tmp_path / "cand_w.tex"
    cand_w_file.write_text("The coupling $g \\gg \\Delta$ holds with a secondary finite-size note.", encoding="utf-8")
    res_aud = runner.invoke(
        app,
        ["audit", "-o", str(orig_w_file), "-t", str(cand_w_file), "-s", str(skel_w_file)],
    )
    assert res_aud.exit_code == 0, res_aud.output
    assert json.loads(res_aud.output)["hard_passed"] is True


@pytest.mark.asyncio
async def test_mcp_m5_extended_params_and_weight_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_mcp_modules(monkeypatch, variant="v2")
    server = build_mcp_server()
    assert set(server.tools.keys()) == EXPECTED_MCP_TOOLS

    # 1) scan_latex_paper(..., profile="prl_main")
    main_tex = tmp_path / "m.tex"
    main_tex.write_text(
        r"\documentclass[aps,prl]{revtex4-2}\begin{document}\begin{abstract}Variable $\eta(x)$.\end{abstract}\section{Intro}Text.\end{document}",
        encoding="utf-8",
    )
    scan_data = json.loads(await server.tools["scan_latex_paper"](main_tex=str(main_tex), profile="prl_main"))
    assert scan_data["profile"] == "prl_main"
    assert scan_data["abstract_symbol_budget"]["passed"] is False

    # 2) mentor_lint_draft(..., profile="prl_main", role="setup", is_abstract=False)
    lint_data = json.loads(
        await server.tools["mentor_lint_draft"](
            text="The duality map $\\varphi$ preserves symmetry.",
            profile="prl_main",
            role="setup",
            is_abstract=False,
        )
    )
    assert lint_data["metrics"]["profile"] == "prl_main"
    assert any(i["rule_id"] == "SCOPE_MISREADING_STRESS_TEST" for i in lint_data["issues"])

    # 3) render_pdf_for_visual_review(..., extract_text=False / True)
    fitz = pytest.importorskip("pymupdf")
    pdf_p = tmp_path / "p.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "MCP PyMuPDF Text")
    doc.save(str(pdf_p))
    doc.close()

    ren_with = json.loads(
        await server.tools["render_pdf_for_visual_review"](
            pdf_path=str(pdf_p), out_dir=str(tmp_path / "out_y"), extract_text=True
        )
    )
    assert "MCP PyMuPDF Text" in ren_with["extracted_page_texts"]["1"]
    ren_without = json.loads(
        await server.tools["render_pdf_for_visual_review"](
            pdf_path=str(pdf_p), out_dir=str(tmp_path / "out_n"), extract_text=False
        )
    )
    assert ren_without["extracted_page_texts"] == {}

    # 4) validate_latex_draft strips [weight: ...] cleanly
    skel_w = "[ROLE] setup\n[POINTS]\n- [rigor: definition] [weight: core] The Hamiltonian $H$ is local.\n"
    cand = "The Hamiltonian $H$ is local."
    val_data = json.loads(await server.tools["validate_latex_draft"](skeleton=skel_w, candidate=cand, style="prl"))
    assert val_data["passed"] is True, val_data


# ---------------------------------------------------------------------------
# Wave 2C: CLI / MCP Wiring (3-Track Context Symbols, Strict Skeleton Gate,
# Audit Density Line, Scan-Paper Top-5 Summaries, MCP YAML ToolError)
# ---------------------------------------------------------------------------


def test_cli_lint_context_prior_vs_exempt_symbols_and_no_json(tmp_path: Path) -> None:
    crowded_para = (
        "Using the previously established notation, we relate the Hamiltonian $H$ with couplings "
        "$J$ and $\\alpha$ and field $\\beta$ on a ring of $L$ sites to the bulk gap $\\Delta$, "
        "correlation length $\\xi$, flux $\\Phi$, and curvature $\\Omega$ across the low-energy sector."
    )
    para_file = tmp_path / "crowded.tex"
    para_file.write_text(crowded_para, encoding="utf-8")

    ctx_file = tmp_path / "paper_context.json"
    ctx_file.write_text(
        json.dumps(
            {
                "defined_symbols": ["H", "J", "\\alpha", "\\beta", "L", "\\Delta", "\\xi", "\\Phi", "\\Omega"],
                "known_acronyms": [],
            }
        ),
        encoding="utf-8",
    )

    # 1) `--context` alone routes `defined_symbols` to `prior_symbols` (0 in Track 1, still visible in Track 2)
    res_ctx = runner.invoke(app, ["lint", str(para_file), "--context", str(ctx_file), "--profile", "prl_main"])
    assert res_ctx.exit_code == 0, res_ctx.output
    data_ctx = json.loads(res_ctx.output)
    assert data_ctx["metrics"]["novel_symbols_count"] == 0
    assert data_ctx["metrics"]["reused_symbols_count"] == 9
    assert data_ctx["metrics"]["active_symbols_count"] == 9
    assert data_ctx["metrics"]["active_symbol_crowding_triggered"] is True
    assert any(i["rule_id"] == "CONCEPT_DENSITY_ALERT" for i in data_ctx["issues"])
    assert data_ctx["remediation"] is not None
    assert data_ctx["remediation"]["culprit_load"]["symbols"] == 9

    # 2) `--rules` `known_symbols` routes to `exempt_symbols` (excluded from Track 2 too)
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(
        'known_symbols: ["H", "J", "\\\\alpha", "\\\\beta", "L", "\\\\Delta"]\n',
        encoding="utf-8",
    )
    res_both = runner.invoke(
        app,
        [
            "lint",
            str(para_file),
            "--context",
            str(ctx_file),
            "--rules",
            str(rules_file),
            "--profile",
            "prl_main",
        ],
    )
    assert res_both.exit_code == 0, res_both.output
    data_both = json.loads(res_both.output)
    assert data_both["metrics"]["active_symbols_count"] == 3
    assert data_both["metrics"]["active_symbol_crowding_triggered"] is False

    # 3) `stylus lint --no-json` prints concise human-readable summary + remediation
    res_human = runner.invoke(
        app,
        ["lint", str(para_file), "--context", str(ctx_file), "--profile", "prl_main", "--no-json"],
    )
    assert res_human.exit_code == 0, res_human.output
    assert "lint:" in res_human.output
    assert "concept_load=" in res_human.output
    assert "prose_load=" in res_human.output
    assert "remediation:" in res_human.output


def test_cli_check_skeleton_density_profile_strict_and_no_json(tmp_path: Path) -> None:
    heavy_orig = (
        "We construct a modulated spin chain $H_N$ with period $N$ on $L$ sites with $N \\mid L$. "
        "Its symmetry generator $G_N$ satisfies a projective algebra with phase factor $\\omega_N$. "
        "The invariant $\\mathcal{I}_N$ distinguishes the symmetry-protected sectors cleanly. "
        "Physically, we benchmark the entanglement spectrum $S_E$ using tensor-network states "
        "with bond dimension $\\chi \\ge 128$. "
        "The correlation length $\\xi_\\chi$ converges rapidly as truncation error $\\epsilon_T$ vanishes. "
        "Boundary fidelity $F_b$ matches the analytical prediction within numerical precision. "
        "All results assume zero temperature and short-range interactions."
    )
    heavy_skel = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [weight: core] Construct modulated spin chain $H_N$ with period $N$ on $L$ sites.\n"
        "- [weight: core] Symmetry generator $G_N$ obeys projective algebra with phase $\\omega_N$.\n"
        "- [weight: core] Invariant $\\mathcal{I}_N$ distinguishes symmetry-protected sectors.\n"
        "- [weight: core] Physically, benchmark entanglement spectrum $S_E$ with tensor-network states.\n"
        "- [weight: core] Correlation length $\\xi_\\chi$ converges as truncation error $\\epsilon_T$ vanishes.\n"
        "- [weight: core] Boundary fidelity $F_b$ matches analytical prediction within numerical precision.\n"
        "[CONDITIONS]\n"
        "- System length satisfies $N \\mid L$.\n"
        "- Tensor-network bond dimension satisfies $\\chi \\ge 128$.\n"
        "[CAVEATS]\n"
        "- All results assume zero temperature and short-range interactions.\n"
    )
    orig_f = tmp_path / "heavy_orig.tex"
    skel_f = tmp_path / "heavy_skel.txt"
    orig_f.write_text(heavy_orig, encoding="utf-8")
    skel_f.write_text(heavy_skel, encoding="utf-8")

    # Advisory default passes with exit 0 + `density_assessment`
    res_adv = runner.invoke(
        app,
        ["check-skeleton", "-o", str(orig_f), "-s", str(skel_f), "--profile", "prl_main"],
    )
    assert res_adv.exit_code == 0, res_adv.output
    data_adv = json.loads(res_adv.output)
    assert data_adv["passed"] is True
    assert data_adv["density_assessment"]["recommended_action"] == "split_paragraph"
    assert "skeleton_overload:split_paragraph" in data_adv["warnings"]

    # Human-readable `--no-json` renders `recommended_action`, `overload_reasons`, and `P1 vs P2`
    res_human = runner.invoke(
        app,
        ["check-skeleton", "-o", str(orig_f), "-s", str(skel_f), "--profile", "prl_main", "--no-json"],
    )
    assert res_human.exit_code == 0, res_human.output
    assert "check-skeleton: PASS" in res_human.output
    assert "recommended_action=split_paragraph" in res_human.output
    assert "overload_reasons=" in res_human.output
    assert "suggested_split: P1" in res_human.output
    assert "vs P2" in res_human.output
    assert "shared_conditions_or_caveats:" in res_human.output

    # `--strict-density` escalates unprunable overload to exit 2
    res_strict = runner.invoke(
        app,
        ["check-skeleton", "-o", str(orig_f), "-s", str(skel_f), "--profile", "prl_main", "--strict-density"],
    )
    assert res_strict.exit_code == 2, res_strict.output
    data_strict = json.loads(res_strict.output)
    assert data_strict["passed"] is False
    assert any(e.startswith("skeleton_overload:") for e in data_strict["hard_errors"])

    # Invalid profile exits cleanly with code 2
    assert runner.invoke(
        app,
        ["check-skeleton", "-o", str(orig_f), "-s", str(skel_f), "--profile", "bogus"],
    ).exit_code == 2


def test_cli_audit_profile_density_line_and_draft_max_sw_inline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.backend import InferenceBackend, RawCandidate

    orig_f = tmp_path / "orig.tex"
    cand_f = tmp_path / "cand.tex"
    orig_f.write_text(
        "We analyze a one-dimensional spin chain $H_0$ under periodic boundary conditions. "
        "The nearest-neighbor coupling $J$ opens a bulk excitation gap $\\Delta$ across the phase. "
        "Numerical diagonalization confirms that the finite-size splitting decays exponentially "
        "with the chain length $L$ throughout the gapped regime.",
        encoding="utf-8",
    )
    cand_f.write_text(
        "We analyze a one-dimensional spin chain $H_0$ under periodic boundary conditions in which "
        "the nearest-neighbor coupling $J$ opens a bulk excitation gap $\\Delta$ across the phase "
        "while numerical diagonalization confirms that the finite-size splitting decays exponentially "
        "with the chain length $L$ throughout the gapped regime.",
        encoding="utf-8",
    )

    # 1) `audit --no-json --profile prl_main --strict-alerts`: medium DENSITY_REGRESSION does NOT block strict pass
    res_aud = runner.invoke(
        app,
        [
            "audit",
            "-o",
            str(orig_f),
            "-t",
            str(cand_f),
            "--profile",
            "prl_main",
            "--strict-alerts",
            "--no-json",
        ],
    )
    assert res_aud.exit_code == 0, res_aud.output
    assert "audit verdict: PASS" in res_aud.output
    assert "density: load " in res_aud.output
    assert "max_sent " in res_aud.output
    assert "[regressed]" in res_aud.output
    assert "DENSITY_REGRESSION" in res_aud.output

    assert runner.invoke(
        app,
        ["audit", "-o", str(orig_f), "-t", str(cand_f), "--profile", "bogus"],
    ).exit_code == 2

    # 2) `draft --no-json` appends `max_sw=Nw` inline on candidate header line
    skel_f = tmp_path / "skel.txt"
    skel_f.write_text(
        "[ROLE] setup\n[POINTS]\n- [rigor: definition] The lattice Hamiltonian $H_0$ is gapped.\n",
        encoding="utf-8",
    )

    class _SimpleBackend(InferenceBackend):
        async def generate_candidates(self, prompt, style, *, n, base_seed=42, max_tokens_override=None):
            txt = "The lattice Hamiltonian <MATH_1> remains gapped in the thermodynamic limit."
            return [
                RawCandidate(
                    index=i,
                    seed=base_seed + i,
                    raw_text=txt,
                    cleaned_text=txt,
                    adapter_label=style.display_name,
                )
                for i in range(n)
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _s: _SimpleBackend())
    res_dr = runner.invoke(app, ["draft", "-i", str(skel_f), "--n", "1", "--no-auto-redraft", "--no-json"])
    assert res_dr.exit_code == 0, res_dr.output
    header_lines = [ln for ln in res_dr.output.splitlines() if ln.startswith("[0] ")]
    assert len(header_lines) == 1
    assert "| max_sw=" in header_lines[0]


def test_cli_scan_paper_no_json_top5_density_sent_cohesion_sm_summaries(tmp_path: Path) -> None:
    # Build 6 dense main paragraphs (to verify Top-5 cap + `5/6 shown`) + long sentence + cohesion + SM wall/orphan
    dense_blocks: list[str] = []
    for k in range(1, 7):
        dense_blocks.append(
            f"We introduce coupling $J_{k}$, auxiliary field $\\alpha_{k}$, order parameter $\\beta_{k}$, "
            f"flux $\\gamma_{k}$, and phase $\\delta_{k}$ (with finite-size boundary cutoff $\\Lambda_{k}$ "
            f"below the spectral gap $\\Delta_{k}$ across all periodic lattice rings of even length "
            f"whenever the local interactions stay strictly bounded in the thermodynamic regime). "
            f"Physically, the effective sector $K_{k}$ controls the local gap $\\mu_{k}$ across regimes."
        )
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        "\\documentclass[aps,prl]{revtex4-2}\n\\begin{document}\n"
        "\\section{Introduction}\n"
        "We define a local auxiliary operator $\\mathcal{Z}_9$ on the chain.\n\n"
        + "\n\n".join(dense_blocks)
        + "\n\\end{document}\n",
        encoding="utf-8",
    )
    sm_wall = " ".join(f"word{i}" for i in range(165)) + "."
    sm_tex = tmp_path / "sm.tex"
    sm_tex.write_text(
        "\\documentclass[aps,prl]{revtex4-2}\n\\begin{document}\n"
        "\\section{Extra Derivations}\n"
        f"{sm_wall}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    res = runner.invoke(app, ["scan-paper", str(main_tex), "--sm", str(sm_tex), "--no-json"])
    assert res.exit_code == 0, res.output
    assert "paragraph_load_alerts (5/" in res.output
    assert "shown):" in res.output
    density_lines = [ln for ln in res.output.splitlines() if "[DENSITY]" in ln]
    assert len(density_lines) == 5
    assert any("culprit=S" in ln and "split=" in ln and "actions=" in ln for ln in density_lines)
    assert "[SENT_LOAD]" in res.output
    assert "[COHESION]" in res.output
    assert "[SM_READ]" in res.output
    assert "SM_PARAGRAPH_WALL" in res.output


@pytest.mark.asyncio
async def test_mcp_wave2c_yaml_tool_error_context_symbols_and_13_tool_signatures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.mcp_server import _resolve_tool_error_cls

    _install_fake_mcp_modules(monkeypatch, variant="v2")
    tool_error_cls = _resolve_tool_error_cls()
    server = build_mcp_server()

    # 1) Exact 13-tool invariant + new optional parameters on check_skeleton_draft & audit_latex_rewrite
    assert len(server.tools) == 13
    assert set(server.tools.keys()) == EXPECTED_MCP_TOOLS
    skel_params = inspect.signature(server.tools["check_skeleton_draft"]).parameters
    assert skel_params["profile"].default == "prl_main"
    assert skel_params["strict_density"].default is False
    audit_params = inspect.signature(server.tools["audit_latex_rewrite"]).parameters
    assert audit_params["profile"].default == "auto"
    build_params = inspect.signature(server.tools["check_latex_build"]).parameters
    assert "combined_pdf" in build_params
    assert build_params["combined_pdf"].default is None

    # 2) Malformed `.asr-rules.yaml` converts cleanly into `ToolError` (not raw yaml.YAMLError)
    bad_rules = tmp_path / "bad_rules.yaml"
    bad_rules.write_text("banned_phrases:\n  - [unclosed\n", encoding="utf-8")
    main_tex = tmp_path / "m.tex"
    main_tex.write_text(
        "\\documentclass{revtex4-2}\\begin{document}\\section{Intro}Hello $H$.\\end{document}\n",
        encoding="utf-8",
    )
    with pytest.raises(tool_error_cls, match="Invalid project rules file"):
        await server.tools["mentor_lint_draft"](text="Hello $H$.", rules_path=str(bad_rules))
    with pytest.raises(tool_error_cls, match="Failed to scan LaTeX paper"):
        await server.tools["scan_latex_paper"](main_tex=str(main_tex), rules_path=str(bad_rules))

    # 3) `mentor_lint_draft` routes context `defined_symbols` -> `prior_symbols` and rules `known_symbols` -> `exempt_symbols`
    ctx_file = tmp_path / "ctx.json"
    ctx_file.write_text(
        json.dumps({"defined_symbols": ["H", "J", "\\alpha", "\\beta", "L", "\\Delta", "\\xi", "\\Phi", "\\Omega"]}),
        encoding="utf-8",
    )
    crowded_para = (
        "Using the previously established notation, we relate the Hamiltonian $H$ with couplings "
        "$J$ and $\\alpha$ and field $\\beta$ on a ring of $L$ sites to the bulk gap $\\Delta$, "
        "correlation length $\\xi$, flux $\\Phi$, and curvature $\\Omega$ across the low-energy sector."
    )
    lint_ctx = json.loads(
        await server.tools["mentor_lint_draft"](
            text=crowded_para, context_path=str(ctx_file), profile="prl_main"
        )
    )
    assert lint_ctx["metrics"]["novel_symbols_count"] == 0
    assert lint_ctx["metrics"]["active_symbols_count"] == 9
    assert lint_ctx["metrics"]["active_symbol_crowding_triggered"] is True
    assert lint_ctx["remediation"] is not None
    assert lint_ctx["remediation"]["culprit_load"]["symbols"] == 9

    good_rules = tmp_path / "good_rules.yaml"
    good_rules.write_text(
        'known_symbols: ["H", "J", "\\\\alpha", "\\\\beta", "L", "\\\\Delta"]\n',
        encoding="utf-8",
    )
    lint_both = json.loads(
        await server.tools["mentor_lint_draft"](
            text=crowded_para,
            context_path=str(ctx_file),
            rules_path=str(good_rules),
            profile="prl_main",
        )
    )
    assert lint_both["metrics"]["active_symbols_count"] == 3
    assert lint_both["metrics"]["active_symbol_crowding_triggered"] is False

    # 4) `check_skeleton_draft(..., strict_density=True)` & invalid profile error
    heavy_orig = (
        "We construct a modulated spin chain $H_N$ with period $N$ on $L$ sites with $N \\mid L$. "
        "Its symmetry generator $G_N$ satisfies a projective algebra with phase factor $\\omega_N$. "
        "The invariant $\\mathcal{I}_N$ distinguishes the symmetry-protected sectors cleanly. "
        "Physically, we benchmark the entanglement spectrum $S_E$ using tensor-network states "
        "with bond dimension $\\chi \\ge 128$. "
        "The correlation length $\\xi_\\chi$ converges rapidly as truncation error $\\epsilon_T$ vanishes. "
        "Boundary fidelity $F_b$ matches the analytical prediction within numerical precision."
    )
    heavy_skel = (
        "[ROLE] result\n[POINTS]\n"
        "- Construct modulated spin chain $H_N$ with period $N$ on $L$ sites.\n"
        "- Symmetry generator $G_N$ obeys projective algebra with phase $\\omega_N$.\n"
        "- Invariant $\\mathcal{I}_N$ distinguishes symmetry-protected sectors.\n"
        "- Physically, benchmark entanglement spectrum $S_E$ with tensor-network states.\n"
        "- Correlation length $\\xi_\\chi$ converges as truncation error $\\epsilon_T$ vanishes.\n"
        "- Boundary fidelity $F_b$ matches analytical prediction within numerical precision.\n"
        "[CONDITIONS]\n"
        "- System length satisfies $N \\mid L$.\n"
        "- Tensor-network bond dimension satisfies $\\chi \\ge 128$.\n"
    )
    sk_strict = json.loads(
        await server.tools["check_skeleton_draft"](
            original=heavy_orig,
            skeleton=heavy_skel,
            profile="prl_main",
            strict_density=True,
        )
    )
    assert sk_strict["passed"] is False
    assert sk_strict["density_assessment"]["recommended_action"] == "split_paragraph"
    with pytest.raises(tool_error_cls, match="Invalid profile"):
        await server.tools["check_skeleton_draft"](
            original=heavy_orig, skeleton=heavy_skel, profile="bogus"
        )

    # 5) `audit_latex_rewrite(..., profile="prl_main")` returns `density_comparison` and does not hard-block medium DENSITY_REGRESSION
    orig_split = (
        "We analyze a one-dimensional spin chain $H_0$ under periodic boundary conditions. "
        "The nearest-neighbor coupling $J$ opens a bulk excitation gap $\\Delta$ across the phase. "
        "Numerical diagonalization confirms that the finite-size splitting decays exponentially "
        "with the chain length $L$ throughout the gapped regime."
    )
    cand_merged = (
        "We analyze a one-dimensional spin chain $H_0$ under periodic boundary conditions in which "
        "the nearest-neighbor coupling $J$ opens a bulk excitation gap $\\Delta$ across the phase "
        "while numerical diagonalization confirms that the finite-size splitting decays exponentially "
        "with the chain length $L$ throughout the gapped regime."
    )
    aud_res = json.loads(
        await server.tools["audit_latex_rewrite"](
            original=orig_split,
            candidate=cand_merged,
            style="prl",
            profile="prl_main",
        )
    )
    assert aud_res["hard_passed"] is True
    assert aud_res["fidelity_passed"] is True
    assert aud_res["density_comparison"]["verdict"] == "regressed"
    assert any(a["code"] == "DENSITY_REGRESSION" and a["severity"] == "medium" for a in aud_res["drift_alerts"])
    with pytest.raises(tool_error_cls, match="Invalid profile"):
        await server.tools["audit_latex_rewrite"](
            original=orig_split, candidate=cand_merged, profile="bogus"
        )


def test_cli_v52_scan_paper_no_json_and_check_build_combined_pdf(tmp_path: Path) -> None:
    fitz = pytest.importorskip("pymupdf")

    fig1_pdf = tmp_path / "fig1.pdf"
    d1 = fitz.open()
    d1.new_page().insert_text((72, 72), "Fig. 2 preview with SM S1 and \\Phi")
    d1.save(str(fig1_pdf))
    d1.close()

    fig2_pdf = tmp_path / "fig2.pdf"
    d2 = fitz.open()
    d2.new_page().insert_text((72, 72), "Clean panel")
    d2.save(str(fig2_pdf))
    d2.close()

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\newcommand{\kwDual}{\mathrm{KW}}
\begin{document}
\begin{abstract}
We construct the duality using an auxiliary chain and shallow circuit.
\end{abstract}
\maketitle
\section{Introduction}
We introduce KW duality $\kwDual$ and Figure~\ref{fig:one} shows the flow, while Fig.~\ref{fig:two} is later.
Also consider Eq.~\eqref{eq:a} and [Eq.~\eqref{eq:a}] in the setup.
\begin{figure}
\includegraphics{fig1.pdf}
\caption{Overview panel.}
\label{fig:one}
\end{figure}
\section{Method}
Here we define the flux $\Phi$ and present the explicit auxiliary chain construction.
\begin{figure}
\includegraphics{fig2.pdf}
\caption{Second panel.}
\label{fig:two}
\end{figure}
\end{document}
""",
        encoding="utf-8",
    )
    sm_tex = tmp_path / "supplement.tex"
    sm_tex.write_text(
        r"""
\documentclass[aps,prl,onecolumn]{revtex4-2}
\begin{document}
\section{SM Micro}\label{sm:micro}
\subsection{Sub}\label{sm:sub}
\subsubsection{Deep}\label{sm:deep}
Short text TODO here. See Data Availability in the main text.
\begin{table}
\caption{Comparison with prior work.}
\label{tab:comp}
\begin{tabular}{cc}
A & B \\
1 & 2 \\
\end{tabular}
\end{table}
\end{document}
""",
        encoding="utf-8",
    )

    res_scan = runner.invoke(app, ["scan-paper", str(main_tex), "--sm", str(sm_tex), "--no-json"])
    assert res_scan.exit_code == 0, res_scan.output
    for marker in (
        "[VIS:FIGURE_FORWARD_SPOILERS]",
        "[VIS:PROGRESSIVE_DISCLOSURE]",
        "[VIS:NOTATION_ERGONOMICS]",
        "[VIS:CROSSREF_STYLE]",
        "[VIS:SM_STRUCTURE]",
        "[VIS:HYGIENE]",
    ):
        assert marker in res_scan.output, f"Missing {marker!r} in scan-paper --no-json output"

    # Build a bookmarked+linked PDF and a stripped insert_pdf() PDF
    good_pdf = tmp_path / "combined_good.pdf"
    src = fitz.open()
    p1 = src.new_page()
    p1.insert_text((72, 72), "Main")
    p2 = src.new_page()
    p2.insert_text((72, 72), "SM")
    src[0].insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(72, 80, 140, 100), "page": 1})
    src[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 110, 180, 130), "uri": "https://example.org"})
    src.set_toc([[1, "Main", 1], [1, "Supplement", 2]])
    src.save(str(good_pdf))

    stripped_pdf = tmp_path / "combined_stripped.pdf"
    dst = fitz.open()
    dst.insert_pdf(src)
    dst.save(str(stripped_pdf))
    dst.close()
    src.close()

    (tmp_path / "main.log").write_text(
        "[1]\n[2]\nOutput written on main.pdf (2 pages, 50000 bytes).\n",
        encoding="utf-8",
    )

    res_good_json = runner.invoke(
        app,
        ["check-build", str(main_tex), "--combined-pdf", str(good_pdf), "--json"],
    )
    assert res_good_json.exit_code == 0, res_good_json.output
    d_good = json.loads(res_good_json.output)
    assert d_good["status"] == "ok"
    assert d_good["compiled_ok"] is True
    assert d_good["combined_pdf_navigation"]["bookmark_count"] == 2
    assert d_good["combined_pdf_navigation"]["valid_goto_links"] == 1
    assert d_good["combined_pdf_navigation"]["uri_links"] == 1
    assert d_good["hygiene_observations"]["total_draft_placeholders"] >= 1

    res_stripped_human = runner.invoke(
        app,
        ["check-build", str(main_tex), "--combined-pdf", str(stripped_pdf), "--no-json"],
    )
    assert res_stripped_human.exit_code == 0, res_stripped_human.output
    assert "status: ok" in res_stripped_human.output
    assert "hygiene_observations (visibility lens):" in res_stripped_human.output
    assert "combined_pdf_navigation (visibility lens):" in res_stripped_human.output
    assert "bookmarks=0" in res_stripped_human.output


@pytest.mark.asyncio
async def test_mcp_check_latex_build_combined_pdf_and_non_downgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitz = pytest.importorskip("pymupdf")
    _install_fake_mcp_modules(monkeypatch, variant="v2")
    server = build_mcp_server()
    assert len(server.tools) == 13
    assert set(server.tools.keys()) == EXPECTED_MCP_TOOLS

    tex_file = tmp_path / "paper.tex"
    tex_file.write_text(
        "\\documentclass{revtex4-2}\\begin{document}Draft TODO [Authors]\\end{document}\n",
        encoding="utf-8",
    )
    (tmp_path / "paper.log").write_text(
        "[1]\nOutput written on paper.pdf (1 page, 24000 bytes).\n",
        encoding="utf-8",
    )
    stripped_pdf = tmp_path / "merged.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Merged page without bookmarks")
    doc.save(str(stripped_pdf))
    doc.close()

    raw = await server.tools["check_latex_build"](
        tex_path=str(tex_file),
        run_build=False,
        combined_pdf=str(stripped_pdf),
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["compiled_ok"] is True
    assert data["hygiene_observations"]["total_draft_placeholders"] == 2
    assert data["combined_pdf_navigation"]["exists"] is True
    assert data["combined_pdf_navigation"]["bookmark_count"] == 0


def test_cli_v53_scan_paper_decay_flags_validation_and_no_json_vis(tmp_path: Path) -> None:
    filler = " ".join(["lattice"] * 30)
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        rf"""
\documentclass[aps,prl]{{revtex4-2}}
\begin{{document}}
\section{{Introduction}}
We study a spin chain with coupling $\Gamma$ and a parity checksum wrapper $W$.
\section{{Method}}
{filler}
Here we evaluate $\Gamma$ directly in prose without a back-reference.
\end{{document}}
""",
        encoding="utf-8",
    )
    sm_spacer = " ".join(["derivation"] * 60)
    sm_tex = tmp_path / "supplement.tex"
    sm_tex.write_text(
        rf"""
\documentclass[aps,prl]{{revtex4-2}}
\begin{{document}}
\section{{SM Checks}}\label{{sm:c}}
We define the auxiliary coupling $\Xi$ here.

{sm_spacer}

Later $\Xi$ reappears in prose.
\end{{document}}
""",
        encoding="utf-8",
    )

    # 1. Valid CLI overrides propagate into decay_config and trigger clues at custom low thresholds
    res_json = runner.invoke(
        app,
        [
            "scan-paper",
            str(main_tex),
            "--sm",
            str(sm_tex),
            "--main-decay-words",
            "20",
            "--main-decay-sections",
            "1",
            "--sm-decay-words",
            "40",
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["reader_path_clues"]["decay_config"] == {
        "main_decay_words": 20,
        "main_decay_sections": 1,
        "sm_decay_words": 40,
    }
    assert any(c["symbol"] == r"\Gamma" for c in data["reader_path_clues"]["main_symbol_decay_clues"])
    assert any(
        a["kind"] == "SM_SYMBOL_REANCHOR_REMINDER" and a["symbol"] == r"\Xi"
        for a in data["sm_readability_alerts"]
    )

    # 2. Invalid <= 0 options exit 2 cleanly
    for bad_flag in ("--main-decay-words", "--main-decay-sections", "--sm-decay-words"):
        res_bad = runner.invoke(app, ["scan-paper", str(main_tex), bad_flag, "0"])
        assert res_bad.exit_code == 2, f"{bad_flag}: {res_bad.output}"

    # 3. --no-json prints [VIS:GLOSSARY] and [VIS:READER_PATH]
    res_human = runner.invoke(
        app,
        [
            "scan-paper",
            str(main_tex),
            "--sm",
            str(sm_tex),
            "--main-decay-words",
            "20",
            "--no-json",
        ],
    )
    assert res_human.exit_code == 0, res_human.output
    assert "[VIS:GLOSSARY]" in res_human.output
    assert "[VIS:READER_PATH]" in res_human.output


@pytest.mark.asyncio
async def test_mcp_v53_scan_latex_paper_decay_params_and_13_tool_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.mcp_server import _resolve_tool_error_cls

    _install_fake_mcp_modules(monkeypatch, variant="v2")
    tool_error_cls = _resolve_tool_error_cls()
    server = build_mcp_server()
    assert len(server.tools) == 13
    assert set(server.tools.keys()) == EXPECTED_MCP_TOOLS

    scan_params = list(inspect.signature(server.tools["scan_latex_paper"]).parameters.keys())
    assert scan_params == [
        "main_tex",
        "sm_tex",
        "rules_path",
        "export_context",
        "profile",
        "main_symbol_decay_words",
        "main_symbol_decay_sections",
        "sm_symbol_decay_words",
    ]

    filler = " ".join(["ising"] * 25)
    main_tex = tmp_path / "paper.tex"
    main_tex.write_text(
        rf"""
\documentclass[aps,prl]{{revtex4-2}}
\begin{{document}}
\section{{Intro}}
We introduce the spectral gap $\Delta$.
\section{{Next}}
{filler}
Later $\Delta$ appears again.
\end{{document}}
""",
        encoding="utf-8",
    )
    raw = await server.tools["scan_latex_paper"](
        main_tex=str(main_tex),
        main_symbol_decay_words=15,
        main_symbol_decay_sections=1,
        sm_symbol_decay_words=300,
    )
    payload = json.loads(raw)
    assert payload["reader_path_clues"]["decay_config"] == {
        "main_decay_words": 15,
        "main_decay_sections": 1,
        "sm_decay_words": 300,
    }
    assert any(c["symbol"] == r"\Delta" for c in payload["reader_path_clues"]["main_symbol_decay_clues"])

    for kw in (
        {"main_symbol_decay_words": 0},
        {"main_symbol_decay_sections": -1},
        {"sm_symbol_decay_words": 0},
        {"main_symbol_decay_words": True},
    ):
        with pytest.raises(tool_error_cls, match="integer >= 1"):
            await server.tools["scan_latex_paper"](main_tex=str(main_tex), **kw)


def test_cli_inspect_locks_and_modality_predicate_citation_audit_and_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.backend import MockBackend

    rules_file = tmp_path / ".asr-rules.yaml"
    rules_file.write_text(
        """
locked_terms:
  - "split property"
locked_predicates:
  - term: "factors through"
    forms: ["factorization through"]
    forbid_substitutes: ["depends on"]
  - term: "intertwines"
    forbid_substitutes: ["connects"]
""",
        encoding="utf-8",
    )

    orig_file = tmp_path / "proof.tex"
    orig_file.write_text(
        r"The local map $\phi$ factors through $\mathcal{A}/\mathcal{I}$~\cite[Thm.~1.5]{bratteli1987}, "
        r"and the boundary phase $\theta$ need not cancel~\cite[Prop.~1.18]{fannes1992}.",
        encoding="utf-8",
    )

    # 1) `stylus inspect-locks` auto-discovers `.asr-rules.yaml` and emits both JSON and human output
    res_json = runner.invoke(app, ["inspect-locks", str(orig_file)])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["rules_path"] is not None
    assert data["project_locked_terms"] == []  # `split property` absent -> source-scoped!
    assert [p["term"] for p in data["project_locked_predicates"]] == ["factors through"]
    assert any("need not" in q.lower() for q in data["mandatory_premises"]["prose_qualifiers"])
    assert len(data["tracked_citations_and_refs"]) == 2

    res_human = runner.invoke(app, ["inspect-locks", str(orig_file), "--no-json"])
    assert res_human.exit_code == 0, res_human.output
    assert "project_locked_predicates (active, 1):" in res_human.output
    assert "factors through" in res_human.output
    assert "tracked_citations_and_refs (2):" in res_human.output

    # Also supports stdin with explicit --rules
    res_stdin = runner.invoke(
        app,
        ["inspect-locks", "--rules", str(rules_file)],
        input=r"The operator $V$ intertwines $\pi_1$ and $\pi_2$ with the split property.",
    )
    assert res_stdin.exit_code == 0, res_stdin.output
    stdin_data = json.loads(res_stdin.output)
    assert stdin_data["project_locked_terms"] == ["split property"]
    assert [p["term"] for p in stdin_data["project_locked_predicates"]] == ["intertwines"]

    # 2) `stylus audit --strict-alerts` catches modality shift, verb downgrade, and citation swap (exit 2)
    bad_cand = tmp_path / "cand_bad.tex"
    bad_cand.write_text(
        r"The local map $\phi$ depends on $\mathcal{A}/\mathcal{I}$~\cite[Prop.~1.18]{fannes1992}, "
        r"and the boundary phase $\theta$ no longer cancels~\cite[Thm.~1.5]{bratteli1987}.",
        encoding="utf-8",
    )
    res_audit_bad = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(bad_cand), "--strict-alerts", "--no-json"],
    )
    assert res_audit_bad.exit_code == 2, res_audit_bad.output
    assert "NEGATION_SHIFT" in res_audit_bad.output
    assert "CONCEPT_SUBSTITUTION" in res_audit_bad.output
    assert "ENTITY_BINDING_SHIFT" in res_audit_bad.output
    assert "orig=[" in res_audit_bad.output

    # Faithful rewrite passes `stylus audit --strict-alerts` with exit 0
    good_cand = tmp_path / "cand_good.tex"
    good_cand.write_text(
        r"The boundary phase $\theta$ does not necessarily cancel~\cite[Prop.~1.18]{fannes1992}, "
        r"while the local map $\phi$ admits a factorization through $\mathcal{A}/\mathcal{I}$~\cite[Thm.~1.5]{bratteli1987}.",
        encoding="utf-8",
    )
    res_audit_ok = runner.invoke(
        app,
        ["audit", "-o", str(orig_file), "-t", str(good_cand), "--strict-alerts"],
    )
    assert res_audit_ok.exit_code == 0, res_audit_ok.output
    ok_payload = json.loads(res_audit_ok.output)
    assert ok_payload["fidelity_passed"] is True
    assert ok_payload["hard_passed"] is True

    # 3) `stylus check-skeleton` catches modality shift + citation swap and prints human matches
    bad_skel = tmp_path / "bad_skel.txt"
    bad_skel.write_text(
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The local map $\phi$ factors through $\mathcal{A}/\mathcal{I}$~\cite[Prop.~1.18]{fannes1992}." "\n"
        r"- [rigor: proof] The boundary phase $\theta$ no longer cancels~\cite[Thm.~1.5]{bratteli1987}." "\n",
        encoding="utf-8",
    )
    res_skel = runner.invoke(
        app,
        ["check-skeleton", "-o", str(orig_file), "-s", str(bad_skel), "--no-json"],
    )
    assert res_skel.exit_code == 0, res_skel.output
    assert "NEGATION_SHIFT" in res_skel.output
    assert "ENTITY_BINDING_SHIFT" in res_skel.output
    assert "locked_terms: factors through" in res_skel.output

    # 4) `stylus draft --rules ...` forwards `.asr-rules.yaml` `locked_predicates` into pipeline
    ok_skel = tmp_path / "ok_skel.txt"
    ok_skel.write_text(
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The operator $V$ intertwines $\pi_1$ and $\pi_2$ with the split property." "\n",
        encoding="utf-8",
    )
    fake_backend = MockBackend(
        [
            "The operator <MATH_1> connects <MATH_2> and <MATH_3> with the split property.",
            "Intertwining <MATH_2> and <MATH_3>, the operator <MATH_1> preserves the split property.",
        ]
    )
    monkeypatch.setattr("asr.pipeline.create_backend", lambda _serving: fake_backend)
    res_draft = runner.invoke(
        app,
        [
            "draft",
            "-s",
            "prl",
            "-n",
            "2",
            "-i",
            str(ok_skel),
            "--rules",
            str(rules_file),
            "--no-auto-redraft",
        ],
    )
    assert res_draft.exit_code == 0, res_draft.output
    draft_data = json.loads(res_draft.output)
    assert draft_data["tier0_count"] == 1
    assert draft_data["candidates"][0]["fidelity_tier"] == 0
    assert "Intertwining" in draft_data["candidates"][0]["unmasked_text"]
    assert draft_data["candidates"][1]["fidelity_tier"] == 2


@pytest.mark.asyncio
async def test_mcp_modality_predicates_project_locks_and_citation_misbinding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.backend import MockBackend

    _install_fake_mcp_modules(monkeypatch, variant="v2")
    server = build_mcp_server()
    assert len(server.tools) == 13
    assert set(server.tools.keys()) == EXPECTED_MCP_TOOLS

    rules_file = tmp_path / ".asr-rules.yaml"
    rules_file.write_text(
        """
locked_terms:
  - "split property"
locked_predicates:
  - term: "intertwines"
    forbid_substitutes: ["connects"]
""",
        encoding="utf-8",
    )

    orig = (
        r"The operator $V$ intertwines $\pi_1$ and $\pi_2$~\cite[Thm.~1.5]{bratteli1987}, "
        r"and the boundary phase $\theta$ need not cancel~\cite[Prop.~1.18]{fannes1992}."
    )
    bad = (
        r"The operator $V$ connects $\pi_1$ and $\pi_2$~\cite[Prop.~1.18]{fannes1992}, "
        r"and the boundary phase $\theta$ no longer cancels~\cite[Thm.~1.5]{bratteli1987}."
    )
    good = (
        r"The boundary phase $\theta$ does not necessarily cancel~\cite[Prop.~1.18]{fannes1992}, "
        r"while the operator $V$ is intertwining $\pi_1$ and $\pi_2$~\cite[Thm.~1.5]{bratteli1987}."
    )

    rep_bad = json.loads(
        await server.tools["audit_latex_rewrite"](
            original=orig,
            candidate=bad,
            rules_path=str(rules_file),
            style="prl",
        )
    )
    assert rep_bad["hard_passed"] is False
    assert rep_bad["fidelity_passed"] is False
    bad_codes = {a["code"] for a in rep_bad["drift_alerts"] if a["severity"] == "high"}
    assert {"NEGATION_SHIFT", "CONCEPT_SUBSTITUTION", "ENTITY_BINDING_SHIFT", "MISSING_LOCKED_TERM"} <= bad_codes

    rep_good = json.loads(
        await server.tools["audit_latex_rewrite"](
            original=orig,
            candidate=good,
            rules_path=str(rules_file),
            style="prl",
        )
    )
    assert rep_good["hard_passed"] is True
    assert rep_good["fidelity_passed"] is True

    # MCP draft_latex_paragraph forwards rules_path locked_predicates cleanly
    skel = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The operator $V$ intertwines $\pi_1$ and $\pi_2$ with the split property." "\n"
    )
    monkeypatch.setattr(
        "asr.pipeline.create_backend",
        lambda _serving: MockBackend(
            [
                "The operator <MATH_1> connects <MATH_2> and <MATH_3> with the split property.",
                "Intertwining <MATH_2> and <MATH_3>, the operator <MATH_1> preserves the split property.",
            ]
        ),
    )
    draft_payload = json.loads(
        await server.tools["draft_latex_paragraph"](
            skeleton=skel,
            style="prl",
            n=2,
            rules_path=str(rules_file),
            auto_redraft=False,
        )
    )
    assert draft_payload["tier0_count"] == 1
    assert draft_payload["candidates"][0]["fidelity_tier"] == 0
    assert draft_payload["candidates"][1]["fidelity_tier"] == 2

    # MCP check_skeleton_draft(..., strict_alerts=True) hard-blocks citation swap & modality drift
    bad_skel_str = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The operator $V$ intertwines $\pi_1$ and $\pi_2$~\cite[Prop.~1.18]{fannes1992}." "\n"
        r"- [rigor: proof] The boundary phase $\theta$ no longer cancels~\cite[Thm.~1.5]{bratteli1987}." "\n"
    )
    skel_strict_res = json.loads(
        await server.tools["check_skeleton_draft"](
            original=orig,
            skeleton=bad_skel_str,
            rules_path=str(rules_file),
            strict_alerts=True,
        )
    )
    assert skel_strict_res["passed"] is False
    assert "high_drift_alert:NEGATION_SHIFT" in skel_strict_res["hard_errors"]
    assert "high_drift_alert:ENTITY_BINDING_SHIFT" in skel_strict_res["hard_errors"]

    # CLI check-skeleton --strict-alerts exits 2 on bad skeleton and 0 on faithful skeleton;
    # CLI inspect-locks --no-json surfaces builtin_guarded_predicates
    orig_f = tmp_path / "dense_orig.tex"
    orig_f.write_text(orig, encoding="utf-8")
    bad_skel_f = tmp_path / "dense_bad_skel.txt"
    bad_skel_f.write_text(bad_skel_str, encoding="utf-8")
    good_skel_f = tmp_path / "dense_good_skel.txt"
    good_skel_f.write_text(
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The operator $V$ intertwines $\pi_1$ and $\pi_2$~\cite[Thm.~1.5]{bratteli1987}." "\n"
        r"- [rigor: proof] The boundary phase $\theta$ does not necessarily cancel~\cite[Prop.~1.18]{fannes1992}." "\n",
        encoding="utf-8",
    )
    res_strict_bad = runner.invoke(
        app,
        ["check-skeleton", "-o", str(orig_f), "-s", str(bad_skel_f), "--strict-alerts", "--no-json"],
    )
    assert res_strict_bad.exit_code == 2, res_strict_bad.output
    assert "high_drift_alert:ENTITY_BINDING_SHIFT" in res_strict_bad.output

    res_strict_ok = runner.invoke(
        app,
        ["check-skeleton", "-o", str(orig_f), "-s", str(good_skel_f), "--strict-alerts"],
    )
    assert res_strict_ok.exit_code == 0, res_strict_ok.output

    res_locks_human = runner.invoke(app, ["inspect-locks", str(orig_f), "--no-json"])
    assert res_locks_human.exit_code == 0, res_locks_human.output
    assert "builtin_guarded_predicates" in res_locks_human.output
    assert "cancellation_weakened" in res_locks_human.output




