"""Comprehensive unit tests for `asr.env` and `asr.audit`."""

from __future__ import annotations

import json
import os
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from asr.audit import (
    HIGH_RISK_ALERT_CODES,
    AuditReport,
    SkeletonCheckReport,
    assess_skeleton_density,
    audit_draft,
    check_skeleton_drift,
    compute_audit_density_comparison,
    evaluate_candidate_drift,
    extract_mandatory_premises,
    inspect_text_locks,
)
from asr.config import ValidationConfig
from asr.rules import ProjectRules
from asr.density_remediation import build_density_remediation
from asr.env import EnvReport, _detect_hardware_backend_hint, detect_environment
from asr.masker import mask_text
from asr.validator import is_negated_in_clause, validate_candidate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_executable(path: Path, script: str, *, win_script: str | None = None) -> Path:
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    if os.name == "nt" and win_script is not None:
        cmd_path = path.with_suffix(".cmd")
        cmd_path.write_text(win_script.replace("\r\n", "\n"), encoding="utf-8")
        return cmd_path
    return path


def _start_mock_llama_server(
    lora_adapters: list[dict[str, Any]],
) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/lora-adapters":
                body = json.dumps(lora_adapters).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://{host}:{port}"


# ---------------------------------------------------------------------------
# Environment Detection (`asr.env`)
# ---------------------------------------------------------------------------


def test_detect_env_draft_only_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")
    rep = detect_environment(tmp_path, check_server=False)

    assert isinstance(rep, EnvReport)
    assert rep.mode == "draft_only"
    assert rep.workspace_dir == str(tmp_path.resolve())
    assert rep.physanchor_toml is None
    assert rep.physanchor_cli_installed is False
    assert rep.physanchor_cli_path is None
    assert rep.physanchor_version is None
    assert rep.server_reachable is False
    assert rep.server_lora_adapters == []
    assert rep.platform_os != ""
    assert rep.arch != ""
    assert rep.hardware_backend_hint != ""
    assert any("check-skeleton" in step for step in rep.recommended_workflow)
    assert any("asr audit" in step for step in rep.recommended_workflow)
    # Must serialize cleanly to JSON
    as_dict = rep.to_dict()
    assert json.loads(json.dumps(as_dict))["mode"] == "draft_only"


def test_detect_env_physanchor_static_walks_upward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toml = tmp_path / "physanchor.toml"
    toml.write_text('project = "demo"\n', encoding="utf-8")
    nested = tmp_path / "sections" / "intro"
    nested.mkdir(parents=True)

    monkeypatch.setenv("PATH", "")
    rep = detect_environment(nested, check_server=False)

    assert rep.mode == "physanchor_static"
    assert rep.physanchor_toml == str(toml.resolve())
    assert rep.physanchor_cli_installed is False
    assert rep.physanchor_cli_path is None
    assert any("from-physanchor" in step for step in rep.recommended_workflow)


def test_detect_env_physanchor_full_with_stub_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toml = tmp_path / "physanchor.toml"
    toml.write_text('project = "demo"\n', encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = _make_executable(
        bin_dir / "physanchor",
        "#!/bin/sh\necho 'physanchor 0.4.2'\n",
        win_script="@echo off\necho physanchor 0.4.2\n",
    )
    llama_stub = _make_executable(
        bin_dir / "llama-server",
        "#!/bin/sh\necho 'llama-server stub'\n",
        win_script="@echo off\necho llama-server stub\n",
    )

    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    rep = detect_environment(tmp_path, check_server=False)

    assert rep.mode == "physanchor_full"
    assert rep.physanchor_toml == str(toml.resolve())
    assert rep.physanchor_cli_installed is True
    assert rep.physanchor_cli_path is not None
    assert Path(rep.physanchor_cli_path).resolve() == stub.resolve()
    assert rep.physanchor_version == "physanchor 0.4.2"
    assert rep.llama_server_path is not None
    assert Path(rep.llama_server_path).resolve() == llama_stub.resolve()
    assert any("frontier" in step for step in rep.recommended_workflow)
    assert any("--physanchor" in step for step in rep.recommended_workflow)
    assert any("asr draft --style prl|prb_prx --input " in step for step in rep.recommended_workflow)


def test_detect_env_recommended_workflow_uses_valid_draft_input_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    rep_draft = detect_environment(tmp_path, check_server=False)
    assert any("asr draft --style prl|prb_prx --input " in s for s in rep_draft.recommended_workflow)

    (tmp_path / "physanchor.toml").write_text('project = "demo"\n', encoding="utf-8")
    rep_static = detect_environment(tmp_path, check_server=False)
    assert any("asr draft --style prl|prb_prx --input " in s for s in rep_static.recommended_workflow)


def test_detect_env_broken_physanchor_version_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "physanchor.toml").write_text('project = "demo"\n', encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_executable(
        bin_dir / "physanchor",
        "#!/bin/sh\nexit 1\n",
        win_script="@echo off\nexit /b 1\n",
    )

    monkeypatch.setenv("PATH", str(bin_dir))
    rep = detect_environment(tmp_path, check_server=False)

    assert rep.mode == "physanchor_full"
    assert rep.physanchor_cli_installed is True
    assert rep.physanchor_version is None


def test_detect_env_live_server_probe_and_unreachable_fallback(tmp_path: Path) -> None:
    adapters = [
        {"id": 0, "path": "models/loras/asr-prl.gguf", "scale": 0.0},
        {"id": 1, "path": "models/loras/asr-prb_prx.gguf", "scale": 0.0},
    ]
    server, url = _start_mock_llama_server(adapters)
    try:
        cfg_file = tmp_path / "styles.yaml"
        cfg_file.write_text(
            f'serving:\n  backend: llama_server\n  base_url: "{url}"\nstyles: {{}}\n',
            encoding="utf-8",
        )
        rep = detect_environment(tmp_path, config_path=cfg_file, check_server=True, server_timeout=2.0)
        assert rep.server_url == url
        assert rep.server_reachable is True
        assert len(rep.server_lora_adapters) == 2
        assert rep.server_lora_adapters[0]["id"] == 0
    finally:
        server.shutdown()
        server.server_close()

    # Now the port is closed -> must return unreachable without raising
    rep_down = detect_environment(tmp_path, config_path=cfg_file, check_server=True, server_timeout=0.5)
    assert rep_down.server_reachable is False
    assert rep_down.server_lora_adapters == []


def test_detect_env_hf_space_probe_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_auth: list[str | None] = []
    mode_state = {"info_404": False}

    class _SpaceHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            seen_auth.append(self.headers.get("Authorization"))
            if self.path == "/gradio_api/info" and not mode_state["info_404"]:
                body = json.dumps(
                    {"named_endpoints": {"/generate_candidates": {"parameters": []}}}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/config" and mode_state["info_404"]:
                body = json.dumps({"version": "5.29.1"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SpaceHandler)
    host, port = server.server_address
    url = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setenv("HF_TOKEN", "hf_test_secret_123")
        cfg_file = tmp_path / "hf_styles.yaml"
        cfg_file.write_text(
            f'serving:\n  backend: hf_space\n  base_url: "{url}"\nstyles: {{}}\n',
            encoding="utf-8",
        )
        # 1. /gradio_api/info returns 200 with named_endpoints
        monkeypatch.setenv("PATH", "")
        rep = detect_environment(tmp_path, config_path=cfg_file, check_server=True, server_timeout=2.0)
        assert rep.serving_backend == "hf_space"
        assert rep.server_reachable is True
        assert any("/generate_candidates" in n for n in rep.notes)
        assert not any("`llama-server` not found on PATH" in n for n in rep.notes)
        assert "Bearer hf_test_secret_123" in seen_auth

        # 2. /gradio_api/info returns 404 -> falls back cleanly to /config
        mode_state["info_404"] = True
        rep_fb = detect_environment(tmp_path, config_path=cfg_file, check_server=True, server_timeout=2.0)
        assert rep_fb.serving_backend == "hf_space"
        assert rep_fb.server_reachable is True
        assert any("/config OK" in n for n in rep_fb.notes)
    finally:
        server.shutdown()
        server.server_close()

    # 3. Hub URL normalization (`huggingface.co/spaces/Alice/My_Space` -> `https://alice-my-space.hf.space`)
    hub_cfg = tmp_path / "hf_hub.yaml"
    hub_cfg.write_text(
        'serving:\n  backend: hf_space\n  base_url: "https://huggingface.co/spaces/Alice/My_Space"\nstyles: {}\n',
        encoding="utf-8",
    )
    rep_hub = detect_environment(tmp_path, config_path=hub_cfg, check_server=False)
    assert rep_hub.serving_backend == "hf_space"
    assert rep_hub.server_url == "https://alice-my-space.hf.space"


def test_hardware_backend_hints_across_platforms() -> None:
    mac_hint = _detect_hardware_backend_hint("Darwin", "arm64")
    win_hint = _detect_hardware_backend_hint("Windows", "AMD64")
    lin_hint = _detect_hardware_backend_hint("Linux", "x86_64")
    assert "Metal" in mac_hint
    assert "Windows" in win_hint and ("Vulkan" in win_hint or "CUDA" in win_hint)
    assert "Linux" in lin_hint


# ---------------------------------------------------------------------------
# Step-1 Skeleton Gate (`check_skeleton_drift`)
# ---------------------------------------------------------------------------


def test_check_skeleton_drift_raw_reordered_math_and_split_citations_passes() -> None:
    original = (
        "We consider a one-dimensional spin chain with Hamiltonian $H = -J \\sum_i Z_i Z_{i+1}$ "
        "on an $L \\times L$ geometry as introduced in Refs.~\\cite[Sec.~II]{wen1990,kitaev2003}. "
        "At $T = 0$, the gap reaches 1.5\\,meV for even $L$ in the thermodynamic limit."
    )
    skeleton = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- [rigor: literature] Study $L\\times L$ geometry following \\cite{kitaev2003} and \\cite{wen1990}.\n"
        "- [rigor: definition] Define 1D spin-chain Hamiltonian $H=-J\\sum_i Z_i Z_{i+1}$.\n"
        "- [rigor: derivation] Gap is 1.5 meV at $T=0$.\n"
        "[CONDITIONS]\n"
        "- Holds for even $L$ in the thermodynamic limit.\n"
    )
    rep = check_skeleton_drift(original, skeleton)

    assert isinstance(rep, SkeletonCheckReport)
    assert rep.detected_variant == "physanchor_ir"
    assert rep.passed is True
    assert rep.hard_errors == []
    assert rep.drift_alerts == []


def test_check_skeleton_drift_plain_bullets_autodetect_and_already_masked() -> None:
    orig_masked = (
        "We analyze <MATH_1> and <MATH_2> using the method of <CITE_1> "
        "and confirm that the excitation gap remains nonzero."
    )
    skel_masked = (
        "- Analyze <MATH_2> together with <MATH_1> following <CITE_1>.\n"
        "- Confirm excitation gap stays nonzero.\n"
    )
    rep = check_skeleton_drift(orig_masked, skel_masked, variant="auto")
    assert rep.detected_variant == "plain_bullets"
    assert rep.passed is True
    assert rep.hard_errors == []
    assert rep.drift_alerts == []

    # Missing placeholder fails hard
    skel_bad = (
        "- Analyze <MATH_2> following <CITE_1>.\n"
        "- Confirm excitation gap stays nonzero.\n"
    )
    rep_bad = check_skeleton_drift(orig_masked, skel_bad)
    assert rep_bad.passed is False
    assert any("missing_placeholders" in e for e in rep_bad.hard_errors)


def test_check_skeleton_drift_raw_original_with_masked_skeleton() -> None:
    original = (
        "We study $H_0$ and $V$ in Ref.~\\cite{wen1990} at 4.2\\,T and show that the gap does not vanish."
    )
    skeleton_masked = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- Analyze <MATH_2> and <MATH_1> following <CITE_1>.\n"
        "- At <NUM_1>, the gap is nonzero.\n"
    )
    rep = check_skeleton_drift(original, skeleton_masked)
    assert rep.passed is True
    assert rep.hard_errors == []
    assert rep.drift_alerts == []


def test_check_skeleton_drift_catches_mutated_math_and_semantic_drift() -> None:
    original = (
        "Our numerical simulations suggest that for some couplings $g \\le 1$, "
        "the bulk gap does not vanish in the limit $L \\to \\infty$."
    )
    skeleton_drifted = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: proof] Prove for all couplings $g < 1$ that the bulk gap vanishes.\n"
        "- Numerical study confirms result for $L \\to \\infty$.\n"
    )
    rep = check_skeleton_drift(original, skeleton_drifted)
    assert rep.passed is False
    assert any("missing_math" in e for e in rep.hard_errors)
    codes = {a.code for a in rep.drift_alerts}
    assert "NEGATION_SHIFT" in codes
    assert "QUANTIFIER_SHIFT" in codes
    assert "DROPPED_CONDITION" in codes
    assert "CERTAINTY_INFLATION" in codes
    assert "SIGN_OR_BOUND_SHIFT" in codes


def test_check_skeleton_drift_windows_crlf() -> None:
    orig_crlf = (
        "We analyze the Hamiltonian $H = H_0 + V$ in Ref.~\\cite{wen1990}.\r\n"
        "The gap equals 1.5 meV in the thermodynamic limit.\r\n"
    )
    skel_crlf = (
        "[ROLE] result\r\n"
        "[POINTS]\r\n"
        "- Analyze $H = H_0 + V$ following \\cite{wen1990}.\r\n"
        "- Gap equals 1.5\\,meV in the thermodynamic limit.\r\n"
    )
    rep = check_skeleton_drift(orig_crlf, skel_crlf)
    assert rep.passed is True
    assert rep.hard_errors == []
    assert rep.drift_alerts == []


# ---------------------------------------------------------------------------
# Cross-Step Audit (`audit_draft`): Entity Conservation & Structural Hygiene
# ---------------------------------------------------------------------------


def test_audit_draft_clean_latex_equivalence_passes_with_zero_alerts() -> None:
    original = (
        "We investigate a non-invertible Kramers-Wannier duality in a $\\mathbb{Z}_2$ chain "
        "with Hamiltonian $H = -J \\sum_i Z_i Z_{i+1}$ on an $L \\times L$ lattice (where $L \\leq 20$) "
        "using DMRG as in Refs.~\\cite[Sec.~II]{wen1990,kitaev2003} and Eq.~\\eqref{eq:ham}. "
        "In the thermodynamic limit, our numerical data suggests that all bulk excitations have a gap "
        "that does not vanish and equals 1.5\\,meV with phase factor $\\mathrm{i}$ and "
        "\\begin{equation} E_0 = -1 \\end{equation} under periodic boundary conditions."
    )
    candidate = (
        "Using DMRG on an $L\\times L$ lattice ($L \\le 20$), we study a non-invertible "
        "Kramers-Wannier duality for the $\\mathbb{Z}_2$ Hamiltonian $H=-J\\sum_i Z_i Z_{i+1}$ "
        "of Eq.~\\eqref{eq:ham} \\cite{kitaev2003}, building on Ref.~\\cite{wen1990}. "
        "Under PBC in the thermodynamic limit, numerical results indicate that every bulk excitation "
        "retains a nonzero 1.5 meV gap carrying phase $\\mathrm{i}$ with \\[ E_0 = -1 \\]."
    )
    rep = audit_draft(original, candidate)

    assert isinstance(rep, AuditReport)
    assert rep.hard_passed is True
    assert rep.hard_errors == []
    assert rep.drift_alerts == []
    assert rep.entity_summary["math"]["missing"] == 0
    assert rep.entity_summary["math"]["extra"] == 0
    assert rep.entity_summary["citations"]["original_count"] == 2
    assert rep.entity_summary["citations"]["candidate_count"] == 2
    assert rep.entity_summary["citations"]["missing"] == 0
    assert rep.entity_summary["refs"]["missing"] == 0
    assert rep.entity_summary["numbers"]["missing"] == 0
    assert rep.physanchor_lint is None
    assert "ENTAILED" in rep.agent_audit_protocol


def test_audit_draft_hard_fails_on_entity_corruption_and_structure() -> None:
    orig = (
        "We consider $H = H_0 + V$ with \\begin{equation} E = 0 \\label{eq:e0} \\end{equation} "
        "following \\cite{wen1990,kitaev2003}, Eq.~\\eqref{eq:e0}, \\url{https://example.org}, "
        "and a gap of 1.5 meV."
    )

    # 1. Modified formula
    r_math = audit_draft(orig, orig.replace("$H = H_0 + V$", "$H = H_0 - V$"))
    assert r_math.hard_passed is False
    assert r_math.entity_summary["math"]["missing"] == 1
    assert r_math.entity_summary["math"]["extra"] == 1

    # 2. Dropped \label inside display equation
    r_lbl = audit_draft(orig, orig.replace("\\begin{equation} E = 0 \\label{eq:e0} \\end{equation}", "\\[ E = 0 \\]"))
    assert r_lbl.hard_passed is False

    # 3. Missing BibTeX key + invented key
    r_cite = audit_draft(orig, orig.replace("\\cite{wen1990,kitaev2003}", "\\cite{wen1990,fake2026}"))
    assert r_cite.hard_passed is False
    assert r_cite.entity_summary["citations"]["missing"] == 1
    assert r_cite.entity_summary["citations"]["extra"] == 1

    # 4. Altered number
    r_num = audit_draft(orig, orig.replace("1.5 meV", "1.9 meV"))
    assert r_num.hard_passed is False
    assert r_num.entity_summary["numbers"]["missing"] == 1

    # 5. Missing ref & macro
    r_ref = audit_draft(orig, orig.replace("\\eqref{eq:e0}", "\\eqref{eq:e9}"))
    assert r_ref.hard_passed is False
    assert r_ref.entity_summary["refs"]["missing"] == 1

    r_mac = audit_draft(orig, orig.replace("\\url{https://example.org}", "\\url{https://other.org}"))
    assert r_mac.hard_passed is False
    assert r_mac.entity_summary["macros"]["missing"] == 1

    # 6. Empty candidate
    r_empty = audit_draft(orig, "   ")
    assert r_empty.hard_passed is False
    assert "empty_output" in r_empty.hard_errors

    # 7. Chat / think / IR tag / list / paragraph split leakage
    r_think = audit_draft(orig, f"<think>plan</think> {orig}")
    assert r_think.hard_passed is False
    assert "chat_or_think_leakage" in r_think.hard_errors

    r_ir = audit_draft(orig, f"[POINTS] {orig}")
    assert r_ir.hard_passed is False
    assert "ir_tag_leakage" in r_ir.hard_errors

    r_list = audit_draft(orig, f"- {orig}")
    assert r_list.hard_passed is False
    assert "markdown_list_or_heading_injection" in r_list.hard_errors

    r_split = audit_draft(orig, f"{orig}\r\n\r\nExtra paragraph.")
    assert r_split.hard_passed is False
    assert any(e.startswith("unexpected_paragraph_split:") for e in r_split.hard_errors)

    r_split_allowed = audit_draft(
        orig,
        f"{orig}\n\nExtra paragraph.",
        validation_config=ValidationConfig(allow_multi_paragraph=True),
    )
    assert r_split_allowed.hard_passed is True


# ---------------------------------------------------------------------------
# All 6 Deterministic Drift Alerts + Clean Negative Controls
# ---------------------------------------------------------------------------


def test_drift_alert_negation_shift_and_clean_controls() -> None:
    # Negation dropped (`does not break` -> `breaks`)
    r1 = audit_draft(
        "The perturbation does not break translation symmetry.",
        "The perturbation breaks translation symmetry.",
    )
    assert any(a.code == "NEGATION_SHIFT" and a.severity == "high" for a in r1.drift_alerts)

    # Subtle `vanishes` -> `remains finite`
    r2 = audit_draft(
        "The bulk gap vanishes at criticality.",
        "The bulk gap remains finite at criticality.",
    )
    assert any(a.code == "NEGATION_SHIFT" for a in r2.drift_alerts)

    # Clean double-negation equivalence (`does not vanish` <-> `is nonzero`) -> ZERO alert
    r_clean1 = audit_draft(
        "The bulk gap does not vanish in the gapped phase.",
        "The bulk gap is nonzero in the gapped phase.",
    )
    assert not any(a.code == "NEGATION_SHIFT" for a in r_clean1.drift_alerts)

    # Clean `does not have any` <-> `has no` -> ZERO negation or quantifier alert
    r_clean2 = audit_draft(
        "This phase does not have any local order parameter.",
        "This phase has no local order parameter.",
    )
    assert r_clean2.drift_alerts == []


def test_drift_alert_quantifier_shift_and_clean_controls() -> None:
    # `some` -> `all`
    r1 = audit_draft(
        "Some lattice models host a gapless boundary.",
        "All lattice models host a gapless boundary.",
    )
    assert any(a.code == "QUANTIFIER_SHIFT" and a.severity == "high" for a in r1.drift_alerts)

    # `sufficient` -> `necessary`
    r2 = audit_draft(
        "This anomaly is sufficient for a degenerate ground state.",
        "This anomaly is necessary for a degenerate ground state.",
    )
    assert any(a.code == "QUANTIFIER_SHIFT" for a in r2.drift_alerts)

    # `only` dropped & `for even $L$` -> `for all $L$`
    r3 = audit_draft(
        "The degeneracy holds only for even $L$.",
        "The degeneracy holds for all $L$.",
    )
    codes = {a.code for a in r3.drift_alerts}
    assert "QUANTIFIER_SHIFT" in codes
    assert "SIGN_OR_BOUND_SHIFT" in codes

    # Clean `all` <-> `every` -> ZERO alert
    r_clean = audit_draft(
        "All bulk excitations obey the sum rule.",
        "Every bulk excitation obeys the sum rule.",
    )
    assert r_clean.drift_alerts == []


def test_drift_alert_dropped_condition_and_clean_controls() -> None:
    r1 = audit_draft(
        "Assuming translation invariance, the correlation decays perturbatively in the limit $L \\to \\infty$.",
        "The correlation decays for $L \\to \\infty$.",
    )
    alert = next(a for a in r1.drift_alerts if a.code == "DROPPED_CONDITION")
    assert alert.severity == "high"
    assert "assuming" in alert.original_matches
    assert "perturbatively" in alert.original_matches
    assert "in the limit" in alert.original_matches

    # Clean `suggests` <-> `indicates` -> ZERO alert
    r_clean = audit_draft(
        "The scaling behavior suggests a continuous transition at zero temperature.",
        "The scaling behavior indicates a continuous transition at zero-temperature.",
    )
    assert r_clean.drift_alerts == []


def test_drift_alert_certainty_inflation() -> None:
    r1 = audit_draft(
        "Our numerical results suggest a topological transition.",
        "Our numerical results rigorously prove a topological transition.",
    )
    assert any(a.code == "CERTAINTY_INFLATION" and a.severity == "high" for a in r1.drift_alerts)

    # Subtle `suggest` -> `demonstrates`
    r2 = audit_draft(
        "Our numerical results suggest a topological transition.",
        "Our numerical results demonstrate a topological transition.",
    )
    assert any(a.code == "CERTAINTY_INFLATION" for a in r2.drift_alerts)

    # Clean non-hedged `we show` -> `we demonstrate` -> ZERO inflation
    r_clean = audit_draft(
        "We show that the operator commutes with $H$.",
        "We demonstrate that the operator commutes with $H$.",
    )
    assert not any(a.code == "CERTAINTY_INFLATION" for a in r_clean.drift_alerts)


def test_drift_alert_missing_terms_and_latex_immunity() -> None:
    orig = (
        "Using DMRG and QEC diagnostics, we classify non-invertible subsystem-symmetry "
        "odd-body Kramers-Wannier SPT chains in \\cite{kramers-wannier1941}."
    )
    cand_missing = (
        "We classify symmetric chains using standard methods in \\cite{kramers-wannier1941}."
    )
    rep = audit_draft(orig, cand_missing)
    alert = next(a for a in rep.drift_alerts if a.code == "MISSING_TERMS")
    assert alert.severity == "medium"
    for term in ("non-invertible", "subsystem-symmetry", "odd-body", "Kramers-Wannier", "DMRG", "QEC", "SPT"):
        assert term in alert.original_matches

    # De-hyphenated noun phrase (`subsystem symmetry`) should NOT false-trigger
    cand_clean = (
        "Using DMRG and QEC diagnostics, we classify non-invertible SPT chains with "
        "subsystem symmetry and odd-body Kramers-Wannier duality in \\cite{kramers-wannier1941}."
    )
    rep_clean = audit_draft(orig, cand_clean)
    assert not any(a.code == "MISSING_TERMS" for a in rep_clean.drift_alerts)


def test_drift_alert_sign_or_bound_shift_and_adverbial_even_control() -> None:
    # `$L \ge 2$` -> `$L > 2$`
    r1 = audit_draft("The bound holds for $L \\ge 2$.", "The bound holds for $L > 2$.")
    assert any(a.code == "SIGN_OR_BOUND_SHIFT" and a.severity == "high" for a in r1.drift_alerts)

    # `$h = J$` -> `$h \approx J$`
    r2 = audit_draft("Criticality occurs at $h = J$.", "Criticality occurs at $h \\approx J$.")
    assert any(a.code == "SIGN_OR_BOUND_SHIFT" for a in r2.drift_alerts)

    # `$-J$` -> `$+J$`
    r3 = audit_draft("The coupling is $-J$.", "The coupling is $+J$.")
    assert any(a.code == "SIGN_OR_BOUND_SHIFT" for a in r3.drift_alerts)

    # `positive` -> `negative` and `+1` -> `-1`
    r4 = audit_draft(
        "The eigenvalue is positive and equals $+1$.",
        "The eigenvalue is negative and equals $-1$.",
    )
    assert any(a.code == "SIGN_OR_BOUND_SHIFT" for a in r4.drift_alerts)

    # Adverbial `"even though"` / `"even in the limit"` must NOT trigger parity shift
    r_clean = audit_draft(
        "The gap remains open even in the thermodynamic limit.",
        "The gap remains open in the thermodynamic limit.",
    )
    assert not any(a.code == "SIGN_OR_BOUND_SHIFT" for a in r_clean.drift_alerts)


# ---------------------------------------------------------------------------
# Mentor Lint Attachment, Optional PhysAnchor Lint, Claim Checklist & CRLF
# ---------------------------------------------------------------------------


def test_audit_draft_mentor_lint_and_known_acronyms() -> None:
    from asr.rules import NotationRules, ProjectRules

    text = "In 2d, emergent exotic phases appear in HOCA models."
    r1 = audit_draft(text, text)
    rules1 = {i["rule_id"] for i in r1.mentor_lint["issues"]}
    assert "R1_ai_buzzword_emergent" in rules1
    assert "R1_ai_buzzword_exotic" in rules1
    assert "R10_unexpanded_acronym" in rules1
    assert "R11_lowercase_dimension" not in rules1

    r2 = audit_draft(
        text,
        text,
        known_acronyms={"HOCA"},
        rules=ProjectRules(notation_rules=NotationRules(uppercase_dimension_d=True)),
    )
    rules2 = {i["rule_id"] for i in r2.mentor_lint["issues"]}
    assert "R10_unexpanded_acronym" not in rules2
    assert "R11_lowercase_dimension" in rules2


def test_audit_draft_physanchor_lint_fallback_and_stub_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toml = tmp_path / "physanchor.toml"
    toml.write_text('project = "demo"\n', encoding="utf-8")
    text = "We study the Hamiltonian $H = H_0 + V$."

    # Without physanchor on PATH -> graceful skip, hard_passed stays True
    monkeypatch.setenv("PATH", "")
    r_skip = audit_draft(text, text, physanchor_toml=toml)
    assert r_skip.hard_passed is True
    assert r_skip.physanchor_lint is not None
    assert r_skip.physanchor_lint["ran"] is False
    assert r_skip.physanchor_lint["returncode"] is None
    assert "not installed" in r_skip.physanchor_lint["note"]

    # With executable stub physanchor on PATH -> runs and captures stdout/returncode
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_executable(
        bin_dir / "physanchor",
        "#!/bin/sh\necho \"lint-ok:$*\"\nexit 0\n",
        win_script="@echo off\necho lint-ok:%*\nexit /b 0\n",
    )
    monkeypatch.setenv("PATH", str(bin_dir))
    r_run = audit_draft(text, text, physanchor_toml=toml)
    assert r_run.hard_passed is True
    assert r_run.physanchor_lint is not None
    assert r_run.physanchor_lint["ran"] is True
    assert r_run.physanchor_lint["returncode"] == 0
    assert "lint-ok:lint --manifest" in r_run.physanchor_lint["stdout"]


def test_audit_draft_claim_checklist_and_crlf_sentence_splitting() -> None:
    original_crlf = (
        "As shown by Wen et al.~\\cite{wen1990} in Sec.~II, Eq.~\\eqref{eq:1} defines $H = H_0 + V$.\r\n"
        "In Fig.~\\ref{fig:1}, our numerical data suggests that the gap vanishes for $L \\ge 4$.\r\n"
    )
    skeleton_crlf = (
        "[ROLE] result\r\n"
        "[POINTS]\r\n"
        "- [rigor: literature] Define $H = H_0 + V$ in Eq.~\\eqref{eq:1} following \\cite{wen1990}.\r\n"
        "- [rigor: numerical] Gap vanishes in Fig.~\\ref{fig:1} for $L \\ge 4$.\r\n"
        "[CONDITIONS]\r\n"
        "- Holds for $L \\ge 4$.\r\n"
        "[CAVEATS]\r\n"
        "- Evidence is numerical and suggests the transition.\r\n"
    )
    candidate_crlf = (
        "Following Wen et al.~\\cite{wen1990} in Sec.~II, Eq.~\\eqref{eq:1} defines $H = H_0 + V$.\r\n"
        "In Fig.~\\ref{fig:1}, our data proves that the gap remains finite for $L > 4$.\r\n"
    )
    rep = audit_draft(original_crlf, candidate_crlf, skeleton_text=skeleton_crlf)

    # Sentences must NOT break on `et al.`, `Sec.`, `Eq.`, or `Fig.`
    s_items = [c for c in rep.claim_checklist if c.source == "original_sentence"]
    p_items = [c for c in rep.claim_checklist if c.source.startswith("skeleton_")]
    assert [c.id for c in s_items] == ["S1", "S2"]
    assert "$H = H_0 + V$" in s_items[0].latex_anchors
    assert "\\eqref{eq:1}" in s_items[0].latex_anchors
    assert "$L \\ge 4$" in s_items[1].latex_anchors
    assert "NEGATION_SHIFT" in s_items[1].related_alerts
    assert "CERTAINTY_INFLATION" in s_items[1].related_alerts
    assert "SIGN_OR_BOUND_SHIFT" in s_items[1].related_alerts

    assert [c.id for c in p_items] == ["P1", "P2", "P3", "P4"]
    assert [c.source for c in p_items] == [
        "skeleton_point",
        "skeleton_point",
        "skeleton_condition",
        "skeleton_caveat",
    ]
    assert "$L \\ge 4$" in p_items[2].latex_anchors
    assert "CERTAINTY_INFLATION" in p_items[3].related_alerts

    # Full JSON round-trip
    data = rep.to_dict()
    assert len(json.loads(json.dumps(data))["claim_checklist"]) == 6


# ---------------------------------------------------------------------------
# Round 1 Acceptance Regressions (APS Prose Equivalence & Subtle Drift Catch)
# ---------------------------------------------------------------------------


def test_aps_closed_non_prefixes_zero_fp_and_real_fn_catch() -> None:
    # Clean APS hyphenated -> closed-up rewrite must produce ZERO alerts
    orig = (
        "We analyze non-equilibrium, non-perturbative, non-degenerate, non-linear, "
        "non-negative, and non-vanishing response functions."
    )
    cand = (
        "We analyze nonequilibrium, nonperturbative, nondegenerate, nonlinear, "
        "nonnegative, and nonvanishing response functions."
    )
    rep_clean = audit_draft(orig, cand)
    assert rep_clean.hard_passed is True
    assert rep_clean.drift_alerts == []

    # Flipping closed-up APS `non*` prefixes to positive forms MUST fire HIGH NEGATION_SHIFT
    for bad_orig, bad_cand in (
        ("The system displays nonequilibrium dynamics.", "The system displays equilibrium dynamics."),
        ("This requires a nonperturbative treatment.", "This requires a perturbative treatment."),
        ("The ground state is nondegenerate.", "The ground state is degenerate."),
        ("The order parameter is nonvanishing.", "The order parameter is vanishing."),
    ):
        rep = audit_draft(bad_orig, bad_cand)
        assert any(
            a.code == "NEGATION_SHIFT" and a.severity == "high" for a in rep.drift_alerts
        ), f"Expected NEGATION_SHIFT for {bad_orig!r} -> {bad_cand!r}"


def test_not_only_but_also_deai_zero_fp_while_only_to_not_only_caught() -> None:
    # Removing AI-ism `not only ... but also` must NOT trigger NEGATION_SHIFT or QUANTIFIER_SHIFT
    orig = "This model not only exhibits topological order, but also hosts gapless edge modes."
    cand = "This model exhibits topological order and hosts gapless edge modes."
    rep_clean = audit_draft(orig, cand)
    assert rep_clean.drift_alerts == []

    # Relaxing a real `only` into `not only ... but also` MUST still trigger QUANTIFIER_SHIFT
    rep_relax = audit_draft(
        "The anomaly holds only in 1D.",
        "The anomaly holds not only in 1D, but also in 2D.",
    )
    assert any(a.code == "QUANTIFIER_SHIFT" and a.severity == "high" for a in rep_relax.drift_alerts)


def test_rhetorical_even_zero_fp_while_parity_even_still_caught() -> None:
    # Rhetorical adverb `even` rewrites must NOT trigger SIGN_OR_BOUND_SHIFT
    r1 = audit_draft(
        "Even $L = 4$ exhibits the boundary mode.",
        "The boundary mode already appears at $L = 4$.",
    )
    assert not any(a.code == "SIGN_OR_BOUND_SHIFT" for a in r1.drift_alerts)

    r2 = audit_draft(
        "The topological phase survives even weak disorder and even modest interactions.",
        "The topological phase persists under weak disorder and modest interactions.",
    )
    assert not any(a.code == "SIGN_OR_BOUND_SHIFT" for a in r2.drift_alerts)

    # Genuine parity `even` shifts MUST still fire HIGH SIGN_OR_BOUND_SHIFT
    for o_txt, c_txt in (
        ("The degeneracy holds for even $L$.", "The degeneracy holds for all $L$."),
        ("We include even-body terms.", "We include odd-body terms."),
        ("Spins live on even sites.", "Spins live on odd sites."),
        ("When $L$ is even, the gap closes.", "When $L$ is odd, the gap closes."),
    ):
        rep = audit_draft(o_txt, c_txt)
        assert any(
            a.code == "SIGN_OR_BOUND_SHIFT" and a.severity == "high" for a in rep.drift_alerts
        ), f"Expected SIGN_OR_BOUND_SHIFT for {o_txt!r} -> {c_txt!r}"


def test_verb_provided_zero_fp_while_conditional_provided_caught() -> None:
    # Transitive verb & passive participle `provided` must NOT trigger DROPPED_CONDITION
    r_verb = audit_draft(
        "Ref.~\\cite{wen1990} provided the foundational classification.",
        "Ref.~\\cite{wen1990} introduced the foundational classification.",
    )
    assert r_verb.drift_alerts == []

    r_participle = audit_draft(
        "The derivation, provided in Appendix A, yields $E_0$.",
        "The derivation in Appendix A yields $E_0$.",
    )
    assert r_participle.drift_alerts == []

    # Conditional `provided` / `provided that` MUST still trigger DROPPED_CONDITION when dropped
    for o_txt, c_txt in (
        ("The bound holds provided that $g < g_c$.", "The bound holds for $g < g_c$."),
        ("The bound holds, provided $g < g_c$.", "The bound holds for $g < g_c$."),
        ("Provided $L$ is even, the gap opens.", "For even $L$, the gap opens."),
        ("The bound holds provided $L$ is large.", "The bound holds for large $L$."),
    ):
        rep = audit_draft(o_txt, c_txt)
        assert any(
            a.code == "DROPPED_CONDITION" and a.severity == "high" for a in rep.drift_alerts
        ), f"Expected DROPPED_CONDITION for {o_txt!r} -> {c_txt!r}"


def test_absence_of_any_npi_and_lacks_negation() -> None:
    # `In the absence of any` -> `Without` must produce ZERO alerts
    r_npi = audit_draft(
        "In the absence of any perturbation, the gap vanishes.",
        "Without perturbations, the gap vanishes.",
    )
    assert r_npi.drift_alerts == []

    # `has no` <-> `lacks` preserves polarity -> ZERO alerts
    r_equiv = audit_draft(
        "This phase has no local order parameter.",
        "This phase lacks a local order parameter.",
    )
    assert r_equiv.drift_alerts == []

    # `lacks` -> `possesses` flips polarity -> HIGH NEGATION_SHIFT
    r_flip = audit_draft(
        "This phase lacks a local order parameter.",
        "This phase possesses a local order parameter.",
    )
    assert any(a.code == "NEGATION_SHIFT" and a.severity == "high" for a in r_flip.drift_alerts)


def test_exact_diagonalization_bare_exists_and_second_only_drop() -> None:
    # Expanding `ED` -> `exact diagonalization` must NOT trigger CERTAINTY_INFLATION
    r_ed = audit_draft(
        "Using ED, we compute the low-lying spectrum.",
        "Using exact diagonalization, we compute the low-lying spectrum.",
    )
    assert not any(a.code == "CERTAINTY_INFLATION" for a in r_ed.drift_alerts)

    # Replacing bare verb `exists` -> `appears` must NOT trigger QUANTIFIER_SHIFT
    r_exists = audit_draft(
        "A Majorana zero mode exists at each end.",
        "A Majorana zero mode appears at each end.",
    )
    assert r_exists.drift_alerts == []

    # Dropping a 2nd `only` MUST trigger HIGH QUANTIFIER_SHIFT
    r_only = audit_draft(
        "The bound applies only to 1D chains and closes only at $h = J$.",
        "The bound applies only to 1D chains and closes at $h = J$.",
    )
    assert any(a.code == "QUANTIFIER_SHIFT" and a.severity == "high" for a in r_only.drift_alerts)


def test_single_token_math_braces_and_repeated_eqref_merge() -> None:
    orig = (
        "The $\\mathbb{Z}_{2}$ symmetry yields $E_{0} = -2J$ in Eq.~\\eqref{eq:ham}, "
        "and Eq.~\\eqref{eq:ham} fixes the spectrum."
    )
    cand = (
        "The $\\mathbb{Z}_2$ symmetry yields $E_0 = -2J$ in Eq.~\\eqref{eq:ham}, "
        "fixing the spectrum."
    )
    rep = audit_draft(orig, cand)
    assert rep.hard_passed is True
    assert rep.hard_errors == []
    assert rep.drift_alerts == []
    assert rep.entity_summary["math"]["missing"] == 0
    assert rep.entity_summary["refs"]["missing"] == 0

    # Dropping the ref altogether still hard-fails
    rep_drop = audit_draft(orig, "The $\\mathbb{Z}_2$ symmetry yields $E_0 = -2J$, fixing the spectrum.")
    assert rep_drop.hard_passed is False
    assert rep_drop.entity_summary["refs"]["missing"] == 1

    # Multi-character subscript braces must NOT collapse (`a_{12}` != `a_12`)
    rep_multi = audit_draft("We define $a_{12}$.", "We define $a_12$.")
    assert rep_multi.hard_passed is False


# ---------------------------------------------------------------------------
# ASR v4.1 Transparent [[...]] Term Locking in check_skeleton_drift & audit_draft
# ---------------------------------------------------------------------------


def test_check_skeleton_drift_strips_locked_terms_and_populates_report() -> None:
    original = (
        "We analyze Kramers-Wannier duality and non-invertible symmetry for the spin chain "
        "$H = -J \\sum_i Z_i Z_{i+1}$ following Ref.~\\cite{wen1990}. "
        "In the thermodynamic limit, the bulk gap stays finite at 1.5\\,meV."
    )
    skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- Study [[Kramers-Wannier]] duality and [[non-invertible symmetry]] for "
        "$H = -J \\sum_i Z_i Z_{i+1}$ following \\cite{wen1990}.\n"
        "- Bulk gap stays finite at 1.5\\,meV in the thermodynamic limit.\n"
        "[LOCKED_TERMS]\n"
        "- Kramers-Wannier\n"
        "- bulk gap\n"
    )
    rep = check_skeleton_drift(original, skeleton)
    assert rep.passed is True
    assert rep.hard_errors == []
    assert rep.drift_alerts == []
    assert rep.locked_terms == ["Kramers-Wannier", "non-invertible symmetry", "bulk gap"]
    assert json.loads(json.dumps(rep.to_dict()))["locked_terms"] == [
        "Kramers-Wannier",
        "non-invertible symmetry",
        "bulk gap",
    ]

    # Also works cleanly when original and skeleton are pre-masked with inline `[[...]]`
    orig_masked = (
        "We study Kramers-Wannier duality for <MATH_1> using <CITE_1> "
        "and confirm that the excitation gap remains nonzero."
    )
    skel_masked = (
        "- Analyze [[Kramers-Wannier]] duality for <MATH_1> per <CITE_1>.\n"
        "- Confirm excitation gap remains nonzero.\n"
    )
    rep_masked = check_skeleton_drift(orig_masked, skel_masked)
    assert rep_masked.passed is True
    assert rep_masked.locked_terms == ["Kramers-Wannier"]

    # Skeleton containing ONLY a `[LOCKED_TERMS]` block is rejected as empty_skeleton while preserving locked_terms
    rep_empty = check_skeleton_drift(original, "[LOCKED_TERMS]\n- Kramers-Wannier\n")
    assert rep_empty.passed is False
    assert "empty_skeleton" in rep_empty.hard_errors
    assert rep_empty.locked_terms == ["Kramers-Wannier"]


def test_audit_draft_locked_terms_pass_and_fail_missing_locked_term() -> None:
    original = (
        "We study Kramers-Wannier duality and chiral anomaly in a $\\mathbb{Z}_2$ spin chain "
        "with Hamiltonian $H = -J \\sum_i Z_i Z_{i+1}$ following Ref.~\\cite{wen1990}."
    )
    skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- Analyze [[Kramers-Wannier]] duality for $\\mathbb{Z}_2$ chain $H = -J \\sum_i Z_i Z_{i+1}$ "
        "following \\cite{wen1990}.\n"
        "[LOCKED_TERMS]\n"
        "- chiral anomaly\n"
    )

    # 1. Candidate preserves all locked terms (including case/en-dash variant; audit is strictly read-only)
    cand_ok = (
        "Following Ref.~\\cite{wen1990}, we investigate kramers--wannier duality and the "
        "chiral anomaly in the $\\mathbb{Z}_2$ spin chain $H = -J \\sum_i Z_i Z_{i+1}$."
    )
    rep_ok = audit_draft(
        original,
        cand_ok,
        skeleton_text=skeleton,
        locked_terms=["chiral anomaly", "spin chain"],
    )
    assert rep_ok.hard_passed is True
    assert rep_ok.passed is True
    assert rep_ok.hard_errors == []
    assert rep_ok.locked_terms == ["Kramers-Wannier", "chiral anomaly", "spin chain"]
    assert rep_ok.missing_locked_terms == []
    assert not any(a.code == "MISSING_LOCKED_TERM" for a in rep_ok.drift_alerts)
    # `[LOCKED_TERMS]` bullet must NOT leak into claim_checklist P items
    p_items = [c for c in rep_ok.claim_checklist if c.source.startswith("skeleton_")]
    assert len(p_items) == 1
    assert "[[" not in p_items[0].text

    # 2. Candidate drops `Kramers-Wannier` (from skeleton `[[...]]`) and `spin chain` (explicit arg)
    cand_missing = (
        "Following Ref.~\\cite{wen1990}, we investigate self-duality and the chiral anomaly "
        "in the $\\mathbb{Z}_2$ lattice model $H = -J \\sum_i Z_i Z_{i+1}$."
    )
    rep_fail = audit_draft(
        original,
        cand_missing,
        skeleton_text=skeleton,
        locked_terms=["spin chain"],
    )
    assert rep_fail.hard_passed is False
    assert rep_fail.passed is False
    assert rep_fail.locked_terms == ["Kramers-Wannier", "chiral anomaly", "spin chain"]
    assert rep_fail.missing_locked_terms == ["Kramers-Wannier", "spin chain"]
    assert "missing_locked_term:Kramers-Wannier" in rep_fail.hard_errors
    assert "missing_locked_term:spin chain" in rep_fail.hard_errors
    lock_alert = next(a for a in rep_fail.drift_alerts if a.code == "MISSING_LOCKED_TERM")
    assert lock_alert.severity == "high"
    assert lock_alert.original_matches == ["Kramers-Wannier", "spin chain"]
    # Claim checklist links MISSING_LOCKED_TERM to S1 & P1
    s1 = next(c for c in rep_fail.claim_checklist if c.id == "S1")
    p1 = next(c for c in rep_fail.claim_checklist if c.id == "P1")
    assert "MISSING_LOCKED_TERM" in s1.related_alerts
    assert "MISSING_LOCKED_TERM" in p1.related_alerts

    # 3. Term appearing ONLY inside math or \cite{...} does NOT satisfy prose lock
    cand_only_in_cite = (
        "Following Ref.~\\cite{Kramers-Wannier}, we study the $\\mathbb{Z}_2$ model "
        "$H = -J \\sum_i Z_i Z_{i+1}$ with chiral anomaly."
    )
    rep_cite_only = audit_draft(
        "Following Ref.~\\cite{Kramers-Wannier}, we study the $\\mathbb{Z}_2$ model $H = -J \\sum_i Z_i Z_{i+1}$.",
        cand_only_in_cite,
        locked_terms=["Kramers-Wannier"],
    )
    assert rep_cite_only.hard_passed is False
    assert rep_cite_only.passed is False
    assert rep_cite_only.missing_locked_terms == ["Kramers-Wannier"]
    assert any(a.code == "MISSING_LOCKED_TERM" and a.severity == "high" for a in rep_cite_only.drift_alerts)

    # 4. Empty candidate fails and records all locked terms as missing; JSON serialization works
    rep_empty = audit_draft(original, "   ", locked_terms=["Kramers-Wannier"])
    assert rep_empty.hard_passed is False
    assert rep_empty.passed is False
    assert rep_empty.missing_locked_terms == ["Kramers-Wannier"]
    data = json.loads(json.dumps(rep_fail.to_dict()))
    assert data["locked_terms"] == ["Kramers-Wannier", "chiral anomaly", "spin chain"]
    assert data["missing_locked_terms"] == ["Kramers-Wannier", "spin chain"]


# ---------------------------------------------------------------------------
# Stylus v4.3 Deterministic Anti-Drift & Fidelity Hard-Gate Tests
# ---------------------------------------------------------------------------


def test_v43_is_negated_in_clause_and_negated_certainty_zero_fp() -> None:
    # 1. Direct unit checks on is_negated_in_clause across clause-local negation markers
    negated_cases = [
        ("Our scaling suggests---but does not prove---that a gap opens.", "prove"),
        ("Our scaling suggests--but does not prove--that a gap opens.", "prove"),
        ("Our scaling suggests, but does not prove, that a gap opens.", "prove"),
        ("The calculation does not, however, rigorously prove the conjecture.", "prove"),
        ("These numerics never prove a bulk gap.", "prove"),
        ("Finite-size data cannot establish the thermodynamic limit.", "establish"),
        ("Finite-size data can not rigorously confirm the bound.", "confirm"),
        ("The study did not prove criticality.", "prove"),
        ("The method will not guarantee uniqueness.", "guarantee"),
        ("This ansatz would not rigorously establish the claim.", "establish"),
        ("Without proving the theorem, we bound the spectrum.", "proving"),
        ("This argument fails to conclusively prove the claim.", "prove"),
        ("The scaling falls short of rigorously proving the gap.", "proving"),
        ("The data neither proves nor confirms the transition.", "proves"),
        ("The data neither proves nor confirms the transition.", "confirms"),
        ("There is no exact solution in this sector.", "exact"),
        ("The evidence hardly proves a continuous transition.", "proves"),
        ("The scaling scarcely establishes a universal exponent.", "establishes"),
        ("We rely on numerics rather than proving the bound.", "proving"),
        ("Instead of rigorously confirming the claim, we test it.", "confirming"),
        ("We employ a non-exact approximation.", "exact"),
    ]
    for sentence, target in negated_cases:
        idx = sentence.index(target)
        assert is_negated_in_clause(sentence, idx) is True, f"Expected negated for {target!r} in {sentence!r}"

    # Positive (unnegated) cases including clause resets, no-go compounds, and additive `not only`
    unnegated_cases = [
        ("We do not assume PBC, but we prove the bound.", "prove"),
        ("We do not assume PBC, and we conclusively prove the bound.", "prove"),
        ("The numerics do not prove X; our theorem proves Y.", "proves"),
        ("For no-go theorems we prove a spectral obstruction.", "prove"),
        ("This work not only proves X, but also confirms Y.", "proves"),
        ("This work not only proves X, but also confirms Y.", "confirms"),
        ("Our numerical results rigorously prove a transition.", "prove"),
    ]
    for sentence, target in unnegated_cases:
        idx = sentence.index(target)
        assert is_negated_in_clause(sentence, idx) is False, f"Expected unnegated for {target!r} in {sentence!r}"

    # 2. Verbatim "suggests---but does not prove---that" with [rigor: numerical] & [CAVEATS] -> ZERO alerts!
    orig = (
        "Our finite-size DMRG scaling suggests---but does not prove---that the bulk gap "
        "remains nonzero for $L \\ge 16$."
    )
    skel = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: numerical] Finite-size DMRG scaling suggests---but does not prove---that "
        "the bulk gap stays nonzero for $L \\ge 16$.\n"
        "[CAVEATS]\n"
        "- Numerical observation does not prove the thermodynamic limit.\n"
    )
    rep_audit = audit_draft(orig, orig, skeleton_text=skel)
    assert rep_audit.hard_passed is True
    assert rep_audit.fidelity_passed is True
    assert rep_audit.high_alert_count == 0
    assert not any(a.code == "CERTAINTY_INFLATION" for a in rep_audit.drift_alerts)

    # Same zero-FP guarantee in validator.validate_candidate
    vrep_clean = validate_candidate(mask_text(skel).masked, mask_text(orig).masked)
    assert vrep_clean.passed is True
    assert vrep_clean.certainty_inflation_flags == []

    # Negated escalation verb (`does not demonstrate`) must also produce ZERO CERTAINTY_INFLATION
    orig_esc = "Our numerical scaling suggests, yet does not demonstrate, a finite gap."
    rep_esc_clean = audit_draft(orig_esc, orig_esc, skeleton_text=skel)
    assert not any(a.code == "CERTAINTY_INFLATION" for a in rep_esc_clean.drift_alerts)

    # 3. Second unnegated occurrence in the same paragraph MUST STILL BE CAUGHT (finditer, not first search!)
    cand_second_unneg = (
        "Our finite-size DMRG scaling suggests---but does not prove---that the bulk gap "
        "remains nonzero for $L \\ge 16$, and our analysis proves it conclusively."
    )
    rep_second = audit_draft(orig, cand_second_unneg, skeleton_text=skel)
    assert any(a.code == "CERTAINTY_INFLATION" and a.severity == "high" for a in rep_second.drift_alerts)
    vrep_second = validate_candidate(mask_text(skel).masked, mask_text(cand_second_unneg).masked)
    assert "proves" in vrep_second.certainty_inflation_flags
    assert "conclusively" in vrep_second.certainty_inflation_flags

    # 4. Dropping negation (`does not prove` -> `proves`) MUST fire BOTH CERTAINTY_INFLATION & NEGATION_SHIFT
    cand_drop_neg = "Our finite-size DMRG scaling proves that the bulk gap remains nonzero for $L \\ge 16$."
    rep_drop_neg = audit_draft(orig, cand_drop_neg, skeleton_text=skel)
    codes_drop = {a.code for a in rep_drop_neg.drift_alerts}
    assert "CERTAINTY_INFLATION" in codes_drop
    assert "NEGATION_SHIFT" in codes_drop

    # 5. Skeleton claiming [rigor: proof] on negated-prove source MUST still flag CERTAINTY_INFLATION
    skel_bad_rigor = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: proof] Finite-size DMRG scaling suggests---but does not prove---that "
        "the bulk gap stays nonzero for $L \\ge 16$.\n"
        "- Scaling holds for $L \\ge 16$.\n"
    )
    skel_rep = check_skeleton_drift(orig, skel_bad_rigor)
    assert any(a.code == "CERTAINTY_INFLATION" for a in skel_rep.drift_alerts)


def test_v43_count_aware_quantifiers_and_new_condition_groups() -> None:
    # 1. Count drops across all quantifier groups
    count_drop_pairs = [
        (
            "The sum rule holds for all momenta $k$ and every band $n$.",
            "The sum rule holds for all momenta $k$ and bands $n$.",
        ),
        (
            "There exists a zero mode in some sectors and some defects host bound states.",
            "There exists a zero mode in sectors and defects host bound states.",
        ),
        (
            "The model has a unique ground state and a unique gap.",
            "The model has a unique ground state and a gap.",
        ),
        (
            "This condition is sufficient for stability and sufficient for gapping.",
            "This condition is sufficient for stability and for gapping.",
        ),
        (
            "Symmetry is necessary for the degeneracy and necessary for quantization.",
            "Symmetry is necessary for the degeneracy and for quantization.",
        ),
        (
            "There are at least two zero modes and at least one edge channel.",
            "There are at least two zero modes and one edge channel.",
        ),
        (
            "There are at most two zero modes and at most one edge channel.",
            "There are at most two zero modes and one edge channel.",
        ),
    ]
    for orig, cand in count_drop_pairs:
        rep = audit_draft(orig, cand)
        assert any(
            a.code == "QUANTIFIER_SHIFT" and a.severity == "high" for a in rep.drift_alerts
        ), f"Expected count-aware QUANTIFIER_SHIFT for {orig!r} -> {cand!r}"

    # Exact-count mismatch (1 -> 2) on exclusivity/uniqueness/sufficiency/necessity
    rep_inc_unique = audit_draft(
        "The model has a unique ground state and a finite gap.",
        "The model has a unique ground state and a unique finite gap.",
    )
    assert any(a.code == "QUANTIFIER_SHIFT" for a in rep_inc_unique.drift_alerts)

    # Clean negated quantifiers & iff equivalence -> ZERO false alarms
    clean_pairs = [
        (
            "This anomaly does not necessarily imply a unique ground state and does not always close the gap.",
            "This anomaly does not necessarily imply a unique ground state and does not always close the gap.",
        ),
        (
            "The ground state is gapped if and only if $d \\mid N$.",
            "The ground state is gapped iff $d \\mid N$.",
        ),
        (
            "All bulk modes are not always gapped.",
            "Every bulk mode is not always gapped.",
        ),
    ]
    for orig, cand in clean_pairs:
        rep = audit_draft(orig, cand)
        assert not any(
            a.code == "QUANTIFIER_SHIFT" for a in rep.drift_alerts
        ), f"Unexpected QUANTIFIER_SHIFT for {orig!r} -> {cand!r}"

    # 2. All 4 new high-severity _CONDITION_GROUPS
    dropped_cond_pairs = [
        (
            "The degeneracy arises whenever $d \\mid N$ unless perturbations are added.",
            "The degeneracy arises for $d \\mid N$ with perturbations.",
        ),
        (
            "The boundary anomaly vanishes when $p$ divides $q$ at commensurate filling.",
            "The boundary anomaly vanishes for $p$ and $q$ at the filling.",
        ),
        (
            "We obtain a variational upper bound for the single-quasiparticle excitation.",
            "We obtain a variational estimate for the excitation.",
        ),
        (
            "The upper bound holds for $L \\ge 4$.",
            "The lower bound holds for $L \\ge 4$.",
        ),
        (
            "Consider a translation-invariant, multiplicity-free, frustration-free, self-dual spectrum.",
            "Consider a translation-invariant spectrum.",
        ),
        (
            "For any square-free integer $N$ and reflection-invariant chain, the state is gapped.",
            "For any integer $N$ and chain, the state is gapped.",
        ),
    ]
    for orig, cand in dropped_cond_pairs:
        rep = audit_draft(orig, cand)
        assert any(
            a.code == "DROPPED_CONDITION" and a.severity == "high" for a in rep.drift_alerts
        ), f"Expected HIGH DROPPED_CONDITION for {orig!r} -> {cand!r}"

    # Nominalized equivalence (`translation-invariant` -> `translation invariance`) -> ZERO DROPPED_CONDITION
    rep_nom = audit_draft(
        "Consider a translation-invariant and self-dual spin chain.",
        "Consider a spin chain with translation invariance and self-duality.",
    )
    assert not any(a.code == "DROPPED_CONDITION" for a in rep_nom.drift_alerts)


def test_v43_missing_math_qualifier_and_unpacked_controls() -> None:
    orig = (
        "We construct a $\\tau$-invariant, $G$-symmetric, $\\mathbb{Z}_{2}$-odd "
        "$\\ell$-spin chain on a $1$-d ring at $n$-th order."
    )

    # 1. Clean natural unpacking within ~4-5 words + brace normalization -> ZERO MISSING_MATH_QUALIFIER
    cand_unpacked = (
        "On a $1$-d ring at $n$-th order, we construct a chain of $\\ell$ spins that is "
        "invariant under $\\tau$, symmetric under $G$, and odd under $\\mathbb{Z}_2$."
    )
    rep_clean = audit_draft(orig, cand_unpacked)
    assert rep_clean.hard_passed is True
    assert not any(a.code == "MISSING_MATH_QUALIFIER" for a in rep_clean.drift_alerts)

    # Nominalized unpacking (`$\tau$ invariance`, `spin-$\ell$`) -> ZERO MISSING_MATH_QUALIFIER
    cand_nom = (
        "On a $1$-d ring at $n$-th order, we construct a spin-$\\ell$ chain with $\\tau$ invariance, "
        "$G$ symmetry, and odd $\\mathbb{Z}_2$ charge."
    )
    rep_nom = audit_draft(orig, cand_nom)
    assert not any(a.code == "MISSING_MATH_QUALIFIER" for a in rep_nom.drift_alerts)

    # 2. Dropping qualifiers while keeping bare math symbols -> HIGH MISSING_MATH_QUALIFIER
    cand_dropped = (
        "We construct a $\\tau$, $G$, $\\mathbb{Z}_2$, $\\ell$ chain on a $1$-d ring at $n$-th order."
    )
    rep_drop = audit_draft(orig, cand_dropped)
    alert = next(a for a in rep_drop.drift_alerts if a.code == "MISSING_MATH_QUALIFIER")
    assert alert.severity == "high"
    assert "$\\tau$-invariant" in alert.original_matches
    assert "$G$-symmetric" in alert.original_matches
    assert "$\\mathbb{Z}_{2}$-odd" in alert.original_matches
    assert "$\\ell$-spin" in alert.original_matches
    assert "$1$-d" not in alert.original_matches
    assert "$n$-th" not in alert.original_matches
    assert "$\\tau$-invariant" in rep_drop.missing_premises
    assert "MISSING_MATH_QUALIFIER" in rep_drop.claim_checklist[0].related_alerts

    # 3. Detached across sentence boundary MUST STILL BE CAUGHT
    rep_detached = audit_draft(
        "We study a $\\tau$-invariant Hamiltonian.",
        "We study an invariant Hamiltonian. Here $\\tau$ acts antiunitarily.",
    )
    assert any(a.code == "MISSING_MATH_QUALIFIER" and a.severity == "high" for a in rep_detached.drift_alerts)


def test_v43_concept_substitution_and_clean_controls() -> None:
    bad_pairs = [
        (
            "Our ansatz gives a variational upper bound on the single-quasiparticle excitation.",
            "Our ansatz gives the exact bulk gap of the system.",
        ),
        (
            "The ground-state multiplet forms a degenerate manifold.",
            "The Hamiltonian exhibits a unique ground state at its minimum.",
        ),
        (
            "The anomaly forbids a unique gapped symmetric phase.",
            "The anomaly guarantees a unique gapped symmetric phase.",
        ),
        (
            "The Lieb-Schultz-Mattis theorem rules out a unique gapped ground state.",
            "The Lieb-Schultz-Mattis theorem admits a unique gapped ground state.",
        ),
        (
            "This condition is sufficient for gaplessness.",
            "This condition is necessary for gaplessness.",
        ),
        (
            "This condition is necessary for gaplessness.",
            "This condition is sufficient for gaplessness.",
        ),
    ]
    for orig, cand in bad_pairs:
        rep = audit_draft(orig, cand)
        assert any(
            a.code == "CONCEPT_SUBSTITUTION" and a.severity == "high" for a in rep.drift_alerts
        ), f"Expected HIGH CONCEPT_SUBSTITUTION for {orig!r} -> {cand!r}"
        assert rep.fidelity_passed is False

    # Clean controls (must NOT trigger CONCEPT_SUBSTITUTION)
    clean_pairs = [
        (
            "Our variational ansatz estimates the bulk gap.",
            "Our variational ansatz approximates the bulk gap.",
        ),
        (
            "The ground state is non-degenerate and sits at the energy minimum.",
            "The ground state is nondegenerate and sits at the energy minimum.",
        ),
        (
            "The anomaly rules out a unique gapped phase.",
            "The anomaly does not guarantee a unique gapped phase.",
        ),
        (
            "Condition A is both necessary and sufficient for stability.",
            "Condition A is necessary and sufficient for stability.",
        ),
    ]
    for orig, cand in clean_pairs:
        rep = audit_draft(orig, cand)
        assert not any(
            a.code == "CONCEPT_SUBSTITUTION" for a in rep.drift_alerts
        ), f"Unexpected CONCEPT_SUBSTITUTION for {orig!r} -> {cand!r}"


def test_v43_entity_binding_shift_crosswire_vs_clean_restructuring() -> None:
    orig = (
        "At bond dimension $\\chi = 128$, the ground-state energy is $E_1 = -1.42$. "
        "At bond dimension $\\chi = 256$, the ground-state energy is $E_2 = -1.45$."
    )

    # 1. Cross-wired math bindings -> HIGH ENTITY_BINDING_SHIFT
    cand_swapped = (
        "At bond dimension $\\chi = 128$, the ground-state energy is $E_2 = -1.45$. "
        "At bond dimension $\\chi = 256$, the ground-state energy is $E_1 = -1.42$."
    )
    rep_swap = audit_draft(orig, cand_swapped)
    assert rep_swap.hard_passed is True  # backward-compatible default strict_alerts=False
    assert rep_swap.fidelity_passed is False
    assert rep_swap.high_alert_count >= 1
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in rep_swap.drift_alerts)

    rep_swap_strict = audit_draft(orig, cand_swapped, strict_alerts=True)
    assert rep_swap_strict.hard_passed is False
    assert rep_swap_strict.fidelity_passed is False
    assert "high_drift_alert:ENTITY_BINDING_SHIFT" in rep_swap_strict.hard_errors

    # 2. Cross-wired prose numbers -> HIGH ENTITY_BINDING_SHIFT
    orig_num = "At 10 K, the excitation gap is 1.5 meV. At 20 K, the excitation gap is 0.8 meV."
    cand_num_swap = "At 10 K, the excitation gap is 0.8 meV. At 20 K, the excitation gap is 1.5 meV."
    rep_num_swap = audit_draft(orig_num, cand_num_swap)
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in rep_num_swap.drift_alerts)

    # 3. Clean verbatim merge into one sentence -> ZERO ENTITY_BINDING_SHIFT
    cand_merged = (
        "At bond dimension $\\chi = 128$ the ground-state energy is $E_1 = -1.42$, "
        "whereas at $\\chi = 256$ it reaches $E_2 = -1.45$."
    )
    rep_merged = audit_draft(orig, cand_merged)
    assert not any(a.code == "ENTITY_BINDING_SHIFT" for a in rep_merged.drift_alerts)

    # 4. Clean merge of S1+S2 intact alongside S3 -> ZERO ENTITY_BINDING_SHIFT
    orig_3 = f"{orig} On an $L = 20$ ring, the bulk gap is $\\Delta = 0.5$."
    cand_3_merge = f"{cand_merged} On an $L = 20$ ring, the bulk gap is $\\Delta = 0.5$."
    rep_3_merge = audit_draft(orig_3, cand_3_merge)
    assert not any(a.code == "ENTITY_BINDING_SHIFT" for a in rep_3_merge.drift_alerts)

    # 5. Clean split of S1 without mixing with S2 -> ZERO ENTITY_BINDING_SHIFT
    cand_split = (
        "We first set bond dimension $\\chi = 128$. This yields ground-state energy $E_1 = -1.42$. "
        "At bond dimension $\\chi = 256$, the ground-state energy is $E_2 = -1.45$."
    )
    rep_split = audit_draft(orig, cand_split)
    assert not any(a.code == "ENTITY_BINDING_SHIFT" for a in rep_split.drift_alerts)

    # 6. Clean sentence reorder keeping original pairings -> ZERO ENTITY_BINDING_SHIFT
    cand_reorder = (
        "At bond dimension $\\chi = 256$, the ground-state energy is $E_2 = -1.45$. "
        "At bond dimension $\\chi = 128$, the ground-state energy is $E_1 = -1.42$."
    )
    rep_reorder = audit_draft(orig, cand_reorder)
    assert not any(a.code == "ENTITY_BINDING_SHIFT" for a in rep_reorder.drift_alerts)


def test_v43_paren_patch_regression_and_clean_controls() -> None:
    # 1. Extra >=6-word parenthetical patch -> PAREN_PATCH_REGRESSION (medium)
    orig_long = "Assuming periodic boundary conditions in the thermodynamic limit, the bulk gap stays open."
    cand_long = "The bulk gap stays open (assuming periodic boundary conditions in the thermodynamic limit)."
    rep_long = audit_draft(orig_long, cand_long)
    alert_long = next(a for a in rep_long.drift_alerts if a.code == "PAREN_PATCH_REGRESSION")
    assert alert_long.severity == "medium"

    # 2. Extra math-relation parenthetical ($d \mid N$) -> PAREN_PATCH_REGRESSION
    orig_math = "The degeneracy holds whenever $d \\mid N$."
    cand_math = "The degeneracy holds whenever ($d \\mid N$)."
    rep_math = audit_draft(orig_math, cand_math)
    assert any(a.code == "PAREN_PATCH_REGRESSION" and a.severity == "medium" for a in rep_math.drift_alerts)

    # 3. Extra condition-cue parenthetical -> PAREN_PATCH_REGRESSION
    orig_cue = "Provided $L$ is even, the edge mode survives."
    cand_cue = "The edge mode survives (provided $L$ is even)."
    rep_cue = audit_draft(orig_cue, cand_cue)
    assert any(a.code == "PAREN_PATCH_REGRESSION" and a.severity == "medium" for a in rep_cue.drift_alerts)

    # 4. Clean citation/ref parens and acronym expansion -> ZERO PAREN_PATCH_REGRESSION
    orig_cite = "Using DMRG, the gap stays nonzero in Ref.~\\cite{wen1990} and Eq.~\\eqref{eq:1}."
    cand_cite = (
        "Using density matrix renormalization group (DMRG), the gap stays nonzero "
        "(see Ref.~\\cite{wen1990} and Eq.~\\eqref{eq:1})."
    )
    rep_cite = audit_draft(orig_cite, cand_cite)
    assert not any(a.code == "PAREN_PATCH_REGRESSION" for a in rep_cite.drift_alerts)


def test_v43_mandatory_premises_evaluate_drift_and_audit_report_fields() -> None:
    # 1. Verify HIGH_RISK_ALERT_CODES exact membership
    expected_high_codes = {
        "NEGATION_SHIFT",
        "QUANTIFIER_SHIFT",
        "DROPPED_CONDITION",
        "CERTAINTY_INFLATION",
        "SIGN_OR_BOUND_SHIFT",
        "MISSING_LOCKED_TERM",
        "MISSING_MATH_QUALIFIER",
        "CONCEPT_SUBSTITUTION",
        "ENTITY_BINDING_SHIFT",
    }
    assert HIGH_RISK_ALERT_CODES == expected_high_codes

    # 2. Verify extract_mandatory_premises
    src = (
        "For $H = H_0 + V$ at $T = 0$, the $\\tau$-invariant, $G$-symmetric chain has a "
        "multiplicity-free spectrum and a single-quasiparticle variational upper bound "
        "for the ground-state multiplet whenever $d \\mid N$, $L \\ge 4$, $k \\in \\mathbb{Z}$, "
        "and $n \\equiv 1$ in the thermodynamic limit under periodic boundary conditions with odd-body terms."
    )
    premises = extract_mandatory_premises(src)
    assert set(premises.keys()) == {"math_conditions", "math_qualifiers", "prose_qualifiers"}
    assert "$d \\mid N$" in premises["math_conditions"]
    assert "$L \\ge 4$" in premises["math_conditions"]
    assert "$k \\in \\mathbb{Z}$" in premises["math_conditions"]
    assert "$n \\equiv 1$" in premises["math_conditions"]
    # Trivial assignments (`H = H_0 + V`, `T = 0`) must NOT be classified as math_conditions
    assert "$H = H_0 + V$" not in premises["math_conditions"]
    assert "$T = 0$" not in premises["math_conditions"]

    assert premises["math_qualifiers"] == ["$\\tau$-invariant", "$G$-symmetric"]
    for pq in (
        "multiplicity-free",
        "single-quasiparticle",
        "variational",
        "upper bound",
        "multiplet",
        "whenever",
        "thermodynamic limit",
        "periodic boundary",
        "odd-body",
    ):
        assert pq in premises["prose_qualifiers"]

    # 3. Verify evaluate_candidate_drift (lightweight evaluator + locked terms + paren patch + skeleton source)
    cand_bad = (
        "For $H = H_0 + V$ at $T = 0$, the $\\tau$ and $G$ chain has an exact bulk gap "
        "for $L \\ge 4$, $k \\in \\mathbb{Z}$, and $n \\equiv 1$ "
        "(assuming standard boundary conditions for large chains)."
    )
    alerts = evaluate_candidate_drift(
        src,
        cand_bad,
        locked_terms=["multiplicity-free"],
    )
    alert_codes = {a.code for a in alerts}
    assert "MISSING_MATH_QUALIFIER" in alert_codes
    assert "DROPPED_CONDITION" in alert_codes
    assert "CONCEPT_SUBSTITUTION" in alert_codes
    assert "MISSING_LOCKED_TERM" in alert_codes
    assert "PAREN_PATCH_REGRESSION" in alert_codes

    # Clean candidate via evaluate_candidate_drift produces ZERO alerts
    assert evaluate_candidate_drift(src, src, locked_terms=["multiplicity-free"]) == []

    # 4. Verify AuditReport v4.3 fields, strict_alerts flag, JSON round-trip, and protocol updates
    rep_default = audit_draft(src, cand_bad, locked_terms=["multiplicity-free"])
    assert rep_default.high_alert_count >= 4
    assert rep_default.fidelity_passed is False
    assert "$d \\mid N$" in rep_default.missing_premises
    assert "$\\tau$-invariant" in rep_default.missing_premises
    assert "multiplicity-free" in rep_default.missing_premises
    assert "upper bound" in rep_default.missing_premises
    assert "redraft_latex_paragraph" in rep_default.agent_audit_protocol
    assert "stylus redraft" in rep_default.agent_audit_protocol
    assert "PAREN_PATCH_REGRESSION" in rep_default.agent_audit_protocol

    rep_strict = audit_draft(src, cand_bad, locked_terms=["multiplicity-free"], strict_alerts=True)
    assert rep_strict.hard_passed is False
    assert rep_strict.fidelity_passed is False
    assert "high_drift_alert:MISSING_MATH_QUALIFIER" in rep_strict.hard_errors
    assert "high_drift_alert:CONCEPT_SUBSTITUTION" in rep_strict.hard_errors

    # JSON round-trip preserves all new fields cleanly
    payload = json.loads(json.dumps(rep_strict.to_dict()))
    assert payload["high_alert_count"] == rep_strict.high_alert_count
    assert payload["fidelity_passed"] is False
    assert payload["missing_premises"] == rep_strict.missing_premises

    # Clean audit sets fidelity_passed=True, high_alert_count=0, missing_premises=[]
    rep_ok = audit_draft(src, src, locked_terms=["multiplicity-free"], strict_alerts=True)
    assert rep_ok.hard_passed is True
    assert rep_ok.fidelity_passed is True
    assert rep_ok.high_alert_count == 0
    assert rep_ok.missing_premises == []


def test_check_skeleton_drift_extracts_weights_warns_unpruned_and_populates_phase15_flags() -> None:
    from asr.postprocess import prune_skeleton_cut_candidates

    original = (
        "We extend or replace uniform symmetry with a modulated symmetry class for $H = H_0 + V$. "
        "This bosonic modulo-8 law is distinct from the fermionic classification. "
        "Here the three lifts correspond to three SPTs with an \\emph{edge twist}."
    )
    skeleton = (
        "[ROLE] intro\n"
        "[POINTS]\n"
        "- [rigor: derivation] [weight: core] Extend or replace uniform symmetry with a modulated "
        "symmetry class of $H = H_0 + V$ and its [[edge twist]] lifts.\n"
        "- [weight: context] [rigor: literature] Three lifts correspond to three SPTs.\n"
        "[CAVEATS]\n"
        "- [weight: cut_candidate] This bosonic modulo-8 law is distinct from the fermionic classification.\n"
    )

    rep = check_skeleton_drift(original, skeleton)
    assert rep.passed is True
    assert rep.locked_terms == ["edge twist"]
    assert rep.weight_summary["core"] == [
        "Extend or replace uniform symmetry with a modulated symmetry class of $H = H_0 + V$ and its edge twist lifts."
    ]
    assert rep.weight_summary["context"] == ["Three lifts correspond to three SPTs."]
    assert rep.weight_summary["cut_candidate"] == [
        "This bosonic modulo-8 law is distinct from the fermionic classification."
    ]
    assert rep.cut_candidates == rep.weight_summary["cut_candidate"]
    assert "unpruned_cut_candidates:1" in rep.warnings

    flag_ids = {f["rule_id"] for f in rep.phase15_flags}
    assert "MICRO_BRANCHING_IN_MOTIVATION" in flag_ids
    assert "UNANCHORED_DEFENSIVE_HEDGE" in flag_ids
    assert "ANALOGY_OBJECT_CHECK" in flag_ids
    assert "COINED_PHYSICS_TERM" in flag_ids

    # Result/setup role triggers SCOPE_MISREADING_STRESS_TEST when no concrete example cue is present
    rep_result = check_skeleton_drift(
        "Our theorem holds across the entire symmetry class for $H = H_0 + V$.",
        "[ROLE] result\n[POINTS]\n- [weight: core] Theorem holds across the entire symmetry class for $H = H_0 + V$.\n",
    )
    assert any(f["rule_id"] == "SCOPE_MISREADING_STRESS_TEST" for f in rep_result.phase15_flags)

    # JSON serialization includes weight_summary, cut_candidates, and phase15_flags
    serialized = json.loads(json.dumps(rep.to_dict()))
    assert serialized["cut_candidates"] == rep.cut_candidates
    assert serialized["weight_summary"] == rep.weight_summary
    assert len(serialized["phase15_flags"]) == len(rep.phase15_flags)

    # Two-step pruning: prune skeleton and update original before locking
    pruned_skel = prune_skeleton_cut_candidates(skeleton)
    pruned_orig = (
        "We generalize uniform symmetry to a modulated symmetry class for $H = H_0 + V$, "
        "for instance on a mixed chain. Here the three lifts form the \\emph{edge twist} sector."
    )
    rep_pruned = check_skeleton_drift(pruned_orig, pruned_skel)
    assert rep_pruned.passed is True
    assert rep_pruned.cut_candidates == []
    assert not any(w.startswith("unpruned_cut_candidates:") for w in rep_pruned.warnings)
    assert "[CAVEATS]" not in pruned_skel
    assert "[weight:" not in pruned_skel


# ---------------------------------------------------------------------------
# Wave 2B: Actionable Density Remediation, Skeleton Gate, Audit Density & P0-4
# ---------------------------------------------------------------------------


def test_density_remediation_h3_splits_causal_guards_and_actionable_items() -> None:
    # 1. Natural topic-shift + anaphoric glue: S0 introduces setup, S1 begins with
    #    anaphoric "This construction unifies..." (must NOT split after S0), S2 begins
    #    with "Physically, ..." shifting to new symbols (MUST split cleanly after S1).
    topic_shift_para = (
        "We construct a lattice Hamiltonian $H = \\sum_j (J X_j X_{j+1} + h Z_j)$ on a "
        "periodic chain of $L$ sites hosting a symmetry-protected phase. "
        "This construction unifies the projective boundary action $U_\\alpha$ with the "
        "bulk flux sector $\\Phi_0$ across all even system sizes. "
        "Physically, coupling the edge spins to an external bath $\\Gamma_b$ (with spectral "
        "cutoff $\\omega_c$ well below the bulk gap $\\Delta_b$ in the weak-coupling regime) "
        "shifts the correlation length $\\xi_b$ (see SM Sec. II) while introducing an "
        "auxiliary diagnostic $\\mathcal{K}_a$. "
        "This behavior is distinct from the isolated clean chain without dissipation."
    )
    rem = build_density_remediation(topic_shift_para, profile="prl_main", role="intro")
    assert rem["suggested_split_after_sentence"] == 1
    assert rem["split_confidence"] == "high"
    assert "discourse_topic_shift" in rem["split_rationale"]
    assert rem["culprit_sentence_index"] == 2
    assert rem["culprit_load"]["words"] > 0
    assert rem["culprit_load"]["symbols"] >= 2
    assert rem["culprit_load"]["parens"] == 1
    assert rem["culprit_load"]["load_score"] > 0.0
    # Non-ref paren caught with split_or_move_to_sm (>=8 words); `(see SM Sec. II)` excluded
    assert len(rem["unpack_parentheticals"]) == 1
    assert rem["unpack_parentheticals"][0]["s"] == 2
    assert rem["unpack_parentheticals"][0]["action"] == "split_or_move_to_sm"
    assert "SM Sec." not in rem["unpack_parentheticals"][0]["snippet"]
    # Single-use decorated symbol flagged standalone, and defensive hedge flagged
    assert "\\mathcal{K}_a" in rem.get("offload_symbols", [])
    assert any(c["rule_id"] == "UNANCHORED_DEFENSIVE_HEDGE" for c in rem.get("cut_candidates", []))
    assert "split_paragraph_after_S1" in rem.get("recommended_actions", [])

    # Explicit paper_once_used_symbols narrows offload list deterministically
    rem_once = build_density_remediation(
        topic_shift_para,
        profile="prl_main",
        paper_once_used_symbols={"\\mathcal{K}_a"},
    )
    assert rem_once.get("offload_symbols") == ["\\mathcal{K}_a"]

    # 2. Tight causal derivation chain -> H3 MUST abstain rather than severing logic
    causal_chain = (
        "We apply a unitary transformation $U$ to the spin-chain Hamiltonian $H_0$ so that "
        "the bulk interactions decouple cleanly into independent local clusters on the ring. "
        "Therefore, every local charge operator $Q_j$ commutes identically with the transformed "
        "Hamiltonian $H'$ across all boundary sectors without introducing extra mixing terms. "
        "Hence, the ground-state manifold splits into exact degenerate multiplets labeled by "
        "the conserved parity eigenvalues $p_k \\in \\{\\pm 1\\}$ throughout the gapped regime. "
        "Consequently, the finite-size energy splitting decays exponentially with the chain "
        "length $L$ once the bulk correlation length $\\xi$ remains strictly finite."
    )
    rem_causal = build_density_remediation(causal_chain, profile="prl_main")
    assert rem_causal["suggested_split_after_sentence"] is None
    assert rem_causal["split_confidence"] == "none"
    assert rem_causal["split_rationale"] == "causal_chain_intact_prefer_sentence_prune"

    # 3. Single long sentence (>40w prose) -> abstains and advises internal sentence split
    single_long = (
        "We demonstrate that the modulated one-dimensional lattice Hamiltonian $H$ with "
        "nearest-neighbor couplings $J_1$ and next-nearest-neighbor couplings $J_2$ exhibits "
        "an anomalous symmetry-protected boundary multiplet whenever the periodic system size "
        "satisfies the exact parity divisibility condition across all translation-invariant "
        "sectors while preserving the finite bulk spectral gap throughout the thermodynamic limit."
    )
    rem_single = build_density_remediation(single_long, profile="prl_main")
    assert rem_single["suggested_split_after_sentence"] is None
    assert rem_single["split_rationale"] == "single_sentence_split_internally"
    assert any(a.startswith("split_long_sentence_S0(") for a in rem_single.get("recommended_actions", []))

    # 4. Short 2-sentence paragraph -> abstains cleanly
    short_two = "We consider a gapped spin chain $H$. Its ground state is unique under periodic boundaries."
    rem_short = build_density_remediation(short_two, profile="prl_main")
    assert rem_short["suggested_split_after_sentence"] is None
    assert rem_short["split_rationale"] == "too_short_for_paragraph_split"

    # 5. Equation trailer ("where ...") & short lead-in -> never creates <20-word orphan
    leadin_trailer = (
        "Three extensions follow directly. "
        "First, consider the projected Hamiltonian $H_{\\mathrm{eff}} = P H P$ on a ring of $L$ sites "
        "with local couplings $J_1$ and $J_2$. "
        "where $P = \\prod_j P_j$ projects onto the low-energy subspace at every site. "
        "Physically, adding a weak transverse field $g$ lifts the residual degeneracy and opens "
        "a measurable spectral gap $\\Delta_g$ in the finite-size excitation spectrum."
    )
    rem_orphan = build_density_remediation(leadin_trailer, profile="prl_main")
    assert rem_orphan["suggested_split_after_sentence"] != 0
    assert rem_orphan["suggested_split_after_sentence"] != 1

    # 6. Pre-masked `mask_res` with comments strips `<COMMENT_k>` and pure-English Track 3
    #    bottleneck is pinpointed via `prose_load`
    prose_dense = (
        "We examine transport across clean quantum wires. % internal note ignored\n"
        "Although disorder suppresses ballistic conduction, whereas weak interactions enhance "
        "backscattering because momentum relaxation accelerates whenever umklapp scattering "
        "activates, the interplay of boundary contact resistance and thermalization complicates "
        "the extraction of intrinsic conductivities. "
        "Standard numerical benchmarks confirm these trends."
    )
    mres_cmt = mask_text(prose_dense, mask_numbers=True, preserve_comments=True)
    rem_prose = build_density_remediation(
        prose_dense,
        mask_res=mres_cmt,
        profile="prl_main",
        density_info={"trigger_reasons": ["prose_cognitive_load"]},
    )
    assert rem_prose["culprit_sentence_index"] == 1
    assert rem_prose["culprit_load"]["prose_load"] > 0.0
    assert "simplify_dense_prose_clauses" in rem_prose.get("recommended_actions", [])
    assert "internal note" not in rem_prose["culprit_sentence_snippet"]

    # 7. Blocker 1 regression: context-merged `rules.known_symbols` + `seen_symbols` / `exempt_symbols`
    #    must keep active symbols visible in `culprit_load["symbols"]` instead of erasing them
    from asr.rules import PaperContext, ProjectRules

    crowded_ctx_para = (
        "Using the previously established notation, we relate the Hamiltonian $H$ with couplings "
        "$J$ and $\\alpha$ and field $\\beta$ on a ring of $L$ sites to the bulk gap $\\Delta$, "
        "correlation length $\\xi$, flux $\\Phi$, and curvature $\\Omega$ across the low-energy sector."
    )
    all_nine = {"H", "J", "\\alpha", "\\beta", "L", "\\Delta", "\\xi", "\\Phi", "\\Omega"}
    merged_rules = ProjectRules(known_symbols=sorted(all_nine))
    rem_explicit = build_density_remediation(
        crowded_ctx_para,
        rules=merged_rules,
        seen_symbols=all_nine,
        exempt_symbols=set(),
        profile="prl_main",
    )
    assert rem_explicit["culprit_load"]["symbols"] == 9
    rem_deducted = build_density_remediation(
        crowded_ctx_para,
        rules=merged_rules,
        seen_symbols=all_nine,
        profile="prl_main",
    )
    assert rem_deducted["culprit_load"]["symbols"] == 9

    # `audit_draft(..., context=...)` also separates `defined_symbols` (prior) from `known_symbols` (exempt)
    ctx_audit = PaperContext(defined_symbols=sorted(all_nine))
    rep_ctx_aud = audit_draft(crowded_ctx_para, crowded_ctx_para, context=ctx_audit, profile="prl_main")
    assert rep_ctx_aud.mentor_lint["metrics"]["novel_symbols_count"] == 0
    assert rep_ctx_aud.mentor_lint["metrics"]["active_symbols_count"] == 9
    assert rep_ctx_aud.mentor_lint["metrics"]["active_symbol_crowding_triggered"] is True
    assert rep_ctx_aud.mentor_lint["remediation"]["culprit_load"]["symbols"] == 9


def test_check_skeleton_drift_density_gate_routing_abstract_and_strict_density() -> None:
    # 1. Clean PRL skeleton -> keep, not overloaded
    clean_orig = (
        "We study a one-dimensional spin model $H_0$ on a periodic ring of $L$ sites. "
        "Its bulk excitation gap $\\Delta$ remains finite throughout the gapped phase."
    )
    clean_skel = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- [rigor: definition] Study one-dimensional spin model $H_0$ on periodic ring of $L$ sites.\n"
        "- [rigor: derivation] Bulk excitation gap $\\Delta$ remains finite in gapped phase.\n"
    )
    rep_clean = check_skeleton_drift(clean_orig, clean_skel, profile="prl_main")
    assert rep_clean.passed is True
    assert rep_clean.density_assessment["overloaded"] is False
    assert rep_clean.density_assessment["recommended_action"] == "keep"
    assert not any(w.startswith("skeleton_overload:") for w in rep_clean.warnings)

    # 2. Overloaded skeleton rescued by pruning `[weight: cut_candidate]` -> advisory prune,
    #    passes EVEN under `strict_density=True` because overload vanishes after pruning
    prunable_orig = (
        "We define a one-dimensional lattice Hamiltonian $H$ with nearest-neighbor couplings "
        "$J_1$ and $J_2$ together with a transverse field $h$ and weak perturbation $g$. "
        "The resulting model preserves the global symmetry $U_1$ and hosts a finite bulk "
        "excitation gap $\\Delta$ that remains robust across finite periodic chains. "
        "As an optional aside for completeness, an auxiliary parameter $\\kappa_1$ and a "
        "secondary field $\\lambda_2$ appear only in supplementary checks and do not enter "
        "the main phase diagram."
    )
    prunable_skel = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- [weight: core] Define lattice Hamiltonian $H$ with coupling $J_1$ and $J_2$.\n"
        "- [weight: core] Include transverse field $h$ and perturbation $g$.\n"
        "- [weight: core] Model preserves symmetry $U_1$ with finite bulk gap $\\Delta$.\n"
        "- [weight: context] Bulk gap remains robust in finite chains.\n"
        "[CAVEATS]\n"
        "- [weight: cut_candidate] Optional aside on auxiliary parameter $\\kappa_1$.\n"
        "- [weight: cut_candidate] Optional aside on secondary field $\\lambda_2$.\n"
        "- [weight: cut_candidate] Additional background note for completeness.\n"
    )
    rep_prune = check_skeleton_drift(prunable_orig, prunable_skel, profile="prl_main", strict_density=True)
    assert rep_prune.density_assessment["overloaded"] is True
    assert rep_prune.density_assessment["overload_reasons_after_prune"] == []
    assert rep_prune.density_assessment["recommended_action"] == "prune_cut_candidates"
    assert "skeleton_overload:prune_cut_candidates" in rep_prune.warnings
    assert rep_prune.passed is True

    # 3. Truly overloaded PRL skeleton (6 points + 2 symbol-routed conditions + 1 global caveat)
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
    rep_advisory = check_skeleton_drift(heavy_orig, heavy_skel, profile="prl_main", strict_density=False)
    assert rep_advisory.passed is True
    assert "skeleton_overload:split_paragraph" in rep_advisory.warnings
    da = rep_advisory.density_assessment
    assert da["overloaded"] is True
    assert da["split_allowed"] is True
    assert da["recommended_action"] == "split_paragraph"
    split = da["suggested_split"]
    assert split is not None
    assert len(split["paragraph_1_bullets"]) >= 2
    assert len(split["paragraph_2_bullets"]) >= 2
    # Symbol affinity routes `$N \mid L$` to P1 and `$\chi \ge 128$` to P2; global caveat to shared
    p1_snippets = " ".join(b["snippet"] for b in split["paragraph_1_bullets"])
    p2_snippets = " ".join(b["snippet"] for b in split["paragraph_2_bullets"])
    shared_snippets = " ".join(b["snippet"] for b in split["shared_conditions_or_caveats"])
    assert "N \\mid L" in p1_snippets
    assert "\\chi \\ge 128" in p2_snippets
    assert "zero temperature" in shared_snippets

    # Strict density mode escalates unprunable overload into a hard error
    rep_strict = check_skeleton_drift(heavy_orig, heavy_skel, profile="prl_main", strict_density=True)
    assert rep_strict.passed is False
    assert any(e.startswith("skeleton_overload:") for e in rep_strict.hard_errors)

    # 4. Overloaded `[ROLE] abstract` NEVER recommends splitting paragraph
    abs_skel = heavy_skel.replace("[ROLE] result", "[ROLE] abstract")
    da_abs = assess_skeleton_density(abs_skel, profile="prl_main")
    assert da_abs["overloaded"] is True
    assert da_abs["split_allowed"] is False
    assert da_abs["recommended_action"] == "prune_cut_candidates"
    assert da_abs["suggested_split"] is None

    # 5. `sm_appendix` tolerates a 7-bullet skeleton that `prl_main` flags
    seven_bullet_skel = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        "- Start from lattice model $H$ on ring.\n"
        "- Rewrite terms in momentum basis.\n"
        "- Group commuting local blocks.\n"
        "- Apply canonical unitary rotation.\n"
        "- Isolate boundary zero-mode subspace.\n"
        "- Verify spectral gap remains open.\n"
        "- Collect finite-size scaling bounds.\n"
    )
    da_prl = assess_skeleton_density(seven_bullet_skel, profile="prl_main")
    da_sm = assess_skeleton_density(seven_bullet_skel, profile="sm_appendix")
    assert da_prl["overloaded"] is True
    assert da_sm["overloaded"] is False
    assert da_sm["recommended_action"] == "keep"

    # 6. Pre-masked Case B resolves `entity_mapping` from original LaTeX
    orig_m = mask_text(clean_orig, mask_numbers=True, preserve_comments=False)
    masked_skel = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        f"- Study one-dimensional spin model <MATH_1> on periodic ring of <MATH_2> sites.\n"
        f"- Bulk excitation gap <MATH_3> remains finite in gapped phase.\n"
    )
    assert orig_m.total_placeholders >= 3
    rep_case_b = check_skeleton_drift(clean_orig, masked_skel, profile="prl_main")
    assert rep_case_b.passed is True
    assert rep_case_b.density_assessment["metrics"]["distinct_active_symbols"] >= 2

    # 7. JSON round-trip preserves `density_assessment`
    payload = json.loads(json.dumps(rep_advisory.to_dict()))
    assert payload["density_assessment"]["recommended_action"] == "split_paragraph"
    assert payload["density_assessment"]["suggested_split"] == split


def test_audit_draft_density_comparison_regression_and_prl_tightening_zero_fp() -> None:
    # 1. Merged mega-sentence (>40w, +8w jump) -> medium DENSITY_REGRESSION,
    #    NOT in HIGH_RISK_ALERT_CODES, fidelity_passed=True, strict_alerts=True still passes!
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
    rep_reg = audit_draft(orig_split, cand_merged, strict_alerts=True, profile="prl_main")
    assert "DENSITY_REGRESSION" not in HIGH_RISK_ALERT_CODES
    assert rep_reg.density_comparison["verdict"] == "regressed"
    assert rep_reg.density_comparison["delta"]["max_sentence_words"] >= 8
    dens_alerts = [a for a in rep_reg.drift_alerts if a.code == "DENSITY_REGRESSION"]
    assert len(dens_alerts) == 1
    assert dens_alerts[0].severity == "medium"
    assert rep_reg.hard_passed is True
    assert rep_reg.fidelity_passed is True
    assert rep_reg.high_alert_count == 0

    # 2. Splitting an overly long sentence -> verdict="improved", zero DENSITY_REGRESSION
    rep_imp = audit_draft(cand_merged, orig_split, profile="prl_main")
    assert rep_imp.density_comparison["verdict"] == "improved"
    assert not any(a.code == "DENSITY_REGRESSION" for a in rep_imp.drift_alerts)

    # 3. Cramming 2 short prose parentheticals into one sentence -> DENSITY_REGRESSION
    orig_clean = (
        "The lattice Hamiltonian $H$ exhibits a gapped ground state on even rings "
        "and preserves translation symmetry across all lattice sites."
    )
    cand_parens = (
        "The lattice Hamiltonian $H$ (on even rings) exhibits a gapped ground state "
        "and preserves translation symmetry (across all sites)."
    )
    comp_p, alert_p = compute_audit_density_comparison(orig_clean, cand_parens, profile="prl_main")
    assert comp_p["verdict"] == "regressed"
    assert alert_p is not None and alert_p.code == "DENSITY_REGRESSION"

    # 4. PRL prose tightening conserving the exact same 4 math symbols -> ZERO false positive!
    orig_wordy = (
        "In this section we examine in detail the low-energy properties of the lattice "
        "Hamiltonian $H$ with exchange coupling $J$ on a periodic ring. "
        "Careful finite-size scaling of the numerical spectrum clearly demonstrates that "
        "the bulk spectral gap $\\Delta$ remains strictly positive across the entire parameter "
        "window under consideration. "
        "Moreover, direct evaluation of the two-point spin correlation function shows that "
        "the bulk correlation length $\\xi$ stays uniformly bounded as the system size grows "
        "toward the thermodynamic limit in every sector."
    )
    cand_tight = (
        "We analyze the low-energy spectrum of the lattice Hamiltonian $H$ with coupling $J$. "
        "Finite-size scaling shows that the bulk gap $\\Delta$ stays strictly positive across "
        "the parameter window, while the correlation length $\\xi$ remains bounded in the "
        "thermodynamic limit."
    )
    rep_tight = audit_draft(orig_wordy, cand_tight, profile="prl_main")
    assert rep_tight.density_comparison["delta"]["concept_load"] == 0
    assert rep_tight.density_comparison["verdict"] != "regressed"
    assert not any(a.code == "DENSITY_REGRESSION" for a in rep_tight.drift_alerts)

    # 5. Pure-English Track 3 clause cramming -> DENSITY_REGRESSION via prose_cognitive_load
    orig_plain = (
        "Disorder suppresses ballistic transport in clean wires. "
        "Weak interactions enhance backscattering when umklapp processes activate. "
        "Contact resistance also affects the measured conductance."
    )
    cand_crammed = (
        "Although disorder suppresses ballistic transport, whereas weak interactions enhance "
        "backscattering because momentum relaxation accelerates whenever umklapp scattering "
        "activates, the interplay of boundary contact resistance and thermalization complicates "
        "the extraction of intrinsic conductivities; moreover, finite-temperature dephasing "
        "obscures the scaling behavior."
    )
    comp_t3, alert_t3 = compute_audit_density_comparison(orig_plain, cand_crammed, profile="prl_main")
    assert comp_t3["delta"]["prose_cognitive_load"] >= 2.0
    assert comp_t3["verdict"] == "regressed"
    assert alert_t3 is not None and alert_t3.code == "DENSITY_REGRESSION"

    # 6. Empty candidate -> empty density_comparison
    rep_empty = audit_draft(orig_clean, "")
    assert rep_empty.density_comparison == {}

    # 7. JSON serialization preserves `density_comparison`
    payload = json.loads(json.dumps(rep_reg.to_dict()))
    assert payload["density_comparison"]["verdict"] == "regressed"
    assert "prose_cognitive_load" in payload["density_comparison"]["candidate"]


def test_p04_quantifier_each_and_dynamic_closed_non_prefix_zero_fp() -> None:
    # 1. `every` <-> `each` and `for all` <-> `for each` -> ZERO QUANTIFIER_SHIFT
    rep_every_each = audit_draft(
        "Every local term in $H$ preserves the symmetry.",
        "Each local term in $H$ preserves the symmetry.",
        strict_alerts=True,
    )
    assert not any(a.code == "QUANTIFIER_SHIFT" for a in rep_every_each.drift_alerts)
    assert rep_every_each.hard_passed is True
    assert rep_every_each.fidelity_passed is True

    rep_all_each = audit_draft(
        "For all sites $j$, the coupling $J_j$ is real.",
        "For each site $j$, the coupling $J_j$ is real.",
        strict_alerts=True,
    )
    assert not any(a.code == "QUANTIFIER_SHIFT" for a in rep_all_each.drift_alerts)
    assert rep_all_each.fidelity_passed is True

    # 2. Reciprocal `"each other"` is NOT a universal quantifier
    rep_recip = audit_draft(
        "The boundary modes interact with each other.",
        "The boundary modes mutually interact.",
        strict_alerts=True,
    )
    assert not any(a.code == "QUANTIFIER_SHIFT" for a in rep_recip.drift_alerts)

    # 3. Dynamic closed-up `non<stem>` <-> `non-<stem>` -> ZERO NEGATION_SHIFT (both directions)
    rep_non_a = audit_draft(
        "The circuit prepares a non-stabilizer resource state with non-Clifford gates.",
        "The circuit prepares a nonstabilizer resource state with nonClifford gates.",
        strict_alerts=True,
    )
    assert not any(a.code == "NEGATION_SHIFT" for a in rep_non_a.drift_alerts)
    assert rep_non_a.fidelity_passed is True

    rep_non_b = audit_draft(
        "The circuit prepares a nonstabilizer resource state with nonClifford gates.",
        "The circuit prepares a non-stabilizer resource state with non-Clifford gates.",
        strict_alerts=True,
    )
    assert not any(a.code == "NEGATION_SHIFT" for a in rep_non_b.drift_alerts)
    assert rep_non_b.fidelity_passed is True

    # 4. Genuine polarity flip (`non-stabilizer` -> `stabilizer`) STILL triggers HIGH NEGATION_SHIFT
    rep_flip = audit_draft(
        "The circuit prepares a non-stabilizer resource state.",
        "The circuit prepares a stabilizer resource state.",
        strict_alerts=True,
    )
    neg_alerts = [a for a in rep_flip.drift_alerts if a.code == "NEGATION_SHIFT"]
    assert len(neg_alerts) == 1
    assert neg_alerts[0].severity == "high"
    assert rep_flip.hard_passed is False
    assert rep_flip.fidelity_passed is False


@pytest.mark.asyncio
async def test_p03_extref_hard_conservation_in_mask_validate_audit_and_tier2() -> None:
    from asr.backend import MockBackend
    from asr.config import load_config
    from asr.pipeline import draft_paragraph

    orig = r"The bulk obstruction follows directly from SM Sec.~\extref{sm:thm1}~\cite{SM}."
    cand_dropped = r"The bulk obstruction follows directly from SM Sec.~SM~\cite{SM}."
    cand_preserved = r"Directly from SM Sec.~\extref{sm:thm1}~\cite{SM}, the bulk obstruction follows."

    # 1. Masking generates `<REF_1>` for `\extref{sm:thm1}`
    m_orig = mask_text(orig)
    assert "<REF_1>" in m_orig.masked
    assert m_orig.mapping["<REF_1>"] == r"\extref{sm:thm1}"
    assert m_orig.counts["REF"] == 1

    # 2. Validator hard-fails when `<REF_1>` is replaced by bare text `SM`, and rejects invented raw `\extref`
    cand_dropped_masked = m_orig.masked.replace("<REF_1>", "SM")
    vrep_drop = validate_candidate(m_orig.masked, cand_dropped_masked)
    assert vrep_drop.passed is False
    assert any("missing_placeholders:<REF_1>" in e for e in vrep_drop.hard_errors)

    vrep_inv = validate_candidate(
        m_orig.masked,
        m_orig.masked + r" and \extref{sm:invented}",
    )
    assert vrep_inv.passed is False
    assert any(e.startswith("invented_raw_latex:") for e in vrep_inv.hard_errors)

    # 3. Audit hard-fails with `entity_summary["refs"]["original_count"] == 1` and `missing == 1`
    rep_drop = audit_draft(orig, cand_dropped)
    assert rep_drop.hard_passed is False
    assert rep_drop.fidelity_passed is False
    assert rep_drop.entity_summary["refs"]["original_count"] == 1
    assert rep_drop.entity_summary["refs"]["candidate_count"] == 0
    assert rep_drop.entity_summary["refs"]["missing"] == 1
    assert "missing_refs:sm:thm1" in rep_drop.hard_errors

    # Preserved `\extref{sm:thm1}` passes cleanly
    rep_ok = audit_draft(orig, cand_preserved, strict_alerts=True)
    assert rep_ok.hard_passed is True
    assert rep_ok.fidelity_passed is True
    assert rep_ok.entity_summary["refs"]["original_count"] == 1
    assert rep_ok.entity_summary["refs"]["missing"] == 0

    # 4. Pipeline demotes dropped `\extref` candidate to Tier-2 while clean candidate wins Tier-0
    cfg = load_config()
    skel = (
        "[ROLE] result\n"
        "[POINTS]\n"
        r"- [rigor: derivation] The bulk obstruction follows directly from SM Sec.~\extref{sm:thm1}~\cite{SM}."
        "\n"
    )
    cand_bad_masked = "The bulk obstruction follows directly from SM Sec.~SM~<CITE_1>."
    cand_good_masked = "The bulk obstruction follows directly from SM Sec.~<REF_1>~<CITE_1>."
    resp = await draft_paragraph(
        skel,
        "prl",
        cfg,
        backend=MockBackend([cand_bad_masked, cand_good_masked]),
        n=2,
        original=orig,
        auto_redraft=False,
    )
    assert resp.tier0_count == 1
    assert [c.fidelity_tier for c in resp.candidates] == [0, 2]
    assert resp.candidates[0].unmasked_text == orig
    assert resp.candidates[1].needs_redraft is True
    assert any("missing_placeholders:<REF_1>" in r for r in resp.candidates[1].repair_needed)


def test_p21_negation_shift_non_stem_vs_not_stem_equivalence_and_true_polarity_flips() -> None:
    # 1. Equivalent single-negation pairs (`non-<stem>` / `non<stem>` <-> `not <stem>`) -> ZERO NEGATION_SHIFT
    equiv_pairs = [
        (
            "The duality operator remains non-invertible.",
            "The duality operator is not invertible.",
        ),
        (
            "A non-invertible duality remains non-invertible under coarse-graining.",
            "A non-invertible duality is not invertible under coarse-graining.",
        ),
        (
            "The effective interactions are non-local across the chain.",
            "The effective interactions are not local across the chain.",
        ),
        (
            "The boundary anomaly remains non-trivial at criticality.",
            "The boundary anomaly remains not trivial at criticality.",
        ),
        (
            "The mapping is noninvertible on finite rings.",
            "The mapping is not invertible on finite rings.",
        ),
        (
            "The resource state is nonstabilizer in this basis.",
            "The resource state is not stabilizer in this basis.",
        ),
        (
            "The duality operator is not invertible and the coupling is not local.",
            "The duality operator is non-invertible and the coupling is non-local.",
        ),
    ]
    for orig, cand in equiv_pairs:
        rep = audit_draft(orig, cand, strict_alerts=True)
        assert not any(
            a.code == "NEGATION_SHIFT" for a in rep.drift_alerts
        ), f"Unexpected NEGATION_SHIFT for {orig!r} -> {cand!r}: {rep.drift_alerts}"
        assert rep.hard_passed is True
        assert rep.fidelity_passed is True

    # 2. Genuine polarity flips and double-negation collapses MUST still fire HIGH NEGATION_SHIFT
    flip_pairs = [
        ("The duality operator is non-invertible.", "The duality operator is invertible."),
        ("The duality operator is not invertible.", "The duality operator is invertible."),
        ("The duality operator is not non-invertible.", "The duality operator is non-invertible."),
        ("The duality operator is not non-invertible.", "The duality operator is not invertible."),
        ("The duality operator is non-invertible.", "The duality operator is not local."),
        (
            "The non-invertible duality maps $A$ to an invertible operator $B$.",
            "The non-invertible duality maps $A$ to an operator $B$ that is not invertible.",
        ),
    ]
    for orig, cand in flip_pairs:
        rep = audit_draft(orig, cand, strict_alerts=True)
        assert any(
            a.code == "NEGATION_SHIFT" and a.severity == "high" for a in rep.drift_alerts
        ), f"Expected HIGH NEGATION_SHIFT for {orig!r} -> {cand!r}"
        assert rep.hard_passed is False
        assert rep.fidelity_passed is False


def test_p22_inert_prev_tokens_separated_from_sign_shift_with_dedicated_audit_error() -> None:
    orig = r"We establish the spectral bound $E > 0$ following Ref.~\cite{wen1990}."
    cand_leaked = (
        r"We establish the spectral bound $E > 0$ following Ref.~\cite{wen1990}. "
        "Earlier we analyzed <EXPR> in <CITE>."
    )
    rep = audit_draft(orig, cand_leaked, strict_alerts=True)

    # Must NOT misclassify `<EXPR>` / `<CITE>` angle brackets as `SIGN_OR_BOUND_SHIFT`
    assert not any(a.code == "SIGN_OR_BOUND_SHIFT" for a in rep.drift_alerts)

    # Must report dedicated `INERT_PREV_TOKEN_LEAK` alert and hard error while preserving exact HIGH_RISK_ALERT_CODES
    leak_alerts = [a for a in rep.drift_alerts if a.code == "INERT_PREV_TOKEN_LEAK"]
    assert len(leak_alerts) == 1
    assert leak_alerts[0].severity == "medium"
    assert leak_alerts[0].candidate_matches == ["<EXPR>", "<CITE>"]
    assert "inert_prev_token_leak:<EXPR>,<CITE>" in rep.hard_errors
    assert rep.hard_passed is False
    assert rep.fidelity_passed is False
    assert "INERT_PREV_TOKEN_LEAK" not in HIGH_RISK_ALERT_CODES

    # Real bound flip (`$E > 0$` -> `$E < 0$`) alongside leaked `<EXPR>` MUST still trigger BOTH!
    cand_both = (
        r"We establish the spectral bound $E < 0$ following Ref.~\cite{wen1990}. "
        "Earlier we analyzed <EXPR>."
    )
    rep_both = audit_draft(orig, cand_both)
    codes_both = {a.code for a in rep_both.drift_alerts}
    assert "SIGN_OR_BOUND_SHIFT" in codes_both
    assert "INERT_PREV_TOKEN_LEAK" in codes_both
    assert rep_both.hard_passed is False


def test_weak_vs_strong_negation_modality_shift_and_zero_fp_paraphrases() -> None:
    # 1. Weak -> strong and strong -> weak negation modality shifts MUST trigger HIGH NEGATION_SHIFT
    shift_pairs = [
        (
            "Away from fixed points, the boundary phase $\\theta$ need not cancel.",
            "Away from fixed points, the boundary phase $\\theta$ no longer cancels.",
        ),
        (
            "Away from fixed points, the boundary phase $\\theta$ need not cancel.",
            "Away from fixed points, the boundary phase $\\theta$ does not cancel.",
        ),
        (
            "The twisted operators $U$ and $V$ may fail to commute on the finite ring.",
            "The twisted operators $U$ and $V$ do not commute on the finite ring.",
        ),
        (
            "The twisted operators $U$ and $V$ may fail to commute on the finite ring.",
            "The twisted operators $U$ and $V$ fail to commute on the finite ring.",
        ),
        (
            "Under open boundary conditions, the identity need not hold.",
            "Under open boundary conditions, the identity no longer holds.",
        ),
        (
            "The overlap matrix element $M_{ab}$ need not vanish in the broken phase.",
            "The overlap matrix element $M_{ab}$ does not vanish in the broken phase.",
        ),
        (
            "The overlap matrix element $M_{ab}$ need not vanish in the broken phase.",
            "The overlap matrix element $M_{ab}$ is nonzero in the broken phase.",
        ),
        # Reverse direction (strong -> weak) must also be caught
        (
            "In the twisted sector, the boundary phase $\\theta$ no longer cancels.",
            "In the twisted sector, the boundary phase $\\theta$ need not cancel.",
        ),
        (
            "The operators $U$ and $V$ do not commute on the chain.",
            "The operators $U$ and $V$ need not commute on the chain.",
        ),
    ]
    for orig, cand in shift_pairs:
        rep = audit_draft(orig, cand, strict_alerts=True)
        assert any(
            a.code == "NEGATION_SHIFT" and a.severity == "high" for a in rep.drift_alerts
        ), f"Expected HIGH NEGATION_SHIFT for {orig!r} -> {cand!r}; got {rep.drift_alerts}"
        assert rep.fidelity_passed is False
        assert rep.hard_passed is False

    # Mandatory premises must capture weak-negation modality and surface it in missing_premises
    orig_weak = "Away from fixed points, the boundary phase $\\theta$ need not cancel."
    mp = extract_mandatory_premises(orig_weak)
    assert set(mp.keys()) == {"math_conditions", "math_qualifiers", "prose_qualifiers"}
    assert any("need not" in q.lower() for q in mp["prose_qualifiers"])
    rep_weak_drop = audit_draft(
        orig_weak,
        "Away from fixed points, the boundary phase $\\theta$ no longer cancels.",
        strict_alerts=True,
    )
    assert any("need not" in p.lower() for p in rep_weak_drop.missing_premises)

    # 2. Equivalent weak-modality paraphrases and strong-to-strong paraphrases -> ZERO FP
    equiv_pairs = [
        (
            "Away from fixed points, the boundary phase $\\theta$ need not cancel.",
            "Away from fixed points, the boundary phase $\\theta$ does not necessarily cancel.",
        ),
        (
            "Away from fixed points, the boundary phase $\\theta$ need not cancel.",
            "Away from fixed points, the boundary phase $\\theta$ may not cancel.",
        ),
        (
            "Away from fixed points, the boundary phase $\\theta$ need not cancel.",
            "Away from fixed points, the boundary phase $\\theta$ does not always cancel.",
        ),
        (
            "Away from fixed points, the boundary phase $\\theta$ need not cancel.",
            "Away from fixed points, the boundary phase $\\theta$ does not need to cancel.",
        ),
        (
            "Away from fixed points, the boundary phase $\\theta$ need not cancel.",
            "Away from fixed points, the boundary phase $\\theta$ may fail to cancel.",
        ),
        (
            "The overlap matrix element $M_{ab}$ need not vanish in the broken phase.",
            "The overlap matrix element $M_{ab}$ does not necessarily vanish in the broken phase.",
        ),
        (
            "The overlap matrix element $M_{ab}$ need not vanish in the broken phase.",
            "The overlap matrix element $M_{ab}$ may fail to vanish in the broken phase.",
        ),
        (
            "In the twisted sector, the boundary phase $\\theta$ no longer cancels.",
            "In the twisted sector, the boundary phase $\\theta$ does not cancel.",
        ),
        (
            "The boundary phase $\\theta$ cancels at the symmetric point.",
            "The boundary phase $\\theta$ undergoes cancellation at the symmetric point.",
        ),
    ]
    for orig, cand in equiv_pairs:
        rep = audit_draft(orig, cand, strict_alerts=True)
        high_codes = [a.code for a in rep.drift_alerts if a.severity == "high"]
        assert not high_codes, f"Unexpected high alerts {high_codes} for {orig!r} -> {cand!r}"
        assert rep.fidelity_passed is True
        assert rep.hard_passed is True
        assert rep.missing_premises == []


def test_dense_operator_algebra_proof_stress_faithful_rewrite_vs_semantic_drifts() -> None:
    """Stress-test a ~260-word generic synthetic C*-algebraic / GNS / MPS proof paragraph."""
    dense_orig = (
        r"Consider a unital quasi-local algebra $\mathcal{A}$ equipped with a faithful normal state $\omega$ "
        r"whose GNS representation $\pi_\omega$ is irreducible and has trivial center on the Hilbert space $\mathcal{H}$. "
        r"Because the local transfer channel $\mathcal{E}$ is primitive and possesses a simple dominant eigenvalue $\lambda_0 = 1$, "
        r"the injective MPS tensor $A$ has full-rank boundary environment $\rho_L$ and an invertible gauge map $X$. "
        r"Moreover, the symmetry action $\alpha_g$ is implemented by a bounded unitary $U_g$ that commutes with the bulk Hamiltonian $H$, "
        r"while the finite-rank boundary projection $P_\partial$ anticommutes with the parity operator $\Pi$ and annihilates the defect vector $\ket{v}$. "
        r"By construction, the representation $\pi_\omega$ is quasi-equivalent to the reference representation $\pi_0$, "
        r"and the local state homomorphism $\phi$ factors through the quotient algebra $\mathcal{A}/\mathcal{I}$ and extends uniquely to a normal state on $\mathcal{B}$. "
        r"The cocycle identity forces the projective phase $\eta$ into a discrete class and fixes the winding index $k$, "
        r"which excludes a trivial symmetric gapped phase and forbids any gapless edge mode under the bulk constraint. "
        r"In turn, this algebraic obstruction guarantees an exact twofold degeneracy and implies that the dressed operators $W_j$ span the invariant subspace $\mathcal{V}$. "
        r"As the block size $L$ grows, the truncated correlator $C_L$ converges to the thermodynamic value $C_\infty$, "
        r"every local observable $O$ supported in the bulk satisfies the Lieb--Robinson bound while $U_g$ preserves the ground-state manifold, "
        r"and away from fixed points the edge phase $\varphi$ need not cancel."
    )

    # 1. Faithful rewrite with legal inflections, voice/nominalization shifts, and equivalent weak modality -> 0 HIGH alerts!
    dense_faithful = (
        r"On a unital quasi-local algebra $\mathcal{A}$, let $\omega$ be a faithful normal state "
        r"whose GNS representation $\pi_\omega$ exhibits irreducibility and a center that is trivial on $\mathcal{H}$. "
        r"Since the local transfer channel $\mathcal{E}$ is primitive with a dominant eigenvalue $\lambda_0 = 1$ that is simple, "
        r"injectivity of the MPS tensor $A$ yields a full-rank boundary environment $\rho_L$ and an invertible gauge map $X$. "
        r"Furthermore, a bounded unitary $U_g$ implementing the symmetry action $\alpha_g$ commutes with the bulk Hamiltonian $H$, "
        r"whereas the finite-rank boundary projection $P_\partial$ anticommutes with $\Pi$ and annihilates the defect vector $\ket{v}$. "
        r"By construction, quasi-equivalence holds between $\pi_\omega$ and $\pi_0$, "
        r"with the local state homomorphism $\phi$ factoring through the quotient algebra $\mathcal{A}/\mathcal{I}$ and admitting a unique extension to a normal state on $\mathcal{B}$. "
        r"The projective phase $\eta$ is forced into a discrete class by the cocycle identity, with the winding index $k$ fixed by that relation; "
        r"consequently, a trivial symmetric gapped phase is excluded and any gapless edge mode is forbidden under the bulk constraint. "
        r"This algebraic obstruction guarantees an exact twofold degeneracy and implies that the invariant subspace $\mathcal{V}$ is spanned by the dressed operators $W_j$. "
        r"With increasing block size $L$, the truncated correlator $C_L$ exhibits convergence to the thermodynamic value $C_\infty$, "
        r"every local observable $O$ supported in the bulk obeys the Lieb--Robinson bound while the ground-state manifold is preserved by $U_g$, "
        r"and away from fixed points the edge phase $\varphi$ does not necessarily cancel."
    )

    rep_ok = audit_draft(dense_orig, dense_faithful, strict_alerts=True)
    high_ok = [a for a in rep_ok.drift_alerts if a.severity == "high"]
    assert not high_ok, f"Unexpected high drift alerts on faithful dense proof rewrite: {high_ok}"
    assert rep_ok.fidelity_passed is True
    assert rep_ok.hard_passed is True
    assert rep_ok.missing_premises == []

    # 2. Individual real semantic downgrades/swaps on the SAME dense 260-word proof MUST all be caught!
    verb_drifts = [
        ("need not cancel", "no longer cancels", "NEGATION_SHIFT"),
        ("factors through", "depends on", "CONCEPT_SUBSTITUTION"),
        ("extends uniquely to", "maps to", "CONCEPT_SUBSTITUTION"),
        ("is quasi-equivalent to", "is unitarily equivalent to", "CONCEPT_SUBSTITUTION"),
        ("forces the projective phase", "favors the projective phase", "CONCEPT_SUBSTITUTION"),
        ("fixes the winding index", "influences the winding index", "CONCEPT_SUBSTITUTION"),
        ("excludes a trivial", "suppresses a trivial", "CONCEPT_SUBSTITUTION"),
        ("forbids any gapless", "reduces any gapless", "CONCEPT_SUBSTITUTION"),
        ("guarantees an exact", "suggests an exact", "CONCEPT_SUBSTITUTION"),
        ("implies that the dressed", "supports that the dressed", "CONCEPT_SUBSTITUTION"),
        ("span the invariant subspace", "lie in the invariant subspace", "CONCEPT_SUBSTITUTION"),
        ("converges to the thermodynamic", "approaches the thermodynamic", "CONCEPT_SUBSTITUTION"),
        ("commutes with the bulk Hamiltonian", "preserves the bulk Hamiltonian", "CONCEPT_SUBSTITUTION"),
    ]
    for old_frag, bad_frag, expected_code in verb_drifts:
        assert old_frag in dense_orig, f"Test setup bug: {old_frag!r} not in dense_orig"
        drifted = dense_orig.replace(old_frag, bad_frag, 1)
        rep_bad = audit_draft(dense_orig, drifted, strict_alerts=True)
        high_codes = {a.code for a in rep_bad.drift_alerts if a.severity == "high"}
        assert expected_code in high_codes, (
            f"Expected {expected_code} for {old_frag!r} -> {bad_frag!r}; got {rep_bad.drift_alerts}"
        )
        assert rep_bad.fidelity_passed is False
        assert rep_bad.hard_passed is False

    # 3. Dropping individual high-precision algebraic qualifiers on the dense proof MUST trigger HIGH DROPPED_CONDITION!
    dropped_qualifiers = [
        ("unital quasi-local", "quasi-local"),
        ("faithful normal", "normal"),
        ("is irreducible", "is nontrivial"),
        ("has trivial center", "has small center"),
        ("is primitive", "is positive"),
        ("simple dominant eigenvalue", "leading dominant eigenvalue"),
        ("injective MPS tensor", "uniform MPS tensor"),
        ("full-rank boundary", "positive boundary"),
        ("invertible gauge map", "smooth gauge map"),
        ("bounded unitary", "local unitary"),
        ("finite-rank boundary", "local boundary"),
    ]
    for old_frag, bad_frag in dropped_qualifiers:
        assert old_frag in dense_orig
        drifted = dense_orig.replace(old_frag, bad_frag, 1)
        rep_q = audit_draft(dense_orig, drifted, strict_alerts=True)
        high_codes = {a.code for a in rep_q.drift_alerts if a.severity == "high"}
        assert "DROPPED_CONDITION" in high_codes, (
            f"Expected DROPPED_CONDITION when dropping {old_frag!r} -> {bad_frag!r}; got {rep_q.drift_alerts}"
        )
        assert rep_q.fidelity_passed is False

    # 4. Edge-case zero-FP controls: `simple example` (non-algebraic), `not invertible` <-> `non-invertible`, `fixed points`, `not bounded` -> `unbounded` (no DROPPED_CONDITION)
    edge_ok_pairs = [
        (
            "We illustrate the construction with a simple example on $L$ sites.",
            "We illustrate the construction with a concrete example on $L$ sites.",
        ),
        (
            "The boundary map $X$ is not invertible on the infinite chain.",
            "The boundary map $X$ is non-invertible on the infinite chain.",
        ),
        (
            "Away from fixed points, the curvature $K$ varies smoothly and influences the phase.",
            "Away from stationary points, the curvature $K$ varies smoothly and influences the phase.",
        ),
    ]
    for orig, cand in edge_ok_pairs:
        rep_e = audit_draft(orig, cand, strict_alerts=True)
        high_codes = [a.code for a in rep_e.drift_alerts if a.severity == "high"]
        assert not high_codes, f"Unexpected high alerts {high_codes} for {orig!r} -> {cand!r}"

    rep_unbounded = audit_draft(
        "The perturbation $V$ is not bounded on the infinite chain.",
        "The perturbation $V$ is unbounded on the infinite chain.",
    )
    assert not any(a.code == "DROPPED_CONDITION" for a in rep_unbounded.drift_alerts)


def test_citation_and_ref_claim_binding_swaps_slides_and_faithful_reordering() -> None:
    # 1. Cross-sentence pinpoint citation swap (same BibTeX key, different theorem/proposition pinpoints!)
    orig_multi = (
        r"The pure translation-invariant state $\omega$ admits an irreducible GNS representation $\pi_\omega$ "
        r"with trivial center~\cite[Thms.~1.5--1.6]{bratteli1987}. "
        r"By injectivity of the transfer operator $\mathcal{E}$ in Eq.~\eqref{eq:transfer}, "
        r"the boundary correlation length $\xi$ remains finite~\cite[Prop.~1.18]{bratteli1987}. "
        r"Furthermore, the local splitting property yields the area law~\eqref{eq:area} for the entanglement entropy $S_A$~\cite[Thm.~2.3]{fannes1992}."
    )

    cand_cross_swap = (
        r"The pure translation-invariant state $\omega$ admits an irreducible GNS representation $\pi_\omega$ "
        r"with trivial center~\cite[Prop.~1.18]{bratteli1987}. "
        r"By injectivity of the transfer operator $\mathcal{E}$ in Eq.~\eqref{eq:transfer}, "
        r"the boundary correlation length $\xi$ remains finite~\cite[Thms.~1.5--1.6]{bratteli1987}. "
        r"Furthermore, the local splitting property yields the area law~\eqref{eq:area} for the entanglement entropy $S_A$~\cite[Thm.~2.3]{fannes1992}."
    )
    rep_xswap = audit_draft(orig_multi, cand_cross_swap, strict_alerts=True)
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in rep_xswap.drift_alerts)
    assert rep_xswap.fidelity_passed is False
    assert rep_xswap.hard_passed is False

    # 2. Cross-sentence \eqref swap
    cand_ref_swap = (
        r"The pure translation-invariant state $\omega$ admits an irreducible GNS representation $\pi_\omega$ "
        r"with trivial center~\cite[Thms.~1.5--1.6]{bratteli1987}. "
        r"By injectivity of the transfer operator $\mathcal{E}$ in Eq.~\eqref{eq:area}, "
        r"the boundary correlation length $\xi$ remains finite~\cite[Prop.~1.18]{bratteli1987}. "
        r"Furthermore, the local splitting property yields the area law~\eqref{eq:transfer} for the entanglement entropy $S_A$~\cite[Thm.~2.3]{fannes1992}."
    )
    rep_rswap = audit_draft(orig_multi, cand_ref_swap, strict_alerts=True)
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in rep_rswap.drift_alerts)
    assert rep_rswap.fidelity_passed is False

    # 3. Single citation sliding onto another sentence's claim
    cand_slide = (
        r"The pure translation-invariant state $\omega$ admits an irreducible GNS representation $\pi_\omega$ "
        r"with trivial center. "
        r"By injectivity of the transfer operator $\mathcal{E}$ in Eq.~\eqref{eq:transfer}, "
        r"the boundary correlation length $\xi$ remains finite~\cite[Thms.~1.5--1.6]{bratteli1987}~\cite[Prop.~1.18]{bratteli1987}. "
        r"Furthermore, the local splitting property yields the area law~\eqref{eq:area} for the entanglement entropy $S_A$~\cite[Thm.~2.3]{fannes1992}."
    )
    rep_slide = audit_draft(orig_multi, cand_slide, strict_alerts=True)
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in rep_slide.drift_alerts)
    assert rep_slide.fidelity_passed is False

    # 4. Intra-sentence two-citation swap (both `, and` and comma-separated clause pair)
    orig_intra_and = (
        r"The GNS representation $\pi_\omega$ is irreducible~\cite[Thm.~1.5]{bratteli1987}, "
        r"and the transfer operator $\mathcal{E}$ is primitive~\cite[Prop.~1.18]{fannes1992}."
    )
    cand_intra_and_swap = (
        r"The GNS representation $\pi_\omega$ is irreducible~\cite[Prop.~1.18]{fannes1992}, "
        r"and the transfer operator $\mathcal{E}$ is primitive~\cite[Thm.~1.5]{bratteli1987}."
    )
    rep_intra_and = audit_draft(orig_intra_and, cand_intra_and_swap, strict_alerts=True)
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in rep_intra_and.drift_alerts)
    assert rep_intra_and.fidelity_passed is False

    orig_intra_comma = (
        r"From the injectivity of the tensor $A$~\cite[Thm.~1.5]{bratteli1987}, "
        r"the transfer operator $\mathcal{E}$ is primitive~\cite[Prop.~1.18]{fannes1992}."
    )
    cand_intra_comma_swap = (
        r"From the injectivity of the tensor $A$~\cite[Prop.~1.18]{fannes1992}, "
        r"the transfer operator $\mathcal{E}$ is primitive~\cite[Thm.~1.5]{bratteli1987}."
    )
    rep_intra_comma = audit_draft(orig_intra_comma, cand_intra_comma_swap, strict_alerts=True)
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in rep_intra_comma.drift_alerts)

    # 5. Intra-sentence single citation sliding from clause A onto clause B
    orig_intra_slide = (
        r"The GNS representation $\pi_\omega$ is irreducible~\cite[Thm.~1.5]{bratteli1987}, "
        r"and the transfer operator $\mathcal{E}$ has spectral gap $\Delta > 0$."
    )
    cand_intra_slide = (
        r"The GNS representation $\pi_\omega$ is irreducible, "
        r"and the transfer operator $\mathcal{E}$ has spectral gap $\Delta > 0$~\cite[Thm.~1.5]{bratteli1987}."
    )
    rep_islide = audit_draft(orig_intra_slide, cand_intra_slide, strict_alerts=True)
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in rep_islide.drift_alerts)

    # 6. Skeleton-to-prose (`evaluate_candidate_drift`) and Original-to-skeleton (`check_skeleton_drift`) catch swaps too!
    skel_ok = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The GNS representation $\pi_\omega$ is irreducible~\cite[Thm.~1.5]{bratteli1987}." "\n"
        r"- [rigor: proof] The transfer operator $\mathcal{E}$ is primitive~\cite[Prop.~1.18]{fannes1992}." "\n"
    )
    skel_swapped = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The GNS representation $\pi_\omega$ is irreducible~\cite[Prop.~1.18]{fannes1992}." "\n"
        r"- [rigor: proof] The transfer operator $\mathcal{E}$ is primitive~\cite[Thm.~1.5]{bratteli1987}." "\n"
    )
    eval_alerts = evaluate_candidate_drift(skel_ok, cand_intra_and_swap)
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in eval_alerts)
    skel_rep = check_skeleton_drift(orig_intra_and, skel_swapped)
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in skel_rep.drift_alerts)

    # 7. Faithful controls: reordering clauses/sentences WITH their own citations + lead-in attribution -> 0 FP!
    cand_reordered_multi = (
        r"By Ref.~\cite[Thm.~2.3]{fannes1992}, the local splitting property yields the area law~\eqref{eq:area} "
        r"for the entanglement entropy $S_A$. "
        r"Moreover, injectivity of the transfer operator $\mathcal{E}$ in Eq.~\eqref{eq:transfer} ensures that "
        r"the boundary correlation length $\xi$ remains finite~\cite[Prop.~1.18]{bratteli1987}. "
        r"Following Ref.~\cite[Thms.~1.5--1.6]{bratteli1987}, the pure translation-invariant state $\omega$ admits "
        r"an irreducible GNS representation $\pi_\omega$ with trivial center."
    )
    rep_reorder_multi = audit_draft(orig_multi, cand_reordered_multi, strict_alerts=True)
    assert not any(a.code == "ENTITY_BINDING_SHIFT" for a in rep_reorder_multi.drift_alerts)
    assert rep_reorder_multi.fidelity_passed is True
    assert rep_reorder_multi.hard_passed is True

    cand_reordered_intra = (
        r"The transfer operator $\mathcal{E}$ is primitive~\cite[Prop.~1.18]{fannes1992}, "
        r"while the GNS representation $\pi_\omega$ is irreducible~\cite[Thm.~1.5]{bratteli1987}."
    )
    rep_reorder_intra = audit_draft(orig_intra_and, cand_reordered_intra, strict_alerts=True)
    assert not any(a.code == "ENTITY_BINDING_SHIFT" for a in rep_reorder_intra.drift_alerts)
    assert rep_reorder_intra.fidelity_passed is True


def test_inspect_text_locks_previews_all_lock_layers() -> None:
    rules = ProjectRules(
        locked_terms=["quasi-equivalent", "unused project term"],
        locked_predicates=[
            {
                "term": "factors through",
                "forms": ["factorization through"],
                "forbid_substitutes": ["depends on"],
            },
            {
                "term": "commutes with",
                "forms": [],
                "forbid_substitutes": ["preserves"],
            },
        ],
        source_path="/tmp/test/.asr-rules.yaml",
    )
    text = (
        r"The [[GNS]] representation $\pi_\omega$ is quasi-equivalent to $\pi_0$~\cite[Thm.~1.5]{bratteli1987}, "
        r"factors through $\mathcal{A}/\mathcal{I}$, and the boundary phase $\theta$ need not cancel."
    )
    info = inspect_text_locks(text, rules=rules)
    assert info["explicit_locked_terms"] == ["GNS"]
    # Source-scoped: only terms/predicates actually present in `text` activate!
    assert info["project_locked_terms"] == ["quasi-equivalent"]
    assert [p["term"] for p in info["project_locked_predicates"]] == ["factors through"]
    assert any("need not" in q.lower() for q in info["mandatory_premises"]["prose_qualifiers"])
    assert any("quasi-equivalent" in q.lower() for q in info["mandatory_premises"]["prose_qualifiers"])
    assert len(info["tracked_citations_and_refs"]) == 1
    assert info["tracked_citations_and_refs"][0]["id"] == "cite:bratteli1987[thm. 1.5]"
    assert info["tracked_citations_and_refs"][0]["surface"] == r"\cite[Thm.~1.5]{bratteli1987}"
    builtin_rules = {b["rule"] for b in info["builtin_guarded_predicates"]}
    assert "factorization_weakened" in builtin_rules
    assert "quasi_equivalence_substituted" in builtin_rules
    assert "cancellation_weakened" in builtin_rules


def test_extended_weak_negation_negated_verbs_adjective_chains_and_citation_stress() -> None:
    """Regression suite for subtle modality, negated-verb, adjective-chain, and multi-cite binding corner cases."""
    # 1. Extended weak-negation phrasings -> strong negation caught; equivalent weak phrasings -> 0 FP
    ext_weak_shifts = [
        (r"The phase $\theta$ does not generally cancel.", r"The phase $\theta$ no longer cancels."),
        (r"The phase $\theta$ does not, in general, cancel.", r"The phase $\theta$ no longer cancels."),
        (r"In general, the phase $\theta$ does not cancel.", r"The phase $\theta$ no longer cancels."),
        (r"The phase $\theta$ is not required to cancel.", r"The phase $\theta$ no longer cancels."),
    ]
    for orig, cand in ext_weak_shifts:
        rep = audit_draft(orig, cand, strict_alerts=True)
        assert any(a.code == "NEGATION_SHIFT" and a.severity == "high" for a in rep.drift_alerts), (orig, rep.drift_alerts)
        assert rep.hard_passed is False

    rep_gen_ok = audit_draft(
        r"The phase $\theta$ need not cancel.",
        r"The phase $\theta$ does not generally cancel.",
        strict_alerts=True,
    )
    assert rep_gen_ok.hard_passed is True
    assert rep_gen_ok.fidelity_passed is True

    # `not bounded` <-> `unbounded` passes cleanly with zero NEGATION_SHIFT or DROPPED_CONDITION FP
    rep_unb_ok = audit_draft(
        r"The perturbation $V$ is not bounded on the infinite chain.",
        r"The perturbation $V$ is unbounded on the infinite chain.",
        strict_alerts=True,
    )
    assert rep_unb_ok.hard_passed is True
    assert rep_unb_ok.fidelity_passed is True

    # `does not necessarily` alongside `sufficient` must NOT false-trigger `sufficiency_to_necessity`
    rep_suf = audit_draft(
        r"Condition $A$ is sufficient, and the phase $\theta$ need not cancel.",
        r"Condition $A$ suffices, and the phase $\theta$ does not necessarily cancel.",
        strict_alerts=True,
    )
    assert not any(a.code == "CONCEPT_SUBSTITUTION" for a in rep_suf.drift_alerts)

    # 2. Plural `fix`, negated/weak-negated precision verbs, transitive-object verbs, and reverse unitary equivalence
    verb_cases = [
        (r"The boundary conditions fix the phase $\theta$.", r"The boundary conditions influence the phase $\theta$.", "CONCEPT_SUBSTITUTION"),
        (r"The symmetry does not forbid a gapless phase.", r"The symmetry does not suppress a gapless phase.", "CONCEPT_SUBSTITUTION"),
        (r"The map $\phi$ need not preserve the subalgebra $\mathcal{B}$.", r"The map $\phi$ need not affect the subalgebra $\mathcal{B}$.", "CONCEPT_SUBSTITUTION"),
        (r"Condition $A$ does not imply a gap $\Delta > 0$.", r"Condition $A$ does not suggest a gap $\Delta > 0$.", "CONCEPT_SUBSTITUTION"),
        (r"The anomaly does not force ground-state degeneracy.", r"The anomaly does not favor ground-state degeneracy.", "CONCEPT_SUBSTITUTION"),
        (r"The unitary $U$ commutes with $H$.", r"The unitary $U$ leaves $H$ invariant.", "CONCEPT_SUBSTITUTION"),
        (r"The homomorphism $\phi$ extends uniquely to $\mathcal{B}$.", r"The homomorphism $\phi$ maps $\mathcal{A}$ uniquely to $\mathcal{B}$.", "CONCEPT_SUBSTITUTION"),
        (r"The functional $\omega$ extends uniquely to a normal state on $\mathcal{B}$.", r"The functional $\omega$ determines a unique normal state on $\mathcal{B}$.", "DROPPED_CONDITION"),
        (r"The representations $\pi_1$ and $\pi_2$ are unitarily equivalent.", r"The representations $\pi_1$ and $\pi_2$ are quasi-equivalent.", "CONCEPT_SUBSTITUTION"),
        (r"The representations $\pi_1$ and $\pi_2$ are unitarily equivalent.", r"The representations $\pi_1$ and $\pi_2$ are isomorphic.", "CONCEPT_SUBSTITUTION"),
        (r"The construction factors $\phi$ through $\mathcal{A}/\mathcal{I}$.", r"The construction depends on $\phi$ and $\mathcal{A}/\mathcal{I}$.", "CONCEPT_SUBSTITUTION"),
    ]
    for orig, cand, expected_code in verb_cases:
        rep = audit_draft(orig, cand, strict_alerts=True)
        codes = {a.code for a in rep.drift_alerts if a.severity == "high"}
        assert expected_code in codes, (orig, cand, rep.drift_alerts)
        assert rep.hard_passed is False
        assert not any("PH" in p for p in rep.missing_premises), rep.missing_premises

    # 3. Adjective-chain `normal` and spectral-modifier `simple` drops caught
    adj_cases = [
        (
            r"The representation $\pi$ is a faithful, normal, unital representation of $\mathcal{A}$.",
            r"The representation $\pi$ is a faithful, unital representation of $\mathcal{A}$.",
        ),
        (
            r"Let $\omega$ be a normal, faithful state on $\mathcal{A}$.",
            r"Let $\omega$ be a faithful state on $\mathcal{A}$.",
        ),
        (
            r"The transfer matrix $T$ has a simple unit eigenvalue.",
            r"The transfer matrix $T$ has a unit eigenvalue.",
        ),
        (
            r"The transfer matrix $T$ has a simple peripheral eigenvalue.",
            r"The transfer matrix $T$ has a peripheral eigenvalue.",
        ),
        (
            r"The operator $T$ has a simple, dominant eigenvalue $\lambda_0$.",
            r"The operator $T$ has a dominant eigenvalue $\lambda_0$.",
        ),
    ]
    for orig, cand in adj_cases:
        rep = audit_draft(orig, cand, strict_alerts=True)
        assert any(a.code == "DROPPED_CONDITION" and a.severity == "high" for a in rep.drift_alerts), (orig, rep.drift_alerts)
        assert rep.hard_passed is False

    # 4. Advanced citation/ref binding: colon swap, infinitive-clause swap, 3-shared-symbol swap,
    # repeated same-key slide & cross-swap, pre-masked with raw numbers, and detached [CONDITIONS] citation
    cite_bad_pairs = [
        (
            r"The map $\phi$ is injective~\cite[Thm.~1.5]{k1}: the GNS representation $\pi$ is irreducible~\cite[Prop.~1.18]{k2}.",
            r"The map $\phi$ is injective~\cite[Prop.~1.18]{k2}: the GNS representation $\pi$ is irreducible~\cite[Thm.~1.5]{k1}.",
        ),
        (
            r"We apply the GNS construction~\cite[Thm.~1.5]{k1} to establish irreducibility of $\pi$~\cite[Prop.~1.18]{k2}.",
            r"We apply the GNS construction~\cite[Prop.~1.18]{k2} to establish irreducibility of $\pi$~\cite[Thm.~1.5]{k1}.",
        ),
        (
            r"For the state $\omega$, the GNS representation $\pi$ of $\mathcal{A}$ is irreducible~\cite[Thm.~1.5]{k1}, and for the state $\omega$, the GNS representation $\pi$ of $\mathcal{A}$ is faithful~\cite[Prop.~1.18]{k2}.",
            r"For the state $\omega$, the GNS representation $\pi$ of $\mathcal{A}$ is irreducible~\cite[Prop.~1.18]{k2}, and for the state $\omega$, the GNS representation $\pi$ of $\mathcal{A}$ is faithful~\cite[Thm.~1.5]{k1}.",
        ),
        (
            r"The map $\phi$ is injective~\cite{k1}. The phase $\theta$ need not cancel. The representation $\pi$ is irreducible~\cite{k1}.",
            r"The map $\phi$ is injective. The phase $\theta$ need not cancel~\cite{k1}. The representation $\pi$ is irreducible~\cite{k1}.",
        ),
        (
            r"The map $\phi$ is injective~\cite{k1}. The state $\omega$ is pure~\cite{k2}. The operator $T$ is primitive~\cite{k1}. The center $\mathcal{Z}$ is trivial~\cite{k2}.",
            r"The map $\phi$ is injective~\cite{k2}. The state $\omega$ is pure~\cite{k1}. The operator $T$ is primitive~\cite{k1}. The center $\mathcal{Z}$ is trivial~\cite{k2}.",
        ),
        (
            r"The operator <MATH_1> is faithful in 2 dimensions <CITE_1>, and <MATH_2> is primitive <CITE_2>.",
            r"The operator <MATH_1> is faithful in 2 dimensions <CITE_2>, and <MATH_2> is primitive <CITE_1>.",
        ),
    ]
    for orig, cand in cite_bad_pairs:
        rep = audit_draft(orig, cand, strict_alerts=True)
        assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in rep.drift_alerts), (orig, cand, rep.drift_alerts)
        assert rep.hard_passed is False

    # Faithful controls on repeated same-key and 3-shared-symbol reordering -> 0 FP!
    cite_ok_pairs = [
        (
            r"The map $\phi$ is injective~\cite{k1}. The phase $\theta$ need not cancel. The representation $\pi$ is irreducible~\cite{k1}.",
            r"The representation $\pi$ is irreducible~\cite{k1}. The phase $\theta$ need not cancel. The map $\phi$ is injective~\cite{k1}.",
        ),
        (
            r"For the state $\omega$, the GNS representation $\pi$ of $\mathcal{A}$ is irreducible~\cite[Thm.~1.5]{k1}, and for the state $\omega$, the GNS representation $\pi$ of $\mathcal{A}$ is faithful~\cite[Prop.~1.18]{k2}.",
            r"For the state $\omega$, the GNS representation $\pi$ of $\mathcal{A}$ is faithful~\cite[Prop.~1.18]{k2}, and for the state $\omega$, the GNS representation $\pi$ of $\mathcal{A}$ is irreducible~\cite[Thm.~1.5]{k1}.",
        ),
    ]
    for orig, cand in cite_ok_pairs:
        rep = audit_draft(orig, cand, strict_alerts=True)
        assert not any(a.code == "ENTITY_BINDING_SHIFT" for a in rep.drift_alerts), (orig, cand, rep.drift_alerts)
        assert rep.hard_passed is True
        assert rep.fidelity_passed is True

    # Detached citation floated into [CONDITIONS] caught by check_skeleton_drift(..., strict_alerts=True)
    skel_detached = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The transfer matrix $T$ is primitive." "\n"
        r"- [rigor: proof] Its peripheral spectrum is simple~\cite[Prop.~1.18]{k2}." "\n"
        "[CONDITIONS]\n"
        r"- Using Ref.~\cite[Thm.~1.5]{k1}." "\n"
    )
    orig_two = r"The transfer matrix $T$ is primitive~\cite[Thm.~1.5]{k1}. Its peripheral spectrum is simple~\cite[Prop.~1.18]{k2}."
    srep_adv = check_skeleton_drift(orig_two, skel_detached, strict_alerts=False)
    assert srep_adv.passed is True
    assert any(a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high" for a in srep_adv.drift_alerts)
    srep_strict = check_skeleton_drift(orig_two, skel_detached, strict_alerts=True)
    assert srep_strict.passed is False
    assert "high_drift_alert:ENTITY_BINDING_SHIFT" in srep_strict.hard_errors


def test_entity_binding_v533_skeleton_sections_heading_colon_with_subclause_and_sentence_bounds() -> None:
    """Verify general fixes for ENTITY_BINDING_SHIFT in Skeleton->Candidate & prose sentence boundaries
    while preserving true cross-claim swaps, intra-sentence swaps, and skeleton citation detachment."""
    from asr.audit import _split_raw_sentences

    # 1. Skeleton [POINTS]-only filtering + bullet-opening `Heading: body` colon + `;` -> `, with ...`
    #    + standalone parenthetical citation sentence + `<DMATH_k>` sentence boundary
    skel = (
        "[ROLE] context\n"
        "[TRANSITION] Connect earlier duality results to our lattice formulation.\n"
        "[POINTS]\n"
        "- [rigor: context] Overview of Sec. <REF_1>: algebraic construction of local algebras and charge sectors (Definition <REF_2>).\n"
        "- [rigor: derivation] Non-unique dual lattice model (part <REF_3>): microscopic realization via spin chains.\n"
        "- [rigor: literature] Entanglement, thermalization, and chaos in gapped and gapless chains <CITE_2>; holographic duals in black holes and curved geometries <CITE_3>.\n"
        "- [rigor: proof] Correlation decay bound (Lemma A.3 of <CITE_1>) <DMATH_2> By (<REF_4>), the spectral gap remains finite.\n"
        "[CONDITIONS]\n"
        "- Applies to local algebras and charge sectors on infinite spin chains.\n"
        "- Assumes finite-range interactions across gapped and gapless chains.\n"
        "[CAVEATS]\n"
        "- Holographic duals require large central charge.\n"
    )
    cand_faithful = (
        "In Section <REF_1>, we give an algebraic construction of local algebras and charge sectors. "
        "The formal axioms are collected in Definition~<REF_2>. "
        "We obtain a non-unique dual lattice realization via spin chains (part~<REF_3>). "
        "Entanglement, thermalization, and chaos have been studied in gapped and gapless chains~<CITE_2>, "
        "with holographic duals explored in black holes and curved geometries~<CITE_3>. "
        "The correlation decay bound holds exponentially. (See Lemma A.3 of <CITE_1>.) <DMATH_2> "
        "By (<REF_4>), the spectral gap remains finite."
    )
    alerts_ok = evaluate_candidate_drift(skel, cand_faithful, skeleton_text=skel)
    assert not any(a.code == "ENTITY_BINDING_SHIFT" for a in alerts_ok), alerts_ok

    # Same skeleton + candidate passed through `audit_draft` must also be zero-FP on ENTITY_BINDING_SHIFT
    aud_ok = audit_draft(skel, cand_faithful, strict_alerts=True)
    assert not any(a.code == "ENTITY_BINDING_SHIFT" for a in aud_ok.drift_alerts), aud_ok.drift_alerts

    # 2. True swaps MUST STILL HARD-BLOCK!
    # 2a. Swapping `<CITE_2>` and `<CITE_3>` across `, with ...`
    cand_swap_with = cand_faithful.replace("<CITE_2>", "<TMP>").replace("<CITE_3>", "<CITE_2>").replace("<TMP>", "<CITE_3>")
    assert any(
        a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high"
        for a in evaluate_candidate_drift(skel, cand_swap_with, skeleton_text=skel)
    )
    # 2b. Swapping `<CITE_1>` (in parenthetical citation sentence) and `<REF_4>` (after `<DMATH_2>`)
    cand_swap_dmath = cand_faithful.replace("<CITE_1>", "<TMP>").replace("<REF_4>", "<CITE_1>").replace("<TMP>", "<REF_4>")
    assert any(
        a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high"
        for a in evaluate_candidate_drift(skel, cand_swap_dmath, skeleton_text=skel)
    )
    # 2c. Swapping `<REF_1>` (section overview) and `<REF_3>` (dual lattice model)
    cand_swap_sec = cand_faithful.replace("<REF_1>", "<TMP>").replace("<REF_3>", "<REF_1>").replace("<TMP>", "<REF_3>")
    assert any(
        a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high"
        for a in evaluate_candidate_drift(skel, cand_swap_sec, skeleton_text=skel)
    )

    # 3. Genuine two-claim finite-clause colon swap inside a skeleton bullet MUST STILL HARD-BLOCK!
    skel_fin_colon = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The map $\phi$ is injective~\cite[Thm.~1.5]{k1}: the GNS representation $\pi$ is irreducible~\cite[Prop.~1.18]{k2}." "\n"
    )
    cand_fin_colon_swap = (
        r"The map $\phi$ is injective~\cite[Prop.~1.18]{k2}, while the GNS representation $\pi$ is irreducible~\cite[Thm.~1.5]{k1}."
    )
    assert any(
        a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high"
        for a in evaluate_candidate_drift(skel_fin_colon, cand_fin_colon_swap)
    )

    # 4. Bare `and` swap in prose (with citation immediately preceding `and`) MUST STILL HARD-BLOCK!
    orig_bare_and = r"The correlation length $\xi$ in Ref.~\cite{k1} and the gap $\Delta$ in Ref.~\cite{k2} both diverge."
    cand_bare_and_swap = r"The correlation length $\xi$ in Ref.~\cite{k2} and the gap $\Delta$ in Ref.~\cite{k1} both diverge."
    assert any(
        a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high"
        for a in audit_draft(orig_bare_and, cand_bare_and_swap, strict_alerts=True).drift_alerts
    )

    # 5. Sentence splitting boundaries for parenthetical citation sentences and display math blocks
    assert len(_split_raw_sentences("The gap is positive. (See Lemma A.3 of <CITE_1>.) Next we analyze the spectrum.")) == 3
    assert len(_split_raw_sentences(r"We obtain \begin{equation} E = 0. \end{equation} By Eq.~\eqref{eq:1}, the gap closes.")) == 2
    assert len(_split_raw_sentences(r"We obtain \begin{equation} E = 0, \end{equation} where $E$ denotes the energy.")) == 1
    assert len(_split_raw_sentences(r"We obtain \begin{equation} E = 0, \end{equation} Gaussian modes vanish.")) == 1
    assert len(_split_raw_sentences(r"We obtain \begin{align} E &= 0, \nonumber \end{align} Gaussian modes vanish.")) == 1
    assert len(_split_raw_sentences(r"We obtain \begin{equation} E = 0, \tag{1} \end{equation} Gaussian modes vanish.")) == 1
    assert len(_split_raw_sentences("We obtain <DMATH_2> By (<REF_3>), the bound holds.")) == 2
    assert len(_split_raw_sentences("We obtain <DMATH_2> (<REF_3>) yields the spectral gap.")) == 2
    assert len(_split_raw_sentences("We obtain <DMATH_2> (<REF_3>).")) == 1
    assert len(_split_raw_sentences("We obtain <DMATH_2> where <MATH_1> is positive.")) == 1

    # 6. Regression: noun-homograph / past-participle bullet headings (`Extended algebraic factors in Sec. <REF_1>: ...`)
    #    must NOT split on `:`, Oxford-comma NP lists must NOT split on `, and`, participial sub-clauses
    #    (`, extending ...`) and short cited clauses after `;` must stay distinct, while exclusive `[TRANSITION]`
    #    citation swaps and `In Ref. <CITE_1>, ..., and in Ref. <CITE_2>, ...` swaps MUST HARD-BLOCK!
    skel_hdg_part = (
        "[ROLE] context\n"
        "[POINTS]\n"
        "- [rigor: context] Extended algebraic factors in Sec. <REF_1>: the boundary theory is constructed via Definition <REF_2>.\n"
        "- [rigor: literature] Entanglement, thermalization, and scrambling in systems <CITE_2>; holographic duals in curved geometries <CITE_3>.\n"
        "- [rigor: context] Scrambling rates control chaos.\n"
    )
    cand_hdg_part = (
        "In Section <REF_1>, the boundary theory is constructed cleanly. Extended algebraic factors are defined via Definition~<REF_2>. "
        "Entanglement and thermalization in systems~<CITE_2>, extending to holographic duals in curved geometries~<CITE_3>. "
        "Scrambling rates control chaos in systems."
    )
    assert not any(
        a.code == "ENTITY_BINDING_SHIFT"
        for a in evaluate_candidate_drift(skel_hdg_part, cand_hdg_part, skeleton_text=skel_hdg_part)
    )
    # Swapping `<CITE_2>` and `<CITE_3>` across `, extending ...` MUST HARD-BLOCK!
    cand_hdg_part_swap = cand_hdg_part.replace("<CITE_2>", "<TMP>").replace("<CITE_3>", "<CITE_2>").replace("<TMP>", "<CITE_3>")
    assert any(
        a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high"
        for a in evaluate_candidate_drift(skel_hdg_part, cand_hdg_part_swap, skeleton_text=skel_hdg_part)
    )

    # Exclusive `[TRANSITION]` citation swapped with a `[POINTS]` citation MUST HARD-BLOCK!
    skel_trans = (
        "[ROLE] context\n"
        "[TRANSITION] Extending the duality framework of <CITE_1>, we construct the lattice model.\n"
        "[POINTS]\n"
        "- [rigor: derivation] The bulk spectral gap obeys the lower bound of <CITE_2>.\n"
        "- [rigor: derivation] The edge mode anomaly follows from the classification in <CITE_3>.\n"
    )
    cand_trans_swap = (
        "Extending the duality framework of <CITE_2>, we construct the lattice model. "
        "The bulk spectral gap obeys the lower bound of <CITE_1>. "
        "The edge mode anomaly follows from the classification in <CITE_3>."
    )
    assert any(
        a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high"
        for a in evaluate_candidate_drift(skel_trans, cand_trans_swap, skeleton_text=skel_trans)
    )

    # `In Ref. \cite{k1}, ..., and in Ref. \cite{k2}, ...` swap MUST HARD-BLOCK!
    orig_inref = r"In Ref.~\cite{k1}, we found a nonzero gap $\Delta$, and in Ref.~\cite{k2}, we found algebraic decay $\xi$."
    cand_inref_swap = r"In Ref.~\cite{k2}, we found a nonzero gap $\Delta$, and in Ref.~\cite{k1}, we found algebraic decay $\xi$."
    assert any(
        a.code == "ENTITY_BINDING_SHIFT" and a.severity == "high"
        for a in evaluate_candidate_drift(orig_inref, cand_inref_swap)
    )

    # Disjoint-citation short clause between `;` and `, with ...` must stay separated (no backward swallow!)
    from asr.audit import _split_claim_clauses

    short_three = (
        "Early studies focused on integrable models~<CITE_1>; "
        "in systems~<CITE_2>, with holographic duals in curved space~<CITE_3>."
    )
    assert len(_split_claim_clauses(short_three, is_skeleton=False)) == 3
    paren_for_details = (
        "The spectral gap is positive. (For details, see Ref. <CITE_1>.) "
        "The correlation length decays exponentially <CITE_2>."
    )
    assert len(_split_claim_clauses(paren_for_details, is_skeleton=False)) == 2


def test_negation_shift_v533_dynamic_un_obstruction_verbs_and_epistemic_hedged_negation() -> None:
    """Verify general fixes for NEGATION_SHIFT: dynamic morphological `un<stem> <-> not <stem>`
    (with non-negating `un-` guards), obstruction-verb polarity balance, and epistemic-hedged negation,
    while keeping all true polarity flips and weak->strong / strong->weak modality shifts hard-blocked."""
    # 1. Legitimate zero-FP equivalences (unseen theoretical-physics phrasing, both directions)
    ok_pairs = [
        (
            "Unrenormalized velocities govern the charge mode and unrenormalized spin sector controls the gap.",
            "The velocities governing the charge mode are not renormalized, nor is the spin sector controlling the gap.",
        ),
        (
            "Unscreened Coulomb interactions and unperturbed hopping amplitudes remain active.",
            "The Coulomb interactions are not screened and the hopping amplitudes are not perturbed.",
        ),
        (
            "The modes are not quantized and the boundary spins are not protected.",
            "The unquantized modes couple to unprotected boundary spins.",
        ),
        (
            "The impurity is unperturbed and the two chains are uncoupled.",
            "The impurity is not perturbed and the two chains do not couple.",
        ),
        (
            "Unrenormalized velocities and unrenormalized spin sector determine the velocity ratio.",
            "Neither the velocities nor the spin sector is renormalized, determining the velocity ratio.",
        ),
        (
            "Strong coupling precludes accurate evaluation of the critical exponent.",
            "The critical exponent cannot be accurately evaluated at strong coupling.",
        ),
        (
            "The critical exponent cannot be accurately evaluated at strong coupling.",
            "Strong coupling precludes accurate evaluation of the critical exponent.",
        ),
        (
            "The conservation law prohibits single-particle tunneling across the junction.",
            "Single-particle tunneling cannot occur across the junction due to the conservation law.",
        ),
        (
            "The spectral bound prevents thermalization in the isolated chain.",
            "The isolated chain cannot thermalize under the spectral bound.",
        ),
        (
            "The no-go theorem rules out any local counterexample.",
            "No local counterexample can exist by the no-go theorem.",
        ),
        (
            "Time-reversal symmetry bars elastic backscattering from occurring along the edge.",
            "Elastic backscattering cannot occur along the edge due to time-reversal symmetry.",
        ),
        (
            "Elastic backscattering is barred by time-reversal symmetry.",
            "Elastic backscattering cannot occur under time-reversal symmetry.",
        ),
        (
            "Higher-form symmetries likely lack general area-law corrections.",
            "Higher-form symmetries may not generally exhibit area-law corrections.",
        ),
        (
            "The boundary mode probably cannot survive strong disorder.",
            "The boundary mode may not survive strong disorder.",
        ),
        (
            "Such lattice models generally lack a local parent Hamiltonian.",
            "Such lattice models do not generally admit a local parent Hamiltonian.",
        ),
        (
            "The system may not admit a local parent Hamiltonian.",
            "The system may lack a local parent Hamiltonian.",
        ),
        (
            "The state is unlikely to exhibit long-range order at finite temperature.",
            "The state may not exhibit long-range order at finite temperature.",
        ),
        (
            "Unrenormalized velocities and unrenormalized spin sector govern the mode.",
            "The velocities are not fully renormalized, nor is the spin sector.",
        ),
        (
            "Unrenormalized velocities and unrenormalized spin sector control the mode.",
            "The velocities are not renormalized, and neither is the spin sector.",
        ),
        (
            "Unrenormalized velocities govern the mode.",
            "The velocities have not yet been renormalized.",
        ),
        (
            "The un-renormalized velocities control the charge sector.",
            "The velocities controlling the charge sector are not renormalized.",
        ),
        (
            "The symmetry remains unbroken at finite coupling.",
            "The symmetry does not break at finite coupling.",
        ),
        (
            "The perturbative expansion is unable to capture strong coupling.",
            "The perturbative expansion cannot capture strong coupling.",
        ),
        (
            "The boundary mode does not survive disorder in general.",
            "The boundary mode does not generally survive disorder.",
        ),
        (
            "The boundary mode does not generally survive disorder.",
            "The boundary mode does not survive disorder in general.",
        ),
    ]
    for orig, cand in ok_pairs:
        alerts = evaluate_candidate_drift(orig, cand)
        assert not any(
            a.code == "NEGATION_SHIFT" for a in alerts
        ), f"Unexpected NEGATION_SHIFT for {orig!r} -> {cand!r}: {alerts}"

    # 2. True polarity flips, non-negating `un-` traps, obstruction inversions, and modality shifts MUST HARD-BLOCK!
    bad_pairs = [
        # Weak -> strong collapse (`\neg\forall -> \forall\neg`)
        (
            "Higher-form symmetries may not generally exhibit area-law corrections.",
            "Higher-form symmetries do not exhibit area-law corrections.",
        ),
        (
            "The edge phase need not cancel away from fixed points.",
            "The edge phase does not cancel away from fixed points.",
        ),
        (
            "The edge phase need not cancel away from fixed points.",
            "The edge phase likely does not cancel away from fixed points.",
        ),
        # Unhedged strong -> weak weakening (including adjectival `general` and cross-clause `may` traps!)
        (
            "In a general lattice model, the transfer matrix does not commute with the symmetry.",
            "In a general lattice model, the transfer matrix may not commute with the symmetry.",
        ),
        (
            "The boundary mode cannot survive strong disorder.",
            "The boundary mode may not survive strong disorder.",
        ),
        (
            "This bound may hold at small coupling, and the operator does not commute with the Hamiltonian.",
            "This bound may hold at small coupling, and the operator may not commute with the Hamiltonian.",
        ),
        # Positive + `likely` -> negative (`may not`) inversion
        (
            "Higher-form symmetries likely exhibit area-law corrections.",
            "Higher-form symmetries may not exhibit area-law corrections.",
        ),
        # Non-negating `un-` traps (`unless`, `under`, `uniform`, `unique`, `unit`, `universal`)
        (
            "The energy is smaller unless the coupling vanishes.",
            "The energy is not less when the coupling vanishes.",
        ),
        (
            "The coupling stays under threshold.",
            "The coupling is not der threshold.",
        ),
        (
            "The lattice spacing is uniform across the sample.",
            "The lattice spacing is not iform across the sample.",
        ),
        # Double-negation collapse & count mismatch on `un<stem>`
        (
            "The perturbation is not unscreened.",
            "The perturbation is unscreened.",
        ),
        (
            "Unrenormalized velocities control the mode.",
            "The velocities are not renormalized, nor are the couplings.",
        ),
        (
            "The impurity is unperturbed and the two chains are uncoupled.",
            "The impurity is not perturbed and the two chains are not local.",
        ),
        # Obstruction verb polarity inversions & noun `error bars` trap & weakening to `may not`
        (
            "The symmetry does not preclude a gapless phase.",
            "The symmetry precludes a gapless phase.",
        ),
        (
            "The symmetry does not forbid a gapless phase.",
            "The symmetry forbids a gapless phase.",
        ),
        (
            "The symmetry does not prevent thermalization.",
            "The symmetry prevents thermalization.",
        ),
        (
            "The symmetry does not prohibit tunneling.",
            "The symmetry prohibits tunneling.",
        ),
        (
            "The theorem does not rule out a local counterexample.",
            "The theorem rules out a local counterexample.",
        ),
        (
            "Backscattering is not barred by symmetry.",
            "Backscattering is barred by symmetry.",
        ),
        (
            "The symmetry does not bar backscattering.",
            "Backscattering is barred by symmetry.",
        ),
        (
            "The error bars indicate one standard deviation.",
            "The error bars do not indicate one standard deviation.",
        ),
        (
            "Strong coupling precludes accurate evaluation of the exponent.",
            "Strong coupling may not allow accurate evaluation of the exponent.",
        ),
        (
            "The state is not unlikely to vanish.",
            "The state is unlikely to vanish.",
        ),
        # Relative-clause `may`, subordinator `when`, adjectival `likely`, and `need not -> typically/unlikely` traps
        (
            "The operator need not commute with a Hamiltonian that may be nonlocal.",
            "The operator does not commute with a Hamiltonian that may be nonlocal.",
        ),
        (
            "The operator does not commute with a Hamiltonian that may be nonlocal.",
            "The operator may not commute with a Hamiltonian that may be nonlocal.",
        ),
        (
            "The bound may hold when the gap does not close.",
            "The bound may hold when the gap may not close.",
        ),
        (
            "The ground state need not be unique.",
            "The ground state typically is not unique.",
        ),
        (
            "The edge phase need not cancel away from fixed points.",
            "The edge phase is unlikely to cancel away from fixed points.",
        ),
        (
            "The boundary mode does not survive disorder in general.",
            "The boundary mode does not survive disorder.",
        ),
        (
            "The likely ground state does not break symmetry.",
            "The likely ground state may not break symmetry.",
        ),
        # Adverb-bridged `barred`, active `never bars`, separable `rule X out`, prepositional `excluding` drop,
        # negated `un<stem>`, and predicate-coordinated `neither ... nor` escapes
        (
            "Backscattering is not strictly barred by symmetry.",
            "Backscattering is barred by symmetry.",
        ),
        (
            "The symmetry never bars elastic backscattering.",
            "Elastic backscattering is barred by the symmetry.",
        ),
        (
            "The no-go theorem does not rule this phase out.",
            "The no-go theorem rules out this phase.",
        ),
        (
            "We sum over all sites excluding the boundary, and the gap closes.",
            "We sum over all sites, and the gap does not close.",
        ),
        (
            "The perturbation is not unscreened.",
            "The perturbation is not screened and not local.",
        ),
        (
            "Unrenormalized velocities and unrenormalized couplings appear.",
            "The system is neither stable nor completely renormalized.",
        ),
        (
            "Unrenormalized velocities and unrenormalized couplings appear.",
            "Neither velocity is stable nor is the coupling renormalized.",
        ),
        (
            "The method is not unable to capture strong coupling.",
            "The method is unable to capture strong coupling.",
        ),
    ]
    for orig, cand in bad_pairs:
        alerts = evaluate_candidate_drift(orig, cand)
        assert any(
            a.code == "NEGATION_SHIFT" and a.severity == "high" for a in alerts
        ), f"Expected HIGH NEGATION_SHIFT for {orig!r} -> {cand!r}; got {alerts}"








