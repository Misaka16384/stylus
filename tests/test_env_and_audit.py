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
    AuditReport,
    SkeletonCheckReport,
    audit_draft,
    check_skeleton_drift,
)
from asr.config import ValidationConfig
from asr.env import EnvReport, _detect_hardware_backend_hint, detect_environment


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_executable(path: Path, script: str) -> Path:
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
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
    )
    llama_stub = _make_executable(
        bin_dir / "llama-server",
        "#!/bin/sh\necho 'llama-server stub'\n",
    )

    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    rep = detect_environment(tmp_path, check_server=False)

    assert rep.mode == "physanchor_full"
    assert rep.physanchor_toml == str(toml.resolve())
    assert rep.physanchor_cli_installed is True
    assert rep.physanchor_cli_path == str(stub)
    assert rep.physanchor_version == "physanchor 0.4.2"
    assert rep.llama_server_path == str(llama_stub)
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
    _make_executable(bin_dir / "physanchor", "#!/bin/sh\nexit 1\n")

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


