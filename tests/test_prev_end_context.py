"""Tests for Comet 4.0 zero-pollution ### PREV_END context masking, prompting,
anti-collision scoring, deterministic 5-gram prev_bleed Tier-2 guard, and CLI/MCP/pipeline wiring."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
from typer.testing import CliRunner

from asr.backend import InferenceBackend, RawCandidate
from asr.cli import app
from asr.config import load_config
from asr.masker import PLACEHOLDER_RE
from asr.mcp_server import build_mcp_server
from asr.pipeline import BatchDraftItem, draft_batch, draft_paragraph, redraft_paragraph
from asr.postprocess import (
    compute_style_score,
    count_prev_5gram_overlap,
    count_prev_boundary_collisions,
    detect_placeholder_syntax_issues,
)
from asr.prompting import (
    INERT_PREV_TOKEN_RE,
    STOP_SEQUENCES,
    extract_prev_end,
    format_completion_prompt,
    format_training_example,
    mask_prev_end_inert,
    strip_completion_markers,
)
from asr.validator import ValidationReport

runner = CliRunner()


class _CapturingBackend(InferenceBackend):
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.captured_prompts: list[str] = []

    async def generate_candidates(
        self,
        prompt: str,
        style,
        *,
        n: int,
        base_seed: int = 42,
        max_tokens_override: int | None = None,
    ):
        self.captured_prompts.append(prompt)
        return [
            RawCandidate(
                index=i,
                seed=base_seed + i,
                raw_text=self.texts[i % len(self.texts)],
                cleaned_text=self.texts[i % len(self.texts)],
                adapter_label=style.display_name,
            )
            for i in range(n)
        ]


def test_mask_prev_end_inert_replaces_all_entities_and_is_idempotent() -> None:
    raw = (
        r"We define the Hamiltonian $H = \sum_i X_i$ in Eq.~\eqref{eq:ham}~\cite{kitaev2006}, "
        r"giving $T_c = 4.2$ K and a gap of 1.5 meV.\label{sec:model} % comment"
    )
    inert = mask_prev_end_inert(raw)
    assert PLACEHOLDER_RE.search(inert) is None
    assert "<EXPR>" in inert
    assert "<REF>" in inert
    assert "<CITE>" in inert
    assert "<NUM>" in inert
    assert "eq:ham" not in inert
    assert "kitaev2006" not in inert
    assert "sec:model" not in inert
    assert "comment" not in inert
    assert mask_prev_end_inert(inert) == inert


def test_mask_prev_end_inert_converts_preexisting_numbered_placeholders() -> None:
    already_masked = "Here <MATH_1> couples to <DMATH_2> as shown in Eq.~(<REF_3>)~<CITE_4> at <NUM_5>."
    inert = mask_prev_end_inert(already_masked)
    assert PLACEHOLDER_RE.search(inert) is None
    assert inert == "Here <EXPR> couples to <EXPR> as shown in Eq.~(<REF>)~<CITE> at <NUM>."


def test_extract_prev_end_keeps_last_two_sentences_respecting_abbreviations() -> None:
    prev_para = (
        "Topological order exhibits long-range entanglement across the lattice. "
        "As shown in Fig.~1 and Eq.~(2), the Hamiltonian $H_0$ gaps all bulk excitations~\\cite{wen2017}. "
        "Consequently, the boundary hosts a chiral mode with central charge $c = 1/2$."
    )
    tail = extract_prev_end(prev_para, max_sentences=2, max_words=65)
    assert PLACEHOLDER_RE.search(tail) is None
    assert "Topological order" not in tail
    assert "Fig.~1" in tail or "Fig." in tail
    assert "Consequently, the boundary hosts a chiral mode with central charge <EXPR>." in tail


def test_extract_prev_end_falls_back_to_single_sentence_when_two_exceed_max_words() -> None:
    long_s1 = " ".join(f"word{i}" for i in range(45)) + "."
    long_s2 = " ".join(f"term{i}" for i in range(30)) + "."
    tail = extract_prev_end(f"{long_s1} {long_s2}", max_sentences=2, max_words=50)
    assert "word0" not in tail
    assert "term0" in tail
    assert "term29" in tail


def test_format_completion_prompt_legacy_vs_prev_end() -> None:
    legacy = format_completion_prompt("prl", "- Show <MATH_1>.")
    assert legacy == "<|style:prl|>\n### SKELETON\n- Show <MATH_1>.\n### PARAGRAPH\n"

    with_prev = format_completion_prompt(
        "prl",
        "- Show <MATH_1>.",
        prev_end="Earlier we established $H_0$ in Eq.~\\eqref{eq:a}.",
    )
    assert with_prev.startswith("<|style:prl|>\n### PREV_END\n")
    prev_block = with_prev.split("### PREV_END\n", 1)[1].split("\n### SKELETON", 1)[0]
    assert PLACEHOLDER_RE.search(prev_block) is None
    assert "<EXPR>" in prev_block and "<REF>" in prev_block
    assert "\n### SKELETON\n- Show <MATH_1>.\n### PARAGRAPH\n" in with_prev

    ex = format_training_example("prl", "- Show <MATH_1>.", "We show <MATH_1>.", prev_end="Setup $A$.")
    assert "### PREV_END\nSetup <EXPR>." in ex["prompt"]


def test_detect_inert_prev_token_leak_and_boundary_collisions() -> None:
    issues = detect_placeholder_syntax_issues("We obtain <MATH_1> from <EXPR> and <CITE>.", "- <MATH_1>.")
    assert "inert_prev_token_leak:<EXPR>" in issues
    assert "inert_prev_token_leak:<CITE>" in issues

    prev_end = "Furthermore, we analyze the bulk gap spectrum across the phase diagram."
    cand_collide = "Furthermore, the bulk gap spectrum vanishes linearly at the critical point."
    cand_clean = "At the critical point, the excitation gap closes linearly with momentum."

    assert count_prev_boundary_collisions(cand_collide, prev_end) == 2
    assert count_prev_boundary_collisions(cand_clean, prev_end) == 0

    rep = ValidationReport(passed=True, word_ratio=1.0, prose_penalty=0.5)
    base_score, _, _ = compute_style_score(cand_collide, cand_collide, rep)
    prev_score_collide, _, _ = compute_style_score(cand_collide, cand_collide, rep, prev_end=prev_end)
    prev_score_clean, _, _ = compute_style_score(cand_clean, cand_clean, rep, prev_end=prev_end)
    assert prev_score_collide == pytest.approx(base_score + 0.70, abs=1e-3)
    assert prev_score_clean == pytest.approx(base_score, abs=1e-3)


def test_count_prev_5gram_overlap_detects_verbatim_bleed_and_exempts_skeleton_terms() -> None:
    prev_end = (
        "Consequently, the variational energy bound decays algebraically across the entire finite "
        "triangular cluster under periodic boundary conditions."
    )
    skel_unrelated = "- Establish the scaling law <MATH_1> for the open chain."
    bleeding_cand = (
        "Building on this, the variational energy bound decays algebraically across the entire "
        "finite triangular cluster, establishing the scaling law <MATH_1> for the open chain."
    )
    clean_cand = (
        "Turning to open chains, we establish the scaling law <MATH_1> directly from transfer matrices."
    )
    assert count_prev_5gram_overlap(bleeding_cand, prev_end, skel_unrelated) >= 4
    assert count_prev_5gram_overlap(clean_cand, prev_end, skel_unrelated) == 0

    # If the exact 5-gram is genuinely required by the current skeleton, do NOT count it as bleed
    skel_shared = (
        "- Show that the variational energy bound decays algebraically across the entire finite "
        "triangular cluster with scaling <MATH_1>."
    )
    assert count_prev_5gram_overlap(bleeding_cand, prev_end, skel_shared) == 0


@pytest.mark.asyncio
async def test_draft_paragraph_wires_prev_paragraph_and_prefers_non_colliding_candidate() -> None:
    cfg = load_config()
    prev_para = (
        "We first construct the stabilizer lattice model in two dimensions. "
        "Furthermore, we compute the low-energy spectrum of $H_0$ in the thermodynamic limit."
    )
    skeleton = "- Derive the scaling relation $E \\sim L^{-1}$ for the edge spectrum."

    cand_collide = (
        "Furthermore, we compute the low-energy spectrum and derive the scaling relation <MATH_1> "
        "for the edge spectrum in the finite geometry."
    )
    cand_smooth = (
        "Turning to the boundary modes, the edge spectrum obeys the scaling relation <MATH_1> "
        "in the finite geometry."
    )

    backend = _CapturingBackend([cand_collide, cand_smooth])
    resp = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=backend,
        n=2,
        prev_paragraph=prev_para,
        auto_redraft=False,
    )

    assert len(backend.captured_prompts) == 1
    sent_prompt = backend.captured_prompts[0]
    assert "### PREV_END\n" in sent_prompt
    prev_block = sent_prompt.split("### PREV_END\n", 1)[1].split("\n### SKELETON", 1)[0]
    assert PLACEHOLDER_RE.search(prev_block) is None
    assert INERT_PREV_TOKEN_RE.search(prev_block) is not None
    assert resp.prev_end == prev_block
    assert resp.passed_count == 2
    assert resp.candidates[0].unmasked_text.startswith("Turning to the boundary modes")


@pytest.mark.asyncio
async def test_prev_bleed_and_inert_token_leak_demote_candidates_to_tier2() -> None:
    cfg = load_config()
    prev_para = (
        "Specifically, the exact entanglement spectrum exhibits robust twofold degeneracy "
        "across every spatial cut of the cylinder geometry in the gapped phase."
    )
    skeleton = "- Derive the correlation length bound $\\xi < 4$ for the edge modes."

    cand_bleed = (
        "Specifically, the exact entanglement spectrum exhibits robust twofold degeneracy "
        "across every spatial cut, and we derive the correlation length bound <MATH_1> for the edge modes."
    )
    cand_leak = (
        "Following <EXPR>, we derive the correlation length bound <MATH_1> for the edge modes."
    )
    cand_clean = (
        "For the boundary excitations, we derive the correlation length bound <MATH_1> for the edge modes."
    )

    backend = _CapturingBackend([cand_bleed, cand_leak, cand_clean])
    resp = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=backend,
        n=3,
        prev_paragraph=prev_para,
        auto_redraft=False,
    )

    assert resp.tier0_count == 1
    assert resp.candidates[0].fidelity_tier == 0
    assert resp.candidates[0].unmasked_text.startswith("For the boundary excitations")

    by_prefix = {c.unmasked_text[:15]: c for c in resp.candidates}
    bleed_c = by_prefix["Specifically, t"]
    leak_c = by_prefix["Following <EXPR"]

    assert bleed_c.fidelity_tier == 2
    assert bleed_c.needs_redraft is True
    assert any(t.startswith("prev_bleed_overlap:") for t in bleed_c.repair_needed)

    assert leak_c.fidelity_tier == 2
    assert leak_c.needs_redraft is True
    assert any(t.startswith("inert_prev_token_leak:") for t in leak_c.repair_needed)
    assert not any(a["code"] == "SIGN_OR_BOUND_SHIFT" for a in leak_c.drift_alerts)
    assert any(a["code"] == "INERT_PREV_TOKEN_LEAK" for a in leak_c.drift_alerts)


@pytest.mark.asyncio
async def test_redraft_and_batch_forward_prev_paragraph() -> None:
    cfg = load_config()
    prev_para = "We benchmarked the local Hamiltonian $H_0$ on finite cylinders."
    skeleton = "[ROLE] result\n[POINTS]\n- Show the gap bound $\\Delta > 0$."

    backend = _CapturingBackend(
        ["Building on these cylinder setups, we establish the gap bound <MATH_1> for multiplicity-free bands."]
    )
    redraft_resp = await redraft_paragraph(
        skeleton,
        "prl",
        cfg,
        missing_premises=["multiplicity-free"],
        backend=backend,
        n=1,
        prev_paragraph=prev_para,
    )
    assert "### PREV_END\n" in backend.captured_prompts[0]
    assert "<EXPR>" in redraft_resp.prev_end

    batch_backend = _CapturingBackend(
        ["Accordingly, the correlation decay satisfies <MATH_1> across the lattice."]
    )
    batch_resp = await draft_batch(
        [
            BatchDraftItem(
                item_id="p2",
                skeleton="[ROLE] result\n[POINTS]\n- The correlation decay satisfies $C(r) \\sim e^{-r}$.",
                prev_paragraph="First we define the static correlator $C(r)$ on the chain.",
            )
        ],
        "prb_prx",
        cfg,
        backend=batch_backend,
        n=1,
        adaptive_waves=False,
        auto_redraft=False,
    )
    assert batch_resp.total_items == 1
    assert batch_resp.failed_items == 0
    assert "### PREV_END\n" in batch_backend.captured_prompts[0]
    assert batch_resp.results[0].response is not None
    assert "<EXPR>" in batch_resp.results[0].response.prev_end


def test_cli_prev_paragraph_and_prev_file_mutual_exclusion_and_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skel_file = tmp_path / "skel.txt"
    skel_file.write_text("[ROLE] result\n[POINTS]\n- Show $E > 0$ for finite chains.\n", encoding="utf-8")
    prev_file = tmp_path / "prev.tex"
    prev_file.write_text("Earlier we defined the Hamiltonian $H_0$.\n", encoding="utf-8")

    # Mutual exclusion check
    res_both = runner.invoke(
        app,
        [
            "draft",
            "--input",
            str(skel_file),
            "--prev-paragraph",
            "Inline prev.",
            "--prev-file",
            str(prev_file),
        ],
    )
    assert res_both.exit_code == 2
    assert "--prev-paragraph" in res_both.output

    # Wiring check via patched backend
    captured: list[str] = []

    class _MockCliBackend(InferenceBackend):
        async def generate_candidates(self, prompt, style, *, n, base_seed=42, max_tokens_override=None):
            captured.append(prompt)
            return [
                RawCandidate(
                    index=0,
                    seed=base_seed,
                    raw_text="Consequently, we show <MATH_1> for finite chains.",
                    cleaned_text="Consequently, we show <MATH_1> for finite chains.",
                    adapter_label="prl",
                )
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _cfg: _MockCliBackend())
    res_ok = runner.invoke(
        app,
        [
            "draft",
            "--input",
            str(skel_file),
            "--prev-file",
            str(prev_file),
            "--n",
            "1",
            "--no-auto-redraft",
            "--json",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    payload = json.loads(res_ok.output)
    assert "<EXPR>" in payload["prev_end"]
    assert captured and "### PREV_END\n" in captured[0]


@pytest.mark.asyncio
async def test_mcp_prev_paragraph_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeToolError(RuntimeError):
        pass

    class _FakeMCPServer:
        def __init__(self, name: str, instructions: str = "", version: str = "") -> None:
            self.name = name
            self.instructions = instructions
            self.version = version
            self.tools: dict[str, object] = {}

        def tool(self):
            def _dec(fn):
                self.tools[fn.__name__] = fn
                return fn

            return _dec

    mcp_pkg = types.ModuleType("mcp")
    srv_pkg = types.ModuleType("mcp.server")
    ms_mod = types.ModuleType("mcp.server.mcpserver")
    ms_mod.MCPServer = _FakeMCPServer  # type: ignore[attr-defined]
    exc_mod = types.ModuleType("mcp.server.mcpserver.exceptions")
    exc_mod.ToolError = _FakeToolError  # type: ignore[attr-defined]
    for mod_name, mod in (
        ("mcp", mcp_pkg),
        ("mcp.server", srv_pkg),
        ("mcp.server.mcpserver", ms_mod),
        ("mcp.server.mcpserver.exceptions", exc_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    captured: list[str] = []

    class _MockMcpBackend(InferenceBackend):
        async def generate_candidates(self, prompt, style, *, n, base_seed=42, max_tokens_override=None):
            captured.append(prompt)
            return [
                RawCandidate(
                    index=0,
                    seed=base_seed,
                    raw_text="Building on this setup, we obtain <MATH_1> for multiplicity-free sectors.",
                    cleaned_text="Building on this setup, we obtain <MATH_1> for multiplicity-free sectors.",
                    adapter_label="prl",
                )
            ]

    monkeypatch.setattr("asr.pipeline.create_backend", lambda _cfg: _MockMcpBackend())
    server = build_mcp_server()

    out_draft = json.loads(
        await server.tools["draft_latex_paragraph"](
            "[ROLE] result\n[POINTS]\n- Obtain $E_0 > 0$.",
            style="prl",
            n=1,
            auto_redraft=False,
            prev_paragraph="We first diagonalize $H_0$ on periodic rings.",
        )
    )
    assert "<EXPR>" in out_draft["prev_end"]

    out_redraft = json.loads(
        await server.tools["redraft_latex_paragraph"](
            "[ROLE] result\n[POINTS]\n- Obtain $E_0 > 0$.",
            missing_premises=["multiplicity-free"],
            style="prl",
            n=1,
            prev_paragraph="We first diagonalize $H_0$ on periodic rings.",
        )
    )
    assert "<EXPR>" in out_redraft["prev_end"]

    out_batch = json.loads(
        await server.tools["draft_latex_batch"](
            [
                {
                    "item_id": "mcp_b1",
                    "skeleton": "[ROLE] result\n[POINTS]\n- Obtain $E_0 > 0$.",
                    "prev_paragraph": "We first diagonalize $H_0$ on periodic rings.",
                }
            ],
            style="prl",
            n=1,
            adaptive_waves=False,
            auto_redraft=False,
        )
    )
    assert out_batch["total_items"] == 1
    assert out_batch["failed_items"] == 0
    assert "<EXPR>" in out_batch["results"][0]["response"]["prev_end"]
    assert len(captured) == 3
    assert all("### PREV_END\n" in p for p in captured)


def test_strip_completion_markers_truncates_prev_end_skeleton_and_style_restarts() -> None:
    assert "\n### " in STOP_SEQUENCES

    # Standard newline headers
    assert (
        strip_completion_markers("We establish <MATH_1>.\n### PREV_END\nEarlier <EXPR>.")
        == "We establish <MATH_1>."
    )
    assert (
        strip_completion_markers("We establish <MATH_1>.\r\n### PREV_END\r\nEarlier <EXPR>.")
        == "We establish <MATH_1>."
    )
    assert (
        strip_completion_markers("We establish <MATH_1>.\n### SKELETON\n- Bullet")
        == "We establish <MATH_1>."
    )
    # Inline space or style-tag restarts
    assert (
        strip_completion_markers("We establish <MATH_1>. ### PREV_END Earlier <EXPR>.")
        == "We establish <MATH_1>."
    )
    assert (
        strip_completion_markers("We establish <MATH_1>. ### SKELETON - Bullet")
        == "We establish <MATH_1>."
    )
    assert (
        strip_completion_markers("We establish <MATH_1>. <|style:prl|>\n### PREV_END\nEarlier <EXPR>.")
        == "We establish <MATH_1>."
    )
    # Leading header leaves empty output instead of leaking prompt framing
    assert strip_completion_markers("### PREV_END\nEarlier <EXPR>.") == ""
    # Normal physics prose stays intact
    clean = "We establish <MATH_1> in Sec.~II following <CITE_1>."
    assert strip_completion_markers(clean) == clean


@pytest.mark.asyncio
async def test_v512_strip_trailing_prev_end_echo_recovers_tier0_and_auto_redraft_drops_toxic_prev_end() -> None:
    cfg = load_config()
    prev_para = (
        "Specifically, the exact entanglement spectrum exhibits robust twofold degeneracy "
        "across every spatial cut of the cylinder geometry in Ref.~\\cite{prev2025}."
    )
    skeleton = "- Derive the correlation length bound $\\xi < 4$ for the edge modes in Ref.~\\cite{edge2026}."

    # 1. Trailing verbatim/inert echo sentence appended AFTER completing all skeleton placeholders
    #    is stripped deterministically -> immediate Tier-0 with zero redraft!
    cand_with_tail_echo = (
        "Building on this spectrum, we derive the correlation length bound <MATH_1> for the edge modes~<CITE_1>. "
        "Specifically, the exact entanglement spectrum exhibits robust twofold degeneracy across every spatial cut in <CITE>."
    )
    backend1 = _CapturingBackend([cand_with_tail_echo])
    resp1 = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=backend1,
        n=1,
        prev_paragraph=prev_para,
        auto_redraft=True,
    )
    assert resp1.tier0_count == 1
    assert resp1.redraft_rounds_run == 0
    assert resp1.candidates[0].fidelity_tier == 0
    assert "stripped_prev_end_echo" in resp1.candidates[0].auto_repairs_applied
    assert "<CITE>" not in resp1.candidates[0].unmasked_text
    assert "\\xi < 4" in resp1.candidates[0].unmasked_text
    assert "\\cite{edge2026}" in resp1.candidates[0].unmasked_text

    # 2. When Round 1 still fails Tier-0 due to inline <EXPR> leak (cannot be tail-stripped),
    #    auto-redraft automatically drops `### PREV_END` in Round 2 instead of looping!
    class _TwoRoundBackend(InferenceBackend):
        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def generate_candidates(self, prompt, style, *, n=None, base_seed=42, max_tokens_override=None):
            self.prompts.append(prompt)
            if "### PREV_END\n" in prompt:
                text = "Following <EXPR>, we derive the correlation length bound <MATH_1> for the edge modes~<CITE_1>."
            else:
                text = "We derive the correlation length bound <MATH_1> for the edge modes~<CITE_1>."
            return [
                RawCandidate(
                    index=0,
                    seed=base_seed,
                    raw_text=text,
                    cleaned_text=text,
                    adapter_label=style.display_name,
                )
            ]

    b2 = _TwoRoundBackend()
    resp2 = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=b2,
        n=1,
        prev_paragraph=prev_para,
        auto_redraft=True,
        max_redraft_rounds=1,
    )
    assert len(b2.prompts) == 2
    assert "### PREV_END\n" in b2.prompts[0]
    assert "### PREV_END\n" not in b2.prompts[1]
    assert "prev_end_dropped" in (resp2.redraft_reason or "")
    assert resp2.redraft_rounds_run == 1
    assert resp2.tier0_count == 1
    assert resp2.candidates[0].fidelity_tier == 0


