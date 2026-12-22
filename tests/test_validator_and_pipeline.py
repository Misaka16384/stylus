"""Unit tests for deterministic hard-gate validation, epistemic checks, and async drafting pipeline."""

from __future__ import annotations

import pytest

from asr.backend import MockBackend, build_llama_server_command
from asr.config import load_config
from asr.masker import mask_text
from asr.pipeline import draft_paragraph
from asr.validator import validate_candidate


SAMPLE_SKELETON = (
    "[ROLE] result\n"
    "[TRANSITION] Contrast with weak-coupling perturbation theory.\n"
    "[POINTS]\n"
    "- [rigor: derivation] Study non-invertible symmetries in strong-coupling regime $g \\gg \\Delta$.\n"
    "- [rigor: numerical] Numerical evidence suggests correlation length $\\xi$ remains finite near 1.5\\,meV, "
    "consistent with earlier conjectures~\\cite{wen1990} and Eq.~\\eqref{eq:gap}.\n"
    "[CONDITIONS]\n"
    "- Assuming sufficiently large system size $L$.\n"
    "[CAVEATS]\n"
    "- Finite-size numerical observation only; thermodynamic limit remains open.\n"
)

GOOD_DRAFT_MASKED = (
    "In contrast to weak-coupling perturbation theory, we examine non-invertible symmetries in the "
    "strong-coupling regime <MATH_1>. Assuming sufficiently large system size <MATH_3>, our numerical "
    "data suggest that the correlation length <MATH_2> remains finite near <NUM_1>, consistent with "
    "earlier conjectures <CITE_1> and Eq.~<REF_1>. This finite-size observation holds only numerically, "
    "and the thermodynamic limit remains open."
)


def test_validator_rejects_broken_placeholders_ir_echo_bullets_and_invented_latex() -> None:
    m = mask_text(SAMPLE_SKELETON).masked

    # Missing placeholder
    r1 = validate_candidate(m, GOOD_DRAFT_MASKED.replace("<CITE_1>", ""))
    assert not r1.passed
    assert any("missing_placeholders" in e for e in r1.hard_errors)

    # Duplicated placeholder
    r2 = validate_candidate(m, GOOD_DRAFT_MASKED + " <MATH_1>")
    assert not r2.passed
    assert any("extra_or_duplicated_placeholders" in e for e in r2.hard_errors)

    # Chat preamble / thinking leakage
    r3 = validate_candidate(m, f"Here is the drafted paragraph:\n{GOOD_DRAFT_MASKED}")
    assert not r3.passed
    assert "chat_or_think_leakage" in r3.hard_errors

    r4 = validate_candidate(m, f"<think>plan</think>{GOOD_DRAFT_MASKED}")
    assert not r4.passed
    assert "chat_or_think_leakage" in r4.hard_errors

    # Invented raw LaTeX
    r5 = validate_candidate(m, GOOD_DRAFT_MASKED + " where $k=0$.")
    assert not r5.passed
    assert any("invented_raw_latex" in e for e in r5.hard_errors)

    # Malformed placeholder fragment
    r6 = validate_candidate(m, GOOD_DRAFT_MASKED + " <MATH_99")
    assert not r6.passed
    assert any("malformed_placeholders" in e for e in r6.hard_errors)

    # IR structural tag echo must be rejected even though source has IR tags
    r7 = validate_candidate(m, "[POINTS] " + GOOD_DRAFT_MASKED)
    assert not r7.passed
    assert "ir_tag_leakage" in r7.hard_errors

    # Markdown bullets in output prose must be rejected even though source IS a bullet skeleton
    r8 = validate_candidate(m, "- " + GOOD_DRAFT_MASKED)
    assert not r8.passed
    assert "markdown_list_or_heading_injection" in r8.hard_errors


def test_validator_flags_certainty_inflation_and_dropped_qualifiers() -> None:
    m = mask_text(SAMPLE_SKELETON).masked
    inflated = (
        "Turning away from weak-coupling perturbation theory, we analyze non-invertible symmetries "
        "in the strong-coupling regime <MATH_1>. Across lattice sizes <MATH_3>, our numerical "
        "calculations conclusively prove that the correlation length <MATH_2> stays finite near "
        "<NUM_1>, agreeing with earlier work <CITE_1> and Eq.~<REF_1>."
    )
    report = validate_candidate(m, inflated)
    assert report.passed  # Hard gate passes (placeholders intact & length normal), advisory flags trigger!
    assert "conclusively" in report.certainty_inflation_flags
    assert "prove" in report.certainty_inflation_flags
    assert any("assuming" in x or "sufficiently large" in x for x in report.dropped_condition_markers)

    # Very short truncation should fail hard length guard
    short_cand = "For <MATH_1>, <MATH_2>, <MATH_3>, <NUM_1>, <CITE_1>, <REF_1>."
    short_report = validate_candidate(m, short_cand)
    assert not short_report.passed
    assert any("too_short" in e for e in short_report.hard_errors)


@pytest.mark.asyncio
async def test_draft_pipeline_filters_broken_and_ranks_clean_candidates() -> None:
    cfg = load_config()

    # 4 mock outputs: 2 broken (missing ph + IR tag echo), 1 with certainty warning, 1 clean
    cand_broken_missing = "For <MATH_1>, <MATH_2> stays finite near <NUM_1>."
    cand_broken_ir_echo = f"[ROLE] result\n- [rigor: numerical] {GOOD_DRAFT_MASKED}"
    cand_warn = (
        "In contrast to weak-coupling perturbation theory, we examine non-invertible symmetries at "
        "strong coupling <MATH_1>. Assuming sufficiently large <MATH_3>, our numerics conclusively "
        "prove that <MATH_2> stays finite near <NUM_1>, matching <CITE_1> and Eq.~<REF_1>.<|end_paragraph|>"
    )
    cand_clean = f"{GOOD_DRAFT_MASKED}<|end_paragraph|>"

    backend = MockBackend([cand_broken_missing, cand_warn, cand_broken_ir_echo, cand_clean])
    resp = await draft_paragraph(SAMPLE_SKELETON, "prl", cfg, backend=backend, n=4, base_seed=10)

    assert resp.requested_n == 4
    assert resp.passed_count == 2
    assert resp.rejected_count == 2
    # Clean candidate (0 warnings) is ranked first
    assert resp.candidates[0].warnings == []
    assert r"\cite{wen1990}" in resp.candidates[0].unmasked_text
    assert r"\eqref{eq:gap}" in resp.candidates[0].unmasked_text
    assert r"1.5\,meV" in resp.candidates[0].unmasked_text
    # Warning candidate ranked second
    assert len(resp.candidates[1].warnings) > 0


def test_serve_cmd_builds_multi_lora_llama_server_args() -> None:
    cfg = load_config()
    cmd = build_llama_server_command(cfg)
    assert cmd[0] == "llama-server"
    assert "--lora-init-without-apply" in cmd
    assert "--parallel" in cmd
    assert cmd.count("--lora") == 1
    assert "models/loras/comet-4.1-prelude-f16.gguf,models/loras/comet-4.1-fugue-f16.gguf" in cmd


def test_prose_reranker_penalizes_nested_long_clauses_and_stem_repetition() -> None:
    skel = (
        "[ROLE] abstract\n[POINTS]\n"
        "- [rigor: derivation] Restricted quasiparticle mobility classes obey multi-channel fusion rules\n"
        "- [rigor: definition] Three exactly solvable models with <MATH_1> topological order enriched by subsystem symmetries\n"
        "- [rigor: derivation] Enforcing symmetries supported on lattice subsets imposes geometric mobility constraints\n"
        "- [rigor: derivation] Spatial interference during fusion yields deterministic multi-channel fusion rules\n"
    )
    clunky = (
        "The fusion rules that govern charges are a defining property of topological phases. "
        "We construct three models that exhibit <MATH_1> topological order enriched with subsystem symmetries, "
        "which realize these structures. When subsystem symmetries are imposed on specific subsets of the lattice, "
        "they impose rigid geometric constraints on mobility, and when these constraints interfere with each other "
        "in space during excitation fusion, macroscopic multi-channel fusion rules are deterministically produced."
    )
    crisp = (
        "Restricted quasiparticle mobility classes obey nontrivial multi-channel fusion rules. "
        "We construct three exactly solvable models with <MATH_1> topological order enriched by subsystem symmetries. "
        "Enforcing symmetries supported on specific lattice subsets imposes rigid geometric mobility constraints. "
        "When excitations fuse, spatial interference of these constraints yields deterministic multi-channel fusion rules."
    )
    r_clunky = validate_candidate(skel, clunky)
    r_crisp = validate_candidate(skel, crisp)
    assert r_clunky.passed and r_crisp.passed
    assert r_clunky.max_sentence_words > 35
    assert r_clunky.heavy_subord_sentences >= 2
    assert len(r_clunky.clumsy_phrases_found) >= 2
    assert r_crisp.prose_penalty < r_clunky.prose_penalty


# ---------------------------------------------------------------------------
# ASR v4.1 Pipeline Integration Tests (Style-First, Locks, Auto-Repair, Mix)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_draft_pipeline_fidelity_tiered_style_first_ranking() -> None:
    """v4.3 Fidelity-Tiered Style-First: Tier 0 (clean) > Tier 1 (syntax-only) > Tier 2 (missing entity / drift),
    and within Tier 0 pure journal voice (`style_penalty`) always wins."""
    cfg = load_config()
    tiered_skeleton = (
        "[ROLE] result\n"
        "[TRANSITION] Contrast with weak-coupling perturbation theory.\n"
        "[POINTS]\n"
        "- [rigor: derivation] Study non-invertible symmetries in strong-coupling regime $g \\gg \\Delta$.\n"
        "- [rigor: numerical] Numerical evidence suggests correlation length $\\xi$ remains finite near 1.5\\,meV, "
        "consistent with earlier conjectures~\\cite{wen1990} and Eqs.~(\\ref{eq:gap}) and (\\ref{eq:bound}).\n"
        "[CONDITIONS]\n"
        "- Assuming sufficiently large system size $L$.\n"
        "[CAVEATS]\n"
        "- Finite-size numerical observation only; thermodynamic limit remains open.\n"
    )

    # Tier 0 clunky (100% fidelity-clean, zero drift, higher style_penalty via AI-isms & clumsy filler)
    tier0_clunky = (
        "It is worth noting that we delve into non-invertible symmetries in the strong-coupling "
        "regime <MATH_1>, which are a defining property of this phase when weak-coupling perturbation "
        "theory fails. Assuming sufficiently large system size <MATH_3>, our numerical data suggest "
        "that the correlation length <MATH_2> remains finite near <NUM_1> in a consistent manner "
        "with earlier conjectures <CITE_1> and Eqs.~(<REF_1>) and (<REF_2>). This finite-size "
        "observation holds only numerically while the thermodynamic limit remains open."
    )
    # Tier 0 crisp (100% fidelity-clean, zero drift, crisp PRL voice -> MUST win #0!)
    tier0_crisp = (
        "In contrast to weak-coupling perturbation theory, we examine non-invertible symmetries in the "
        "strong-coupling regime <MATH_1>. Assuming sufficiently large system size <MATH_3>, our numerical "
        "data suggest that the correlation length <MATH_2> remains finite near <NUM_1>, consistent with "
        "earlier conjectures <CITE_1> and Eqs.~(<REF_1>) and (<REF_2>). This finite-size observation "
        "holds only numerically, and the thermodynamic limit remains open."
    )
    # Tier 1 syntax-only (zero drift, all entities intact, ONLY bare_ref_parens:<REF_2>)
    tier1_syntax = tier0_crisp.replace("and (<REF_2>)", "and <REF_2>")
    # Tier 2 smoother missing placeholder (<REF_2> dropped -> needs_redraft=True, MUST rank last!)
    tier2_missing = tier0_crisp.replace(" and (<REF_2>)", "")

    backend = MockBackend([tier2_missing, tier1_syntax, tier0_clunky, tier0_crisp])
    resp = await draft_paragraph(tiered_skeleton, "prl", cfg, backend=backend, n=4, base_seed=7)

    assert resp.selection_mode == "style_first"
    assert resp.passed_count == 4
    assert resp.rejected_count == 0
    assert resp.tier0_count == 2
    assert resp.clean_count == 2
    assert resp.repairable_count == 2
    assert resp.best_style_index == 0
    assert resp.best_clean_index == 0

    # Strict tier ordering: Tier 0 crisp -> Tier 0 clunky -> Tier 1 syntax-only -> Tier 2 missing placeholder
    assert [c.fidelity_tier for c in resp.candidates] == [0, 0, 1, 2]
    assert [c.needs_redraft for c in resp.candidates] == [False, False, False, True]

    # Within Tier 0, crisp PRL voice beats clunky clean prose
    assert resp.candidates[0].style_penalty < resp.candidates[1].style_penalty
    assert "delve" not in resp.candidates[0].unmasked_text
    assert "delve" in resp.candidates[1].unmasked_text

    # Tier 1 has only bare_ref_parens syntax glitch (not needs_redraft)
    assert resp.candidates[2].is_clean is False
    assert resp.candidates[2].repair_needed == ["bare_ref_parens:<REF_2>"]

    # Tier 2 has missing placeholder and needs_redraft=True
    assert resp.candidates[3].is_clean is False
    assert any("missing_placeholders:<REF_2>" in r for r in resp.candidates[3].repair_needed)
    assert r"$g \gg \Delta$" in resp.candidates[3].unmasked_text

    assert "STYLE-FIRST" in resp.agent_protocol_reminder
    assert "redraft" in resp.agent_protocol_reminder
    assert "asr audit" in resp.agent_protocol_reminder


@pytest.mark.asyncio
async def test_draft_pipeline_rejects_catastrophic_candidates_even_in_style_first() -> None:
    cfg = load_config()

    # 1. Multi-paragraph split (catastrophic)
    cat_split = (
        "In contrast to weak-coupling perturbation theory, we examine non-invertible symmetries in "
        "the strong-coupling regime <MATH_1>.\n\n"
        "Assuming sufficiently large <MATH_3>, <MATH_2> stays finite near <NUM_1> per <CITE_1> and <REF_1>."
    )
    # 2. Chat leakage (catastrophic)
    cat_chat = f"Here is the drafted paragraph:\n{GOOD_DRAFT_MASKED}"
    # 3. >3 missing placeholder tokens (4 missing: <MATH_2>, <MATH_3>, <CITE_1>, <REF_1>) -> catastrophic
    cat_many_missing = (
        "In contrast to weak-coupling perturbation theory, we examine non-invertible symmetries in the "
        "strong-coupling regime <MATH_1>. Assuming sufficiently large lattice systems, our numerical "
        "data suggest that the correlation length remains finite near <NUM_1>, consistent with earlier "
        "theoretical conjectures. The thermodynamic limit remains open."
    )
    # 4. Crisp clean survivor
    good_cand = GOOD_DRAFT_MASKED

    backend = MockBackend([cat_split, cat_chat, cat_many_missing, good_cand])
    resp = await draft_paragraph(SAMPLE_SKELETON, "prl", cfg, backend=backend, n=4, base_seed=100)

    assert resp.requested_n == 4
    assert resp.passed_count == 1
    assert resp.rejected_count == 3
    assert resp.clean_count == 1
    assert resp.repairable_count == 0
    assert resp.best_style_index == 0
    assert resp.best_clean_index == 0
    assert all(len(r.hard_errors) > 0 for r in resp.rejected)
    assert all(r.adapter_label == "prl" for r in resp.rejected)


@pytest.mark.asyncio
async def test_draft_pipeline_clean_first_mode_rejects_repairable_and_validates_mode() -> None:
    cfg = load_config()

    # Candidate with 1 minor missing placeholder (<REF_1>)
    minor_missing = GOOD_DRAFT_MASKED.replace(" and Eq.~<REF_1>", "")
    # Clean candidate
    clean_cand = GOOD_DRAFT_MASKED

    backend = MockBackend([minor_missing, clean_cand])
    resp = await draft_paragraph(
        SAMPLE_SKELETON,
        "prl",
        cfg,
        backend=backend,
        n=2,
        selection_mode="clean_first",
    )

    assert resp.selection_mode == "clean_first"
    assert resp.passed_count == 1
    assert resp.rejected_count == 1
    assert resp.clean_count == 1
    assert resp.repairable_count == 0
    assert resp.best_style_index == 0
    assert resp.best_clean_index == 0
    assert resp.candidates[0].is_clean is True
    assert any("missing_placeholders:<REF_1>" in e for e in resp.rejected[0].hard_errors)

    with pytest.raises(ValueError, match="selection_mode"):
        await draft_paragraph(
            SAMPLE_SKELETON,
            "prl",
            cfg,
            backend=backend,
            n=1,
            selection_mode="invalid_mode",
        )


@pytest.mark.asyncio
async def test_draft_pipeline_transparent_locked_terms_canonical_restore_and_missing_flag() -> None:
    cfg = load_config()
    captured_prompts: list[str] = []

    class _CapturingBackend:
        def __init__(self, outputs: list[str]) -> None:
            self._outputs = outputs

        async def generate_candidates(self, prompt, style, *, n=None, base_seed=42):
            from asr.backend import RawCandidate

            captured_prompts.append(prompt)
            count = n if n is not None else style.sampling.n
            return [
                RawCandidate(
                    index=i,
                    seed=base_seed + i,
                    raw_text=self._outputs[i % len(self._outputs)],
                    cleaned_text=self._outputs[i % len(self._outputs)],
                )
                for i in range(count)
            ]

    locked_skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- Study [[Kramers-Wannier]] duality and [[non-invertible symmetry]] for $H = -J \\sum_i Z_i Z_{i+1}$ "
        "in Ref.~\\cite{wen1990}.\n"
        "- The bulk gap stays finite at 1.5\\,meV.\n"
        "[LOCKED_TERMS]\n"
        "- Kramers-Wannier\n"
        "- topological order\n"
    )

    # Cand 0: has casing & en-dash drift (`kramers--wannier`, `Non-Invertible Symmetry`, `topological order`) -> auto-restored cleanly!
    cand_restorable = (
        "We analyze kramers--wannier duality and Non-Invertible Symmetry for the model <MATH_1> "
        "introduced in Ref.~<CITE_1>. Within this topological order, the bulk gap remains finite near <NUM_1>."
    )
    # Cand 1: drops `topological order` and explicit locked term `chiral anomaly` -> flagged in repair_needed!
    cand_missing_lock = (
        "We analyze Kramers-Wannier duality and non-invertible symmetry for <MATH_1> "
        "following Ref.~<CITE_1>, where the bulk gap remains finite near <NUM_1>."
    )

    backend = _CapturingBackend([cand_restorable, cand_missing_lock])
    resp = await draft_paragraph(
        locked_skeleton,
        "prl",
        cfg,
        backend=backend,
        n=2,
        locked_terms=["topological order", "chiral anomaly"],
    )

    # Zero OOD lock syntax leaked to the LoRA prompt!
    assert len(captured_prompts) == 1
    assert "[[" not in captured_prompts[0]
    assert "]]" not in captured_prompts[0]
    assert "[LOCKED_TERMS]" not in captured_prompts[0]
    assert "Kramers-Wannier" in captured_prompts[0]

    # Merged & deduplicated locked terms preserve order
    assert resp.locked_terms == [
        "Kramers-Wannier",
        "non-invertible symmetry",
        "topological order",
        "chiral anomaly",
    ]

    # Candidate 0 got canonical restoration for Kramers-Wannier and non-invertible symmetry;
    # still missing explicit `chiral anomaly` -> marked needs_repair with exact tag
    by_idx = {c.candidate_index: c for c in resp.candidates}
    c0 = by_idx[0]
    assert "Kramers-Wannier" in c0.unmasked_text
    assert "non-invertible symmetry" in c0.unmasked_text
    assert any("Kramers-Wannier" in r for r in c0.canonical_restorations)
    assert any("non-invertible symmetry" in r for r in c0.canonical_restorations)
    assert c0.repair_needed == ["missing_locked_term:chiral anomaly"]
    assert c0.needs_repair is True

    c1 = by_idx[1]
    assert "missing_locked_term:topological order" in c1.repair_needed
    assert "missing_locked_term:chiral anomaly" in c1.repair_needed

    # Now include `chiral anomaly` -> 100% clean after canonical restoration!
    cand_all_locked = cand_restorable.replace(
        "the bulk gap", "the chiral anomaly keeps the bulk gap"
    )
    resp_clean = await draft_paragraph(
        locked_skeleton,
        "prl",
        cfg,
        backend=_CapturingBackend([cand_all_locked]),
        n=1,
        locked_terms=["chiral anomaly"],
    )
    assert resp_clean.clean_count == 1
    assert resp_clean.repairable_count == 0
    assert resp_clean.best_clean_index == 0
    assert resp_clean.candidates[0].is_clean is True
    assert resp_clean.candidates[0].repair_needed == []
    assert "Kramers-Wannier" in resp_clean.candidates[0].unmasked_text


@pytest.mark.asyncio
async def test_draft_pipeline_safe_auto_repairs_dmath_quotes_and_eqref_parens() -> None:
    cfg = load_config()
    skel = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        "- We write the ``topological'' Hamiltonian as \\[ H = -J \\sum_i Z_i Z_{i+1} \\] "
        "and compare with Eq.~(\\ref{eq:ham}).\n"
    )
    # Candidate has all 3 safe auto-repair triggers: glued <DMATH_1>, mismatched ``..." quote, bare Eq.~<REF_1>
    raw_cand = (
        'We write the ``topological" Hamiltonian as<DMATH_1>which agrees directly with Eq.~<REF_1>.'
    )
    resp = await draft_paragraph(skel, "prb_prx", cfg, backend=MockBackend([raw_cand]), n=1)
    assert resp.clean_count == 1
    assert resp.repairable_count == 0
    cand = resp.candidates[0]
    assert cand.is_clean is True
    assert set(cand.auto_repairs_applied) == {
        "dmath_spacing",
        "latex_quote_balance",
        "eqref_parens",
    }
    assert "``topological''" in cand.unmasked_text
    assert r"as \[ H = -J \sum_i Z_i Z_{i+1} \] which" in cand.unmasked_text
    assert r"Eq.~(\ref{eq:ham})" in cand.unmasked_text


@pytest.mark.asyncio
async def test_draft_pipeline_deduplication_and_top_k() -> None:
    cfg = load_config()
    dup_a = GOOD_DRAFT_MASKED
    dup_b = GOOD_DRAFT_MASKED.replace(" ", "  ", 2)  # identical after whitespace normalization
    alt_cand = (
        "Contrasting with weak-coupling perturbation theory, we analyze non-invertible symmetries at "
        "strong coupling <MATH_1>. Assuming sufficiently large system size <MATH_3>, our numerical "
        "results indicate that the correlation length <MATH_2> stays finite near <NUM_1>, matching "
        "earlier work <CITE_1> and Eq.~<REF_1>. This finite-size observation holds only numerically, "
        "and the thermodynamic limit remains open."
    )
    clunky_cand = (
        "It is worth noting that, contrasting with weak-coupling perturbation theory, we delve into "
        "non-invertible symmetries at strong coupling <MATH_1> that are a defining property of this model. "
        "Assuming sufficiently large <MATH_3>, our numerical data suggest that <MATH_2> remains finite "
        "near <NUM_1> in a consistent manner with <CITE_1> and Eq.~<REF_1>. This finite-size observation "
        "applies only numerically, and the thermodynamic limit remains open."
    )

    backend = MockBackend([dup_a, dup_b, alt_cand, clunky_cand])
    resp = await draft_paragraph(SAMPLE_SKELETON, "prl", cfg, backend=backend, n=4)
    # 4 raw passed, deduplicated to 3 unique candidates
    assert resp.requested_n == 4
    assert resp.passed_count == 4
    assert resp.rejected_count == 0
    assert len(resp.candidates) == 3
    assert resp.clean_count == 3

    # With top_k=2, only top 2 ranked candidates are returned
    resp_top2 = await draft_paragraph(SAMPLE_SKELETON, "prl", cfg, backend=backend, n=4, top_k=2)
    assert resp_top2.passed_count == 4
    assert len(resp_top2.candidates) == 2
    assert resp_top2.best_style_index == 0
    assert resp_top2.best_clean_index == 0
    # The clunky candidate (highest style_penalty) was cut by top_k=2
    assert all("delve" not in c.unmasked_text for c in resp_top2.candidates)


@pytest.mark.asyncio
async def test_draft_pipeline_mixed_adapter_sampling_str_list_and_profile_mix_styles() -> None:
    from asr.backend import RawCandidate
    from asr.config import StyleProfile

    cfg = load_config()
    seen_calls: list[tuple[str, str, int, int]] = []

    class _StyleAwareBackend:
        async def generate_candidates(self, prompt, style, *, n=None, base_seed=42):
            count = n if n is not None else style.sampling.n
            seen_calls.append((style.display_name, prompt, count, base_seed))
            out: list[RawCandidate] = []
            for idx in range(count):
                if "PRL" in style.display_name:
                    text = (
                        f"Contrasting with weak-coupling perturbation theory, we analyze non-invertible "
                        f"symmetries at strong coupling <MATH_1> (seed {base_seed + idx}). Assuming "
                        f"sufficiently large system size <MATH_3>, our numerical data suggest that the "
                        f"correlation length <MATH_2> remains finite near <NUM_1>, consistent with "
                        f"<CITE_1> and Eq.~<REF_1>. This finite-size observation holds only numerically, "
                        f"and the thermodynamic limit remains open."
                    ).replace(f" (seed {base_seed + idx})", "" if idx == 0 else " in this regime")
                else:
                    text = (
                        "In contrast to weak-coupling perturbation theory, we study non-invertible "
                        "symmetries in the strong-coupling regime <MATH_1>. Assuming sufficiently large "
                        "system size <MATH_3>, our numerical simulations suggest that the correlation "
                        "length <MATH_2> remains finite near <NUM_1>, in agreement with earlier "
                        "conjectures <CITE_1> and Eq.~<REF_1>. This finite-size observation holds only "
                        + (
                            "numerically, and the thermodynamic limit remains open."
                            if idx == 0
                            else "numerically, while the thermodynamic limit stays open."
                        )
                    )
                out.append(
                    RawCandidate(
                        index=idx,
                        seed=base_seed + idx,
                        raw_text=text,
                        cleaned_text=text,
                        adapter_label=style.display_name,
                    )
                )
            return out

    # 1. Explicit string mix spec `prb_prx:2,prl:2`
    resp_str = await draft_paragraph(
        SAMPLE_SKELETON,
        "prl",
        cfg,
        backend=_StyleAwareBackend(),
        mix="prb_prx:2,prl:2",
        base_seed=50,
    )
    assert resp_str.mix_plan == [("prb_prx", 2), ("prl", 2)]
    assert resp_str.requested_n == 4
    assert resp_str.passed_count == 4
    assert len(resp_str.candidates) == 4
    labels = [c.adapter_label for c in resp_str.candidates]
    assert labels.count("prb_prx") == 2
    assert labels.count("prl") == 2
    # Style-specific prompts were formatted for each adapter in the mix
    assert any("PRB / PRX" in name for name, _, _, _ in seen_calls)
    assert any("PRL" in name for name, _, _, _ in seen_calls)
    # Non-overlapping seeds across slices: 50,51 for prb_prx and 52,53 for prl
    assert sorted(c.seed for c in resp_str.candidates) == [50, 51, 52, 53]

    # 2. Explicit list mix spec
    seen_calls.clear()
    resp_list = await draft_paragraph(
        SAMPLE_SKELETON,
        "prl",
        cfg,
        backend=_StyleAwareBackend(),
        mix=[("prb_prx", 1), ("prl", 2)],
        base_seed=10,
    )
    assert resp_list.mix_plan == [("prb_prx", 1), ("prl", 2)]
    assert resp_list.requested_n == 3
    assert sorted(c.adapter_label for c in resp_list.candidates) == ["prb_prx", "prl", "prl"]

    # 3. Profile `mix_styles` fallback when `mix` param is None
    cfg_with_virtual = cfg.model_copy(deep=True)
    cfg_with_virtual.styles["hybrid_aps"] = StyleProfile(
        display_name="Hybrid APS Mix",
        description="Mixed PRB/PRX + PRL sampling",
        mix_styles={"prb_prx": 2, "prl": 2},
    )
    resp_profile = await draft_paragraph(
        SAMPLE_SKELETON,
        "hybrid_aps",
        cfg_with_virtual,
        backend=_StyleAwareBackend(),
        base_seed=20,
    )
    assert resp_profile.mix_plan == [("prb_prx", 2), ("prl", 2)]
    assert resp_profile.requested_n == 4
    assert [c.adapter_label for c in resp_profile.candidates].count("prb_prx") == 2
    assert [c.adapter_label for c in resp_profile.candidates].count("prl") == 2


# ---------------------------------------------------------------------------
# Stylus v4.3 Pipeline Tests: Fidelity-over-Smoothness, Auto-Locking,
# Forbidden Terms, Adaptive Waves, Guided Auto-Redraft, Redraft, Batch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_draft_pipeline_v43_smoother_drifting_candidate_never_beats_clean_tier0() -> None:
    cfg = load_config()
    orig = (
        "For any $\\tau$-invariant chain with $N \\mid L$ and $L > 2m + 2$, the "
        "multiplicity-free ground-state multiplet admits a single-quasiparticle variational "
        "excitation upper bound $E_{\\mathrm{QP}}(0)$ whenever this anomaly vanishes."
    )
    skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: derivation] For any $\\tau$-invariant chain with $N \\mid L$ and $L > 2m + 2$, "
        "the multiplicity-free ground-state multiplet admits a single-quasiparticle variational "
        "excitation upper bound $E_{\\mathrm{QP}}(0)$ whenever this anomaly vanishes.\n"
    )
    # Candidate 0: silky-smooth prose, EXCEPT it drops `multiplicity-free` and swaps `upper bound` -> `bulk gap`!
    smooth_drifting = (
        "For any <MATH_1>-invariant chain with <MATH_2> and <MATH_3>, the ground-state multiplet "
        "exhibits a finite bulk gap <MATH_4> whenever this anomaly vanishes."
    )
    # Candidate 1: slightly clunkier (higher style_penalty via AI-ism `delve`), but 100% fidelity-clean!
    clean_faithful = (
        "We delve into any <MATH_1>-invariant chain with <MATH_2> and <MATH_3>, where the "
        "multiplicity-free ground-state multiplet admits a single-quasiparticle variational "
        "excitation upper bound <MATH_4> whenever this anomaly vanishes."
    )

    resp = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=MockBackend([smooth_drifting, clean_faithful]),
        n=2,
        original=orig,
    )
    assert resp.tier0_count == 1
    assert resp.best_style_index == 0
    assert resp.best_clean_index == 0

    # Clean Tier-0 candidate MUST outrank the smoother drifting Tier-2 candidate!
    top = resp.candidates[0]
    second = resp.candidates[1]
    assert top.fidelity_tier == 0
    assert top.high_drift_count == 0
    assert top.needs_redraft is False
    assert "multiplicity-free" in top.unmasked_text
    assert "variational excitation upper bound" in top.unmasked_text

    assert second.fidelity_tier == 2
    assert second.high_drift_count > 0
    assert second.needs_redraft is True
    assert second.style_penalty < top.style_penalty
    assert any(a["code"] in ("CONCEPT_SUBSTITUTION", "DROPPED_CONDITION") for a in second.drift_alerts)
    assert any("multiplicity-free" in p.lower() for p in resp.auto_locked_premises)


@pytest.mark.asyncio
async def test_draft_pipeline_v43_forbidden_terms_max_words_and_auto_lock_scope() -> None:
    cfg = load_config()
    skeleton = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- Consider the effective model $H_0$ on a lattice of size $L$ with periodic boundary conditions.\n"
    )
    # Candidate 0 uses forbidden term `benchmark` -> demoted to Tier 2
    cand_forbidden = (
        "We evaluate the effective model <MATH_1> via a benchmark on a lattice of size <MATH_2> "
        "with periodic boundary conditions."
    )
    # Candidate 1 exceeds max_words (20 words) but has zero drift/forbidden hits -> Tier 1
    cand_long = (
        "In the present analysis we carefully consider the effective model <MATH_1> formulated on a "
        "one-dimensional lattice of total system size <MATH_2> under periodic boundary conditions "
        "throughout our entire study."
    )
    # Candidate 2 is clean, concise (<= 20 words), zero forbidden terms -> Tier 0 winner!
    cand_clean = (
        "We consider the effective model <MATH_1> on a lattice of size <MATH_2> "
        "with periodic boundary conditions."
    )

    resp = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=MockBackend([cand_forbidden, cand_long, cand_clean]),
        n=3,
        forbidden_terms=["benchmark"],
        max_words=20,
    )
    assert resp.tier0_count == 1
    assert [c.fidelity_tier for c in resp.candidates] == [0, 1, 2]
    assert resp.candidates[0].is_clean is True
    assert any(r.startswith("exceeds_max_words:") for r in resp.candidates[1].repair_needed)
    assert resp.candidates[1].needs_redraft is False
    assert "forbidden_term:benchmark" in resp.candidates[2].repair_needed
    assert resp.candidates[2].needs_redraft is True

    # Auto-lock prose qualifiers ONLY when present in clean_skeleton (does not lock omitted original terms)
    orig_with_extra_qualifier = (
        "Consider the multiplicity-free effective model $H_0$ on a lattice of size $L$ with periodic boundary conditions."
    )
    resp_no_orig = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=MockBackend([cand_clean]),
        n=1,
        auto_lock_premises=True,
    )
    assert "multiplicity-free" not in resp_no_orig.auto_locked_premises
    assert resp_no_orig.tier0_count == 1
    # Even when original has `multiplicity-free` omitted from skeleton, auto_locked_premises only locks skeleton prose
    resp_with_orig = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=MockBackend([cand_clean]),
        n=1,
        original=orig_with_extra_qualifier,
        auto_lock_premises=True,
    )
    assert "multiplicity-free" not in resp_with_orig.auto_locked_premises


@pytest.mark.asyncio
async def test_draft_pipeline_v43_adaptive_waves_early_stop_and_wave2_fallback() -> None:
    cfg = load_config()

    # Case 1: Wave 1 produces crisp Tier-0 winner (style_penalty <= 1.5, long_paren == 0) -> early stop!
    backend_fast = MockBackend([GOOD_DRAFT_MASKED, GOOD_DRAFT_MASKED.replace("examine", "study")])
    resp_fast = await draft_paragraph(
        SAMPLE_SKELETON,
        "prl",
        cfg,
        backend=backend_fast,
        n=4,
        base_seed=42,
        adaptive_waves=True,
        wave_size=2,
    )
    assert resp_fast.early_stopped is True
    assert resp_fast.requested_n == 4
    assert resp_fast.tier0_count >= 1
    assert len(backend_fast.calls) == 1
    assert backend_fast.calls[0]["n"] == 2
    assert backend_fast.calls[0]["base_seed"] == 42
    # Dynamic n_predict was applied and strictly below style cap (640) for this short skeleton
    assert isinstance(backend_fast.last_max_tokens_override, int)
    assert 192 <= backend_fast.last_max_tokens_override < cfg.styles["prl"].sampling.max_tokens

    # Case 2: Wave 1 produces only a parenthetical-cluttered candidate -> triggers Wave 2!
    paren_clunky = (
        "In contrast to weak-coupling perturbation theory, we examine non-invertible symmetries in the "
        "strong-coupling regime <MATH_1> (which remains stable across all sufficiently large chains "
        "throughout this entire numerical phase diagram). Assuming sufficiently large system size <MATH_3>, "
        "our numerical data suggest that the correlation length <MATH_2> remains finite near <NUM_1>, "
        "consistent with earlier conjectures <CITE_1> and Eq.~<REF_1>. This finite-size observation "
        "holds only numerically, and the thermodynamic limit remains open."
    )

    class _WaveBackend:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=42, max_tokens_override=None
        ):
            from asr.backend import RawCandidate

            cnt = n or 2
            self.calls.append((cnt, base_seed))
            if len(self.calls) == 1:
                outs = [paren_clunky, paren_clunky.replace("examine", "analyze")]
            else:
                outs = [GOOD_DRAFT_MASKED, GOOD_DRAFT_MASKED.replace("examine", "investigate")]
            return [
                RawCandidate(i, base_seed + i, outs[i % len(outs)], outs[i % len(outs)])
                for i in range(cnt)
            ]

    wave_backend = _WaveBackend()
    resp_w2 = await draft_paragraph(
        SAMPLE_SKELETON,
        "prl",
        cfg,
        backend=wave_backend,
        n=4,
        base_seed=10,
        adaptive_waves=True,
        wave_size=2,
    )
    assert resp_w2.early_stopped is False
    assert wave_backend.calls == [(2, 10), (2, 12)]
    assert resp_w2.passed_count == 4
    assert sorted(c.candidate_index for c in resp_w2.candidates) == [0, 1, 2, 3]
    assert resp_w2.candidates[0].long_parenthetical_count == 0


@pytest.mark.asyncio
async def test_draft_pipeline_v43_guided_auto_redraft_inlines_conditions_and_recovers_tier0() -> None:
    cfg = load_config()
    skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: derivation] The $\\tau$-invariant chain realizes a multiplicity-free multiplet.\n"
        "[CONDITIONS]\n"
        "- Assuming $N \\mid L$.\n"
    )
    captured_prompts: list[str] = []

    class _AutoRedraftBackend:
        def __init__(self) -> None:
            self.round = 0

        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=42, max_tokens_override=None
        ):
            from asr.backend import RawCandidate

            self.round += 1
            captured_prompts.append(prompt)
            cnt = n or 2
            if self.round == 1:
                # Round 1 drops <MATH_2> ($N \mid L$ in [CONDITIONS]) and `multiplicity-free` -> Tier 2!
                bad = "The <MATH_1>-invariant chain realizes a ground-state multiplet."
                return [RawCandidate(i, base_seed + i, bad, bad) for i in range(cnt)]
            # Round 2 sees promoted [POINTS] bullet and preserves all premises cleanly -> Tier 0!
            good = (
                "Assuming <MATH_2>, the <MATH_1>-invariant chain realizes a "
                "multiplicity-free ground-state multiplet."
            )
            return [RawCandidate(i, base_seed + i, good, good) for i in range(cnt)]

    backend = _AutoRedraftBackend()
    resp = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=backend,
        n=2,
        base_seed=42,
        auto_redraft=True,
        max_redraft_rounds=1,
    )
    assert backend.round == 2
    assert len(captured_prompts) == 2
    # Round 2 prompt promoted `[CONDITIONS]` bullet into `[POINTS]` without duplicating <MATH_2>!
    assert "[CONDITIONS]" not in captured_prompts[1]
    assert "[rigor: context]" in captured_prompts[1]
    assert captured_prompts[1].count("<MATH_2>") == 1

    assert resp.redraft_rounds_run == 1
    assert resp.redraft_reason != ""
    assert resp.tier0_count >= 1
    assert resp.missing_premises_summary == []
    assert resp.candidates[0].fidelity_tier == 0
    assert resp.candidates[0].round_index == 2
    assert r"$N \mid L$" in resp.candidates[0].unmasked_text
    assert "multiplicity-free" in resp.candidates[0].unmasked_text


@pytest.mark.asyncio
async def test_redraft_paragraph_inlines_premises_and_enforces_must_preserve_and_forbidden() -> None:
    from asr.pipeline import redraft_paragraph

    cfg = load_config()
    skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: numerical] We compute the excitation energy $E_{\\mathrm{QP}}(0)$ for the $\\tau$-invariant chain.\n"
        "[CONDITIONS]\n"
        "- Assuming $N \\mid L$.\n"
    )
    captured_prompts: list[str] = []

    class _RedraftMock:
        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=1042, max_tokens_override=None
        ):
            from asr.backend import RawCandidate

            captured_prompts.append(prompt)
            # Candidate 0 violates forbidden term `bulk gap`
            c_forbid = (
                "Assuming <MATH_3>, we compute the bulk gap <MATH_1> for the <MATH_2>-invariant "
                "chain in the multiplicity-free sector."
            )
            # Candidate 1 preserves every inlined premise & avoids `bulk gap` -> Tier 0 winner!
            c_clean = (
                "Assuming <MATH_3>, we compute the single-quasiparticle variational excitation upper bound "
                "<MATH_1> for the <MATH_2>-invariant chain in the multiplicity-free sector."
            )
            outs = [c_forbid, c_clean]
            return [
                RawCandidate(i, base_seed + i, outs[i % len(outs)], outs[i % len(outs)])
                for i in range(n or 2)
            ]

    resp = await redraft_paragraph(
        skeleton,
        "prl",
        cfg,
        missing_premises=[
            "$N \\mid L$",
            "multiplicity-free",
            "single-quasiparticle variational excitation upper bound $E_{\\mathrm{QP}}(0)$",
        ],
        forbidden_terms=["bulk gap"],
        backend=_RedraftMock(),
        n=2,
        base_seed=1042,
    )
    assert len(captured_prompts) == 1
    # Zero duplicate math placeholders and zero OOD tags in prompt
    assert captured_prompts[0].count("<MATH_1>") == 1
    assert captured_prompts[0].count("<MATH_3>") == 1
    assert "[[" not in captured_prompts[0]
    assert "[CONDITIONS]" not in captured_prompts[0]

    assert resp.redraft_rounds_run == 1
    assert resp.tier0_count == 1
    assert resp.candidates[0].fidelity_tier == 0
    assert resp.candidates[0].round_index == 2
    assert "bulk gap" not in resp.candidates[0].unmasked_text
    assert r"$N \mid L$" in resp.candidates[0].unmasked_text
    assert "multiplicity-free" in resp.candidates[0].unmasked_text
    assert resp.candidates[1].fidelity_tier == 2
    assert "forbidden_term:bulk gap" in resp.candidates[1].repair_needed


@pytest.mark.asyncio
async def test_draft_batch_bounded_concurrency_short_routing_and_error_isolation() -> None:
    import asyncio
    from asr.backend import RawCandidate
    from asr.pipeline import BatchDraftItem, draft_batch

    cfg = load_config()
    short_skel = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- Introduce the spin Hamiltonian $H_0$ on a ring of length $L$.\n"
    )
    short_cand = "We introduce the spin Hamiltonian <MATH_1> on a ring of length <MATH_2>."

    long_skel = (
        "[ROLE] result\n"
        "[TRANSITION] Contrast with weak-coupling perturbation theory.\n"
        "[POINTS]\n"
        "- [rigor: derivation] Study non-invertible symmetries in strong-coupling regime $g \\gg \\Delta$ "
        "across a broad parameter window of local interactions and coupling strengths.\n"
        "- [rigor: numerical] Numerical evidence suggests correlation length $\\xi$ remains finite near 1.5\\,meV, "
        "consistent with earlier conjectures~\\cite{wen1990} and Eq.~\\eqref{eq:gap} across all measured chains.\n"
        "[CONDITIONS]\n"
        "- Assuming sufficiently large system size $L$ with open boundary conditions.\n"
        "[CAVEATS]\n"
        "- Finite-size numerical observation only; thermodynamic limit remains open.\n"
    )
    long_cand = (
        "In contrast to weak-coupling perturbation theory, we examine non-invertible symmetries in the "
        "strong-coupling regime <MATH_1> across a broad window of local interactions. Assuming sufficiently "
        "large system size <MATH_3> with open boundary conditions, our numerical data suggest that the "
        "correlation length <MATH_2> remains finite near <NUM_1>, consistent with earlier conjectures "
        "<CITE_1> and Eq.~<REF_1> across all measured chains. This finite-size observation holds only "
        "numerically, and the thermodynamic limit remains open."
    )

    class _BatchRecordingBackend:
        def __init__(self) -> None:
            self.in_flight = 0
            self.max_in_flight = 0
            self.recorded_n: list[tuple[str, int]] = []

        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=42, max_tokens_override=None
        ):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            cnt = n if n is not None else style.sampling.n
            is_short = "spin Hamiltonian" in prompt
            self.recorded_n.append(("short" if is_short else "long", cnt))
            try:
                await asyncio.sleep(0.02)
                out = short_cand if is_short else long_cand
                return [RawCandidate(i, base_seed + i, out, out) for i in range(cnt)]
            finally:
                self.in_flight -= 1

    backend = _BatchRecordingBackend()
    items = [
        BatchDraftItem(item_id="s1", skeleton=short_skel),
        BatchDraftItem(item_id="l1", skeleton=long_skel),
        BatchDraftItem(item_id="bad", skeleton=short_skel, style="nonexistent_style"),
        BatchDraftItem(item_id="s2", skeleton=short_skel),
        BatchDraftItem(item_id="l2", skeleton=long_skel),
    ]

    batch_resp = await draft_batch(
        items,
        "prb_prx",
        cfg,
        backend=backend,
        n=4,
        base_seed=42,
        concurrency=2,
        adaptive_waves=True,
        wave_size=2,
        auto_redraft=True,
        short_prose_threshold=40,
    )

    assert batch_resp.total_items == 5
    assert batch_resp.concurrency == 2
    assert backend.max_in_flight <= 2
    assert batch_resp.failed_items == 1
    assert batch_resp.tier0_items == 4
    # Both long paragraphs early-stopped on Wave 1 (n=2 instead of 4)!
    assert batch_resp.early_stopped_items == 2
    assert batch_resp.redrafted_items == 0
    assert batch_resp.elapsed_seconds >= 0.0

    # Short items routed directly to wave_size=2 (no second wave)
    short_calls = [cnt for kind, cnt in backend.recorded_n if kind == "short"]
    long_calls = [cnt for kind, cnt in backend.recorded_n if kind == "long"]
    assert short_calls == [2, 2]
    assert long_calls == [2, 2]

    # Order preserved & error isolated to `bad` item only
    assert [r.item_id for r in batch_resp.results] == ["s1", "l1", "bad", "s2", "l2"]
    assert batch_resp.results[2].response is None
    assert batch_resp.results[2].error is not None and "Unknown style" in batch_resp.results[2].error
    assert batch_resp.results[0].response is not None and batch_resp.results[0].response.tier0_count >= 1
    assert batch_resp.to_dict()["total_items"] == 5


@pytest.mark.asyncio
async def test_draft_pipeline_v43_auto_redraft_preserves_round_placeholder_mapping_when_round1_leads() -> None:
    """Regression: when Round 2 promotes a [CONDITIONS] bullet and shifts <MATH_k> IDs,
    if Round 1 still ranks #0 (Tier 2), missing_premises_summary MUST decode Round 1's
    missing_placeholders using Round 1's mapping—not Round 2's shifted mapping."""
    from asr.backend import RawCandidate

    cfg = load_config()
    skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: derivation] The chain has bulk gap $\\Delta$.\n"
        "[CONDITIONS]\n"
        "- Assuming $N \\mid L$.\n"
        "- Assuming $L > 2m + 2$.\n"
        "[CAVEATS]\n"
        "- Restricted to $\\tau$-invariant rings.\n"
    )
    # Round 1 mapping: <MATH_1>=\Delta, <MATH_2>=N\mid L, <MATH_3>=L>2m+2, <MATH_4>=\tau.
    # Round 1 candidate keeps <MATH_1>, <MATH_2> (N\mid L), <MATH_4> (\tau), and drops ONLY <MATH_3> (L>2m+2).
    # Round 2 promotes `- Assuming $L > 2m + 2$.` into [POINTS], shifting <MATH_2> <-> <MATH_3>:
    #   Round 2 mapping: <MATH_1>=\Delta, <MATH_2>=L>2m+2, <MATH_3>=N\mid L, <MATH_4>=\tau.
    # Round 2 returns a clunky Tier-2 candidate (higher style_penalty) so Round 1 still leads at candidates[0]!

    class _ShiftedRoundBackend:
        def __init__(self) -> None:
            self.round = 0
            self.prompts: list[str] = []

        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=42, max_tokens_override=None
        ):
            self.round += 1
            self.prompts.append(prompt)
            if self.round == 1:
                # Crisp Tier-2 (drops ONLY <MATH_3> = $L > 2m + 2$, preserves <MATH_2> = $N \mid L$)
                cand = (
                    "Assuming <MATH_2>, the chain has bulk gap <MATH_1>, "
                    "restricted to <MATH_4>-invariant rings."
                )
            else:
                # Clunkier Tier-2 (higher style_penalty via AI-isms, still drops <MATH_2> = $L > 2m + 2$)
                cand = (
                    "It is worth noting that we delve into the chain with bulk gap <MATH_1>, "
                    "assuming <MATH_3>, which is restricted to <MATH_4>-invariant rings in a consistent manner."
                )
            return [RawCandidate(i, base_seed + i, cand, cand) for i in range(n or 1)]

    backend = _ShiftedRoundBackend()
    resp = await draft_paragraph(
        skeleton,
        "prl",
        cfg,
        backend=backend,
        n=1,
        base_seed=42,
        auto_redraft=True,
        max_redraft_rounds=2,
    )

    assert backend.round == 3
    assert resp.redraft_rounds_run == 2
    assert resp.tier0_count == 0
    # Round 1 candidate remains #0 (lower style_penalty than clunky Round 2/3)
    assert resp.candidates[0].round_index == 1
    assert r"$N \mid L$" in resp.candidates[0].unmasked_text
    assert r"$L > 2m + 2$" not in resp.candidates[0].unmasked_text

    # Round 1's missing <MATH_3> MUST be decoded as $L > 2m + 2$, NEVER as Round 2's shifted $N \mid L$!
    assert r"$L > 2m + 2$" in resp.missing_premises_summary
    assert r"$N \mid L$" not in resp.missing_premises_summary
    # And Round 3 did NOT mistakenly promote `- Assuming $N \mid L$.` out of [CONDITIONS]
    assert "[CONDITIONS]" in backend.prompts[2]
    assert backend.prompts[2].count("<MATH_3>") == 1


def test_validator_rejects_leaked_weight_tags_and_excludes_from_word_count() -> None:
    from asr.validator import prose_word_count

    skel_m = mask_text("[ROLE] result\n[POINTS]\n- Derive the bulk gap $\\Delta$ for $L > 4$.").masked
    base_cand = "We derive the bulk gap <MATH_1> for system sizes <MATH_2> in one dimension."
    for w_tag in ("[weight: core]", "[weight: context]", "[weight: cut_candidate]"):
        rep = validate_candidate(skel_m, f"{w_tag} {base_cand}")
        assert not rep.passed
        assert "ir_tag_leakage" in rep.hard_errors

    assert prose_word_count(f"[weight: core] {base_cand}") == prose_word_count(base_cand)
    assert prose_word_count(f"[weight: cut_candidate] {base_cand}") == prose_word_count(base_cand)


@pytest.mark.asyncio
async def test_pipeline_strips_weight_tags_in_draft_redraft_and_batch() -> None:
    from asr.backend import RawCandidate
    from asr.pipeline import BatchDraftItem, draft_batch, redraft_paragraph

    cfg = load_config()
    captured_prompts: list[str] = []

    class _PromptCapturingBackend:
        def __init__(self, output: str) -> None:
            self._output = output

        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=42, max_tokens_override=None
        ):
            captured_prompts.append(prompt)
            cnt = n if n is not None else style.sampling.n
            return [RawCandidate(i, base_seed + i, self._output, self._output) for i in range(cnt)]

    weighted_skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: derivation] [weight: core] Study Hamiltonian $H_0$ in the strong-coupling limit.\n"
        "- [weight: context] [rigor: numerical] Numerical scaling uses $L = 16$.\n"
        "[CAVEATS]\n"
        "- [weight: cut_candidate] Secondary note on unrelated 2D pockets.\n"
    )

    # 1. draft_paragraph default (prune_cut_candidates=False) strips [weight: ...] tags before prompting
    cand_full = (
        "We study the Hamiltonian <MATH_1> in the strong-coupling limit using numerical scaling "
        "at <MATH_2>, noting a secondary remark on unrelated 2D pockets."
    )
    resp_full = await draft_paragraph(
        weighted_skeleton,
        "prl",
        cfg,
        backend=_PromptCapturingBackend(cand_full),
        n=1,
    )
    assert resp_full.tier0_count == 1
    assert "[weight:" not in resp_full.masked_skeleton
    assert "[weight:" not in captured_prompts[-1]
    assert "2D pockets" in captured_prompts[-1]

    # 2. draft_paragraph(prune_cut_candidates=True) drops cut_candidate bullets before masking & prompting
    cand_pruned = (
        "We study the Hamiltonian <MATH_1> in the strong-coupling limit using numerical scaling at <MATH_2>."
    )
    resp_pruned = await draft_paragraph(
        weighted_skeleton,
        "prl",
        cfg,
        backend=_PromptCapturingBackend(cand_pruned),
        n=1,
        prune_cut_candidates=True,
    )
    assert resp_pruned.tier0_count == 1
    assert "[weight:" not in resp_pruned.masked_skeleton
    assert "[weight:" not in captured_prompts[-1]
    assert "[CAVEATS]" not in captured_prompts[-1]
    assert "2D pockets" not in captured_prompts[-1]

    # 3. redraft_paragraph strips [weight: ...] before inlining and prompting
    resp_redraft = await redraft_paragraph(
        weighted_skeleton,
        "prl",
        cfg,
        missing_premises=["multiplicity-free"],
        backend=_PromptCapturingBackend(cand_full.replace("pockets.", "pockets in multiplicity-free form.")),
        n=1,
    )
    assert resp_redraft.passed_count >= 1
    assert "[weight:" not in captured_prompts[-1]
    assert "[weight:" not in resp_redraft.masked_skeleton

    # 4. draft_batch strips [weight: ...] before masking and prompting
    captured_prompts.clear()
    batch_resp = await draft_batch(
        [BatchDraftItem(item_id="w1", skeleton=weighted_skeleton)],
        "prl",
        cfg,
        backend=_PromptCapturingBackend(cand_full),
        n=1,
        auto_redraft=False,
    )
    assert batch_resp.failed_items == 0
    assert len(captured_prompts) == 1
    assert "[weight:" not in captured_prompts[0]


@pytest.mark.asyncio
async def test_prose_reranker_penalizes_superlong_semicolon_cramming_and_preserves_tier0_order() -> None:
    from asr.validator import score_prose_quality

    # 1. Short idiomatic APS em-dash caveat must receive 0.0 cramming penalty
    short_emdash = (
        "Our finite-size DMRG scaling suggests---but does not prove---that "
        "the bulk gap stays nonzero for <MATH_1>."
    )
    _, _, _, _, pen_emdash = score_prose_quality(short_emdash, source_masked=short_emdash, word_ratio=1.0)
    assert pen_emdash == 0.0

    # 2. >40w steep slope & multi-semicolon clause cramming receive clear penalty vs crisp split prose
    crisp_3sent = (
        "We study the lattice model <MATH_1> on periodic rings of length <MATH_2>. "
        "The symmetry algebra fixes a projective phase between translation and duality. "
        "Consequently, any unique gapped symmetric ground state is forbidden in the thermodynamic limit."
    )
    crammed_mega = (
        "We study the lattice model <MATH_1> on periodic rings of length <MATH_2>; "
        "the symmetry algebra fixes a projective phase between translation and duality; "
        "consequently, any unique gapped symmetric ground state is strictly forbidden in the "
        "thermodynamic limit across all local perturbations."
    )
    _, _, _, _, pen_crisp = score_prose_quality(crisp_3sent, source_masked=crisp_3sent, word_ratio=1.0)
    max_sw_mega, _, _, _, pen_mega = score_prose_quality(crammed_mega, source_masked=crisp_3sent, word_ratio=1.0)
    assert pen_crisp == 0.0
    assert max_sw_mega == 41
    # 41 words with 2 semicolons: (41-32)*0.25 + (41-40)*0.25 + 0.75*(2-1) = 2.25 + 0.25 + 0.75 = 3.25
    assert pen_mega == pytest.approx(3.25)

    # Single semicolon in a >32w sentence triggers +0.50 cramming penalty
    long_one_semi = (
        "We study the lattice model <MATH_1> on periodic rings of length <MATH_2> under weak "
        "disorder; the symmetry algebra fixes a projective phase between translation and duality "
        "across every finite chain size in the thermodynamic limit."
    )
    max_sw_semi, _, _, _, pen_semi = score_prose_quality(
        long_one_semi, source_masked=long_one_semi, word_ratio=1.0
    )
    assert max_sw_semi == 35
    # (35-32)*0.25 + 0.50 = 1.25
    assert pen_semi == pytest.approx(1.25)

    # 3. GOOD_DRAFT_MASKED stays at 0.0 (no regression on adaptive_waves early-stop)
    m_skel = mask_text(SAMPLE_SKELETON).masked
    _, _, _, _, pen_good = score_prose_quality(GOOD_DRAFT_MASKED, source_masked=m_skel, word_ratio=1.05)
    assert pen_good == 0.0

    # 4. End-to-end Best-of-N ranking: crisp Tier-0 > crammed 2-short-paren Tier-0 > smoother drifting Tier-2
    cfg = load_config()
    skel = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: derivation] For even system size $L$, the multiplicity-free Hamiltonian $H$ "
        "preserves translation symmetry up to a boundary phase at fixed coupling $g$.\n"
    )
    orig = (
        "For even system size $L$, the multiplicity-free Hamiltonian $H$ preserves translation "
        "symmetry up to a boundary phase at fixed coupling $g$."
    )
    cand_t0_crisp = (
        "For even system size <MATH_1>, the multiplicity-free Hamiltonian <MATH_2> preserves "
        "translation symmetry up to a boundary phase at fixed coupling <MATH_3>."
    )
    cand_t0_two_parens = (
        "The multiplicity-free Hamiltonian <MATH_2> (for even <MATH_1>) preserves translation "
        "symmetry (up to a boundary phase) at fixed coupling <MATH_3>."
    )
    # Tier-2 smoother candidate drops `multiplicity-free`
    cand_t2_drifting = (
        "For even system size <MATH_1>, the Hamiltonian <MATH_2> preserves translation "
        "symmetry up to a boundary phase at fixed coupling <MATH_3>."
    )

    resp = await draft_paragraph(
        skel,
        "prl",
        cfg,
        backend=MockBackend([cand_t2_drifting, cand_t0_two_parens, cand_t0_crisp]),
        n=3,
        original=orig,
        auto_redraft=False,
    )
    assert [c.fidelity_tier for c in resp.candidates] == [0, 0, 2]
    assert resp.candidates[0].style_penalty < resp.candidates[1].style_penalty
    assert resp.candidates[1].style_penalty >= 1.60  # blocks premature adaptive_waves early-stop
    assert "(" not in resp.candidates[0].unmasked_text
    assert resp.candidates[2].needs_redraft is True


@pytest.mark.asyncio
async def test_draft_batch_slot_throttling_and_dynamic_llama_server_timeout() -> None:
    """P0-1 regression: 2-slot GPU defaults to concurrency=1, tightens wave_size on explicit
    higher concurrency so in-flight HTTP requests never exceed `parallel_slots`, and uses
    dynamic local `llama-server` read timeout >= 240s."""
    import asyncio
    import json

    import httpx

    from asr.backend import LlamaServerBackend, RawCandidate
    from asr.config import ServingConfig
    from asr.pipeline import BatchDraftItem, draft_batch

    # 1. Default ServingConfig & styles.yaml timeout relaxed to 240s; dynamic formula scales safely
    assert ServingConfig().timeout_seconds == 240.0
    cfg = load_config(apply_user_config=False)
    assert cfg.serving.timeout_seconds == 240.0

    backend_default = LlamaServerBackend(cfg.serving)
    assert backend_default.compute_request_timeout(192) == pytest.approx(240.0)
    assert backend_default.compute_request_timeout(640) == pytest.approx(384.0)
    assert backend_default.compute_request_timeout(768) == pytest.approx(460.8)
    assert backend_default.compute_request_timeout(200) >= 240.0

    # Even with a legacy 120s config, dynamic timeout respects >=180s floor and 0.6 * n_predict
    backend_legacy = LlamaServerBackend(ServingConfig(timeout_seconds=120.0))
    assert backend_legacy.compute_request_timeout(192) == pytest.approx(180.0)
    assert backend_legacy.compute_request_timeout(640) == pytest.approx(384.0)

    # Verify LlamaServerBackend.generate_candidates passes the dynamic timeout (>= 240s) to httpx client
    seen_timeouts: list[float] = []

    class _CountingAsyncTransport(httpx.AsyncBaseTransport):
        def __init__(self, response_text: str) -> None:
            self._response_text = response_text
            self.in_flight = 0
            self.max_in_flight = 0
            self.total_requests = 0

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.total_requests += 1
            try:
                await asyncio.sleep(0.02)
                return httpx.Response(
                    200,
                    json={"content": f"{self._response_text}<|end_paragraph|>"},
                )
            finally:
                self.in_flight -= 1

    short_skel = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- Introduce the spin Hamiltonian $H_0$ on a ring of length $L$.\n"
    )
    short_cand = "We introduce the spin Hamiltonian <MATH_1> on a ring of length <MATH_2>."

    cfg_2slot = cfg.model_copy(deep=True)
    cfg_2slot.serving.parallel_slots = 2
    cfg_2slot.serving.ctx_size = 2048

    transport_default = _CountingAsyncTransport(short_cand)
    llama_2slot = LlamaServerBackend(cfg_2slot.serving, transport=transport_default)
    orig_make_client = llama_2slot._make_client

    def _recording_make_client(*, timeout: float) -> httpx.AsyncClient:
        seen_timeouts.append(timeout)
        return orig_make_client(timeout=timeout)

    llama_2slot._make_client = _recording_make_client  # type: ignore[method-assign]

    items = [BatchDraftItem(item_id=f"p{i}", skeleton=short_skel) for i in range(4)]

    # 2. parallel_slots=2, wave_size=2, concurrency=None -> default concurrency == 1, peak HTTP <= 2
    resp_default = await draft_batch(
        items,
        "prl",
        cfg_2slot,
        backend=llama_2slot,
        n=4,
        concurrency=None,
        adaptive_waves=True,
        wave_size=2,
        auto_redraft=False,
    )
    assert resp_default.concurrency == 1
    assert resp_default.failed_items == 0
    assert resp_default.tier0_items == 4
    assert transport_default.max_in_flight <= 2
    assert seen_timeouts and all(t >= 240.0 for t in seen_timeouts)

    # 3. Explicit concurrency=2 on parallel_slots=2, wave_size=2 -> wave_size auto-tightens to 1,
    #    and total in-flight candidate requests NEVER exceed parallel_slots even without backend semaphore!
    long_skel = (
        "[ROLE] result\n"
        "[TRANSITION] Contrast with weak-coupling perturbation theory.\n"
        "[POINTS]\n"
        "- [rigor: derivation] Study non-invertible symmetries in strong-coupling regime $g \\gg \\Delta$ "
        "across a broad parameter window of local interactions and coupling strengths.\n"
        "- [rigor: numerical] Numerical evidence suggests correlation length $\\xi$ remains finite near 1.5\\,meV, "
        "consistent with earlier conjectures~\\cite{wen1990} and Eq.~\\eqref{eq:gap} across all measured chains.\n"
        "[CONDITIONS]\n"
        "- Assuming sufficiently large system size $L$ with open boundary conditions.\n"
        "[CAVEATS]\n"
        "- Finite-size numerical observation only; thermodynamic limit remains open.\n"
    )
    long_cand_clunky = (
        "In contrast to weak-coupling perturbation theory, we examine non-invertible symmetries in the "
        "strong-coupling regime <MATH_1> across a broad window of local interactions "
        "(which stays stable across every finite chain length examined in our numerical study). "
        "Assuming sufficiently large system size <MATH_3> with open boundary conditions, our numerical "
        "data suggest that the correlation length <MATH_2> remains finite near <NUM_1>, consistent with "
        "earlier conjectures <CITE_1> and Eq.~<REF_1> across all measured chains. This finite-size "
        "observation holds only numerically, and the thermodynamic limit remains open."
    )

    class _RawSlotProbeBackend:
        def __init__(self) -> None:
            self.in_flight_requests = 0
            self.max_in_flight_requests = 0
            self.recorded_ns: list[int] = []

        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=42, max_tokens_override=None
        ):
            cnt = n if n is not None else style.sampling.n
            self.recorded_ns.append(cnt)
            self.in_flight_requests += cnt
            self.max_in_flight_requests = max(self.max_in_flight_requests, self.in_flight_requests)
            try:
                await asyncio.sleep(0.02)
                return [RawCandidate(i, base_seed + i, long_cand_clunky, long_cand_clunky) for i in range(cnt)]
            finally:
                self.in_flight_requests -= cnt

    raw_probe = _RawSlotProbeBackend()
    long_items = [BatchDraftItem(item_id=f"L{i}", skeleton=long_skel) for i in range(3)]
    resp_explicit = await draft_batch(
        long_items,
        "prl",
        cfg_2slot,
        backend=raw_probe,
        n=4,
        concurrency=2,
        adaptive_waves=True,
        wave_size=2,
        auto_redraft=False,
        short_prose_threshold=10,
    )
    assert resp_explicit.concurrency == 2
    assert resp_explicit.failed_items == 0
    # Every call was tightened to wave_size=1, so 2 concurrent items x 1 req <= 2 slots (even across Wave 2!)
    assert raw_probe.recorded_ns and max(raw_probe.recorded_ns) == 1
    assert raw_probe.max_in_flight_requests <= 2

    # 4. Real LlamaServerBackend with concurrency=4 > parallel_slots=2 & adaptive_waves=False still obeys <= 2
    transport_over = _CountingAsyncTransport(short_cand)
    llama_over = LlamaServerBackend(cfg_2slot.serving, transport=transport_over)
    resp_over = await draft_batch(
        items,
        "prl",
        cfg_2slot,
        backend=llama_over,
        n=4,
        concurrency=4,
        adaptive_waves=False,
        wave_size=2,
        auto_redraft=False,
    )
    assert resp_over.concurrency == 2
    assert resp_over.failed_items == 0
    assert transport_over.max_in_flight <= 2
    assert json.loads(json.dumps(resp_over.to_dict()))["concurrency"] == 2


@pytest.mark.asyncio
async def test_pipeline_modality_predicates_project_locks_and_citation_binding_tiering() -> None:
    from asr.rules import ProjectRules

    cfg = load_config()
    rules = ProjectRules(
        locked_terms=["split property"],
        locked_predicates=[
            {
                "term": "factors through",
                "forms": ["factorization through"],
                "forbid_substitutes": ["depends on"],
            },
            {
                "term": "intertwines",
                "forms": [],
                "forbid_substitutes": ["connects"],
            },
        ],
    )
    orig = (
        r"The local map $\phi$ factors through $\mathcal{A}/\mathcal{I}$~\cite[Thm.~1.5]{bratteli1987}, "
        r"and the boundary phase $\theta$ need not cancel~\cite[Prop.~1.18]{fannes1992}."
    )
    skel = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        r"- [rigor: proof] The local map $\phi$ factors through $\mathcal{A}/\mathcal{I}$~\cite[Thm.~1.5]{bratteli1987}." "\n"
        r"- [rigor: proof] The boundary phase $\theta$ need not cancel~\cite[Prop.~1.18]{fannes1992}." "\n"
    )
    # Placeholders in `mask_text(skel)`:
    # <MATH_1> = $\phi$, <MATH_2> = $\mathcal{A}/\mathcal{I}$, <CITE_1> = \cite[Thm.~1.5]{bratteli1987},
    # <MATH_3> = $\theta$, <CITE_2> = \cite[Prop.~1.18]{fannes1992}
    cand_bad_modality = (
        "The local map <MATH_1> factors through <MATH_2>~<CITE_1>, "
        "and the boundary phase <MATH_3> no longer cancels~<CITE_2>."
    )
    cand_bad_cite_swap = (
        "The local map <MATH_1> factors through <MATH_2>~<CITE_2>, "
        "and the boundary phase <MATH_3> need not cancel~<CITE_1>."
    )
    cand_bad_predicate = (
        "The local map <MATH_1> depends on <MATH_2>~<CITE_1>, "
        "and the boundary phase <MATH_3> need not cancel~<CITE_2>."
    )
    cand_good_tier0 = (
        "The boundary phase <MATH_3> does not necessarily cancel~<CITE_2>, "
        "while the local map <MATH_1> admits a factorization through <MATH_2>~<CITE_1>."
    )

    backend = MockBackend(
        [cand_bad_modality, cand_bad_cite_swap, cand_bad_predicate, cand_good_tier0]
    )
    resp = await draft_paragraph(
        skel,
        "prl",
        cfg,
        backend=backend,
        n=4,
        original=orig,
        rules=rules,
        auto_redraft=False,
    )
    assert resp.tier0_count == 1
    assert len(resp.candidates) == 4
    # Faithful Tier-0 candidate (reordered clauses + legal weak paraphrase + inflected predicate) ranks #1!
    assert resp.candidates[0].fidelity_tier == 0
    assert resp.candidates[0].needs_redraft is False
    assert "does not necessarily cancel" in resp.candidates[0].unmasked_text

    # The 3 defective candidates are all demoted to Tier 2 with distinct drift alerts
    tier2_codes = [
        {a["code"] for a in c.drift_alerts if a["severity"] == "high"}
        for c in resp.candidates[1:]
    ]
    assert all(c.fidelity_tier == 2 and c.needs_redraft for c in resp.candidates[1:])
    assert any("NEGATION_SHIFT" in codes for codes in tier2_codes)
    assert any("ENTITY_BINDING_SHIFT" in codes for codes in tier2_codes)
    assert any("CONCEPT_SUBSTITUTION" in codes and "MISSING_LOCKED_TERM" in codes for codes in tier2_codes)

    # Source-scoping control: unrelated skeleton with the SAME rules achieves Tier 0 (0 FP)!
    unrel_skel = "[ROLE] result\n[POINTS]\n- [rigor: derivation] The gap $\\Delta$ scales linearly with $J$.\n"
    unrel_cand = "The gap <MATH_1> scales linearly with <MATH_2>."
    resp_unrel = await draft_paragraph(
        unrel_skel,
        "prl",
        cfg,
        backend=MockBackend([unrel_cand]),
        n=1,
        rules=rules,
        auto_redraft=False,
    )
    assert resp_unrel.tier0_count == 1
    assert resp_unrel.candidates[0].fidelity_tier == 0


@pytest.mark.asyncio
async def test_auto_redraft_and_inline_premises_preserve_weak_modality_and_inflections() -> None:
    from asr.postprocess import expand_predicate_inflections, inline_missing_premises_into_skeleton

    # 1. Equivalence-aware inlining: `need not` already satisfied by `does not necessarily` in [POINTS]
    # must NOT append a garbage `- [rigor: context] Specifically, need not.` bullet!
    skel_equiv = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        "- [rigor: proof] The boundary phase $\\theta$ does not necessarily cancel on fixed points.\n"
    )
    assert inline_missing_premises_into_skeleton(skel_equiv, ["need not"]) == skel_equiv

    # When genuinely absent from [POINTS], a bare weak-negation cue is formatted grammatically
    skel_absent = "[ROLE] derivation\n[POINTS]\n- [rigor: proof] The boundary phase $\\theta$ cancels.\n"
    inlined_absent = inline_missing_premises_into_skeleton(skel_absent, ["need not"])
    assert "Specifically, need not" not in inlined_absent
    assert "The relation need not hold." in inlined_absent

    # End-to-end auto_redraft Round 2 prompt stays uncorrupted when Round 1 drifts modality
    cfg = load_config()
    orig = r"The boundary phase $\theta$ need not cancel on fixed points."
    be = MockBackend(["The boundary phase <MATH_1> no longer cancels on fixed points."])
    resp = await draft_paragraph(
        skel_equiv,
        "prl",
        cfg,
        backend=be,
        n=1,
        original=orig,
        auto_redraft=True,
        max_redraft_rounds=1,
    )
    assert resp.redraft_rounds_run == 1
    assert len(be.calls) == 2
    assert "Specifically, need not" not in str(be.calls[1]["prompt"])

    # 2. English verb inflection fixes (`-ses`, irregular physics verbs, adverb reordering, active/passive)
    assert {"decomposed", "decomposing"} <= set(expand_predicate_inflections("decomposes"))
    assert {"imposed", "imposing"} <= set(expand_predicate_inflections("imposes"))
    assert {"went through", "going through"} <= set(expand_predicate_inflections("goes through"))
    assert {"lying in", "lay in"} <= set(expand_predicate_inflections("lies in"))
    assert {"led to", "leading to"} <= set(expand_predicate_inflections("leads to"))
    assert {"broken", "broke"} <= set(expand_predicate_inflections("breaks"))
    assert {"bound", "binding"} <= set(expand_predicate_inflections("binds"))
    assert {"embedded", "embedding"} <= set(expand_predicate_inflections("embeds"))
    assert {"proven", "proved"} <= set(expand_predicate_inflections("proves"))
    assert {"uniquely extends to", "unique extension to"} <= set(expand_predicate_inflections("extends uniquely to"))
    assert {"implements", "implementing"} <= set(expand_predicate_inflections("implemented by"))









