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
    "earlier conjectures <CITE_1> and Eq.~<REF_1>. The thermodynamic limit, however, remains open."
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
    assert "models/loras/comet-3.7-L-12B-f16.gguf,models/loras/comet-3.6-B-12B-f16.gguf" in cmd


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
async def test_draft_pipeline_style_first_ranks_crisp_repairable_ahead_of_clunky_clean() -> None:
    cfg = load_config()

    # Clunky but 100% placeholder-clean (heavy subordination, clumsy filler, AI-ism, 4-gram repeat)
    clunky_clean = (
        "It is worth noting that we delve into non-invertible symmetries in the strong-coupling "
        "regime <MATH_1>, which are a defining property of this phase when weak-coupling perturbation "
        "theory fails. Assuming sufficiently large system size <MATH_3>, our numerical data suggest "
        "that the correlation length <MATH_2> remains finite near <NUM_1> in a consistent manner "
        "with earlier conjectures <CITE_1> and Eq.~<REF_1> while the thermodynamic limit remains open."
    )
    # Crisp PRL voice with ONLY 1 minor missing placeholder (<REF_1>) — surgical repair beats clumsy prose!
    crisp_repairable = (
        "In contrast to weak-coupling perturbation theory, we examine non-invertible symmetries in the "
        "strong-coupling regime <MATH_1>. Assuming sufficiently large system size <MATH_3>, our numerical "
        "data suggest that the correlation length <MATH_2> remains finite near <NUM_1>, consistent with "
        "earlier conjectures <CITE_1>. The thermodynamic limit remains open."
    )

    backend = MockBackend([clunky_clean, crisp_repairable])
    resp = await draft_paragraph(SAMPLE_SKELETON, "prl", cfg, backend=backend, n=2, base_seed=7)

    assert resp.selection_mode == "style_first"
    assert resp.passed_count == 2
    assert resp.rejected_count == 0
    assert resp.clean_count == 1
    assert resp.repairable_count == 1
    assert resp.best_style_index == 0
    assert resp.best_clean_index == 1

    # Rank #0 is the crisp repairable candidate with all OTHER placeholders cleanly unmasked!
    top = resp.candidates[0]
    assert top.is_clean is False
    assert top.needs_repair is True
    assert any("missing_placeholders:<REF_1>" in r for r in top.repair_needed)
    assert r"$g \gg \Delta$" in top.unmasked_text
    assert r"\cite{wen1990}" in top.unmasked_text
    assert r"1.5\,meV" in top.unmasked_text

    # Rank #1 is the clunky clean candidate with higher style_penalty
    second = resp.candidates[1]
    assert second.is_clean is True
    assert second.needs_repair is False
    assert second.repair_needed == []
    assert top.style_penalty < second.style_penalty
    assert "STYLE-FIRST" in resp.agent_protocol_reminder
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
        "earlier work <CITE_1> and Eq.~<REF_1>. The thermodynamic limit remains open."
    )
    clunky_cand = (
        "It is worth noting that we delve into non-invertible symmetries at strong coupling <MATH_1> "
        "that are a defining property of this model. Assuming sufficiently large <MATH_3>, our numerical "
        "data suggest that <MATH_2> remains finite near <NUM_1> in a consistent manner with <CITE_1> "
        "and Eq.~<REF_1>."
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
                        f"<CITE_1> and Eq.~<REF_1>. The thermodynamic limit remains open."
                    ).replace(f" (seed {base_seed + idx})", "" if idx == 0 else " in this regime")
                else:
                    text = (
                        "In contrast to weak-coupling perturbation theory, we study non-invertible "
                        "symmetries in the strong-coupling regime <MATH_1>. Assuming sufficiently large "
                        "system size <MATH_3>, our numerical simulations suggest that the correlation "
                        "length <MATH_2> remains finite near <NUM_1>, in agreement with earlier "
                        "conjectures <CITE_1> and Eq.~<REF_1>. "
                        + ("The thermodynamic limit remains open." if idx == 0 else "The thermodynamic limit stays open.")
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



