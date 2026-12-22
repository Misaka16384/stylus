"""Unit and integration tests for Stylus v5.5.0:
1. Comet 4.1 (`Comet-4.1-Prelude` & `Comet-4.1-Fugue`) metadata, URLs, SHA-256 checksums,
   and graceful legacy Comet 4.0 calibration fallback.
2. Unified skeleton placeholder multiplicity bounds across `masker`, `validator`, `audit`,
   and `postprocess` when `[CONDITIONS]` / `[CAVEATS]` / `[TRANSITION]` echo placeholders
   already present in `[POINTS]` or introduce exclusive placeholders.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from asr.audit import audit_draft
from asr.calibration import _resolve_probe_lora_paths
from asr.colab import DEFAULT_PRB_LORA_URL, DEFAULT_PRL_LORA_URL
from asr.config import load_config, resolve_default_config_path
from asr.masker import (
    diff_placeholder_bounds,
    expected_placeholder_bounds,
    split_skeleton_sections,
)
from asr.models_dl import (
    PRB_LORA_FILENAME,
    PRB_LORA_SHA256,
    PRL_LORA_FILENAME,
    PRL_LORA_SHA256,
)
from asr.postprocess import strip_trailing_prev_end_echo
from asr.validator import validate_candidate


# ---------------------------------------------------------------------------
# 1. Comet 4.1 Naming, Filenames, SHA-256 & Legacy Fallback
# ---------------------------------------------------------------------------


def test_comet_41_constants_urls_and_styles_yaml() -> None:
    assert PRL_LORA_FILENAME == "comet-4.1-prelude-f16.gguf"
    assert PRL_LORA_SHA256 == "3bc6727ba1c83d7b8b692484ec65a217d0bc8fefc2897fe78cc680aa964062d9"
    assert PRB_LORA_FILENAME == "comet-4.1-fugue-f16.gguf"
    assert PRB_LORA_SHA256 == "2091670f024f72249e70de2499cb8fcb51f793580b2736e16bd144f3cc912c07"

    assert DEFAULT_PRL_LORA_URL.endswith("/releases/download/v5.5.0/comet-4.1-prelude-f16.gguf")
    assert DEFAULT_PRB_LORA_URL.endswith("/releases/download/v5.5.0/comet-4.1-fugue-f16.gguf")

    cfg = load_config(resolve_default_config_path())
    assert "Comet-4.1-Prelude" in cfg.styles["prl"].display_name
    assert cfg.styles["prl"].lora_path == "models/loras/comet-4.1-prelude-f16.gguf"
    assert "Comet-4.1-Fugue" in cfg.styles["prb_prx"].display_name
    assert cfg.styles["prb_prx"].lora_path == "models/loras/comet-4.1-fugue-f16.gguf"


def test_calibration_resolve_default_loras_prefers_comet41_with_comet40_fallback(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base.gguf"
    base.write_bytes(b"base")
    loras = tmp_path / "loras"
    loras.mkdir()

    # Legacy Comet 4.0 fallback when Comet 4.1 is not yet downloaded
    old_prl = loras / "comet-4.0-L-12B-f16.gguf"
    old_prb = loras / "comet-4.0-B-12B-f16.gguf"
    old_prl.write_bytes(b"old-prl")
    old_prb.write_bytes(b"old-prb")
    assert _resolve_probe_lora_paths(base) == [old_prl, old_prb]

    # Once Comet 4.1 files exist, prefer Prelude + Fugue
    new_prl = loras / "comet-4.1-prelude-f16.gguf"
    new_prb = loras / "comet-4.1-fugue-f16.gguf"
    new_prl.write_bytes(b"new-prl")
    new_prb.write_bytes(b"new-prb")
    assert _resolve_probe_lora_paths(base) == [new_prl, new_prb]


# ---------------------------------------------------------------------------
# 2. Skeleton Placeholder Multiplicity Bounds (masker / validator / audit / postprocess)
# ---------------------------------------------------------------------------


def test_expected_placeholder_bounds_prose_vs_skeleton() -> None:
    # Plain prose keeps exact multiplicity (min == max)
    prose = "The operator <MATH_1> commutes with <MATH_1> and <MATH_2> in Ref. <CITE_1>."
    assert split_skeleton_sections(prose) is None
    lo, hi = expected_placeholder_bounds(prose)
    assert lo == Counter({"<MATH_1>": 2, "<MATH_2>": 1, "<CITE_1>": 1})
    assert hi == lo

    # Skeleton echoing <MATH_1> in [CONDITIONS] and <MATH_2> in [CAVEATS],
    # plus exclusive <MATH_3> (once) and <MATH_4> (twice) in [CONDITIONS]
    skeleton = (
        "[ROLE] body\n"
        "[TRANSITION] Continuing from <REF_1>.\n"
        "[POINTS]\n"
        "- [rigor: derivation] The bulk gap <MATH_1> controls decay of <MATH_2> and <MATH_2>.\n"
        "[CONDITIONS]\n"
        "- Holds when <MATH_1> is strictly positive and <MATH_3> is finite; <MATH_4> bounds <MATH_4>.\n"
        "[CAVEATS]\n"
        "- Corrections to <MATH_2> vanish exponentially.\n"
    )
    lo_s, hi_s = expected_placeholder_bounds(skeleton)
    assert lo_s == Counter(
        {
            "<MATH_1>": 1,
            "<MATH_2>": 2,
            "<MATH_3>": 1,
            "<MATH_4>": 1,
            "<REF_1>": 1,
        }
    )
    assert hi_s == Counter(
        {
            "<MATH_1>": 2,
            "<MATH_2>": 3,
            "<MATH_3>": 1,
            "<MATH_4>": 2,
            "<REF_1>": 1,
        }
    )

    # Merged candidate (uses <MATH_1> once, <MATH_2> twice, exclusive tokens once) passes
    miss, extra = diff_placeholder_bounds(
        Counter({"<MATH_1>": 1, "<MATH_2>": 2, "<MATH_3>": 1, "<MATH_4>": 1, "<REF_1>": 1}),
        lo_s,
        hi_s,
    )
    assert miss == [] and extra == []

    # Explicit restatement within upper bound also passes
    miss2, extra2 = diff_placeholder_bounds(
        Counter({"<MATH_1>": 2, "<MATH_2>": 3, "<MATH_3>": 1, "<MATH_4>": 2, "<REF_1>": 1}),
        lo_s,
        hi_s,
    )
    assert miss2 == [] and extra2 == []

    # Missing exclusive <MATH_3> or spamming <MATH_1> 3 times fails
    miss3, extra3 = diff_placeholder_bounds(
        Counter({"<MATH_1>": 3, "<MATH_2>": 2, "<MATH_4>": 1, "<REF_1>": 1}),
        lo_s,
        hi_s,
    )
    assert miss3 == ["<MATH_3>"]
    assert extra3 == ["<MATH_1>"]


def test_audit_draft_premasked_skeleton_conditions_echo_does_not_false_fail() -> None:
    skeleton = (
        "[ROLE] body\n"
        "[POINTS]\n"
        "- [rigor: derivation] The spectral gap <MATH_1> bounds the correlation length <MATH_2> in the thermodynamic limit.\n"
        "[CONDITIONS]\n"
        "- Valid whenever <MATH_1> remains strictly positive at fixed coupling <MATH_3>.\n"
    )

    # 1) Candidate naturally merges echoed <MATH_1> to 1 occurrence while preserving exclusive <MATH_3>
    cand_merged = (
        "At fixed coupling <MATH_3>, a strictly positive spectral gap <MATH_1> bounds "
        "the correlation length <MATH_2> in the thermodynamic limit."
    )
    rep_merged = audit_draft(skeleton, cand_merged, skeleton_text=skeleton)
    assert rep_merged.hard_passed, f"Unexpected hard_errors: {rep_merged.hard_errors}"
    assert rep_merged.entity_summary["math"]["missing"] == 0
    assert rep_merged.entity_summary["math"]["extra"] == 0

    # 2) Candidate explicitly mentions <MATH_1> twice (within [1, 2]) also passes
    cand_twice = (
        "Whenever <MATH_1> remains strictly positive at fixed coupling <MATH_3>, the spectral gap <MATH_1> "
        "bounds the correlation length <MATH_2> in the thermodynamic limit."
    )
    rep_twice = audit_draft(skeleton, cand_twice, skeleton_text=skeleton)
    assert rep_twice.hard_passed, f"Unexpected hard_errors: {rep_twice.hard_errors}"
    assert rep_twice.entity_summary["math"]["missing"] == 0
    assert rep_twice.entity_summary["math"]["extra"] == 0

    # 3) Candidate drops exclusive [CONDITIONS] token <MATH_3> -> must hard-fail
    cand_missing_excl = (
        "A strictly positive spectral gap <MATH_1> bounds the correlation length <MATH_2> "
        "in the thermodynamic limit."
    )
    rep_miss_excl = audit_draft(skeleton, cand_missing_excl, skeleton_text=skeleton)
    assert not rep_miss_excl.hard_passed
    assert any("missing_placeholders:<MATH_3>" in e for e in rep_miss_excl.hard_errors)

    # 4) Candidate spams <MATH_1> 3 times -> must hard-fail as extra_or_duplicated
    cand_spam = (
        "At fixed coupling <MATH_3>, the gap <MATH_1> satisfies <MATH_1> > 0 so <MATH_1> "
        "bounds the correlation length <MATH_2> in the thermodynamic limit."
    )
    rep_spam = audit_draft(skeleton, cand_spam, skeleton_text=skeleton)
    assert not rep_spam.hard_passed
    assert any("extra_or_duplicated_placeholders:<MATH_1>" in e for e in rep_spam.hard_errors)


def test_audit_draft_raw_latex_skeleton_conditions_echo() -> None:
    skeleton_raw = (
        "[ROLE] body\n"
        "[POINTS]\n"
        "- [rigor: derivation] The energy gap $\\Delta > 0$ controls exponential clustering of $G(r)$.\n"
        "[CONDITIONS]\n"
        "- Valid whenever $\\Delta > 0$ holds in the thermodynamic limit $L \\to \\infty$.\n"
    )
    cand_merged = (
        "In the thermodynamic limit $L \\to \\infty$, a nonzero energy gap $\\Delta > 0$ "
        "controls exponential clustering of $G(r)$."
    )
    rep_ok = audit_draft(skeleton_raw, cand_merged, skeleton_text=skeleton_raw)
    assert rep_ok.hard_passed, f"Unexpected hard_errors: {rep_ok.hard_errors}"
    assert rep_ok.entity_summary["math"]["missing"] == 0

    cand_missing_excl = "A nonzero energy gap $\\Delta > 0$ controls exponential clustering of $G(r)$."
    rep_miss = audit_draft(skeleton_raw, cand_missing_excl, skeleton_text=skeleton_raw)
    assert not rep_miss.hard_passed
    assert any(e.startswith("missing_math:") for e in rep_miss.hard_errors)


def test_validate_candidate_respects_skeleton_conditions_echo() -> None:
    skeleton = (
        "[ROLE] body\n"
        "[POINTS]\n"
        "- [rigor: derivation] The transfer matrix <MATH_1> exhibits a unique leading eigenvalue <MATH_2>.\n"
        "[CONDITIONS]\n"
        "- Assumes <MATH_1> is primitive at system size <MATH_3>.\n"
    )
    cand_merged = (
        "Assuming <MATH_1> is primitive at system size <MATH_3>, the transfer matrix "
        "exhibits a unique leading eigenvalue <MATH_2>."
    )
    rep1 = validate_candidate(skeleton, cand_merged)
    assert rep1.passed, f"Unexpected hard_errors: {rep1.hard_errors}"

    cand_twice = (
        "Assuming <MATH_1> is primitive at system size <MATH_3>, the transfer matrix <MATH_1> "
        "exhibits a unique leading eigenvalue <MATH_2>."
    )
    rep2 = validate_candidate(skeleton, cand_twice)
    assert rep2.passed, f"Unexpected hard_errors: {rep2.hard_errors}"

    cand_drop_excl = (
        "Assuming <MATH_1> is primitive, the transfer matrix exhibits a unique leading eigenvalue <MATH_2>."
    )
    rep3 = validate_candidate(skeleton, cand_drop_excl)
    assert not rep3.passed
    assert "missing_placeholders:<MATH_3>" in rep3.hard_errors


def test_strip_trailing_prev_end_echo_works_with_conditions_echo_placeholder() -> None:
    skeleton = (
        "[ROLE] body\n"
        "[POINTS]\n"
        "- [rigor: derivation] The correlator <MATH_1> decays exponentially with length <MATH_2>.\n"
        "[CONDITIONS]\n"
        "- Holds when <MATH_1> is evaluated in the gapped phase.\n"
    )
    prev_end = "We establish the exact algebraic identity across arbitrary local interactions."
    cand = (
        "In the gapped phase, the correlator <MATH_1> decays exponentially with length <MATH_2>. "
        "We establish the exact algebraic identity across arbitrary local interactions."
    )
    repaired, stripped = strip_trailing_prev_end_echo(cand, skeleton, prev_end=prev_end)
    assert stripped is True
    assert repaired == "In the gapped phase, the correlator <MATH_1> decays exponentially with length <MATH_2>."
