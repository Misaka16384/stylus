"""Comprehensive unit tests for ASR v4.1 postprocessing, locked terms, style scoring, and repairability."""

from __future__ import annotations

import pytest

from asr.masker import mask_text, unmask_text
from asr.postprocess import (
    CandidateRepairability,
    PostprocessResult,
    StyleScore,
    apply_safe_auto_repairs,
    check_and_restore_locked_terms,
    classify_candidate_repairability,
    compute_style_score,
    count_adjacent_4gram_repeats,
    detect_placeholder_syntax_issues,
    extract_locked_terms,
)
from asr.validator import ValidationReport, validate_candidate


# ---------------------------------------------------------------------------
# 1. extract_locked_terms
# ---------------------------------------------------------------------------


def test_extract_locked_terms_inline_basic_dedup_and_order() -> None:
    skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- Derive the [[Lieb--Schultz--Mattis]] constraint for [[linear system size]] $L$.\n"
        "- Realize the [[C1S2]] phase, matching the [[Lieb--Schultz--Mattis]] bound.\n"
    )
    stripped, terms = extract_locked_terms(skeleton)

    assert terms == ["Lieb--Schultz--Mattis", "linear system size", "C1S2"]
    assert "[[" not in stripped
    assert "]]" not in stripped
    assert "Derive the Lieb--Schultz--Mattis constraint for linear system size $L$." in stripped
    assert "Realize the C1S2 phase, matching the Lieb--Schultz--Mattis bound." in stripped


def test_extract_locked_terms_preserves_math_and_ignores_empty() -> None:
    text = (
        "A [[stabilizer code]] with parameters $[[n, k, d]]$, "
        "display $$[[a, b]]$$, bracket \\[ [[c, d]] \\], inline \\([[e, f]]\\), "
        "and env \\begin{equation}[[x, y]]\\end{equation} ignores empty [[]] and [[   ]]."
    )
    stripped, terms = extract_locked_terms(text)

    assert terms == ["stabilizer code"]
    assert "A stabilizer code with parameters" in stripped
    assert "$[[n, k, d]]$" in stripped
    assert "$$[[a, b]]$$" in stripped
    assert "\\[ [[c, d]] \\]" in stripped
    assert "\\([[e, f]]\\)" in stripped
    assert "\\begin{equation}[[x, y]]\\end{equation}" in stripped
    assert "[[]]" in stripped
    assert "[[   ]]" in stripped


def test_extract_locked_terms_handles_escaped_dollar_and_padded_brackets() -> None:
    text = r"Cost is \$5 for [[ linear system size ]] and \$10 for [[C1S2]]."
    stripped, terms = extract_locked_terms(text)

    assert terms == ["linear system size", "C1S2"]
    assert stripped == r"Cost is \$5 for linear system size and \$10 for C1S2."


def test_extract_locked_terms_optional_section_block_at_end_and_middle() -> None:
    skeleton_end = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- Study [[Toric Code]] on a lattice of [[linear system size]] $L$.\n"
        "\n"
        "[LOCKED_TERMS]\n"
        "- Lieb--Schultz--Mattis\n"
        "- Toric Code\n"
        "- [[C1S2]]\n"
    )
    stripped_end, terms_end = extract_locked_terms(skeleton_end)

    assert terms_end == ["Toric Code", "linear system size", "Lieb--Schultz--Mattis", "C1S2"]
    assert "[LOCKED_TERMS]" not in stripped_end
    assert "Lieb--Schultz--Mattis" not in stripped_end
    assert stripped_end == (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- Study Toric Code on a lattice of linear system size $L$.\n"
    )

    skeleton_mid = (
        "[ROLE] result\n"
        "[LOCKED_TERMS]\n"
        "- Lieb--Schultz--Mattis\n"
        "- C1S2\n"
        "[POINTS]\n"
        "- Applies to [[Toric Code]] and [[C1S2]].\n"
    )
    stripped_mid, terms_mid = extract_locked_terms(skeleton_mid)

    assert terms_mid == ["Lieb--Schultz--Mattis", "C1S2", "Toric Code"]
    assert "[LOCKED_TERMS]" not in stripped_mid
    assert stripped_mid == (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- Applies to Toric Code and C1S2.\n"
    )


def test_extract_locked_terms_noop_when_no_markers() -> None:
    plain = "[ROLE] setup\n[POINTS]\n- Standard $H = -J \\sum_i Z_i Z_{i+1}$ chain."
    stripped, terms = extract_locked_terms(plain)
    assert stripped == plain
    assert terms == []


# ---------------------------------------------------------------------------
# 2. apply_safe_auto_repairs
# ---------------------------------------------------------------------------


def test_apply_safe_auto_repairs_dmath_spacing_preserves_punctuation() -> None:
    skeleton = "The Hamiltonian is <DMATH_1>, which defines the model <DMATH_2>."
    cand = "We write equation<DMATH_1>which leads to<DMATH_2>."
    repaired, tags = apply_safe_auto_repairs(cand, skeleton)

    assert repaired == "We write equation <DMATH_1> which leads to <DMATH_2>."
    assert tags == ["dmath_spacing"]

    # Punctuation directly after <DMATH_k> must remain intact with no tag fired
    clean_punct = "We write <DMATH_1>, <DMATH_2>; and <DMATH_3>."
    repaired_p, tags_p = apply_safe_auto_repairs(clean_punct, skeleton)
    assert repaired_p == clean_punct
    assert tags_p == []


def test_apply_safe_auto_repairs_latex_quote_balance_edge_cases() -> None:
    skeleton = "Discuss the ``MIT point'' and ``M\\\"obius'' strip."

    # Mismatched closing straight quote -> ''
    cand1 = 'Near the ``MIT point" we observe scaling.'
    rep1, tags1 = apply_safe_auto_repairs(cand1, skeleton)
    assert rep1 == "Near the ``MIT point'' we observe scaling."
    assert tags1 == ["latex_quote_balance"]

    # Must respect LaTeX umlauts \"o and single apostrophes inside quotes
    cand2 = 'The ``M\\"obius\'s strip" and ``second," remain clear.'
    rep2, tags2 = apply_safe_auto_repairs(cand2, skeleton)
    assert rep2 == "The ``M\\\"obius's strip'' and ``second,'' remain clear."
    assert tags2 == ["latex_quote_balance"]

    # Already-balanced ``...'' followed by unrelated straight quotes must NOT be corrupted
    cand3 = 'The ``first\'\' and "second" terms stay untouched.'
    rep3, tags3 = apply_safe_auto_repairs(cand3, skeleton)
    assert rep3 == cand3
    assert tags3 == []

    # Triple-backtick fences must not trigger quote repair
    cand4 = 'Code ```snippet" remains untouched.'
    rep4, tags4 = apply_safe_auto_repairs(cand4, skeleton)
    assert rep4 == cand4
    assert tags4 == []


def test_apply_safe_auto_repairs_eqref_parens_respects_skeleton() -> None:
    # Skeleton has Eq.~(<REF_1>) and (<REF_2>) (from \ref), plus bare Eq.~<REF_3> (from \eqref)
    skeleton = "From Eq.~(<REF_1>), (<REF_2>), and Eq.~<REF_3>, we obtain the bound."
    cand = "By Eq.~<REF_1>, Eq. <REF_2>, and Eq.~<REF_3>, the bound follows."

    repaired, tags = apply_safe_auto_repairs(cand, skeleton)
    assert repaired == "By Eq.~(<REF_1>), Eq. (<REF_2>), and Eq.~<REF_3>, the bound follows."
    assert tags == ["eqref_parens"]

    # Inside parenthetical clause `(see Eq.~<REF_1>)` -> `(see Eq.~(<REF_1>))`
    cand_nested = "The gap closes (see Eq.~<REF_1>)."
    repaired_nested, tags_nested = apply_safe_auto_repairs(cand_nested, skeleton)
    assert repaired_nested == "The gap closes (see Eq.~(<REF_1>))."
    assert tags_nested == ["eqref_parens"]

    # When skeleton does NOT parenthesize <REF_3> (i.e. \eqref), no repair is applied
    cand_eqref = "By Eq.~<REF_3>, the bound follows."
    repaired_eq, tags_eq = apply_safe_auto_repairs(cand_eqref, skeleton)
    assert repaired_eq == cand_eqref
    assert tags_eq == []


def test_apply_safe_auto_repairs_combined_repairs() -> None:
    skeleton = "Using Eq.~(<REF_1>), we obtain <DMATH_1> at the ``MIT point''."
    cand = 'Using Eq.~<REF_1>, we get<DMATH_1>near the ``MIT point".'
    repaired, tags = apply_safe_auto_repairs(cand, skeleton)

    assert repaired == "Using Eq.~(<REF_1>), we get <DMATH_1> near the ``MIT point''."
    assert tags == ["dmath_spacing", "latex_quote_balance", "eqref_parens"]


# ---------------------------------------------------------------------------
# 3. detect_placeholder_syntax_issues
# ---------------------------------------------------------------------------


def test_detect_placeholder_syntax_issues_dmath_as_ref() -> None:
    skeleton = "The Hamiltonian <DMATH_1> obeys <DMATH_2>."

    assert detect_placeholder_syntax_issues("As shown in Eq.~(<DMATH_1>).", skeleton) == [
        "dmath_as_ref:<DMATH_1>"
    ]
    assert detect_placeholder_syntax_issues("As shown in Eq. (<DMATH_1>).", skeleton) == [
        "dmath_as_ref:<DMATH_1>"
    ]
    assert detect_placeholder_syntax_issues("From Eqs.~(<DMATH_1>) and (<DMATH_2>).", skeleton) == [
        "dmath_as_ref:<DMATH_1>",
        "dmath_as_ref:<DMATH_2>",
    ]
    assert detect_placeholder_syntax_issues("From (<DMATH_1>) and Eq.~<DMATH_2>.", skeleton) == [
        "dmath_as_ref:<DMATH_1>",
        "dmath_as_ref:<DMATH_2>",
    ]

    # Legitimate display math usage (including inside a prose parenthetical) must NOT trigger
    clean = "The Hamiltonian <DMATH_1> (where <DMATH_2> fixes the normalization) is gapped."
    assert detect_placeholder_syntax_issues(clean, skeleton) == []


def test_detect_placeholder_syntax_issues_bare_ref_parens() -> None:
    skel_paren = "Compare Eq.~(<REF_1>) and (<REF_2>) with Eq.~<REF_3>."

    # Before auto-repair: bare Eq.~<REF_1> flagged; bare Eq.~<REF_3> (from \eqref) NOT flagged
    issues = detect_placeholder_syntax_issues(
        "Compare Eq.~<REF_1>, Eq.~(<REF_2>), and Eq.~<REF_3>.",
        skel_paren,
    )
    assert issues == ["bare_ref_parens:<REF_1>"]

    # After auto-repair, Eq.~<REF_1> becomes clean
    repaired, tags = apply_safe_auto_repairs(
        "Compare Eq.~<REF_1>, Eq.~(<REF_2>), and Eq.~<REF_3>.",
        skel_paren,
    )
    assert tags == ["eqref_parens"]
    assert detect_placeholder_syntax_issues(repaired, skel_paren) == []

    # Unparenthesized ref remaining after auto-repair (e.g. `Eqs.~(<REF_1>) and <REF_2>`) stays flagged
    repaired2, _ = apply_safe_auto_repairs("Compare Eqs.~<REF_1> and <REF_2>.", skel_paren)
    assert repaired2 == "Compare Eqs.~(<REF_1>) and <REF_2>."
    assert detect_placeholder_syntax_issues(repaired2, skel_paren) == ["bare_ref_parens:<REF_2>"]


# ---------------------------------------------------------------------------
# 4. check_and_restore_locked_terms
# ---------------------------------------------------------------------------


def test_check_and_restore_locked_terms_hyphens_and_casing() -> None:
    text = (
        "By the Lieb-Schultz-Mattis theorem and Lieb–Schultz–Mattis anomaly, "
        "the toric code realizes phase c1s2."
    )
    locked = ["Lieb--Schultz--Mattis", "Toric Code", "C1S2", "missing phase"]

    restored, missing, applied = check_and_restore_locked_terms(text, locked)

    assert restored == (
        "By the Lieb--Schultz--Mattis theorem and Lieb--Schultz--Mattis anomaly, "
        "the Toric Code realizes phase C1S2."
    )
    assert missing == ["missing phase"]
    assert applied == [
        "Lieb-Schultz-Mattis->Lieb--Schultz--Mattis",
        "Lieb–Schultz–Mattis->Lieb--Schultz--Mattis",
        "toric code->Toric Code",
        "c1s2->C1S2",
    ]


def test_check_and_restore_locked_terms_sentence_initial_capitalization() -> None:
    text = (
        "Linear system size governs the gap. "
        "We vary the Linear System Size in Eq. (1). "
        "Linear System Size also controls finite-size drift. "
        "See Eq. Linear system size in the text. "
        "Short-range entanglement persists."
    )
    locked = ["linear system size", "short--range entanglement"]

    restored, missing, applied = check_and_restore_locked_terms(text, locked)

    assert missing == []
    assert restored == (
        "Linear system size governs the gap. "
        "We vary the linear system size in Eq. (1). "
        "Linear system size also controls finite-size drift. "
        "See Eq. linear system size in the text. "
        "Short--range entanglement persists."
    )
    assert applied == [
        "Linear System Size->linear system size",
        "Linear System Size->Linear system size",
        "Linear system size->linear system size",
        "Short-range entanglement->Short--range entanglement",
    ]


def test_check_and_restore_locked_terms_skips_math_and_latex_commands() -> None:
    text = (
        r"Inside math $H_{\text{toric code}} + \text{C1S2}$ and \[ \text{Lieb-Schultz-Mattis} \] "
        r"and \begin{equation} \text{toric code} \end{equation}, "
        r"as well as \cite{lieb-schultz-mattis}, \label{sec:toric-code}, and \toriccode, "
        r"nothing is touched; in prose \emph{toric code} IS restored."
    )
    locked = ["Toric Code", "Lieb--Schultz--Mattis", "C1S2"]

    restored, missing, applied = check_and_restore_locked_terms(text, locked)

    # Only `toric code` appeared in prose (inside \emph{...}); the other two appeared ONLY in math/cite
    assert missing == ["Lieb--Schultz--Mattis", "C1S2"]
    assert applied == ["toric code->Toric Code"]
    assert r"$H_{\text{toric code}} + \text{C1S2}$" in restored
    assert r"\[ \text{Lieb-Schultz-Mattis} \]" in restored
    assert r"\begin{equation} \text{toric code} \end{equation}" in restored
    assert r"\cite{lieb-schultz-mattis}" in restored
    assert r"\label{sec:toric-code}" in restored
    assert r"\toriccode" in restored
    assert r"\emph{Toric Code}" in restored


def test_check_and_restore_locked_terms_word_boundaries_and_overlaps() -> None:
    text = "The limit admits no MIT-like transition in the twisted toric code."
    locked = ["MIT", "Toric Code", "twisted Toric Code"]

    restored, missing, applied = check_and_restore_locked_terms(text, locked)

    assert missing == []
    # `limit` and `admits` are untouched; longest-first overlap restores `twisted Toric Code` cleanly
    assert restored == "The limit admits no MIT-like transition in the twisted Toric Code."
    assert applied == ["twisted toric code->twisted Toric Code"]


# ---------------------------------------------------------------------------
# 5. count_adjacent_4gram_repeats
# ---------------------------------------------------------------------------


def test_count_adjacent_4gram_repeats_catches_echoes_and_ignores_non_adjacent() -> None:
    echo_text = (
        "In the strong coupling regime <MATH_1> produces a gapped ground state. "
        "In the strong coupling regime <MATH_2> suppresses local excitations. "
        "Finally, numerical data confirm the scaling exponent <NUM_1>."
    )
    assert count_adjacent_4gram_repeats(echo_text) == 1

    # Chain of 2 consecutive echoing pairs -> count = 2
    chain_text = (
        "We analyze the ground state energy for $L = 8$. "
        "We analyze the ground state energy using \\emph{exact diagonalization}. "
        "By exact diagonalization we confirm the ground state energy converges."
    )
    assert count_adjacent_4gram_repeats(chain_text) == 2

    # Non-adjacent match only (sent 0 and sent 2 match, sent 1 differs) -> count = 0
    non_adjacent = (
        "In the strong coupling regime the gap opens. "
        "Numerical simulations verify convergence across lattice sizes. "
        "In the strong coupling regime correlations decay exponentially."
    )
    assert count_adjacent_4gram_repeats(non_adjacent) == 0

    # Abbreviations like Eq. and Fig. do not create bogus sentence splits
    abbr_text = "As shown in Eq.~<REF_1> and Fig.~<REF_2>, the correlation length remains finite."
    assert count_adjacent_4gram_repeats(abbr_text) == 0
    assert count_adjacent_4gram_repeats("") == 0


# ---------------------------------------------------------------------------
# 6. compute_style_score
# ---------------------------------------------------------------------------


def test_compute_style_score_formula_and_excludes_ref_parentheses() -> None:
    # 4 equation references with parentheses must NOT trigger R7_parenthetical_clutter!
    unmasked_refs = (
        r"From Eq.~(\ref{eq:1}), Eq.~(\ref{eq:2}), Eq.~(\ref{eq:3}), and Eq.~(\ref{eq:4}), "
        r"we establish the phase boundary cleanly."
    )
    masked_refs = mask_text(unmasked_refs).masked
    report_clean = ValidationReport(passed=True, prose_penalty=1.25, warnings=[], word_ratio=1.0)

    score, adj_rep, long_paren = compute_style_score(masked_refs, unmasked_refs, report_clean)
    assert adj_rep == 0
    assert long_paren == 0
    assert score == pytest.approx(1.25)

    # Combine prose_penalty (1.0) + 1 adj_4gram (0.35) + 2 AI-isms (1.20) + 1 long paren (1.50) = 4.05
    unmasked_noisy = (
        "In the strong coupling limit we find a unique ground state "
        "(which remains stable across all odd lattice sizes in the thermodynamic limit). "
        "In the strong coupling limit correlations decay exponentially."
    )
    masked_noisy = mask_text(unmasked_noisy).masked
    report_noisy = ValidationReport(
        passed=True,
        prose_penalty=1.0,
        warnings=["residual_ai_isms:delve,tapestry", "certainty_inflation_check:prove"],
        word_ratio=1.05,
    )

    score2, adj_rep2, long_paren2 = compute_style_score(masked_noisy, unmasked_noisy, report_noisy)
    assert adj_rep2 == 1
    assert long_paren2 == 1
    assert score2 == pytest.approx(4.05)


def test_compute_style_score_counts_real_parenthetical_clutter() -> None:
    unmasked_clutter = (
        "We test phase (a), phase (b), phase (c), and phase (d) across the coupling plane."
    )
    report = ValidationReport(passed=True, prose_penalty=0.5, warnings=[], word_ratio=1.0)

    score, adj_rep, long_paren = compute_style_score(unmasked_clutter, unmasked_clutter, report)
    assert adj_rep == 0
    assert long_paren == 1  # R7_parenthetical_clutter
    assert score == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 7. classify_candidate_repairability
# ---------------------------------------------------------------------------


def test_classify_candidate_repairability_clean_vs_minor_vs_catastrophic() -> None:
    # Completely clean
    clean_rep = ValidationReport(passed=True, word_ratio=1.08)
    assert classify_candidate_repairability(clean_rep, [], []) == (False, True, [])

    # Minor repairable: 2 missing + 1 extra = 3 placeholder errors (<= 3), plus missing term & syntax issue
    minor_rep = ValidationReport(
        passed=False,
        hard_errors=[
            "missing_placeholders:<MATH_1>,<CITE_1>",
            "extra_or_duplicated_placeholders:<REF_1>",
        ],
        word_ratio=0.95,
    )
    is_cat, is_clean, repairs = classify_candidate_repairability(
        minor_rep,
        locked_missing=["C1S2"],
        syntax_issues=["dmath_as_ref:<DMATH_1>"],
    )
    assert is_cat is False
    assert is_clean is False
    assert repairs == [
        "missing_placeholders:<MATH_1>,<CITE_1>",
        "extra_or_duplicated_placeholders:<REF_1>",
        "missing_locked_term:C1S2",
        "dmath_as_ref:<DMATH_1>",
    ]

    # Catastrophic: 4 placeholder errors (> 3)
    ph4_rep = ValidationReport(
        passed=False,
        hard_errors=[
            "missing_placeholders:<MATH_1>,<MATH_2>,<CITE_1>",
            "extra_or_duplicated_placeholders:<REF_1>",
        ],
        word_ratio=1.0,
    )
    is_cat_4, is_clean_4, _ = classify_candidate_repairability(ph4_rep, [], [])
    assert is_cat_4 is True
    assert is_clean_4 is False


@pytest.mark.parametrize(
    "report",
    [
        ValidationReport(passed=False, hard_errors=["empty_output"], word_ratio=0.0),
        ValidationReport(passed=False, hard_errors=["multi_paragraph_output"], word_ratio=1.0),
        ValidationReport(passed=False, hard_errors=["unexpected_paragraph_split:2"], word_ratio=1.0),
        ValidationReport(passed=False, hard_errors=["template_leak"], word_ratio=1.0),
        ValidationReport(passed=False, hard_errors=["chat_or_think_leakage"], word_ratio=1.0),
        ValidationReport(passed=False, hard_errors=["ir_tag_leakage"], word_ratio=1.0),
        ValidationReport(passed=False, hard_errors=["markdown_list_or_heading_injection"], word_ratio=1.0),
        ValidationReport(passed=False, hard_errors=["too_short:ratio=0.35<0.65"], word_ratio=0.35),
        ValidationReport(passed=False, hard_errors=["too_long:ratio=3.80>2.60"], word_ratio=3.80),
        ValidationReport(passed=False, source_word_count=25, candidate_word_count=0, word_ratio=0.0),
    ],
)
def test_classify_candidate_repairability_catastrophic_triggers(report: ValidationReport) -> None:
    is_cat, is_clean, _ = classify_candidate_repairability(report, [], [])
    assert is_cat is True
    assert is_clean is False


def test_classify_candidate_repairability_word_ratio_boundaries() -> None:
    # Inclusive boundaries [0.40, 3.50] are NOT catastrophic
    low_ok = ValidationReport(passed=False, hard_errors=["too_short:ratio=0.40<0.65"], word_ratio=0.40)
    is_cat_low, is_clean_low, repairs_low = classify_candidate_repairability(low_ok, [], [])
    assert is_cat_low is False
    assert is_clean_low is False
    assert repairs_low == ["too_short:ratio=0.40<0.65"]

    high_ok = ValidationReport(passed=False, hard_errors=["too_long:ratio=3.50>2.60"], word_ratio=3.50)
    is_cat_high, is_clean_high, repairs_high = classify_candidate_repairability(high_ok, [], [])
    assert is_cat_high is False
    assert is_clean_high is False
    assert repairs_high == ["too_long:ratio=3.50>2.60"]

    # Default zero word_ratio on synthetic ValidationReport(passed=True) is not falsely catastrophic
    assert classify_candidate_repairability(ValidationReport(passed=True), [], []) == (False, True, [])


# ---------------------------------------------------------------------------
# 8. End-to-end integration with masker + validator + dataclasses
# ---------------------------------------------------------------------------


def test_end_to_end_v41_postprocess_flow_and_dataclasses() -> None:
    raw_skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- The [[Lieb--Schultz--Mattis]] theorem constrains the [[Toric Code]] at [[linear system size]] $L$ "
        "via Eq.~(\\ref{eq:lsm}) and \\begin{equation}H = -J \\sum_i Z_i Z_{i+1}.\\end{equation}\n"
        "- Near the ``MIT point'', code $[[n, k, d]]$ exhibits a gapped phase.\n"
        "[LOCKED_TERMS]\n"
        "- C1S2\n"
    )

    stripped_skeleton, locked_terms = extract_locked_terms(raw_skeleton)
    assert locked_terms == ["Lieb--Schultz--Mattis", "Toric Code", "linear system size", "C1S2"]
    assert "$[[n, k, d]]$" in stripped_skeleton
    assert "[LOCKED_TERMS]" not in stripped_skeleton

    mask_res = mask_text(stripped_skeleton, mask_numbers=True, preserve_comments=True)

    # Simulated 12B LoRA output with minor mechanical glitches (glued DMATH, straight quote,
    # dropped Eq. parens, hyphen/case drift on locked terms, and 1 missing locked term `C1S2`)
    raw_cand_masked = (
        'Linear system size <MATH_1> enters the Lieb-Schultz-Mattis constraint for the toric code '
        'through Eq.~<REF_1> and equation<DMATH_1>which holds near the ``MIT point" for code <MATH_2>.'
    )

    repaired_masked, auto_tags = apply_safe_auto_repairs(raw_cand_masked, mask_res.masked)
    assert auto_tags == ["dmath_spacing", "latex_quote_balance", "eqref_parens"]

    syntax_issues = detect_placeholder_syntax_issues(repaired_masked, mask_res.masked)
    assert syntax_issues == []

    report = validate_candidate(mask_res.masked, repaired_masked)
    assert report.passed

    unmasked = unmask_text(repaired_masked, mask_res.mapping, strict=True)
    restored, missing_terms, restorations = check_and_restore_locked_terms(unmasked, locked_terms)

    assert "Linear system size $L$" in restored
    assert "Lieb--Schultz--Mattis" in restored
    assert "Toric Code" in restored
    assert "Eq.~(\\ref{eq:lsm})" in restored
    assert "``MIT point''" in restored
    assert "$[[n, k, d]]$" in restored
    assert missing_terms == ["C1S2"]
    assert "Lieb-Schultz-Mattis->Lieb--Schultz--Mattis" in restorations
    assert "toric code->Toric Code" in restorations

    style_pen, adj_4g, long_p = compute_style_score(repaired_masked, restored, report)
    is_cat, is_clean, repairs = classify_candidate_repairability(report, missing_terms, syntax_issues)

    assert is_cat is False
    assert is_clean is False
    assert repairs == ["missing_locked_term:C1S2"]
    assert adj_4g == 0
    assert long_p == 0

    # Verify dataclasses serialize cleanly
    score_obj = StyleScore(style_penalty=style_pen, adj_4gram_repeats=adj_4g, long_paren_count=long_p)
    rep_obj = CandidateRepairability(is_catastrophic=is_cat, is_clean=is_clean, repair_needed=repairs)
    res_obj = PostprocessResult(
        repaired_masked=repaired_masked,
        auto_repairs_applied=auto_tags,
        syntax_issues=syntax_issues,
        restored_unmasked=restored,
        missing_locked_terms=missing_terms,
        canonical_restorations=restorations,
        style_penalty=style_pen,
        adj_4gram_repeats=adj_4g,
        long_paren_count=long_p,
        is_catastrophic=is_cat,
        is_clean=is_clean,
        repair_needed=repairs,
    )
    assert score_obj.to_dict()["style_penalty"] == style_pen
    assert rep_obj.to_dict()["repair_needed"] == ["missing_locked_term:C1S2"]
    assert res_obj.to_dict()["auto_repairs_applied"] == auto_tags


def test_edge_cases_crlf_special_terms_display_sentence_start_and_quoted_ngrams() -> None:
    # CRLF `[LOCKED_TERMS]` at EOF without trailing newline leaves no dangling `\r`
    crlf_skel = "[POINTS]\r\n- Study [[(2+1)D]] [[U(1)]] gauge theory.\r\n[LOCKED_TERMS]\r\n- C1S2"
    stripped, terms = extract_locked_terms(crlf_skel)
    assert terms == ["(2+1)D", "U(1)", "C1S2"]
    assert stripped == "[POINTS]\r\n- Study (2+1)D U(1) gauge theory."
    assert not stripped.endswith("\r")

    # Special-char locked terms & sentence start after period-terminated display math
    text = (
        r"We define \begin{equation} H = 0. \end{equation}"
        "\nLinear system size enters SU(1) and u(1) in (2+1)d lattices."
    )
    restored, missing, applied = check_and_restore_locked_terms(
        text, ["linear system size", "U(1)", "(2+1)D"]
    )
    assert missing == []
    assert "Linear system size enters SU(1) and U(1) in (2+1)D lattices." in restored
    assert applied == ["u(1)->U(1)", "(2+1)d->(2+1)D"]

    # Closing quote / paren after period still splits sentences for adjacent 4-gram check
    quoted_echo = (
        "We call this the strong coupling fixed point.'' "
        "Near the strong coupling fixed point correlations decay."
    )
    assert count_adjacent_4gram_repeats(quoted_echo) == 1

    # Multi-ref parentheticals like `(\ref{eq:1}, \ref{eq:2})` excluded from clutter count
    multi_ref_text = (
        r"By Eqs.~(\ref{eq:1}, \ref{eq:2}), (\ref{eq:3}--\ref{eq:4}), "
        r"(\ref{eq:5}), and (\ref{eq:6}), the gap stays open."
    )
    rep = ValidationReport(passed=True, prose_penalty=0.0, warnings=[], word_ratio=1.0)
    score, adj_rep, long_paren = compute_style_score(multi_ref_text, multi_ref_text, rep)
    assert adj_rep == 0
    assert long_paren == 0
    assert score == 0.0


def test_check_and_restore_locked_terms_sentence_start_with_latex_comments() -> None:
    # 1. Leading comment line before paragraph start -> preserves sentence-initial capital
    leading = "% header comment\nLinear system size governs the scaling."
    res_lead, miss_lead, app_lead = check_and_restore_locked_terms(leading, ["linear system size"])
    assert miss_lead == []
    assert res_lead == leading
    assert app_lead == []

    # 2. Inline comment after sentence-ending period (incl. CRLF & multi-line comments)
    inline = (
        "First sentence. % inline note\n"
        "Linear system size sets the cutoff.\r\n"
        "% full-line note 1\r\n"
        "  % indented full-line note 2\r\n"
        "Linear system size also controls finite-size drift."
    )
    res_inl, miss_inl, app_inl = check_and_restore_locked_terms(inline, ["linear system size"])
    assert miss_inl == []
    assert res_inl == inline
    assert app_inl == []

    # 3. Escaped `\%` is NOT a comment: mid-sentence after `50\%` stays lowercase,
    #    while `50\%. % note` ends the sentence and preserves sentence-initial capital.
    escaped_pct = (
        r"We reach 50\% Linear system size here. "
        "We reach 50\\%. % real comment\n"
        "Linear system size persists."
    )
    res_pct, miss_pct, app_pct = check_and_restore_locked_terms(escaped_pct, ["linear system size"])
    assert miss_pct == []
    assert res_pct == (
        r"We reach 50\% linear system size here. "
        "We reach 50\\%. % real comment\n"
        "Linear system size persists."
    )
    assert app_pct == ["Linear system size->linear system size"]

    # 4. Mid-sentence comment line (`\n% note\n`) must NOT fabricate a paragraph break
    mid_comment = "We vary the\n% internal TODO\nLinear system size in our simulations."
    res_mid, miss_mid, app_mid = check_and_restore_locked_terms(mid_comment, ["linear system size"])
    assert miss_mid == []
    assert res_mid == "We vary the\n% internal TODO\nlinear system size in our simulations."
    assert app_mid == ["Linear system size->linear system size"]


# ---------------------------------------------------------------------------
# 9. v4.3 Postprocessing: check_forbidden_terms, drift/forbidden repairability,
#    and inline_missing_premises_into_skeleton
# ---------------------------------------------------------------------------


def test_check_forbidden_terms_respects_boundaries_and_protected_spans() -> None:
    from asr.postprocess import check_forbidden_terms

    text = (
        r"We compute the bulk gap using a benchmark in \emph{minima} space, "
        r"while $E_{\text{pipeline}} + \text{protocol}$ and \cite{protocol2024} "
        r"and \label{sec:pipeline} and % certif comment"
        "\nremain protected; non-local terms are also checked."
    )
    hits = check_forbidden_terms(
        text,
        ["Bulk Gap", "benchmark", "minima", "pipeline", "protocol", "certif", "non--local", "bench"],
    )
    # `bench` must NOT match `benchmark` (boundary-aware); `pipeline`/`protocol`/`certif` only inside math/cite/label/comment
    assert hits == ["Bulk Gap", "benchmark", "minima", "non--local"]
    assert check_forbidden_terms(text, []) == []
    assert check_forbidden_terms("", ["benchmark"]) == []


def test_classify_candidate_repairability_with_high_drift_and_forbidden_hits() -> None:
    clean_rep = ValidationReport(passed=True, word_ratio=1.05)

    # Backward-compatible 3-arg call remains clean
    assert classify_candidate_repairability(clean_rep, [], []) == (False, True, [])

    # High-drift alerts and forbidden hits demote is_clean and populate repair_needed
    is_cat, is_clean, repairs = classify_candidate_repairability(
        clean_rep,
        [],
        [],
        high_drift_alerts=["NEGATION_SHIFT", "drift:DROPPED_CONDITION", "NEGATION_SHIFT"],
        forbidden_hits=["bulk gap", "forbidden_term:minima"],
    )
    assert is_cat is False
    assert is_clean is False
    assert repairs == [
        "drift:NEGATION_SHIFT",
        "drift:DROPPED_CONDITION",
        "forbidden_term:bulk gap",
        "forbidden_term:minima",
    ]


def test_inline_missing_premises_promotes_conditions_without_duplicating_math() -> None:
    from asr.masker import extract_placeholders
    from asr.postprocess import inline_missing_premises_into_skeleton

    skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: derivation] The $\\tau$-invariant Hamiltonian exhibits a ground-state multiplet.\n"
        "[CONDITIONS]\n"
        "- Assuming $N \\mid L$ and $L > 2m + 2$.\n"
        "- Periodic boundary conditions.\n"
    )
    orig_ph = extract_placeholders(mask_text(skeleton).masked)

    updated = inline_missing_premises_into_skeleton(
        skeleton,
        ["$N \\mid L$", "$L > 2m + 2$"],
    )
    # Promoted bullet sits under [POINTS] with [rigor: context], removed from [CONDITIONS],
    # while remaining [CONDITIONS] bullet stays intact and placeholder count is strictly conserved!
    assert "- [rigor: context] Assuming $N \\mid L$ and $L > 2m + 2$." in updated
    assert "[CONDITIONS]\n- Periodic boundary conditions." in updated
    assert updated.count("$N \\mid L$") == 1
    assert updated.count("$L > 2m + 2$") == 1
    assert len(extract_placeholders(mask_text(updated).masked)) == len(orig_ph)

    # Promoting the remaining condition removes the empty [CONDITIONS] header cleanly
    updated2 = inline_missing_premises_into_skeleton(updated, ["Periodic boundary conditions"])
    assert "[CONDITIONS]" not in updated2
    assert "- [rigor: context] Periodic boundary conditions." in updated2

    # Idempotency: calling again with already-inlined premises makes no duplicate edits
    assert inline_missing_premises_into_skeleton(updated2, ["$N \\mid L$", "Periodic boundary conditions"]) == updated2


def test_inline_missing_premises_adds_absent_items_and_avoids_duplicate_existing_math() -> None:
    from asr.postprocess import inline_missing_premises_into_skeleton

    skeleton = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: numerical] We compute the excitation energy $E_{\\mathrm{QP}}(0)$ across system sizes.\n"
    )
    updated = inline_missing_premises_into_skeleton(
        skeleton,
        [
            "single-quasiparticle variational excitation upper bound $E_{\\mathrm{QP}}(0)$",
            "multiplicity-free",
            "$N \\mid L$",
        ],
    )
    # $E_{\mathrm{QP}}(0)$ must NEVER be duplicated!
    assert updated.count(r"$E_{\mathrm{QP}}(0)$") == 1
    # Missing prose qualifier was folded onto the matching bullet without parentheses
    assert "single-quasiparticle variational excitation upper bound" in updated
    # Truly absent premises were added as a concise [rigor: context] bullet in [POINTS]
    assert "multiplicity-free" in updated
    assert r"$N \mid L$" in updated
    assert "- [rigor: context]" in updated
    assert "[[" not in updated and "]]" not in updated

    # Plain bullet fallback (no [POINTS] header)
    plain_bullets = "- Study the gap $E_0$.\n- Compare with Ref.~\\cite{a}."
    plain_updated = inline_missing_premises_into_skeleton(
        plain_bullets, ["whenever this anomaly vanishes"]
    )
    assert "- Whenever this anomaly vanishes." in plain_updated
    assert "[POINTS]" not in plain_updated


def test_extract_skeleton_weights_prune_cut_candidates_and_locked_terms() -> None:
    from asr.postprocess import (
        extract_skeleton_weights,
        inline_missing_premises_into_skeleton,
        prune_skeleton_cut_candidates,
    )

    skeleton = (
        "[ROLE] result\r\n"
        "[POINTS]\r\n"
        "- [rigor: derivation] [weight: core] Derive the [[Lieb--Schultz--Mattis]] bound for $H$ "
        "with math $[weight: core]$ untouched.\r\n"
        "- [weight: context] [rigor: literature] Compare with [[Toric Code]] literature.\r\n"
        "- [weight: cut_candidate] Secondary branch on [[2D pocket]].\r\n"
        "[CONDITIONS]\r\n"
        "- [weight: cut_candidate] Unanchored defensive hedge.\r\n"
        "[CAVEATS]\r\n"
        "- [weight: context] Finite-size observation only.\r\n"
    )

    # 1. Strip weights without dropping cut_candidates
    stripped, summary = extract_skeleton_weights(skeleton, drop_cut_candidates=False)
    assert "[weight:" not in stripped.replace("$[weight: core]$", "")
    assert "$[weight: core]$" in stripped
    assert "- [rigor: derivation] Derive the [[Lieb--Schultz--Mattis]] bound for $H$ " in stripped
    assert "- [rigor: literature] Compare with [[Toric Code]] literature." in stripped
    assert "- Secondary branch on [[2D pocket]]." in stripped
    assert "[CONDITIONS]" in stripped
    assert summary == {
        "core": [
            "Derive the Lieb--Schultz--Mattis bound for $H$ with math $[weight: core]$ untouched."
        ],
        "context": [
            "Compare with Toric Code literature.",
            "Finite-size observation only.",
        ],
        "cut_candidate": [
            "Secondary branch on 2D pocket.",
            "Unanchored defensive hedge.",
        ],
    }

    # 2. Prune cut_candidates & drop emptied [CONDITIONS] header cleanly
    pruned = prune_skeleton_cut_candidates(skeleton)
    assert "[weight:" not in pruned.replace("$[weight: core]$", "")
    assert "Secondary branch" not in pruned
    assert "Unanchored defensive hedge" not in pruned
    assert "[CONDITIONS]" not in pruned
    assert "[CAVEATS]\r\n- Finite-size observation only." in pruned

    # 3. extract_locked_terms strips [weight: ...] BEFORE extracting terms
    locked_clean, terms = extract_locked_terms(skeleton)
    assert "[weight:" not in locked_clean.replace("$[weight: core]$", "")
    assert terms == ["Lieb--Schultz--Mattis", "Toric Code", "2D pocket"]

    # 4. inline_missing_premises_into_skeleton strips [weight: ...] cleanly (even if missing_premises=[])
    inlined_empty = inline_missing_premises_into_skeleton(skeleton, [])
    assert "[weight:" not in inlined_empty.replace("$[weight: core]$", "")
    inlined_with = inline_missing_premises_into_skeleton(skeleton, ["multiplicity-free"])
    assert "[weight:" not in inlined_with.replace("$[weight: core]$", "")
    assert "multiplicity-free" in inlined_with


def test_compute_style_score_penalizes_multi_short_prose_parens_and_exempts_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asr.postprocess as pp_mod

    call_count = 0
    orig_lint = pp_mod.lint_physics_prose

    def _counting_lint(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_lint(*args, **kwargs)

    monkeypatch.setattr(pp_mod, "lint_physics_prose", _counting_lint)

    rep_zero = ValidationReport(passed=True, prose_penalty=0.0, warnings=[], word_ratio=1.0)

    # 1. Two short (<6 words) non-ref prose parentheticals crammed into one sentence -> +1.60 penalty
    two_in_one = (
        "The Hamiltonian $H$ (for even $L$) preserves translation symmetry "
        "(up to a phase) at fixed coupling $g$."
    )
    score_2in1, adj_2in1, lp_2in1 = compute_style_score(
        mask_text(two_in_one).masked, two_in_one, rep_zero
    )
    assert call_count == 1  # Zero extra lint calls!
    assert adj_2in1 == 0
    assert lp_2in1 == 0
    assert score_2in1 == pytest.approx(1.60)

    # 2. Three short prose parentheticals spread across separate sentences -> +0.50 penalty
    three_spread = (
        "We fix the coupling $g$ (on open chains). "
        "The bulk gap $\\Delta$ stays finite (for odd $L$). "
        "Boundary modes decay exponentially (at low energy)."
    )
    score_3sp, _, lp_3sp = compute_style_score(
        mask_text(three_spread).masked, three_spread, rep_zero
    )
    assert lp_3sp == 0
    assert score_3sp == pytest.approx(0.50)

    # 3. Negative controls: two short parens in DIFFERENT sentences, or ref/subpanel/acronym parens -> 0.0
    two_separate = (
        "We fix the coupling $g$ (on open chains). "
        "The bulk gap $\\Delta$ stays finite (for odd $L$)."
    )
    score_2sep, _, _ = compute_style_score(
        mask_text(two_separate).masked, two_separate, rep_zero
    )
    assert score_2sep == pytest.approx(0.0)

    clean_refs_and_acronym = (
        r"Using density matrix renormalization group (DMRG), we confirm the bulk gap "
        r"in Eq.~(\ref{eq:1}) and Fig.~2(a) (see Ref.~\cite{wen1990})."
    )
    score_clean, _, _ = compute_style_score(
        mask_text(clean_refs_and_acronym).masked, clean_refs_and_acronym, rep_zero
    )
    assert score_clean == pytest.approx(0.0)


def test_p23_check_and_restore_locked_terms_mid_sentence_case_protection_and_extref_guard() -> None:
    # 1. Ordinary sentence-case locked term (`Unit translation`) keeps lowercase mid-sentence
    #    while still capitalizing at sentence start, and preserves en-dash restoration (`Short--range`).
    text = (
        "However, unit translation reduces the unit cell in the bulk. "
        "unit translation also shifts the momentum sector. "
        "Meanwhile, the short-range entanglement remains stable, and see SM Sec.~\\extref{sm:unit_translation}."
    )
    restored, missing, applied = check_and_restore_locked_terms(
        text,
        ["Unit translation", "Short--range entanglement"],
    )
    assert missing == []
    assert "However, unit translation reduces the unit cell in the bulk." in restored
    assert "Unit translation also shifts the momentum sector." in restored
    assert "Meanwhile, the short--range entanglement remains stable" in restored
    # `\extref{sm:unit_translation}` must remain protected and untouched
    assert r"\extref{sm:unit_translation}" in restored
    assert applied == [
        "unit translation->Unit translation",
        "short-range entanglement->short--range entanglement",
    ]

    # 2. Proper nouns, physics eponyms, APS fixed-capitalization words, Title Case, and acronyms
    #    MUST continue to restore exact uppercase mid-sentence!
    proper_text = (
        "However, the lieb-schultz-mattis constraint governs the hamiltonian of the ising chain "
        "with pauli stabilizer, kitaev coupling, gaussian correlations, and phases c1s2, z2, u1, and toric code."
    )
    proper_locked = [
        "Lieb--Schultz--Mattis",
        "Hamiltonian",
        "Ising chain",
        "Pauli stabilizer",
        "Kitaev coupling",
        "Gaussian correlations",
        "C1S2",
        "Z2",
        "U1",
        "Toric Code",
    ]
    restored_p, missing_p, applied_p = check_and_restore_locked_terms(proper_text, proper_locked)
    assert missing_p == []
    assert restored_p == (
        "However, the Lieb--Schultz--Mattis constraint governs the Hamiltonian of the Ising chain "
        "with Pauli stabilizer, Kitaev coupling, Gaussian correlations, and phases C1S2, Z2, U1, and Toric Code."
    )
    assert len(applied_p) == len(proper_locked)

    # 3. Parenthesized `\extref{...}` equation refs are excluded from R7 parenthetical clutter lint
    extref_eqs = (
        r"From Eq.~(\extref{sm:eq1}), Eq.~(\extref{sm:eq2}), Eq.~(\extref{sm:eq3}), "
        r"and Eq.~(\extref{sm:eq4}), we establish the phase boundary cleanly."
    )
    rep_zero = ValidationReport(passed=True, prose_penalty=0.0, warnings=[], word_ratio=1.0)
    score_ext, _, lp_ext = compute_style_score(mask_text(extref_eqs).masked, extref_eqs, rep_zero)
    assert lp_ext == 0
    assert score_ext == pytest.approx(0.0)


def test_p23_compute_style_score_penalizes_orphan_ref_fragments_and_bare_comma_sm_refs() -> None:
    rep_zero = ValidationReport(passed=True, prose_penalty=0.0, warnings=[], word_ratio=1.0)

    # 1. Orphaned reference fragment sentences -> +0.80 penalty
    orphan_plain = "The correlation decay agrees with earlier work [34]. SM Sec.~S7 [26]."
    score_op, _, _ = compute_style_score(orphan_plain, orphan_plain, rep_zero)
    assert score_op == pytest.approx(0.80)

    orphan_tex = r"The correlation decay agrees with earlier work~\cite{a}. SM Sec.~\extref{sm:s7}~\cite{SM}."
    score_ot, _, _ = compute_style_score(mask_text(orphan_tex).masked, orphan_tex, rep_zero)
    assert score_ot == pytest.approx(0.80)

    orphan_sec = r"The correlation decay agrees with earlier work~\cite{a}. Sec.~\ref{sec:deriv}."
    score_os, _, _ = compute_style_score(mask_text(orphan_sec).masked, orphan_sec, rep_zero)
    assert score_os == pytest.approx(0.80)

    # 2. Trailing bare-comma SM reference without `see`/`in` -> +0.80 penalty
    bare_comma_tex = r"The excitation gap stays finite for all even sizes, SM Sec.~\extref{sm:s7}~\cite{SM}."
    score_bc, _, _ = compute_style_score(mask_text(bare_comma_tex).masked, bare_comma_tex, rep_zero)
    assert score_bc == pytest.approx(0.80)

    # 3. Clean negative controls MUST remain 0.000
    clean_cases = [
        r"The correlation decay agrees with earlier work~\cite{a} [see SM Sec.~\extref{sm:s7}~\cite{SM}].",
        r"The excitation gap stays finite for all even sizes, see SM Sec.~\extref{sm:s7}~\cite{SM}.",
        r"The excitation gap stays finite for all even sizes in SM Sec.~\extref{sm:s7}~\cite{SM}.",
        r"The excitation gap stays finite, e.g., SM Sec.~\extref{sm:s7}~\cite{SM}.",
        r"We define the lattice Hamiltonian. Sec.~\ref{sec:deriv} presents the complete derivation.",
        r"As shown in Sec.~II, SM Sec.~S7 extends this bound to higher dimensions.",
    ]
    for clean_tex in clean_cases:
        sc, _, _ = compute_style_score(mask_text(clean_tex).masked, clean_tex, rep_zero)
        assert sc == pytest.approx(0.0), f"Unexpected penalty {sc} for {clean_tex!r}"






