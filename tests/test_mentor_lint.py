"""Unit tests for purely advisory two-layer `mentor_lint` module (universal + `.asr-rules.yaml`)."""

from pathlib import Path

from asr.mentor_lint import lint_physics_prose
from asr.rules import NotationRules, ProjectRules, load_project_rules


def test_mentor_lint_universal_readability_defaults() -> None:
    bad_para = (
        "In 2d, emergent exotic phases use a computational tool to encode the identity of "
        "local operators while continuum theory leaves microscopic anomaly data open. "
        "One interaction's geometry relies on reflection-twisted, bond-centered, phase-shifted "
        "operators (flipping every spin reverses all odd-body interaction terms across the chain) "
        "forming a rich tapestry. Additional to the strange correlators, the summation ranges "
        "have constraints and show algebraic decay in HOCA models where $a = b = c = d = e$."
    )
    rep = lint_physics_prose(bad_para, is_raw_latex=True)
    rules = {it.rule_id for it in rep.issues}
    # Layer 1: Universal scientific readability checks fire out-of-the-box
    assert "R1_ai_buzzword_emergent" in rules
    assert "R1_ai_buzzword_exotic" in rules
    assert "R1_anthropomorphic_identity" in rules
    assert "R2_vague_interaction_geometry" in rules
    assert "R2_vague_ai_metaphor" in rules
    assert "R2_vague_encode" in rules
    assert "R2_vague_leave_open" in rules
    assert "R4_hyphenated_jargon_density" in rules
    assert "R7_long_parenthetical" in rules
    assert "R8_additional_to" in rules
    assert "R8_have_constraints" in rules
    assert "R8_ambiguous_one_possessive" in rules
    assert "R10_unexpanded_acronym" in rules
    # Layer 2: Group-specific notation/style habits MUST be OFF by default
    assert "R11_lowercase_dimension" not in rules
    assert "R11_long_equality_chain" not in rules
    assert "PROJECT_BANNED_PHRASE" not in rules
    assert "PROJECT_PREFERRED_TERM" not in rules


def test_mentor_lint_layer2_project_rules_and_example_yaml() -> None:
    para = (
        "In 2d, we propose a new mechanism using a computational tool for algebraic decay "
        "of reflection-twisted operators in HOCA models where $a = b = c = d = e$."
    )
    custom = ProjectRules(
        banned_phrases=["new mechanism", "computational tool"],
        preferred_terms={"algebraic decay": "power-law decay"},
        known_acronyms=["HOCA"],
        allowed_compounds=["reflection-twisted"],
        notation_rules=NotationRules(uppercase_dimension_d=True, max_chained_equalities=3),
    )
    rep = lint_physics_prose(para, is_raw_latex=True, rules=custom)
    rules = {it.rule_id for it in rep.issues}
    assert "PROJECT_BANNED_PHRASE" in rules
    assert "PROJECT_PREFERRED_TERM" in rules
    assert "R11_lowercase_dimension" in rules
    assert "R11_long_equality_chain" in rules
    assert "R10_unexpanded_acronym" not in rules  # HOCA whitelisted
    assert "reflection-twisted" not in rep.metrics["coined_compounds"]  # whitelisted

    # Verify the shipped example group rulebook parses cleanly and activates cleanly
    example_yaml = Path(__file__).resolve().parents[1] / "configs" / "rules" / "group_rules.example.yaml"
    group_rules = load_project_rules(example_yaml)
    rep_group = lint_physics_prose(para, is_raw_latex=True, rules=group_rules)
    group_ids = {it.rule_id for it in rep_group.issues}
    assert "PROJECT_BANNED_PHRASE" in group_ids
    assert "PROJECT_PREFERRED_TERM" in group_ids
    assert "R11_lowercase_dimension" in group_ids
    assert "R11_long_equality_chain" in group_ids


def test_mentor_lint_clean_exemplar_passes_with_zero_warnings() -> None:
    clean_para = (
        "Anyon fusion is a central concept in topological phases of matter: "
        "it describes how topological charges combine. While topological charge fusion rules "
        "are well established in 2D phases, fusion also changes other excitation properties. "
        "A less explored aspect is how quasiparticle mobility transforms under fusion, "
        "as studied in Refs.~\\cite{wen1990} using matrix product states (MPS) with $H = H_0 + H_1$."
    )
    rep = lint_physics_prose(clean_para, is_raw_latex=True)
    assert rep.issue_count == 0
    assert rep.metrics["long_parenthetical_count"] == 0
    assert rep.metrics["non_academic_jargon_count"] == 0
    assert rep.metrics["internal_shorthand_count"] == 0


def test_mentor_lint_r12_engineering_jargon_and_allowed_jargon_whitelist() -> None:
    from asr.mentor_lint import NON_ACADEMIC_JARGON_PATTERNS

    assert len(NON_ACADEMIC_JARGON_PATTERNS) >= 6

    jargon_para = (
        "Our numerical pipeline runs a benchmark against the ground-truth values "
        "and applies an acceptance protocol to certify convergence. A quick sanity check "
        "in the test harness records telemetry in a runbook, adds guardrails and a workflow "
        "ledger, and performs an end-to-end ablation."
    )
    rep = lint_physics_prose(jargon_para, is_raw_latex=True)
    r12_issues = [it for it in rep.issues if it.rule_id == "R12_engineering_jargon"]
    assert len(r12_issues) >= 6
    assert all(it.category == "non_academic_jargon" and it.severity == "warn" for it in r12_issues)
    assert rep.metrics["non_academic_jargon_count"] >= 10

    # Whitelist specific legitimate domain terms (case-insensitive + inflections/globs)
    rules = ProjectRules(allowed_jargon=["protocol", "certif*", "benchmark"])
    para_mixed = (
        "This quantum teleportation protocol and its protocols are certified by certification "
        "benchmarks, while the numerical pipeline still needs cleanup."
    )
    rep_wl = lint_physics_prose(para_mixed, is_raw_latex=True, rules=rules)
    r12_spans = [it.span.lower() for it in rep_wl.issues if it.rule_id == "R12_engineering_jargon"]
    assert r12_spans == ["pipeline"]
    assert rep_wl.metrics["non_academic_jargon_count"] == 1


def test_mentor_lint_r13_internal_shorthand_precision_and_exemptions() -> None:
    from asr.mentor_lint import find_internal_shorthands

    # Positive hits: code IDs (prose + math \mathrm{}), CamelCase Ew, [A-Z]\d labels
    bad_para = (
        "Take Ew, E3, E5, E7, B1, and R10 from table v4.2 (run1, q2b, case2) "
        r"with convergence metric $\mathrm{top4} = 6.1 \times 10^{-12}$."
    )
    rep = lint_physics_prose(bad_para, is_raw_latex=True)
    r13_issues = [it for it in rep.issues if it.rule_id == "R13_internal_shorthand_id"]
    assert len(r13_issues) == 1
    assert r13_issues[0].category == "internal_shorthand"
    assert r13_issues[0].severity == "warn"
    for expected in ("Ew", "E3", "E5", "E7", "B1", "R10", "v4.2", "run1", "q2b", "case2", "top4"):
        assert expected in r13_issues[0].span
    assert rep.metrics["internal_shorthand_count"] >= 11

    # Precision guard: common English, abbreviations, units/elements, surnames, symmetries, SM section refs
    clean_physics = (
        "In 2D, by Li and Bi, we test the Levin--Gu construction on He, Na, and Fe lattices "
        "at 10 Hz and 2 Pa. As shown in Eq.~(1), Sec.~S5.1, Secs.~S1--S3, Lemma S11, Fig. S2, "
        "Table S1, and Appendix A1, the Z2 and U1 symmetries have relaxation times T1 and T2 "
        "for bare Hamiltonian H0 under C4 and D8 rotations."
    )
    rep_clean = lint_physics_prose(clean_physics, is_raw_latex=True)
    assert [it for it in rep_clean.issues if it.rule_id == "R13_internal_shorthand_id"] == []
    assert rep_clean.metrics["internal_shorthand_count"] == 0

    # Local prose definition exempts (Ew) and (E3), while math-followed (E3) is still caught
    locally_defined = "We define the edge weight (Ew) and three-spin model (E3) and evaluate Ew and E3."
    assert find_internal_shorthands(locally_defined) == []

    math_tag_para = r"The polynomial $x\eta = 1 + x + x^2$ (E3) is irreducible."
    rep_math_tag = lint_physics_prose(math_tag_para, is_raw_latex=True)
    assert any(
        it.rule_id == "R13_internal_shorthand_id" and "E3" in it.span for it in rep_math_tag.issues
    )

    # Whitelisting via known_acronyms and rules.allowed_jargon
    rep_exempt = lint_physics_prose(
        r"Evaluate Ew and E3 with $\mathrm{top4} = 10^{-8}$.",
        is_raw_latex=True,
        known_acronyms={"E3"},
        rules=ProjectRules(allowed_jargon=["Ew", "top4"]),
    )
    assert [it for it in rep_exempt.issues if it.rule_id == "R13_internal_shorthand_id"] == []

