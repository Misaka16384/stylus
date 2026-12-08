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
