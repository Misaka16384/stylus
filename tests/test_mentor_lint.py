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


def test_mentor_lint_concept_density_alert_and_anti_overcount() -> None:
    import pytest

    from asr.rules import extract_local_symbol_tokens, extract_prose_symbol_stems

    # 1. Anti-overcount on clean exemplar: (MPS) + $H = H_0 + H_1$ -> concept_load == 2 (<4), 0 issues
    clean_para = (
        "Anyon fusion is a central concept in topological phases of matter: "
        "it describes how topological charges combine. While topological charge fusion rules "
        "are well established in 2D phases, fusion also changes other excitation properties. "
        "A less explored aspect is how quasiparticle mobility transforms under fusion, "
        "as studied in Refs.~\\cite{wen1990} using matrix product states (MPS) with $H = H_0 + H_1$."
    )
    rep_clean = lint_physics_prose(clean_para, is_raw_latex=True, profile="prl_main")
    assert rep_clean.issue_count == 0
    assert rep_clean.metrics["new_symbols_count"] == 1
    assert rep_clean.metrics["new_terms_count"] == 1
    assert rep_clean.metrics["prose_paren_pairs"] == 0
    assert rep_clean.metrics["concept_load"] == 2
    assert float(rep_clean.metrics["concept_density_per_100w"]) <= 4.0

    # Verify stem collapse & local symbol extraction helpers directly
    assert extract_prose_symbol_stems(["$H = H_0 + H_1$"]) == ["H"]
    local_toks = extract_local_symbol_tokens([r"$\rho_*$", r"$\tilde{\alpha}_R$", "$q_T$", "$V_R$", r"$\mathcal{Q}$"])
    assert any("rho" in t for t in local_toks)
    assert any("alpha" in t for t in local_toks)
    assert "q_T" in local_toks
    assert "V_R" in local_toks
    assert r"\mathcal{Q}" in local_toks

    # 2. Short paragraph (<25 words) guard prevents false triggers on headings/captions
    short_dense = r"We define $\rho_*$, $\tilde{\alpha}_R$, $q_T$, $V_R$, and $\mathcal{Q}$ here."
    rep_short = lint_physics_prose(short_dense, is_raw_latex=True, profile="prl_main")
    assert not any(it.rule_id == "CONCEPT_DENSITY_ALERT" for it in rep_short.issues)

    # 3. Dense PRL paragraph (>= 25 words, >4.0/100w, load >= 4) triggers CONCEPT_DENSITY_ALERT
    dense_prl = (
        r"Here we introduce the local operator $\rho_*$, the shallow circuit $\tilde{\alpha}_R$, "
        r"the charge $q_T$, the boundary potential $V_R$, and the invariant $\mathcal{Q}$ "
        r"(which acts on the cut subspace) to characterize the \emph{edge twist} across the lattice."
    )
    rep_dense = lint_physics_prose(dense_prl, is_raw_latex=True, profile="prl_main")
    density_issues = [it for it in rep_dense.issues if it.rule_id == "CONCEPT_DENSITY_ALERT"]
    assert len(density_issues) == 1
    assert density_issues[0].severity == "warn"
    assert int(rep_dense.metrics["concept_load"]) >= 6
    assert float(rep_dense.metrics["concept_density_per_100w"]) > 4.0

    # 4. Dual-profile threshold: ~5/100w with load=4 fires in prl_main but passes in sm_appendix
    medium_para = (
        r"In this construction we evaluate the local observable $\rho_*$, the shallow circuit "
        r"$\tilde{\alpha}_R$, the boundary charge $q_T$, and the bulk invariant $\mathcal{Q}$ "
        r"along an infinite translation-invariant spin chain while preserving all spatial symmetries "
        r"and checking that every local term remains bounded throughout the entire numerical calculation "
        r"across all finite lattice sizes considered in our analysis of the phase diagram and its excitations "
        r"near the critical point where correlations decay algebraically with distance along the chain."
    )
    rep_prl = lint_physics_prose(medium_para, is_raw_latex=True, profile="prl_main")
    rep_sm = lint_physics_prose(medium_para, is_raw_latex=True, profile="sm_appendix")
    assert any(it.rule_id == "CONCEPT_DENSITY_ALERT" for it in rep_prl.issues)
    assert not any(it.rule_id == "CONCEPT_DENSITY_ALERT" for it in rep_sm.issues)

    # 5. sm_appendix triggers when >6.0/100w and concept_load >= 5
    rep_dense_sm = lint_physics_prose(dense_prl, is_raw_latex=True, profile="sm_appendix")
    assert any(it.rule_id == "CONCEPT_DENSITY_ALERT" for it in rep_dense_sm.issues)

    # 6. Whitelisting known_symbols reduces new_symbols_count
    wl_rules = ProjectRules(known_symbols=[r"\rho", r"\alpha", "q", "V", r"\mathcal{Q}"])
    rep_wl = lint_physics_prose(dense_prl, is_raw_latex=True, profile="prl_main", rules=wl_rules)
    assert rep_wl.metrics["new_symbols_count"] == 0

    with pytest.raises(ValueError, match="Invalid profile"):
        lint_physics_prose("Test sentence.", profile="invalid_mode")


def test_mentor_lint_abstract_symbol_budget() -> None:
    bad_abstract = (
        r"We classify dualities via $\eta(x)$, $\Lambda(w)$, and $\Lambda(0)\Lambda'(0)$ "
        r"for interaction span $s$ and range $\ell$ in 1D spin chains."
    )
    for prof in ("prl_main", "auto"):
        rep = lint_physics_prose(bad_abstract, is_raw_latex=True, profile=prof, is_abstract=True)
        ab_issues = [it for it in rep.issues if it.rule_id == "ABSTRACT_SYMBOL_BUDGET"]
        assert len(ab_issues) == 1
        assert ab_issues[0].severity == "warn"
        assert len(rep.metrics["abstract_disallowed_symbols"]) == 5

    # Minimal allowlist passes cleanly
    clean_abstract = (
        r"We study Pauli-$Z$ and Pauli-$X$ operators in $1\mathrm{D}$, $2\mathrm{D}$, and $3\mathrm{D}$ "
        r"systems with $\mathbb{Z}_2$, $\mathbb{Z}_N$, and $\mathrm{U}(1)$ symmetries."
    )
    rep_ok = lint_physics_prose(clean_abstract, is_raw_latex=True, profile="prl_main", is_abstract=True)
    assert not any(it.rule_id == "ABSTRACT_SYMBOL_BUDGET" for it in rep_ok.issues)
    assert rep_ok.metrics["abstract_disallowed_symbols"] == []

    # Inactive when is_abstract=False or profile="sm_appendix"
    rep_non_abs = lint_physics_prose(bad_abstract, is_raw_latex=True, profile="prl_main", is_abstract=False)
    assert not any(it.rule_id == "ABSTRACT_SYMBOL_BUDGET" for it in rep_non_abs.issues)
    rep_sm_abs = lint_physics_prose(bad_abstract, is_raw_latex=True, profile="sm_appendix", is_abstract=True)
    assert not any(it.rule_id == "ABSTRACT_SYMBOL_BUDGET" for it in rep_sm_abs.issues)


def test_mentor_lint_coined_physics_term_and_exemptions() -> None:
    from asr.rules import STANDARD_PHYSICS_PHRASES, detect_coined_physics_terms

    assert "trivially gapped" in STANDARD_PHYSICS_PHRASES
    assert "bond algebra" in STANDARD_PHYSICS_PHRASES

    coined_para = (
        r"\letterhead{Edge Twist and Raw Duality}{sec:cut}" + "\n"
        r"We introduce the \emph{edge twist} alongside a ``raw duality'' for "
        r"site-centered clusters. These site-centered clusters interact with "
        r"reflection-composed gates, and the reflection-composed operators preserve "
        r"boundary choice while boundary choice fixes the boundary conditions."
    )
    rep = lint_physics_prose(coined_para, is_raw_latex=True)
    coined = [it for it in rep.issues if it.rule_id == "COINED_PHYSICS_TERM"]
    assert len(coined) >= 5
    assert all(it.severity == "info" and it.category == "coined_physics_term" for it in coined)
    spans_low = {it.span.lower() for it in coined}
    for expected in ("edge twist", "raw duality", "site-centered", "reflection-composed", "boundary choice"):
        assert expected in spans_low

    # Standard physics phrases & project whitelists are exempt
    standard_para = (
        r"We study a \emph{trivially gapped} phase with \emph{non-invertible symmetry}, "
        r"an \emph{injective MPS}, and ``string order'' in a \emph{bond algebra}. "
        r"The ground state of each unit cell has short-range correlations, and the ground state "
        r"of the parent Hamiltonian in each unit cell exhibits short-range entanglement."
    )
    rep_std = lint_physics_prose(standard_para, is_raw_latex=True)
    assert [it for it in rep_std.issues if it.rule_id == "COINED_PHYSICS_TERM"] == []

    # Whitelisting via rules.allowed_compounds and rules.allowed_jargon
    wl_rules = ProjectRules(allowed_compounds=["site-centered"], allowed_jargon=["edge twist"])
    hits_wl = detect_coined_physics_terms(
        coined_para,
        allowed_compounds=set(wl_rules.allowed_compounds),
        allowed_jargon=set(wl_rules.allowed_jargon),
    )
    norms_wl = {h["normalized"] for h in hits_wl}
    assert "site-centered" not in norms_wl
    assert "edge twist" not in norms_wl
    assert "raw duality" in norms_wl


def test_mentor_lint_sentence_load_metrics_and_dual_profiles() -> None:
    from asr.mentor_lint import split_prose_sentences_for_lint

    # Abbreviations & ref/subpanel/acronym parens do not break sentences or inflate paren counts
    clean_abbr = (
        r"As shown in Eq.~\eqref{eq:1}, Fig.~2(a), Ref.~\cite{wen1990}, and SM Sec.~S2 (see Ref.~\cite{wen1990}), "
        r"matrix product states (MPS) capture the phase (i) cleanly (ii) without extra overhead."
    )
    sents = split_prose_sentences_for_lint(clean_abbr)
    assert len(sents) == 1
    rep_clean = lint_physics_prose(clean_abbr, is_raw_latex=True)
    assert rep_clean.metrics["prose_paren_count"] == 0
    assert rep_clean.metrics["max_sentence_parens"] == 0
    assert rep_clean.metrics["sentence_load_level"] == "ok"

    # 45-word sentence triggers in prl_main (>40w) but passes in sm_appendix (<=55w)
    words_45 = " ".join(["quantum"] * 44) + " state."
    rep_45_prl = lint_physics_prose(words_45, is_raw_latex=True, profile="prl_main")
    rep_45_sm = lint_physics_prose(words_45, is_raw_latex=True, profile="sm_appendix")
    assert any(it.rule_id == "SENTENCE_LOAD_LONG_SENTENCE" for it in rep_45_prl.issues)
    assert rep_45_prl.metrics["max_sentence_words"] == 45
    assert rep_45_prl.metrics["long_sentence_count"] == 1
    assert rep_45_prl.metrics["sentence_load_level"] == "yellow"
    assert not any(it.rule_id == "SENTENCE_LOAD_LONG_SENTENCE" for it in rep_45_sm.issues)

    # 60-word sentence triggers in sm_appendix (>55w)
    words_60 = " ".join(["quantum"] * 59) + " state."
    rep_60_sm = lint_physics_prose(words_60, is_raw_latex=True, profile="sm_appendix")
    assert any(it.rule_id == "SENTENCE_LOAD_LONG_SENTENCE" for it in rep_60_sm.issues)

    # Parenthetical overload: >=2 in single sentence triggers SENTENCE_LOAD_PARENS and level="red"
    paren_heavy = (
        "The Hamiltonian (defined on an open chain of even length) preserves symmetry "
        "(up to boundary terms acting on the edge sites) across the phase diagram."
    )
    rep_paren = lint_physics_prose(paren_heavy, is_raw_latex=True)
    assert any(it.rule_id == "SENTENCE_LOAD_PARENS" for it in rep_paren.issues)
    assert rep_paren.metrics["prose_paren_count"] == 2
    assert rep_paren.metrics["max_sentence_parens"] == 2
    assert rep_paren.metrics["sentence_load_level"] == "red"


def test_mentor_lint_phase15_advisory_checks_and_auto_profile() -> None:
    from asr.mentor_lint import detect_phase15_advisory_flags, resolve_lint_profile

    # 1. MICRO_BRANCHING_IN_MOTIVATION
    intro_branch = "Long-range interactions extend or replace uniform global symmetry with a spatially modulated symmetry."
    rep_mb = lint_physics_prose(intro_branch, is_raw_latex=True, role="motivation")
    assert any(it.rule_id == "MICRO_BRANCHING_IN_MOTIVATION" for it in rep_mb.issues)

    either_motiv = "In this setup we either keep the local term or drop the boundary coupling."
    assert any(
        f["rule_id"] == "MICRO_BRANCHING_IN_MOTIVATION"
        for f in detect_phase15_advisory_flags(either_motiv, role="motivation")
    )
    # Legitimate proof case-split is NOT flagged as motivation micro-branching
    either_proof = "In this case either $p = 2$ or $p$ is an odd prime."
    assert not any(
        f["rule_id"] == "MICRO_BRANCHING_IN_MOTIVATION"
        for f in detect_phase15_advisory_flags(either_proof, role="proof")
    )

    # 2. UNANCHORED_DEFENSIVE_HEDGE
    hedge_para = r"This bosonic modulo-8 law is distinct from the fermionic $\mathbb{Z}_8$ classification."
    rep_hedge = lint_physics_prose(hedge_para, is_raw_latex=True)
    assert any(it.rule_id == "UNANCHORED_DEFENSIVE_HEDGE" for it in rep_hedge.issues)

    anchored_para = r"Unlike Ref.~\cite{wen1990}, our lattice model preserves exact translation symmetry."
    rep_anchored = lint_physics_prose(anchored_para, is_raw_latex=True)
    assert not any(it.rule_id == "UNANCHORED_DEFENSIVE_HEDGE" for it in rep_anchored.issues)

    # 3. ANALOGY_OBJECT_CHECK
    analogy_para = r"At $\ell = 3$, the three $\tau$-breaking lifts are the $\mathrm{Rep}(D_8)$ SPTs."
    rep_analogy = lint_physics_prose(analogy_para, is_raw_latex=True)
    assert any(it.rule_id == "ANALOGY_OBJECT_CHECK" for it in rep_analogy.issues)

    # 4. SCOPE_MISREADING_STRESS_TEST
    duality_no_example = r"The duality transformation swaps $X_j$ with $O_j$ across the entire symmetry class."
    rep_scope_hit = lint_physics_prose(duality_no_example, is_raw_latex=True, role="setup")
    assert any(it.rule_id == "SCOPE_MISREADING_STRESS_TEST" for it in rep_scope_hit.issues)

    duality_with_example = (
        r"The duality transformation swaps $X_j$ with $O_j$ across the entire symmetry class; "
        r"for example, the cluster Hamiltonian $H_{\mathrm{cl}}$ and mixed chains are both covered."
    )
    rep_scope_ok = lint_physics_prose(duality_with_example, is_raw_latex=True, role="setup")
    assert not any(it.rule_id == "SCOPE_MISREADING_STRESS_TEST" for it in rep_scope_ok.issues)

    # 5. resolve_lint_profile("auto")
    assert resolve_lint_profile("auto", text="Plain PRL text.") == "prl_main"
    assert resolve_lint_profile("auto", text="Plain abstract.", is_abstract=True) == "prl_main"
    assert resolve_lint_profile("auto", text="\\appendix\n\\section{Details}") == "sm_appendix"


