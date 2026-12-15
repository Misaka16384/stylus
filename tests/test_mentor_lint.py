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


def test_concept_density_three_tracks_reintroduced_and_prior_vs_exempt() -> None:
    from asr.mentor_lint import compute_concept_density

    # 1. Benign reuse of 4 already-defined symbols passes cleanly (Track 1 = 0 novel, Track 2 < 8)
    benign_reuse = (
        r"In the ordered regime, the Hamiltonian $H$ on a chain of length $L$ with coupling $J$ "
        r"exhibits a finite gap controlled by $\Delta$ across all system sizes we simulate. "
        r"The numerical eigenvalues converge rapidly with bond dimension and match the analytical "
        r"strong-coupling expansion within statistical uncertainty throughout the scanned phase boundary."
    )
    prior_basic = {"H", "L", "J", r"\Delta"}
    d_benign = compute_concept_density(
        benign_reuse, is_raw_latex=True, profile="prl_main", prior_symbols=prior_basic
    )
    assert d_benign["triggered"] is False
    assert d_benign["novel_symbols_count"] == 0
    assert d_benign["reused_symbols_count"] == 4
    assert d_benign["active_symbols_count"] == 4
    assert d_benign["trigger_reasons"] == []

    # 2. Track 2 (`active_symbol_crowding`): 9 ALREADY-DEFINED symbols crammed into ~58w fires
    #    even though novel_symbols_count == 0!
    crowded_reuse = (
        r"Comparing $H$, $L$, $J$, $\Delta$, $\xi$, $\Omega$, $T$, $S$, and $\chi$ simultaneously, "
        r"we find that increasing $J$ suppresses $\Delta$ while $\xi$ diverges and $\Omega$ changes sign "
        r"as $T$ approaches the transition, leaving $S$ and $\chi$ sensitive to $L$ across the finite-size "
        r"window of our numerical calculations."
    )
    prior_nine = {"H", "L", "J", r"\Delta", r"\xi", r"\Omega", "T", "S", r"\chi"}
    d_crowd = compute_concept_density(
        crowded_reuse, is_raw_latex=True, profile="prl_main", prior_symbols=prior_nine
    )
    assert d_crowd["novel_symbols_count"] == 0
    assert d_crowd["reused_symbols_count"] == 9
    assert d_crowd["active_symbols_count"] == 9
    assert d_crowd["active_symbol_crowding_triggered"] is True
    assert d_crowd["triggered"] is True
    assert "active_symbol_crowding" in d_crowd["trigger_reasons"]
    assert "novel_concept_load" not in d_crowd["trigger_reasons"]

    # 3. `exempt_symbols` (static .asr-rules.yaml whitelist) excludes stems from BOTH novel & active,
    #    whereas `prior_symbols` keeps them visible in active_symbols_count (and overrides merged rules.known_symbols).
    merged_rules = ProjectRules(known_symbols=sorted(prior_nine | {"Z"}))
    d_ctx_prior = compute_concept_density(
        crowded_reuse,
        is_raw_latex=True,
        rules=merged_rules,
        profile="prl_main",
        prior_symbols=prior_nine,
    )
    assert d_ctx_prior["novel_symbols_count"] == 0
    assert d_ctx_prior["active_symbols_count"] == 9
    assert d_ctx_prior["active_symbol_crowding_triggered"] is True

    d_exempt = compute_concept_density(
        crowded_reuse,
        is_raw_latex=True,
        profile="prl_main",
        prior_symbols=set(),
        exempt_symbols=prior_nine,
    )
    assert d_exempt["novel_symbols_count"] == 0
    assert d_exempt["active_symbols_count"] == 0
    assert d_exempt["active_symbol_crowding_triggered"] is False

    # 4. SM 1200w long-gap reintroduction weight = 0.5
    sm_reintro_para = (
        r"Returning to the effective operator $H$ parameterized by $\alpha$, $\beta$, $\gamma$, "
        r"$\delta$, $\epsilon$, $\zeta$, $\eta$, $\theta$, and $\kappa$, we evaluate "
        r"the matrix elements in the projected subspace and verify that the subleading terms vanish "
        r"identically at leading order in the inverse system size while preserving all lattice symmetries."
    )
    reintro_set = {"H", r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\zeta", r"\eta", r"\theta"}
    d_sm_re = compute_concept_density(
        sm_reintro_para,
        is_raw_latex=True,
        profile="sm_appendix",
        prior_symbols=reintro_set,
        reintroduced_symbols=reintro_set,
    )
    # 1 novel (\kappa) + 0.5 * 9 reintroduced + 0 terms + 0 parens = 5.5 load (>= 5 and > 6.0/100w in ~58w)
    assert d_sm_re["novel_symbols_count"] == 1
    assert d_sm_re["reintroduced_symbols_count"] == 9
    assert d_sm_re["reused_symbols_count"] == 0
    assert d_sm_re["active_symbols_count"] == 10
    assert d_sm_re["new_terms_count"] == 0
    assert d_sm_re["concept_load"] == 5.5
    assert "novel_concept_load" in d_sm_re["trigger_reasons"]


def test_prose_cognitive_load_blind_spot_and_technical_deconfounding() -> None:
    from asr.mentor_lint import analyze_prose_cognitive_load, compute_concept_density

    # 1. Hard technical physics negatives (standard polysyllabic vocab, 3-4 word terms, math-def clauses) -> 0 FP
    tech_clean = (
        "Density matrix renormalization group simulations reveal a continuous transition between the "
        "disordered and ordered phases in the transverse field Ising model. Although finite bond "
        "dimensions round the susceptibility peak slightly, scaling the correlation length with system "
        "size yields accurate critical exponents. These results agree closely with exact field-theory "
        "predictions for the universality class."
    )
    math_def_clean = (
        r"We study the one-dimensional transverse-field Ising chain governed by $H = -J \sum_j Z_j Z_{j+1} - h \sum_j X_j$, "
        r"where $J > 0$ sets the ferromagnetic exchange and $h$ denotes the transverse field. "
        r"If $h < J$, the ground state breaks spin-flip symmetry spontaneously. "
        r"When $h > J$, the system enters a gapped paramagnetic phase."
    )
    rep_tech = lint_physics_prose(tech_clean, is_raw_latex=True, profile="prl_main")
    assert not any(it.rule_id == "CONCEPT_DENSITY_ALERT" for it in rep_tech.issues)
    assert rep_tech.metrics["prose_load_triggered"] is False

    # Math-definition clauses ("where $J > 0$...", "If $h < J$,") must NOT trigger Track 3 prose load
    rep_math = lint_physics_prose(
        math_def_clean,
        is_raw_latex=True,
        profile="prl_main",
        prior_symbols={"H", "J", "Z", "X"},
    )
    assert not any(it.rule_id == "CONCEPT_DENSITY_ALERT" for it in rep_math.issues)
    assert rep_math.metrics["prose_load_triggered"] is False
    assert float(rep_math.metrics["prose_clause_turns"]) == 0.0

    # 2. Pure-English 0-math / 0-paren / 0-hyphen clause-overload blind spot -> Track 3 fires!
    clause_overload = (
        "Although local symmetries constrain bulk spectra, whereas nonlocal dualities permute boundary sectors, "
        "the ground state remains gapped unless competing couplings soften the mode; moreover, whenever disorder "
        "breaks translation invariance, this protection fails."
    )
    rep_clause = lint_physics_prose(clause_overload, is_raw_latex=True, profile="prl_main")
    assert rep_clause.metrics["new_symbols_count"] == 0
    assert rep_clause.metrics["new_terms_count"] == 0
    assert rep_clause.metrics["prose_paren_pairs"] == 0
    assert rep_clause.metrics["prose_load_triggered"] is True
    assert "prose_cognitive_load" in rep_clause.metrics["concept_density_trigger_reasons"]
    assert any(it.rule_id == "CONCEPT_DENSITY_ALERT" for it in rep_clause.issues)
    assert rep_clause.remediation is not None
    assert "simplify_dense_prose_clauses" in (rep_clause.remediation.get("recommended_actions") or [])

    # 3. Pure-English 0-math / 0-paren / 0-hyphen bureaucratic nominalization & 5+ noun stack -> Track 3 fires!
    nominal_overload = (
        "The realization of nonperturbative boundary topological defect condensation requires the stabilization "
        "of finite temperature collective quasiparticle scattering channels. Consequently, the suppression of "
        "short wavelength longitudinal magnetization fluctuation amplitudes enables the emergence of anisotropic "
        "interlayer spin exchange frustration mechanisms across the phase diagram."
    )
    d_nom = compute_concept_density(nominal_overload, is_raw_latex=True, profile="prl_main")
    assert d_nom["prose_load_triggered"] is True
    assert d_nom["prose_nominal_stacks"] >= 4
    assert "prose_cognitive_load" in d_nom["trigger_reasons"]

    # 4. Dual profile: moderate dense prose fires in prl_main (7.5/4.5) but passes sm_appendix (9.5/6.0)
    borderline_prose = (
        "Although mean-field theory predicts an ordered state, whereas fluctuations shift the boundary "
        "unless coupling increases, the numerical phase diagram remains smooth across the scanned window. "
        "We compare finite chains against infinite extrapolations and observe steady convergence in every "
        "observable measured throughout the entire parameter range of this calculation."
    )
    p_prl = analyze_prose_cognitive_load(borderline_prose, profile="prl_main")
    p_sm = analyze_prose_cognitive_load(borderline_prose, profile="sm_appendix")
    assert p_prl["prose_density_cap"] == 7.5
    assert p_sm["prose_density_cap"] == 9.5
    assert p_sm["triggered"] is False


def test_lint_physics_prose_single_mask_call_and_rules_strip_latex_commands(monkeypatch) -> None:
    import asr.masker as masker_mod
    import asr.mentor_lint as ml_mod
    import asr.rules as rules_mod
    from asr.masker import mask_text as real_mask_text
    from asr.rules import detect_coined_physics_terms

    # 1. `rules.detect_coined_physics_terms` strips residual LaTeX commands (\item, \begin, \end, \label)
    env_text = (
        r"\begin{enumerate}"
        r"\item \label{it:one} The ground state preserves parity."
        r"\item \label{it:two} The excited state preserves parity."
        r"\end{enumerate}"
    )
    coined_hits = detect_coined_physics_terms(env_text, is_raw_latex=True, min_repeats=2)
    coined_norms = {h["normalized"] for h in coined_hits}
    assert not any(
        tok in norm.split()
        for norm in coined_norms
        for tok in ("item", "label", "begin", "end", "enumerate")
    )

    # 2. `lint_physics_prose` invokes `mask_text` at most ONCE (even with is_abstract=True & remediation!)
    calls = {"n": 0}

    def counting_mask_text(*args, **kwargs):
        calls["n"] += 1
        return real_mask_text(*args, **kwargs)

    monkeypatch.setattr(masker_mod, "mask_text", counting_mask_text)
    monkeypatch.setattr(ml_mod, "mask_text", counting_mask_text)
    monkeypatch.setattr(rules_mod, "mask_text", counting_mask_text)

    sample = (
        r"We introduce the local operator $\rho_*$, the shallow circuit $\tilde{\alpha}_R$, "
        r"the charge $q_T$, the boundary potential $V_R$, and the invariant $\mathcal{Q}$ "
        r"(which acts on the cut subspace) to characterize the \emph{edge twist} across the lattice."
    )
    rep = lint_physics_prose(sample, is_raw_latex=True, profile="prl_main", is_abstract=True)
    assert calls["n"] == 1
    assert rep.remediation is not None

    # Passing a pre-computed `mask_res` invokes `mask_text` ZERO additional times
    pre_masked = real_mask_text(sample, mask_numbers=True, preserve_comments=True)
    calls["n"] = 0
    rep2 = lint_physics_prose(
        sample, is_raw_latex=True, profile="prl_main", is_abstract=True, mask_res=pre_masked
    )
    assert calls["n"] == 0
    assert rep2.metrics["concept_load"] == rep.metrics["concept_load"]
    assert rep2.metrics["prose_cognitive_load"] == rep.metrics["prose_cognitive_load"]


def test_prose_en_dash_exemptions_and_masked_remediation_zero_remask(monkeypatch) -> None:
    import asr.density_remediation as dr_mod
    import asr.masker as masker_mod
    import asr.mentor_lint as ml_mod
    import asr.rules as rules_mod
    from asr.masker import mask_text as real_mask_text
    from asr.mentor_lint import analyze_prose_cognitive_load

    # 1. Blocker 3: LaTeX en-dash `--` in eponyms and reference ranges must NOT count as clause pivots
    en_dash_clean = (
        r"The Lieb--Schultz--Mattis theorem and Kramers--Wannier duality constrain Eqs.~(1)--(3), "
        r"Eqs.~\eqref{eq:a}--\eqref{eq:c}, and Figs.~1--3 across the entire one-dimensional spin chain."
    )
    rep_en = lint_physics_prose(en_dash_clean, is_raw_latex=True, profile="prl_main")
    assert rep_en.metrics["prose_load_triggered"] is False
    assert float(rep_en.metrics["prose_clause_turns"]) == 0.0
    assert not any(it.rule_id == "CONCEPT_DENSITY_ALERT" for it in rep_en.issues)

    # Spaced ` -- `, LaTeX em-dash `---`, semicolon `;`, and Unicode em-dash `—` still count
    heavy_punct_probe = (
        "The gap closes -- signaling criticality; meanwhile the spectrum splits---removing degeneracy "
        "and altering edge transport\u2014which confirms the transition."
    )
    p_heavy = analyze_prose_cognitive_load(heavy_punct_probe, profile="prl_main")
    assert p_heavy["prose_logic_pivots"] >= 4

    # 2. Blocker 2: `is_raw_latex=False` (already masked) must NEVER call `mask_text` inside
    #    remediation and must NOT truncate literal `%` characters
    calls = {"n": 0}

    def counting_mask_text(*args, **kwargs):
        calls["n"] += 1
        return real_mask_text(*args, **kwargs)

    monkeypatch.setattr(masker_mod, "mask_text", counting_mask_text)
    monkeypatch.setattr(ml_mod, "mask_text", counting_mask_text)
    monkeypatch.setattr(rules_mod, "mask_text", counting_mask_text)
    monkeypatch.setattr(dr_mod, "mask_text", counting_mask_text)

    masked_with_percent = (
        "The measured error stays below 10% (evaluated across every finite lattice size we simulate) "
        "and agrees within 5% (matching the perturbative expansion at weak coupling) across the full sweep."
    )
    rep_masked = lint_physics_prose(masked_with_percent, is_raw_latex=False, profile="prl_main")
    assert calls["n"] == 0
    assert rep_masked.remediation is not None
    assert int(rep_masked.remediation["culprit_load"]["words"]) >= 20
    assert int(rep_masked.remediation["culprit_load"]["parens"]) == 2

    # 3. Blocker 1: `lint_physics_prose` forwards `exempt_symbols` to `build_density_remediation` so
    #    Track 2 crowding under `--context` (merged `rules.known_symbols` + `prior_symbols` + `exempt_symbols=set()`)
    #    retains all active symbols in `remediation["culprit_load"]["symbols"]`.
    crowded_reuse = (
        r"Comparing $H$, $L$, $J$, $\Delta$, $\xi$, $\Omega$, $T$, $S$, and $\chi$ simultaneously, "
        r"we find that increasing $J$ suppresses $\Delta$ while $\xi$ diverges and $\Omega$ changes sign "
        r"as $T$ approaches the transition, leaving $S$ and $\chi$ sensitive to $L$ across the finite-size "
        r"window of our numerical calculations."
    )
    prior_nine = {"H", "L", "J", r"\Delta", r"\xi", r"\Omega", "T", "S", r"\chi"}
    merged_rules = ProjectRules(known_symbols=sorted(prior_nine))
    calls["n"] = 0
    rep_crowd = lint_physics_prose(
        crowded_reuse,
        is_raw_latex=True,
        rules=merged_rules,
        profile="prl_main",
        prior_symbols=prior_nine,
        exempt_symbols=set(),
    )
    assert calls["n"] == 1
    assert rep_crowd.metrics["active_symbol_crowding_triggered"] is True
    assert rep_crowd.remediation is not None
    assert int(rep_crowd.remediation["culprit_load"]["symbols"]) == 9


def test_concept_density_prl_setup_definition_stratification_and_std_math_ignore() -> None:
    from asr.mentor_lint import compute_concept_density
    from asr.rules import _symbol_base_stem, extract_prose_symbol_stems

    # 1. Standard LaTeX delimiters/relations (`\colon`, `\langle`, `\rangle`, `\lvert`, `\rvert`, `\gtrsim`)
    #    must not inflate symbol counts, and `_symbol_base_stem` strips chained sub+sup cleanly.
    assert _symbol_base_stem("Z_{j+r}^{_r}") == "Z"
    assert _symbol_base_stem(r"O_{j'}^{-1}") == "O"
    stems = extract_prose_symbol_stems(
        [r"$\tau\colon \lvert\Psi\rangle \mapsto \langle O_j \rangle \gtrsim 0$"]
    )
    for std_cmd in (r"\colon", r"\lvert", r"\rangle", r"\langle", r"\gtrsim"):
        assert std_cmd not in stems
    assert {r"\tau", r"\Psi", "O"} <= set(stems)

    # 2. Routine PRL setup/definition paragraph with 5 new symbols, 0 parens, 0 coined terms, clean prose:
    #    fires without role (`weight=1.0`, `load=5`), passes under `role="setup"` / `role="definition"` (`weight=0.5`, `load=2.5`).
    setup_para = (
        r"Consider a one-dimensional quantum spin chain of length $L$ with Hamiltonian $H$, "
        r"nearest-neighbor exchange $J$, transverse field $B$, and excitation gap $\Delta$. "
        r"All interactions remain finite range and respect discrete translation symmetry along the ring, "
        r"allowing us to formulate the exact phase boundary directly in terms of these local parameters "
        r"across every finite chain we analyze below."
    )
    d_default = compute_concept_density(setup_para, is_raw_latex=True, profile="prl_main")
    assert d_default["is_definition_paragraph"] is False
    assert d_default["novel_symbol_weight"] == 1.0
    assert d_default["novel_symbols_count"] == 5  # L, H, J, B, \Delta
    assert d_default["triggered"] is True
    assert "novel_concept_load" in d_default["trigger_reasons"]

    for setup_role in ("setup", "definition"):
        d_setup = compute_concept_density(
            setup_para, is_raw_latex=True, profile="prl_main", role=setup_role
        )
        assert d_setup["is_definition_paragraph"] is True
        assert d_setup["novel_symbol_weight"] == 0.5
        assert d_setup["concept_load"] == 2.5
        assert d_setup["triggered"] is False

        rep_setup = lint_physics_prose(
            setup_para, is_raw_latex=True, profile="prl_main", role=setup_role
        )
        assert rep_setup.metrics["is_definition_paragraph"] is True
        assert not any(it.rule_id == "CONCEPT_DENSITY_ALERT" for it in rep_setup.issues)

    # 3. Full-weight invariants under `role="setup"`: prose parentheticals, Track 2 active crowding,
    #    and Track 3 pure-English cognitive load still trigger at full weight.
    paren_heavy_setup = (
        "In our setup we fix the lattice geometry (defined on periodic chains of even length) "
        "and boundary couplings (chosen to preserve spatial reflection) while comparing bulk sectors "
        "(restricting to the even parity subspace) across finite sizes (up to thirty sites) in detail."
    )
    d_paren_setup = compute_concept_density(
        paren_heavy_setup, is_raw_latex=True, profile="prl_main", role="setup"
    )
    assert d_paren_setup["prose_paren_pairs"] == 4
    assert d_paren_setup["triggered"] is True
    assert "novel_concept_load" in d_paren_setup["trigger_reasons"]

    crowded_setup = (
        r"In this setup we combine $H$, $L$, $J$, $\Delta$, $\xi$, $\Omega$, $T$, $S$, and $\chi$ simultaneously, "
        r"finding that increasing $J$ suppresses $\Delta$ while $\xi$ diverges and $\Omega$ changes sign "
        r"as $T$ approaches the transition, leaving $S$ and $\chi$ sensitive to $L$ across the finite-size window."
    )
    d_crowd_setup = compute_concept_density(
        crowded_setup, is_raw_latex=True, profile="prl_main", role="setup"
    )
    assert d_crowd_setup["active_symbol_crowding_triggered"] is True
    assert "active_symbol_crowding" in d_crowd_setup["trigger_reasons"]

    clause_overload_setup = (
        "Although local symmetries constrain bulk spectra, whereas nonlocal dualities permute boundary sectors, "
        "the ground state remains gapped unless competing couplings soften the mode; moreover, whenever disorder "
        "breaks translation invariance, this protection fails."
    )
    d_prose_setup = compute_concept_density(
        clause_overload_setup, is_raw_latex=True, profile="prl_main", role="setup"
    )
    assert d_prose_setup["prose_load_triggered"] is True
    assert "prose_cognitive_load" in d_prose_setup["trigger_reasons"]


def test_v512_pure_math_parentheticals_excluded_from_prose_parens_and_remediation() -> None:
    from asr.density_remediation import build_density_remediation
    from asr.mentor_lint import compute_concept_density, extract_prose_parentheticals
    from asr.masker import mask_text

    sample = (
        r"We compare the bulk gap ($\Delta_0$) and correlation length ($\xi_1$, $\xi_2$) "
        r"alongside the local coupling ($J_0$) with a real prose aside (chosen to keep open ends gapped) "
        r"across the periodic spin chain."
    )
    mres = mask_text(sample, mask_numbers=True, preserve_comments=False)
    prose_parens = extract_prose_parentheticals(mres.masked)
    assert len(prose_parens) == 1
    assert "chosen to keep open ends gapped" in prose_parens[0]

    dens = compute_concept_density(sample, is_raw_latex=True, profile="prl_main")
    assert dens["prose_paren_pairs"] == 1

    rem = build_density_remediation(sample, is_raw_latex=True, profile="prl_main")
    unpacked = rem.get("unpack_parentheticals") or []
    assert len(unpacked) == 1
    assert "chosen to keep open ends gapped" in unpacked[0]["snippet"]







