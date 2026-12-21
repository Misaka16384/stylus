"""Unit and integration tests for universal Stylus v5.4.0 upgrades.

Covers strictly universal, subfield-general mechanisms:
1. `asr.audit`: Conditional-existence premise conservation (`DROPPED_CONDITION`,
   `extract_mandatory_premises`, `is_prose_qualifier_present`, and
   `has_prose_qualifier_equivalence_family`) across HEP/QFT, statistical mechanics,
   condensed matter, and quantum information prose.
2. `asr.rules` & `asr.scanner`: Backward-compatible `abstract_core_symbols` on
   `ProjectRules` and `PaperContext` (honored by `check_abstract_symbol_budget`
   alongside `known_symbols`) with zero-FP negative controls.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from asr.audit import (
    _CONDITION_GROUPS,
    _INDEPENDENT_CONDITION_SUBGROUPS,
    audit_draft,
    check_skeleton_drift,
    extract_mandatory_premises,
    has_prose_qualifier_equivalence_family,
    is_prose_qualifier_present,
)
from asr.build_check import check_latex_build
from asr.mentor_lint import lint_physics_prose
from asr.rules import (
    PaperContext,
    ProjectRules,
    check_abstract_symbol_budget,
    load_paper_context,
    load_project_rules,
    merge_rules_and_context,
    save_paper_context,
)
from asr.scanner import scan_paper


# ---------------------------------------------------------------------------
# 1. Conditional-Existence Premise Conservation (`asr.audit`)
# ---------------------------------------------------------------------------


def test_conditional_existence_registered_in_groups_and_subgroups() -> None:
    group_names = {name for name, _sev, _pat in _CONDITION_GROUPS}
    assert "conditional_existence" in group_names
    assert "conditional_existence" in _INDEPENDENT_CONDITION_SUBGROUPS


@pytest.mark.parametrize(
    ("orig", "dropped", "expected_clause"),
    [
        # Condensed matter
        (
            "Every gapped symmetric ground state, if it exists, must exhibit topological degeneracy.",
            "Every gapped symmetric ground state must exhibit topological degeneracy.",
            "if it exists",
        ),
        (
            "Bound vortex states, if they exist, carry quantized angular momentum.",
            "Bound vortex states carry quantized angular momentum.",
            "if they exist",
        ),
        # HEP / QFT
        (
            "A nontrivial ultraviolet fixed point, when it exists, controls the continuum scaling.",
            "A nontrivial ultraviolet fixed point controls the continuum scaling.",
            "when it exists",
        ),
        (
            "An anomaly-matching infrared theory, provided it exists, must contain massless fermions.",
            "An anomaly-matching infrared theory must contain massless fermions.",
            "provided it exists",
        ),
        (
            "The dual conformal bootstrap solution, should it exist, saturates the central-charge bound.",
            "The dual conformal bootstrap solution saturates the central-charge bound.",
            "should it exist",
        ),
        # Statistical mechanics
        (
            "The tricritical point, whenever it exists, governs the crossover between first- and second-order transitions.",
            "The tricritical point governs the crossover between first- and second-order transitions.",
            "whenever it exists",
        ),
        (
            "A stationary Gibbs measure, if such a measure exists, minimizes the free-energy density.",
            "A stationary Gibbs measure minimizes the free-energy density.",
            "if such a measure exists",
        ),
        # Quantum information
        (
            "An isometric decoding channel, assuming it exists, recovers every logical operator.",
            "An isometric decoding channel recovers every logical operator.",
            "assuming it exists",
        ),
        (
            "The threshold error rate, if a fault-tolerant decoder exists, remains strictly positive.",
            "The threshold error rate remains strictly positive.",
            "if a fault-tolerant decoder exists",
        ),
    ],
)
def test_conditional_existence_deletion_hard_fails_fidelity_and_surfaces_missing_premise(
    orig: str,
    dropped: str,
    expected_clause: str,
) -> None:
    rep = audit_draft(orig, dropped)
    assert rep.fidelity_passed is False
    assert rep.high_alert_count >= 1
    assert any(
        a.code == "DROPPED_CONDITION" and a.severity == "high"
        for a in rep.drift_alerts
    )
    assert any(expected_clause in mp.lower() for mp in rep.missing_premises)

    premises = extract_mandatory_premises(orig)
    assert any(expected_clause in q.lower() for q in premises["prose_qualifiers"])
    assert is_prose_qualifier_present(expected_clause, dropped) is False
    assert has_prose_qualifier_equivalence_family(expected_clause) is True

    skel_dropped = f"[ROLE] claim\n[POINTS]\n- {dropped}\n"
    sk_rep = check_skeleton_drift(orig, skel_dropped)
    assert any(a.code == "DROPPED_CONDITION" for a in sk_rep.drift_alerts)


@pytest.mark.parametrize(
    ("orig", "cand"),
    [
        # Condensed matter paraphrases
        (
            "Every gapped phase, if it exists, must be topological.",
            "Every gapped phase, if such a phase exists, must be topological.",
        ),
        (
            "Every gapped phase, if it exists, must be topological.",
            "Every gapped phase, when it exists, must be topological.",
        ),
        (
            "Every gapped phase, if it exists, must be topological.",
            "Every gapped phase, provided it exists, must be topological.",
        ),
        # HEP / QFT paraphrases (including reverse directions)
        (
            "An ultraviolet fixed point, provided it exists, determines the scaling dimensions.",
            "An ultraviolet fixed point, if it exists, determines the scaling dimensions.",
        ),
        (
            "The S-matrix pole, whenever it exists, corresponds to an asymptotic bound state.",
            "The S-matrix pole, if such a pole exists, corresponds to an asymptotic bound state.",
        ),
        # Statistical mechanics paraphrases
        (
            "The critical isotherm, assuming it exists, obeys hyperscaling.",
            "The critical isotherm, when it exists, obeys hyperscaling.",
        ),
        (
            "The equilibrium state, if such a state exists, satisfies detailed balance.",
            "The equilibrium state, should it exist, satisfies detailed balance.",
        ),
        # Quantum information paraphrases
        (
            "A Petz recovery map, if it exists, saturates the data-processing inequality.",
            "A Petz recovery map, provided that it exists, saturates the data-processing inequality.",
        ),
        (
            r"The logical code space, if a $G$-covariant encoder exists, achieves constant rate.",
            r"The logical code space, provided it exists under a $G$-covariant encoder, achieves constant rate.",
        ),
    ],
)
def test_conditional_existence_equivalent_paraphrases_zero_fp(orig: str, cand: str) -> None:
    rep = audit_draft(orig, cand)
    assert not any(a.code == "DROPPED_CONDITION" for a in rep.drift_alerts), rep.drift_alerts
    assert rep.fidelity_passed is True
    assert rep.missing_premises == []


def test_conditional_existence_independence_and_negative_controls() -> None:
    # 1. Keeping `if it exists` must NOT mask dropping an independent `Assuming` premise
    orig_both = r"Assuming $N$ is even, every continuum fixed point, if it exists, is unitary."
    cand_drop_assuming = r"For even $N$, every continuum fixed point, if it exists, is unitary."
    rep1 = audit_draft(orig_both, cand_drop_assuming)
    assert rep1.fidelity_passed is False
    assert any(a.code == "DROPPED_CONDITION" for a in rep1.drift_alerts)

    # 2. Keeping `Assuming` must NOT mask dropping `if it exists`
    cand_drop_ce = r"Assuming $N$ is even, every continuum fixed point is unitary."
    rep2 = audit_draft(orig_both, cand_drop_ce)
    assert rep2.fidelity_passed is False
    assert any("if it exists" in mp.lower() for mp in rep2.missing_premises)

    # 3. Unconditional `exists` verb must NOT trigger conditional_existence
    rep_uncond = audit_draft(
        "A bound state exists inside the superconducting vortex core.",
        "A bound state appears inside the superconducting vortex core.",
    )
    assert not any(a.code == "DROPPED_CONDITION" for a in rep_uncond.drift_alerts)
    assert rep_uncond.fidelity_passed is True

    # 4. Necessary condition `only if` must NOT be conflated with sufficient `if`
    rep_only_if = audit_draft(
        "A spontaneous magnetization arises only if a finite critical temperature exists.",
        "A spontaneous magnetization arises if a finite critical temperature exists.",
    )
    assert rep_only_if.fidelity_passed is False
    assert any(a.code in {"DROPPED_CONDITION", "QUANTIFIER_SHIFT"} for a in rep_only_if.drift_alerts)

    # 5. Negative existence (`if no such state exists`) must NOT equate to positive (`if it exists`)
    rep_neg = audit_draft(
        "If no such state exists, the decoding fidelity vanishes.",
        "If it exists, the decoding fidelity vanishes.",
    )
    assert rep_neg.fidelity_passed is False
    assert any(a.code == "NEGATION_SHIFT" for a in rep_neg.drift_alerts)


# ---------------------------------------------------------------------------
# 2. Backward-Compatible `abstract_core_symbols` (`asr.rules` & `asr.scanner`)
# ---------------------------------------------------------------------------


def test_rules_and_paper_context_abstract_core_symbols_backward_compat_and_merge(
    tmp_path: Path,
) -> None:
    # 1. Legacy `.asr-rules.yaml` & `paper_context.json` without `abstract_core_symbols` stay 100% compatible
    legacy_yaml = tmp_path / ".asr-rules.yaml"
    legacy_yaml.write_text(
        "banned_phrases:\n  - novel mechanism\nknown_symbols:\n  - H\n",
        encoding="utf-8",
    )
    legacy_rules = load_project_rules(legacy_yaml)
    assert legacy_rules.abstract_core_symbols == []

    legacy_ctx_path = tmp_path / "legacy_context.json"
    legacy_ctx_path.write_text(
        json.dumps({"source_main_tex": "main.tex", "defined_symbols": ["H"]}),
        encoding="utf-8",
    )
    legacy_ctx = load_paper_context(legacy_ctx_path)
    assert legacy_ctx.abstract_core_symbols == []

    # 2. Parsing, deduplication, save/load roundtrip, to_project_rules, and merge_rules_and_context
    v54_yaml = tmp_path / "v54.asr-rules.yaml"
    v54_yaml.write_text(
        """
known_symbols:
  - "N"
abstract_core_symbols:
  - "c"
  - "\\\\Delta"
  - "c"
""",
        encoding="utf-8",
    )
    rules = load_project_rules(v54_yaml)
    assert rules.abstract_core_symbols == ["c", r"\Delta"]

    ctx = PaperContext(
        source_main_tex="paper.tex",
        defined_symbols=["N", "L"],
        abstract_core_symbols=["$G$", "k"],
    )
    ctx_path = tmp_path / "paper_context.json"
    save_paper_context(ctx, ctx_path)
    reloaded = load_paper_context(ctx_path)
    assert reloaded.abstract_core_symbols == ["$G$", "k"]

    as_rules = reloaded.to_project_rules()
    assert as_rules.abstract_core_symbols == ["$G$", "k"]

    merged, _, _ = merge_rules_and_context(rules=rules, context=reloaded)
    assert merged is not None
    assert merged.abstract_core_symbols == ["$G$", "k", "c", r"\Delta"]


def test_abstract_symbol_budget_honors_abstract_core_symbols_across_subfields(
    tmp_path: Path,
) -> None:
    # QFT / stat-mech abstract with central charge `c`, scaling dimension `\Delta > 0`, flavor count `N >= 2`,
    # plus an unwhitelisted compound variable `\eta(x)`
    abs_prose = (
        r"We bound the central charge $c$ in $2\mathrm{D}$ conformal field theories with gap $\Delta > 0$ "
        r"for $N \ge 2$ flavors and auxiliary field $\eta(x)$."
    )

    # Without whitelist: `$c$`, `$\Delta > 0$`, `$N \ge 2$`, and `$\eta(x)$` are all flagged
    raw_disallowed = check_abstract_symbol_budget(abs_prose)
    assert len(raw_disallowed) == 4
    assert any(r"\eta(x)" in s for s in raw_disallowed)

    # Whitelisting `abstract_core_symbols` + `known_symbols`: only unwhitelisted `$\eta(x)$` remains
    filtered = check_abstract_symbol_budget(
        abs_prose,
        abstract_core_symbols=["c", r"\Delta"],
        known_symbols=["N"],
    )
    assert filtered == [r"$\eta(x)$"]

    # Passing `rules=ProjectRules(...)` (with `$...$` delimiters tolerated) behaves identically
    filtered_rules = check_abstract_symbol_budget(
        abs_prose,
        rules=ProjectRules(abstract_core_symbols=["$c$", r"$\Delta$"], known_symbols=["N"]),
    )
    assert filtered_rules == [r"$\eta(x)$"]

    # Negative control: whitelisting `N` must NOT exempt compound multi-symbol expression `$N \mid L$`
    compound_abs = r"We study quantum codes for $N \ge 2$ qudits satisfying $N \mid L$."
    assert check_abstract_symbol_budget(compound_abs, abstract_core_symbols=["N"]) == [r"$N \mid L$"]

    # End-to-end `scan_paper` + `build_paper_context` + `check_latex_build` invariance
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\begin{abstract}
We bound the central charge $c$ in $2\mathrm{D}$ conformal field theories with gap $\Delta > 0$ and $N \ge 2$.
\end{abstract}
\maketitle
\section{Introduction}
We define the central charge $c$, operator gap $\Delta$, and flavor count $N$.
\end{document}
""",
        encoding="utf-8",
    )
    (tmp_path / "main.log").write_text(
        "[1]\n[2]\nOutput written on main.pdf (2 pages, 41000 bytes).\n",
        encoding="utf-8",
    )

    # Before `.asr-rules.yaml`: abstract symbols flagged
    rep_no_rules, _ = scan_paper(main_tex)
    assert rep_no_rules.abstract_symbol_budget["checked"] is True
    assert rep_no_rules.abstract_symbol_budget["passed"] is False

    # With `.asr-rules.yaml` defining `abstract_core_symbols` & `known_symbols`: passes cleanly
    rules_path = tmp_path / ".asr-rules.yaml"
    rules_path.write_text(
        "abstract_core_symbols:\n  - 'c'\n  - '\\Delta'\nknown_symbols:\n  - 'N'\n",
        encoding="utf-8",
    )
    rep_with_rules, loaded_rules = scan_paper(main_tex, rules_path=rules_path)
    assert rep_with_rules.abstract_symbol_budget["checked"] is True
    assert rep_with_rules.abstract_symbol_budget["passed"] is True
    assert rep_with_rules.abstract_symbol_budget["disallowed_symbols"] == []
    assert loaded_rules is not None
    ctx = rep_with_rules.build_paper_context(loaded_rules)
    assert ctx.abstract_core_symbols == ["c", r"\Delta"]

    # Build check remains cleanly unaffected
    build_rep = check_latex_build(main_tex, run_build=False, page_limit=4)
    assert build_rep.status == "ok"
    assert build_rep.compiled_ok is True


def test_lint_physics_prose_abstract_honors_abstract_core_symbols_without_context_leak() -> None:
    abs_text = (
        r"We bound the central charge $c$ with bulk gap $\Delta > 0$ in $2\mathrm{D}$ theories "
        r"at flavor count $N \ge 2$."
    )

    # 1. Without rules: ABSTRACT_SYMBOL_BUDGET flags $c$, $\Delta > 0$, $N \ge 2$
    rep_plain = lint_physics_prose(abs_text, is_abstract=True, profile="prl_main")
    assert any(i.rule_id == "ABSTRACT_SYMBOL_BUDGET" for i in rep_plain.issues)

    # 2. With `abstract_core_symbols` + `known_symbols` on ProjectRules: passes cleanly
    rep_allowed = lint_physics_prose(
        abs_text,
        is_abstract=True,
        profile="prl_main",
        rules=ProjectRules(abstract_core_symbols=["c", r"\Delta"], known_symbols=["N"]),
    )
    assert not any(i.rule_id == "ABSTRACT_SYMBOL_BUDGET" for i in rep_allowed.issues)

    # 3. Negative control (`--context`-only pattern): `exempt_symbols=set()` with body `defined_symbols`
    #    merged into `rules.known_symbols` MUST NOT leak non-abstract body symbols (`\eta(x)`, `N`) into
    #    the PRL Abstract allowlist, while still honoring `rules.abstract_core_symbols` (`c`, `\Delta`).
    ctx = PaperContext(
        source_main_tex="paper.tex",
        defined_symbols=["N", r"\eta(x)"],
        abstract_core_symbols=["c", r"\Delta"],
    )
    eff_rules, _, _ = merge_rules_and_context(rules=None, context=ctx)
    abs_with_body_sym = (
        r"We bound the central charge $c$ with bulk gap $\Delta > 0$ in $2\mathrm{D}$ theories "
        r"using auxiliary field $\eta(x)$."
    )
    rep_ctx_only = lint_physics_prose(
        abs_with_body_sym,
        is_abstract=True,
        profile="prl_main",
        rules=eff_rules,
        exempt_symbols=set(),
    )
    budget_issues = [i for i in rep_ctx_only.issues if i.rule_id == "ABSTRACT_SYMBOL_BUDGET"]
    assert len(budget_issues) == 1
    assert r"\eta(x)" in budget_issues[0].span
    assert "$c$" not in budget_issues[0].span
    assert r"\Delta" not in budget_issues[0].span

    # 4. Combined `--rules` + `--context`: `exempt_symbols` carries static `.asr-rules.yaml` `known_symbols`
    rep_both = lint_physics_prose(
        abs_text,
        is_abstract=True,
        profile="prl_main",
        rules=eff_rules,
        exempt_symbols={"N"},
    )
    assert not any(i.rule_id == "ABSTRACT_SYMBOL_BUDGET" for i in rep_both.issues)

