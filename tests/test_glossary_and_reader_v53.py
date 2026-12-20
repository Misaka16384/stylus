"""Black-box unit and integration tests for Stylus v5.3.0 glossary/domain screening & reader-path locators."""

from __future__ import annotations

from pathlib import Path

import pytest

from asr.build_check import check_latex_build
from asr.glossary_audit import (
    NON_PHYSICS_DOMAIN_CLUES_CAP,
    NON_STANDARD_GLOSSARY_CAP,
    SYMBOL_ROLE_VARIANTS_CAP,
    TERMINOLOGY_DUPLICATE_CLUES_CAP,
    TERMINOLOGY_INVENTORY_CAP,
    audit_terminology_and_domain,
)
from asr.reader_locators import (
    SKIM_VIEW_CAP,
    audit_reader_path,
    build_skim_view,
)
from asr.rules import ProjectRules, SymbolDecayRules, ToneRules
from asr.scanner import SourceLine, scan_paper


def _make_lines(entries: list[tuple[str, int, str, str, int]]) -> list[SourceLine]:
    return [
        SourceLine(file=f, line_no=lno, text=txt, region=reg, paragraph_id=pid)
        for f, lno, txt, reg, pid in entries
    ]


def _make_pdf(path: Path, text: str) -> Path:
    fitz = pytest.importorskip("pymupdf")
    import html

    doc = fitz.open()
    try:
        page = doc.new_page()
        html_body = "<br>".join(html.escape(line) for line in text.splitlines())
        page.insert_htmlbox(
            fitz.Rect(50, 50, 550, 750),
            f"<div style='font-size:11pt'>{html_body}</div>",
        )
        doc.save(str(path))
    finally:
        doc.close()
    return path


# ---------------------------------------------------------------------------
# 1. Glossary, Symbol-Role Variants, Duplicate Clues & Domain Register
# ---------------------------------------------------------------------------


def test_glossary_six_regions_symbol_roles_duplicates_and_domain_exemptions(
    tmp_path: Path,
) -> None:
    _make_pdf(
        tmp_path / "fig_phase.pdf",
        "Phase diagram of the driven pendulum\n"
        "renormalized coupling: K\n"
        "edge gap (Δ)\n"
        "checksum surrogate\n"
        "decoder kernel\n",
    )

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\begin{abstract}
We study a driven pendulum with \emph{sector folding} and unit cell symmetry.
\end{abstract}
\maketitle
\section{Introduction}
We define the ``parity-twist'' invariant and examine a standard Heisenberg model.
The unit cell hosts an excitation gap $\Delta$, while later the spectral gap $\Delta$ closes.
Here $N$ denotes the number of sites on the Heisenberg model lattice.
We introduce a boundary checksum wrapper and a fault-tolerant decoder register.
\begin{figure}
\includegraphics{fig_phase.pdf}
\caption{Schematic showing renormalized coupling $K$ and unit-cell layout.}
\label{fig:phase}
\end{figure}
\section{Formalism}
Here $N$ represents the number of particles in the driven pendulum.
We relate $K$ to the coupling constant, later $K$ denotes the effective coupling, and finally $K$ gives the wave vector.
We track \emph{sector folding} and the effective coupling across the phase diagram.
\appendix
\section{Appendix Details}
In the appendix we revisit \emph{sector folding} and the parity-twist invariant.
\end{document}
""",
        encoding="utf-8",
    )

    sm_tex = tmp_path / "supplement.tex"
    sm_tex.write_text(
        r"""
\documentclass[aps,prl,onecolumn]{revtex4-2}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\section{SM Checks}\label{sm:checks}
In the supplement we compute the edge gap and \emph{sector folding} for the driven pendulum.
We also test a surrogate embedding and a solver kernel.
\end{document}
""",
        encoding="utf-8",
    )

    rep, _ = scan_paper(main_tex, sm_tex=sm_tex)

    # Visibility lens only: zero pass/fail keys anywhere in v5.3 outputs
    for d in (rep.skim_view, rep.reader_path_clues):
        assert "passed" not in d
        assert "failed" not in d

    # 1. terminology_inventory across all 6 regions
    inv_by_norm = {item["normalized"]: item for item in rep.terminology_inventory}
    assert "sector folding" in inv_by_norm
    rc = inv_by_norm["sector folding"]["region_counts"]
    assert set(rc.keys()) == {"abstract", "main", "caption", "figure_pdf", "appendix", "supplement"}
    assert rc["abstract"] >= 1 and rc["main"] >= 1 and rc["appendix"] >= 1 and rc["supplement"] >= 1
    assert "edge gap" in inv_by_norm
    assert inv_by_norm["edge gap"]["region_counts"]["figure_pdf"] >= 1
    assert inv_by_norm["edge gap"]["region_counts"]["supplement"] >= 1
    assert rep.structure_summary["total_terminology_inventory"] >= len(rep.terminology_inventory)

    # 2. symbol_role_variants: #3 synonym_drift_on_symbol, #6 dual_object_candidate, and mixed
    srv_by_sym = {item["symbol"]: item for item in rep.symbol_role_variants}
    assert r"\Delta" in srv_by_sym
    assert srv_by_sym[r"\Delta"]["clue_kind"] == "synonym_drift_on_symbol"
    assert {"excitation gap", "spectral gap"} <= {v["term"].lower() for v in srv_by_sym[r"\Delta"]["variants"]}

    assert "N" in srv_by_sym
    assert srv_by_sym["N"]["clue_kind"] == "dual_object_candidate"
    assert {"number of sites", "number of particles"} <= {
        v["term"].lower() for v in srv_by_sym["N"]["variants"]
    }

    assert "K" in srv_by_sym
    assert srv_by_sym["K"]["clue_kind"] == "mixed"
    assert srv_by_sym["K"]["variant_count"] >= 3

    # 3. terminology_duplicate_clues: orthographic_variant, shared_head_overlap, region_split_synonym
    dup_kinds = {c["cluster_kind"]: c for c in rep.terminology_duplicate_clues}
    assert "orthographic_variant" in dup_kinds
    assert {"unit cell", "unit-cell"} <= set(dup_kinds["orthographic_variant"]["terms"])
    assert "shared_head_overlap" in dup_kinds
    assert "region_split_synonym" in dup_kinds

    # 4. non_standard_glossary excludes standard textbook phrases (`phase diagram`, `heisenberg model`)
    ns_by_norm = {item["normalized"]: item for item in rep.non_standard_glossary}
    assert "sector folding" in ns_by_norm
    assert "parity-twist" in ns_by_norm
    assert "phase diagram" in inv_by_norm and "phase diagram" not in ns_by_norm
    assert "heisenberg model" in inv_by_norm and "heisenberg model" not in ns_by_norm

    # 5. non_physics_domain_clues: two-tier CS import vs context-sensitive CS-adjacent
    dom_by_stem = {item["matched_stem"]: item for item in rep.non_physics_domain_clues}
    assert dom_by_stem["wrapper"]["tier"] == "cs_engineering_import"
    assert dom_by_stem["checksum"]["tier"] == "cs_engineering_import"
    assert dom_by_stem["surrogate"]["tier"] == "cs_engineering_import"
    assert dom_by_stem["embedding"]["tier"] == "cs_engineering_import"
    assert dom_by_stem["decoder"]["tier"] == "context_sensitive_cs_adjacent"
    assert dom_by_stem["register"]["tier"] == "context_sensitive_cs_adjacent"
    assert dom_by_stem["kernel"]["tier"] == "context_sensitive_cs_adjacent"
    assert "figure_pdf" in dom_by_stem["checksum"]["regions"]
    assert rep.structure_summary["non_physics_domain_counts"]["cs_engineering_import"] >= 4
    assert rep.structure_summary["non_physics_domain_counts"]["context_sensitive_cs_adjacent"] >= 3

    # 6. Whitelist & canonical_glossary exemptions (`allowed_jargon`, `allowed_compounds`, `canonical_glossary`)
    rules_path = tmp_path / ".asr-rules.yaml"
    rules_path.write_text(
        """
allowed_jargon:
  - "decoder"
  - "kernel"
allowed_compounds:
  - "parity-twist"
canonical_glossary:
  "sector folding":
    aliases: ["folded sector"]
""",
        encoding="utf-8",
    )
    rep_wl, _ = scan_paper(main_tex, sm_tex=sm_tex, rules_path=rules_path)
    wl_stems = {item["matched_stem"] for item in rep_wl.non_physics_domain_clues}
    assert "decoder" not in wl_stems
    assert "kernel" not in wl_stems
    assert "wrapper" in wl_stems  # non-exempt CS import stays flagged

    wl_ns = {item["normalized"] for item in rep_wl.non_standard_glossary}
    assert "sector folding" not in wl_ns
    assert "parity-twist" not in wl_ns


def test_glossary_audit_caps_and_precap_totals() -> None:
    lines: list[SourceLine] = []
    lno = 1
    pid = 1
    # Generate >80 explicit terms, >60 non-standard glossary terms, >40 symbol role variants,
    # >40 duplicate clues, and >40 non-physics domain clues.
    for i in range(90):
        # Distinct explicit coined term + non-standard hyphen compound
        lines.append(
            SourceLine(
                file="m.tex",
                line_no=lno,
                text=rf"We introduce \emph{{modterm{i:03d} sector}} and a modcmp{i:03d}-twisted mode.",
                region="main",
                paragraph_id=pid,
            )
        )
        lno += 1
        pid += 1

    # >45 symbols with 2 conflicting role names each (S_0..S_44)
    for i in range(45):
        lines.append(
            SourceLine(
                file="m.tex",
                line_no=lno,
                text=(
                    rf"Let $S_{{{i}}}$ be the spin gap, and elsewhere $S_{{{i}}}$ denotes the bond flux."
                ),
                region="main",
                paragraph_id=pid,
            )
        )
        lno += 1
        pid += 1

    # >45 orthographic variants (`modort{i} cell` vs `modort{i}-cell`)
    for i in range(45):
        lines.append(
            SourceLine(
                file="m.tex",
                line_no=lno,
                text=(
                    rf"The \emph{{modort{i:02d} cell}} and \emph{{modort{i:02d}-cell}} match."
                ),
                region="main",
                paragraph_id=pid,
            )
        )
        lno += 1
        pid += 1

    # >45 distinct domain clues (`prefix{i} wrapper`)
    for i in range(45):
        lines.append(
            SourceLine(
                file="m.tex",
                line_no=lno,
                text=rf"We use a tag{i:02d} wrapper here.",
                region="main",
                paragraph_id=pid,
            )
        )
        lno += 1
        pid += 1

    res = audit_terminology_and_domain(lines)
    counts = res["counts"]
    assert len(res["terminology_inventory"]) == TERMINOLOGY_INVENTORY_CAP == 80
    assert counts["total_terminology_inventory"] > 80
    assert len(res["symbol_role_variants"]) == SYMBOL_ROLE_VARIANTS_CAP == 40
    assert counts["total_symbol_role_variants"] >= 45
    assert len(res["terminology_duplicate_clues"]) == TERMINOLOGY_DUPLICATE_CLUES_CAP == 40
    assert counts["total_terminology_duplicate_clues"] >= 45
    assert len(res["non_standard_glossary"]) == NON_STANDARD_GLOSSARY_CAP == 60
    assert counts["total_non_standard_glossary"] > 60
    assert len(res["non_physics_domain_clues"]) == NON_PHYSICS_DOMAIN_CLUES_CAP == 40
    assert counts["total_non_physics_domain_clues"] >= 45


# ---------------------------------------------------------------------------
# 2. Skim View & Reader-Path Locators (All 6 Items + Caps + Overrides)
# ---------------------------------------------------------------------------


def test_skim_view_order_caps_and_scan_integration(tmp_path: Path) -> None:
    paras = [
        f"Paragraph {i} leads with a physical claim on the Ising chain. Second sentence adds detail."
        for i in range(1, 126)
    ]
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        "\\documentclass[aps,prl]{revtex4-2}\n\\begin{document}\n\\section{Results}\n"
        "Opening claim for the driven pendulum. Extra sentence.\n\n"
        "\\begin{figure}\n\\caption{First figure summary. Second caption sentence.}\n\\label{fig:1}\n\\end{figure}\n\n"
        + "\n\n".join(paras)
        + "\n\\end{document}\n",
        encoding="utf-8",
    )

    rep, _ = scan_paper(main_tex)
    sv = rep.skim_view
    assert sv["rule_id"] == "SKIM_VIEW"
    assert sv["truncated"] is True
    assert sv["total_entries"] == 127
    assert len(sv["entries"]) == SKIM_VIEW_CAP == 120
    assert rep.structure_summary["total_skim_view_entries"] == 127

    # Document order preserved: opening paragraph_lead -> fig:1 figure_caption -> Paragraph 1 ...
    assert sv["entries"][0]["kind"] == "paragraph_lead"
    assert "Opening claim" in sv["entries"][0]["first_sentence"]
    assert sv["entries"][1]["kind"] == "figure_caption"
    assert sv["entries"][1]["section"] == "fig:1"
    assert sv["entries"][1]["first_sentence"] == "First figure summary."


def test_reader_path_all_six_locators_exemptions_and_overrides() -> None:
    filler_260 = " ".join(["spin"] * 260)
    lines = _make_lines(
        [
            # Abstract symbols must NOT pre-warm Main; question in abstract allowed by default
            ("main.tex", 1, r"\begin{abstract}", "abstract", 1),
            ("main.tex", 2, r"Can a fast drive stabilize $\Delta$? We study a spin chain.", "abstract", 1),
            ("main.tex", 3, r"\end{abstract}", "abstract", 1),
            # Intro: question allowed by default
            ("main.tex", 5, r"\section{Introduction}", "main", 2),
            ("main.tex", 6, r"When does the driven pendulum stabilize? We analyze two regimes.", "main", 2),
            ("main.tex", 7, r"To answer this question, we show that time-reversal symmetry and reflection symmetry coexist.", "main", 3),
            ("main.tex", 8, r"This yields a bare structure and a band structure with a crystal structure.", "main", 3),
            ("main.tex", 9, r"We consider $H_{\alpha}$, $H_{\beta}$, $H_{\gamma}$, $H_{\delta}$, $H_i$, $H_j$, $H_0$, $H_1$.", "main", 3),
            # Early concrete example before theorem
            ("main.tex", 10, r"For example, the two-site Ising chain illustrates the excitation gap $\Delta$, flux $\Phi$, and map $\tau$.", "main", 4),
            # First theorem arrival
            ("main.tex", 12, r"\begin{theorem}", "main", 5),
            ("main.tex", 13, r"Every symmetric phase preserves the gap.", "main", 5),
            ("main.tex", 14, r"\end{theorem}", "main", 5),
            # Sec 2: display-math refreshes \Phi; question in body flagged; propagate with/without physics context
            ("main.tex", 16, r"\section{Model}", "main", 6),
            ("main.tex", 17, filler_260 + ".", "main", 6),
            ("main.tex", 19, r"\begin{equation}", "main", 7),
            ("main.tex", 20, r"\Phi = 2 \Phi .", "main", 7),
            ("main.tex", 21, r"\end{equation}", "main", 7),
            ("main.tex", 23, r"Why does this convention propagate across every table?", "main", 8),
            ("main.tex", 24, r"In contrast, spinon excitations propagate ballistically along the wave front.", "main", 8),
            ("main.tex", 25, r"Setting aside higher-order corrections, the scaling remains simple.", "main", 8),
            # Symbol-heavy consecutive paragraphs without figure ref or physical-argument cue
            ("main.tex", 26, r"First heavy step combines $A_1$, $B_1$, $C_1$, and $E_1$ formally.", "main", 9),
            ("main.tex", 28, r"Second heavy step evaluates $A_2$, $B_2$, $C_2$, and $E_2$ algebraically.", "main", 10),
            # Sec 3: >= 250w & >= 2 sections gap for \Delta (unanchored -> triggers) and \tau (with Eq. backref -> suppressed)
            ("main.tex", 30, r"\section{Results}", "main", 11),
            ("main.tex", 31, r"We evaluate $\Delta$ and $\Phi$ directly in this regime.", "main", 11),
            ("main.tex", 32, r"Next we summarize the numerical trend across chain lengths.", "main", 11),
            ("main.tex", 33, r"Recalling Eq.~\eqref{eq:1}, $\tau$ preserves the spectrum.", "main", 12),
            # Caption question flagged by default
            ("main.tex", 35, r"\begin{figure}", "main", 13),
            ("main.tex", 36, r"\caption{Does the spectrum close at the critical point?}", "main", 13),
            ("main.tex", 37, r"\label{fig:spec}", "main", 13),
            ("main.tex", 38, r"\end{figure}", "main", 13),
        ]
    )

    rp = audit_reader_path(lines)
    assert rp["rule_id"] == "READER_PATH_CLUES"
    assert rp["decay_config"] == {
        "main_decay_words": 250,
        "main_decay_sections": 2,
        "sm_decay_words": 500,
    }

    # 1. main_symbol_decay_clues: \Delta triggers ("both"), \Phi refreshed by display math (suppressed), \tau has backref (suppressed)
    decay_by_sym = {c["symbol"]: c for c in rp["main_symbol_decay_clues"]}
    assert r"\Delta" in decay_by_sym
    assert decay_by_sym[r"\Delta"]["trigger_reason"] == "both"
    assert r"\Phi" not in decay_by_sym
    assert r"\tau" not in decay_by_sym

    # 2. symbol_heavy_stretches
    assert len(rp["symbol_heavy_stretches"]) == 1
    assert rp["symbol_heavy_stretches"][0]["paragraph_count"] == 2
    assert rp["symbol_heavy_stretches"][0]["max_active_symbols"] >= 4

    # 3. tone_and_question_clues (defaults: body & caption flagged, abstract & intro allowed)
    q_regions = {q["region"] for q in rp["tone_and_question_clues"]}
    assert q_regions == {"body", "caption"}

    # 4. narrative_and_lexical_clues (all 5 kinds + exemptions)
    nl_clues = rp["narrative_and_lexical_clues"]
    nl_kinds = {c["kind"] for c in nl_clues}
    assert {
        "flat_pivot",
        "dangling_this",
        "vague_abstract_noun",
        "physics_overloaded_verb",
        "bare_overloaded_qualifier",
    } <= nl_kinds
    # Check propagate exemption (line 24 has physics context -> not flagged; line 23 flagged)
    prop_locs = {c["location"] for c in nl_clues if c["kind"] == "physics_overloaded_verb"}
    assert "main.tex:23" in prop_locs
    assert "main.tex:24" not in prop_locs
    # Check band/crystal structure exempted (only 1 bare `structure` on line 8)
    vague_hits = [c for c in nl_clues if c["kind"] == "vague_abstract_noun"]
    assert len(vague_hits) == 1

    # 5. subscript_proliferation_clues: H has 4 non-trivial subscripts (\alpha..\delta), routine {i, j, 0, 1} excluded
    sub_by_base = {c["base_symbol"]: c for c in rp["subscript_proliferation_clues"]}
    assert "H" in sub_by_base
    assert sub_by_base["H"]["variant_count"] == 4

    # 6. main_theorem_arrival
    mta = rp["main_theorem_arrival"]
    assert mta["location"] == "main.tex:12"
    assert mta["early_concrete_example_before_theorem"] is True
    assert mta["first_example_location"] == "main.tex:10"

    # ToneRules override: allow questions in body/caption, disallow in abstract/intro
    rp_tone = audit_reader_path(
        lines,
        tone_rules=ToneRules(
            allow_questions_in_abstract=False,
            allow_questions_in_intro=False,
            allow_questions_in_body=True,
            allow_questions_in_captions=True,
        ),
    )
    assert {q["region"] for q in rp_tone["tone_and_question_clues"]} == {"abstract", "intro"}

    # SymbolDecayRules override + validation (< 1 raises ValueError)
    rp_decay_high = audit_reader_path(
        lines,
        symbol_decay=SymbolDecayRules(main_words=500, main_sections=5, sm_words=500),
    )
    assert rp_decay_high["main_symbol_decay_clues"] == []

    with pytest.raises(ValueError, match=">= 1"):
        audit_reader_path(lines, main_decay_words=0)


# ---------------------------------------------------------------------------
# 3. Visibility Lens Only Guarantee (Zero Build Downgrades)
# ---------------------------------------------------------------------------


def test_visibility_lens_only_never_downgrades_check_build(tmp_path: Path) -> None:
    tex_file = tmp_path / "paper.tex"
    tex_file.write_text(
        r"""
\documentclass[aps,prl]{revtex4-2}
\begin{document}
\section{Introduction}
We introduce a checksum wrapper $W$ and a vague structure.
\section{Model}
Why does this hold? We study $H_{\alpha}$, $H_{\beta}$, $H_{\gamma}$, $H_{\delta}$.
\end{document}
""",
        encoding="utf-8",
    )
    (tmp_path / "paper.log").write_text(
        "[1]\n[2]\nOutput written on paper.pdf (2 pages, 42000 bytes).\n",
        encoding="utf-8",
    )
    rep, _ = scan_paper(tex_file)
    assert len(rep.non_physics_domain_clues) >= 1
    assert len(rep.reader_path_clues["tone_and_question_clues"]) >= 1
    assert len(rep.reader_path_clues["subscript_proliferation_clues"]) >= 1

    build_rep = check_latex_build(tex_file, run_build=False, page_limit=4)
    assert build_rep.status == "ok"
    assert build_rep.compiled_ok is True


# ---------------------------------------------------------------------------
# 4. Regression Tests for Single-Line Paragraphs & Font-Macro Subscripts
# ---------------------------------------------------------------------------


def test_regression_single_line_paragraph_local_reanchor_isolation(tmp_path: Path) -> None:
    """Single-line paragraphs must isolate nearby paragraph_id/distant cues from local backrefs."""
    spacer_260 = " ".join(["lattice"] * 260)
    distant_lead = " ".join(["spin"] * 35)  # > 120 chars separating distant sentence from target symbol
    single_line_main = tmp_path / "main.tex"
    single_line_main.write_text(
        rf"""\documentclass[aps,prl]{{revtex4-2}}
\begin{{document}}
\section{{Introduction}}
We study a driven spin chain with excitation gap $\Delta$, gauge flux $\Phi$, translation $\tau$, and frequency $\Omega$.

\section{{Model}}
{spacer_260}.

\section{{Results}}
As shown in Eq.~\eqref{{eq:prev}}, the baseline regime is defined below

Now $\Delta$ controls the asymptotic boundary scaling without any local back-reference.

Meanwhile Fig.~\ref{{fig:1}} shows the setup where {distant_lead} is given by a standard Ising chain, and now $\Phi$ determines the critical regime. In addition, Eq.~\eqref{{eq:tau}} fixes $\tau$, and we reintroduce $\Omega$ via recall of the drive period.

Another note with Eq.~\eqref{{eq:tail}} is defined here
\end{{document}}
""",
        encoding="utf-8",
    )

    rep, _ = scan_paper(single_line_main)
    decay_by_sym = {c["symbol"]: c for c in rep.reader_path_clues["main_symbol_decay_clues"]}

    # Neighboring paragraphs (different paragraph_id) with \eqref / `defined`, and distant
    # `Fig.~\ref{fig:1}` / `where` / `given by` inside the same single-line paragraph, MUST NOT mask decay.
    assert r"\Delta" in decay_by_sym
    assert r"\Phi" in decay_by_sym
    # Local sentence-window \eqref{eq:...} and `reintroduce`/`recall` MUST exempt \tau and \Omega.
    assert r"\tau" not in decay_by_sym
    assert r"\Omega" not in decay_by_sym


def test_regression_font_macro_subscripts_exempt_while_physics_subscripts_trigger() -> None:
    """Font macros (\\mathbf, \\boldsymbol, \\bm, \\mathsf, \\mathtt) must not trigger subscript proliferation."""
    lines = _make_lines(
        [
            ("main.tex", 1, r"\section{Model}", "main", 1),
            (
                "main.tex",
                2,
                (
                    r"We evaluate $\mathbf{1}_{A}$, $\mathbf{1}_{B}$, $\mathbf{1}_{C}$, $\mathbf{1}_{D}$, "
                    r"$\boldsymbol{x}_{a}$, $\boldsymbol{x}_{b}$, $\boldsymbol{x}_{c}$, $\boldsymbol{x}_{d}$, "
                    r"$\bm{v}_{a}$, $\bm{v}_{b}$, $\bm{v}_{c}$, $\bm{v}_{d}$, "
                    r"$\mathsf{P}_{a}$, $\mathsf{P}_{b}$, $\mathsf{P}_{c}$, $\mathsf{P}_{d}$, and "
                    r"$\mathtt{T}_{a}$, $\mathtt{T}_{b}$, $\mathtt{T}_{c}$, $\mathtt{T}_{d}$."
                ),
                "main",
                1,
            ),
            (
                "main.tex",
                3,
                r"The total Hamiltonian decomposes as $H_{\mathrm{int}} + H_{\mathrm{kin}} + H_{\mathrm{drive}} + H_{\mathrm{bath}}$.",
                "main",
                2,
            ),
        ]
    )

    rp = audit_reader_path(lines)
    sub_clues = rp["subscript_proliferation_clues"]
    bases = {c["base_symbol"] for c in sub_clues}

    assert bases == {"H"}
    h_clue = sub_clues[0]
    assert h_clue["variant_count"] == 4
    for banned_base in (r"\mathbf", r"\boldsymbol", r"\bm", r"\mathsf", r"\mathtt"):
        assert banned_base not in bases

