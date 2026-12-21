"""Comprehensive unit tests for ASR v4: `.asr-rules.yaml`, `PaperContext`, `pdf_render`, `scanner`, and context-aware `audit`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from asr.audit import audit_draft, check_skeleton_drift
from asr.env import detect_environment
from asr.pdf_render import detect_pdf_renderer, parse_page_spec, render_pdf_pages
from asr.rules import (
    NotationRules,
    PaperContext,
    ProjectRules,
    SymbolDecayRules,
    ToneRules,
    find_project_rules,
    load_paper_context,
    load_project_rules,
    merge_rules_and_context,
    save_paper_context,
)
from asr.scanner import SourceLine, scan_paper


# ---------------------------------------------------------------------------
# 1. ProjectRules (`.asr-rules.yaml`) & PaperContext
# ---------------------------------------------------------------------------


def test_rules_upward_discovery_and_context_merge(tmp_path: Path) -> None:
    rules_file = tmp_path / ".asr-rules.yaml"
    rules_file.write_text(
        """
banned_phrases:
  - "new mechanism"
  - "first"
preferred_terms:
  "algebraic decay": "power-law decay"
known_acronyms:
  - "HOCA"
known_symbols:
  - "\\\\Rx"
allowed_compounds:
  - "reflection-twisted"
notation_rules:
  uppercase_dimension_d: true
  max_chained_equalities: 3
""",
        encoding="utf-8",
    )
    nested = tmp_path / "sections" / "sec1"
    nested.mkdir(parents=True)

    discovered = find_project_rules(nested)
    assert discovered is not None
    assert discovered.resolve() == rules_file.resolve()

    loaded = load_project_rules(discovered)
    assert loaded.banned_phrases == ["new mechanism", "first"]
    assert loaded.preferred_terms["algebraic decay"] == "power-law decay"
    assert loaded.notation_rules.uppercase_dimension_d is True
    assert loaded.notation_rules.max_chained_equalities == 3

    ctx = PaperContext(
        source_main_tex=str(tmp_path / "main.tex"),
        known_acronyms=["KW"],
        defined_symbols=["\\Delta"],
        approved_rephrases={"interaction's geometry": "spatial support of a single interaction"},
        banned_phrases=["computational tool"],
        rules_path=str(rules_file),
    )
    ctx_path = tmp_path / "paper_context.json"
    save_paper_context(ctx, ctx_path)
    reloaded = load_paper_context(ctx_path)
    assert reloaded.approved_rephrases["interaction's geometry"] == "spatial support of a single interaction"

    eff_rules, eff_acronyms, approved = merge_rules_and_context(
        rules=loaded,
        context=reloaded,
        extra_known_acronyms={"MPS"},
    )
    assert eff_rules is not None
    assert {"HOCA", "KW", "MPS"} <= eff_acronyms
    assert approved["interaction's geometry"] == "spatial support of a single interaction"
    assert approved["algebraic decay"] == "power-law decay"
    assert "new mechanism" in eff_rules.banned_phrases
    assert "computational tool" in eff_rules.banned_phrases


def test_detect_env_discovers_project_rules_and_pdf_renderer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rules_file = tmp_path / ".asr-rules.yaml"
    rules_file.write_text("banned_phrases: ['first']\n", encoding="utf-8")
    nested = tmp_path / "paper"
    nested.mkdir()

    monkeypatch.setattr("asr.env.detect_pdf_renderer", lambda: ("pdftoppm", "/usr/bin/pdftoppm"))
    rep = detect_environment(nested, check_server=False)
    assert rep.project_rules_path == str(rules_file.resolve())
    assert rep.pdf_renderer == "pdftoppm"


# ---------------------------------------------------------------------------
# 2. PDF Renderer (`asr.pdf_render`)
# ---------------------------------------------------------------------------


def test_parse_page_spec_valid_and_invalid() -> None:
    assert parse_page_spec(None) is None
    assert parse_page_spec("") is None
    assert parse_page_spec("1-3,5,2,8-9") == [1, 2, 3, 5, 8, 9]

    for bad in ["0", "3-1", "abc", "1-x"]:
        with pytest.raises(ValueError):
            parse_page_spec(bad)


def test_render_pdf_pages_mocked_pdftoppm_and_missing_renderer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pdf = tmp_path / "paper.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    out_dir = tmp_path / "pages"

    # Case 1: Missing renderer raises clear RuntimeError with install hint
    monkeypatch.setattr("asr.pdf_render.detect_pdf_renderer", lambda: (None, None))
    with pytest.raises(RuntimeError, match="No PDF renderer found"):
        render_pdf_pages(fake_pdf, out_dir)

    # Case 2: Mocked pdftoppm backend produces PNGs
    monkeypatch.setattr("asr.pdf_render.detect_pdf_renderer", lambda: ("pdftoppm", "/usr/bin/pdftoppm"))

    def _fake_run(cmd, **_kwargs):
        prefix = Path(cmd[-1])
        # `-f pg -l pg` writes page-<pg>.png
        pg = cmd[cmd.index("-f") + 1] if "-f" in cmd else "1"
        Path(f"{prefix}-{pg}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("asr.pdf_render.subprocess.run", _fake_run)
    res = render_pdf_pages(fake_pdf, out_dir, pages="1-2", dpi=150)
    assert res.backend == "pdftoppm"
    assert res.pages_rendered == [1, 2]
    assert len(res.image_paths) == 2
    assert all(Path(p).is_file() for p in res.image_paths)

    # Invalid DPI fails with ValueError
    with pytest.raises(ValueError, match="DPI"):
        render_pdf_pages(fake_pdf, out_dir, dpi=50)

    # detect_pdf_renderer returns clean tuple without crashing
    bname, _ = detect_pdf_renderer()
    assert bname in (None, "pdftoppm", "mutool", "pypdfium2", "fitz")


# ---------------------------------------------------------------------------
# 3. Whole-Manuscript Multi-File Scanner (`asr.scanner`)
# ---------------------------------------------------------------------------


def _write_demo_manuscript(root: Path) -> tuple[Path, Path]:
    (root / "macros.tex").write_text(
        r"\newcommand{\Rx}{R_x}" + "\n" + r"\newcommand{\Qop}{\mathcal{Q}}" + "\n",
        encoding="utf-8",
    )
    (root / ".asr-rules.yaml").write_text(
        """
banned_phrases:
  - "new mechanism"
preferred_terms:
  "algebraic decay": "power-law decay"
""",
        encoding="utf-8",
    )
    (root / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "main.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")

    sections_dir = root / "sections"
    sections_dir.mkdir()
    (sections_dir / "sec1_intro.tex").write_text(
        r"""
\letterhead{Introduction}{sec:intro}
We study a new mechanism in a spin chain with Hamiltonian $H = -J \sum_j Z_j Z_{j+1}$,
where $J$ denotes the ferromagnetic coupling. Using FQH states and QSD protocols (without re-expanding FQH),
one interaction's geometry encodes a reflection-twisted constraint with algebraic decay.
A single-use label called rare quantum invariant (RQI) appears here once.
The quantities $\Qop$ and $\Lambda$ recur throughout: $\Qop$ and $\Lambda$.
Also we consider a symmetry transformation (acting via $\Rx$ on each spin) before discussing $\Rx$ further.
See Supplemental Material~\cite{SM} and SM Sec. I for details.
\begin{figure}
\includegraphics[width=\columnwidth]{fig1}
\caption{Panel (a) shows $\Qop$ and panel b) plots FQH response.}
\label{fig:1}
\end{figure}
\begin{figure}
\includegraphics[width=\columnwidth]{missing_fig}
\caption{Summary of panel (a) behavior.}
\label{fig:2}
\end{figure}
""",
        encoding="utf-8",
    )
    (sections_dir / "sec2_setup.tex").write_text(
        r"""
\letterhead{Formal Setup}{sec:setup}
\begin{definition}
First formal definition block with extra background discussion """ + ("word " * 150) + r"""
\end{definition}
\begin{definition}
Second formal definition block """ + ("word " * 150) + r"""
\end{definition}
\begin{definition}
Third formal definition block """ + ("word " * 150) + r"""
\end{definition}
\letterhead{Main Theorem}{sec:thm}
\begin{theorem}
For every odd prime $p$, the gap vanishes.
\end{theorem}
""",
        encoding="utf-8",
    )

    main_tex = root / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\input{macros}
\begin{document}
\begin{abstract}
We analyze fractional quantum Hall (FQH) states where one interaction's geometry encodes $\Qop$.
\end{abstract}
\maketitle
\input{sections/sec1_intro}
\input{sections/sec2_setup}
\end{document}
""",
        encoding="utf-8",
    )

    sm_tex = root / "supplement.tex"
    sm_sections = "\n".join(
        f"\\section{{SM Section {i}}}\n\\subsection{{Sub {i}}}\n\\subsubsection{{Deep {i}}}\nText {i}.\n"
        for i in range(1, 7)
    )
    sm_tex.write_text(
        "\\documentclass{revtex4-2}\n\\begin{document}\n" + sm_sections + "\\end{document}\n",
        encoding="utf-8",
    )
    return main_tex, sm_tex


def test_scan_paper_full_layers_abc_and_context_export(tmp_path: Path) -> None:
    main_tex, sm_tex = _write_demo_manuscript(tmp_path)
    report, eff_rules = scan_paper(main_tex, sm_tex=sm_tex)

    assert eff_rules is not None
    assert len(report.files_scanned) == 5  # main + macros + 2 sections + supplement
    assert report.missing_includes == []
    assert "\\Rx" in report.custom_macros
    assert "\\Qop" in report.custom_macros

    # Layer A1: Symbols
    suspect_by_sym = {s.symbol: s for s in report.suspect_undefined_symbols}
    assert "\\Qop" in suspect_by_sym
    assert "\\Lambda" in suspect_by_sym
    assert "\\Rx" in suspect_by_sym
    assert suspect_by_sym["\\Rx"].first_main_in_parenthetical is True

    # Layer A2: Main-text acronym reset (FQH defined only in Abstract -> flagged in Main!) + one-off RQI
    acr_by_name = {a.acronym: a for a in report.acronym_issues}
    assert "FQH" in acr_by_name
    assert acr_by_name["FQH"].expanded_in_abstract is True
    assert acr_by_name["FQH"].expanded_in_main is False
    assert acr_by_name["FQH"].issue == "unexpanded_in_main"
    assert "QSD" in acr_by_name and acr_by_name["QSD"].issue == "unexpanded_in_main"
    assert "RQI" in acr_by_name and acr_by_name["RQI"].issue == "one_off_acronym"

    # Layer A3: Two-category jargon + project rules
    jargon_pairs = {(j.category, j.term) for j in report.jargon_findings}
    assert ("vague_metaphor", "interaction's geometry") in jargon_pairs
    assert ("unpackable_compound", "reflection-twisted") in jargon_pairs
    assert ("project_banned", "new mechanism") in jargon_pairs
    assert ("project_preferred", "algebraic decay") in jargon_pairs

    # Layer B: Section tree + Formalism Wall + SM TOC Bloat
    assert any(s.title == "Introduction" for s in report.sections)
    assert any(a.startswith("FORMALISM_WALL") for a in report.structure_alerts)
    assert any(a.startswith("SM_TOC_BLOAT") for a in report.structure_alerts)

    # Layer C: Figures (mixed subfig styles, missing image, caption undefined symbols/acronyms, PDF ready)
    assert len(report.figures) == 2
    fig1 = next(f for f in report.figures if f.label == "fig:1")
    fig2 = next(f for f in report.figures if f.label == "fig:2")
    assert len(fig1.image_paths) == 1 and fig1.image_paths[0].endswith("fig1.png")
    assert any("Mixed subfigure label styles" in issue for issue in fig1.caption_issues)
    assert any("FQH" in issue for issue in fig1.caption_issues)
    assert fig2.missing_images == ["missing_fig"]
    assert report.visual_review_readiness["inconsistent_subfigure_styles_across_paper"] is True
    assert any(p.endswith("main.pdf") for p in report.visual_review_readiness["compiled_pdfs"])

    # Context export carries acronyms, symbols, and project rules cleanly
    ctx = report.build_paper_context(eff_rules)
    assert "new mechanism" in ctx.banned_phrases
    assert ctx.preferred_terms["algebraic decay"] == "power-law decay"
    assert "RQI" in ctx.known_acronyms


# ---------------------------------------------------------------------------
# 4. Context-Aware Audit & Approved Rephrases (Vague Metaphor & Coined Compounds)
# ---------------------------------------------------------------------------


def test_audit_and_skeleton_with_approved_rephrases_and_vague_phrases() -> None:
    orig = (
        "One interaction's geometry encodes a reflection-twisted constraint on the chain $H = \\sum_j h_j$. "
        "This constraint preserves the excitation gap $\\Delta$."
    )
    skel = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- The spatial support of a single interaction determines a constraint twisted by spatial reflection on $H = \\sum_j h_j$.\n"
        "- This constraint preserves the excitation gap $\\Delta$.\n"
    )
    cand_fixed = (
        "The spatial support of a single interaction determines a constraint twisted by spatial reflection "
        "on the chain $H = \\sum_j h_j$. This constraint preserves the excitation gap $\\Delta$."
    )
    cand_retained = (
        "One interaction's geometry determines a reflection-twisted constraint on the chain $H = \\sum_j h_j$. "
        "This constraint preserves the excitation gap $\\Delta$."
    )

    # Step 1: check_skeleton_drift surfaces input vague metaphors (`interaction's geometry`, `encodes`)
    srep = check_skeleton_drift(orig, skel)
    assert srep.passed is True
    vague_ids = {item["rule_id"] for item in srep.input_vague_phrases}
    assert "R2_vague_interaction_geometry" in vague_ids
    assert "R2_vague_encode" in vague_ids

    # Without context: replacing hyphenated `reflection-twisted` triggers MISSING_TERMS
    rep_no_ctx = audit_draft(orig, cand_fixed, skeleton_text=skel)
    assert any(a.code == "MISSING_TERMS" and "reflection-twisted" in a.original_matches for a in rep_no_ctx.drift_alerts)

    # With PaperContext approved_rephrases:
    ctx = PaperContext(
        approved_rephrases={
            "interaction's geometry": "spatial support of a single interaction",
            "reflection-twisted": "twisted by spatial reflection",
        }
    )
    # 1) Properly replaced candidate -> NO false MISSING_TERMS and NO DEPRECATED_TERM_RETAINED!
    rep_fixed = audit_draft(orig, cand_fixed, skeleton_text=skel, context=ctx)
    assert rep_fixed.hard_passed is True
    alert_codes_fixed = {a.code for a in rep_fixed.drift_alerts}
    assert "MISSING_TERMS" not in alert_codes_fixed
    assert "DEPRECATED_TERM_RETAINED" not in alert_codes_fixed

    # 2) Candidate that kept vague phrase -> flags DEPRECATED_TERM_RETAINED!
    rep_retained = audit_draft(orig, cand_retained, skeleton_text=skel, context=ctx)
    assert any(a.code == "DEPRECATED_TERM_RETAINED" for a in rep_retained.drift_alerts)


# ---------------------------------------------------------------------------
# 5. Stylus v4.3: allowed_jargon, SM/Appendix Layer A & Main<->SM Divergence
# ---------------------------------------------------------------------------


def test_rules_allowed_jargon_and_context_v43_backward_compatibility(tmp_path: Path) -> None:
    rules_file = tmp_path / ".asr-rules.yaml"
    rules_file.write_text(
        """
allowed_jargon:
  - "protocol"
  - "Ew"
""",
        encoding="utf-8",
    )
    loaded = load_project_rules(rules_file)
    assert loaded.allowed_jargon == ["protocol", "Ew"]

    # Legacy paper_context.json without v4.3 fields loads cleanly with empty defaults
    legacy_path = tmp_path / "legacy_ctx.json"
    legacy_path.write_text(
        json.dumps({"source_main_tex": "main.tex", "known_acronyms": ["MPS"]}),
        encoding="utf-8",
    )
    legacy_ctx = load_paper_context(legacy_path)
    assert legacy_ctx.allowed_jargon == []
    assert legacy_ctx.sm_divergent_symbols == []
    assert legacy_ctx.detected_non_academic_terms == []

    # Roundtrip with v4.3 fields + merge_rules_and_context + to_project_rules
    ctx = PaperContext(
        source_main_tex="main.tex",
        allowed_jargon=["benchmark"],
        sm_divergent_symbols=["B_m"],
        detected_non_academic_terms=["benchmark", "top4"],
    )
    ctx_path = tmp_path / "v43_ctx.json"
    save_paper_context(ctx, ctx_path)
    reloaded = load_paper_context(ctx_path)
    assert reloaded.allowed_jargon == ["benchmark"]
    assert reloaded.sm_divergent_symbols == ["B_m"]
    assert reloaded.detected_non_academic_terms == ["benchmark", "top4"]
    assert reloaded.to_project_rules().allowed_jargon == ["benchmark"]

    eff, _, _ = merge_rules_and_context(rules=loaded, context=reloaded)
    assert eff is not None
    assert eff.allowed_jargon == ["benchmark", "protocol", "Ew"]


def test_scan_paper_sm_and_appendix_layer_a_jargon_shorthand_and_notation_divergence(
    tmp_path: Path,
) -> None:
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\begin{abstract}
We study a spin chain with Hamiltonian $H = -\sum_j Z_j Z_{j+1} - \sum_j X_j$.
\end{abstract}
\maketitle
\section{Introduction}
We analyze the seven-spin chain with Hamiltonian $H = -\sum_j Z_j Z_{j+1} - \sum_j X_j$,
where $X_j$ and $Z_j$ denote Pauli operators on site $j$.
\appendix
\section{Auxiliary Details}
Our numerical pipeline follows a runbook for model B1 with auxiliary quantity $Q_a$.
Evaluating $Q_a$ again confirms $Q_a > 0$.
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
\section{Numerical Benchmarks and Acceptance Protocol}
We run a numerical benchmark and sanity check to obtain certification under the acceptance protocol.\status{prop:num}{P2}{SM Secs. S1--S3; Lemma S11}{core}
Take Ew, E3, E5, and E7 with $\mathrm{top4} = 6.1 \times 10^{-12}$ and unexpanded WXYZ data.
As discussed in Sec.~S5.1, Lemma S11, and the Levin--Gu construction, we evaluate $Z_0$, $Z_1$, $Z_2$, and $X_1$.
\begin{equation}
  q_v(Tg) - q_v(g) = \mathrm{top4} + B_m .
\end{equation}
Along the $B_m$ cut, we compare $B_m$ with the dual branch and tabulate $B_m$ values.
\end{document}
""",
        encoding="utf-8",
    )

    report, eff_rules = scan_paper(main_tex, sm_tex=sm_tex)
    assert eff_rules is None

    # 1. SM & Appendix non_academic_jargon caught with file:line locations
    non_acad = {j.term: j for j in report.jargon_findings if j.category == "non_academic_jargon"}
    for term in ("benchmark", "benchmarks", "protocol", "certification", "sanity check", "pipeline", "runbook"):
        assert term in non_acad, f"Expected non_academic_jargon term {term!r} to be caught"
        assert non_acad[term].count >= 1
        assert non_acad[term].locations

    # 2. SM & Appendix internal_shorthand caught (including \mathrm{top4} in inline & display math),
    #    with ZERO false positives on \status{...}{P2}, multi-line display-math Tg, Sec.~S5.1, Lemma S11, Levin--Gu
    shorthands = {j.term: j for j in report.jargon_findings if j.category == "internal_shorthand"}
    for term in ("Ew", "E3", "E5", "E7", "top4", "B1"):
        assert term in shorthands, f"Expected internal_shorthand term {term!r} to be caught"
    assert shorthands["top4"].count == 2  # once inline, once in display equation
    for fp in ("P2", "Tg", "S1", "S3", "S5", "S11", "Gu"):
        assert fp not in shorthands, f"Unexpected false-positive shorthand {fp!r}"

    # 3. SM-only unexpanded acronym tracked without disturbing main-only semantics
    acr_map = {a.acronym: a for a in report.acronym_issues}
    assert "WXYZ" in acr_map
    assert acr_map["WXYZ"].issue == "unexpanded_in_sm"
    assert acr_map["WXYZ"].occurrences_main == 0
    assert acr_map["WXYZ"].occurrences_sm == 1
    assert acr_map["WXYZ"].first_sm is not None

    # 4. Main <-> SM notation divergence catches B_m (4x in SM) and Q_a (3x in Appendix),
    #    while ignoring concrete site indices Z_0, Z_1, Z_2, X_1 of main-text X_j/Z_j families
    div_map = {d.term: d for d in report.sm_notation_divergences}
    assert "B_m" in div_map
    assert div_map["B_m"].count_sm == 4
    assert div_map["B_m"].count_main == 0
    assert "Q_a" in div_map
    assert div_map["Q_a"].count_sm == 3
    assert div_map["Q_a"].count_main == 0
    for site_sym in ("Z_0", "Z_1", "Z_2", "X_1"):
        assert site_sym not in div_map

    # 5. PaperContext carries Phase 1 findings cleanly and MACRO_REVIEW_PROTOCOL documents them
    ctx = report.build_paper_context(eff_rules)
    assert "B_m" in ctx.sm_divergent_symbols
    assert "Q_a" in ctx.sm_divergent_symbols
    for term in ("benchmark", "Ew", "E3", "top4"):
        assert term in ctx.detected_non_academic_terms
    assert "non_academic_jargon" in report.macro_review_protocol
    assert "internal_shorthand" in report.macro_review_protocol
    assert "sm_notation_divergences" in report.macro_review_protocol

    # 6. ProjectRules `allowed_jargon` & `known_symbols` cleanly whitelist opted-in items
    rules_path = tmp_path / ".asr-rules.yaml"
    rules_path.write_text(
        """
allowed_jargon:
  - "protocol"
  - "Ew"
known_symbols:
  - "B_m"
""",
        encoding="utf-8",
    )
    report_wl, eff_wl = scan_paper(main_tex, sm_tex=sm_tex, rules_path=rules_path)
    assert eff_wl is not None
    wl_non_acad = {j.term for j in report_wl.jargon_findings if j.category == "non_academic_jargon"}
    wl_shorthands = {j.term for j in report_wl.jargon_findings if j.category == "internal_shorthand"}
    wl_divs = {d.term for d in report_wl.sm_notation_divergences}
    assert "protocol" not in wl_non_acad
    assert "benchmark" in wl_non_acad
    assert "Ew" not in wl_shorthands
    assert "E3" in wl_shorthands
    assert "B_m" not in wl_divs
    assert "Q_a" in wl_divs


# ---------------------------------------------------------------------------
# 6. Stylus v5.0 M5: Paragraph IDs, P0/P1 Whole-Manuscript Rules & Dual Mode
# ---------------------------------------------------------------------------


def test_source_line_default_compat_and_m5_once_used_abstract_cohesion_and_load(
    tmp_path: Path,
) -> None:
    # Backward compatibility of SourceLine(...) without paragraph_id
    legacy_line = SourceLine(file="a.tex", line_no=1, text="hello", region="main")
    assert legacy_line.paragraph_id == 0

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\begin{abstract}
We study a spin chain with variable $\eta(x)$ and coupling $\Lambda(w)$ in $1\mathrm{D}$ with Pauli-$Z$ operators.
\end{abstract}
\maketitle
\section{Introduction}
In our setup, the transformation $\Theta$ is a zero-spread, $\tau$-equivariant $*$-isomorphism (which fixes a raw duality), yielding a state $\rho_*$ (with auxiliary edge twist and non-standard parameter $q_T$) and a separate label (used to track finite-size scaling in our numerical test) while we also mention $\Lambda$ and $\Lambda$ and $\Lambda$.

Next paragraph continues the analysis using $\Theta$ without revisiting those auxiliary variables again, and note how a very long single sentence in PRL prose that keeps adding subordinate clauses and technical details without breaking into shorter causal steps easily exceeds forty prose words across the paragraph.

\section{Mechanism}
Here we test the raw duality and edge twist again, and define \emph{dual sector slicing} in this section.
Here is a second paragraph in Mechanism.

\section{Discussion}
We confirm our results on 20- and 27-qubit rings with unintroduced XYZT diagnostics, and again define \emph{dual sector slicing} without referencing the earlier section.

See Supplemental Material~\cite{SM} for further details.
Specific constructions appear in SM Sec.~S1~\cite{SM} and \cite[Sec.~S2]{SM}.
\end{document}
""",
        encoding="utf-8",
    )

    sm_tex = tmp_path / "supplement.tex"
    long_sm_para = " ".join(["auxiliary"] * 165)
    spacer_words = " ".join(["analysis"] * 1250)
    sm_tex.write_text(
        r"""
\documentclass[aps,prl,onecolumn]{revtex4-2}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\section{Referenced SM Section}
\label{sm:sec1}
Here $\Lambda$ appears early in SM.

"""
        + long_sm_para
        + "\n\n"
        + spacer_words
        + r"""

Later in SM, $\Lambda$ reappears after more than twelve hundred words.

\section{Unlabeled Orphan SM Section}
This section lacks a label and is never referenced from Main Text.
\end{document}
""",
        encoding="utf-8",
    )

    report, _ = scan_paper(main_tex, sm_tex=sm_tex, profile="auto")
    assert report.profile == "prl_main"

    # 1. ONCE_USED_SYMBOL_OR_TERM
    once_syms = {x.term for x in report.once_used_symbols_or_terms if x.kind == "symbol"}
    once_terms = {x.term for x in report.once_used_symbols_or_terms if x.kind == "term"}
    assert "\\rho_*" in once_syms
    assert "q_T" in once_syms
    assert "zero-spread" in once_terms
    assert "\\tau-equivariant" in once_terms
    assert "*-isomorphism" in once_terms

    # 2. ABSTRACT_SYMBOL_BUDGET
    assert report.abstract_symbol_budget["checked"] is True
    assert report.abstract_symbol_budget["passed"] is False
    assert any("\\eta(x)" in s for s in report.abstract_symbol_budget["disallowed_symbols"])
    assert any("ABSTRACT_SYMBOL_BUDGET" in a for a in report.structure_alerts)

    # 3. COINED_PHYSICS_TERM in jargon_findings
    coined = {j.term.lower() for j in report.jargon_findings if j.category == "coined_physics_term"}
    assert "raw duality" in coined
    assert "edge twist" in coined

    # 4. INTER_PARAGRAPH_COHESION_CHECK (all 3 kinds)
    coh_kinds = {(c.kind, c.target) for c in report.cohesion_alerts}
    assert ("defined_then_dropped", "\\rho_*") in coh_kinds
    assert any(k == "unintroduced_outlook_detail" and "20- and 27-qubit" in t for k, t in coh_kinds)
    assert ("unintroduced_outlook_detail", "XYZT") in coh_kinds
    assert ("fragmented_concept", "dual sector slicing") in coh_kinds

    # 5. CONCEPT_DENSITY_ALERT & SENTENCE_LOAD_METRICS
    assert len(report.paragraph_load_alerts) >= 1
    assert any(s["rule_id"] in {"SENTENCE_LOAD_LONG_SENTENCE", "SENTENCE_LOAD_PARENS"} for s in report.sentence_load_alerts)

    # 6. Dual-mode UNSPECIFIC_SM_CITE (catches bare \cite{SM}, allows SM Sec.~S1 & \cite[Sec.~S2]{SM})
    unspec = [a for a in report.structure_alerts if a.startswith("UNSPECIFIC_SM_CITE")]
    assert len(unspec) == 1
    assert "1 generic SM citation" in unspec[0]

    # 7. SM readability rules (wall, 1200w reanchor, orphan section)
    sm_kinds = {a["kind"] for a in report.sm_readability_alerts}
    assert "SM_PARAGRAPH_WALL" in sm_kinds
    assert "SM_SYMBOL_REANCHOR_REMINDER" in sm_kinds
    assert "SM_ORPHAN_SECTION" in sm_kinds
    orphan_titles = {a["title"] for a in report.sm_readability_alerts if a["kind"] == "SM_ORPHAN_SECTION"}
    assert "Unlabeled Orphan SM Section" in orphan_titles
    assert "Referenced SM Section" not in orphan_titles

    # Invalid profile raises ValueError
    with pytest.raises(ValueError, match="Invalid profile"):
        scan_paper(main_tex, profile="bogus")


def test_core_symbol_anchor_audit_buried_vs_figure_and_pdf_sync_in_scanner(
    tmp_path: Path,
) -> None:
    fitz = pytest.importorskip("pymupdf")

    # Build real single-page figure PDFs with PyMuPDF
    fig_anchored_pdf = tmp_path / "fig_lambda.pdf"
    doc1 = fitz.open()
    page1 = doc1.new_page()
    page1.insert_text((72, 72), "Rewrite in w: Λ(w) = 1 + w")
    doc1.save(str(fig_anchored_pdf))
    doc1.close()

    fig_stale_pdf = tmp_path / "fig_stale.pdf"
    doc2 = fitz.open()
    page2 = doc2.new_page()
    page2.insert_text((72, 72), "Step 1: OLD phase and eOLD curve")
    doc2.save(str(fig_stale_pdf))
    doc2.close()

    # Case A: \Lambda buried in >120w paragraph at offset >= 25 without display eq/bold/figure anchor
    filler_lead = " ".join(["lattice"] * 35)
    filler_tail = " ".join(["coupling"] * 95)
    buried_tex = tmp_path / "buried.tex"
    buried_tex.write_text(
        rf"""
\documentclass[aps,prl,twocolumn]{{revtex4-2}}
\begin{{document}}
\section{{Setup}}
{filler_lead} and we introduce the central polynomial $\Lambda$ here before continuing with {filler_tail}.
Later we evaluate $\Lambda$, $\Lambda$, and $\Lambda$ again.
\end{{document}}
""",
        encoding="utf-8",
    )
    rep_buried, _ = scan_paper(buried_tex)
    audit_by_sym = {item.symbol: item for item in rep_buried.core_symbol_audit}
    assert "\\Lambda" in audit_by_sym
    assert audit_by_sym["\\Lambda"].has_high_visibility_anchor is False
    assert audit_by_sym["\\Lambda"].buried is True
    assert any(a.startswith("BURIED_CORE_SYMBOL: \\Lambda") for a in rep_buried.structure_alerts)

    # Case B: \Lambda anchored by Greek Unicode glyph Λ in figure PDF + stale OLD/Step 0 caught by PDF_TEXT_VS_CAPTION_SYNC
    anchored_tex = tmp_path / "anchored.tex"
    anchored_tex.write_text(
        rf"""
\documentclass[aps,prl,twocolumn]{{revtex4-2}}
\begin{{document}}
\section{{Setup}}
{filler_lead} and we introduce the central polynomial $\Lambda$ here before continuing with {filler_tail}.
\begin{{figure}}
\includegraphics{{fig_lambda.pdf}}
\caption{{Dictionary for $\Lambda$.}}
\label{{fig:lam}}
\end{{figure}}
Later we evaluate $\Lambda$, $\Lambda$, and $\Lambda$ again.
\begin{{figure}}
\includegraphics{{fig_stale.pdf}}
\caption{{Step~0 initialization and Step~1 comparison.}}
\label{{fig:stale}}
\end{{figure}}
\end{{document}}
""",
        encoding="utf-8",
    )
    rep_anchored, _ = scan_paper(anchored_tex)
    audit_ok = {item.symbol: item for item in rep_anchored.core_symbol_audit}
    assert "\\Lambda" in audit_ok
    assert audit_ok["\\Lambda"].has_high_visibility_anchor is True
    assert audit_ok["\\Lambda"].anchor_type == "figure_anchor"
    assert audit_ok["\\Lambda"].buried is False

    fig_stale = next(f for f in rep_anchored.figures if f.label == "fig:stale")
    assert any("OLD" in iss for iss in fig_stale.pdf_sync_issues)
    assert any("Step 0" in iss for iss in fig_stale.pdf_sync_issues)
    assert rep_anchored.visual_review_readiness["pdf_sync_issue_count"] >= 2
    assert any(a.startswith("PDF_TEXT_VS_CAPTION_SYNC:") for a in rep_anchored.structure_alerts)


def test_standalone_sm_without_appendix_does_not_emit_false_orphan_section(tmp_path: Path) -> None:
    """Scanning a standalone SM file without \\appendix must not flag labeled SM sections as unreferenced from absent Main Text."""
    sm_only = tmp_path / "supplement.tex"
    sm_only.write_text(
        r"""\documentclass{revtex4-2}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\section{First SM Section}\label{sm:s1}
Details of the derivation.
\section{Unlabeled SM Section}
Missing label should still be flagged.
\end{document}
""",
        encoding="utf-8",
    )
    rep, _ = scan_paper(sm_only, profile="auto")
    assert rep.profile == "sm_appendix"
    orphans = [a for a in rep.sm_readability_alerts if a["kind"] == "SM_ORPHAN_SECTION"]
    orphan_labels = {a["label"] for a in orphans}
    assert "sm:s1" not in orphan_labels
    assert None in orphan_labels


# ---------------------------------------------------------------------------
# 7. Wave 2B: P0/P1 Precision & Speed Fixes + Three-Track Density & Remediation
# ---------------------------------------------------------------------------


def test_scanner_p0_legend_tax_isolation_prior_cohesion_and_single_letter_anchor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitz = pytest.importorskip("pymupdf")

    def _make_pdf(path: Path, text: str) -> None:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), text)
        doc.save(str(path))
        doc.close()

    _make_pdf(tmp_path / "fig_plot.pdf", "Energy spectrum vs coupling J")
    _make_pdf(tmp_path / "fig_diag.pdf", "Only panel (a) shows baseline schematic")
    _make_pdf(tmp_path / "fig_sm.pdf", "Auxiliary SM convergence plot")

    lead_filler = " ".join(["lattice"] * 35)
    tail_filler = " ".join(["coupling"] * 95)
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        rf"""
\documentclass[aps,prl,twocolumn]{{revtex4-2}}
\begin{{document}}
\section{{Setup}}
In this model we first introduce the potential $V_R$ and establish its basic properties.
\begin{{equation}}
K_0 = V_R + 1 .
\end{{equation}}
{lead_filler} and we consider the order parameter $O$ here while continuing with {tail_filler}.
As shown in Fig.~\ref{{fig:plot}}, open symbols denote finite-size numerical energies.

Meanwhile Fig.~\ref{{fig:diag}} illustrates the lattice layout for $O$, $O$, and $O$.
\begin{{figure}}
\includegraphics{{fig_plot.pdf}}
\caption{{Spectrum of the chain.}}
\label{{fig:plot}}
\end{{figure}}
\begin{{figure}}
\includegraphics{{fig_diag.pdf}}
\caption{{Schematic diagram of the model.}}
\label{{fig:diag}}
\end{{figure}}

\section{{Analysis}}
This paragraph restates the earlier quantities and yields $V_R$ and $K_0$, while also defining an unused auxiliary weight $M_a$.

The next paragraph in Analysis finishes the discussion without revisiting those symbols.
\end{{document}}
""",
        encoding="utf-8",
    )

    sm_tex = tmp_path / "supplement.tex"
    sm_tex.write_text(
        r"""
\documentclass[aps,prl,onecolumn]{revtex4-2}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\section{SM Numerical Checks}\label{sm:checks}
\begin{figure}
\includegraphics{fig_sm.pdf}
\caption{Convergence of the numerical solver.}
\label{fig:sm}
\end{figure}
\end{document}
""",
        encoding="utf-8",
    )

    import asr.scanner as scanner_mod

    call_counts = {"pdf_info": 0, "flatten": 0, "renderer": 0}
    orig_pdf_info = scanner_mod.extract_pdf_text_info
    orig_flatten = scanner_mod.flatten_latex_for_sync
    orig_renderer = scanner_mod.detect_pdf_renderer

    def _cnt_pdf_info(*args, **kwargs):
        call_counts["pdf_info"] += 1
        return orig_pdf_info(*args, **kwargs)

    def _cnt_flatten(*args, **kwargs):
        call_counts["flatten"] += 1
        return orig_flatten(*args, **kwargs)

    def _cnt_renderer(*args, **kwargs):
        call_counts["renderer"] += 1
        return orig_renderer(*args, **kwargs)

    monkeypatch.setattr(scanner_mod, "extract_pdf_text_info", _cnt_pdf_info)
    monkeypatch.setattr(scanner_mod, "flatten_latex_for_sync", _cnt_flatten)
    monkeypatch.setattr(scanner_mod, "detect_pdf_renderer", _cnt_renderer)

    report, _ = scan_paper(main_tex, sm_tex=sm_tex)

    # P1-6: Single flatten, single renderer check, and at most 1 extract_pdf_text_info per unique PDF
    assert call_counts["flatten"] == 1
    assert call_counts["renderer"] == 1
    assert call_counts["pdf_info"] == 3  # fig_plot, fig_diag, fig_sm (each parsed once)

    # P0-1: Legend-tax phrase "open symbols" isolated ONLY to fig:plot (not leaking to fig:diag or fig:sm)
    figs_by_lbl = {f.label: f for f in report.figures}
    assert any("open symbols" in iss.lower() for iss in figs_by_lbl["fig:plot"].pdf_sync_issues)
    assert not any("open symbols" in iss.lower() for iss in figs_by_lbl["fig:diag"].pdf_sync_issues)
    assert not any("open symbols" in iss.lower() for iss in figs_by_lbl["fig:sm"].pdf_sync_issues)

    # P0-2: defined_then_dropped skips prior prose ($V_R$) & prior display math ($K_0$), catches genuinely dropped $M_a$
    dropped_targets = {c.target for c in report.cohesion_alerts if c.kind == "defined_then_dropped"}
    assert "M_a" in dropped_targets
    assert "V_R" not in dropped_targets
    assert "K_0" not in dropped_targets

    # P0-3: Single-letter symbol O is NOT falsely anchored by "Only" in fig_diag.pdf
    audit_by_sym = {item.symbol: item for item in report.core_symbol_audit}
    assert "O" in audit_by_sym
    assert audit_by_sym["O"].has_high_visibility_anchor is False
    assert audit_by_sym["O"].buried is True

    # P0-3 positive control: standalone `O_j` in PDF DOES anchor single-letter symbol O
    _make_pdf(tmp_path / "fig_diag.pdf", "Panel (a): O_j spatial profile")
    report_anchored, _ = scan_paper(main_tex, sm_tex=sm_tex)
    audit_anchored = {item.symbol: item for item in report_anchored.core_symbol_audit}
    assert audit_anchored["O"].has_high_visibility_anchor is True
    assert audit_anchored["O"].anchor_type == "figure_anchor"
    assert audit_anchored["O"].buried is False


def test_scanner_p1_denoising_symbols_once_used_reanchor_and_posix_paths(tmp_path: Path) -> None:
    sec_dir = tmp_path / "sections"
    sec_dir.mkdir()
    (sec_dir / "model.tex").write_text(
        r"""
\begin{figure}
\caption{Schematic illustrating the flux (parameterized by $\Phi$) and an undefined quantity $\Psi$, plus caption-only tag $B_c$.}
\label{fig:model}
\end{figure}
\section{Model}
We work over the integer ring $\Zring$ and real line $\mathbb{R}$, where $\Phi$ denotes the background gauge flux.
We analyze an operator family with $O$, $O_j$, $O_k$, and concrete shift $O_{j+1}$ alongside Hamiltonian $H$, $H_0$, $H_1$, and $H_4$.
The translation map $\tau$ and its inverse $\tau^{-1}$ act on the chain, while $\Psi$ appears again later and a one-off parameter $q_T$ appears once.
""",
        encoding="utf-8",
    )

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\newcommand{\Zring}{\mathbb{Z}}
\begin{document}
\maketitle
\input{sections/model}
\end{document}
""",
        encoding="utf-8",
    )

    spacer_a = " ".join(["derivation"] * 650)
    spacer_b = " ".join(["computation"] * 350)
    sm_tex = tmp_path / "supplement.tex"
    sm_tex.write_text(
        r"""
\documentclass[aps,prl,onecolumn]{revtex4-2}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\section{SM Setup}\label{sm:setup}
Early in the supplement we introduce $\Gamma$, $\Omega$, and $\Xi$.

"""
        + spacer_a
        + r"""

\begin{equation}
\Gamma = 2 \Gamma .
\end{equation}

"""
        + spacer_b
        + r"""

Later we evaluate $\Gamma$ directly in prose.

As established in Eq.~(S1), $\Omega$ satisfies the same bound.

We now turn to the remaining observable in this section.

Finally $\Xi$ reappears without any back-reference or intervening display equation.
\end{document}
""",
        encoding="utf-8",
    )

    report, _ = scan_paper(main_tex, sm_tex=sm_tex)

    # P2-8: POSIX forward slashes across all scanned relative paths
    assert "sections/model.tex" in report.files_scanned
    assert all("\\" not in f for f in report.files_scanned)

    # P1-7(a): Number rings & RevTeX pre-section float symbol defined in adjacent prose are NOT suspects;
    # truly undefined caption symbol \Psi IS still flagged.
    suspect_syms = {s.symbol: s for s in report.suspect_undefined_symbols}
    assert "\\Zring" not in suspect_syms
    assert "\\mathbb{R}" not in suspect_syms
    assert "\\Phi" not in suspect_syms
    assert "\\Psi" in suspect_syms
    assert suspect_syms["\\Psi"].first_main_in_caption is True
    fig_model = next(f for f in report.figures if f.label == "fig:model")
    assert all("\\Phi" not in iss for iss in fig_model.caption_issues)
    assert any("\\Psi" in iss for iss in fig_model.caption_issues)

    # P1-7(b): Caption-only $B_c$, frequent-family site indices ($O_{j+1}$, $H_4$), and inverse ($\tau^{-1}$) exempted;
    # genuine once-used $q_T$ still caught.
    once_syms = {x.term for x in report.once_used_symbols_or_terms if x.kind == "symbol"}
    assert "q_T" in once_syms
    assert "B_c" not in once_syms
    assert "O_{j+1}" not in once_syms
    assert "H_4" not in once_syms
    assert "\\tau^{-1}" not in once_syms

    # P1-7(c): Display-math refresh (\Gamma) and same-line back-reference (\Omega) suppress reminder;
    # unanchored \Xi still triggers SM_SYMBOL_REANCHOR_REMINDER.
    reanchor_syms = {
        a["symbol"] for a in report.sm_readability_alerts if a["kind"] == "SM_SYMBOL_REANCHOR_REMINDER"
    }
    assert "\\Xi" in reanchor_syms
    assert "\\Gamma" not in reanchor_syms
    assert "\\Omega" not in reanchor_syms


def test_scanner_p1_coined_dedup_big_doc_scaling_and_report_caps(tmp_path: Path) -> None:
    # Build >5,000-word manuscript + SM that exceeds all 4 report caps
    filler_para = " ".join(["standard", "lattice", "spin", "model", "energy", "spectrum", "analysis", "method"] * 12)
    alpha_tags = [
        f"mod{chr(97 + (i // 26))}{chr(97 + (i % 26))}" for i in range(95)
    ]
    many_compounds = "\n".join(
        f"We consider a {tag}-twisted coupling in setup {i}."
        for i, tag in enumerate(alpha_tags, start=1)
    )
    main_dense_para = (
        "In this setup we introduce $\\alpha$, $\\beta$, $\\gamma$, $\\delta$, $\\epsilon$, and $\\zeta$ "
        "(with an extra aside here) and another aside (covering boundary phases) in a single very long sentence "
        "that keeps stacking subordinate technical clauses and parameters across more than forty five prose words "
        "without splitting into shorter causal steps for the reader."
    )

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\section{Introduction}
We analyze a parity-locked phase, another parity-locked sector, and a third parity-locked boundary.
Here we test rare coupling twice: rare coupling appears again once.
Here we test frequent twist four times: frequent twist, then frequent twist, and frequent twist, plus frequent twist.
"""
        + "\n"
        + main_dense_para
        + "\n\n"
        + many_compounds
        + "\n\n"
        + "\n\n".join(f"{filler_para} {k}." for k in range(55))
        + r"""
\end{document}
""",
        encoding="utf-8",
    )

    # SM with >65 dense/long paragraphs and >85 paragraph walls to exercise caps + priority sorting
    sm_paras: list[str] = []
    for i in range(1, 66):
        sm_paras.append(
            f"Paragraph {i} introduces \\emph{{mode term {i}}}, \\emph{{sector index {i}}}, \\emph{{phase factor {i}}}, "
            f"\\emph{{cutoff rule {i}}} (with auxiliary bound {i}) and (with boundary check {i}) in a compact SM "
            "derivation paragraph that exceeds the concept density threshold."
        )
    for i in range(1, 86):
        sm_paras.append(
            f"Wall paragraph {i} contains a very long single SM sentence that intentionally exceeds fifty eight "
            "prose words by repeating clear technical prose and listing multiple numerical parameters across the "
            "lattice without inserting any sentence break between distinct derivation steps so both sentence load "
            "and paragraph wall triggers fire reliably "
            + " ".join(["auxiliary"] * 120)
            + "."
        )
    sm_tex = tmp_path / "supplement.tex"
    sm_tex.write_text(
        r"""
\documentclass[aps,prl,onecolumn]{revtex4-2}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\section{Long SM Section}\label{sm:long}
"""
        + "\n\n".join(sm_paras)
        + "\n\\end{document}\n",
        encoding="utf-8",
    )

    report, _ = scan_paper(main_tex, sm_tex=sm_tex)

    # P1-5: unpackable_compound term NOT duplicated in coined_physics_term
    parity_cats = {j.category for j in report.jargon_findings if j.term.lower() == "parity-locked"}
    assert "unpackable_compound" in parity_cats
    assert "coined_physics_term" not in parity_cats

    # P1-5: Large manuscript (>=5000w) suppresses 2x repeated_bigram while retaining >=4x repeated_bigram
    # (check via direct _scan_jargon_and_rules helper before 80-cap or via total count)
    import asr.scanner as scanner_mod

    visited: set[Path] = set()
    fs: list[str] = []
    mi: list[str] = []
    st = {"region": "preamble", "paragraph_id": 1, "para_has_content": False}
    lines = scanner_mod._expand_tex_file(
        main_tex, root_dir=tmp_path, default_region="main", visited=visited, files_scanned=fs, missing_includes=mi, state=st
    )
    all_jargon = scanner_mod._scan_jargon_and_rules(lines, None)
    coined_terms = {j.term.lower() for j in all_jargon if j.category == "coined_physics_term"}
    assert "frequent twist" in coined_terms
    assert "rare coupling" not in coined_terms
    freq_item = next(j for j in all_jargon if j.category == "coined_physics_term" and j.term.lower() == "frequent twist")
    assert freq_item.locations and freq_item.locations[0].startswith("main.tex:")

    # P1-5: Report caps enforced while full totals preserved in structure_summary; Main alerts prioritized first
    assert len(report.jargon_findings) == 80
    assert report.structure_summary["total_jargon_findings"] > 80
    assert len(report.paragraph_load_alerts) == 60
    assert report.structure_summary["total_paragraph_load_alerts"] > 60
    assert report.paragraph_load_alerts[0]["region"] == "main"
    assert len(report.sentence_load_alerts) == 60
    assert report.structure_summary["total_sentence_load_alerts"] > 60
    assert report.sentence_load_alerts[0]["region"] == "main"
    assert len(report.sm_readability_alerts) == 80
    assert report.structure_summary["total_sm_readability_alerts"] > 80


def test_scanner_three_track_cumulative_density_sm_forgetting_and_remediation(tmp_path: Path) -> None:
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\begin{abstract}
We study a spin chain with parameters $\alpha$, $\beta$, $\gamma$, $\delta$, and $\epsilon$.
\end{abstract}
\maketitle
\section{Introduction}
We first establish the lattice coupling parameters $\alpha$, $\beta$, $\gamma$, $\delta$, and $\epsilon$ together with a one-off auxiliary constant $q_T$ (which fixes the open boundary condition). In this opening paragraph we summarize how these couplings control the low-energy spectrum across the finite chain.

\begin{equation}
\zeta = \alpha + \beta .
\end{equation}

In the second paragraph we reuse $\alpha$, $\beta$, $\gamma$, $\delta$, and $\zeta$ to compare numerical eigenvalues across several system sizes and verify stable convergence without introducing any new notation or crowded parentheticals.

Although the renormalization of the effective coupling remains perturbative, whereas the boundary stabilization of the excitation spectrum fails whenever non-local fluctuations dominate, the classification of the symmetry reduction of the ground state subspace depends on microscopic lattice disorder; however, because finite-size crossover scaling alters the asymptotic decay rate, the determination of the critical exponent requires careful extrapolation, leading to systematic uncertainty.
\end{document}
""",
        encoding="utf-8",
    )

    sm_spacer = " ".join(["derivation"] * 1250)
    sm_tex = tmp_path / "supplement.tex"
    sm_tex.write_text(
        r"""
\documentclass[aps,prl,onecolumn]{revtex4-2}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\section{SM Analysis}\label{sm:ana}
Early in the supplement we reuse $\alpha$, $\beta$, $\gamma$, $\delta$, $\epsilon$, and $\zeta$ in plain prose with clear explanations across two straightforward sentences so the reader can follow every step effortlessly.

"""
        + sm_spacer
        + r"""

After a long derivation gap we simultaneously bring back $\alpha$, $\beta$, $\gamma$, $\delta$, $\epsilon$, and $\zeta$ together with \emph{sector folding} (holding fixed boundary flux) and (tracking odd-length chains) to evaluate the asymptotic limit in compact form.
\end{document}
""",
        encoding="utf-8",
    )

    report, _ = scan_paper(main_tex, sm_tex=sm_tex)

    main_para_alerts = [a for a in report.paragraph_load_alerts if a["region"] == "main"]
    # Main para 1 (Abstract must NOT pre-warm Main -> fires novel_concept_load) and para 3 (Track 3 pure-English) fire;
    # Main para 2 (benign reuse of prior prose + display-math \zeta) must NOT fire!
    assert len(main_para_alerts) == 2

    p1_alert = next(a for a in main_para_alerts if "novel_concept_load" in a["trigger_reasons"])
    assert p1_alert["novel_symbols_count"] >= 5
    assert "remediation" in p1_alert
    assert "culprit_sentence_index" in p1_alert["remediation"]
    assert "q_T" in p1_alert["remediation"].get("offload_symbols", [])

    p3_alert = next(a for a in main_para_alerts if "prose_cognitive_load" in a["trigger_reasons"])
    assert p3_alert["prose_cognitive_load"] >= 4.5
    assert "remediation" in p3_alert
    assert "simplify_dense_prose_clauses" in p3_alert["remediation"].get("recommended_actions", [])

    # SM: early reuse para (offset 0) does NOT fire; post-1250w para fires with reintroduced_symbols_count >= 5
    sm_para_alerts = [a for a in report.paragraph_load_alerts if a["region"] == "supplement"]
    assert len(sm_para_alerts) == 1
    assert sm_para_alerts[0]["reintroduced_symbols_count"] >= 5
    assert "novel_concept_load" in sm_para_alerts[0]["trigger_reasons"]
    assert "remediation" in sm_para_alerts[0]

    # Sentence load alerts carry lightweight culprit_sentence_index & culprit_sentence_snippet without full remediation
    assert len(report.sentence_load_alerts) >= 1
    for sa in report.sentence_load_alerts:
        assert isinstance(sa["culprit_sentence_index"], int)
        assert isinstance(sa["culprit_sentence_snippet"], str) and sa["culprit_sentence_snippet"]
        assert "remediation" not in sa


# ---------------------------------------------------------------------------
# 8. Stylus v5.1.1: P1-1 Coined Denoising & Top-15, P1-3 Stem Families,
#    P1-5 SM List Wall Splitting, and P2-4 PRL Setup/Definition Stratification
# ---------------------------------------------------------------------------


def test_p1_coined_physics_term_denoising_and_top15_cap(tmp_path: Path) -> None:
    from asr.rules import detect_coined_physics_terms

    # 1. Ordinary English verb/preposition bigrams, textbook physics terms, and proof-step labels -> 0 hits
    clean_text = (
        "Rather than dropping terms, this step rules out obstructions; boundary pairs contribute, "
        "clusters satisfy constraints, and phases cancel mod two. "
        "Again, rather than omitting site couplings, another check rules out anomalies; extra pairs contribute, "
        "other clusters satisfy bounds, and signs cancel mod four. "
        "We drop out variables and reduce via unitaries, singling out an Ising chain, a qubit chain, "
        "a Pauli stabilizer, an Arf invariant, unit translation, a cellular automaton, a Clifford circuit, "
        "a spin flip, finite rings, a unique gapped, a gapped ground, a spatially modulated, "
        "a symmetry group, local unitary, and finite depth. "
        "Later we drop out modes and reduce via projections, singling out each Ising chain, each qubit chain, "
        "each Pauli stabilizer, each Arf invariant, each unit translation, each cellular automaton, each Clifford circuit, "
        "each spin flip, all finite rings, any unique gapped, any gapped ground, any spatially modulated, "
        "any symmetry group, any local unitary, and any finite depth. "
        r"In the proof, \emph{Step 1: boundary check} and \emph{Case 2: even length} complete the argument."
    )
    assert detect_coined_physics_terms(clean_text, is_raw_latex=True) == []

    # 2. Scanner prioritizes `emphasized` > `repeated_compound` > `repeated_bigram` and caps output at Top-15
    #    while preserving full candidate total in `structure_summary`.
    emph_lines = [
        rf"We note \emph{{novel ribbon {chr(97 + i)}}} here." for i in range(6)
    ]
    # Include a defined repeated compound so it isn't deduplicated into `unpackable_compound`
    cmp_line = (
        r"The \emph{chiral-braid} phase is also called chiral-braid order and chiral-braid sector."
    )
    bigram_lines = [
        f"Case {i} studies alpha{chr(97 + i)} gauge; again alpha{chr(97 + i)} gauge holds."
        for i in range(18)
    ]
    tex = tmp_path / "main.tex"
    tex.write_text(
        "\\documentclass[aps,prl,twocolumn]{revtex4-2}\n\\begin{document}\n\\section{Intro}\n"
        + "\n".join(emph_lines)
        + "\n"
        + cmp_line
        + "\n\n"
        + "\n".join(bigram_lines)
        + "\n\\end{document}\n",
        encoding="utf-8",
    )
    rep, _ = scan_paper(tex)
    coined = [j for j in rep.jargon_findings if j.category == "coined_physics_term"]
    assert len(coined) == 15
    assert rep.structure_summary["total_coined_physics_terms"] >= 25
    assert rep.structure_summary["emitted_coined_physics_terms"] == 15
    # All 7 emphasized items appear at the front ahead of repeated bigrams
    top7 = {c.term.lower() for c in coined[:7]}
    assert "chiral-braid" in top7
    for i in range(6):
        assert f"novel ribbon {chr(97 + i)}" in top7


def test_p1_once_used_complete_symbol_family_stem_normalization(tmp_path: Path) -> None:
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\newcommand{\fooMacro}{\mathcal{F}}
\begin{document}
\section{Model}
We study local operators $O_j$, $O_{j'}$, $O_{j+1}$, $O_{-j}$, and $O_{j-s}$ acting on the chain.
The coupling coefficients satisfy $\eta_r$, $\eta_s$, $\eta_{-d}$, $\eta_{j-j'}$, and $\eta_{s-r}$.
A background field $h$ enters through $h$, $h_i$, and $h_{j-1}$ while Hamiltonians $H_0$, $H_1$, $H_2$, and $H_4$ commute.
The translation map $\tau$ and its powers $\tau^{-1}$ and $\tau^{-s}$ preserve the bulk algebra.
\begin{equation}
O_j = \sum_r \eta_r h_j .
\end{equation}
Finally, a genuinely isolated custom macro $\fooMacro$, a starred state $\rho_*$, a decorated map $\tilde{\alpha}_R$,
a non-frequent parameter $q_T$, and a matrix dimension $D_{\mathrm{MPO}}$ appear only once each.
\end{document}
""",
        encoding="utf-8",
    )
    rep, _ = scan_paper(main_tex)
    once_syms = {x.term for x in rep.once_used_symbols_or_terms if x.kind == "symbol"}

    # All routine subscript/power instances of frequent base families must be exempted
    for fam_inst in (
        "O_j", "O_{j'}", "O_{j+1}", "O_{-j}", "O_{j-s}",
        r"\eta_r", r"\eta_s", r"\eta_{-d}", r"\eta_{j-j'}", r"\eta_{s-r}",
        "h_i", "h_{j-1}", "H_4", r"\tau^{-1}", r"\tau^{-s}",
    ):
        assert fam_inst not in once_syms, f"Expected frequent-family instance {fam_inst!r} to be exempted"

    # Truly isolated custom macro, starred/tilde symbols, and non-frequent/semantic parameters must remain flagged
    for true_once in (r"\fooMacro", r"\rho_*", r"\tilde{\alpha}_R", "q_T", "D_{MPO}"):
        assert true_once in once_syms, f"Expected genuine once-used symbol {true_once!r} to be flagged"


def test_p1_sm_paragraph_wall_splits_itemize_and_enumerate_lists(tmp_path: Path) -> None:
    lead_25 = " ".join(["introductory"] * 25)
    item_65 = " ".join(["statement"] * 65)
    item_165 = " ".join(["overlong"] * 165)
    tail_30 = " ".join(["closing"] * 30)
    tail_165 = " ".join(["trailing"] * 165)
    prose_165 = " ".join(["continuous"] * 165)

    sm_tex = tmp_path / "supplement.tex"
    sm_tex.write_text(
        rf"""
\documentclass[aps,prl,onecolumn]{{revtex4-2}}
\renewcommand{{\thesection}}{{S\arabic{{section}}}}
\begin{{document}}
\section{{Structured Lists}}\label{{sm:lists}}
{lead_25}:
\begin{{itemize}}
  \item {item_65}.
  \item {item_65}.
  \item {item_65}.
  \item {item_65}.
\end{{itemize}}

{lead_25}:
\begin{{enumerate}}
  \item[(i)] {item_65}.
  \item[(ii)] {item_65}.
  \item[(iii)] {item_65}.
\end{{enumerate}}
{tail_30}.

\section{{Long Single Item}}\label{{sm:long_item}}
{lead_25}:
\begin{{itemize}}
  \item {item_65}.
  \item {item_165}.
\end{{itemize}}

\section{{Long Trailing Prose}}\label{{sm:long_tail}}
{lead_25}:
\begin{{itemize}}
  \item {item_65}.
\end{{itemize}}
{tail_165}.

\section{{Plain Prose Wall}}\label{{sm:plain_wall}}
{prose_165}.
\end{{document}}
""",
        encoding="utf-8",
    )
    rep, _ = scan_paper(sm_tex, profile="auto")
    walls = [a for a in rep.sm_readability_alerts if a["kind"] == "SM_PARAGRAPH_WALL"]
    wall_secs = {a["section"] for a in walls}
    assert "Structured Lists" not in wall_secs
    assert "Long Single Item" in wall_secs
    assert "Long Trailing Prose" in wall_secs
    assert "Plain Prose Wall" in wall_secs
    assert len(walls) == 3


def test_p2_scanner_prl_setup_definition_paragraph_density_stratification(tmp_path: Path) -> None:
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\section{Model Setup}
Consider a one-dimensional lattice of length $L$ with Hamiltonian $H$, coupling $J$,
field $B$, and gap $\Delta$. Every local interaction remains finite range and obeys exact
translation symmetry along the periodic chain so that all bulk observables converge smoothly
in the thermodynamic limit across every parameter regime we analyze in this work.

In the same setup we also add parenthetical clutter (defining a first auxiliary sector choice)
and another parenthetical aside (imposing an extra cut condition on the open chain) alongside
a third aside (tracking the subleading boundary shift) and a fourth aside (fixing gauge parity)
across the full model construction.

\section{Results}
We evaluate five completely new diagnostics $\Theta$, $\Phi$, $\Psi$, $\Omega$, and $\Xi$
along the phase boundary without prior setup cues or equations, comparing numerical trends
across finite chains to summarize the main physical findings of our calculation in compact form.
\end{document}
""",
        encoding="utf-8",
    )
    rep, _ = scan_paper(main_tex, profile="prl_main")
    main_alerts = [a for a in rep.paragraph_load_alerts if a["region"] == "main"]
    # Routine setup definition paragraph (5 new symbols, 0 parens, 0 coined terms, clean prose) passes!
    # Parenthetical-heavy setup paragraph and Results paragraph with 5 uncalibrated new symbols still fire!
    assert len(main_alerts) == 2
    setup_alerts = [a for a in main_alerts if a["section"] == "Model Setup"]
    result_alerts = [a for a in main_alerts if a["section"] == "Results"]
    assert len(setup_alerts) == 1
    assert setup_alerts[0]["is_definition_paragraph"] is True
    assert setup_alerts[0]["prose_paren_pairs"] == 4
    assert len(result_alerts) == 1
    assert result_alerts[0]["is_definition_paragraph"] is False
    assert result_alerts[0]["novel_symbols_count"] == 5


def test_v512_coined_priority_above_unpackable_delta_operator_and_unitary_role_noun(tmp_path: Path) -> None:
    # 1. Even with 90 unpackable compounds across Main+SM, Top-15 coined_physics_term survives [:80] cap
    #    and matches `structure_summary["emitted_coined_physics_terms"]`.
    # 2. `via a unitary $W$` is recognized as a role-noun definition (zero suspect_undefined_symbols on W).
    # 3. `|\Delta E_{10}|` does NOT split bare difference operator `\Delta` into a false once-used `\Delta`.
    alpha_tags = [f"k{chr(97 + (i // 26))}{chr(97 + (i % 26))}" for i in range(90)]
    sm_compounds = "\n".join(
        f"In this step we apply a {tag}-twisted coupling." for tag in alpha_tags
    )
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\section{Mechanism}
We map the sector via a unitary $W$ and introduce \emph{braid-sector slicing} and \emph{edge-charge parity}.
Later we check $W$ again and measure the energy drift $|\Delta E_{10}| \le 10^{-7}$ alongside the gap bound $\Delta > 0$? No, only $|\Delta E_{10}|$ appears once here.
\end{document}
""",
        encoding="utf-8",
    )
    # Remove the extra standalone \Delta so only |\Delta E_{10}| appears
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\section{Mechanism}
We map the sector via a unitary $W$ and introduce \emph{braid-sector slicing} and \emph{edge-charge parity}.
Later we verify $W$ again and measure the ten-step drift $|\Delta E_{10}| \le 10^{-7}$ in our numerics.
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
\section{Auxiliary List}\label{sm:aux}
"""
        + sm_compounds
        + "\n\\end{document}\n",
        encoding="utf-8",
    )

    rep, _ = scan_paper(main_tex, sm_tex=sm_tex)
    emitted_coined = [j for j in rep.jargon_findings if j.category == "coined_physics_term"]
    assert len(emitted_coined) >= 2
    assert rep.structure_summary["emitted_coined_physics_terms"] == len(emitted_coined)
    assert len(rep.jargon_findings) <= 80

    suspect_syms = {s.symbol for s in rep.suspect_undefined_symbols}
    assert "W" not in suspect_syms

    once_syms = {x.term for x in rep.once_used_symbols_or_terms if x.kind == "symbol"}
    assert "\\Delta" not in once_syms
    assert "E_{10}" in once_syms


def test_v52_scan_paper_figure_abbr_clues_pdf_cache_spy_and_bounded_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitz = pytest.importorskip("pymupdf")
    import asr.manuscript_audits as audits_mod
    import asr.scanner as scanner_mod

    def _make_pdf(path: Path, text: str) -> None:
        import html

        doc = fitz.open()
        page = doc.new_page()
        page.insert_htmlbox(
            fitz.Rect(50, 50, 550, 750),
            f"<div style='font-size:11pt'>{html.escape(text)}</div>",
        )
        doc.save(str(path))
        doc.close()

    # 1. Verify FigureFinding.figure_abbr_clues & single extract_pdf_text_info call per PDF across scanner + audits
    _make_pdf(tmp_path / "fig_a.pdf", "SM S1 phase coex. with [Smith et al.] and Fig. 2 preview and \\Phi")
    _make_pdf(tmp_path / "fig_b.pdf", "Clean error dashed curve")

    pdf_calls: list[str] = []
    orig_scanner_extract = scanner_mod.extract_pdf_text_info
    orig_audits_extract = audits_mod.extract_pdf_text_info

    def _spy_scanner_extract(path: Path | str):
        pdf_calls.append(str(Path(path).resolve()))
        return orig_scanner_extract(path)

    def _spy_audits_extract(path: Path | str):
        pdf_calls.append(str(Path(path).resolve()))
        return orig_audits_extract(path)

    monkeypatch.setattr(scanner_mod, "extract_pdf_text_info", _spy_scanner_extract)
    monkeypatch.setattr(audits_mod, "extract_pdf_text_info", _spy_audits_extract)

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\section{Introduction}
See Fig.~\ref{fig:a} for the overview.
\begin{figure}
\includegraphics{fig_a.pdf}
\caption{Overview plot.}
\label{fig:a}
\end{figure}
\section{Model}
We define the flux $\Phi$ here and inspect Fig.~\ref{fig:b}.
\begin{figure}
\includegraphics{fig_b.pdf}
\caption{Clean error curve.}
\label{fig:b}
\end{figure}
\end{document}
""",
        encoding="utf-8",
    )
    rep_abbr, _ = scan_paper(main_tex)
    assert len(pdf_calls) == 2
    assert set(pdf_calls) == {
        str((tmp_path / "fig_a.pdf").resolve()),
        str((tmp_path / "fig_b.pdf").resolve()),
    }
    fig_a = next(f for f in rep_abbr.figures if f.label == "fig:a")
    abbr_tokens = {c["token"] for c in fig_a.figure_abbr_clues}
    assert {"SM S1", "coex.", "[Smith et al.]"} <= abbr_tokens
    assert any("FIGURE_AMBIGUOUS_OR_INFORMAL_ABBR" in iss for iss in fig_a.pdf_sync_issues)
    assert rep_abbr.visual_review_readiness["pdf_sync_issue_count"] >= 3
    assert any(sp["kind"] == "later_figure_mention" and sp["item"] == "Fig. 2" for sp in rep_abbr.figure_forward_spoilers)

    # 2. Verify bounded payload caps + exact pre-cap totals in structure_summary
    abs_sents = " ".join(
        f"Sentence {i} uses an auxiliary chain and shallow circuit." for i in range(18)
    )
    ne_lines = "\n".join(
        f"We study KW duality $\\kwDual_{{{i}}}$ with $\\kwDual_{{{i}}} \\ktMap_{{{i}}}$ and $A_{{\\mathrm{{sym}}}}$."
        for i in range(25)
    )
    crossref_lines = "\n".join(
        f"See Fig.~\\ref{{fig:a}} and Figure~\\ref{{fig:a}} with Eq.~\\eqref{{eq:e{i}}} and \\eqref{{eq:e{i}}}."
        for i in range(35)
    )
    # Also create >40 figure forward spoilers via >40 domain symbols in one PDF defined in later section
    sym_names = [f"\\sym{chr(97 + (i // 26))}{chr(97 + (i % 26))}" for i in range(45)]
    macro_defs = "\n".join(f"\\newcommand{{{s}}}{{{s[1:]}}}" for s in sym_names)
    later_sym_uses = " ".join(f"${s}$" for s in sym_names)
    _make_pdf(tmp_path / "fig_many.pdf", " ".join(s[1:] for s in sym_names))

    capped_main = tmp_path / "capped_main.tex"
    capped_main.write_text(
        r"""
\documentclass[aps,prl]{revtex4-2}
\newcommand{\kwDual}{\mathrm{KW}}
\newcommand{\ktMap}{\mathrm{KT}}
"""
        + macro_defs
        + r"""
\begin{document}
\begin{abstract}
"""
        + abs_sents
        + r"""
\end{abstract}
\section{Introduction}
See Fig.~\ref{fig:many} for preview.
\begin{figure}
\includegraphics{fig_many.pdf}
\caption{Summary.}
\label{fig:many}
\end{figure}
"""
        + ne_lines
        + "\n"
        + crossref_lines
        + r"""
\section{Method}
Here we introduce """
        + later_sym_uses
        + r"""
and TODO [Authors].
\end{document}
""",
        encoding="utf-8",
    )

    sm_micros = "\n".join(f"\\subsection{{Micro {i}}}\\label{{sm:m{i}}}\nShort text." for i in range(44))
    sm_tables = "\n".join(
        f"\\begin{{table}}\\caption{{Comparison table {i}.}}\\label{{tab:comp{i}}}\\begin{{tabular}}{{cc}}A & B\\\\\\end{{tabular}}\\end{{table}}"
        for i in range(24)
    )
    sm_hygiene = "\n".join(
        f"Item {i}: TODO and [Authors] with Data Availability note." for i in range(34)
    )
    capped_sm = tmp_path / "capped_sm.tex"
    capped_sm.write_text(
        "\\documentclass[aps,prl]{revtex4-2}\n\\begin{document}\n\\section{SM Root}\n"
        + sm_micros
        + "\n\\section{SM Tables and Notes}\n"
        + sm_tables
        + "\n"
        + sm_hygiene
        + "\n\\end{document}\n",
        encoding="utf-8",
    )

    rep_cap, _ = scan_paper(capped_main, sm_tex=capped_sm)
    ss = rep_cap.structure_summary

    assert len(rep_cap.progressive_disclosure_clues["abstract_machinery_sentences"]) == 15
    assert rep_cap.progressive_disclosure_clues["total_abstract_machinery_sentences"] == 18
    assert ss["progressive_disclosure_machinery_hits"] == 18

    assert len(rep_cap.notation_ergonomics_clues) == 60
    assert ss["total_notation_ergonomics_clues"] > 60

    assert len(rep_cap.figure_forward_spoilers) == 40
    assert ss["total_figure_forward_spoilers"] >= 45

    assert len(rep_cap.crossref_style_inventory["figure_style"]["minority_locations"]) == 30
    assert ss["total_crossref_figure_minority_locations"] == 35
    assert len(rep_cap.crossref_style_inventory["eqref_style"]["minority_locations"]) == 30
    assert ss["total_crossref_eqref_minority_locations"] == 35

    assert len(rep_cap.sm_structure_clues["micro_sections"]) == 40
    assert all(m["title"] != "SM Root" for m in rep_cap.sm_structure_clues["micro_sections"])
    assert ss["total_sm_micro_sections"] == 44
    assert len(rep_cap.sm_structure_clues["comparison_tables"]) == 20
    assert ss["total_comparison_tables"] == 24

    assert len(rep_cap.hygiene_observations["draft_placeholders"]) == 30
    assert ss["total_draft_placeholders"] > 30
    assert len(rep_cap.hygiene_observations["cross_doc_prose_refs"]) == 30
    assert rep_cap.hygiene_observations["total_cross_doc_prose_refs"] == 34
    assert ss["dangling_cross_doc_refs"] == 34


# ---------------------------------------------------------------------------
# 9. Stylus v5.3.0: Symbol Decay Overrides, Canonical Glossary, ToneRules,
#    Build Paper Context Forwarding, and Main-Text Reintroduced Symbols
# ---------------------------------------------------------------------------


def test_v53_sm_symbol_decay_override_1200_and_dynamic_reminder(tmp_path: Path) -> None:
    spacer_a = " ".join(["derivation"] * 500)
    spacer_b = " ".join(["computation"] * 500)
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\section{Introduction}
We analyze a spin chain with coupling $J$.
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
Early in the supplement we define $\Xi$ and $\Omega$.

"""
        + spacer_a
        + "\n\n"
        + spacer_b
        + r"""

Later $\Xi$ reappears around 1000 words without a back-reference.
\end{document}
""",
        encoding="utf-8",
    )

    # Default (500 SM words): 1000w gap triggers SM_SYMBOL_REANCHOR_REMINDER
    rep_def, _ = scan_paper(main_tex, sm_tex=sm_tex)
    assert any(
        a["kind"] == "SM_SYMBOL_REANCHOR_REMINDER" and a["symbol"] == r"\Xi"
        for a in rep_def.sm_readability_alerts
    )
    assert any(">=500 SM words" in sa for sa in rep_def.structure_alerts)

    # Explicit override sm_symbol_decay_words=1200 suppresses 1000w gap
    rep_1200, _ = scan_paper(main_tex, sm_tex=sm_tex, sm_symbol_decay_words=1200)
    assert not any(
        a["kind"] == "SM_SYMBOL_REANCHOR_REMINDER" and a["symbol"] == r"\Xi"
        for a in rep_1200.sm_readability_alerts
    )

    # Gap > 1200 SM words triggers at sm_symbol_decay_words=1200 with dynamic message
    spacer_long = " ".join(["derivation"] * 1250)
    sm_tex.write_text(
        r"""
\documentclass[aps,prl,onecolumn]{revtex4-2}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\section{SM Checks}\label{sm:checks}
Early in the supplement we define $\Xi$.

"""
        + spacer_long
        + r"""

Later $\Xi$ reappears after more than twelve hundred SM words.
\end{document}
""",
        encoding="utf-8",
    )
    rep_1200_hit, _ = scan_paper(main_tex, sm_tex=sm_tex, sm_symbol_decay_words=1200)
    assert any(
        a["kind"] == "SM_SYMBOL_REANCHOR_REMINDER" and a["symbol"] == r"\Xi"
        for a in rep_1200_hit.sm_readability_alerts
    )
    assert any(">=1200 SM words" in sa for sa in rep_1200_hit.structure_alerts)


def test_v53_canonical_glossary_tone_rules_symbol_decay_and_build_context(tmp_path: Path) -> None:
    from asr.cli import _merge_forbidden_terms

    # 1. `.asr-rules.yaml` parsing (including reader_rules nested + top-level overrides)
    rules_path = tmp_path / ".asr-rules.yaml"
    rules_path.write_text(
        """
canonical_glossary:
  "excitation gap":
    symbol: "\\\\Delta"
    aliases:
      - "spectral gap"
      - "energy gap"
  "unit cell":
    aliases: "unit-cell"
reader_rules:
  tone_rules:
    allow_questions_in_body: true
    allow_questions_in_captions: false
  symbol_decay:
    main_words: 300
    main_sections: 3
    sm_words: 700
tone_rules:
  allow_questions_in_abstract: false
sm_symbol_decay_words: 800
""",
        encoding="utf-8",
    )
    loaded = load_project_rules(rules_path)
    assert loaded.tone_rules == ToneRules(
        allow_questions_in_abstract=False,
        allow_questions_in_intro=True,
        allow_questions_in_body=True,
        allow_questions_in_captions=False,
    )
    assert loaded.symbol_decay == SymbolDecayRules(main_words=300, main_sections=3, sm_words=800)
    assert loaded.canonical_glossary["excitation gap"]["symbol"] == r"\Delta"
    assert loaded.canonical_glossary["excitation gap"]["aliases"] == ["spectral gap", "energy gap"]
    assert loaded.preferred_terms["spectral gap"] == "excitation gap"
    assert loaded.preferred_terms["energy gap"] == "excitation gap"
    assert loaded.preferred_terms["unit-cell"] == "unit cell"

    # Invalid symbol_decay (< 1) raises ValueError
    bad_rules = tmp_path / "bad_decay.yaml"
    bad_rules.write_text("symbol_decay:\n  main_words: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match=">= 1"):
        load_project_rules(bad_rules)

    # 2. scan_paper + build_paper_context forwarding (including CLI/kwarg override of symbol_decay)
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl]{revtex4-2}
\begin{document}
\section{Introduction}
We define the excitation gap $\Delta$ on a spin chain.
\end{document}
""",
        encoding="utf-8",
    )
    rep, eff_rules = scan_paper(
        main_tex,
        rules_path=rules_path,
        main_symbol_decay_words=180,
        main_symbol_decay_sections=1,
    )
    ctx = rep.build_paper_context(eff_rules)
    assert ctx.tone_rules == loaded.tone_rules
    assert ctx.symbol_decay == SymbolDecayRules(main_words=180, main_sections=1, sm_words=800)
    assert ctx.canonical_glossary["excitation gap"]["aliases"] == ["spectral gap", "energy gap"]
    assert ctx.preferred_terms["spectral gap"] == "excitation gap"
    assert ctx.approved_rephrases["spectral gap"] == "excitation gap"

    # Save + reload PaperContext roundtrip & to_project_rules / merge_rules_and_context
    ctx_file = tmp_path / "paper_context.json"
    save_paper_context(ctx, ctx_file)
    reloaded_ctx = load_paper_context(ctx_file)
    assert reloaded_ctx.tone_rules == ctx.tone_rules
    assert reloaded_ctx.symbol_decay == ctx.symbol_decay
    assert reloaded_ctx.canonical_glossary == ctx.canonical_glossary
    as_rules = reloaded_ctx.to_project_rules()
    assert as_rules.preferred_terms["spectral gap"] == "excitation gap"

    eff_merged, _, approved_merged = merge_rules_and_context(rules=None, context=reloaded_ctx)
    assert eff_merged is not None
    assert eff_merged.preferred_terms["energy gap"] == "excitation gap"
    assert approved_merged["energy gap"] == "excitation gap"

    # 3. Phase 2 guardrails automatically enforce retired canonical_glossary aliases
    merged_forb = _merge_forbidden_terms(None, loaded, reloaded_ctx)
    assert merged_forb is not None
    assert "spectral gap" in merged_forb
    assert "energy gap" in merged_forb

    orig = "The spectral gap $\\Delta$ governs the spin chain."
    cand_canonical = "The excitation gap $\\Delta$ governs the spin chain."
    cand_retired = "The spectral gap $\\Delta$ governs the spin chain."

    aud_ok = audit_draft(orig, cand_canonical, context=reloaded_ctx)
    assert aud_ok.hard_passed is True
    assert not any(a.code == "MISSING_TERMS" for a in aud_ok.drift_alerts)
    assert not any(a.code == "DEPRECATED_TERM_RETAINED" for a in aud_ok.drift_alerts)

    aud_ret = audit_draft(orig, cand_retired, context=reloaded_ctx)
    assert any(a.code == "DEPRECATED_TERM_RETAINED" and "spectral gap" in a.candidate_matches for a in aud_ret.drift_alerts)


def test_v53_concept_density_reintroduced_symbols_250w_and_2sec_without_abstract_prewarm(
    tmp_path: Path,
) -> None:
    spacer_260 = " ".join(["lattice"] * 260)
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        rf"""
\documentclass[aps,prl]{{revtex4-2}}
\begin{{document}}
\begin{{abstract}}
We study a spin chain with parameters $\alpha$, $\beta$, $\gamma$, $\delta$, $\epsilon$, $\zeta$, $\eta$, and $\theta$.
\end{{abstract}}
\maketitle
\section{{Section One}}
We first define $\alpha$, $\beta$, $\gamma$, $\delta$, $\epsilon$, $\zeta$, $\eta$, and $\theta$ in a finite chain with boundary coupling and uniform interactions across the entire bulk system.

{spacer_260}.

\section{{Section Two}}
Here we examine only the lattice spectrum in plain words without reusing earlier symbols.
\begin{{equation}}
\eta = \theta + 1 .
\end{{equation}}

\section{{Section Three}}
We now combine $\alpha$, $\beta$, $\gamma$, $\delta$, $\epsilon$, $\zeta$, $\eta$, and $\theta$ alongside \emph{{sector twist}} (with fixed phase) in one compact result paragraph for the finite chain.
\end{{document}}
""",
        encoding="utf-8",
    )

    rep, _ = scan_paper(main_tex, profile="prl_main")
    sec1_alert = next(
        a for a in rep.paragraph_load_alerts if a["region"] == "main" and a["section"] == "Section One"
    )
    # Abstract must NOT pre-warm Main: all 8 symbols are novel in Section One
    assert sec1_alert["novel_symbols_count"] == 8
    assert sec1_alert["reintroduced_symbols_count"] == 0

    sec3_alert = next(
        a for a in rep.paragraph_load_alerts if a["region"] == "main" and a["section"] == "Section Three"
    )
    # \alpha..\zeta decayed (>=250w and >=2 sections) -> reintroduced=6;
    # \eta, \theta refreshed by display equation in Section Two (<250w and <2 sections) -> reused=2.
    assert sec3_alert["reintroduced_symbols_count"] == 6
    assert sec3_alert["reused_symbols_count"] == 2
    assert sec3_alert["novel_symbols_count"] == 0
    assert "novel_concept_load" in sec3_alert["trigger_reasons"]

    # Pure >= 2 top-level section gap (< 250 words) also triggers reintroduction
    short_sec_tex = tmp_path / "short_sec.tex"
    short_sec_tex.write_text(
        r"""
\documentclass[aps,prl]{revtex4-2}
\begin{document}
\section{First}
We introduce $\alpha$, $\beta$, $\gamma$, $\delta$, $\epsilon$, and $\zeta$ on a periodic spin chain with nearest-neighbor couplings across all sites in the thermodynamic limit.
\section{Second}
A short intermediate discussion describes the physical setup in plain English words.
\section{Third}
Returning directly to $\alpha$, $\beta$, $\gamma$, $\delta$, $\epsilon$, and $\zeta$ with \emph{sector twist} (holding odd parity) and (fixing open boundaries) yields the main stability bound across finite lattice sizes.
\end{document}
""",
        encoding="utf-8",
    )
    rep_sec, _ = scan_paper(short_sec_tex, profile="prl_main")
    third_alert = next(
        a for a in rep_sec.paragraph_load_alerts if a["region"] == "main" and a["section"] == "Third"
    )
    assert third_alert["reintroduced_symbols_count"] == 6


def test_project_rules_locked_terms_and_locked_predicates_context_and_source_scoping(
    tmp_path: Path,
) -> None:
    from asr.postprocess import match_locked_predicates, select_active_project_locks

    rules_file = tmp_path / ".asr-rules.yaml"
    rules_file.write_text(
        """
locked_terms:
  - "quasi-equivalent"
  - "split property"
locked_predicates:
  - term: "factors through"
    forms: ["factorization through"]
    forbid_substitutes: ["depends on", "passes through"]
  - "commutes with"
  - term: "intertwines"
    forbid_substitutes: ["connects"]
""",
        encoding="utf-8",
    )
    rules = load_project_rules(rules_file)
    assert rules.locked_terms == ["quasi-equivalent", "split property"]
    assert [p["term"] for p in rules.locked_predicates] == [
        "factors through",
        "commutes with",
        "intertwines",
    ]
    assert rules.locked_predicates[0]["forbid_substitutes"] == ["depends on", "passes through"]

    # Mapping shorthand also parses cleanly
    map_rules_file = tmp_path / "map_rules.yaml"
    map_rules_file.write_text(
        """
locked_predicates:
  "factors through":
    forms: ["factorization through"]
    forbid_substitutes: ["depends on"]
  "extends uniquely to": ["maps to", "induces"]
""",
        encoding="utf-8",
    )
    map_rules = load_project_rules(map_rules_file)
    assert [p["term"] for p in map_rules.locked_predicates] == [
        "factors through",
        "extends uniquely to",
    ]
    assert map_rules.locked_predicates[1]["forbid_substitutes"] == ["maps to", "induces"]

    # Invalid locked_predicates schema raises ValueError
    bad_rules_file = tmp_path / "bad_rules.yaml"
    bad_rules_file.write_text("locked_predicates: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="locked_predicates"):
        load_project_rules(bad_rules_file)

    # Round-trip through scan_paper -> build_paper_context -> save/load -> merge_rules_and_context
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl]{revtex4-2}
\begin{document}
\section{Setup}
The representation $\pi_\omega$ is quasi-equivalent to $\pi_0$ and factors through $\mathcal{A}/\mathcal{I}$.
\end{document}
""",
        encoding="utf-8",
    )
    scan_rep, eff_rules = scan_paper(main_tex, rules_path=rules_file)
    ctx = scan_rep.build_paper_context(eff_rules)
    ctx_path = tmp_path / "paper_context.json"
    save_paper_context(ctx, ctx_path)
    reloaded = load_paper_context(ctx_path)
    assert reloaded.locked_terms == ["quasi-equivalent", "split property"]
    assert [p["term"] for p in reloaded.locked_predicates] == [
        "factors through",
        "commutes with",
        "intertwines",
    ]
    merged_rules, _, _ = merge_rules_and_context(context=reloaded)
    assert merged_rules is not None
    assert merged_rules.locked_terms == ["quasi-equivalent", "split property"]

    # Source-scoped activation: unrelated paragraph activates 0 project locks -> 0 FP!
    unrelated_src = "We compute the ground-state energy $E_0$ on a finite chain of $L$ sites."
    unrelated_cand = "The ground-state energy $E_0$ is evaluated on a finite chain of $L$ sites."
    assert select_active_project_locks(unrelated_src, rules) == ([], [])
    rep_unrel = audit_draft(unrelated_src, unrelated_cand, rules=rules, strict_alerts=True)
    assert rep_unrel.fidelity_passed is True
    assert rep_unrel.hard_passed is True
    assert rep_unrel.locked_terms == []

    # Active paragraph: inflection-safe matching passes (`intertwines` -> `intertwining`), custom forbid_substitutes catches swap!
    active_src = r"The map $V$ intertwines $\pi_1$ and $\pi_2$ while preserving the split property."
    active_inflected = r"Intertwining $\pi_1$ and $\pi_2$, the map $V$ preserves the split property."
    active_bad_sub = r"The map $V$ connects $\pi_1$ and $\pi_2$ while preserving the split property."
    matched_p, missing_p = match_locked_predicates(active_inflected, rules.locked_predicates[2:3])
    assert matched_p and not missing_p
    rep_ok = audit_draft(active_src, active_inflected, rules=rules, strict_alerts=True)
    assert rep_ok.fidelity_passed is True
    assert rep_ok.hard_passed is True

    rep_bad = audit_draft(active_src, active_bad_sub, rules=rules, strict_alerts=True)
    codes_bad = {a.code for a in rep_bad.drift_alerts if a.severity == "high"}
    assert "MISSING_LOCKED_TERM" in codes_bad
    assert "CONCEPT_SUBSTITUTION" in codes_bad
    assert rep_bad.fidelity_passed is False
    assert rep_bad.hard_passed is False







