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


