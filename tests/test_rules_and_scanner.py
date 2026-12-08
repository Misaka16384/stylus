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
from asr.scanner import scan_paper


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
