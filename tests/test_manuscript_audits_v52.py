"""Unit and integration tests for Stylus v5.2.0 visibility-lens audits (`asr.manuscript_audits`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from asr.manuscript_audits import (
    audit_crossref_style_uniformity,
    audit_figure_forward_spoilers,
    audit_hygiene_for_build,
    audit_hygiene_observations,
    audit_notation_ergonomics,
    audit_progressive_disclosure,
    audit_sm_structure,
)
from asr.scanner import FigureFinding, SectionNode, SourceLine, scan_paper


def _make_lines(
    entries: list[tuple[str, int, str, str, int]],
) -> list[SourceLine]:
    return [
        SourceLine(file=f, line_no=lno, text=txt, region=reg, paragraph_id=pid)
        for f, lno, txt, reg, pid in entries
    ]


# ---------------------------------------------------------------------------
# Module 1: PROGRESSIVE_DISCLOSURE_AUDIT
# ---------------------------------------------------------------------------


def test_progressive_disclosure_abstract_machinery_zoom_gradient_and_sectionless() -> None:
    lines = _make_lines(
        [
            ("main.tex", 10, r"\begin{abstract}", "abstract", 1),
            (
                "main.tex",
                11,
                r"We establish an exact duality for modulated spin chains using topological order.",
                "abstract",
                1,
            ),
            (
                "main.tex",
                12,
                r"Our explicit construction uses an auxiliary chain and a shallow circuit after half-chain truncation by induction.",
                "abstract",
                1,
            ),
            ("main.tex", 13, r"% auxiliary chain inside comment must be ignored", "abstract", 1),
            ("main.tex", 14, r"\end{abstract}", "abstract", 1),
            ("main.tex", 16, r"\section{Introduction}", "main", 2),
            (
                "main.tex",
                17,
                r"Modulated spin chains host topological order across lattice symmetries.",
                "main",
                2,
            ),
            (
                "main.tex",
                19,
                r"To organize the proof, we combine topological order with a shallow circuit roadmap.",
                "main",
                3,
            ),
            ("main.tex", 21, r"\section{Method and Construction}", "main", 4),
            (
                "main.tex",
                22,
                r"In this construction we implement the shallow circuit on the auxiliary chain explicitly.",
                "main",
                4,
            ),
        ]
    )
    sections = [
        SectionNode(level=1, title="Introduction", file="main.tex", line_no=16, region="main", word_count=30),
        SectionNode(level=1, title="Method and Construction", file="main.tex", line_no=21, region="main", word_count=20),
    ]

    res = audit_progressive_disclosure(lines, sections)
    assert res["rule_id"] == "PROGRESSIVE_DISCLOSURE_AUDIT"
    # Visibility lens only: zero pass/fail verdicts
    assert "passed" not in res
    assert "failed" not in res

    assert res["total_abstract_machinery_sentences"] == 1
    hit = res["abstract_machinery_sentences"][0]
    assert hit["location"] == "main.tex:12"
    assert {"explicit construction", "auxiliary chain", "shallow circuit", "half-chain", "truncation", "by induction"} <= set(hit["cues"])
    assert len(hit["excerpt"]) <= 200

    assert res["sections_located"]["abstract"] == "main.tex:11"
    assert res["sections_located"]["intro_closing"] == "main.tex:17"
    assert res["sections_located"]["method"] == "main.tex:21"
    assert all(len(v) <= 280 for v in res["excerpts"].values())

    ov = res["term_overlap"]
    assert "topological" in ov["abstract_intro_terms"]
    assert "topological order" in ov["abstract_intro_terms"]
    assert "shallow circuit" in ov["intro_method_terms"]
    assert "auxiliary chain" in ov["abstract_method_terms"]
    assert ov["abstract_intro_overlap_count"] >= 2
    assert ov["intro_method_overlap_count"] >= 2
    assert ov["abstract_method_overlap_count"] >= 2

    # Sectionless PRL letter fallback (uses pre-theorem blocks for intro_closing & post-theorem blocks for method)
    sectionless_lines = _make_lines(
        [
            ("letter.tex", 5, r"\begin{abstract}", "abstract", 1),
            ("letter.tex", 6, r"We classify modulated spin phases on periodic lattices.", "abstract", 1),
            ("letter.tex", 7, r"\end{abstract}", "abstract", 1),
            ("letter.tex", 9, r"Modulated spin phases exhibit robust edge modes.", "main", 2),
            ("letter.tex", 11, r"\begin{theorem}", "main", 3),
            ("letter.tex", 12, r"Every modulated spin lattice admits an edge mode decomposition.", "main", 4),
            ("letter.tex", 13, r"\end{theorem}", "main", 5),
        ]
    )
    res_sl = audit_progressive_disclosure(sectionless_lines, [])
    assert res_sl["total_abstract_machinery_sentences"] == 0
    assert res_sl["sections_located"]["abstract"] == "letter.tex:6"
    assert res_sl["sections_located"]["intro_closing"] == "letter.tex:9"
    assert res_sl["sections_located"]["method"] == "letter.tex:12"
    assert "modulated" in res_sl["term_overlap"]["abstract_intro_terms"]


# ---------------------------------------------------------------------------
# Module 2: NOTATION_ERGONOMICS_AUDIT
# ---------------------------------------------------------------------------


def test_notation_ergonomics_tautology_adjacent_ops_prose_exemptions_and_subscripts() -> None:
    lines = _make_lines(
        [
            ("macros.tex", 1, r"\newcommand{\kwDual}{\mathrm{KW}}", "preamble", 0),
            ("macros.tex", 2, r"\DeclareMathOperator{\ktMap}{KT}", "preamble", 0),
            (
                "main.tex",
                10,
                r"Using KW duality $\kwDual$ and KT map $\ktMap$, we conjugate $\ktMap_u \kwDual \ktMap_u^{-1}$ cleanly.",
                "main",
                1,
            ),
            (
                "main.tex",
                12,
                r"With explicit separator $\ktMap_u \circ \kwDual \circ \ktMap_u^{-1}$ and $\operatorname{Tr}(A)$ is clean.",
                "main",
                2,
            ),
            (
                "main.tex",
                14,
                r"Piecewise $A \text{ if } B$ and $\mathrm{Re}\text{ for } x > 0$ and $\mathrm{KT}\text{ and } \mathrm{KW}$ stay prose.",
                "main",
                3,
            ),
            (
                "main.tex",
                16,
                r"We compare $A_{\mathrm{sym}}$, $B_{\text{new}}$, $H_j$, $H_k$, $H_0$, $H_1$, $H_2$, and $H_7$, plus $E_5$.",
                "main",
                4,
            ),
        ]
    )
    custom_macros = {r"\kwDual": r"\mathrm{KW}"}
    res = audit_notation_ergonomics(lines, custom_macros)
    assert res["rule_id"] == "NOTATION_ERGONOMICS_AUDIT"

    clues = res["clues"]
    taut = [c for c in clues if c["kind"] == "TAUTOLOGICAL_ACRONYM_SYMBOL"]
    adj = [c for c in clues if c["kind"] == "ADJACENT_UPRIGHT_OPERATORS"]
    sub = [c for c in clues if c["kind"] == "AMBIGUOUS_SUBSCRIPT_HINT"]

    assert {(c["symbol"], c["expansion"]) for c in taut} == {
        (r"\kwDual", "KW"),
        (r"\ktMap", "KT"),
    }
    assert len(adj) == 1
    assert adj[0]["location"] == "main.tex:10"
    assert adj[0]["operators"] == [r"\ktMap_u", r"\kwDual", r"\ktMap_u^{-1}"]

    sub_syms = {c["symbol"] for c in sub}
    assert r"A_{\mathrm{sym}}" in sub_syms
    assert r"B_{\text{new}}" in sub_syms
    assert "H_7" in sub_syms
    # Exempt routine {0,1,2} and non-colliding E_5 (< 2 symbolic indices on E)
    assert "H_0" not in sub_syms
    assert "H_1" not in sub_syms
    assert "H_2" not in sub_syms
    assert "E_5" not in sub_syms

    # Verify ordering: TAUTOLOGICAL > ADJACENT > AMBIGUOUS
    kinds_order = [c["kind"] for c in clues]
    assert kinds_order == sorted(
        kinds_order,
        key=lambda k: {
            "TAUTOLOGICAL_ACRONYM_SYMBOL": 0,
            "ADJACENT_UPRIGHT_OPERATORS": 1,
            "AMBIGUOUS_SUBSCRIPT_HINT": 2,
        }[k],
    )


# ---------------------------------------------------------------------------
# Module 3: FIGURE_FORWARD_SPOILER & pdf_cache Single-Call Spy
# ---------------------------------------------------------------------------


def test_figure_forward_spoilers_untruncated_caption_pdf_text_and_single_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitz = pytest.importorskip("pymupdf")
    import asr.manuscript_audits as audits_mod
    import asr.scanner as scanner_mod

    fig1_pdf = tmp_path / "fig1.pdf"
    d1 = fitz.open()
    d1.new_page().insert_htmlbox(fitz.Rect(50, 50, 550, 750), "<div style='font-size:11pt'>Panel with Λ and x and i</div>")
    d1.save(str(fig1_pdf))
    d1.close()

    fig2_pdf = tmp_path / "fig2.pdf"
    d2 = fitz.open()
    d2.new_page().insert_htmlbox(fitz.Rect(50, 50, 550, 750), "<div style='font-size:11pt'>Second panel with Λ</div>")
    d2.save(str(fig2_pdf))
    d2.close()

    # Long caption (>160 chars) where Fig. 2 mention appears past char 200
    long_lead = " ".join(["schematic"] * 30)  # ~300 chars
    assert len(long_lead) > 200

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        rf"""
\documentclass[aps,prl]{{revtex4-2}}
\begin{{document}}
\section{{Introduction}}
We overview the protocol in Fig.~\ref{{fig:one}} with coordinates $x$ and $i$.
\begin{{figure}}
\includegraphics{{fig1.pdf}}
\caption{{{long_lead} and compare with Fig. 2 later.}}
\label{{fig:one}}
\end{{figure}}
\section{{Formalism}}
Here we define the central invariant $\Lambda$ and present Fig.~\ref{{fig:two}}.
\begin{{figure}}
\includegraphics{{fig2.pdf}}
\caption{{Detailed spectrum of $\Lambda$.}}
\label{{fig:two}}
\end{{figure}}
\end{{document}}
""",
        encoding="utf-8",
    )

    call_log: list[str] = []
    orig_scanner_extract = scanner_mod.extract_pdf_text_info
    orig_audits_extract = audits_mod.extract_pdf_text_info

    def _spy_s(path: Path | str):
        call_log.append(f"scanner:{Path(path).name}")
        return orig_scanner_extract(path)

    def _spy_a(path: Path | str):
        call_log.append(f"audits:{Path(path).name}")
        return orig_audits_extract(path)

    monkeypatch.setattr(scanner_mod, "extract_pdf_text_info", _spy_s)
    monkeypatch.setattr(audits_mod, "extract_pdf_text_info", _spy_a)

    rep, _ = scan_paper(main_tex)

    # Each figure PDF opened/parsed at most once total (only in scanner, 0 extra calls in audits)
    assert len(call_log) == 2
    assert set(call_log) == {"scanner:fig1.pdf", "scanner:fig2.pdf"}

    spoilers = rep.figure_forward_spoilers
    kinds_items = {(s["figure_label"], s["kind"], s["item"]) for s in spoilers}
    assert ("fig:one", "later_figure_mention", "Fig. 2") in kinds_items
    assert ("fig:one", "forward_symbol", r"\Lambda") in kinds_items
    # Generic coords x, i must NOT trigger forward_symbol; fig:two defines/uses \Lambda in same section
    assert all(s["item"] not in {"x", "i"} for s in spoilers)
    assert not any(s["figure_label"] == "fig:two" and s["kind"] == "forward_symbol" for s in spoilers)

    # Direct unit test when fig_blocks has untruncated >160-char caption while FigureFinding.caption_preview is truncated
    unit_lines = _make_lines(
        [
            ("m.tex", 1, r"\section{Intro}", "main", 1),
            ("m.tex", 2, r"See Fig.~\ref{fig:1}.", "main", 1),
            ("m.tex", 5, r"\section{Later}", "main", 2),
            ("m.tex", 6, r"See Fig.~\ref{fig:2}.", "main", 2),
        ]
    )
    unit_figs = [
        FigureFinding(label="fig:1", file="m.tex", line_no=3, caption_preview=long_lead[:160]),
        FigureFinding(label="fig:2", file="m.tex", line_no=7, caption_preview="Second."),
    ]
    unit_blocks = [
        {"file": "m.tex", "line_no": 3, "region": "main", "label": "fig:1", "cap_text": f"{long_lead} See Fig. 2."},
        {"file": "m.tex", "line_no": 7, "region": "main", "label": "fig:2", "cap_text": "Second."},
    ]
    unit_spoilers = audit_figure_forward_spoilers(
        unit_lines, [], unit_figs, {}, [], fig_blocks=unit_blocks
    )
    assert len(unit_spoilers) == 1
    assert unit_spoilers[0]["kind"] == "later_figure_mention"
    assert unit_spoilers[0]["item"] == "Fig. 2"
    assert unit_spoilers[0]["fig_ref_sec"] == "Intro"
    assert unit_spoilers[0]["sym_def_sec"] == "Later"


# ---------------------------------------------------------------------------
# Module 4: CROSSREF_STYLE_UNIFORMITY
# ---------------------------------------------------------------------------


def test_crossref_style_uniformity_figure_split_abbreviations_and_all_eqref_variants() -> None:
    lines = _make_lines(
        [
            ("main.tex", 1, r"\begin{document}", "preamble", 0),
            # Sentence-initial: 2 Figure, 1 Fig.
            ("main.tex", 5, r"Figure~\ref{fig:1} shows the lattice.", "main", 1),
            ("main.tex", 6, r"Next check! Fig.~2 confirms it.", "main", 1),
            ("main.tex", 7, r"Is it clear? Figure~3 concludes.", "main", 1),
            # Mid-sentence (including after `e.g.`, `i.e.`, `Sec.`): 2 Fig., 1 Figure
            ("main.tex", 9, r"We show, e.g. Fig.~\ref{fig:1} and i.e. Fig.~2.", "main", 2),
            ("main.tex", 10, r"As seen in Sec. Figure~\ref{fig:3} this holds.", "main", 2),
            # All 4 \eqref wrapper variants: 2 paren_eq (dominant), 1 bracketed_eq, 1 plain_eq, 1 bare_eqref
            ("main.tex", 12, r"From (Eq.~\eqref{eq:a}) and (Eqs. \eqref{eq:b}),", "main", 3),
            ("main.tex", 13, r"we get [Eq.~\eqref{eq:c}], Eq.~\eqref{eq:d}, and \eqref{eq:e}.", "main", 3),
            # Multi-line display math must be excluded
            ("main.tex", 15, r"\begin{equation}", "main", 4),
            ("main.tex", 16, r"x = \eqref{eq:ignored}", "main", 4),
            ("main.tex", 17, r"\end{equation}", "main", 4),
        ]
    )

    res = audit_crossref_style_uniformity(lines)
    assert res["rule_id"] == "CROSSREF_STYLE_UNIFORMITY"

    fs = res["figure_style"]
    assert fs["sentence_initial"] == {"Figure": 2, "Fig.": 1}
    assert fs["mid_sentence"] == {"Figure": 1, "Fig.": 2}
    assert fs["total_minority_locations"] == 2
    assert {(m["position"], m["variant"], m["location"]) for m in fs["minority_locations"]} == {
        ("sentence_initial", "Fig.", "main.tex:6"),
        ("mid_sentence", "Figure", "main.tex:10"),
    }

    es = res["eqref_style"]
    assert es["counts"] == {
        "bracketed_eq": 1,
        "paren_eq": 2,
        "plain_eq": 1,
        "bare_eqref": 1,
    }
    assert es["dominant_variant"] == "paren_eq"
    assert es["total_minority_locations"] == 3
    assert {m["variant"] for m in es["minority_locations"]} == {
        "bracketed_eq",
        "plain_eq",
        "bare_eqref",
    }


# ---------------------------------------------------------------------------
# Module 5: SM_STRUCTURE_AND_COMPARISON_TABLES & PLACEHOLDER_AND_DANGLING_PROSE_REF
# ---------------------------------------------------------------------------


def test_sm_structure_fragmentation_and_comparison_tables() -> None:
    lines = _make_lines(
        [
            ("sm.tex", 1, r"\section{Empty Parent}", "supplement", 1),
            ("sm.tex", 2, r"\subsection{Leaf Micro}", "supplement", 2),
            ("sm.tex", 3, r"Only a few words here.", "supplement", 2),
            ("sm.tex", 4, r"\subsubsection{Deep Leaf}", "supplement", 3),
            ("sm.tex", 5, r"Short deep note.", "supplement", 3),
            ("sm.tex", 6, r"\begin{table*}", "supplement", 4),
            ("sm.tex", 7, r"\caption{Comparison with prior literature methods.}", "supplement", 4),
            ("sm.tex", 8, r"\label{tab:comp_methods}", "supplement", 4),
            ("sm.tex", 9, r"\begin{tabularx}{\textwidth}{|l|*{2}{c}|p{2cm}|@{ }r|}", "supplement", 4),
            ("sm.tex", 10, r"\toprule", "supplement", 4),
            ("sm.tex", 11, r"Method & Bound & Scaling & Gap & Cost \\", "supplement", 4),
            ("sm.tex", 12, r"\midrule", "supplement", 4),
            ("sm.tex", 13, r"Ours & Exact & $O(L)$ & Open & Low \\", "supplement", 4),
            ("sm.tex", 14, r"Prior & Approx & $O(L^2)$ & Closed & High \\", "supplement", 4),
            ("sm.tex", 15, r"\bottomrule", "supplement", 4),
            ("sm.tex", 16, r"\end{tabularx}", "supplement", 4),
            ("sm.tex", 17, r"\end{table*}", "supplement", 4),
            ("sm.tex", 19, r"\begin{table}", "supplement", 5),
            ("sm.tex", 20, r"\caption{Runtime parameters.}", "supplement", 5),
            ("sm.tex", 21, r"\label{tab:params}", "supplement", 5),
            ("sm.tex", 22, r"\begin{tabular}{cc}A & B \\ 1 & 2 \\\end{tabular}", "supplement", 5),
            ("sm.tex", 23, r"\end{table}", "supplement", 5),
        ]
    )
    sections = [
        # Empty parent followed by deeper child -> must be skipped in micro_sections
        SectionNode(level=1, title="Empty Parent", file="sm.tex", line_no=1, region="supplement", word_count=0),
        SectionNode(level=2, title="Leaf Micro", file="sm.tex", line_no=2, region="supplement", word_count=5),
        SectionNode(level=3, title="Deep Leaf", file="sm.tex", line_no=4, region="supplement", word_count=3),
        SectionNode(level=2, title="Full Section", file="sm.tex", line_no=25, region="supplement", word_count=220),
    ]

    res = audit_sm_structure(lines, sections)
    assert res["rule_id"] == "SM_STRUCTURE_AND_COMPARISON_TABLES"
    assert res["checked"] is True
    assert res["heading_counts_by_level"] == {"level_1": 1, "level_2": 2, "level_3": 1, "level_4": 0}
    assert res["subsubsection_count"] == 1
    assert res["total_micro_sections"] == 2
    assert [m["title"] for m in res["micro_sections"]] == ["Leaf Micro", "Deep Leaf"]

    assert res["total_comparison_tables"] == 1
    tbl = res["comparison_tables"][0]
    assert tbl["label"] == "tab:comp_methods"
    assert tbl["cols"] == 5
    assert tbl["rows"] == 3
    assert tbl["location"] == "sm.tex:6"


def test_hygiene_observations_comments_cross_doc_refs_and_partner_dedup(tmp_path: Path) -> None:
    # 1. Unit test: comments ignored, placeholders caught, found vs dangling cross-doc refs
    lines = _make_lines(
        [
            ("main.tex", 5, r"\section{Data Availability}", "main", 1),
            ("main.tex", 6, r"\begin{acknowledgments}", "main", 2),
            ("main.tex", 7, r"% TODO [Authors] inside comment must be ignored", "main", 2),
            ("main.tex", 8, r"Code will be released upon publication; \todo{add DOI}.", "main", 2),
            ("main.tex", 9, r"\end{acknowledgments}", "main", 2),
            ("sm.tex", 10, r"See Data Availability, Acknowledgements, and End Matter.", "supplement", 3),
            ("sm.tex", 11, r"Draft TODO by [Authors] with [Insert grant].", "supplement", 3),
        ]
    )
    hyg = audit_hygiene_observations(lines)
    assert hyg["rule_id"] == "PLACEHOLDER_AND_DANGLING_PROSE_REF"
    assert hyg["total_draft_placeholders"] == 5
    assert all(p["location"] != "main.tex:7" for p in hyg["draft_placeholders"])

    refs_by_sec = {r["target_section"]: r for r in hyg["cross_doc_prose_refs"]}
    assert refs_by_sec["Data Availability"]["target_heading_found"] is True
    assert refs_by_sec["Acknowledgments"]["target_heading_found"] is True
    assert refs_by_sec["End Matter"]["target_heading_found"] is False
    assert hyg["total_cross_doc_prose_refs"] == 3
    assert hyg["dangling_cross_doc_refs"] == 1

    # 2. Partner-SM deduplication on standalone `supplement.tex` AND `\input`-included SM file
    sm_only = tmp_path / "supplement.tex"
    sm_only.write_text(
        r"""
\documentclass{revtex4-2}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\section{Setup}
Single TODO item here and see Code Availability.
\end{document}
""",
        encoding="utf-8",
    )
    hyg_sm = audit_hygiene_for_build(sm_only)
    # Must NOT double-scan supplement.tex as both entry file and `supplement*.tex` partner!
    assert hyg_sm["total_draft_placeholders"] == 1
    assert hyg_sm["total_cross_doc_prose_refs"] == 1
    assert hyg_sm["dangling_cross_doc_refs"] == 1

    # Also test main.tex that \input{supp_extra.tex} -> must NOT double-scan supp_extra.tex
    supp_extra = tmp_path / "supp_extra.tex"
    supp_extra.write_text("One FIXME inside included SM.\n", encoding="utf-8")
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        "\\documentclass{revtex4-2}\n\\begin{document}\n\\appendix\n\\input{supp_extra}\n\\end{document}\n",
        encoding="utf-8",
    )
    hyg_main = audit_hygiene_for_build(main_tex)
    # One TODO from supplement.tex + one FIXME from supp_extra.tex = 2 (not 3!)
    assert hyg_main["total_draft_placeholders"] == 2


# ---------------------------------------------------------------------------
# Gate 2 Challenger Regression Tests (Edge-Case Bugs)
# ---------------------------------------------------------------------------


def test_regression_sm_empty_parent_section_via_scan_paper_not_flagged_as_micro_section(
    tmp_path: Path,
) -> None:
    """Empty parent \\section immediately followed by \\subsection must not be flagged by scan_paper()."""
    sm_tex = tmp_path / "sm.tex"
    body_words = " ".join(["lattice"] * 165)
    sm_tex.write_text(
        rf"""\documentclass{{revtex4-2}}
\begin{{document}}
\appendix
\section{{Empty Parent Container}}
\label{{sec:empty_parent}}
\subsection{{Substantive Child}}
{body_words}.
\end{{document}}
""",
        encoding="utf-8",
    )
    rep, _ = scan_paper(sm_tex)
    micro_titles = [m["title"] for m in rep.sm_structure_clues["micro_sections"]]
    assert "Empty Parent Container" not in micro_titles


def test_regression_standalone_supplement_filename_detected_without_thesection_macro(
    tmp_path: Path,
) -> None:
    """Standalone `supplement.tex` without `\\renewcommand{\\thesection}{S` must still scan SM cross-doc refs."""
    supp_tex = tmp_path / "supplement.tex"
    supp_tex.write_text(
        r"""\documentclass{revtex4-2}
\begin{document}
\section{S1: Extra Derivations}
See Data Availability for code. TODO fix this.
\end{document}
""",
        encoding="utf-8",
    )
    hyg = audit_hygiene_for_build(supp_tex)
    assert hyg["total_draft_placeholders"] == 1
    assert hyg["total_cross_doc_prose_refs"] == 1
    assert hyg["dangling_cross_doc_refs"] == 1


def test_regression_nested_compound_placeholder_subscript_detected() -> None:
    """Nested/compound placeholder subscripts like $H_{\\mathrm{eff}, \\text{new}}$ must surface."""
    lines = _make_lines(
        [
            ("main.tex", 1, r"We test $H_{\mathrm{eff}, \text{new}}$ and $H_{\mathrm{new}}$.", "main", 1),
        ]
    )
    res = audit_notation_ergonomics(lines, {})
    sub_clues = [c for c in res["clues"] if c["kind"] == "AMBIGUOUS_SUBSCRIPT_HINT"]
    assert any("eff" in c["symbol"] and c["subscript"] == "new" for c in sub_clues)


def test_regression_crossref_comment_line_inside_paragraph_preserves_mid_sentence_state() -> None:
    """A `%` comment line inside a wrapped paragraph must not reset sentence state to sentence_initial."""
    lines = _make_lines(
        [
            ("main.tex", 1, "We examine the regime where", "main", 1),
            ("main.tex", 2, "% mid-paragraph comment line", "main", 1),
            ("main.tex", 3, r"Fig.~\ref{fig:1} shows the transition.", "main", 1),
        ]
    )
    res = audit_crossref_style_uniformity(lines)
    fs = res["figure_style"]
    assert fs["sentence_initial"] == {"Figure": 0, "Fig.": 0}
    assert fs["mid_sentence"] == {"Figure": 0, "Fig.": 1}


def test_issue5_progressive_disclosure_four_heading_styles_and_runin_isolation() -> None:
    """Issue #5: verify all 4 heading layouts plus run-in heading isolation boundaries."""
    # 1) Explicit \section{Introduction}
    lines_intro = _make_lines(
        [
            ("p1.tex", 2, r"\begin{abstract}", "abstract", 1),
            ("p1.tex", 3, r"We analyze driven pendulum stability across drive frequencies.", "abstract", 1),
            ("p1.tex", 4, r"\end{abstract}", "abstract", 1),
            ("p1.tex", 6, r"\section{Introduction}", "main", 2),
            ("p1.tex", 7, r"Driven pendulum stability relies on fast Kapitza averaging.", "main", 2),
            ("p1.tex", 9, r"\section{Setup}", "main", 3),
            ("p1.tex", 10, r"In our Kapitza averaging construction we expand in inverse frequency.", "main", 3),
        ]
    )
    res_1 = audit_progressive_disclosure(
        lines_intro,
        [
            SectionNode(level=1, title="Introduction", file="p1.tex", line_no=6, region="main", word_count=10),
            SectionNode(level=1, title="Setup", file="p1.tex", line_no=9, region="main", word_count=10),
        ],
    )
    assert res_1["sections_located"]["intro_closing"] == "p1.tex:7"
    assert res_1["sections_located"]["method"] == "p1.tex:9"
    assert "kapitza averaging" in res_1["term_overlap"]["intro_method_terms"]

    # 2a) No intro heading + untitled opening intro before single \section{Setup}
    lines_no_intro_sec = _make_lines(
        [
            ("p2.tex", 2, r"\begin{abstract}", "abstract", 1),
            ("p2.tex", 3, r"We classify Kramers-Wannier dualities on periodic spin chains.", "abstract", 1),
            ("p2.tex", 4, r"\end{abstract}", "abstract", 1),
            ("p2.tex", 6, r"Periodic spin chains exhibit robust Kramers-Wannier dualities.", "main", 2),
            ("p2.tex", 8, r"\section{Setup}", "main", 3),
            ("p2.tex", 9, r"Our lattice Hamiltonian couples nearest-neighbor Ising spins.", "main", 3),
        ]
    )
    res_2a = audit_progressive_disclosure(
        lines_no_intro_sec,
        [SectionNode(level=1, title="Setup", file="p2.tex", line_no=8, region="main", word_count=10)],
    )
    assert res_2a["sections_located"]["intro_closing"] == "p2.tex:6"
    assert res_2a["sections_located"]["method"] == "p2.tex:8"
    assert "spin chains" in res_2a["term_overlap"]["abstract_intro_terms"]

    # 2b) No intro + no untitled opening prose -> falls back to section 1 for intro_closing & section 2 for method
    lines_empty_open = _make_lines(
        [
            ("p2b.tex", 2, r"\begin{abstract}", "abstract", 1),
            ("p2b.tex", 3, r"We probe Heisenberg spin chains under staggered fields.", "abstract", 1),
            ("p2b.tex", 4, r"\end{abstract}", "abstract", 1),
            ("p2b.tex", 6, r"\section{Overview}", "main", 2),
            ("p2b.tex", 7, r"Heisenberg spin chains support gapless modes.", "main", 2),
            ("p2b.tex", 9, r"\section{Setup}", "main", 3),
            ("p2b.tex", 10, r"The staggered field opens a bulk excitation gap.", "main", 3),
        ]
    )
    res_2b = audit_progressive_disclosure(lines_empty_open, [])
    assert res_2b["sections_located"]["intro_closing"] == "p2b.tex:7"
    assert res_2b["sections_located"]["method"] == "p2b.tex:9"

    # 3) No intro + \paragraph{Setup.}
    lines_para = _make_lines(
        [
            ("p3.tex", 2, r"\begin{abstract}", "abstract", 1),
            ("p3.tex", 3, r"We derive a variational bound for transverse-field Ising ladders.", "abstract", 1),
            ("p3.tex", 4, r"\end{abstract}", "abstract", 1),
            ("p3.tex", 6, r"Transverse-field Ising ladders host symmetry-protected sectors.", "main", 2),
            ("p3.tex", 8, r"\paragraph{Setup.}", "main", 3),
            ("p3.tex", 9, r"We label the Ising ladder rungs by site index.", "main", 3),
        ]
    )
    res_3 = audit_progressive_disclosure(lines_para, [])
    assert res_3["sections_located"]["intro_closing"] == "p3.tex:6"
    assert res_3["sections_located"]["method"] == "p3.tex:8"
    assert "ising" in res_3["term_overlap"]["intro_method_terms"]

    # 4) No intro + run-in \emph{Setup.}--- / \textit{Setup.}-- / Unicode em-dash — + isolation checks
    for idx, runin_line in enumerate(
        [
            r"\emph{Setup.}--- We construct the Ising chain Hamiltonian with periodic boundaries.",
            r"\textit{Setup.}-- We construct the Ising chain Hamiltonian with periodic boundaries.",
            r"\emph{Setup.}— We construct the Ising chain Hamiltonian with periodic boundaries.",
        ],
        start=1,
    ):
        lines_runin = _make_lines(
            [
                (f"p4_{idx}.tex", 2, r"\begin{abstract}", "abstract", 1),
                (f"p4_{idx}.tex", 3, r"We examine Ising chain excitations with periodic boundaries.", "abstract", 1),
                (f"p4_{idx}.tex", 4, r"\end{abstract}", "abstract", 1),
                (f"p4_{idx}.tex", 6, r"Ising chain excitations depend on boundary parity.", "main", 2),
                # Non-first line of same paragraph must NOT trigger run-in heading
                (f"p4_{idx}.tex", 7, r"\emph{Not a heading.}--- Secondary continuation line.", "main", 2),
                # Multi-line display math & figure float containing \emph{...}--- must NOT trigger
                (f"p4_{idx}.tex", 9, r"\begin{equation}", "main", 3),
                (f"p4_{idx}.tex", 10, r"\emph{FakeMath.}--- H = J Z_1 Z_2", "main", 3),
                (f"p4_{idx}.tex", 11, r"\end{equation}", "main", 3),
                (f"p4_{idx}.tex", 13, r"\begin{figure}", "main", 4),
                (f"p4_{idx}.tex", 14, r"\emph{FakeFloat.}--- Panel schematic.", "main", 4),
                (f"p4_{idx}.tex", 15, r"\end{figure}", "main", 4),
                # Genuine paragraph-start run-in heading
                (f"p4_{idx}.tex", 17, runin_line, "main", 5),
            ]
        )
        res_4 = audit_progressive_disclosure(lines_runin, [])
        assert res_4["sections_located"]["intro_closing"] == f"p4_{idx}.tex:6"
        assert res_4["sections_located"]["method"] == f"p4_{idx}.tex:17"
        assert "We construct the Ising chain Hamiltonian" in res_4["excerpts"]["method"]
        assert "FakeMath" not in res_4["excerpts"]["method"]
        assert "FakeFloat" not in res_4["excerpts"]["method"]
        assert "ising chain" in res_4["term_overlap"]["intro_method_terms"]


