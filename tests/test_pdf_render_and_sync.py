"""Tests for Layer V2 visual review, PyMuPDF text extraction, and PDF-vs-caption sync (`asr.pdf_render`)."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from asr.pdf_render import (
    LATEX_GREEK_TO_UNICODE,
    LAYER_V2_CHECKLIST,
    UNICODE_TO_LATEX_GREEK,
    VISUAL_REVIEW_PROTOCOL,
    RenderResult,
    _flatten_latex_for_sync,
    check_pdf_caption_sync,
    expand_symbol_aliases,
    extract_pdf_text_info,
    flatten_latex_for_sync,
    render_pdf_pages,
)


def _create_test_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a real multi-page synthetic PDF with full Unicode support using PyMuPDF."""
    import html

    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page()
            html_body = "<br>".join(html.escape(line) for line in text.splitlines())
            page.insert_htmlbox(
                pymupdf.Rect(50, 50, 550, 750),
                f"<div style='font-size:11pt'>{html_body}</div>",
            )
        doc.save(str(path))
    finally:
        doc.close()
    return path


def test_render_result_layer_v2_defaults_and_serialization() -> None:
    res = RenderResult(
        pdf_path="paper.pdf",
        out_dir="out",
        backend="fitz",
        dpi=150,
    )
    assert res.visual_review_protocol == VISUAL_REVIEW_PROTOCOL
    assert "Layer V1" in res.visual_review_protocol
    assert "Layer V2" in res.visual_review_protocol
    assert "NEVER police color palettes or decorative aesthetics" in res.visual_review_protocol

    ids = [item["id"] for item in res.layer_v2_checklist]
    assert ids == [
        "VISUAL_HIERARCHY",
        "SELF_EVIDENCE_AND_LEGEND_TAX",
        "MINIMAL_DATA_FOCUS",
        "CROSS_PANEL_ENCODING_CONSISTENCY",
        "FLOWCHART_GRAMMAR_AND_CLUTTER",
        "SLOT_VALUE_AND_INLINE_FIT",
        "AXIS_AND_CALLOUT_ALIGNMENT",
        "FIRST_PAGE_ANCHOR_CHECK",
    ]
    assert len(res.layer_v2_checklist) == len(LAYER_V2_CHECKLIST) == 8
    for item_id in ids:
        assert item_id in res.visual_review_protocol
    assert all(isinstance(v, str) and v for item in res.layer_v2_checklist for v in item.values())

    by_id = {item["id"]: item for item in res.layer_v2_checklist}
    # v5.3.0 Layer V2 item (4): cross-branch row-order & semantic color-encoding rules
    item4_check = by_id["CROSS_PANEL_ENCODING_CONSISTENCY"]["check"].lower()
    assert "row-order" in item4_check
    assert "semantic color-encoding" in item4_check
    assert "branches" in item4_check
    assert "row-order" in res.visual_review_protocol.lower()
    assert "semantic color-encoding" in res.visual_review_protocol.lower()

    # v5.3.0 Layer V2 item (5): 100% theorem-label coverage across diagram branches
    item5_check = by_id["FLOWCHART_GRAMMAR_AND_CLUTTER"]["check"].lower()
    assert "100% theorem-label coverage" in item5_check
    assert "diamond" in item5_check
    assert "sm sx" in item5_check
    assert "100% theorem-label coverage" in res.visual_review_protocol.lower()

    assert res.extracted_page_texts == {}

    # Mutating one RenderResult checklist must not mutate module constant
    res.layer_v2_checklist[0]["id"] = "MUTATED"
    assert LAYER_V2_CHECKLIST[0]["id"] == "VISUAL_HIERARCHY"

    payload = json.loads(json.dumps(res.to_dict()))
    assert payload["extracted_page_texts"] == {}
    assert len(payload["layer_v2_checklist"]) == 8


def test_latex_greek_to_unicode_and_expand_symbol_aliases() -> None:
    expected_pairs = {
        r"\Lambda": "Λ",
        r"\eta": "η",
        r"\varphi": "φ",
        r"\rho": "ρ",
        r"\alpha": "α",
        r"\omega": "ω",
        r"\Delta": "Δ",
        r"\Omega": "Ω",
    }
    for macro, glyph in expected_pairs.items():
        assert LATEX_GREEK_TO_UNICODE[macro] == glyph
    assert UNICODE_TO_LATEX_GREEK["Λ"] == r"\Lambda"
    assert UNICODE_TO_LATEX_GREEK["η"] == r"\eta"

    assert {r"\Lambda", "Λ"} <= expand_symbol_aliases(r"\Lambda")
    assert {r"\Lambda", "Λ"} <= expand_symbol_aliases("Λ")
    assert {r"\varphi", r"\phi", "φ"} <= expand_symbol_aliases(r"\varphi")
    assert {r"\eta", "η"} <= expand_symbol_aliases(r"$\eta$")
    assert {r"\rho_*", "ρ_*", "ρ*"} <= expand_symbol_aliases(r"\rho_*")


def test_dummy_corrupt_and_missing_pdf_never_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_pdf = tmp_path / "does_not_exist.pdf"
    info_missing = extract_pdf_text_info(missing_pdf)
    assert info_missing["available"] is False
    assert info_missing["error"]
    assert info_missing["page_texts"] == {}
    assert info_missing["tokens"] == []

    sync_missing = check_pdf_caption_sync(missing_pdf, "Step 0 plot.")
    assert sync_missing["pdf_readable"] is False
    assert sync_missing["synced"] is True
    assert sync_missing["issues"] == []

    # Stub / corrupt PDF bytes (`%PDF-1.4` like existing unit tests)
    stub_pdf = tmp_path / "stub.pdf"
    stub_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    info_stub = extract_pdf_text_info(stub_pdf)
    assert info_stub["available"] is False
    assert info_stub["page_texts"] == {}

    sync_stub = check_pdf_caption_sync(stub_pdf, "Caption with Step 0.")
    assert sync_stub["pdf_readable"] is False
    assert sync_stub["missing_steps"] == []

    # render_pdf_pages with extract_text=True on stub PDF must succeed cleanly
    import subprocess

    monkeypatch.setattr("asr.pdf_render.detect_pdf_renderer", lambda: ("pdftoppm", "/usr/bin/pdftoppm"))

    def _fake_run(cmd, **_kwargs):
        prefix = Path(cmd[-1])
        Path(f"{prefix}-1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("asr.pdf_render.subprocess.run", _fake_run)
    res = render_pdf_pages(stub_pdf, tmp_path / "out_stub", pages="1", extract_text=True)
    assert res.pages_rendered == [1]
    assert res.extracted_page_texts == {}


def test_real_pymupdf_pdf_render_and_text_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _create_test_pdf(
        tmp_path / "fig_sample.pdf",
        [
            "Step 1\nRewrite in w\n\u039b(w)\n\u22123 \u22122 \u22121\nL = 14\nOLD\neOLD\n",
            "Step 2\nL = 21\neSPT\n",
        ],
    )

    info = extract_pdf_text_info(pdf_path)
    assert info["available"] is True
    assert info["page_count"] == 2
    assert "-3 -2 -1" in info["page_texts"][1]
    assert "\u039b(w)" in info["page_texts"][1]
    assert "\u2212" not in info["full_text"]
    assert set(info["tokens"]) >= {"OLD", "eOLD", "eSPT"}
    assert info["step_numbers"] == [1, 2]
    assert info["size_tags"] == ["L=14", "L=21"]

    # Force fitz/pymupdf render backend to verify actual rendering + text extraction
    monkeypatch.setattr("asr.pdf_render.detect_pdf_renderer", lambda: ("fitz", "pymupdf"))
    res = render_pdf_pages(pdf_path, tmp_path / "pages_on", pages="1-2", dpi=150, extract_text=True)
    assert res.backend == "fitz"
    assert res.pages_rendered == [1, 2]
    assert all(Path(p).is_file() for p in res.image_paths)
    assert set(res.extracted_page_texts.keys()) == {1, 2}
    assert "OLD" in res.extracted_page_texts[1]
    assert "eSPT" in res.extracted_page_texts[2]
    assert len(res.layer_v2_checklist) == 8

    # extract_text=False skips text extraction
    res_no_txt = render_pdf_pages(pdf_path, tmp_path / "pages_off", pages="1", dpi=120, extract_text=False)
    assert res_no_txt.extracted_page_texts == {}


def test_check_pdf_caption_sync_catches_stale_terms_steps_sizes_and_legend_tax(tmp_path: Path) -> None:
    pdf_path = _create_test_pdf(
        tmp_path / "fig_complex.pdf",
        [
            (
                "Cluster Geometry (Steps 1\u20133)\n"
                "OLD\neOLD\neSPT\nMPS\nSPT\nCUSTOM\n"
                "GHz meV PDF URL FIG MAX MIN ALL YES NO AND FOR NOT\n"
                "L = 14\nL = 21\nlegacy_label\n\u03c1_*\n"
            )
        ],
    )

    caption = (
        r"Decision flowchart. Step~0 reduces clusters while Steps~1--3 test symmetry. "
        r"Comparing $(e_{\mathrm{SPT}})$ at $L = 21$ with ringed bead, open symbols, and solid arcs."
    )
    body = (
        r"In the main text we verify MPS and SPT phases with $e_{\mathrm{SPT}}$, "
        r"avoiding dashed even-$d$, hollow markers, and dashed arcs."
    )

    sync = check_pdf_caption_sync(
        pdf_path,
        caption,
        body_text=body,
        known_acronyms={"CUSTOM"},
        deprecated_terms={"legacy_label", r"\rho_*"},
    )
    assert sync["pdf_readable"] is True
    assert sync["synced"] is False
    assert set(sync["stale_pdf_terms"]) == {"OLD", "eOLD", "legacy_label", r"\rho_*"}
    assert sync["missing_steps"] == [0]
    assert sync["omitted_size_tags"] == ["L=14"]
    assert set(sync["legend_tax_terms"]) == {
        "ringed bead",
        "dashed even-d",
        "open symbols",
        "hollow",
        "solid arcs",
        "dashed arcs",
    }
    assert any("OLD" in issue for issue in sync["issues"])
    assert any("eOLD" in issue for issue in sync["issues"])
    assert any("Step 0" in issue for issue in sync["issues"])
    assert any("L=14" in issue for issue in sync["issues"])


def test_check_pdf_caption_sync_clean_case_passes(tmp_path: Path) -> None:
    pdf_path = _create_test_pdf(
        tmp_path / "fig_clean.pdf",
        ["Step 1\nPM\nSPT\nGHz\nL = 14\nL = 21\nN = 7\n"],
    )
    caption = r"Step~1 phase diagram showing $\mathrm{PM}$ and SPT phases at $L = 14$ and $L = 21$ ($N = 7$)."
    sync = check_pdf_caption_sync(pdf_path, caption)
    assert sync["pdf_readable"] is True
    assert sync["synced"] is True
    assert sync["issues"] == []
    assert sync["stale_pdf_terms"] == []
    assert sync["missing_steps"] == []
    assert sync["omitted_size_tags"] == []
    assert sync["legend_tax_terms"] == []

    # Also test shorthand size list `$L = 14, 21$` in caption
    caption_list = r"Step~1 phase diagram showing $\mathrm{PM}$ and SPT phases for $L = 14, 21$."
    sync_list = check_pdf_caption_sync(pdf_path, caption_list)
    assert sync_list["synced"] is True
    assert sync_list["omitted_size_tags"] == []


def test_check_pdf_caption_sync_legend_tax_isolation_and_precomputed_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _create_test_pdf(
        tmp_path / "fig_schematic.pdf",
        ["Step 1\neSPT\nMPS\n"],
    )
    caption = r"Step~1 schematic of the MPS phase diagram."
    unrelated_body = (
        r"Section~II introduces $e_{\mathrm{SPT}}$ in the main text. "
        r"In Fig.~5 (unrelated plot), open symbols and dashed arcs denote numerical curves."
    )

    # 1. Backward-compatible default (`legend_tax_text=None`) scans caption + body_text
    sync_default = check_pdf_caption_sync(pdf_path, caption, body_text=unrelated_body)
    assert sync_default["stale_pdf_terms"] == []
    assert set(sync_default["legend_tax_terms"]) == {"open symbols", "dashed arcs"}
    assert sync_default["synced"] is False

    # 2. Scoped `legend_tax_text=caption` prevents cross-figure contamination while still using
    #    `body_text` + `body_flat` to resolve `$e_{\mathrm{SPT}}$` token presence cleanly
    assert _flatten_latex_for_sync is flatten_latex_for_sync
    body_flat = flatten_latex_for_sync(unrelated_body)
    precomputed_info = extract_pdf_text_info(pdf_path)

    flatten_calls: list[str] = []
    orig_flatten = flatten_latex_for_sync

    def _spy_flatten(text: str) -> str:
        flatten_calls.append(text)
        return orig_flatten(text)

    def _fail_extract(_path: Path | str):
        raise AssertionError("extract_pdf_text_info should not be called when pdf_info is supplied")

    monkeypatch.setattr("asr.pdf_render.flatten_latex_for_sync", _spy_flatten)
    monkeypatch.setattr("asr.pdf_render.extract_pdf_text_info", _fail_extract)

    sync_scoped = check_pdf_caption_sync(
        pdf_path,
        caption,
        body_text=unrelated_body,
        legend_tax_text=caption,
        body_flat=body_flat,
        pdf_info=precomputed_info,
    )
    assert sync_scoped["pdf_readable"] is True
    assert sync_scoped["synced"] is True
    assert sync_scoped["stale_pdf_terms"] == []
    assert sync_scoped["legend_tax_terms"] == []
    assert sync_scoped["issues"] == []
    # Full manuscript `unrelated_body` must NOT have been re-flattened
    assert all(unrelated_body not in arg for arg in flatten_calls)

    # 3. Scoped `legend_tax_text` still catches legend-tax phrases present in the target figure's citing prose
    citing_prose = f"{caption}\nAs shown in Fig.~1, hollow markers trace the boundary."
    sync_citing = check_pdf_caption_sync(
        pdf_path,
        caption,
        body_text=unrelated_body,
        legend_tax_text=citing_prose,
        body_flat=body_flat,
        pdf_info=precomputed_info,
    )
    assert sync_citing["legend_tax_terms"] == ["hollow"]
    assert sync_citing["synced"] is False

    # 4. Explicit empty `legend_tax_text=""` suppresses legend-tax checks cleanly
    sync_empty = check_pdf_caption_sync(
        pdf_path,
        caption + " Uses ringed bead markers.",
        body_text=unrelated_body,
        legend_tax_text="",
        body_flat=body_flat,
        pdf_info=precomputed_info,
    )
    assert sync_empty["legend_tax_terms"] == []
    assert sync_empty["synced"] is True


def test_check_pdf_caption_sync_exempts_open_symbols_and_hollow_on_numerical_data_plots(
    tmp_path: Path,
) -> None:
    # 1. Numerical data plot with continuous axis ticks -> exempts `open symbols` and `hollow`
    plot_pdf = _create_test_pdf(
        tmp_path / "fig_scaling_plot.pdf",
        [
            "0.00 0.25 0.50 0.75 1.00\n"
            "10-6 10-5 10-4 10-3\n"
            "Energy gap vs coupling J\n"
            "L = 12\nL = 16\n"
        ],
    )
    data_caption = (
        r"Finite-size scaling of the energy gap versus coupling $J$ from DMRG at $L = 12, 16$. "
        r"Open symbols and hollow circles denote unconverged points; inset shows the fit."
    )
    sync_data = check_pdf_caption_sync(plot_pdf, data_caption)
    assert sync_data["pdf_readable"] is True
    assert sync_data["legend_tax_terms"] == []
    assert sync_data["synced"] is True

    # 2. Schematic legend-tax phrases (`ringed bead`, `dashed even-d`, `solid arcs`, `dashed arcs`)
    #    remain flagged even on a numerical data plot
    mixed_caption = (
        data_caption + " Schematic overlay adds a ringed bead and solid arcs with dashed even-d connectors."
    )
    sync_mixed = check_pdf_caption_sync(plot_pdf, mixed_caption)
    assert set(sync_mixed["legend_tax_terms"]) == {"ringed bead", "solid arcs", "dashed even-d"}
    assert "open symbols" not in sync_mixed["legend_tax_terms"]
    assert "hollow" not in sync_mixed["legend_tax_terms"]
    assert sync_mixed["synced"] is False

    # 3. Pure schematic without numeric axis ticks/sizes still flags `open symbols` and `hollow`
    schem_pdf = _create_test_pdf(
        tmp_path / "fig_cartoon.pdf",
        ["Bulk chain\nBoundary cut\nLeft half\nRight half\n"],
    )
    schem_caption = "Schematic illustration of the lattice cut using open symbols and hollow vertices."
    sync_schem = check_pdf_caption_sync(schem_pdf, schem_caption)
    assert set(sync_schem["legend_tax_terms"]) == {"open symbols", "hollow"}
    assert sync_schem["synced"] is False


def test_check_pdf_caption_sync_figure_ambiguous_or_informal_abbr(tmp_path: Path) -> None:
    # 1. Positive hits: SM S1, coex., err, dash, rep., [Smith et al.]
    bad_pdf = _create_test_pdf(
        tmp_path / "fig_abbr_hits.pdf",
        [
            "SM S1 details\n"
            "Phase coex. region\n"
            "Fitting err bound\n"
            "Use dash line\n"
            "Symmetry rep. sector\n"
            "Previous fit [Smith et al.]\n"
        ],
    )
    sync_bad = check_pdf_caption_sync(
        bad_pdf,
        "Phase diagram of the spin chain.",
        known_acronyms={"SM"},
    )
    assert sync_bad["pdf_readable"] is True
    assert sync_bad["synced"] is False
    abbrs = sync_bad["ambiguous_or_informal_abbrs"]
    tokens_by_kind = {(item["kind"], item["token"]) for item in abbrs}
    assert ("ambiguous_sm_tag", "SM S1") in tokens_by_kind
    assert ("informal_truncation", "coex.") in tokens_by_kind
    assert ("informal_truncation", "err") in tokens_by_kind
    assert ("informal_truncation", "dash") in tokens_by_kind
    assert ("informal_truncation", "rep.") in tokens_by_kind
    assert ("embedded_bracket_citation", "[Smith et al.]") in tokens_by_kind
    assert sum(1 for iss in sync_bad["issues"] if iss.startswith("FIGURE_AMBIGUOUS_OR_INFORMAL_ABBR:")) == len(abbrs)

    # 2. Negative exemptions: coexistence, coexisting, coexist, error, dashed, approx., eq., fig., ref., [1], [S1]
    clean_pdf = _create_test_pdf(
        tmp_path / "fig_abbr_clean.pdf",
        [
            "Phase coexistence and coexisting sectors coexist here\n"
            "Relative error bar with dashed curve\n"
            "approx. eq. (1), fig. 2, ref. [1], note [S1], sec. 3, vs. baseline, etc.\n"
            "e.g., i.e., et al.\n"
        ],
    )
    sync_clean = check_pdf_caption_sync(
        clean_pdf,
        "Phase coexistence with relative error bar.",
    )
    assert sync_clean["pdf_readable"] is True
    assert sync_clean["ambiguous_or_informal_abbrs"] == []
    assert sync_clean["synced"] is True
    assert sync_clean["issues"] == []


def test_layer_v2_v54_checklist_and_protocol_upgrades() -> None:
    """Verify universal Layer V2 upgrades for items (2), (4), (5), Visibility Lens invariant, and zero color policing."""
    assert len(LAYER_V2_CHECKLIST) == 8
    ids = [item["id"] for item in LAYER_V2_CHECKLIST]
    assert ids == [
        "VISUAL_HIERARCHY",
        "SELF_EVIDENCE_AND_LEGEND_TAX",
        "MINIMAL_DATA_FOCUS",
        "CROSS_PANEL_ENCODING_CONSISTENCY",
        "FLOWCHART_GRAMMAR_AND_CLUTTER",
        "SLOT_VALUE_AND_INLINE_FIT",
        "AXIS_AND_CALLOUT_ALIGNMENT",
        "FIRST_PAGE_ANCHOR_CHECK",
    ]

    by_id = {item["id"]: item["check"].lower() for item in LAYER_V2_CHECKLIST}
    proto = VISUAL_REVIEW_PROTOCOL
    proto_lower = proto.lower()

    # Visibility Lens Only + Hard Red Line: never police color palettes or decorative aesthetics
    assert "diagnostic observations only" in proto_lower
    assert "NEVER police color palettes or decorative aesthetics." in proto
    all_v2_text = proto_lower + "\n" + "\n".join(by_id.values())
    forbidden_color_policing_terms = (
        "background tint",
        "tint fill",
        "light tint",
        "colored box",
        "color scheme",
        "pastel",
        "box fill",
        "fill color",
    )
    for term in forbidden_color_policing_terms:
        assert term not in all_v2_text, f"Unexpected color-policing phrasing found: {term!r}"

    # Universal enhancement 1: Item (2) SELF_EVIDENCE_AND_LEGEND_TAX
    item2 = by_id["SELF_EVIDENCE_AND_LEGEND_TAX"]
    for phrase in (
        "standalone readability without long captions",
        "unanchored orphan labels",
        "truncated partial subset of theorem premises",
        "honest general label",
    ):
        assert phrase in item2, f"Missing {phrase!r} in item (2) checklist"
        assert phrase in proto_lower, f"Missing {phrase!r} in VISUAL_REVIEW_PROTOCOL"

    # Universal enhancement 2: Item (4) CROSS_PANEL_ENCODING_CONSISTENCY
    item4 = by_id["CROSS_PANEL_ENCODING_CONSISTENCY"]
    for phrase in (
        "visual encoding and layout accurately match",
        "clear visual separation between adjacent subpanels",
        "legible visual hierarchy",
    ):
        assert phrase in item4, f"Missing {phrase!r} in item (4) checklist"
        assert phrase in proto_lower, f"Missing {phrase!r} in VISUAL_REVIEW_PROTOCOL"

    # Universal enhancement 2: Item (5) FLOWCHART_GRAMMAR_AND_CLUTTER
    item5 = by_id["FLOWCHART_GRAMMAR_AND_CLUTTER"]
    for phrase in (
        "yes/no decision branches",
        "logical consequences or operational next steps",
        "illustrative examples directly at decision endpoints",
        "separate labeled sideboxes/callouts",
    ):
        assert phrase in item5, f"Missing {phrase!r} in item (5) checklist"
        assert phrase in proto_lower, f"Missing {phrase!r} in VISUAL_REVIEW_PROTOCOL"


def test_layer_v2_v56_universal_structural_upgrades() -> None:
    """Verify v5.6 universal Layer V2 cues on items (2), (4), (5), (6), (8) and strict red-line invariants."""
    expected_ids = [
        "VISUAL_HIERARCHY",
        "SELF_EVIDENCE_AND_LEGEND_TAX",
        "MINIMAL_DATA_FOCUS",
        "CROSS_PANEL_ENCODING_CONSISTENCY",
        "FLOWCHART_GRAMMAR_AND_CLUTTER",
        "SLOT_VALUE_AND_INLINE_FIT",
        "AXIS_AND_CALLOUT_ALIGNMENT",
        "FIRST_PAGE_ANCHOR_CHECK",
    ]
    assert len(LAYER_V2_CHECKLIST) == 8
    assert [item["id"] for item in LAYER_V2_CHECKLIST] == expected_ids

    by_id = {item["id"]: item["check"].lower() for item in LAYER_V2_CHECKLIST}
    proto = VISUAL_REVIEW_PROTOCOL
    proto_lower = proto.lower()

    # Visibility Lens Only + Hard Red Line verbatim intact
    red_line = "NEVER police color palettes or decorative aesthetics."
    assert "diagnostic observations only" in proto_lower
    assert red_line in proto

    # Zero color/background-tint/decorative-styling rules outside the explicit red-line sentence
    proto_without_red_line = proto.replace(red_line, "").lower()
    all_v2_body = proto_without_red_line + "\n" + "\n".join(by_id.values())
    forbidden_aesthetic_terms = (
        "background tint",
        "white background",
        "light background",
        "tint fill",
        "light tint",
        "colored box",
        "color scheme",
        "color palette",
        "decorative styling",
        "pastel",
        "box fill",
        "fill color",
    )
    for term in forbidden_aesthetic_terms:
        assert term not in all_v2_body, f"Forbidden color/aesthetic rule found: {term!r}"

    # Item (2) SELF_EVIDENCE_AND_LEGEND_TAX: generic-vs-example symbol scope + reading entry point
    item2 = by_id["SELF_EVIDENCE_AND_LEGEND_TAX"]
    for phrase in (
        "specific-model symbols",
        "concrete worked example",
        "label it explicitly as an example",
        "clear visual reading entry point",
    ):
        assert phrase in item2, f"Missing {phrase!r} in item (2) checklist"
        assert phrase in proto_lower, f"Missing {phrase!r} in VISUAL_REVIEW_PROTOCOL"

    # Item (4) CROSS_PANEL_ENCODING_CONSISTENCY: intermediate-vs-final separation + cross-step continuity
    item4 = by_id["CROSS_PANEL_ENCODING_CONSISTENCY"]
    for phrase in (
        "intermediate-vs-final encoding separation",
        "unresolved intermediate branches",
        "final outcome states",
        "premature conclusion leakage",
        "cross-step example continuity",
        "silently swapping the example object mid-way",
    ):
        assert phrase in item4, f"Missing {phrase!r} in item (4) checklist"
        assert phrase in proto_lower, f"Missing {phrase!r} in VISUAL_REVIEW_PROTOCOL"

    # Item (5) FLOWCHART_GRAMMAR_AND_CLUTTER: action-oriented step labels + single numbering hierarchy
    item5 = by_id["FLOWCHART_GRAMMAR_AND_CLUTTER"]
    for phrase in (
        "action-oriented step labels",
        "concrete actions",
        "step 1/2/3",
        "input-operation-output",
        "single numbering hierarchy",
        "redundant numbering schemes",
    ):
        assert phrase in item5, f"Missing {phrase!r} in item (5) checklist"
        assert phrase in proto_lower, f"Missing {phrase!r} in VISUAL_REVIEW_PROTOCOL"

    # Item (6) SLOT_VALUE_AND_INLINE_FIT: single clear purpose per figure
    item6 = by_id["SLOT_VALUE_AND_INLINE_FIT"]
    for phrase in (
        "single clear purpose",
        "overlapping redundancy across figures",
    ):
        assert phrase in item6, f"Missing {phrase!r} in item (6) checklist"
        assert phrase in proto_lower, f"Missing {phrase!r} in VISUAL_REVIEW_PROTOCOL"

    # Item (8) FIRST_PAGE_ANCHOR_CHECK: Abstract <-> Fig. 1 visual-abstraction alignment
    item8 = by_id["FIRST_PAGE_ANCHOR_CHECK"]
    for phrase in (
        "visual-abstraction alignment",
        "skimming abstract + fig. 1",
        "coherent first-pass loop",
    ):
        assert phrase in item8, f"Missing {phrase!r} in item (8) checklist"
        assert phrase in proto_lower, f"Missing {phrase!r} in VISUAL_REVIEW_PROTOCOL"

