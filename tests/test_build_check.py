"""Offline unit tests for cross-platform LaTeX compilation & `.log` regression checker (`asr.build_check`)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from asr.build_check import (
    BuildCheckReport,
    OverfullBox,
    check_latex_build,
    detect_latex_engine,
    inspect_combined_pdf_navigation,
    parse_latex_log,
)

CLEAN_PRL_LOG = """\
This is pdfTeX, Version 3.141592653-2.6-1.40.25 (TeX Live 2024) (preloaded format=pdflatex 2024.5.1)
entering extended mode
 restricted \\write18 enabled.
**main.tex
(./main.tex
LaTeX2e <2023-11-01> patch level 1
(/usr/share/texlive/texmf-dist/tex/latex/revtex/revtex4-2.cls
Document Class: revtex4-2 2022/06/05/12:00:00 4.2f (https://journals.aps.org/revtex/ for documentation)
Class revtex4-2 Warning: Repair the float package.
)
(./main.aux)
LaTeX Font Warning: Font shape `OT1/cmr/bx/sc' undefined
(Font)              using `OT1/cmr/bx/n' instead on input line 18.
Overfull \\hbox (1.85pt too wide) in paragraph at lines 40--44
[]\\OT1/cmr/m/n/10 Minor sub-threshold protrusion in Ref. [12] here.|
Underfull \\hbox (badness 10000) in paragraph at lines 55--60
[1{/var/lib/texmf/fonts/map/pdftex/updmap/pdftex.map}]
[2 <./fig1.pdf>]
Underfull \\hbox (badness 4200) in paragraph at lines 122--128
[3 <./fig2.pdf>]
[4] (./main.aux) )
Output written on main.pdf (4 pages, 284512 bytes).
Transcript written on main.log.
"""


def test_clean_revtex_prl_log_within_page_limit() -> None:
    report = parse_latex_log(
        CLEAN_PRL_LOG,
        tex_path="/papers/prl/main.tex",
        log_path="/papers/prl/main.log",
        overfull_threshold_pt=5.0,
        page_limit=4,
    )
    assert isinstance(report, BuildCheckReport)
    assert report.compiled_ok is True
    assert report.status == "ok"
    assert report.engine == "log_only"
    assert report.page_count == 4
    assert report.page_limit == 4
    assert report.page_limit_exceeded is False
    assert report.errors == []
    assert report.undefined_refs == []
    assert report.undefined_citations == []
    assert report.multiply_defined_labels == []
    assert report.overfull_hboxes == []
    assert report.underfull_hbox_count == 2
    # 1 Class revtex4-2 Warning + 1 multi-line LaTeX Font Warning
    assert report.warning_count == 2
    assert report.affected_pages == []
    assert report.suggested_render_pages == []

    payload = report.to_dict()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["status"] == "ok"
    assert payload["page_count"] == 4


def test_prl_page_limit_exceeded_sets_failed_and_suggested_render_pages() -> None:
    log_5p = CLEAN_PRL_LOG.replace(
        "[4] (./main.aux) )\nOutput written on main.pdf (4 pages, 284512 bytes).",
        "[4]\n[5] (./main.aux) )\nOutput written on main.pdf (5 pages, 312000 bytes).",
    )
    report = parse_latex_log(log_5p, page_limit=4)
    assert report.compiled_ok is True
    assert report.page_count == 5
    assert report.page_limit == 4
    assert report.page_limit_exceeded is True
    assert report.status == "failed"
    assert report.affected_pages == [5]
    assert report.suggested_render_pages == [4, 5]


def test_page_limit_exceeded_combines_with_earlier_overfull_pages() -> None:
    log_6p = """\
[1]
Overfull \\hbox (9.4pt too wide) in paragraph at lines 80--88
[]\\OT1/cmr/m/n/10 VeryLongUnbreakableIdentifierInColumnTwo|
[2]
[3]
[4]
[5]
[6]
Output written on letter.pdf (6 pages, 400123 bytes).
"""
    report = parse_latex_log(log_6p, page_limit=4)
    assert report.page_count == 6
    assert report.page_limit_exceeded is True
    assert report.status == "failed"
    assert len(report.overfull_hboxes) == 1
    assert report.overfull_hboxes[0].page == 2
    assert report.affected_pages == [2, 5, 6]
    assert report.suggested_render_pages == [2, 4, 5, 6]


@pytest.mark.parametrize(
    ("output_block", "expected_pages"),
    [
        ("Output written on main.pdf (1 page, 45120 bytes).\n", 1),
        ("Output written on main.pdf (4 pages).\n", 4),
        (
            "Output written on /home/alice/projects/superconductivity/prl_draft_final_v3.pd\n"
            "f (4 pages, 289012 bytes).\n",
            4,
        ),
        (
            "Output written on /very/long/path/to/manuscript_revised_final.pdf (5\n"
            "pages, 312456 bytes).\n",
            5,
        ),
        (
            "Output written on /very/long/path/to/manuscript_revised_final.pdf (7 p\n"
            "ages, 512000 bytes).\n",
            7,
        ),
        (
            "Output written on /home/alice/drafts (v2)/long_prl_submission_name_2026.pdf\n"
            " (12 pages, 987654 bytes).\n",
            12,
        ),
    ],
)
def test_multiline_and_singular_output_written_on_page_count(
    output_block: str, expected_pages: int
) -> None:
    log_text = "This is pdfTeX\n[1]\n" + output_block + "Transcript written on main.log.\n"
    report = parse_latex_log(log_text)
    assert report.page_count == expected_pages
    assert report.status == "ok"


def test_overfull_hbox_threshold_filtering_line_formats_and_excerpts() -> None:
    log_text = """\
Overfull \\hbox (4.99pt too wide) in paragraph at lines 10--15
[]\\OT1/cmr/m/n/10 Below threshold with citation [99] that must not corrupt page|
Overfull \\hbox (5.0pt too wide) in paragraph at lines 22--27
[]\\OT1/cmr/m/n/10 Exact threshold boundary line with Ref. [15]|
[1{/var/lib/texmf/fonts/map/pdftex/updmap/pdftex.map}]
Overfull \\hbox (14.25pt too wide) detected at line 104
[1] Ref. Smith et al. very long unbreakable DOI 10.1103/PhysRevLett.130.010203|
[2 <./fig1.pdf>]
Overfull \\hbox (7.8pt too wide) has occurred while \\output is active
[3]
Output written on main.pdf (3 pages, 180000 bytes).
"""
    report = parse_latex_log(log_text, overfull_threshold_pt=5.0)
    assert report.compiled_ok is True
    assert report.status == "warnings"
    assert report.page_count == 3
    assert len(report.overfull_hboxes) == 3

    b0, b1, b2 = report.overfull_hboxes
    assert b0 == OverfullBox(
        pt=5.0,
        line_start=22,
        line_end=27,
        page=1,
        excerpt="[]\\OT1/cmr/m/n/10 Exact threshold boundary line with Ref. [15]|",
    )
    assert b1 == OverfullBox(
        pt=14.25,
        line_start=104,
        line_end=104,
        page=2,
        excerpt="[1] Ref. Smith et al. very long unbreakable DOI 10.1103/PhysRevLett.130.010203|",
    )
    assert b2 == OverfullBox(
        pt=7.8,
        line_start=None,
        line_end=None,
        page=3,
        excerpt="",
    )
    assert report.affected_pages == [1, 2, 3]
    assert report.suggested_render_pages == [1, 2, 3]

    # Raising threshold to 10.0pt keeps only the 14.25pt box on page 2
    strict = parse_latex_log(log_text, overfull_threshold_pt=10.0)
    assert len(strict.overfull_hboxes) == 1
    assert strict.overfull_hboxes[0].pt == 14.25
    assert strict.affected_pages == [2]


def test_undefined_refs_natbib_and_latex_citations_and_deduplication() -> None:
    # Include a realistic 79-char hard-wrapped warning and a `(natbib)` continuation warning
    wrapped_ref_line1 = (
        "LaTeX Warning: Reference `sec:very_long_section_label_in_appendix_a' on page 3 u"
    )
    assert len(wrapped_ref_line1) >= 75
    log_text = (
        "LaTeX Warning: Reference `eq:hamiltonian' on page 1 undefined on input line 34.\n"
        "Package natbib Warning: Citation `smith2024' on page 1 undefined on input line 40.\n"
        "[1]\n"
        "LaTeX Warning: Citation `jones2023' on page 2 undefined on input line 71.\n"
        "Package natbib Warning: Citation `bardeen1957' on page 2\n"
        "(natbib)                undefined on input line 78.\n"
        "LaTeX Warning: Hyper reference `fig:phase_diag' on page 2 undefined on input line 92.\n"
        "[2]\n"
        "Package natbib Warning: Citation `smith2024' on page 3 undefined on input line 115.\n"
        f"{wrapped_ref_line1}\n"
        "ndefined on input line 121.\n"
        "LaTeX Warning: Citation 'biblatex2025' on page 3 undefined on input line 130.\n"
        "[3]\n"
        "Package natbib Warning: There were undefined citations.\n"
        "LaTeX Warning: There were undefined references.\n"
        "Output written on main.pdf (3 pages, 150000 bytes).\n"
    )
    report = parse_latex_log(log_text)
    assert report.compiled_ok is True
    assert report.status == "warnings"
    assert report.undefined_refs == [
        "eq:hamiltonian",
        "fig:phase_diag",
        "sec:very_long_section_label_in_appendix_a",
    ]
    # `smith2024` appears on page 1 and page 3: deduplicated preserving order, both pages tracked
    assert report.undefined_citations == ["smith2024", "jones2023", "bardeen1957", "biblatex2025"]
    assert report.affected_pages == [1, 2, 3]
    assert report.suggested_render_pages == [1, 2, 3]
    # 8 individual warnings + 2 summary warnings = 10
    assert report.warning_count == 10


def test_multiply_defined_labels_single_and_wrapped() -> None:
    log_text = """\
[1]
[2]
(./main.aux
LaTeX Warning: Label `eq:main' multiply defined.
LaTeX Warning: Label `fig:spectrum_comparison' multiply
defined.
LaTeX Warning: Label `eq:main' multiply defined.
)
LaTeX Warning: There were multiply-defined labels.
Output written on main.pdf (2 pages, 92000 bytes).
"""
    report = parse_latex_log(log_text)
    assert report.compiled_ok is True
    assert report.status == "warnings"
    assert report.multiply_defined_labels == ["eq:main", "fig:spectrum_comparison"]
    assert report.undefined_refs == []
    assert report.undefined_citations == []
    assert report.warning_count == 4


def test_tex_errors_bang_latex_error_file_line_error_and_fatal() -> None:
    log_text = """\
[1]
! Undefined control sequence.
l.42 \\badhamiltonian
                    {x}
! LaTeX Error: Environment bogusenv undefined.

See the LaTeX manual or LaTeX Companion for explanation.
Type  H <return>  for immediate help.
 ...

l.58 \\begin{bogusenv}
./sections/methods.tex:84: Missing $ inserted.
l.84 x_1 + y_1
C:\\Users\\Alice Smith\\paper.tex:91: Extra }, or forgotten $.
l.91 \\frac{a}{b}}
! Emergency stop.
<*> main.tex
!  ==> Fatal error occurred, no output PDF file produced!
"""
    report = parse_latex_log(log_text, return_code=1)
    assert report.compiled_ok is False
    assert report.status == "failed"
    assert report.page_count is None
    assert report.affected_pages == [2]
    assert report.suggested_render_pages == [2]
    assert any("! Undefined control sequence." in e and "l.42 \\badhamiltonian" in e for e in report.errors)
    assert any(
        "! LaTeX Error: Environment bogusenv undefined." in e and "l.58 \\begin{bogusenv}" in e
        for e in report.errors
    )
    assert any(
        "./sections/methods.tex:84: Missing $ inserted." in e and "l.84 x_1 + y_1" in e
        for e in report.errors
    )
    assert any(
        "C:\\Users\\Alice Smith\\paper.tex:91: Extra }, or forgotten $." in e
        for e in report.errors
    )
    assert any("Emergency stop" in e for e in report.errors)
    assert any("Fatal error occurred" in e for e in report.errors)


def test_nonzero_return_code_marks_failed_even_without_log_errors() -> None:
    report = parse_latex_log(CLEAN_PRL_LOG, engine="latexmk", return_code=12)
    assert report.compiled_ok is False
    assert report.status == "failed"
    assert report.return_code == 12
    assert report.errors == []


def test_detect_latex_engine_priority_explicit_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Priority order: latexmk > pdflatex > xelatex > lualatex
    available = {"pdflatex", "lualatex"}
    monkeypatch.setattr(
        "asr.build_check.shutil.which",
        lambda cmd: f"/usr/bin/{cmd}" if cmd in available else None,
    )
    assert detect_latex_engine("auto") == "pdflatex"
    assert detect_latex_engine("lualatex") == "lualatex"
    assert detect_latex_engine("LuaLaTeX") == "lualatex"
    assert detect_latex_engine("xelatex") is None

    available.add("latexmk")
    assert detect_latex_engine("auto") == "latexmk"

    available.clear()
    assert detect_latex_engine("auto") is None

    with pytest.raises(ValueError, match="Unsupported LaTeX engine"):
        detect_latex_engine("not-a-tex-engine")


def test_check_latex_build_log_only_missing_and_latin1(tmp_path: Path) -> None:
    tex = tmp_path / "draft.tex"
    tex.write_text("\\documentclass{revtex4-2}\\begin{document}Hi\\end{document}\n", encoding="utf-8")

    # Missing .log -> graceful log_missing report
    missing = check_latex_build(tex, run_build=False, page_limit=4)
    assert missing.status == "log_missing"
    assert missing.compiled_ok is False
    assert missing.engine == "log_only"
    assert missing.log_path is None
    assert missing.return_code is None
    assert missing.page_limit == 4
    assert missing.tex_path == str(tex.resolve())

    # Latin-1 bytes in .log (e.g., author surname with é = 0xe9) must decode without raising
    latin1_log = (
        "This is pdfTeX\n"
        "Overfull \\hbox (6.5pt too wide) in paragraph at lines 12--14\n"
        "[]\\T1/cmr/m/n/10 Schr\xf6dinger and N\xe9el state|\n"
        "[1]\n"
        "Output written on draft.pdf (1 page, 24000 bytes).\n"
    ).encode("latin-1")
    log_file = tmp_path / "draft.log"
    log_file.write_bytes(latin1_log)

    rep = check_latex_build(tex, run_build=False, overfull_threshold_pt=5.0, page_limit=4)
    assert rep.status == "warnings"
    assert rep.compiled_ok is True
    assert rep.engine == "log_only"
    assert rep.return_code is None
    assert rep.log_path == str(log_file.resolve())
    assert rep.page_count == 1
    assert len(rep.overfull_hboxes) == 1
    assert "Schrödinger" in rep.overfull_hboxes[0].excerpt
    assert "Néel" in rep.overfull_hboxes[0].excerpt


def test_check_latex_build_run_build_engine_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tex = tmp_path / "paper.tex"
    tex.write_text("\\documentclass{article}\\begin{document}Hi\\end{document}\n", encoding="utf-8")
    monkeypatch.setattr("asr.build_check.shutil.which", lambda _cmd: None)

    rep = check_latex_build(tex, run_build=True, engine="auto", page_limit=4)
    assert rep.status == "engine_missing"
    assert rep.engine == "unavailable"
    assert rep.compiled_ok is False
    assert rep.return_code is None
    assert rep.page_limit == 4


def test_check_latex_build_run_build_mocked_latexmk_and_pdflatex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tex = tmp_path / "prl_letter.tex"
    tex.write_text("\\documentclass{revtex4-2}\\begin{document}Hi\\end{document}\n", encoding="utf-8")
    log_file = tmp_path / "prl_letter.log"

    recorded_calls: list[dict[str, Any]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_calls.append({"cmd": cmd, "cwd": kwargs.get("cwd"), "timeout": kwargs.get("timeout")})
        log_file.write_text(CLEAN_PRL_LOG, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="Latexmk: All targets up-to-date\n", stderr="")

    monkeypatch.setattr("asr.build_check.platform.system", lambda: "Linux")
    monkeypatch.setattr(
        "asr.build_check.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in ("latexmk", "pdflatex", "xelatex") else None,
    )
    monkeypatch.setattr("asr.build_check.subprocess.run", _fake_run)

    rep_mk = check_latex_build(tex, run_build=True, engine="auto", page_limit=4, timeout_seconds=90)
    assert rep_mk.status == "ok"
    assert rep_mk.compiled_ok is True
    assert rep_mk.engine == "latexmk"
    assert rep_mk.return_code == 0
    assert rep_mk.page_count == 4
    assert recorded_calls[-1]["cmd"] == [
        "latexmk",
        "-pdf",
        "-interaction=nonstopmode",
        "-file-line-error",
        "prl_letter.tex",
    ]
    assert recorded_calls[-1]["cwd"] == str(tmp_path.resolve())
    assert recorded_calls[-1]["timeout"] == 90

    rep_pdf = check_latex_build(tex, run_build=True, engine="pdflatex", page_limit=4)
    assert rep_pdf.status == "ok"
    assert rep_pdf.engine == "pdflatex"
    assert recorded_calls[-1]["cmd"] == [
        "pdflatex",
        "-interaction=nonstopmode",
        "-file-line-error",
        "prl_letter.tex",
    ]

    # Verify Windows .bat/.cmd wrapper resolves executable path cleanly
    monkeypatch.setattr("asr.build_check.platform.system", lambda: "Windows")
    monkeypatch.setattr(
        "asr.build_check.shutil.which",
        lambda name: r"C:\texlive\bin\windows\latexmk.bat" if name == "latexmk" else None,
    )
    rep_win = check_latex_build(tex, run_build=True, engine="latexmk", page_limit=4)
    assert rep_win.engine == "latexmk"
    assert recorded_calls[-1]["cmd"][0] == r"C:\texlive\bin\windows\latexmk.bat"


def test_check_latex_build_timeout_and_no_log_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tex = tmp_path / "hang.tex"
    tex.write_text("\\documentclass{article}\\begin{document}\\loop\\repeat\\end{document}\n", encoding="utf-8")
    monkeypatch.setattr("asr.build_check.platform.system", lambda: "Linux")
    monkeypatch.setattr("asr.build_check.shutil.which", lambda name: "/usr/bin/pdflatex" if name == "pdflatex" else None)

    def _raise_timeout(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)

    monkeypatch.setattr("asr.build_check.subprocess.run", _raise_timeout)
    rep_timeout = check_latex_build(tex, run_build=True, engine="pdflatex", timeout_seconds=5)
    assert rep_timeout.status == "failed"
    assert rep_timeout.compiled_ok is False
    assert rep_timeout.engine == "pdflatex"
    assert rep_timeout.return_code is None
    assert any("timed out" in e.lower() for e in rep_timeout.errors)

    # Timeout when a partial .log already exists still parses partial diagnostics + appends timeout
    (tmp_path / "hang.log").write_text(
        "LaTeX Warning: Reference `eq:partial' on page 1 undefined on input line 10.\n",
        encoding="utf-8",
    )
    rep_partial = check_latex_build(tex, run_build=True, engine="pdflatex", timeout_seconds=5)
    assert rep_partial.status == "failed"
    assert rep_partial.compiled_ok is False
    assert rep_partial.undefined_refs == ["eq:partial"]
    assert any("timed out" in e.lower() for e in rep_partial.errors)

    # Non-zero exit with no .log falls back to parsing stdout/stderr
    (tmp_path / "hang.log").unlink()

    def _fail_no_log(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="! I can't find file `hang.tex'.\n",
            stderr="",
        )

    monkeypatch.setattr("asr.build_check.subprocess.run", _fail_no_log)
    rep_nolog = check_latex_build(tex, run_build=True, engine="pdflatex")
    assert rep_nolog.status == "failed"
    assert rep_nolog.compiled_ok is False
    assert rep_nolog.return_code == 1
    assert rep_nolog.log_path is None
    assert any("I can't find file" in e for e in rep_nolog.errors)


def test_consecutive_shipouts_roman_frontmatter_and_page_clamping() -> None:
    log_text = """\
Package natbib Warning: Citation `front2020' on page ii undefined on input line 9.
[1][2]
Overfull \\hbox (8.2pt too wide) in paragraph at lines 70--75
[]\\OT1/cmr/m/n/10 Overflow on page three|
[3]
Overfull \\hbox (6.1pt too wide) detected at line 120
[]\\OT1/cmr/m/n/10 Trailing output box clamped to page 3|
Output written on main.pdf (3 pages, 110000 bytes).
"""
    report = parse_latex_log(log_text)
    assert report.compiled_ok is True
    assert report.status == "warnings"
    assert report.undefined_citations == ["front2020"]
    assert len(report.overfull_hboxes) == 2
    assert report.overfull_hboxes[0].page == 3
    assert report.overfull_hboxes[1].page == 3
    assert report.affected_pages == [3]


def test_standalone_fatal_error_without_bang_and_oserror_and_missing_log_after_zero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rep_fatal = parse_latex_log(
        "[1]\n==> Fatal error occurred, no output PDF file produced!\nNo pages of output.\n",
        page_limit=4,
    )
    assert rep_fatal.compiled_ok is False
    assert rep_fatal.status == "failed"
    assert rep_fatal.page_count is None
    assert rep_fatal.page_limit_exceeded is False
    assert any("Fatal error occurred" in e for e in rep_fatal.errors)

    tex = tmp_path / "doc.tex"
    tex.write_text("\\documentclass{article}\\begin{document}Hi\\end{document}\n", encoding="utf-8")
    monkeypatch.setattr("asr.build_check.platform.system", lambda: "Linux")
    monkeypatch.setattr(
        "asr.build_check.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in ("xelatex", "lualatex") else None,
    )

    def _raise_oserror(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise OSError("permission denied")

    monkeypatch.setattr("asr.build_check.subprocess.run", _raise_oserror)
    rep_os = check_latex_build(tex, run_build=True, engine="xelatex")
    assert rep_os.status == "failed"
    assert rep_os.compiled_ok is False
    assert rep_os.engine == "xelatex"
    assert any("permission denied" in e for e in rep_os.errors)

    def _zero_no_log(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("asr.build_check.subprocess.run", _zero_no_log)
    rep_missing = check_latex_build(tex, run_build=True, engine="lualatex")
    assert rep_missing.status == "log_missing"
    assert rep_missing.compiled_ok is False
    assert rep_missing.engine == "lualatex"
    assert rep_missing.return_code == 0


def test_extref_balanced_aux_macro_def_skip_and_dual_base_input_ok(tmp_path: Path) -> None:
    (tmp_path / "macros.tex").write_text(
        r"""
\makeatletter
\newcommand{\declareexternalref}[2]{%
  \@ifundefined{extref@val@#1}{\@namedef{extref@val@#1}{#2}}{}%
}
\newcommand{\extref}[1]{%
  \@ifundefined{r@#1}{\csname extref@val@#1\endcsname}{\ref*{#1}}%
}
\newcommand{\wrapext}[1]{\extref{#1}}
\makeatother
% \declareexternalref{fig:commented_out}{99}
% \extref{ghost_in_comment}
\declareexternalref{thm:main}{1}
\declareexternalref{fig:fig1}{1}
\declareexternalref{sm:setup}{S1}
""",
        encoding="utf-8",
    )
    sec_dir = tmp_path / "sections"
    sec_dir.mkdir()
    # Dual-base: sec1 is loaded from root without .tex, and sec1 loads helper relative to sections/
    # and macros relative to root, plus a benign cycle back to sec1.
    (sec_dir / "sec1.tex").write_text(
        "\\input{macros}\n\\input{sub_helper}\n"
        "See Thm.~\\extref{thm:main} and SM Sec.~\\extref{sm:setup}.\n",
        encoding="utf-8",
    )
    (sec_dir / "sub_helper.tex").write_text(
        "\\input{sections/sec1.tex}\n"
        "Also Fig.~\\extref{fig:fig1} (100\\% valid).\n",
        encoding="utf-8",
    )
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        "\\documentclass{revtex4-2}\n\\input{macros.tex}\n\\begin{document}\n"
        "\\input{sections/sec1}\n\\end{document}\n",
        encoding="utf-8",
    )
    (tmp_path / "main.log").write_text(CLEAN_PRL_LOG, encoding="utf-8")

    # Nested braces inside the 3rd caption group (`\ref {thm:main}`, `\extref {sm:setup}`)
    (tmp_path / "main.aux").write_text(
        r"\newlabel{thm:main}{{1}{3}{Main Theorem}{theorem.1}{}}" "\n"
        r"\newlabel{fig:fig1}{{1}{2}{Diagram (Theorem~\ref {thm:main}, SM Sec.~\extref {sm:setup})}{figure.1}{}}" "\n",
        encoding="utf-8",
    )
    (tmp_path / "supplement.tex").write_text(
        "\\documentclass{revtex4-2}\n\\begin{document}\nSM\\end{document}\n",
        encoding="utf-8",
    )
    (tmp_path / "supplement.aux").write_text(
        r"\newlabel{sm:setup}{{S1}{1}{Setup}{section*.1}{}}" "\n",
        encoding="utf-8",
    )

    report = check_latex_build(main_tex, run_build=False, page_limit=4)
    assert report.status == "ok"
    assert report.external_ref_issues == []
    assert report.stale_submission_bundles == []
    payload = report.to_dict()
    assert payload["external_ref_issues"] == []
    assert payload["stale_submission_bundles"] == []


def test_extref_orphan_mismatch_and_undeclared_escalate_to_warnings(tmp_path: Path) -> None:
    (tmp_path / "macros.tex").write_text(
        r"""
\declareexternalref{fig:flowchart}{1}
\declareexternalref{fig:mod8}{99}
\declareexternalref{sm:setup}{S1}
""",
        encoding="utf-8",
    )
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        "\\documentclass{revtex4-2}\n\\input{macros.tex}\n\\begin{document}\n"
        "Use \\extref{fig:flowchart} and \\extref{sec:never_declared}.\n\\end{document}\n",
        encoding="utf-8",
    )
    (tmp_path / "main.log").write_text(CLEAN_PRL_LOG, encoding="utf-8")
    (tmp_path / "main.aux").write_text(
        r"\newlabel{fig:mod8}{{2}{4}{Composite \textbf{clusters} (\ref {thm:main})}{figure.2}{}}" "\n",
        encoding="utf-8",
    )
    (tmp_path / "supplement.tex").write_text(
        "\\documentclass{revtex4-2}\n\\begin{document}SM\\end{document}\n",
        encoding="utf-8",
    )
    (tmp_path / "supplement.aux").write_text(
        r"\newlabel{sm:setup}{{S1}{1}{Setup}{section*.1}{}}" "\n",
        encoding="utf-8",
    )

    report = check_latex_build(main_tex, run_build=False, page_limit=4)
    assert report.status == "warnings"
    kinds = {issue["kind"]: issue for issue in report.external_ref_issues}
    assert "orphan_external_ref" in kinds
    assert kinds["orphan_external_ref"]["label"] == "fig:flowchart"
    assert kinds["orphan_external_ref"]["declared_value"] == "1"

    assert "external_ref_value_mismatch" in kinds
    assert kinds["external_ref_value_mismatch"]["label"] == "fig:mod8"
    assert kinds["external_ref_value_mismatch"]["declared_value"] == "99"
    assert kinds["external_ref_value_mismatch"]["aux_value"] == "2"

    assert "undeclared_extref" in kinds
    assert kinds["undeclared_extref"]["label"] == "sec:never_declared"


def test_partner_aux_missing_guardrail_avoids_false_orphans(tmp_path: Path) -> None:
    (tmp_path / "macros.tex").write_text(
        "\\declareexternalref{thm:main}{1}\n"
        "\\declareexternalref{sm:setup}{S1}\n"
        "\\declareexternalref{sm:defect}{S4}\n",
        encoding="utf-8",
    )
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        "\\documentclass{revtex4-2}\n\\input{macros.tex}\n\\begin{document}\n"
        "See \\extref{sm:setup} and \\extref{sm:defect}.\n\\end{document}\n",
        encoding="utf-8",
    )
    (tmp_path / "main.log").write_text(CLEAN_PRL_LOG, encoding="utf-8")
    (tmp_path / "main.aux").write_text(
        r"\newlabel{thm:main}{{1}{3}{Main Theorem}{theorem.1}{}}" "\n",
        encoding="utf-8",
    )
    # Partner supplement.tex exists, but supplement.aux has not been compiled yet
    (tmp_path / "supplement.tex").write_text(
        "\\documentclass{revtex4-2}\n\\begin{document}\n"
        "\\section{Setup}\\label{sm:setup}\n\\section{Defect}\\label{sm:defect}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    report = check_latex_build(main_tex, run_build=False, page_limit=4)
    assert report.status == "warnings"
    assert all(issue["kind"] != "orphan_external_ref" for issue in report.external_ref_issues)
    partner_issues = [i for i in report.external_ref_issues if i["kind"] == "partner_aux_missing"]
    assert len(partner_issues) == 1
    assert partner_issues[0]["partner_tex"] == "supplement.tex"
    assert partner_issues[0]["labels"] == ["sm:setup", "sm:defect"]


def test_stale_submission_bundles_detected_with_utime(tmp_path: Path) -> None:
    sec_dir = tmp_path / "sections"
    fig_dir = tmp_path / "figures"
    sub_dir = tmp_path / "submission"
    sub_fig_dir = sub_dir / "figures"
    sec_dir.mkdir()
    fig_dir.mkdir()
    sub_dir.mkdir()
    sub_fig_dir.mkdir()

    macros_tex = tmp_path / "macros.tex"
    macros_tex.write_text("% macros\n", encoding="utf-8")
    sec1_tex = sec_dir / "sec1.tex"
    sec1_tex.write_text("\\includegraphics{figures/fig1.pdf}\n", encoding="utf-8")
    supp1_tex = sec_dir / "supp1.tex"
    supp1_tex.write_text("SM body\n", encoding="utf-8")

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        "\\documentclass{revtex4-2}\n\\input{macros.tex}\n\\begin{document}\n"
        "\\input{sections/sec1.tex}\n\\end{document}\n",
        encoding="utf-8",
    )
    supp_tex = tmp_path / "supplement.tex"
    supp_tex.write_text(
        "\\documentclass{revtex4-2}\n\\input{macros.tex}\n\\begin{document}\n"
        "\\input{sections/supp1.tex}\n\\end{document}\n",
        encoding="utf-8",
    )
    (tmp_path / "main.log").write_text(CLEAN_PRL_LOG, encoding="utf-8")

    src_fig1 = fig_dir / "fig1.pdf"
    src_fig1.write_bytes(b"%PDF-1.4\n")
    src_fig2 = fig_dir / "fig2.pdf"
    src_fig2.write_bytes(b"%PDF-1.4\n")

    sub_main = sub_dir / "main_arxiv.tex"
    sub_main.write_text("% bundled main\n", encoding="utf-8")
    sub_supp = sub_dir / "supplement_arxiv.tex"
    sub_supp.write_text("% bundled supp\n", encoding="utf-8")
    sub_fig1 = sub_fig_dir / "fig1.pdf"
    sub_fig1.write_bytes(b"%PDF-1.4\n")
    sub_fig2 = sub_fig_dir / "fig2.pdf"
    sub_fig2.write_bytes(b"%PDF-1.4\n")

    # Baseline all at t=1000 -> fresh
    t0 = 1_700_000_000.0
    for path in (
        macros_tex,
        sec1_tex,
        supp1_tex,
        main_tex,
        supp_tex,
        src_fig1,
        src_fig2,
        sub_main,
        sub_supp,
        sub_fig1,
        sub_fig2,
    ):
        os.utime(path, (t0, t0))

    fresh_report = check_latex_build(main_tex, run_build=False, page_limit=4)
    assert fresh_report.status == "ok"
    assert fresh_report.stale_submission_bundles == []

    # Make figures/fig1.pdf (+120s), sections/supp1.tex (+60s), and figures/fig2.pdf (+90s) newer
    os.utime(src_fig1, (t0 + 120.0, t0 + 120.0))
    os.utime(supp1_tex, (t0 + 60.0, t0 + 60.0))
    os.utime(src_fig2, (t0 + 90.0, t0 + 90.0))

    stale_report = check_latex_build(main_tex, run_build=False, page_limit=4)
    assert stale_report.status == "warnings"
    by_bundle = {item["bundle_file"]: item for item in stale_report.stale_submission_bundles}

    assert by_bundle["submission/main_arxiv.tex"]["newer_source"] == "figures/fig1.pdf"
    assert by_bundle["submission/main_arxiv.tex"]["lag_seconds"] == pytest.approx(120.0, abs=0.1)

    assert by_bundle["submission/supplement_arxiv.tex"]["newer_source"] == "sections/supp1.tex"
    assert by_bundle["submission/supplement_arxiv.tex"]["lag_seconds"] == pytest.approx(60.0, abs=0.1)

    assert by_bundle["submission/figures/fig1.pdf"]["newer_source"] == "figures/fig1.pdf"
    assert by_bundle["submission/figures/fig2.pdf"]["newer_source"] == "figures/fig2.pdf"
    assert by_bundle["submission/figures/fig2.pdf"]["lag_seconds"] == pytest.approx(90.0, abs=0.1)


def test_inspect_combined_pdf_navigation_good_vs_stripped_directory_missing_corrupt_and_out_of_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitz = pytest.importorskip("pymupdf")

    # 1. Synthetic PDF WITH multi-level bookmarks + LINK_GOTO + LINK_URI
    good_pdf = tmp_path / "good_combined.pdf"
    src = fitz.open()
    p1 = src.new_page()
    p1.insert_text((72, 72), "Main Text")
    p2 = src.new_page()
    p2.insert_text((72, 72), "Supplemental Material")
    src[0].insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(72, 90, 160, 110), "page": 1})
    src[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 120, 200, 140), "uri": "https://example.org"})
    src.set_toc([[1, "Main", 1], [2, "Section I", 1], [1, "Supplement", 2]])
    src.save(str(good_pdf))

    nav_good = inspect_combined_pdf_navigation(good_pdf)
    assert nav_good["exists"] is True
    assert nav_good["page_count"] == 2
    assert nav_good["bookmark_count"] == 3
    assert nav_good["toc_max_depth"] == 2
    assert nav_good["invalid_toc_entries"] == 0
    assert nav_good["valid_goto_links"] == 1
    assert nav_good["uri_links"] == 1
    assert nav_good["out_of_range_links"] == {"count": 0, "samples": []}
    assert any("intact" in obs.lower() for obs in nav_good["observations"])

    # 2. Synthetic stripped PDF produced via naive PyMuPDF `insert_pdf()` concatenation
    stripped_pdf = tmp_path / "stripped_combined.pdf"
    dst = fitz.open()
    dst.insert_pdf(src)
    dst.save(str(stripped_pdf))
    dst.close()
    src.close()

    nav_stripped = inspect_combined_pdf_navigation(stripped_pdf)
    assert nav_stripped["exists"] is True
    assert nav_stripped["page_count"] == 2
    assert nav_stripped["bookmark_count"] == 0
    assert nav_stripped["toc_max_depth"] == 0
    assert any("0 bookmarks" in obs for obs in nav_stripped["observations"])

    # 3. Directory path (`is_file()` false -> exists: False), missing file, corrupt bytes
    dir_path = tmp_path / "pdf_dir"
    dir_path.mkdir()
    nav_dir = inspect_combined_pdf_navigation(dir_path)
    assert nav_dir["exists"] is False
    assert nav_dir["page_count"] == 0
    assert any("not found" in obs.lower() for obs in nav_dir["observations"])

    nav_missing = inspect_combined_pdf_navigation(tmp_path / "absent.pdf")
    assert nav_missing["exists"] is False
    assert nav_missing["page_count"] == 0

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    nav_corrupt = inspect_combined_pdf_navigation(corrupt_pdf)
    assert nav_corrupt["exists"] is True
    assert nav_corrupt["page_count"] == 0
    assert any("failed" in obs.lower() for obs in nav_corrupt["observations"])

    # 4. Out-of-range LINK_GOTO links & invalid TOC entries (guarding bool/None/OOB values)
    dummy_pdf = tmp_path / "oob.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n")

    class _FakePage:
        def __init__(self, links: list[dict[str, Any]]) -> None:
            self._links = links

        def get_links(self) -> list[dict[str, Any]]:
            return self._links

    class _FakeDoc:
        def __len__(self) -> int:
            return 2

        def get_toc(self, simple: bool = True) -> list[Any]:
            assert simple is True
            return [
                [1, "Valid", 1],
                [2, "Out of range", 99],
                [True, "Bool page", True],  # bool is subclass of int -> must be rejected
                ["bad"],
            ]

        def __getitem__(self, idx: int) -> _FakePage:
            if idx == 0:
                return _FakePage(
                    [
                        {"kind": 1, "page": 1},        # valid (0-indexed page 1)
                        {"kind": 1, "page": 5},        # out-of-range -> target_page 6
                        {"kind": 1, "page": None},     # missing target page
                        {"kind": 1, "page": True},     # bool target page -> rejected
                        {"kind": 4, "name": "NextPage"},
                        {"kind": 2, "uri": "https://example.org"},
                    ]
                )
            return _FakePage([])

        def close(self) -> None:
            pass

    class _FakePyMuPDF:
        LINK_GOTO = 1
        LINK_URI = 2
        LINK_NAMED = 4

        @staticmethod
        def open(_path: str) -> _FakeDoc:
            return _FakeDoc()

    monkeypatch.setattr("asr.build_check._import_pymupdf", lambda: _FakePyMuPDF())
    nav_oob = inspect_combined_pdf_navigation(dummy_pdf)
    assert nav_oob["page_count"] == 2
    assert nav_oob["bookmark_count"] == 4
    assert nav_oob["toc_max_depth"] == 2
    assert nav_oob["invalid_toc_entries"] == 3
    assert nav_oob["valid_goto_links"] == 1
    assert nav_oob["named_links"] == 1
    assert nav_oob["uri_links"] == 1
    assert nav_oob["out_of_range_links"]["count"] == 3
    assert [s["target_page"] for s in nav_oob["out_of_range_links"]["samples"]] == [6, None, None]


def test_check_latex_build_visibility_lens_never_downgrades_ok_status(tmp_path: Path) -> None:
    fitz = pytest.importorskip("pymupdf")

    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl]{revtex4-2}
\begin{document}
\section{Introduction}
Draft by [Authors] with TODO item and [Grant] placeholder.
% Commented out TODO should be ignored
\end{document}
""",
        encoding="utf-8",
    )
    (tmp_path / "supplement.tex").write_text(
        r"""
\documentclass[aps,prl]{revtex4-2}
\begin{document}
\section{Details}
See Data Availability in the main text.
\end{document}
""",
        encoding="utf-8",
    )
    (tmp_path / "main.log").write_text(CLEAN_PRL_LOG, encoding="utf-8")

    # 0-bookmark, 0-LINK_GOTO combined PDF
    stripped_pdf = tmp_path / "combined_no_toc.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Page 1")
    doc.save(str(stripped_pdf))
    doc.close()

    report = check_latex_build(
        main_tex,
        run_build=False,
        page_limit=4,
        combined_pdf=stripped_pdf,
    )
    assert report.compiled_ok is True
    assert report.status == "ok"
    assert report.hygiene_observations is not None
    assert report.hygiene_observations["total_draft_placeholders"] == 3
    assert report.hygiene_observations["dangling_cross_doc_refs"] == 1
    assert report.combined_pdf_navigation is not None
    assert report.combined_pdf_navigation["bookmark_count"] == 0
    assert report.combined_pdf_navigation["valid_goto_links"] == 0
