"""Cross-platform PDF page rendering, Layer V2 visual review, and PDF text sync helpers.

Zero required external CLI dependencies: auto-detects the first available rendering backend:
1. `pdftoppm` (Poppler — Linux `apt install poppler-utils`, macOS `brew install poppler`, Windows `winget install oschwartz10612.Poppler`)
2. `mutool` (MuPDF CLI)
3. `pypdfium2` (Python wheel, `pip install pypdfium2`)
4. `fitz` / `pymupdf` (PyMuPDF Python wheel, `pip install pymupdf`)

PyMuPDF (`pymupdf`, with `fitz` fallback) is imported lazily inside functions and all PDF
open calls are wrapped cleanly so missing, corrupt, or dummy stub PDFs never crash.
"""

from __future__ import annotations

import importlib
import importlib.util
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from asr.mentor_lint import COMMON_PHYSICS_ACRONYMS

# ---------------------------------------------------------------------------
# Shared LaTeX Greek Macro <-> Unicode Glyph Table (used by Layer C & Anchor Audit)
# ---------------------------------------------------------------------------

LATEX_GREEK_TO_UNICODE: dict[str, str] = {
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\varepsilon": "ε",
    r"\zeta": "ζ",
    r"\eta": "η",
    r"\theta": "θ",
    r"\vartheta": "θ",
    r"\iota": "ι",
    r"\kappa": "κ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\xi": "ξ",
    r"\pi": "π",
    r"\varpi": "π",
    r"\rho": "ρ",
    r"\varrho": "ρ",
    r"\sigma": "σ",
    r"\varsigma": "ς",
    r"\tau": "τ",
    r"\upsilon": "υ",
    r"\phi": "φ",
    r"\varphi": "φ",
    r"\chi": "χ",
    r"\psi": "ψ",
    r"\omega": "ω",
    r"\Gamma": "Γ",
    r"\Delta": "Δ",
    r"\Theta": "Θ",
    r"\Lambda": "Λ",
    r"\Xi": "Ξ",
    r"\Pi": "Π",
    r"\Sigma": "Σ",
    r"\Upsilon": "Υ",
    r"\Phi": "Φ",
    r"\Psi": "Ψ",
    r"\Omega": "Ω",
}

UNICODE_TO_LATEX_GREEK_ALL: dict[str, tuple[str, ...]] = {
    "α": (r"\alpha",),
    "β": (r"\beta",),
    "γ": (r"\gamma",),
    "δ": (r"\delta",),
    "ε": (r"\epsilon", r"\varepsilon"),
    "ζ": (r"\zeta",),
    "η": (r"\eta",),
    "θ": (r"\theta", r"\vartheta"),
    "ι": (r"\iota",),
    "κ": (r"\kappa",),
    "λ": (r"\lambda",),
    "μ": (r"\mu",),
    "ν": (r"\nu",),
    "ξ": (r"\xi",),
    "π": (r"\pi", r"\varpi"),
    "ρ": (r"\rho", r"\varrho"),
    "σ": (r"\sigma",),
    "ς": (r"\varsigma",),
    "τ": (r"\tau",),
    "υ": (r"\upsilon",),
    "φ": (r"\varphi", r"\phi"),
    "χ": (r"\chi",),
    "ψ": (r"\psi",),
    "ω": (r"\omega",),
    "Γ": (r"\Gamma",),
    "Δ": (r"\Delta",),
    "Θ": (r"\Theta",),
    "Λ": (r"\Lambda",),
    "Ξ": (r"\Xi",),
    "Π": (r"\Pi",),
    "Σ": (r"\Sigma",),
    "Υ": (r"\Upsilon",),
    "Φ": (r"\Phi",),
    "Ψ": (r"\Psi",),
    "Ω": (r"\Omega",),
}

UNICODE_TO_LATEX_GREEK: dict[str, str] = {
    glyph: macros[0] for glyph, macros in UNICODE_TO_LATEX_GREEK_ALL.items()
}

_GREEK_MACRO_RE = re.compile(
    "(" + "|".join(re.escape(k) for k in sorted(LATEX_GREEK_TO_UNICODE, key=len, reverse=True)) + r")(?![A-Za-z])"
)
_GREEK_UNICODE_RE = re.compile(
    "(" + "|".join(re.escape(k) for k in UNICODE_TO_LATEX_GREEK_ALL) + ")"
)


def expand_symbol_aliases(symbol: str) -> set[str]:
    """Return equivalent LaTeX macro and Unicode glyph variants for a physics symbol.

    Example:
        `expand_symbol_aliases(r"\\Lambda")` -> `{"\\Lambda", "Λ"}`
        `expand_symbol_aliases("φ")` -> `{"φ", "\\varphi", "\\phi"}`
    """
    raw = symbol.strip()
    if not raw:
        return set()
    aliases: set[str] = {raw}
    stripped = raw.strip("$").strip()
    if stripped:
        aliases.add(stripped)

    # 1. Replace LaTeX Greek macros -> Unicode glyphs
    to_uni = _GREEK_MACRO_RE.sub(lambda m: LATEX_GREEK_TO_UNICODE[m.group(1)], stripped)
    if to_uni:
        aliases.add(to_uni)
        if "_" in to_uni:
            aliases.add(re.sub(r"_\{?([^}\s]+)\}?", r"\1", to_uni))

    # 2. Expand variant LaTeX macros sharing the same Unicode glyph & Unicode -> LaTeX
    for base in list(aliases):
        if _GREEK_UNICODE_RE.search(base):
            for glyph, macros in UNICODE_TO_LATEX_GREEK_ALL.items():
                if glyph in base:
                    for macro in macros:
                        aliases.add(base.replace(glyph, macro))
        for m in _GREEK_MACRO_RE.finditer(base):
            glyph = LATEX_GREEK_TO_UNICODE[m.group(1)]
            for variant in UNICODE_TO_LATEX_GREEK_ALL.get(glyph, ()):
                aliases.add(base.replace(m.group(1), variant))

    return {a for a in aliases if a}


# ---------------------------------------------------------------------------
# Layer V1 + Layer V2 Multimodal Visual Review Protocol
# ---------------------------------------------------------------------------

LAYER_V2_CHECKLIST: list[dict[str, str]] = [
    {
        "id": "VISUAL_HIERARCHY",
        "title": "Visual Hierarchy",
        "check": (
            "Confirm the manuscript's top-3 core concepts, mechanisms, or key quantities occupy the "
            "primary visual hierarchy (main panels, primary boxes, focal curves) rather than peripheral "
            "arrow annotations or small footnotes."
        ),
    },
    {
        "id": "SELF_EVIDENCE_AND_LEGEND_TAX",
        "title": "Self-Evidence & Legend Tax",
        "check": (
            "Observe whether schematics have standalone readability without long captions or "
            "decoding an auxiliary key box—flagging unanchored orphan labels whose meaning cannot "
            "be inferred from the figure, visual legend jargon (e.g., 'ringed bead', 'dashed "
            "even-d', 'open symbols', 'hollow', 'solid arcs', 'dashed arcs') leaking into captions "
            "or body prose, premise misalignment (never print a truncated partial subset of "
            "theorem premises in a figure label; if full conditions do not fit, use an honest "
            "general label), specific-model symbols displayed in general schematics as if generic "
            "(if depicting a concrete worked example, label it explicitly as an example), and "
            "whether complex schematics provide a clear visual reading entry point."
        ),
    },
    {
        "id": "MINIMAL_DATA_FOCUS",
        "title": "Minimal Data Focus",
        "check": (
            "Confirm numerical plots do not crowd primary curves with near-zero flat baseline lines "
            "or redundant scatter sub-series that could be stated in a single sentence."
        ),
    },
    {
        "id": "CROSS_PANEL_ENCODING_CONSISTENCY",
        "title": "Cross-Panel Encoding Consistency",
        "check": (
            "Observe whether open vs. filled markers, dashed vs. solid lines, legend encodings, "
            "and schematic/flowchart row-order and semantic color-encoding rules maintain identical "
            "semantics across all subpanels and diagram branches of the figure and manuscript, "
            "whether visual encoding and layout accurately match physical and logical roles (with "
            "clear visual separation between adjacent subpanels and legible visual hierarchy), "
            "whether stepwise derivation or proof-by-contradiction diagrams maintain "
            "intermediate-vs-final encoding separation (unresolved intermediate branches do not "
            "borrow the visual encoding reserved for final outcome states; settle outcome "
            "categories at terminal endpoints to prevent premature conclusion leakage), and "
            "whether multi-step diagrams tracking a worked example maintain cross-step example "
            "continuity without silently swapping the example object mid-way."
        ),
    },
    {
        "id": "FLOWCHART_GRAMMAR_AND_CLUTTER",
        "title": "Flowchart Grammar & Clutter",
        "check": (
            "Observe whether decision nodes use standard diamond shapes rather than plain rectangles "
            "or heavy double black borders, whether Yes/No decision branches lead to logical "
            "consequences or operational next steps—never hanging illustrative examples directly at "
            "decision endpoints (put examples in separate labeled sideboxes/callouts)—whether "
            "stepwise nodes/panels use action-oriented step labels describing concrete actions "
            "rather than vague abstract terms (with any Step 1/2/3 framing matching explicit "
            "input-operation-output in text) and maintain a single numbering hierarchy rather than "
            "stacking redundant numbering schemes (e.g., (a)(b)(c) + multiple Step counters + "
            "First/Second), confirm 100% theorem-label coverage across all diagram branches (no "
            "branch silently omitting its theorem reference), and spot figure clutter such as "
            "embedded author-year citations or ambiguous 'SM Sx' tags."
        ),
    },
    {
        "id": "SLOT_VALUE_AND_INLINE_FIT",
        "title": "Slot Value & Inline Fit",
        "check": (
            "Observe whether each figure serves a single clear purpose (avoiding large overlapping "
            "redundancy across figures), whether two-column figure slots depict core mechanisms or "
            "primary data rather than formula-level table/ladder repetition, and whether compact "
            "examples fit unnumbered single-column inline diagrams."
        ),
    },
    {
        "id": "AXIS_AND_CALLOUT_ALIGNMENT",
        "title": "Axis & Callout Alignment",
        "check": (
            "Observe whether top phase-bar x-axes align pixel-for-pixel with the main panel, "
            "single-point callouts anchor cleanly to true plotted coordinates, and floating scatter "
            "banners are properly calibrated."
        ),
    },
    {
        "id": "FIRST_PAGE_ANCHOR_CHECK",
        "title": "First-Page Anchor Check",
        "check": (
            "Observe whether a key definition or overview inline figure slipped off page 1 onto "
            "page 2 by a few lines, and whether Abstract and Fig. 1 maintain visual-abstraction "
            "alignment so a reader skimming Abstract + Fig. 1 gets a coherent first-pass loop."
        ),
    },
]

VISUAL_REVIEW_PROTOCOL: str = (
    "Layer V1 (Typesetting & Readability): Audit equation margin overflows, clipped tables/floats, "
    "illegible small font sizes, overlapping text/legends, broken aspect ratios, and awkward page breaks. "
    "Layer V2 (Visual Information Architecture — diagnostic observations only): (1) VISUAL_HIERARCHY — "
    "top-3 core concepts/quantities occupy primary visual focus (not footnotes/arrow tags); "
    "(2) SELF_EVIDENCE_AND_LEGEND_TAX — schematics have standalone readability without long "
    "captions or auxiliary key decoding (no unanchored orphan labels whose meaning cannot be "
    "inferred from the figure), captions/prose avoid visual legend jargon, figure labels "
    "maintain premise alignment (never print a truncated partial subset of theorem premises; if "
    "full conditions do not fit, use an honest general label), general schematics do not display "
    "specific-model symbols as if generic (if depicting a concrete worked example, label it "
    "explicitly as an example), and complex schematics provide a clear visual reading entry point; "
    "(3) MINIMAL_DATA_FOCUS — numeric plots avoid crowding focal curves with near-zero flat "
    "baselines or redundant scatter; (4) CROSS_PANEL_ENCODING_CONSISTENCY — open/filled markers, "
    "dashed/solid styles, and schematic/flowchart row-order and semantic color-encoding rules keep "
    "identical semantics across all subpanels and branches, while visual encoding and layout "
    "accurately match physical/logical roles (clear visual separation between adjacent subpanels "
    "and legible visual hierarchy), stepwise derivation or proof-by-contradiction diagrams maintain "
    "intermediate-vs-final encoding separation (unresolved intermediate branches do not borrow the "
    "visual encoding reserved for final outcome states; settle outcome categories at terminal "
    "endpoints to prevent premature conclusion leakage), and multi-step diagrams tracking a worked "
    "example maintain cross-step example continuity without silently swapping the example object "
    "mid-way; "
    "(5) FLOWCHART_GRAMMAR_AND_CLUTTER — decision nodes use standard diamonds (not plain rectangles or "
    "heavy double borders), Yes/No decision branches lead to logical consequences or operational "
    "next steps rather than hanging illustrative examples directly at decision endpoints (put "
    "examples in separate labeled sideboxes/callouts), stepwise nodes/panels use action-oriented "
    "step labels naming concrete actions rather than vague abstract terms (with any Step 1/2/3 "
    "framing matching explicit input-operation-output in text) under a single numbering hierarchy "
    "without stacking redundant numbering schemes (e.g., (a)(b)(c) + multiple Step counters + "
    "First/Second), all diagram branches maintain 100% theorem-label coverage (no branch silently "
    "omitting its theorem reference), and figures avoid embedded author-year citations or 'SM Sx' "
    "clutter; "
    "(6) SLOT_VALUE_AND_INLINE_FIT — each figure serves a single clear purpose (avoiding large "
    "overlapping redundancy across figures), two-column slots carry core mechanisms/primary data "
    "rather than formula-level repetition, and compact examples fit single-column inline diagrams; "
    "(7) AXIS_AND_CALLOUT_ALIGNMENT — top phase-bar x-axes align pixel-for-pixel with main panels, "
    "single-point callouts anchor to true coordinates, and floating scatter banners are calibrated; "
    "(8) FIRST_PAGE_ANCHOR_CHECK — key definition/overview inline figures have not slipped off page 1 "
    "onto page 2 by a few lines, and Abstract and Fig. 1 maintain visual-abstraction alignment so a "
    "reader skimming Abstract + Fig. 1 gets a coherent first-pass loop. "
    "NEVER police color palettes or decorative aesthetics."
)


@dataclass
class RenderResult:
    pdf_path: str
    out_dir: str
    backend: str | None
    dpi: int
    pages_rendered: list[int] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    visual_review_protocol: str = VISUAL_REVIEW_PROTOCOL
    layer_v2_checklist: list[dict[str, str]] = field(
        default_factory=lambda: [dict(item) for item in LAYER_V2_CHECKLIST]
    )
    extracted_page_texts: dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _import_pymupdf() -> Any | None:
    """Lazily import `pymupdf` (preferred, warning-free) with `fitz` fallback."""
    for mod_name in ("pymupdf", "fitz"):
        try:
            return importlib.import_module(mod_name)
        except Exception:
            continue
    return None


def detect_pdf_renderer() -> tuple[str | None, str | None]:
    """Return `(backend_name, executable_or_module)` for the best available PDF renderer."""
    for exe in ("pdftoppm", "mutool"):
        found = shutil.which(exe)
        if found:
            return exe, found
    if importlib.util.find_spec("pypdfium2") is not None:
        return "pypdfium2", "pypdfium2"
    if importlib.util.find_spec("pymupdf") is not None or importlib.util.find_spec("fitz") is not None:
        return "fitz", "pymupdf" if importlib.util.find_spec("pymupdf") is not None else "fitz"
    return None, None


def _install_hint() -> str:
    os_name = platform.system().lower()
    if os_name == "darwin":
        return "Install Poppler (`brew install poppler`) or Python renderer (`uv pip install pymupdf`)."
    if os_name == "windows":
        return "Install Poppler (`winget install oschwartz10612.Poppler`) or Python renderer (`uv pip install pymupdf`)."
    return "Install Poppler (`sudo apt-get install poppler-utils`) or Python renderer (`uv pip install pymupdf`)."


def parse_page_spec(spec: str | None) -> list[int] | None:
    """Parse 1-indexed page ranges like `'1-3,5,8-10'` into a sorted unique list of page ints."""
    if spec is None or not spec.strip():
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            try:
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid page range '{tok}'; expected e.g. '1-4,7'.") from exc
            if lo < 1 or hi < lo:
                raise ValueError(f"Invalid page range '{tok}'; start must be >= 1 and <= end.")
            pages.update(range(lo, hi + 1))
        else:
            try:
                pg = int(tok)
            except ValueError as exc:
                raise ValueError(f"Invalid page number '{tok}'.") from exc
            if pg < 1:
                raise ValueError(f"Page number must be >= 1 (got {pg}).")
            pages.add(pg)
    return sorted(pages)


def _render_via_pdftoppm(
    exe: str,
    pdf_path: Path,
    out_dir: Path,
    pages: list[int] | None,
    dpi: int,
) -> list[tuple[int, Path]]:
    prefix = out_dir / "page"
    results: list[tuple[int, Path]] = []
    if pages is None:
        proc = subprocess.run(
            [exe, "-png", "-r", str(dpi), str(pdf_path), str(prefix)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdftoppm failed (exit {proc.returncode}): {proc.stderr.strip()}")
        for img in sorted(out_dir.glob("page-*.png")):
            suffix = img.stem.rsplit("-", 1)[-1]
            if suffix.isdigit():
                results.append((int(suffix), img))
        return sorted(results, key=lambda x: x[0])

    for pg in pages:
        proc = subprocess.run(
            [exe, "-png", "-r", str(dpi), "-f", str(pg), "-l", str(pg), str(pdf_path), str(prefix)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdftoppm failed on page {pg} (exit {proc.returncode}): {proc.stderr.strip()}")
    for img in sorted(out_dir.glob("page-*.png")):
        suffix = img.stem.rsplit("-", 1)[-1]
        if suffix.isdigit() and int(suffix) in set(pages):
            results.append((int(suffix), img))
    return sorted(results, key=lambda x: x[0])


def _render_via_mutool(
    exe: str,
    pdf_path: Path,
    out_dir: Path,
    pages: list[int] | None,
    dpi: int,
) -> list[tuple[int, Path]]:
    out_pat = str(out_dir / "page-%03d.png")
    cmd = [exe, "draw", "-r", str(dpi), "-o", out_pat, str(pdf_path)]
    if pages is not None:
        cmd.append(",".join(str(p) for p in pages))
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"mutool failed (exit {proc.returncode}): {proc.stderr.strip()}")
    results: list[tuple[int, Path]] = []
    for idx, img in enumerate(sorted(out_dir.glob("page-*.png")), start=1):
        pg = pages[idx - 1] if (pages is not None and idx - 1 < len(pages)) else idx
        results.append((pg, img))
    return results


def _render_via_pypdfium2(
    pdf_path: Path,
    out_dir: Path,
    pages: list[int] | None,
    dpi: int,
) -> list[tuple[int, Path]]:
    import pypdfium2 as pdfium  # type: ignore[import-not-found]

    doc = pdfium.PdfDocument(str(pdf_path))
    n_pages = len(doc)
    target_pages = [p for p in pages if 1 <= p <= n_pages] if pages is not None else list(range(1, n_pages + 1))
    scale = dpi / 72.0
    results: list[tuple[int, Path]] = []
    for pg in target_pages:
        page = doc[pg - 1]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        out_file = out_dir / f"page-{pg:03d}.png"
        pil_img.save(out_file)
        results.append((pg, out_file))
    return results


def _render_via_fitz(
    pdf_path: Path,
    out_dir: Path,
    pages: list[int] | None,
    dpi: int,
) -> list[tuple[int, Path]]:
    pymupdf_mod = _import_pymupdf()
    if pymupdf_mod is None:
        raise RuntimeError("PyMuPDF (`pymupdf` / `fitz`) is not installed.")

    doc = pymupdf_mod.open(str(pdf_path))
    try:
        n_pages = len(doc)
        target_pages = (
            [p for p in pages if 1 <= p <= n_pages] if pages is not None else list(range(1, n_pages + 1))
        )
        zoom = dpi / 72.0
        mat = pymupdf_mod.Matrix(zoom, zoom)
        results: list[tuple[int, Path]] = []
        for pg in target_pages:
            pix = doc[pg - 1].get_pixmap(matrix=mat)
            out_file = out_dir / f"page-{pg:03d}.png"
            pix.save(str(out_file))
            results.append((pg, out_file))
        return results
    finally:
        try:
            doc.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# PyMuPDF Text Extraction & PDF-vs-Caption Sync Helpers
# ---------------------------------------------------------------------------

_PDF_TOKEN_RE = re.compile(r"\b[a-z]?[A-Z]{2,5}\b")
_PDF_STEP_RANGE_RE = re.compile(r"\bSteps?\s*(\d+)\s*[-–—]+\s*(\d+)\b", re.IGNORECASE)
_PDF_STEP_SINGLE_RE = re.compile(r"\bStep\s*(\d+)\b", re.IGNORECASE)
_PDF_SIZE_TAG_RE = re.compile(r"\b([LN])\s*=\s*(\d+)\b")

_CHART_AND_UNIT_EXEMPTIONS: frozenset[str] = frozenset(
    {
        # Common chart / UI / prose words
        "PDF",
        "URL",
        "FIG",
        "FIGS",
        "MAX",
        "MIN",
        "ALL",
        "YES",
        "NO",
        "AND",
        "FOR",
        "NOT",
        "THE",
        "VS",
        "IN",
        "ON",
        "OF",
        "TO",
        "BY",
        "OR",
        "AT",
        "IS",
        "IT",
        "AS",
        "AN",
        "EQ",
        "EQS",
        "SEC",
        "SECS",
        "APP",
        "REF",
        "REFS",
        "THM",
        "DEF",
        "LEM",
        "COR",
        "PROP",
        "REM",
        "EXP",
        "LOG",
        "LN",
        "SIN",
        "COS",
        "TAN",
        "LIM",
        "SUP",
        "INF",
        "DET",
        "DIM",
        "KER",
        "MOD",
        # SI & physics/plot units matching \b[a-z]?[A-Z]{2,5}\b
        "HZ",
        "KHZ",
        "MHZ",
        "GHZ",
        "THZ",
        "kHz",
        "MHz",
        "GHz",
        "THz",
        "EV",
        "MEV",
        "KEV",
        "GEV",
        "TEV",
        "eV",
        "meV",
        "keV",
        "GeV",
        "TeV",
        "MK",
        "NK",
        "mK",
        "uK",
        "nK",
        "MV",
        "KV",
        "mV",
        "kV",
        "MA",
        "UA",
        "NA",
        "PA",
        "mA",
        "uA",
        "nA",
        "pA",
        "MT",
        "UT",
        "NT",
        "PT",
        "mT",
        "uT",
        "nT",
        "NM",
        "UM",
        "MM",
        "CM",
        "KM",
        "PS",
        "NS",
        "US",
        "MS",
        "FS",
        "DB",
        "dB",
        "AU",
        "ARB",
        "OE",
        "KOE",
        "kOe",
        "GS",
        "AMU",
        "MOL",
        "RAD",
        "SR",
        "KPA",
        "MPA",
        "GPA",
        "WB",
        "LM",
        "LX",
        "BQ",
        "GY",
        "SV",
        "KAT",
    }
)

LEGEND_TAX_PHRASES: tuple[str, ...] = (
    "ringed bead",
    "dashed even-d",
    "open symbols",
    "hollow",
    "solid arcs",
    "dashed arcs",
)
_LEGEND_TAX_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        phrase,
        re.compile(r"\b" + re.escape(phrase).replace(r"\ ", r"\s+") + r"\b", re.IGNORECASE),
    )
    for phrase in LEGEND_TAX_PHRASES
)
_DATA_PLOT_EXEMPT_LEGEND_PHRASES: frozenset[str] = frozenset({"open symbols", "hollow"})
_SCHEMATIC_FLOWCHART_RE = re.compile(r"\b(?:flowchart|decision\s+diagram)\b", re.IGNORECASE)
_DATA_PLOT_SEMANTIC_RE = re.compile(
    r"\b(?:versus|vs\.?|scaling|curves?|data|error\s+bars?|dmrg|vumps|ed|qmc|"
    r"fit(?:s|ted|ting)?|inset|spectrum|correlator|entanglement|energ(?:y|ies)|"
    r"gap|exponents?|susceptibility|magnetization|convergence|splitting|"
    r"bond\s+dimension|finite[\s-]size|scatter)\b",
    re.IGNORECASE,
)
_DECIMAL_TICK_RE = re.compile(r"(?<![A-Za-z0-9.])-?\d+\.\d+(?![A-Za-z0-9.])")
_SCI_TICK_RE = re.compile(
    r"(?:10(?:\^\{?[-+]?\d+\}?|[-+]\d+)|\b\d+(?:\.\d+)?[eE][-+]?\d+\b)"
)
_AXIS_INT_TICK_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?![A-Za-z0-9_.])")

_FIGURE_AMBIGUOUS_SM_TAG_RE = re.compile(
    r"\bSM\s+(?:S\d+(?:\.\d+)?\b|(?i:Sec|Fig|Eq|Tab)(?:\.(?!\w)(?:\s*S?\d+\b)?|\b(?:\s*S?\d+\b)?))"
)
_STANDARD_SCIENTIFIC_ABBRS: frozenset[str] = frozenset(
    {
        "approx.",
        "eq.",
        "eqs.",
        "fig.",
        "figs.",
        "ref.",
        "refs.",
        "sec.",
        "secs.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "et al.",
        "cf.",
        "resp.",
        "min.",
        "max.",
        "std.",
        "vol.",
        "no.",
        "nos.",
        "ch.",
        "app.",
        "thm.",
        "prop.",
        "def.",
        "lem.",
        "cor.",
        "rem.",
    }
)
_FIGURE_INFORMAL_TRUNCATION_RE = re.compile(
    r"\b(?:(?:coex|err|dash)(?:\.(?!\w)|\b)|(?:rep|reps|params?|sym|diag|instab|stab|asymp|analyt|calc|meas)\.(?!\w))",
    re.IGNORECASE,
)
_FIGURE_EMBEDDED_CITE_RE = re.compile(
    r"\[[A-Z][A-Za-z\-']+(?:\s+et\s+al\.?|\s+and\s+[A-Z][A-Za-z\-']+|\s*,\s*\d{4})[^\]]*\]"
)


def _find_figure_abbr_clues(pdf_text: str) -> list[dict[str, str]]:
    """Scan embedded figure PDF text for ambiguous SM tags, informal truncations, and bracket citations."""
    if not pdf_text:
        return []
    clues: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for m in _FIGURE_AMBIGUOUS_SM_TAG_RE.finditer(pdf_text):
        tok = re.sub(r"\s+", " ", m.group(0)).strip()
        key = ("ambiguous_sm_tag", tok.lower())
        if key in seen:
            continue
        seen.add(key)
        clues.append(
            {
                "kind": "ambiguous_sm_tag",
                "token": tok,
                "detail": (
                    f"PDF contains ambiguous SM tag '{tok}' (may read as semimetal in "
                    "condensed-matter figures; spell out 'Supplemental Material' or move locator to caption)."
                ),
            }
        )

    for m in _FIGURE_INFORMAL_TRUNCATION_RE.finditer(pdf_text):
        tok = m.group(0).strip()
        if tok.lower() in _STANDARD_SCIENTIFIC_ABBRS:
            continue
        key = ("informal_truncation", tok.lower())
        if key in seen:
            continue
        seen.add(key)
        clues.append(
            {
                "kind": "informal_truncation",
                "token": tok,
                "detail": (
                    f"PDF contains informal abbreviation/truncation '{tok}' "
                    "(expand to standard English or notation inside figure labels)."
                ),
            }
        )

    for m in _FIGURE_EMBEDDED_CITE_RE.finditer(pdf_text):
        tok = re.sub(r"\s+", " ", m.group(0)).strip()
        key = ("embedded_bracket_citation", tok.lower())
        if key in seen:
            continue
        seen.add(key)
        clues.append(
            {
                "kind": "embedded_bracket_citation",
                "token": tok,
                "detail": (
                    f"PDF contains embedded bracketed citation '{tok}' "
                    "(move bibliography citation to caption/prose and keep figure labels concise)."
                ),
            }
        )

    return clues


def _has_numeric_axis_ticks(pdf_text: str) -> bool:
    """Return True when embedded PDF text contains characteristic numerical plot axis ticks."""
    if not pdf_text:
        return False
    if len(set(_DECIMAL_TICK_RE.findall(pdf_text))) >= 3:
        return True
    if len(set(_SCI_TICK_RE.findall(pdf_text))) >= 2:
        return True
    # Check for numeric tick series with negative/large values (e.g. -20 -10 0 10 20 or 64 128 256 512)
    raw_ints: set[int] = set()
    for m in _AXIS_INT_TICK_RE.findall(pdf_text):
        try:
            raw_ints.add(int(m))
        except ValueError:
            continue
    if len(raw_ints) >= 5 and any(abs(v) >= 10 for v in raw_ints):
        return True
    return False


def _is_numerical_data_plot(pdf_info: dict[str, Any], caption_text: str) -> bool:
    """Detect whether a figure is clearly a numerical/data plot rather than a schematic."""
    if not pdf_info.get("available"):
        return False
    if _SCHEMATIC_FLOWCHART_RE.search(caption_text):
        return False
    has_multi_size = len(pdf_info.get("size_tags") or ()) >= 2
    has_ticks = _has_numeric_axis_ticks(str(pdf_info.get("full_text") or ""))
    if not (has_multi_size or has_ticks):
        return False
    return bool(_DATA_PLOT_SEMANTIC_RE.search(caption_text))


def _normalize_pdf_text(raw: str) -> str:
    """Normalize Unicode minus (`\\u2212` -> `-`) and collapse redundant whitespace."""
    if not raw:
        return ""
    cleaned = raw.replace("\u2212", "-").replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for line in cleaned.split("\n"):
        collapsed = re.sub(r"[ \t\f\v]+", " ", line).strip()
        if collapsed:
            lines.append(collapsed)
    return "\n".join(lines)


def _extract_step_info(text: str) -> tuple[list[str], list[int]]:
    """Extract step markers (`Step 1`, `Steps 1-3`) and expanded step integers from text."""
    norm = (
        text.replace("~", " ")
        .replace("\\ ", " ")
        .replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    norm = re.sub(r"-{2,}", "-", norm)
    markers: list[str] = []
    seen_markers: set[str] = set()
    numbers: set[int] = set()

    for m in _PDF_STEP_RANGE_RE.finditer(norm):
        lo, hi = int(m.group(1)), int(m.group(2))
        marker = f"Steps {lo}-{hi}"
        if marker not in seen_markers:
            seen_markers.add(marker)
            markers.append(marker)
        if 0 <= lo <= hi <= lo + 25:
            numbers.update(range(lo, hi + 1))

    for m in _PDF_STEP_SINGLE_RE.finditer(norm):
        val = int(m.group(1))
        marker = f"Step {val}"
        if marker not in seen_markers:
            seen_markers.add(marker)
            markers.append(marker)
        numbers.add(val)

    return markers, sorted(numbers)


def _extract_size_tags(text: str) -> list[str]:
    """Extract normalized system-size parameters (`L=14`, `N=15`) from text."""
    norm = text.replace("\u2212", "-")
    tags: set[str] = set()
    for m in _PDF_SIZE_TAG_RE.finditer(norm):
        tags.add(f"{m.group(1)}={m.group(2)}")
    return sorted(tags)


def _extract_page_texts_safe(
    pdf_path: Path,
    *,
    target_pages: list[int] | None = None,
) -> dict[int, str]:
    """Safely extract normalized per-page text with PyMuPDF; returns `{}` on any failure."""
    pymupdf_mod = _import_pymupdf()
    if pymupdf_mod is None or not pdf_path.is_file():
        return {}
    doc = None
    try:
        doc = pymupdf_mod.open(str(pdf_path))
        n_pages = len(doc)
        pages = (
            [p for p in target_pages if 1 <= p <= n_pages]
            if target_pages is not None
            else list(range(1, n_pages + 1))
        )
        out: dict[int, str] = {}
        for pg in pages:
            try:
                raw_txt = doc[pg - 1].get_text() or ""
            except Exception:
                raw_txt = ""
            out[pg] = _normalize_pdf_text(raw_txt)
        return out
    except Exception:
        return {}
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def extract_pdf_text_info(pdf_path: Path | str) -> dict[str, Any]:
    """Extract normalized per-page text, acronym tokens, step markers, and size tags from a PDF.

    Gracefully handles missing PyMuPDF, nonexistent paths, or corrupt/stub PDF bytes without raising.
    """
    p = Path(pdf_path)
    empty: dict[str, Any] = {
        "pdf_path": str(p),
        "available": False,
        "error": None,
        "page_count": 0,
        "page_texts": {},
        "full_text": "",
        "tokens": [],
        "step_markers": [],
        "step_numbers": [],
        "size_tags": [],
    }
    if not p.is_file():
        empty["error"] = f"PDF file not found: {p}"
        return empty

    pymupdf_mod = _import_pymupdf()
    if pymupdf_mod is None:
        empty["error"] = "PyMuPDF (`pymupdf` / `fitz`) is not installed."
        return empty

    doc = None
    try:
        doc = pymupdf_mod.open(str(p))
        n_pages = len(doc)
        page_texts: dict[int, str] = {}
        for idx in range(n_pages):
            raw_txt = doc[idx].get_text() or ""
            page_texts[idx + 1] = _normalize_pdf_text(raw_txt)
    except Exception as exc:
        empty["error"] = str(exc)
        return empty
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass

    full_text = "\n".join(txt for txt in page_texts.values() if txt)
    tokens = sorted(set(_PDF_TOKEN_RE.findall(full_text)))
    step_markers, step_numbers = _extract_step_info(full_text)
    size_tags = _extract_size_tags(full_text)
    return {
        "pdf_path": str(p),
        "available": True,
        "error": None,
        "page_count": n_pages,
        "page_texts": page_texts,
        "full_text": full_text,
        "tokens": tokens,
        "step_markers": step_markers,
        "step_numbers": step_numbers,
        "size_tags": size_tags,
    }


_LATEX_WRAPPER_RE = re.compile(
    r"\\(?:mathrm|text|textrm|textbf|mathbf|mathsf|mathcal|mathit|operatorname)\{([^{}]*)\}"
)
_SUB_BRACE_RE = re.compile(r"([A-Za-z])_\{([A-Za-z0-9]+)\}")
_SUB_SIMPLE_RE = re.compile(r"([A-Za-z])_([A-Za-z0-9]+)")


def flatten_latex_for_sync(text: str) -> str:
    """Flatten common LaTeX wrappers (`\\mathrm{...}`, `e_{\\mathrm{SPT}}`, Greek) for token sync."""
    if not text:
        return ""
    flat = (
        text.replace("\u2212", "-")
        .replace("~", " ")
        .replace(r"\(", " ")
        .replace(r"\)", " ")
        .replace(r"\[", " ")
        .replace(r"\]", " ")
        .replace("$", "")
    )
    flat = _GREEK_MACRO_RE.sub(lambda m: LATEX_GREEK_TO_UNICODE[m.group(1)], flat)
    for _ in range(3):
        flat = _LATEX_WRAPPER_RE.sub(r"\1", flat)
    flat = _SUB_BRACE_RE.sub(r"\1\2", flat)
    flat = _SUB_SIMPLE_RE.sub(r"\1\2", flat)
    return flat


# Backward-compatible private alias
_flatten_latex_for_sync = flatten_latex_for_sync


def _term_present_in_text(term: str, raw_text: str, flat_text: str) -> bool:
    """Return True if `term` (or any symbol alias) appears in `raw_text` or `flat_text`."""
    candidates = expand_symbol_aliases(term) or {term}
    for cand in candidates:
        if not cand:
            continue
        if cand[0].isalnum() and cand[-1].isalnum():
            pat = re.compile(r"\b" + re.escape(cand) + r"\b")
            if pat.search(raw_text) or pat.search(flat_text):
                return True
        else:
            if cand in raw_text or cand in flat_text:
                return True
    return False


def _caption_mentioned_size_tags(caption_text: str) -> set[str]:
    """Extract explicitly mentioned `L=\\d+` / `N=\\d+` tags (including lists like `L=14, 21`)."""
    flat = flatten_latex_for_sync(caption_text)
    flat = flat.replace("{", " ").replace("}", " ")
    mentioned = set(_extract_size_tags(flat))

    list_re = re.compile(
        r"\b([LN])\s*(?:=|\\in)\s*(\d+(?:\s*(?:,|and|&)\s*\d+)*)",
        re.IGNORECASE,
    )
    for m in list_re.finditer(flat):
        var = m.group(1).upper()
        if var not in {"L", "N"}:
            continue
        for num in re.findall(r"\d+", m.group(2)):
            mentioned.add(f"{var}={num}")
    return mentioned


def check_pdf_caption_sync(
    pdf_path: Path | str,
    caption_text: str,
    *,
    body_text: str = "",
    known_acronyms: set[str] | None = None,
    deprecated_terms: set[str] | None = None,
    legend_tax_text: str | None = None,
    body_flat: str | None = None,
    pdf_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare embedded PDF figure text against caption and body prose for sync & legend-tax issues.

    Detects:
    1. Stale/unsynced PDF tokens (`\\b[a-z]?[A-Z]{2,5}\\b`, e.g., `OLD`, `eOLD`) and explicit
       `deprecated_terms` present in PDF text with 0 matches in `caption_text` and `body_text`.
    2. Caption `Step \\d+` / `Steps \\d+--\\d+` claims absent from PDF text (e.g., `Step 0`).
    3. Multiple system-size parameters (`L=\\d+`, `N=\\d+`) in PDF omitted from `caption_text`.
    4. Visual legend-tax jargon (`ringed bead`, `dashed even-d`, `open symbols`, `hollow`,
       `solid arcs`, `dashed arcs`) in `legend_tax_text` (defaults to `caption_text + body_text`
       when `legend_tax_text is None`; pass `caption_text` or figure-specific citing prose to
       avoid cross-figure contamination from unrelated manuscript paragraphs).
    5. `FIGURE_AMBIGUOUS_OR_INFORMAL_ABBR`: ambiguous `SM Sx` tags, informal truncations
       (`coex.`, `err`, `dash`, `param.`, `rep.`, etc., avoiding standard scientific abbreviations),
       and embedded bracketed author citations (`[Author et al.]`) inside PDF text.

    Optional `body_flat` (precomputed via `flatten_latex_for_sync(body_text)`) and `pdf_info`
    (precomputed via `extract_pdf_text_info(pdf_path)`) avoid redundant regex and PDF I/O work
    when scanning multiple figures in one manuscript.
    """
    info = pdf_info if pdf_info is not None else extract_pdf_text_info(pdf_path)
    pdf_readable = bool(info["available"])
    combined_raw = f"{caption_text}\n{body_text}".strip()
    if body_flat is not None:
        caption_flat = flatten_latex_for_sync(caption_text)
        combined_flat = f"{caption_flat}\n{body_flat}".strip()
    else:
        combined_flat = flatten_latex_for_sync(combined_raw)

    issues: list[str] = []
    stale_pdf_terms: list[str] = []
    missing_steps: list[int] = []
    omitted_size_tags: list[str] = []
    legend_tax_terms: list[str] = []
    ambiguous_or_informal_abbrs: list[dict[str, str]] = []

    if pdf_readable:
        exempt = set(COMMON_PHYSICS_ACRONYMS) | _CHART_AND_UNIT_EXEMPTIONS | set(known_acronyms or ())
        pdf_flat = flatten_latex_for_sync(info["full_text"])

        # 1a. Stale / unsynced mixed-case & uppercase PDF tokens
        for tok in info["tokens"]:
            if tok in exempt:
                continue
            if not _term_present_in_text(tok, combined_raw, combined_flat):
                stale_pdf_terms.append(tok)
                issues.append(
                    f"PDF contains token '{tok}' not found in caption or body text (possible stale/unsynced figure label)."
                )

        # 1b. Explicit deprecated terms present in PDF with 0 matches in caption + body
        for dterm in sorted(deprecated_terms or ()):
            cleaned_d = dterm.strip()
            if not cleaned_d or cleaned_d in stale_pdf_terms:
                continue
            if _term_present_in_text(cleaned_d, info["full_text"], pdf_flat) and not _term_present_in_text(
                cleaned_d, combined_raw, combined_flat
            ):
                stale_pdf_terms.append(cleaned_d)
                issues.append(
                    f"PDF contains deprecated term '{cleaned_d}' absent from caption and body text."
                )

        # 2. Caption Step claims missing from PDF text
        _, caption_step_nums = _extract_step_info(caption_text)
        pdf_step_set = set(info["step_numbers"])
        for step_num in caption_step_nums:
            if step_num not in pdf_step_set:
                missing_steps.append(step_num)
                issues.append(
                    f"Caption references 'Step {step_num}' not found in embedded PDF text."
                )

        # 3. Multiple system-size parameters (`L=\\d+`, `N=\\d+`) in PDF omitted in caption
        by_var: dict[str, list[str]] = {}
        for tag in info["size_tags"]:
            var = tag.split("=", 1)[0]
            by_var.setdefault(var, []).append(tag)
        cap_tags = _caption_mentioned_size_tags(caption_text)
        for var, tags in sorted(by_var.items()):
            if len(tags) < 2:
                continue
            var_omitted = [t for t in tags if t not in cap_tags]
            if var_omitted:
                omitted_size_tags.extend(var_omitted)
                issues.append(
                    f"PDF displays multiple {var} sizes ({', '.join(tags)}) but caption omits: {', '.join(var_omitted)}."
                )

        # 3b. Ambiguous SM tags, informal truncations, and embedded bracketed citations in PDF text
        abbr_clues = _find_figure_abbr_clues(info["full_text"])
        if abbr_clues:
            ambiguous_or_informal_abbrs.extend(abbr_clues)
            for clue in abbr_clues:
                issues.append(f"FIGURE_AMBIGUOUS_OR_INFORMAL_ABBR: {clue['detail']}")

    # 4. Visual legend-tax jargon in figure caption / scoped citing prose
    #    Exempt standard data-point legend conventions (`open symbols`, `hollow`) on clear numerical data plots
    #    while preserving all schematic legend-tax checks (`ringed bead`, `dashed even-d`, `solid arcs`, `dashed arcs`).
    is_data_plot = _is_numerical_data_plot(info, caption_text)
    tax_source = combined_raw if legend_tax_text is None else legend_tax_text
    prose_norm = re.sub(r"\s+", " ", tax_source.replace("$", ""))
    for phrase, pat in _LEGEND_TAX_REGEXES:
        if is_data_plot and phrase in _DATA_PLOT_EXEMPT_LEGEND_PHRASES:
            continue
        if pat.search(prose_norm):
            legend_tax_terms.append(phrase)
            issues.append(
                f"Visual legend-tax phrase '{phrase}' in caption/prose — make schematic self-evident instead of decoding legend shapes."
            )

    preview = re.sub(r"\s+", " ", info["full_text"]).strip()[:240]
    return {
        "pdf_path": info["pdf_path"],
        "pdf_readable": pdf_readable,
        "synced": len(issues) == 0,
        "issues": issues,
        "stale_pdf_terms": stale_pdf_terms,
        "missing_steps": missing_steps,
        "omitted_size_tags": omitted_size_tags,
        "legend_tax_terms": legend_tax_terms,
        "ambiguous_or_informal_abbrs": ambiguous_or_informal_abbrs,
        "pdf_tokens": info["tokens"],
        "pdf_steps": info["step_numbers"],
        "pdf_size_tags": info["size_tags"],
        "pdf_text_preview": preview,
    }


def render_pdf_pages(
    pdf_path: Path | str,
    out_dir: Path | str,
    *,
    pages: str | list[int] | None = None,
    dpi: int = 150,
    max_pages: int = 20,
    extract_text: bool = True,
) -> RenderResult:
    """Render PDF pages to PNGs for multimodal layout, Layer V1/V2, and figure readability review."""
    pdf = Path(pdf_path).resolve()
    if not pdf.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf}")
    if dpi < 72 or dpi > 400:
        raise ValueError(f"DPI must be between 72 and 400 (got {dpi}).")

    parsed_pages = parse_page_spec(pages) if isinstance(pages, str) else pages
    notes: list[str] = []
    if parsed_pages is not None and len(parsed_pages) > max_pages:
        notes.append(f"Capped requested pages to first {max_pages} pages (pass --max-pages to increase).")
        parsed_pages = parsed_pages[:max_pages]

    backend, target = detect_pdf_renderer()
    out = Path(out_dir).resolve()
    if backend is None or target is None:
        raise RuntimeError(
            "No PDF renderer found (`pdftoppm`, `mutool`, `pypdfium2`, or `fitz`). "
            + _install_hint()
        )

    out.mkdir(parents=True, exist_ok=True)
    if backend == "pdftoppm":
        rendered = _render_via_pdftoppm(target, pdf, out, parsed_pages, dpi)
    elif backend == "mutool":
        rendered = _render_via_mutool(target, pdf, out, parsed_pages, dpi)
    elif backend == "pypdfium2":
        rendered = _render_via_pypdfium2(pdf, out, parsed_pages, dpi)
    else:
        rendered = _render_via_fitz(pdf, out, parsed_pages, dpi)

    if len(rendered) > max_pages:
        notes.append(f"PDF has {len(rendered)} pages; returning first {max_pages} rendered paths.")
        rendered = rendered[:max_pages]

    rendered_page_nums = [pg for pg, _ in rendered]
    extracted_texts = (
        _extract_page_texts_safe(pdf, target_pages=rendered_page_nums) if extract_text else {}
    )

    return RenderResult(
        pdf_path=str(pdf),
        out_dir=str(out),
        backend=backend,
        dpi=dpi,
        pages_rendered=rendered_page_nums,
        image_paths=[str(path) for _, path in rendered],
        notes=notes,
        extracted_page_texts=extracted_texts,
    )
