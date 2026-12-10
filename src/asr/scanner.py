r"""Whole-manuscript multi-file LaTeX deterministic scanner (ASR v4 — Layers A, B, C).

Mechanically resolves `\input{}` / `\include{}` and custom preamble/macro definitions
(`\newcommand`, `\renewcommand`, `\DeclareMathOperator`, `\def`) across an entire physics
paper (+ optional Supplemental Material `--sm`) and produces a structured diagnostic X-ray
for the External Brain Agent and human authors:

- **Layer A (Notation, Definitions, Acronyms & Coined Jargon)**:
  * Symbol first-use tracker across Abstract vs Main Text vs Figure Captions, flagging
    symbols lacking nearby definition cues or first introduced inside parentheticals/captions.
  * Acronym tracker enforcing Main-Text reset independent of Abstract, plus one-off acronyms.
  * Two-category AI-jargon census separating (i) semantically vague metaphors (`interaction's
    geometry`, `encode`, bare `shift`, `algebraic structure`, etc.) from (ii) syntactically
    unpackable coined compounds (`reflection-twisted`, `central-Z`), checking whether each
    was explicitly defined anywhere in the paper.
  * Optional `.asr-rules.yaml` project rule hits with exact `file:line` locations.
- **Layer B (Narrative Architecture & Supplemental Material X-Ray)**:
  * Section / subsection / RevTeX `\letterhead` tree with word/equation/theorem counts.
  * Offset of the first core theorem/proposition/main result (detecting buried main results
    and formalism walls).
  * SM section count, nesting depth, and main-text SM citation density.
- **Layer C (Figure Captions & Visual Review Readiness)**:
  * Parses every `figure`/`figure*` float: `\label`, `\caption`, resolved `\includegraphics`
    paths (flagging missing files), subfigure label style consistency (`(a)` vs `a)`), and
    undefined symbols/acronyms inside captions.
  * Locates compiled PDF(s) and available PDF rendering backend (`asr render-pages`) for
    strictly readability-focused multimodal visual & typesetting review (ZERO color policing).
- **Cross-Paragraph Context Export**:
  * Emits a `PaperContext` JSON consumable by `asr draft`, `asr audit`, and `asr lint`.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from asr.masker import PLACEHOLDER_RE, _scan_balanced, mask_text
from asr.mentor_lint import (
    COMMON_PHYSICS_ACRONYMS,
    NON_ACADEMIC_JARGON_PATTERNS,
    UNIVERSAL_VAGUE_PATTERNS,
    _is_jargon_exempt,
    _phrase_pattern,
    find_coined_compounds,
    find_internal_shorthands,
)
from asr.pdf_render import detect_pdf_renderer
from asr.rules import PaperContext, ProjectRules, find_project_rules, load_project_rules

# ---------------------------------------------------------------------------
# Regexes & LaTeX primitives
# ---------------------------------------------------------------------------

_INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
_COMMENT_STRIP_RE = re.compile(r"(?<!\\)%.*$")

_NEWCOMMAND_RE = re.compile(
    r"\\(?:re|provide)?newcommand\*?\s*\{?(\\[A-Za-z@]+)\}?\s*(?:\[(\d+)\])?(?:\[[^\]]*\])?\s*\{"
)
_DECLARE_OP_RE = re.compile(r"\\DeclareMathOperator\*?\s*\{(\\[A-Za-z@]+)\}\s*\{")
_DEF_RE = re.compile(r"\\def\s*(\\[A-Za-z@]+)\s*\{")

_SECTION_CMDS: dict[str, int] = {
    "section": 1,
    "subsection": 2,
    "subsubsection": 3,
    "paragraph": 4,
    "letterhead": 1,
}
_SECTION_HEAD_RE = re.compile(r"\\(section|subsection|subsubsection|paragraph|letterhead)\*?\s*\{")
_THEOREM_ENV_RE = re.compile(
    r"\\begin\{(theorem|proposition|lemma|corollary|claim|mainresult|result)\*?\}",
    re.IGNORECASE,
)
_DEFINITION_ENV_RE = re.compile(r"\\begin\{(definition|notation|convention)\*?\}", re.IGNORECASE)
_SM_REF_RE = re.compile(
    r"\\cite(?:\[[^\]]*\])?\{[^}]*\b(?:SM|Supp|Supplement|supp)\b[^}]*\}|"
    r"\bSupplemental\s+Material\b|\bSM\s+Sec",
    re.IGNORECASE,
)

# Standard LaTeX math commands that are NOT domain physics symbols
_STD_MATH_COMMANDS: frozenset[str] = frozenset(
    {
        "\\sum", "\\prod", "\\int", "\\oint", "\\lim", "\\max", "\\min", "\\sup", "\\inf",
        "\\sin", "\\cos", "\\tan", "\\exp", "\\log", "\\ln", "\\det", "\\dim", "\\ker",
        "\\gcd", "\\deg", "\\arg", "\\bmod", "\\pmod", "\\mod", "\\hom", "\\rank", "\\tr",
        "\\Tr", "\\Re", "\\Im", "\\operatorname", "\\mathrm", "\\mathbf", "\\mathit",
        "\\mathsf", "\\mathtt", "\\mathbb", "\\mathcal", "\\mathfrak", "\\mathscr",
        "\\text", "\\textrm", "\\textbf", "\\textit", "\\mbox", "\\hbox", "\\emph",
        "\\frac", "\\dfrac", "\\tfrac", "\\sqrt", "\\left", "\\right", "\\big", "\\Big",
        "\\bigg", "\\Bigg", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\cdot", "\\cdots",
        "\\ldots", "\\dots", "\\times", "\\otimes", "\\oplus", "\\bigoplus", "\\bigotimes",
        "\\circ", "\\star", "\\ast", "\\pm", "\\mp", "\\le", "\\leq", "\\ge", "\\geq",
        "\\ll", "\\gg", "\\neq", "\\ne", "\\approx", "\\sim", "\\simeq", "\\cong",
        "\\equiv", "\\propto", "\\subset", "\\subseteq", "\\supset", "\\in", "\\notin",
        "\\to", "\\mapsto", "\\rightarrow", "\\leftarrow", "\\leftrightarrow", "\\Rightarrow",
        "\\Leftarrow", "\\Leftrightarrow", "\\implies", "\\iff", "\\forall", "\\exists",
        "\\partial", "\\nabla", "\\infty", "\\emptyset", "\\varnothing", "\\dagger",
        "\\mid", "\\parallel", "\\perp", "\\angle", "\\bar", "\\overline", "\\hat",
        "\\widehat", "\\tilde", "\\widetilde", "\\vec", "\\dot", "\\ddot", "\\check",
        "\\acute", "\\grave", "\\breve", "\\quad", "\\qquad", "\\,", "\\;", "\\:", "\\!",
        "\\ ", "\\\\", "\\&", "\\begin", "\\end", "\\label", "\\eqref", "\\ref", "\\cite",
        "\\nonumber", "\\notag", "\\tag", "\\phantom", "\\vphantom", "\\hphantom",
        "\\underbrace", "\\overbrace", "\\overset", "\\underset", "\\stackrel", "\\binom",
        "\\choose", "\\pmatrix", "\\bmatrix", "\\vmatrix", "\\matrix", "\\cases", "\\pi",
        "\\infty", "\\ell", "\\mathrm{i}", "\\mathrm{d}", "\\mathrm{e}", "\\mathrm{id}",
    }
)

_NON_SYMBOL_MACROS: frozenset[str] = frozenset(
    {
        "\\letterhead", "\\todo", "\\pending", "\\status", "\\origpending",
        "\\declareexternalref", "\\ifshowstatus", "\\showstatustrue", "\\showstatusfalse",
        "\\red", "\\blue", "\\green", "\\note", "\\comment", "\\fixme", "\\author",
        "\\title", "\\affiliation", "\\date", "\\maketitle", "\\bibliography",
    }
)

_TRACKED_GREEK: frozenset[str] = frozenset(
    {
        "\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\varepsilon", "\\zeta",
        "\\eta", "\\theta", "\\vartheta", "\\kappa", "\\lambda", "\\mu", "\\nu", "\\xi",
        "\\rho", "\\sigma", "\\tau", "\\upsilon", "\\phi", "\\varphi", "\\chi", "\\psi",
        "\\omega", "\\Gamma", "\\Delta", "\\Theta", "\\Lambda", "\\Xi", "\\Pi", "\\Sigma",
        "\\Phi", "\\Psi", "\\Omega",
    }
)

_EXPLICIT_DEF_CUE_RE = re.compile(
    r"\b(?:where|denote[sd]?|denoting|define[sd]?|defining|definition|let|called|"
    r"termed|referred\s+to\s+as|introduced|given\s+by|specified\s+by|stands\s+for|"
    r"represents?|representing|measures?|labels?|indexed\s+by|parameterized\s+by|"
    r"we\s+(?:define|introduce|denote|set|write|fix|choose|take))\b|"
    r":=|\\equiv|\\coloneqq|\\emph\{",
    re.IGNORECASE,
)

# Role noun immediately preceding a math placeholder (e.g. `Hamiltonian $H$`, `length $L$`, `prime $p$`)
_ROLE_NOUN_BEFORE_RE = re.compile(
    r"\b(?:dimension|length|size|span|group|ring|algebra|hamiltonian|polynomial|"
    r"symmetry|duality|state|matrix|chain|lattice|space|index|invariant|parameter|"
    r"variable|exponent|prime|integer|field|gap|defect|sector|charge|phase|"
    r"bond|flux|string|circuit|map|action|profile|rule|order|temperature|energy|"
    r"projector|subspace|manifold|torus|cylinder|ring|generator|charge|constant)\s*$",
    re.IGNORECASE,
)

_EXPLICIT_TERM_DEF_CUES_RE = re.compile(
    r"\\emph\{([^}]{2,60})\}|"
    r"``([^'']{2,60})''|"
    r"(?:called|termed|referred\s+to\s+as|known\s+as|denoted\s+as|named)\s+(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9\s-]{2,45})",
    re.IGNORECASE,
)

_ACRONYM_DEF_RE = re.compile(
    r"(?:[A-Za-z][A-Za-z0-9-]+\s+){1,6}\(((?=[A-Z0-9]*[A-Z][A-Z0-9]*[A-Z])[A-Z][A-Z0-9]{1,5})\)"
)
_ACRONYM_USE_RE = re.compile(r"\b((?=[A-Z0-9]*[A-Z][A-Z0-9]*[A-Z])[A-Z][A-Z0-9]{2,5})\b")

_DISPLAY_MATH_BEGIN_RE = re.compile(
    r"\\begin\{(?:equation|align|alignat|gather|multline|flalign|eqnarray|displaymath)\*?\}"
)
_DISPLAY_MATH_END_RE = re.compile(
    r"\\end\{(?:equation|align|alignat|gather|multline|flalign|eqnarray|displaymath)\*?\}"
)
_SUBSCRIPT_SYM_RE = re.compile(
    r"(?<![A-Za-z\\])([A-Z])_(\{[A-Za-z0-9\\]+\}|[A-Za-z0-9])(?![A-Za-z0-9])"
)

_FIG_ENV_RE = re.compile(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", re.DOTALL)
_INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_SUBFIG_PAREN_RE = re.compile(r"\(([a-h])\)")
_SUBFIG_HALF_RE = re.compile(r"(?<!\()\b([a-h])\)")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SourceLine:
    file: str
    line_no: int
    text: str
    region: str  # "preamble" | "abstract" | "main" | "appendix" | "supplement"


@dataclass
class SectionNode:
    level: int
    title: str
    file: str
    line_no: int
    region: str
    word_count: int = 0
    equation_count: int = 0
    theorem_count: int = 0
    definition_count: int = 0


@dataclass
class SymbolFinding:
    symbol: str
    is_custom_macro: bool
    macro_expansion: str | None
    first_abstract: str | None
    first_main: str | None
    occurrences_main: int
    defined_nearby: bool
    first_main_in_parenthetical: bool
    first_main_in_caption: bool
    suspect_reason: str | None = None


@dataclass
class AcronymFinding:
    acronym: str
    expanded_in_abstract: bool
    expanded_in_main: bool
    first_main: str | None
    occurrences_main: int
    issue: str | None = None  # "unexpanded_in_main" | "one_off_acronym" | "unexpanded_in_sm"
    expanded_in_sm: bool = False
    first_sm: str | None = None
    occurrences_sm: int = 0


@dataclass
class JargonFinding:
    term: str
    category: str  # "vague_metaphor" | "unpackable_compound" | "non_academic_jargon" | "internal_shorthand" | "project_banned" | "project_preferred"
    count: int
    defined_in_paper: bool
    locations: list[str] = field(default_factory=list)
    suggestion: str = ""


@dataclass
class SmNotationDivergence:
    term: str
    count_sm: int
    count_main: int
    defined_in_sm: bool
    locations: list[str] = field(default_factory=list)
    suggestion: str = ""


@dataclass
class FigureFinding:
    label: str | None
    file: str
    line_no: int
    caption_preview: str
    image_paths: list[str] = field(default_factory=list)
    missing_images: list[str] = field(default_factory=list)
    subfigure_styles: list[str] = field(default_factory=list)
    caption_issues: list[str] = field(default_factory=list)


@dataclass
class PaperScanReport:
    main_tex: str
    sm_tex: str | None
    rules_path: str | None
    files_scanned: list[str] = field(default_factory=list)
    missing_includes: list[str] = field(default_factory=list)
    custom_macros: dict[str, str] = field(default_factory=dict)
    # Layer A
    suspect_undefined_symbols: list[SymbolFinding] = field(default_factory=list)
    defined_symbols: list[str] = field(default_factory=list)
    acronym_issues: list[AcronymFinding] = field(default_factory=list)
    known_acronyms: list[str] = field(default_factory=list)
    jargon_findings: list[JargonFinding] = field(default_factory=list)
    sm_notation_divergences: list[SmNotationDivergence] = field(default_factory=list)
    # Layer B
    sections: list[SectionNode] = field(default_factory=list)
    structure_summary: dict[str, Any] = field(default_factory=dict)
    structure_alerts: list[str] = field(default_factory=list)
    # Layer C
    figures: list[FigureFinding] = field(default_factory=list)
    visual_review_readiness: dict[str, Any] = field(default_factory=dict)
    # Summary
    total_word_counts: dict[str, int] = field(default_factory=dict)
    macro_review_protocol: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def build_paper_context(self, rules: ProjectRules | None = None) -> PaperContext:
        non_academic_terms = sorted(
            {
                jf.term
                for jf in self.jargon_findings
                if jf.category in ("non_academic_jargon", "internal_shorthand")
            }
        )
        return PaperContext(
            source_main_tex=self.main_tex,
            known_acronyms=sorted(set(self.known_acronyms)),
            defined_symbols=sorted(set(self.defined_symbols)),
            approved_rephrases=dict(rules.preferred_terms) if rules else {},
            banned_phrases=list(rules.banned_phrases) if rules else [],
            preferred_terms=dict(rules.preferred_terms) if rules else {},
            allowed_compounds=list(rules.allowed_compounds) if rules else [],
            allowed_jargon=list(rules.allowed_jargon) if rules else [],
            sm_divergent_symbols=[d.term for d in self.sm_notation_divergences],
            detected_non_academic_terms=non_academic_terms,
            notation_rules=rules.notation_rules if rules else PaperContext().notation_rules,
            rules_path=self.rules_path,
        )


MACRO_REVIEW_PROTOCOL = (
    "WHOLE-MANUSCRIPT MACRO REVIEW PROTOCOL (Pure Readability Standard — NO color/anti-AI-paranoia policing):\n"
    "1. Layer A (Notation, Academic Register & Main↔SM Sync across BOTH Main Text and SM/Appendix): "
    "Inspect `suspect_undefined_symbols` and `acronym_issues` (including SM-only unexpanded acronyms); add concrete "
    "physical definitions on first use (never inside parentheticals). In `jargon_findings`, clear ALL "
    "`non_academic_jargon` (R12: `benchmark`, `protocol`, `pipeline`, `certif*`, etc. — whitelist legitimate domain "
    "terms via `allowed_jargon`) and `internal_shorthand` (R13: script/table IDs such as `Ew`, `E3`, `E5`, `E7`, "
    "`top4`) across BOTH Main Text and Supplemental Material/Appendix BEFORE locking paragraphs for Phase 2 drafting. "
    "Also unpack `unpackable_compound` terms directly, replace `vague_metaphor` terms using the paper's actual "
    "equations/definitions (recording approved replacements in `paper_context.json` `approved_rephrases`), and "
    "reconcile `sm_notation_divergences` (symbols appearing repeatedly in SM/Appendix with zero main-text occurrences, "
    "e.g., `$B_m$`) so Main Text and SM notation stay synchronized.\n"
    "2. Layer B (Narrative & SM Architecture): Review `sections` and `structure_alerts` (buried main result, "
    "formalism walls, SM bloat/dependence); propose concrete motivational lead-ins and flatter SM structure.\n"
    "3. Layer C (Captions & Visual Typesetting): Fix caption self-containment and subfigure label mismatches. "
    "If compiled PDF or figure images exist, render via `asr render-pages` and visually inspect ONLY for "
    "readability (margin overflows, clipped equations/tables, illegible tiny fonts, overlapping labels/legends, "
    "awkward page breaks) — NEVER police color aesthetics.\n"
    "4. Execution Mode: In default Two-Phase mode, present a prioritized Macro Plan for author approval before "
    "editing `.tex`, then proceed to paragraph-level `asr draft` + `asr audit --context`. In explicit `auto` mode, "
    "apply macro + micro edits directly and present the final diff."
)


# ---------------------------------------------------------------------------
# Multi-file LaTeX Resolver & Macro Parser
# ---------------------------------------------------------------------------


def _strip_tex_comment(line: str) -> str:
    return _COMMENT_STRIP_RE.sub("", line)


def _resolve_include_path(ref: str, root_dir: Path, current_dir: Path) -> Path | None:
    clean = ref.strip().strip('"').strip("'")
    if not clean:
        return None
    candidates = []
    for base in (root_dir, current_dir):
        p = base / clean
        candidates.append(p)
        if p.suffix == "":
            candidates.append(p.with_suffix(".tex"))
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def _expand_tex_file(
    tex_path: Path,
    *,
    root_dir: Path,
    default_region: str,
    visited: set[Path],
    files_scanned: list[str],
    missing_includes: list[str],
    state: dict[str, Any],
) -> list[SourceLine]:
    resolved = tex_path.resolve()
    if resolved in visited:
        return []
    visited.add(resolved)
    try:
        rel_name = str(resolved.relative_to(root_dir))
    except ValueError:
        rel_name = str(resolved)
    files_scanned.append(rel_name)

    raw_text = resolved.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    out: list[SourceLine] = []

    for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = _strip_tex_comment(raw_line)
        if not line.strip():
            continue

        # Track region transitions for main manuscript and standalone SM files
        if default_region != "supplement":
            if r"\begin{document}" in line and state["region"] == "preamble":
                state["region"] = "main"
            if r"\begin{abstract}" in line:
                state["region"] = "abstract"
            if r"\appendix" in line and not re.search(r"\\appendix[a-zA-Z]", line):
                state["region"] = "appendix"
            cur_region = state["region"]
            if r"\end{abstract}" in line:
                state["region"] = "main"
        else:
            if r"\begin{document}" in line and state["region"] == "preamble":
                state["region"] = "supplement"
            cur_region = state["region"]

        # Recursively expand \input / \include (keep line itself if it also has non-input text)
        inputs = list(_INPUT_RE.finditer(line))
        if inputs:
            non_input = _INPUT_RE.sub("", line).strip()
            if non_input:
                out.append(SourceLine(file=rel_name, line_no=lineno, text=non_input, region=cur_region))
            for m in inputs:
                inc_ref = m.group(1).strip()
                # Skip optional generated status/inventory TeX snippets if missing
                target = _resolve_include_path(inc_ref, root_dir, resolved.parent)
                if target is None:
                    missing_includes.append(f"{rel_name}:{lineno} -> {inc_ref}")
                    continue
                child_region = "supplement" if default_region == "supplement" else state["region"]
                out.extend(
                    _expand_tex_file(
                        target,
                        root_dir=root_dir,
                        default_region=child_region,
                        visited=visited,
                        files_scanned=files_scanned,
                        missing_includes=missing_includes,
                        state=state,
                    )
                )
        else:
            out.append(SourceLine(file=rel_name, line_no=lineno, text=line, region=cur_region))

    return out


def _extract_custom_macros(lines: list[SourceLine]) -> dict[str, str]:
    """Parse 0-arg symbol macros from preamble & macro files."""
    macros: dict[str, str] = {}
    preamble_text = "\n".join(ln.text for ln in lines if ln.region == "preamble")
    # Also scan any included file named *macro* regardless of region
    macro_file_text = "\n".join(ln.text for ln in lines if "macro" in ln.file.lower() and ln.region != "preamble")
    blob = preamble_text + "\n" + macro_file_text

    for pat in (_NEWCOMMAND_RE, _DECLARE_OP_RE, _DEF_RE):
        for m in pat.finditer(blob):
            name = m.group(1)
            if name in _NON_SYMBOL_MACROS or name in _STD_MATH_COMMANDS:
                continue
            # Skip multi-arg macros for _NEWCOMMAND_RE
            if pat is _NEWCOMMAND_RE and m.group(2) and int(m.group(2)) > 0:
                continue
            brace_pos = m.end() - 1
            end_pos = _scan_balanced(blob, brace_pos, "{", "}")
            if end_pos is None:
                continue
            body = blob[brace_pos + 1 : end_pos - 1].strip()
            if not body or len(body) > 120:
                continue
            # Filter pure formatting/layout macros
            if any(k in body for k in (r"\paragraph", r"\section", r"\textcolor", r"\textbf{#", r"\vspace", r"\hspace")):
                continue
            macros[name] = body
    return macros


# ---------------------------------------------------------------------------
# Layer A: Symbols, Acronyms, and Two-Category Jargon Census
# ---------------------------------------------------------------------------


def _extract_braced_arg(text: str, start_brace: int) -> tuple[str, int] | None:
    end = _scan_balanced(text, start_brace, "{", "}")
    if end is None:
        return None
    return text[start_brace + 1 : end - 1], end


def _extract_symbols_from_math(math_tex: str, custom_macros: dict[str, str]) -> list[str]:
    """Extract high-signal domain math symbols while ignoring standard LaTeX commands & loop dummies."""
    inner = math_tex.strip()
    if inner.startswith("$$") and inner.endswith("$$"):
        inner = inner[2:-2]
    elif inner.startswith("$") and inner.endswith("$"):
        inner = inner[1:-1]
    elif inner.startswith(r"\[") and inner.endswith(r"\]"):
        inner = inner[2:-2]
    elif inner.startswith(r"\(") and inner.endswith(r"\)"):
        inner = inner[2:-2]
    else:
        inner = re.sub(r"^\\begin\{[^}]+\}|\\end\{[^}]+\}$", "", inner).strip()

    # Strip \label{...} and \text{...}
    inner = re.sub(r"\\label\{[^}]*\}", " ", inner)
    inner = re.sub(r"\\(?:text|textrm|textbf|textit|mbox)\{[^{}]*\}", " ", inner)

    # Identify obvious dummy summation/product variables (e.g. \sum_{j\in \mathbb{Z}}, \prod_k)
    dummies: set[str] = set()
    for dm in re.finditer(r"\\(?:sum|prod|bigoplus|bigotimes|bigcup|bigcap)_\{?\s*([a-zA-Z])(?:\b|[=\\,\s])", inner):
        dummies.add(dm.group(1))

    syms: list[str] = []

    # 1. Zero-arg custom symbol macros defined in preamble/macros.tex
    for cm in re.findall(r"\\[A-Za-z@]+", inner):
        if cm in custom_macros:
            syms.append(cm)

    # 2. Decorated math fonts (\mathbb{...}, \mathcal{...}, \mathfrak{...})
    for fm in re.finditer(r"\\(?:mathbb|mathcal|mathfrak)\s*(?:\{([^{}]{1,12})\}|([A-Za-z]))", inner):
        arg = fm.group(1) or fm.group(2)
        cmd = fm.group(0).split("{")[0].strip()
        if not cmd.endswith("}"):
            syms.append(f"{cmd}{{{arg}}}")

    # 3. Tracked Greek letters
    for gm in re.findall(r"\\[A-Za-z]+", inner):
        if gm in _TRACKED_GREEK:
            syms.append(gm)

    # 4. Uppercase single-letter physics symbols (e.g. H, G, B, M, L, N, C, W_g, T_r)
    # Remove LaTeX command names first so letters inside \mathcal don't double-count
    no_cmds = re.sub(r"\\[A-Za-z@]+", " ", inner)
    for lm in re.finditer(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", no_cmds):
        ch = lm.group(1)
        if ch in dummies or ch in {"D"}:  # 'D' often appears in 1D/2D or mathrm{D}
            continue
        syms.append(ch)

    return list(dict.fromkeys(syms))


def _scan_symbols(
    lines: list[SourceLine],
    custom_macros: dict[str, str],
    caption_line_keys: set[tuple[str, int]],
    known_symbols: set[str],
) -> tuple[list[SymbolFinding], list[str]]:
    """Track every candidate symbol's first Abstract & Main occurrence and definition cues."""
    # Track symbol -> metadata
    info: dict[str, dict[str, Any]] = {}
    # Keep rolling previous line text per file for ±1 line definition cue context
    prev_text_by_file: dict[str, str] = {}

    for idx, ln in enumerate(lines):
        if ln.region not in ("abstract", "main"):
            continue
        next_text = lines[idx + 1].text if idx + 1 < len(lines) and lines[idx + 1].file == ln.file else ""
        prev_text = prev_text_by_file.get(ln.file, "")
        prev_text_by_file[ln.file] = ln.text

        # Find all math spans on this line using masker
        mres = mask_text(ln.text, mask_numbers=False, preserve_comments=False)
        math_entries = [(ph, tex) for ph, tex in mres.mapping.items() if ph.startswith(("<MATH_", "<DMATH_"))]
        if not math_entries:
            continue

        # Detect which placeholders sit inside parentheses on this line
        paren_phs: set[str] = set()
        for pm in re.finditer(r"\(([^()]+)\)", mres.masked):
            for ph in PLACEHOLDER_RE.findall(pm.group(1)):
                pass
            for phm in PLACEHOLDER_RE.finditer(pm.group(1)):
                paren_phs.add(phm.group(0))

        is_caption = (ln.file, ln.line_no) in caption_line_keys
        loc = f"{ln.file}:{ln.line_no}"
        prev_clean = prev_text.rstrip()
        cur_clean = ln.text.rstrip()
        next_clean = next_text.lstrip()
        prev_piece = "" if prev_clean.endswith((".", "!", "?")) else prev_clean[-80:]
        next_piece = (
            next_clean[:80]
            if (
                not cur_clean.endswith((".", "!", "?"))
                or re.match(r"^(?:where|here|denoting)\b", next_clean, re.IGNORECASE)
            )
            else ""
        )
        local_window = f"{prev_piece} {ln.text} {next_piece}"
        has_explicit_cue = bool(_EXPLICIT_DEF_CUE_RE.search(local_window))

        for ph, tex in math_entries:
            syms = _extract_symbols_from_math(tex, custom_macros)
            in_paren = ph in paren_phs
            ph_pos = mres.masked.find(ph)
            before_ph = mres.masked[max(0, ph_pos - 40) : ph_pos] if ph_pos >= 0 else ""
            has_role_before = bool(_ROLE_NOUN_BEFORE_RE.search(before_ph.rstrip(" ~")))

            # Check whether this math span is an explicit assignment `LHS = ...` / `:=` / `\equiv`
            eq_lhs = ""
            m_eq = re.search(r"(=|:=|\\equiv|\\coloneqq)", tex)
            if m_eq:
                eq_lhs = tex[: m_eq.start()]

            for sym in syms:
                sym_is_lhs = bool(eq_lhs and sym in eq_lhs)
                sym_defined_here = has_explicit_cue or has_role_before or sym_is_lhs
                rec = info.setdefault(
                    sym,
                    {
                        "first_abstract": None,
                        "first_main": None,
                        "occurrences_main": 0,
                        "defined_nearby": False,
                        "first_main_in_parenthetical": False,
                        "first_main_in_caption": False,
                    },
                )
                if ln.region == "abstract":
                    if rec["first_abstract"] is None:
                        rec["first_abstract"] = loc
                else:
                    rec["occurrences_main"] += 1
                    if rec["first_main"] is None:
                        rec["first_main"] = loc
                        rec["first_main_in_parenthetical"] = in_paren
                        rec["first_main_in_caption"] = is_caption
                        if sym_defined_here and not in_paren and not is_caption:
                            rec["defined_nearby"] = True
                    elif (
                        not rec["defined_nearby"]
                        and rec["occurrences_main"] <= 2
                        and sym_defined_here
                        and not in_paren
                    ):
                        # Allow immediate follow-up sentence defining the symbol right after display eq
                        if not rec["first_main_in_parenthetical"] and not rec["first_main_in_caption"]:
                            rec["defined_nearby"] = True

    suspects: list[SymbolFinding] = []
    defined: list[str] = []
    norm_known = {s.strip() for s in known_symbols}

    for sym, rec in sorted(info.items(), key=lambda kv: (-kv[1]["occurrences_main"], kv[0])):
        if sym in norm_known:
            defined.append(sym)
            continue
        if rec["first_main"] is None:
            continue
        reason: str | None = None
        if rec["first_main_in_caption"]:
            reason = "first appears in figure caption before main-text definition"
        elif rec["first_main_in_parenthetical"]:
            reason = "first introduced inside a parenthetical aside rather than explicit main-text prose"
        elif not rec["defined_nearby"]:
            reason = "no clear definition cue near first main-text appearance"

        if reason is not None:
            suspects.append(
                SymbolFinding(
                    symbol=sym,
                    is_custom_macro=(sym in custom_macros),
                    macro_expansion=custom_macros.get(sym),
                    first_abstract=rec["first_abstract"],
                    first_main=rec["first_main"],
                    occurrences_main=rec["occurrences_main"],
                    defined_nearby=rec["defined_nearby"],
                    first_main_in_parenthetical=rec["first_main_in_parenthetical"],
                    first_main_in_caption=rec["first_main_in_caption"],
                    suspect_reason=reason,
                )
            )
        else:
            defined.append(sym)

    return suspects[:40], defined


_ANNOTATION_MACRO_RE = re.compile(
    r"\\(?:status|pending|origpending|todo|fixme|note|comment|texttt|path|url|declareexternalref)\*?\s*\{"
)


def _strip_draft_annotations(text: str) -> str:
    """Remove balanced-brace draft status/TODO/code-filename macros before prose analysis."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _ANNOTATION_MACRO_RE.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        end = _scan_balanced(text, m.end() - 1, "{", "}")
        if end is None:
            pos = m.end()
        else:
            # Consume additional adjacent brace arguments (e.g. \status{id}{P2}{refs}{core})
            while end < n and text[end] == "{":
                next_end = _scan_balanced(text, end, "{", "}")
                if next_end is None:
                    break
                end = next_end
            out.append(" ")
            pos = end
    return "".join(out)


def _iter_lines_with_math_state(lines: list[SourceLine]) -> list[tuple[SourceLine, bool]]:
    """Pair each `SourceLine` with whether it sits inside a multi-line display-math block."""
    out: list[tuple[SourceLine, bool]] = []
    in_env = False
    in_bracket = False
    prev_file: str | None = None

    for ln in lines:
        if ln.file != prev_file:
            in_env = False
            in_bracket = False
            prev_file = ln.file

        has_env_begin = bool(_DISPLAY_MATH_BEGIN_RE.search(ln.text))
        has_env_end = bool(_DISPLAY_MATH_END_RE.search(ln.text))
        has_brk_begin = r"\[" in ln.text
        has_brk_end = r"\]" in ln.text

        if in_env:
            out.append((ln, True))
            if has_env_end:
                in_env = False
        elif in_bracket:
            out.append((ln, True))
            if has_brk_end:
                in_bracket = False
        elif has_env_begin and not has_env_end:
            out.append((ln, True))
            in_env = True
        elif has_brk_begin and not has_brk_end:
            out.append((ln, True))
            in_bracket = True
        else:
            out.append((ln, False))

    return out


def _scan_acronyms(
    lines: list[SourceLine],
    rules: ProjectRules | None,
) -> tuple[list[AcronymFinding], list[str]]:
    """Track acronyms across Abstract, Main Text (reset independent of Abstract), and SM/Appendix."""
    exempt = set(COMMON_PHYSICS_ACRONYMS)
    if rules:
        exempt |= set(rules.known_acronyms)

    exp_abs: set[str] = set()
    exp_main: dict[str, str] = {}
    exp_sm: dict[str, str] = {}
    first_main: dict[str, str] = {}
    first_sm: dict[str, str] = {}
    counts_main: Counter[str] = Counter()
    counts_sm: Counter[str] = Counter()

    for ln, in_dm in _iter_lines_with_math_state(lines):
        if ln.region not in ("abstract", "main", "appendix", "supplement") or in_dm:
            continue
        cleaned_line = _strip_draft_annotations(ln.text)
        mres = mask_text(cleaned_line, mask_numbers=True, preserve_comments=False)
        prose = PLACEHOLDER_RE.sub(" PH ", mres.masked)
        loc = f"{ln.file}:{ln.line_no}"

        for dm in _ACRONYM_DEF_RE.finditer(prose):
            acr = dm.group(1)
            if ln.region == "abstract":
                exp_abs.add(acr)
            elif ln.region == "main":
                if acr not in exp_main:
                    exp_main[acr] = loc
            else:
                if acr not in exp_sm:
                    exp_sm[acr] = loc

        if ln.region == "main":
            for um in _ACRONYM_USE_RE.finditer(prose):
                acr = um.group(1)
                if acr == "PH" or acr.isdigit():
                    continue
                counts_main[acr] += 1
                if acr not in first_main:
                    first_main[acr] = loc
        elif ln.region in ("appendix", "supplement"):
            for um in _ACRONYM_USE_RE.finditer(prose):
                acr = um.group(1)
                if acr == "PH" or acr.isdigit():
                    continue
                counts_sm[acr] += 1
                if acr not in first_sm:
                    first_sm[acr] = loc

    findings: list[AcronymFinding] = []
    known: set[str] = set(rules.known_acronyms if rules else [])
    known.update(exp_sm.keys())

    for acr, cnt in sorted(counts_main.items()):
        in_main_exp = acr in exp_main
        in_abs_exp = acr in exp_abs
        in_sm_exp = acr in exp_sm
        if in_main_exp:
            known.add(acr)
        if acr in exempt:
            continue
        if not in_main_exp:
            findings.append(
                AcronymFinding(
                    acronym=acr,
                    expanded_in_abstract=in_abs_exp,
                    expanded_in_main=False,
                    first_main=first_main.get(acr),
                    occurrences_main=cnt,
                    issue="unexpanded_in_main",
                    expanded_in_sm=in_sm_exp,
                    first_sm=first_sm.get(acr),
                    occurrences_sm=counts_sm.get(acr, 0),
                )
            )
        elif cnt <= 1:
            findings.append(
                AcronymFinding(
                    acronym=acr,
                    expanded_in_abstract=in_abs_exp,
                    expanded_in_main=True,
                    first_main=first_main.get(acr),
                    occurrences_main=cnt,
                    issue="one_off_acronym",
                    expanded_in_sm=in_sm_exp,
                    first_sm=first_sm.get(acr),
                    occurrences_sm=counts_sm.get(acr, 0),
                )
            )

    # Also track unexpanded acronyms appearing only in Appendix / Supplemental Material
    for acr, cnt_sm in sorted(counts_sm.items()):
        if acr in counts_main or acr in exempt or acr in exp_main or acr in exp_sm:
            continue
        findings.append(
            AcronymFinding(
                acronym=acr,
                expanded_in_abstract=(acr in exp_abs),
                expanded_in_main=False,
                first_main=None,
                occurrences_main=0,
                issue="unexpanded_in_sm",
                expanded_in_sm=False,
                first_sm=first_sm.get(acr),
                occurrences_sm=cnt_sm,
            )
        )

    return findings, sorted(known)


def _scan_jargon_and_rules(
    lines: list[SourceLine],
    rules: ProjectRules | None,
) -> list[JargonFinding]:
    """Build whole-paper jargon census (Main + Abstract + Appendix + SM) + optional `.asr-rules.yaml` hits."""
    # First collect explicitly defined prose terms (\emph{...}, ``...'', called ...) across all body regions
    defined_terms_lower: set[str] = set()
    for ln in lines:
        if ln.region not in ("abstract", "main", "appendix", "supplement"):
            continue
        for m in _EXPLICIT_TERM_DEF_CUES_RE.finditer(ln.text):
            val = next((g for g in m.groups() if g), "")
            if val:
                defined_terms_lower.add(re.sub(r"\s+", " ", val.strip().lower()))

    vague_locs: dict[str, list[str]] = defaultdict(list)
    vague_msg: dict[str, str] = {}
    compound_locs: dict[str, list[str]] = defaultdict(list)
    non_acad_locs: dict[str, list[str]] = defaultdict(list)
    non_acad_msg: dict[str, str] = {}
    shorthand_locs: dict[str, list[str]] = defaultdict(list)
    banned_locs: dict[str, list[str]] = defaultdict(list)
    pref_locs: dict[str, list[str]] = defaultdict(list)

    allowed_compounds = set(rules.allowed_compounds) if rules else set()
    allowed_jargon = {j.strip() for j in (rules.allowed_jargon if rules else []) if j.strip()}
    shorthand_exempt = set(COMMON_PHYSICS_ACRONYMS) | allowed_jargon
    if rules:
        shorthand_exempt |= set(rules.known_acronyms)
    banned_pats = [(p, _phrase_pattern(p)) for p in (rules.banned_phrases if rules else [])]
    pref_pats = [(old, new, _phrase_pattern(old)) for old, new in (rules.preferred_terms.items() if rules else [])]

    for ln, in_dm in _iter_lines_with_math_state(lines):
        if ln.region not in ("abstract", "main", "appendix", "supplement"):
            continue
        cleaned_line = _strip_draft_annotations(ln.text)
        loc = f"{ln.file}:{ln.line_no}"

        if in_dm:
            # Inside multi-line display math, only inspect math text wrappers (e.g. \mathrm{top4})
            for tok in find_internal_shorthands("", exempt=shorthand_exempt, raw_math_items=[cleaned_line]):
                shorthand_locs[tok].append(loc)
            continue

        mres = mask_text(cleaned_line, mask_numbers=True, preserve_comments=False)
        prose = PLACEHOLDER_RE.sub(" PH ", mres.masked)
        raw_math_items = [v for k, v in mres.mapping.items() if k.startswith(("<MATH_", "<DMATH_"))]

        # 1. Semantically vague AI metaphors
        for _rid, cat, msg, pat in UNIVERSAL_VAGUE_PATTERNS:
            if cat != "vague_metaphor":
                continue
            for m in pat.finditer(prose):
                key = m.group(0).lower()
                vague_locs[key].append(loc)
                vague_msg[key] = msg

        # 2. Syntactically unpackable coined hyphenated compounds
        for tok in find_coined_compounds(prose, allowed_compounds=allowed_compounds):
            compound_locs[tok.lower()].append(loc)

        # 3. R12: Non-academic CS/ML/audit-harness/engineering jargon
        for _rid, _cat, msg, pat in NON_ACADEMIC_JARGON_PATTERNS:
            for m in pat.finditer(prose):
                if _is_jargon_exempt(m.group(0), allowed_jargon):
                    continue
                key = m.group(0).lower()
                non_acad_locs[key].append(loc)
                non_acad_msg[key] = msg

        # 4. R13: Internal script/table/code shorthand identifiers
        for tok in find_internal_shorthands(prose, exempt=shorthand_exempt, raw_math_items=raw_math_items):
            shorthand_locs[tok].append(loc)

        # 5. Project rulebook hits
        for phrase, pat in banned_pats:
            if pat.search(prose):
                banned_locs[phrase].append(loc)
        for old_t, _new_t, pat in pref_pats:
            if pat.search(prose):
                pref_locs[old_t].append(loc)

    findings: list[JargonFinding] = []
    for term, locs in sorted(non_acad_locs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        is_def = any(term in dt for dt in defined_terms_lower)
        findings.append(
            JargonFinding(
                term=term,
                category="non_academic_jargon",
                count=len(locs),
                defined_in_paper=is_def,
                locations=list(dict.fromkeys(locs))[:6],
                suggestion=non_acad_msg[term],
            )
        )

    for term, locs in sorted(shorthand_locs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        findings.append(
            JargonFinding(
                term=term,
                category="internal_shorthand",
                count=len(locs),
                defined_in_paper=False,
                locations=list(dict.fromkeys(locs))[:6],
                suggestion=(
                    f"Internal script/table identifier '{term}' — replace with a descriptive physical name "
                    "or standard mathematical symbol (or whitelist via `allowed_jargon`)."
                ),
            )
        )

    for term, locs in sorted(vague_locs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        is_def = any(term in dt for dt in defined_terms_lower)
        findings.append(
            JargonFinding(
                term=term,
                category="vague_metaphor",
                count=len(locs),
                defined_in_paper=is_def,
                locations=locs[:6],
                suggestion=vague_msg[term],
            )
        )

    for term, locs in sorted(compound_locs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        is_def = any(term in dt for dt in defined_terms_lower)
        if not is_def:  # Focus on undefined coined compounds
            findings.append(
                JargonFinding(
                    term=term,
                    category="unpackable_compound",
                    count=len(locs),
                    defined_in_paper=False,
                    locations=locs[:6],
                    suggestion="Unpack into a natural English prepositional/relative phrase unless standard in your subfield.",
                )
            )

    for phrase, locs in sorted(banned_locs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        findings.append(
            JargonFinding(
                term=phrase,
                category="project_banned",
                count=len(locs),
                defined_in_paper=False,
                locations=locs[:6],
                suggestion=f"Disallowed by project `.asr-rules.yaml`: remove or reframe '{phrase}'.",
            )
        )

    if rules:
        for old_t, locs in sorted(pref_locs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            new_t = rules.preferred_terms[old_t]
            findings.append(
                JargonFinding(
                    term=old_t,
                    category="project_preferred",
                    count=len(locs),
                    defined_in_paper=False,
                    locations=locs[:6],
                    suggestion=f"Replace '{old_t}' with '{new_t}' (from `.asr-rules.yaml`).",
                )
            )

    return findings


def _extract_subscripted_symbols(math_tex: str) -> list[tuple[str, str, str]]:
    """Extract normalized `(base, sub_key, display_term)` tuples for subscripted symbols like `B_m`, `E_7`."""
    inner = math_tex.strip()
    if inner.startswith("$$") and inner.endswith("$$"):
        inner = inner[2:-2]
    elif inner.startswith("$") and inner.endswith("$"):
        inner = inner[1:-1]
    elif inner.startswith(r"\[") and inner.endswith(r"\]"):
        inner = inner[2:-2]
    elif inner.startswith(r"\(") and inner.endswith(r"\)"):
        inner = inner[2:-2]
    else:
        inner = re.sub(r"^\\begin\{[^}]+\}|\\end\{[^}]+\}$", "", inner).strip()

    inner = re.sub(r"\\label\{[^}]*\}", " ", inner)
    inner = re.sub(r"\\(?:text|textrm|textbf|textit|mbox)\{[^{}]*\}", " ", inner)

    found: list[tuple[str, str, str]] = []
    for m in _SUBSCRIPT_SYM_RE.finditer(inner):
        base = m.group(1)
        raw_sub = m.group(2)
        sub_key = raw_sub[1:-1] if (raw_sub.startswith("{") and raw_sub.endswith("}")) else raw_sub
        if not sub_key:
            continue
        term = f"{base}_{sub_key}" if (len(sub_key) == 1 and sub_key.isalnum()) else f"{base}_{{{sub_key}}}"
        found.append((base, sub_key, term))
    return found


def _scan_sm_notation_divergence(
    lines: list[SourceLine],
    caption_line_keys: set[tuple[str, int]],
    known_symbols: set[str],
    allowed_jargon: set[str] | None = None,
) -> list[SmNotationDivergence]:
    """Flag subscripted symbols appearing repeatedly (>=3x) in SM/Appendix with 0 main-text occurrences."""
    has_sm = any(ln.region in ("appendix", "supplement") for ln in lines)
    if not has_sm:
        return []

    main_counts: Counter[tuple[str, str]] = Counter()
    sm_counts: Counter[tuple[str, str]] = Counter()
    sm_locs: dict[tuple[str, str], list[str]] = defaultdict(list)
    sm_terms: dict[tuple[str, str], str] = {}
    sm_defined: dict[tuple[str, str], bool] = defaultdict(bool)

    annotated = _iter_lines_with_math_state(lines)
    prev_text_by_file: dict[str, str] = {}

    for idx, (ln, in_dm) in enumerate(annotated):
        if ln.region not in ("abstract", "main", "appendix", "supplement"):
            continue
        next_text = (
            annotated[idx + 1][0].text
            if idx + 1 < len(annotated) and annotated[idx + 1][0].file == ln.file
            else ""
        )
        prev_text = prev_text_by_file.get(ln.file, "")
        prev_text_by_file[ln.file] = ln.text

        cleaned_line = _strip_draft_annotations(ln.text)
        loc = f"{ln.file}:{ln.line_no}"
        is_caption = (ln.file, ln.line_no) in caption_line_keys

        if in_dm:
            math_entries = [("", cleaned_line)]
            masked_text = ""
            paren_phs: set[str] = set()
        else:
            mres = mask_text(cleaned_line, mask_numbers=False, preserve_comments=False)
            math_entries = [(ph, tex) for ph, tex in mres.mapping.items() if ph.startswith(("<MATH_", "<DMATH_"))]
            if not math_entries:
                continue
            masked_text = mres.masked
            paren_phs = set()
            for pm in re.finditer(r"\(([^()]+)\)", masked_text):
                for phm in PLACEHOLDER_RE.finditer(pm.group(1)):
                    paren_phs.add(phm.group(0))

        prev_clean = prev_text.rstrip()
        cur_clean = ln.text.rstrip()
        next_clean = next_text.lstrip()
        prev_piece = "" if prev_clean.endswith((".", "!", "?")) else prev_clean[-80:]
        next_piece = (
            next_clean[:80]
            if (
                not cur_clean.endswith((".", "!", "?"))
                or re.match(r"^(?:where|here|denoting)\b", next_clean, re.IGNORECASE)
            )
            else ""
        )
        local_window = f"{prev_piece} {ln.text} {next_piece}"
        has_explicit_cue = bool(_EXPLICIT_DEF_CUE_RE.search(local_window))

        for ph, tex in math_entries:
            syms = _extract_subscripted_symbols(tex)
            if not syms:
                continue
            in_paren = bool(ph and ph in paren_phs)
            ph_pos = masked_text.find(ph) if ph else -1
            before_ph = masked_text[max(0, ph_pos - 40) : ph_pos] if ph_pos >= 0 else ""
            has_role_before = bool(_ROLE_NOUN_BEFORE_RE.search(before_ph.rstrip(" ~")))

            eq_lhs = ""
            m_eq = re.search(r"(=|:=|\\equiv|\\coloneqq)", tex)
            if m_eq:
                eq_lhs = tex[: m_eq.start()]

            for base, sub_key, term in syms:
                key = (base, sub_key)
                if ln.region in ("abstract", "main"):
                    main_counts[key] += 1
                else:
                    sm_counts[key] += 1
                    sm_locs[key].append(loc)
                    sm_terms[key] = term
                    if not sm_defined[key] and sm_counts[key] <= 2 and not is_caption and not in_paren:
                        sym_is_lhs = bool(eq_lhs and (term in eq_lhs or f"{base}_{{{sub_key}}}" in eq_lhs))
                        if has_explicit_cue or has_role_before or sym_is_lhs:
                            sm_defined[key] = True

    # Base operators already introduced as generic site-indexed families in main text (e.g. X_j, Z_j, O_j)
    main_site_bases = {b for (b, s), cnt in main_counts.items() if cnt > 0 and s in {"i", "j", "k"}}
    norm_known = {s.strip().strip("$") for s in known_symbols if s.strip()}
    if allowed_jargon:
        norm_known |= {s.strip().strip("$") for s in allowed_jargon if s.strip()}

    divergences: list[SmNotationDivergence] = []
    for (base, sub_key), cnt_sm in sm_counts.items():
        if main_counts[(base, sub_key)] > 0 or cnt_sm < 3:
            continue
        if base in main_site_bases and (sub_key in {"i", "j", "k", "l", "n"} or sub_key.isdigit()):
            continue
        term = sm_terms[(base, sub_key)]
        if term in norm_known:
            continue
        is_def = bool(sm_defined[(base, sub_key)])
        if is_def:
            suggestion = (
                f"Main↔SM notation sync check: SM/Appendix uses '${term}$' {cnt_sm} times while main text "
                "never uses it — verify whether main text uses a different symbol for this quantity."
            )
        else:
            suggestion = (
                f"SM/Appendix uses '${term}$' {cnt_sm} times with 0 main-text occurrences and no clear local "
                "definition — define explicitly on first SM use or align notation with main text."
            )
        divergences.append(
            SmNotationDivergence(
                term=term,
                count_sm=cnt_sm,
                count_main=0,
                defined_in_sm=is_def,
                locations=list(dict.fromkeys(sm_locs[(base, sub_key)]))[:6],
                suggestion=suggestion,
            )
        )

    divergences.sort(key=lambda d: (d.defined_in_sm, -d.count_sm, d.term))
    return divergences[:60]


# ---------------------------------------------------------------------------
# Layer B: Structure & Supplemental Material X-Ray
# ---------------------------------------------------------------------------


def _scan_structure(lines: list[SourceLine]) -> tuple[list[SectionNode], dict[str, Any], list[str], dict[str, int]]:
    sections: list[SectionNode] = []
    current: SectionNode | None = None
    region_words: Counter[str] = Counter()
    main_words_so_far = 0
    first_theorem_offset: int | None = None
    first_theorem_loc: str | None = None
    sm_ref_count = 0

    for ln in lines:
        if ln.region == "preamble":
            continue
        mres = mask_text(ln.text, mask_numbers=True, preserve_comments=False)
        prose = PLACEHOLDER_RE.sub(" ", mres.masked)
        wc = len(re.findall(r"[A-Za-z0-9]+", prose))
        region_words[ln.region] += wc

        if ln.region == "main":
            sm_ref_count += len(_SM_REF_RE.findall(ln.text))

        # Section headings
        hm = _SECTION_HEAD_RE.search(ln.text)
        if hm:
            cmd = hm.group(1)
            extracted = _extract_braced_arg(ln.text, hm.end() - 1)
            title = extracted[0].strip() if extracted else ""
            node = SectionNode(
                level=_SECTION_CMDS[cmd],
                title=title,
                file=ln.file,
                line_no=ln.line_no,
                region=ln.region,
            )
            sections.append(node)
            current = node

        eq_cnt = len(re.findall(r"\\begin\{(?:equation|align|gather|multline)\*?\}", ln.text))
        thm_cnt = len(_THEOREM_ENV_RE.findall(ln.text))
        def_cnt = len(_DEFINITION_ENV_RE.findall(ln.text))

        if ln.region == "main":
            if first_theorem_offset is None and (
                thm_cnt > 0
                or (
                    hm is not None
                    and re.search(r"\b(?:main\s+result|theorem|main\s+theorem|classification)\b", current.title if current else "", re.IGNORECASE)
                )
            ):
                first_theorem_offset = main_words_so_far
                first_theorem_loc = f"{ln.file}:{ln.line_no}"
            main_words_so_far += wc

        if current is not None:
            current.word_count += wc
            current.equation_count += eq_cnt
            current.theorem_count += thm_cnt
            current.definition_count += def_cnt

    main_secs = [s for s in sections if s.region == "main"]
    sm_secs = [s for s in sections if s.region in ("appendix", "supplement")]
    sm_max_depth = max((s.level for s in sm_secs), default=0)

    alerts: list[str] = []
    if first_theorem_offset is not None and first_theorem_offset > 1200:
        alerts.append(
            f"BURIED_MAIN_RESULT: First main theorem/result appears after ~{first_theorem_offset} words "
            f"of main text ({first_theorem_loc}) — consider surfacing a concrete example or Theorem 1 earlier."
        )
    for sec in main_secs:
        if sec.definition_count >= 3 and sec.theorem_count == 0 and sec.word_count > 400:
            alerts.append(
                f"FORMALISM_WALL: Section '{sec.title}' ({sec.file}:{sec.line_no}) has "
                f"{sec.definition_count} formal definitions and 0 theorems — check physical motivation and examples."
            )
    if len(sm_secs) >= 16 or sm_max_depth >= 3:
        alerts.append(
            f"SM_TOC_BLOAT: Appendix/Supplemental Material has {len(sm_secs)} headings (max depth {sm_max_depth}) — "
            "consider merging fragmented subsections and flattening the TOC."
        )
    if sm_ref_count >= 10:
        alerts.append(
            f"HEAVY_SM_DEPENDENCE: Main text cites Supplemental Material {sm_ref_count} times — "
            "verify the main text reads self-contained without forcing referees into the SM."
        )

    summary = {
        "main_section_count": len(main_secs),
        "sm_and_appendix_heading_count": len(sm_secs),
        "sm_max_nesting_depth": sm_max_depth,
        "words_before_first_theorem": first_theorem_offset,
        "first_theorem_location": first_theorem_loc,
        "main_text_sm_reference_count": sm_ref_count,
    }
    return sections, summary, alerts, dict(region_words)


# ---------------------------------------------------------------------------
# Layer C: Figure Captions & Visual Asset Inventory (Pure Readability)
# ---------------------------------------------------------------------------


def _resolve_graphic_file(ref: str, root_dir: Path) -> Path | None:
    clean = ref.strip()
    if not clean:
        return None
    p = root_dir / clean
    if p.is_file():
        return p.resolve()
    if p.suffix == "":
        for ext in (".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg"):
            cand = p.with_suffix(ext)
            if cand.is_file():
                return cand.resolve()
    return None


def _scan_figures(
    lines: list[SourceLine],
    root_dir: Path,
    main_tex: Path,
    suspect_symbols: list[SymbolFinding],
    known_acronyms: set[str],
    custom_macros: dict[str, str],
) -> tuple[list[FigureFinding], set[tuple[str, int]], dict[str, Any]]:
    # Rebuild per-file text to match multi-line figure environments accurately
    by_file: dict[str, list[SourceLine]] = defaultdict(list)
    for ln in lines:
        if ln.region != "preamble":
            by_file[ln.file].append(ln)

    figures: list[FigureFinding] = []
    caption_line_keys: set[tuple[str, int]] = set()
    suspect_sym_set = {s.symbol for s in suspect_symbols}
    all_subfig_styles: set[str] = set()

    for fname, flines in by_file.items():
        joined = "\n".join(ln.text for ln in flines)
        line_starts: list[tuple[int, int]] = []
        offset = 0
        for ln in flines:
            line_starts.append((offset, ln.line_no))
            offset += len(ln.text) + 1

        def _pos_to_lineno(pos: int) -> int:
            res = flines[0].line_no
            for start_off, lno in line_starts:
                if start_off <= pos:
                    res = lno
                else:
                    break
            return res

        for fm in _FIG_ENV_RE.finditer(joined):
            body = fm.group(2)
            fig_lineno = _pos_to_lineno(fm.start())

            lbl_m = _LABEL_RE.search(body)
            label = lbl_m.group(1).strip() if lbl_m else None

            # Extract \caption{...} (with optional short caption [...])
            cap_text = ""
            cap_m = re.search(r"\\caption(?:\[[^\]]*\])?\s*\{", body)
            if cap_m:
                extracted = _extract_braced_arg(body, cap_m.end() - 1)
                if extracted:
                    cap_text = extracted[0].strip()
                    cap_start = fm.start(2) + cap_m.start()
                    cap_end = fm.start(2) + extracted[1]
                    for start_off, lno in line_starts:
                        if cap_start <= start_off <= cap_end:
                            caption_line_keys.add((fname, lno))

            imgs: list[str] = []
            missing_imgs: list[str] = []
            for im in _INCLUDEGRAPHICS_RE.finditer(body):
                iref = im.group(1).strip()
                resolved = _resolve_graphic_file(iref, root_dir)
                if resolved is not None:
                    imgs.append(str(resolved))
                else:
                    missing_imgs.append(iref)

            styles_here: list[str] = []
            if _SUBFIG_PAREN_RE.search(cap_text):
                styles_here.append("(a)")
                all_subfig_styles.add("(a)")
            if _SUBFIG_HALF_RE.search(cap_text):
                styles_here.append("a)")
                all_subfig_styles.add("a)")

            cap_issues: list[str] = []
            if not cap_text:
                cap_issues.append("Figure has empty or missing \\caption{}.")
            if len(styles_here) > 1:
                cap_issues.append(f"Mixed subfigure label styles inside same caption: {', '.join(styles_here)}.")
            if missing_imgs:
                cap_issues.append(f"Unresolved \\includegraphics asset(s): {', '.join(missing_imgs)}.")

            # Check if caption contains unexpanded uncommon acronyms or suspect undefined math symbols
            if cap_text:
                mres = mask_text(_strip_draft_annotations(cap_text), mask_numbers=True, preserve_comments=False)
                cap_prose = PLACEHOLDER_RE.sub(" PH ", mres.masked)
                cap_def_acrs = set(_ACRONYM_DEF_RE.findall(cap_prose))
                cap_acrs = {
                    a for a in _ACRONYM_USE_RE.findall(cap_prose)
                    if a != "PH" and a not in COMMON_PHYSICS_ACRONYMS and a not in known_acronyms and a not in cap_def_acrs
                }
                if cap_acrs:
                    cap_issues.append(f"Caption uses unexpanded acronym(s): {', '.join(sorted(cap_acrs))}.")
                cap_math_syms: set[str] = set()
                for ph, tex in mres.mapping.items():
                    if ph.startswith(("<MATH_", "<DMATH_")):
                        cap_math_syms.update(_extract_symbols_from_math(tex, custom_macros))
                cap_undef_syms = sorted(s for s in suspect_sym_set if s in cap_math_syms)
                if cap_undef_syms:
                    cap_issues.append(
                        f"Caption uses suspect undefined symbol(s): {', '.join(cap_undef_syms[:5])} — ensure caption is self-contained."
                    )

            figures.append(
                FigureFinding(
                    label=label,
                    file=fname,
                    line_no=fig_lineno,
                    caption_preview=re.sub(r"\s+", " ", cap_text)[:160],
                    image_paths=imgs,
                    missing_images=missing_imgs,
                    subfigure_styles=styles_here,
                    caption_issues=cap_issues,
                )
            )

    # Check compiled PDF & renderer availability for multimodal visual/typesetting review
    pdf_candidates = []
    default_pdf = main_tex.with_suffix(".pdf")
    if default_pdf.is_file():
        pdf_candidates.append(str(default_pdf.resolve()))
    for p in sorted(root_dir.glob("*.pdf")):
        ps = str(p.resolve())
        if ps not in pdf_candidates:
            pdf_candidates.append(ps)

    renderer_name, renderer_target = detect_pdf_renderer()
    readiness = {
        "compiled_pdfs": pdf_candidates[:6],
        "pdf_renderer_backend": renderer_name,
        "pdf_renderer_target": renderer_target,
        "figure_count": len(figures),
        "inconsistent_subfigure_styles_across_paper": len(all_subfig_styles) > 1,
        "subfigure_styles_seen": sorted(all_subfig_styles),
        "visual_review_focus": (
            "Pure readability & typesetting ONLY: check equation margin overflows, clipped tables/floats, "
            "illegible small font sizes, overlapping text/legends, and awkward page breaks. "
            "Do NOT police color palettes or aesthetics."
        ),
    }
    return figures, caption_line_keys, readiness


# ---------------------------------------------------------------------------
# Public API: scan_paper
# ---------------------------------------------------------------------------


def scan_paper(
    main_tex: Path | str,
    *,
    sm_tex: Path | str | None = None,
    rules_path: Path | str | None = None,
) -> tuple[PaperScanReport, ProjectRules | None]:
    """Deterministically scan a multi-file LaTeX manuscript across Layers A, B, and C."""
    main_path = Path(main_tex).resolve()
    if not main_path.is_file():
        raise FileNotFoundError(f"Main LaTeX file not found: {main_path}")
    root_dir = main_path.parent

    # Auto-discover or explicitly load optional `.asr-rules.yaml`
    effective_rules: ProjectRules | None = None
    resolved_rules_path: str | None = None
    if rules_path is not None:
        effective_rules = load_project_rules(rules_path)
        resolved_rules_path = effective_rules.source_path
    else:
        found_rules = find_project_rules(root_dir)
        if found_rules is not None:
            effective_rules = load_project_rules(found_rules)
            resolved_rules_path = effective_rules.source_path

    visited: set[Path] = set()
    files_scanned: list[str] = []
    missing_includes: list[str] = []
    state: dict[str, Any] = {"region": "preamble"}

    lines = _expand_tex_file(
        main_path,
        root_dir=root_dir,
        default_region="main",
        visited=visited,
        files_scanned=files_scanned,
        missing_includes=missing_includes,
        state=state,
    )

    sm_resolved: str | None = None
    if sm_tex is not None:
        sm_path = Path(sm_tex).resolve()
        if not sm_path.is_file():
            raise FileNotFoundError(f"Supplemental Material LaTeX file not found: {sm_path}")
        sm_resolved = str(sm_path)
        sm_raw = sm_path.read_text(encoding="utf-8-sig", errors="replace")
        sm_state: dict[str, Any] = {
            "region": "preamble" if r"\begin{document}" in sm_raw else "supplement"
        }
        lines.extend(
            _expand_tex_file(
                sm_path,
                root_dir=sm_path.parent,
                default_region="supplement",
                visited=visited,
                files_scanned=files_scanned,
                missing_includes=missing_includes,
                state=sm_state,
            )
        )

    custom_macros = _extract_custom_macros(lines)
    sections, struct_summary, struct_alerts, word_counts = _scan_structure(lines)
    acronym_issues, known_acronyms = _scan_acronyms(lines, effective_rules)

    # First pass figure scan to collect caption line coordinates before symbol audit
    _, caption_line_keys, _ = _scan_figures(lines, root_dir, main_path, [], set(known_acronyms), custom_macros)
    known_syms = set(effective_rules.known_symbols) if effective_rules else set()
    allowed_jargon = set(effective_rules.allowed_jargon) if effective_rules else set()
    suspect_symbols, defined_symbols = _scan_symbols(lines, custom_macros, caption_line_keys, known_syms)

    # Second pass figure scan with suspect symbols populated for caption self-containment checks
    figures, _, visual_readiness = _scan_figures(
        lines, root_dir, main_path, suspect_symbols, set(known_acronyms), custom_macros
    )
    jargon_findings = _scan_jargon_and_rules(lines, effective_rules)
    sm_notation_divergences = _scan_sm_notation_divergence(
        lines, caption_line_keys, known_syms, allowed_jargon
    )

    if visual_readiness["inconsistent_subfigure_styles_across_paper"]:
        struct_alerts.append(
            f"SUBFIGURE_STYLE_MISMATCH: Captions mix subfigure label styles "
            f"({', '.join(visual_readiness['subfigure_styles_seen'])}) — unify across the paper."
        )

    report = PaperScanReport(
        main_tex=str(main_path),
        sm_tex=sm_resolved,
        rules_path=resolved_rules_path,
        files_scanned=files_scanned,
        missing_includes=missing_includes,
        custom_macros=custom_macros,
        suspect_undefined_symbols=suspect_symbols,
        defined_symbols=defined_symbols,
        acronym_issues=acronym_issues,
        known_acronyms=known_acronyms,
        jargon_findings=jargon_findings,
        sm_notation_divergences=sm_notation_divergences,
        sections=sections,
        structure_summary=struct_summary,
        structure_alerts=struct_alerts,
        figures=figures,
        visual_review_readiness=visual_readiness,
        total_word_counts=word_counts,
        macro_review_protocol=MACRO_REVIEW_PROTOCOL,
    )
    return report, effective_rules
