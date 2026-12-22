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
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from asr.glossary_audit import audit_terminology_and_domain
from asr.manuscript_audits import (
    _collapse_ws,
    audit_crossref_style_uniformity,
    audit_figure_forward_spoilers,
    audit_hygiene_observations,
    audit_notation_ergonomics,
    audit_progressive_disclosure,
    audit_sm_structure,
)
from asr.masker import PLACEHOLDER_RE, _scan_balanced, mask_text
from asr.mentor_lint import (
    COMMON_PHYSICS_ACRONYMS,
    NON_ACADEMIC_JARGON_PATTERNS,
    UNIVERSAL_VAGUE_PATTERNS,
    VALID_LINT_PROFILES,
    _is_jargon_exempt,
    _phrase_pattern,
    analyze_sentence_load,
    compute_concept_density,
    count_prose_parentheticals,
    find_coined_compounds,
    find_internal_shorthands,
    split_prose_sentences_for_lint,
)
from asr.pdf_render import (
    check_pdf_caption_sync,
    detect_pdf_renderer,
    expand_symbol_aliases,
    extract_pdf_text_info,
    flatten_latex_for_sync,
)
from asr.reader_locators import audit_reader_path, build_skim_view
from asr.rules import (
    DEFAULT_MAIN_SYMBOL_DECAY_SECTIONS,
    DEFAULT_MAIN_SYMBOL_DECAY_WORDS,
    DEFAULT_SM_SYMBOL_DECAY_WORDS,
    STANDARD_HYPHEN_TERMS,
    STANDARD_PHYSICS_PHRASES,
    TRACKED_GREEK_MACROS,
    PaperContext,
    ProjectRules,
    SymbolDecayRules,
    ToneRules,
    _merge_canonical_glossaries,
    _merge_locked_predicates,
    _parse_positive_int,
    _populate_aliases_into_preferred,
    _symbol_base_stem,
    check_abstract_symbol_budget,
    detect_coined_physics_terms,
    extract_local_symbol_tokens,
    extract_prose_symbol_stems,
    find_project_rules,
    load_project_rules,
)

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
        "\\colon", "\\coloneqq", "\\eqqcolon", "\\triangleq",
        "\\langle", "\\rangle", "\\lvert", "\\rvert", "\\lVert", "\\rVert",
        "\\lfloor", "\\rfloor", "\\lceil", "\\rceil", "\\bra", "\\ket", "\\braket",
        "\\lesssim", "\\gtrsim", "\\lessapprox", "\\gtrapprox", "\\nless", "\\ngtr",
        "\\asymp", "\\doteq", "\\nmid", "\\setminus", "\\cup", "\\cap", "\\sqcup",
        "\\wedge", "\\vee", "\\neg", "\\lnot", "\\hookrightarrow", "\\twoheadrightarrow",
        "\\xrightarrow", "\\xleftarrow", "\\impliedby", "\\longmapsto", "\\longrightarrow",
        "\\longleftarrow", "\\longleftrightarrow", "\\Longrightarrow", "\\Longleftarrow",
        "\\Longleftrightarrow", "\\bigm", "\\Bigm", "\\biggm", "\\Biggm", "\\middle",
        "\\vdots", "\\ddots", "\\prime", "\\limits", "\\nolimits", "\\displaystyle",
        "\\textstyle", "\\scriptstyle", "\\scriptscriptstyle", "\\enspace", "\\thinspace",
        "\\hspace", "\\vspace", "\\textnormal", "\\textup", "\\textsf", "\\texttt",
        "\\boldsymbol", "\\bm", "\\mathbbm",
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

# Role noun immediately preceding a math placeholder (e.g. `Hamiltonian $H$`, `unitary $W$`, `length $L$`, `prime $p$`)
_ROLE_NOUN_BEFORE_RE = re.compile(
    r"\b(?:dimension|length|size|span|group|ring|algebra|hamiltonian|polynomial|"
    r"symmetry|duality|state|matrix|chain|lattice|space|index|invariant|parameter|"
    r"variable|exponent|prime|integer|field|gap|defect|sector|charge|phase|"
    r"bond|flux|string|circuit|map|action|profile|rule|order|temperature|energy|"
    r"projector|subspace|manifold|torus|cylinder|generator|constant|"
    r"unitary|operator|isometry|involution|automorphism|homomorphism|isomorphism|"
    r"observable|correlator|tensor|vector|functional|transformation|representation|"
    r"gate|channel|eigenstate|eigenvalue|eigenvector|wavefunction|potential|"
    r"coupling|interaction|density|entropy|fidelity|metric|measure|bound|scale|"
    r"period|momentum|current|spin|qudit|qubit|twist|shift|module|ideal|kernel)\s*$",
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

# v5.6.0 Visibility-lens acronym caps & regexes (redundant redefinition & stacked acronyms)
REDUNDANT_ACRONYM_REDEF_CAP = 25
STACKED_ACRONYMS_CAP = 20

_ACRONYM_PAREN_CAND_RE = re.compile(
    r"\(((?=[A-Z0-9]*[A-Z][A-Z0-9]*[A-Z])[A-Z][A-Z0-9]{1,5})s?\)"
)
_ACRONYM_REDEF_IGNORE: frozenset[str] = frozenset(
    {
        "PH", "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII",
        "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX",
    }
)
_ACRONYM_STOPWORDS: frozenset[str] = frozenset(
    {"of", "the", "and", "for", "in", "on", "to", "with", "a", "an", "by", "from", "at", "as"}
)
_ACRONYM_TRAILING_HEADS: frozenset[str] = frozenset(
    {
        "state", "states", "phase", "phases", "model", "models", "system", "systems",
        "theory", "theories", "effect", "effects", "method", "methods", "limit", "limits",
        "regime", "regimes", "order", "orders", "class", "classes", "flow", "flows",
        "transition", "transitions", "insulator", "insulators", "liquid", "liquids",
        "chain", "chains", "lattice", "lattices", "invariant", "invariants", "duality",
        "dualities", "correspondence", "symmetry", "symmetries", "operator", "operators",
        "problem", "equation", "equations", "approach", "framework", "formalism",
    }
)
_ACRONYM_DIGIT_WORDS: dict[str, tuple[str, ...]] = {
    "1": ("1", "one", "first", "single"),
    "2": ("2", "two", "second", "double"),
    "3": ("3", "three", "third", "triple"),
    "4": ("4", "four", "fourth"),
}
_ACRONYM_HARD_BREAK_RE = re.compile(r"[.;:?!()\[\]—]|---|__ph__")
_INLINE_FMT_UNWRAP_RE = re.compile(
    r"\\(?:emph|textbf|textit|textrm|textsl|textsc|textnormal|textup|textsf|underline)\{([^{}]*)\}"
)
_METADATA_MACRO_STRIP_RE = re.compile(
    r"\\(?:author|affiliation|altaffiliation|address|email|homepage|collaboration|date|"
    r"pacs|keywords|preprint|thanks|bibliography|bibliographystyle|documentclass|usepackage|"
    r"includegraphics|label|ref|eqref|extref|Extref|cref|Cref|autoref|cite|citep|citet|"
    r"onlinecite|url|href|texttt|path|newcommand|renewcommand|providecommand|"
    r"DeclareMathOperator|def|begin|end)\*?(?:\[[^\]]*\])?\s*\{"
)
_TITLE_CMD_RE = re.compile(r"\\title\*?(?:\[[^\]]*\])?\s*\{")
_PROSE_CMD_UNWRAP_RE = re.compile(
    r"\\(?:section|subsection|subsubsection|paragraph|caption)\*?(?:\[[^\]]*\])?\s*\{"
)
_LETTERHEAD_CMD_RE = re.compile(r"\\letterhead\*?\s*\{")
_STACKED_ACRONYM_IGNORE: frozenset[str] = frozenset(
    {
        # Roman numerals (>=2 letters)
        "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII",
        "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX",
        # Document, reference, web, file, publisher, funding & institution markers
        "SM", "SI", "URL", "URI", "PDF", "DOI", "HTML", "XML", "JSON", "YAML",
        "CSV", "PNG", "SVG", "EPS", "JPG", "JPEG", "TEX", "BIB", "TOC",
        "APS", "PRL", "PRB", "PRA", "PRC", "PRD", "PRE", "PRX", "PRR", "RMP",
        "JHEP", "NPB", "PLB", "CMP", "JMP", "PNAS", "IEEE", "IOP", "NJP",
        "ISSN", "ISBN", "ORCID", "ARXIV", "NSF", "DOE", "ERC", "NSFC", "JSPS",
        "DFG", "UKRI", "CNRS", "MPG", "CERN", "NIST", "NASA", "USA", "UK", "EU", "US",
        "FIG", "FIGS", "EQ", "EQS", "SEC", "SECS", "REF", "REFS", "TAB", "APP",
        "THM", "PROP", "LEM", "COR", "DEF", "REM", "EX", "SUPP",
        "TODO", "FIXME", "TBD", "XXX", "NOTE", "PH",
        # All-caps SI / physics units & standard non-domain acronyms
        "HZ", "KHZ", "MHZ", "GHZ", "THZ", "EV", "MEV", "KEV", "GEV", "TEV", "PEV",
        "PA", "KPA", "MPA", "GPA", "DB", "AU", "LY", "PC", "KPC", "MPC", "GPC",
        "AMU", "MOL", "RAD", "SR", "LM", "LX", "BQ", "GY", "SV", "KAT", "WB",
        "OE", "KOE", "EMU", "ESU", "CGS", "MKS", "MKSA", "STP", "NTP",
        # Common short English / Latin words when uppercased
        "IN", "ON", "OF", "TO", "BY", "AS", "AT", "AN", "OR", "IF", "IS", "IT",
        "BE", "WE", "NO", "SO", "DO", "UP", "GO", "HE", "ME", "MY", "OK", "ID",
        "VS", "ET", "AL", "EG", "IE", "CF", "NB", "PS", "AM", "PM", "AD", "BC",
        "CE", "BCE", "THE", "AND", "FOR", "NOT", "BUT", "ARE", "WAS", "ALL",
        "ANY", "CAN", "HAD", "HAS", "HER", "HIS", "HOW", "ITS", "MAY", "NEW",
        "NOW", "OLD", "ONE", "OUR", "OUT", "OWN", "PER", "RUN", "SEE", "SET",
        "SUM", "TOP", "TWO", "USE", "VIA", "WAY", "WHO", "WHY", "YET", "END",
        "LOW", "MAX", "MIN", "MOD", "NUM", "RAW", "RED", "SUB", "SUP", "VAR",
    }
)
_COMMON_UPPER_HEADING_WORDS: frozenset[str] = frozenset(
    {
        "THE", "AND", "FOR", "WITH", "FROM", "INTO", "OVER", "UNDER", "BETWEEN",
        "INTRODUCTION", "RESULTS", "RESULT", "DISCUSSION", "CONCLUSION", "CONCLUSIONS",
        "METHOD", "METHODS", "MODEL", "MODELS", "SETUP", "PROOF", "PROOFS",
        "SUMMARY", "APPENDIX", "THEOREM", "LEMMA", "MAIN", "DATA", "TABLE",
        "FIGURE", "SECTION", "PART", "CASE", "NOTES", "TEXT", "MATTER",
        "ACKNOWLEDGMENTS", "ACKNOWLEDGEMENTS", "REFERENCES", "SUPPLEMENTAL", "MATERIAL",
    }
)
_STACKED_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_\\/])([A-Z]{2,8})s?(?![A-Za-z0-9_/])")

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
_ANY_REF_RE = re.compile(r"\\(?:ref|eqref|extref|autoref|cref|Cref)\{([^}]+)\}")
_COI_TOK_RE = re.compile(r"[a-z0-9]+")
_SUBFIG_PAREN_RE = re.compile(r"\(([a-h])\)")
_SUBFIG_HALF_RE = re.compile(r"(?<!\()\b([a-h])\)")

_PAR_CMD_RE = re.compile(r"\\par(?![A-Za-z])")
_PARA_BOUNDARY_BEGIN_RE = re.compile(
    r"\\begin\{(?:equation|align|alignat|gather|multline|flalign|eqnarray|displaymath|"
    r"theorem|proposition|lemma|corollary|claim|mainresult|result|definition|notation|"
    r"convention|example|remark|figure|table|center|abstract)\*?\}|\\\[|\$\$"
)
_PARA_BOUNDARY_END_RE = re.compile(
    r"\\end\{(?:equation|align|alignat|gather|multline|flalign|eqnarray|displaymath|"
    r"theorem|proposition|lemma|corollary|claim|mainresult|result|definition|notation|"
    r"convention|example|remark|figure|table|center|abstract)\*?\}|\\\]|\$\$"
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SourceLine:
    file: str
    line_no: int
    text: str
    region: str  # "preamble" | "abstract" | "main" | "appendix" | "supplement"
    paragraph_id: int = 0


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
    category: str  # "vague_metaphor" | "unpackable_compound" | "non_academic_jargon" | "internal_shorthand" | "coined_physics_term" | "project_banned" | "project_preferred"
    count: int
    defined_in_paper: bool
    locations: list[str] = field(default_factory=list)
    suggestion: str = ""


@dataclass
class OnceUsedFinding:
    term: str
    kind: str  # "symbol" | "term"
    location: str
    context_snippet: str
    suggestion: str = (
        "Appears only once in main prose — replace with plain physical wording "
        "or move notation to Supplemental Material."
    )


@dataclass
class CoreSymbolAuditItem:
    symbol: str
    occurrences_main: int
    first_main: str
    paragraph_word_count: int
    has_high_visibility_anchor: bool
    anchor_type: str | None = None
    buried: bool = False


@dataclass
class CohesionAlert:
    kind: str  # "defined_then_dropped" | "unintroduced_outlook_detail" | "fragmented_concept"
    target: str
    location: str
    detail: str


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
    pdf_text_preview: str = ""
    pdf_sync_issues: list[str] = field(default_factory=list)
    figure_abbr_clues: list[dict[str, str]] = field(default_factory=list)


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
    once_used_symbols_or_terms: list[OnceUsedFinding] = field(default_factory=list)
    abstract_symbol_budget: dict[str, Any] = field(default_factory=dict)
    # Layer B
    sections: list[SectionNode] = field(default_factory=list)
    structure_summary: dict[str, Any] = field(default_factory=dict)
    structure_alerts: list[str] = field(default_factory=list)
    core_symbol_audit: list[CoreSymbolAuditItem] = field(default_factory=list)
    cohesion_alerts: list[CohesionAlert] = field(default_factory=list)
    paragraph_load_alerts: list[dict[str, Any]] = field(default_factory=list)
    sentence_load_alerts: list[dict[str, Any]] = field(default_factory=list)
    sm_readability_alerts: list[dict[str, Any]] = field(default_factory=list)
    # Layer C
    figures: list[FigureFinding] = field(default_factory=list)
    visual_review_readiness: dict[str, Any] = field(default_factory=dict)
    figure_forward_spoilers: list[dict[str, Any]] = field(default_factory=list)
    # v5.2.0 Visibility Lens Audits
    progressive_disclosure_clues: dict[str, Any] = field(default_factory=dict)
    notation_ergonomics_clues: list[dict[str, Any]] = field(default_factory=list)
    crossref_style_inventory: dict[str, Any] = field(default_factory=dict)
    sm_structure_clues: dict[str, Any] = field(default_factory=dict)
    hygiene_observations: dict[str, Any] = field(default_factory=dict)
    # v5.3.0 Visibility Lens Audits
    terminology_inventory: list[dict[str, Any]] = field(default_factory=list)
    symbol_role_variants: list[dict[str, Any]] = field(default_factory=list)
    terminology_duplicate_clues: list[dict[str, Any]] = field(default_factory=list)
    non_standard_glossary: list[dict[str, Any]] = field(default_factory=list)
    non_physics_domain_clues: list[dict[str, Any]] = field(default_factory=list)
    unexplained_specialist_terms: list[dict[str, Any]] = field(default_factory=list)
    skim_view: dict[str, Any] = field(default_factory=dict)
    reader_path_clues: dict[str, Any] = field(default_factory=dict)
    # v5.6.0 Visibility Lens Audits (Acronym Redefinition & Stacking)
    redundant_acronym_redefinition: list[dict[str, Any]] = field(default_factory=list)
    stacked_acronyms: list[dict[str, Any]] = field(default_factory=list)
    # Summary
    total_word_counts: dict[str, int] = field(default_factory=dict)
    macro_review_protocol: str = ""
    profile: str = "auto"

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
        canonical_glossary = _merge_canonical_glossaries(
            rules.canonical_glossary if rules else None
        )
        preferred_terms = dict(rules.preferred_terms) if rules else {}
        approved_rephrases = dict(rules.preferred_terms) if rules else {}
        _populate_aliases_into_preferred(preferred_terms, canonical_glossary)
        _populate_aliases_into_preferred(approved_rephrases, canonical_glossary)

        base_decay = rules.symbol_decay if rules else SymbolDecayRules()
        decay_cfg = (
            self.reader_path_clues.get("decay_config")
            if isinstance(self.reader_path_clues, dict)
            else None
        )
        if isinstance(decay_cfg, dict):
            eff_decay = SymbolDecayRules(
                main_words=int(decay_cfg.get("main_decay_words") or base_decay.main_words),
                main_sections=int(decay_cfg.get("main_decay_sections") or base_decay.main_sections),
                sm_words=int(decay_cfg.get("sm_decay_words") or base_decay.sm_words),
            )
        else:
            eff_decay = SymbolDecayRules(
                main_words=base_decay.main_words,
                main_sections=base_decay.main_sections,
                sm_words=base_decay.sm_words,
            )

        base_tone = rules.tone_rules if rules else ToneRules()
        eff_tone = ToneRules(
            allow_questions_in_abstract=base_tone.allow_questions_in_abstract,
            allow_questions_in_intro=base_tone.allow_questions_in_intro,
            allow_questions_in_body=base_tone.allow_questions_in_body,
            allow_questions_in_captions=base_tone.allow_questions_in_captions,
        )

        return PaperContext(
            source_main_tex=self.main_tex,
            known_acronyms=sorted(set(self.known_acronyms)),
            defined_symbols=sorted(set(self.defined_symbols)),
            abstract_core_symbols=list(dict.fromkeys(rules.abstract_core_symbols)) if rules else [],
            approved_rephrases=approved_rephrases,
            banned_phrases=list(rules.banned_phrases) if rules else [],
            preferred_terms=preferred_terms,
            allowed_compounds=list(rules.allowed_compounds) if rules else [],
            allowed_jargon=list(rules.allowed_jargon) if rules else [],
            locked_terms=list(rules.locked_terms) if rules else [],
            locked_predicates=_merge_locked_predicates(rules.locked_predicates) if rules else [],
            sm_divergent_symbols=[d.term for d in self.sm_notation_divergences],
            detected_non_academic_terms=non_academic_terms,
            notation_rules=rules.notation_rules if rules else PaperContext().notation_rules,
            tone_rules=eff_tone,
            symbol_decay=eff_decay,
            canonical_glossary=canonical_glossary,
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
        rel_name = resolved.relative_to(root_dir).as_posix()
    except ValueError:
        rel_name = resolved.as_posix()
    files_scanned.append(rel_name)

    raw_text = resolved.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    out: list[SourceLine] = []
    state.setdefault("paragraph_id", 1)
    state.setdefault("para_has_content", False)

    def _bump_para() -> None:
        if state.get("para_has_content"):
            state["paragraph_id"] = int(state["paragraph_id"]) + 1
            state["para_has_content"] = False

    _bump_para()

    for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = _strip_tex_comment(raw_line)
        if not line.strip():
            _bump_para()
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
                if _SECTION_HEAD_RE.search(non_input) or _PARA_BOUNDARY_BEGIN_RE.search(non_input) or _PAR_CMD_RE.search(non_input):
                    _bump_para()
                out.append(
                    SourceLine(
                        file=rel_name,
                        line_no=lineno,
                        text=non_input,
                        region=cur_region,
                        paragraph_id=int(state["paragraph_id"]),
                    )
                )
                state["para_has_content"] = True
                if _SECTION_HEAD_RE.search(non_input) or _PARA_BOUNDARY_END_RE.search(non_input) or _PAR_CMD_RE.search(non_input):
                    _bump_para()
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
            is_heading = bool(_SECTION_HEAD_RE.search(line))
            is_begin = bool(_PARA_BOUNDARY_BEGIN_RE.search(line))
            is_end = bool(_PARA_BOUNDARY_END_RE.search(line))
            has_par = bool(_PAR_CMD_RE.search(line))
            if is_heading or is_begin or (has_par and line.lstrip().startswith("\\par")):
                _bump_para()
            out.append(
                SourceLine(
                    file=rel_name,
                    line_no=lineno,
                    text=line,
                    region=cur_region,
                    paragraph_id=int(state["paragraph_id"]),
                )
            )
            state["para_has_content"] = True
            if is_heading or is_end or has_par:
                _bump_para()

    _bump_para()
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


def _cached_mask_text(
    text: str,
    *,
    mask_numbers: bool,
    cache: dict[tuple[str, bool], Any] | None,
) -> Any:
    """Memoize pure deterministic `mask_text` calls within a single `scan_paper` invocation."""
    if cache is None:
        return mask_text(text, mask_numbers=mask_numbers, preserve_comments=False)
    key = (text, mask_numbers)
    res = cache.get(key)
    if res is None:
        res = mask_text(text, mask_numbers=mask_numbers, preserve_comments=False)
        cache[key] = res
    return res


def _get_cached_pdf_info(
    path: str | Path,
    pdf_cache: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    """Memoize `extract_pdf_text_info` calls per resolved PDF path within a single `scan_paper` run."""
    key = str(Path(path).resolve())
    if pdf_cache is not None and key in pdf_cache:
        return pdf_cache[key]
    info = extract_pdf_text_info(path)
    if pdf_cache is not None:
        pdf_cache[key] = info
    return info


def _scan_symbols(
    lines: list[SourceLine],
    custom_macros: dict[str, str],
    caption_line_keys: set[tuple[str, int]],
    known_symbols: set[str],
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> tuple[list[SymbolFinding], list[str]]:
    """Track every candidate symbol's first Abstract & Main occurrence and definition cues."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    # Track symbol -> metadata
    info: dict[str, dict[str, Any]] = {}
    # Keep rolling previous line text per file for ±1 line definition cue context
    prev_text_by_file: dict[str, str] = {}
    cur_sec_idx = 0

    for idx, (ln, in_dm) in enumerate(annotated):
        if ln.region == "main" and _SECTION_HEAD_RE.search(ln.text):
            cur_sec_idx += 1
        if ln.region not in ("abstract", "main"):
            continue
        next_text = (
            annotated[idx + 1][0].text
            if idx + 1 < len(annotated) and annotated[idx + 1][0].file == ln.file
            else ""
        )
        prev_text = prev_text_by_file.get(ln.file, "")
        prev_text_by_file[ln.file] = ln.text

        # Multi-line display equations in main can explicitly define LHS symbols that appeared in a top-of-section float
        if in_dm:
            if ln.region == "main":
                m_eq = re.search(r"(=|:=|\\equiv|\\coloneqq)", ln.text)
                if m_eq:
                    eq_lhs = ln.text[: m_eq.start()]
                    for sym in _extract_symbols_from_math(ln.text, custom_macros):
                        if sym not in eq_lhs:
                            continue
                        rec = info.get(sym)
                        if rec is None:
                            continue
                        if (
                            rec["first_main_in_caption"]
                            and rec["first_main_sec"] is not None
                            and cur_sec_idx <= rec["first_main_sec"] + 1
                            and rec["prose_occurrences_in_first_sec"] <= 2
                        ):
                            rec["defined_in_same_sec_prose"] = True
                            rec["defined_nearby"] = True
                        elif (
                            not rec["defined_nearby"]
                            and not rec["first_main_in_parenthetical"]
                            and not rec["first_main_in_caption"]
                            and rec["occurrences_main"] <= 2
                        ):
                            rec["defined_nearby"] = True
            continue

        # Find all math spans on this line using masker
        mres = _cached_mask_text(ln.text, mask_numbers=False, cache=mask_cache)
        math_entries = [(ph, tex) for ph, tex in mres.mapping.items() if ph.startswith(("<MATH_", "<DMATH_"))]
        if not math_entries:
            continue

        # Detect which placeholders sit inside parentheses on this line
        paren_phs: set[str] = set()
        for pm in re.finditer(r"\(([^()]+)\)", mres.masked):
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
                        "first_main_sec": None,
                        "occurrences_main": 0,
                        "prose_occurrences_in_first_sec": 0,
                        "defined_nearby": False,
                        "defined_in_same_sec_prose": False,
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
                        rec["first_main_sec"] = cur_sec_idx
                        rec["first_main_in_parenthetical"] = in_paren
                        rec["first_main_in_caption"] = is_caption
                        if not is_caption:
                            rec["prose_occurrences_in_first_sec"] = 1
                        if sym_defined_here and not in_paren and not is_caption:
                            rec["defined_nearby"] = True
                    else:
                        if (
                            not is_caption
                            and rec["first_main_sec"] is not None
                            and cur_sec_idx <= rec["first_main_sec"] + 1
                        ):
                            rec["prose_occurrences_in_first_sec"] += 1
                            if (
                                rec["first_main_in_caption"]
                                and not rec["defined_in_same_sec_prose"]
                                and rec["prose_occurrences_in_first_sec"] <= 2
                                and sym_defined_here
                                and not in_paren
                            ):
                                rec["defined_in_same_sec_prose"] = True
                                rec["defined_nearby"] = True
                        if (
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
        if sym in norm_known or _is_number_ring_symbol(sym, custom_macros):
            defined.append(sym)
            continue
        if rec["first_main"] is None:
            continue
        reason: str | None = None
        if rec["first_main_in_caption"]:
            if not rec["defined_in_same_sec_prose"]:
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
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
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

    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    for ln, in_dm in annotated:
        if ln.region not in ("abstract", "main", "appendix", "supplement") or in_dm:
            continue
        cleaned_line = _strip_draft_annotations(ln.text)
        mres = _cached_mask_text(cleaned_line, mask_numbers=True, cache=mask_cache)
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


def _unwrap_inline_fmt(text: str) -> str:
    """Unwrap simple LaTeX text-styling macros (`\\emph{...}`, `\\textbf{...}`, etc.)."""
    out = text
    for _ in range(3):
        nxt = _INLINE_FMT_UNWRAP_RE.sub(r"\1", out)
        if nxt == out:
            break
        out = nxt
    return out


def _strip_balanced_macros(text: str, pat: re.Pattern[str]) -> str:
    """Remove balanced-brace command invocations matching `pat` (whose match ends at `{`)."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = pat.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        end = _scan_balanced(text, m.end() - 1, "{", "}")
        if end is None:
            pos = m.end()
        else:
            # Consume immediately adjacent brace args (e.g. \newcommand{\X}{Y}, \href{u}{t})
            while end < n and text[end] == "{":
                nxt_end = _scan_balanced(text, end, "{", "}")
                if nxt_end is None:
                    break
                end = nxt_end
            out.append(" __cmd__ ")
            pos = end
    return "".join(out)


def _unwrap_balanced_prose_cmds(text: str) -> str:
    """Keep the prose title argument of `\\section{...}`/`\\caption{...}`/`\\letterhead{Title}{lbl}`."""
    # 1. \letterhead{Title}{sec:label} -> keep Title, drop second brace argument
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _LETTERHEAD_CMD_RE.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        end1 = _scan_balanced(text, m.end() - 1, "{", "}")
        if end1 is None:
            pos = m.end()
            continue
        out.append(" " + text[m.end() : end1 - 1] + " ")
        pos = end1
        if pos < n and text[pos] == "{":
            end2 = _scan_balanced(text, pos, "{", "}")
            if end2 is not None:
                pos = end2
    cur = "".join(out)

    # 2. \section{...}, \subsection{...}, \caption{...} -> keep inner prose
    out2: list[str] = []
    pos = 0
    n = len(cur)
    while pos < n:
        m = _PROSE_CMD_UNWRAP_RE.search(cur, pos)
        if not m:
            out2.append(cur[pos:])
            break
        out2.append(cur[pos : m.start()])
        end1 = _scan_balanced(cur, m.end() - 1, "{", "}")
        if end1 is None:
            pos = m.end()
            continue
        out2.append(" " + cur[m.end() : end1 - 1] + " ")
        pos = end1
    return "".join(out2)


def _match_acronym_expansion(before_text: str, acr: str) -> str | None:
    """Verify whether prose immediately before `(ACR)` explicitly expands `acr`.

    Returns the matched expansion phrase (e.g., `"symmetry-protected topological"` or
    `"quantum chromodynamics"`), or `None` for non-definition parenthetical mentions such as
    `"in our numerical study (DMRG)"`.
    """
    acr_chars = [ch.lower() for ch in acr if ch.isalnum()]
    if sum(1 for ch in acr_chars if ch.isalpha()) < 2:
        return None

    # Stop at the last sentence/clause/placeholder hard break (preserve `--` en-dash in eponymous names)
    local = before_text
    last_brk: int | None = None
    for bm in _ACRONYM_HARD_BREAK_RE.finditer(local):
        last_brk = bm.end()
    if last_brk is not None:
        local = local[last_brk:]

    toks = [(m.start(), m.end(), m.group(0).lower()) for m in re.finditer(r"[A-Za-z0-9]+", local)]
    if not toks:
        return None
    max_win = min(len(toks), len(acr_chars) + 5)
    toks = toks[-max_win:]

    def _matches_initial(ch: str, word: str) -> bool:
        if ch in _ACRONYM_DIGIT_WORDS:
            return word in _ACRONYM_DIGIT_WORDS[ch] or word.startswith(ch)
        return bool(word) and word[0] == ch

    def _try_window(end_i: int) -> str | None:
        # Search from rightmost valid start_i leftward for minimal exact expansion phrase
        req_initials = max(2, (len(acr_chars) * 3 + 4) // 5)  # ceil(0.6 * len) and >= 2

        for start_i in range(end_i, -1, -1):
            if not _matches_initial(acr_chars[0], toks[start_i][2]):
                continue
            if end_i - start_i + 1 > len(acr_chars) + 4:
                break

            sub_toks = [t[2] for t in toks[start_i : end_i + 1]]
            m_len = len(sub_toks)
            k_len = len(acr_chars)
            best_initials = -1

            def _dfs(
                t_idx: int,
                c_pos: int,
                a_idx: int,
                init_cnt: int,
                skipped_non_stop: int,
                used_last: bool,
            ) -> None:
                nonlocal best_initials
                if a_idx == k_len:
                    if used_last and init_cnt > best_initials:
                        best_initials = init_cnt
                    return
                if init_cnt + (k_len - a_idx) <= best_initials:
                    return
                ch = acr_chars[a_idx]

                # Option 1 (preferred): match initial of a subsequent token
                ns = skipped_non_stop
                for nxt_t in range(t_idx + 1, m_len):
                    if nxt_t > t_idx + 1 and sub_toks[nxt_t - 1] not in _ACRONYM_STOPWORDS:
                        ns += 1
                        if ns > 1:
                            break
                    if _matches_initial(ch, sub_toks[nxt_t]):
                        _dfs(
                            nxt_t,
                            1,
                            a_idx + 1,
                            init_cnt + 1,
                            ns,
                            used_last or (nxt_t == m_len - 1),
                        )

                # Option 2: match a later character inside the current token (e.g. chromodynamics -> cd)
                if ch.isalpha():
                    cur_w = sub_toks[t_idx]
                    pos_in = cur_w.find(ch, c_pos)
                    if pos_in != -1:
                        _dfs(
                            t_idx,
                            pos_in + 1,
                            a_idx + 1,
                            init_cnt,
                            skipped_non_stop,
                            used_last or (t_idx == m_len - 1),
                        )

            _dfs(0, 1, 1, 1, 0, m_len == 1)
            if best_initials >= req_initials:
                return local[toks[start_i][0] : toks[end_i][1]].strip()
        return None

    end_idx = len(toks) - 1
    found = _try_window(end_idx)
    if found is not None:
        return found
    if end_idx >= 1 and toks[end_idx][2] in _ACRONYM_TRAILING_HEADS:
        return _try_window(end_idx - 1)
    return None


def _scan_redundant_acronym_redefinitions(
    lines: list[SourceLine],
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Visibility-lens locator for acronyms explicitly expanded more than once across the manuscript.

    Emits factual `from_abstract: bool` so the Brain Agent can immediately distinguish
    intentional Abstract->Body re-introduction (`from_abstract=True`) from duplicate
    body-to-body redefinition (`from_abstract=False`).
    """
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    abs_defs: dict[str, tuple[str, str]] = {}  # acr -> (loc, expansion)
    body_defs: dict[str, tuple[str, str, str]] = {}  # acr -> (loc, region, expansion)

    clues: list[dict[str, Any]] = []
    total = 0

    prev_key: tuple[str, str, int] | None = None
    prev_prose_tail = ""

    for ln, in_dm in annotated:
        if ln.region not in ("abstract", "main", "appendix", "supplement") or in_dm:
            prev_key = None
            prev_prose_tail = ""
            continue

        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text))
        if not cleaned.strip():
            continue

        mres = _cached_mask_text(cleaned, mask_numbers=True, cache=mask_cache)
        prose = PLACEHOLDER_RE.sub(" __ph__ ", mres.masked)
        prose = _unwrap_inline_fmt(_unwrap_balanced_prose_cmds(prose))
        loc = f"{ln.file}:{ln.line_no}"

        cur_key = (ln.file, ln.region, ln.paragraph_id)
        prefix = prev_prose_tail + " " if (prev_key == cur_key and prev_prose_tail) else ""
        full_prose = prefix + prose
        prefix_len = len(prefix)

        for m in _ACRONYM_PAREN_CAND_RE.finditer(prose):
            acr = m.group(1)
            if acr in _ACRONYM_REDEF_IGNORE or acr.isdigit():
                continue
            before_txt = full_prose[: prefix_len + m.start()]
            expansion = _match_acronym_expansion(before_txt, acr)
            if expansion is None:
                continue

            if ln.region == "abstract":
                if acr in abs_defs:
                    prior_loc, prior_exp = abs_defs[acr]
                    total += 1
                    if total <= REDUNDANT_ACRONYM_REDEF_CAP:
                        clues.append(
                            {
                                "acronym": acr,
                                "first_location": prior_loc,
                                "first_region": "abstract",
                                "first_expansion": prior_exp,
                                "location": loc,
                                "region": "abstract",
                                "expansion": expansion,
                                "from_abstract": True,
                                "excerpt": _collapse_ws(cleaned, limit=180),
                                "detail": (
                                    f"Acronym '{acr}' expanded again as '{expansion} ({acr})' at {loc} (abstract) "
                                    f"after earlier expansion at {prior_loc} (abstract)."
                                ),
                            }
                        )
                else:
                    abs_defs[acr] = (loc, expansion)
            else:
                if acr in body_defs:
                    prior_loc, prior_reg, prior_exp = body_defs[acr]
                    total += 1
                    if total <= REDUNDANT_ACRONYM_REDEF_CAP:
                        clues.append(
                            {
                                "acronym": acr,
                                "first_location": prior_loc,
                                "first_region": prior_reg,
                                "first_expansion": prior_exp,
                                "location": loc,
                                "region": ln.region,
                                "expansion": expansion,
                                "from_abstract": False,
                                "excerpt": _collapse_ws(cleaned, limit=180),
                                "detail": (
                                    f"Acronym '{acr}' expanded again as '{expansion} ({acr})' at {loc} ({ln.region}) "
                                    f"after earlier expansion at {prior_loc} ({prior_reg})."
                                ),
                            }
                        )
                else:
                    if acr in abs_defs:
                        prior_loc, prior_exp = abs_defs[acr]
                        total += 1
                        if total <= REDUNDANT_ACRONYM_REDEF_CAP:
                            clues.append(
                                {
                                    "acronym": acr,
                                    "first_location": prior_loc,
                                    "first_region": "abstract",
                                    "first_expansion": prior_exp,
                                    "location": loc,
                                    "region": ln.region,
                                    "expansion": expansion,
                                    "from_abstract": True,
                                    "excerpt": _collapse_ws(cleaned, limit=180),
                                    "detail": (
                                        f"Acronym '{acr}' expanded as '{expansion} ({acr})' at {loc} ({ln.region}) "
                                        f"after earlier Abstract expansion at {prior_loc}."
                                    ),
                                }
                            )
                    body_defs[acr] = (loc, ln.region, expansion)

        prev_key = cur_key
        prev_prose_tail = prose[-120:]

    return clues, total


def _is_all_caps_styled_text(text: str) -> bool:
    """Return True if a heading/title line is styled entirely in ALL-CAPS English prose."""
    words = [w for w in re.findall(r"[A-Za-z]+", text) if w != "ph" and w != "cmd"]
    if len(words) < 2:
        return False
    if all(w.isupper() for w in words) and any(w in _COMMON_UPPER_HEADING_WORDS for w in words):
        return True
    return False


def _find_stacked_acronym_runs_in_prose(prose_text: str) -> list[tuple[list[str], int, int]]:
    """Return maximal adjacent runs of `>= 2` whitespace-separated all-caps domain acronyms."""
    if _is_all_caps_styled_text(prose_text):
        return []

    matches = list(_STACKED_TOKEN_RE.finditer(prose_text))
    if len(matches) < 2:
        return []

    runs: list[tuple[list[str], int, int]] = []
    cur_tokens: list[str] = []
    cur_start = 0
    cur_end = 0

    def _flush() -> None:
        nonlocal cur_tokens, cur_start, cur_end
        if len(cur_tokens) >= 2:
            runs.append((list(cur_tokens), cur_start, cur_end))
        cur_tokens = []

    for m in matches:
        base_tok = m.group(1)
        if base_tok in _STACKED_ACRONYM_IGNORE:
            _flush()
            continue
        surface_tok = m.group(0)
        if not cur_tokens:
            cur_tokens = [surface_tok]
            cur_start = m.start()
            cur_end = m.end()
        else:
            gap = prose_text[cur_end : m.start()]
            # Strictly whitespace-separated adjacency (commas, slashes, hyphens, parens, placeholders break runs)
            if re.fullmatch(r"[ \t\n~]+", gap):
                cur_tokens.append(surface_tok)
                cur_end = m.end()
            else:
                _flush()
                cur_tokens = [surface_tok]
                cur_start = m.start()
                cur_end = m.end()

    _flush()
    return runs


def _scan_stacked_acronyms(
    lines: list[SourceLine],
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Visibility-lens locator for `>= 2` adjacent all-caps domain acronyms in titles, abstracts, or prose."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    clues: list[dict[str, Any]] = []
    total = 0

    def _scan_segment(raw_seg: str, loc: str, region: str) -> None:
        nonlocal total
        uncommented = "\n".join(_strip_tex_comment(s) for s in raw_seg.splitlines())
        cleaned = _strip_draft_annotations(uncommented)
        if not cleaned.strip():
            return
        mres = _cached_mask_text(cleaned, mask_numbers=True, cache=mask_cache)
        prose = PLACEHOLDER_RE.sub(" __ph__ ", mres.masked)
        prose = _strip_balanced_macros(prose, _METADATA_MACRO_STRIP_RE)
        prose = _unwrap_inline_fmt(_unwrap_balanced_prose_cmds(prose))
        # Strip residual bare control sequences (e.g. \maketitle, \noindent, \LaTeX) without eating adjacent text
        prose = re.sub(r"\\[A-Za-z@]+\*?", " ", prose)

        for tokens, r_start, r_end in _find_stacked_acronym_runs_in_prose(prose):
            total += 1
            if total <= STACKED_ACRONYMS_CAP:
                ctx_raw = prose[max(0, r_start - 60) : min(len(prose), r_end + 60)]
                ctx_clean = re.sub(r"__(?:ph|cmd)__", "", ctx_raw)
                ctx_str = _collapse_ws(ctx_clean, limit=180) or _collapse_ws(cleaned, limit=180)
                span_str = " ".join(tokens)
                clues.append(
                    {
                        "location": loc,
                        "region": region,
                        "tokens": tokens,
                        "span": span_str,
                        "context": ctx_str,
                        "detail": (
                            f"{len(tokens)} adjacent all-caps acronyms ({span_str}) at {loc} ({region})."
                        ),
                    }
                )

    # First extract `\title{...}` spans (works for both preamble and main-region titles, including multi-line)
    by_file: dict[str, list[tuple[int, SourceLine, bool]]] = defaultdict(list)
    for idx, (ln, in_dm) in enumerate(annotated):
        by_file[ln.file].append((idx, ln, in_dm))

    title_line_spans: dict[int, list[tuple[int, int]]] = defaultdict(list)
    title_entries: list[tuple[int, str, str]] = []  # (ann_idx, title_body, loc)

    for _fname, flist in by_file.items():
        joined = "\n".join(ln.text for _i, ln, _dm in flist)
        starts: list[int] = []
        off = 0
        for _i, ln, _dm in flist:
            starts.append(off)
            off += len(ln.text) + 1
        for tm in _TITLE_CMD_RE.finditer(joined):
            brace_pos = tm.end() - 1
            end_pos = _scan_balanced(joined, brace_pos, "{", "}")
            if end_pos is None:
                continue
            li = max(0, bisect_right(starts, tm.start()) - 1)
            ann_i, t_ln, _dm = flist[li]
            title_body = joined[brace_pos + 1 : end_pos - 1]
            title_entries.append((ann_i, title_body, f"{t_ln.file}:{t_ln.line_no}"))
            # Mark character slices covered by `\title{...}` on each spanned line so main-pass won't double-count
            for k in range(li, len(flist)):
                k_start = starts[k]
                k_end = k_start + len(flist[k][1].text)
                if k_start >= end_pos:
                    break
                ov_s = max(tm.start(), k_start) - k_start
                ov_e = min(end_pos, k_end) - k_start
                if ov_e > ov_s:
                    title_line_spans[flist[k][0]].append((ov_s, ov_e))

    title_by_ann: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for ann_i, t_body, t_loc in title_entries:
        title_by_ann[ann_i].append((t_body, t_loc))

    for ann_idx, (ln, in_dm) in enumerate(annotated):
        if ann_idx in title_by_ann:
            for t_body, t_loc in title_by_ann[ann_idx]:
                _scan_segment(t_body, t_loc, "title")

        if ln.region not in ("abstract", "main", "appendix", "supplement") or in_dm:
            continue

        line_txt = ln.text
        if ann_idx in title_line_spans:
            # Blank out the `\title{...}` span already scanned under region="title"
            spans = sorted(title_line_spans[ann_idx], reverse=True)
            for s_i, e_i in spans:
                line_txt = line_txt[:s_i] + " " + line_txt[e_i:]

        _scan_segment(line_txt, f"{ln.file}:{ln.line_no}", ln.region)

    return clues, total


def _scan_jargon_and_rules(
    lines: list[SourceLine],
    rules: ProjectRules | None,
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
    max_coined_terms: int = 15,
    coined_stats: dict[str, int] | None = None,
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

    body_lines_for_coined: list[tuple[str, str]] = []
    total_body_words = 0

    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    for ln, in_dm in annotated:
        if ln.region not in ("abstract", "main", "appendix", "supplement"):
            continue
        cleaned_line = _strip_draft_annotations(ln.text)
        loc = f"{ln.file}:{ln.line_no}"

        if in_dm:
            # Inside multi-line display math, only inspect math text wrappers (e.g. \mathrm{top4})
            for tok in find_internal_shorthands("", exempt=shorthand_exempt, raw_math_items=[cleaned_line]):
                shorthand_locs[tok].append(loc)
            continue

        body_lines_for_coined.append((loc, cleaned_line))
        mres = _cached_mask_text(cleaned_line, mask_numbers=True, cache=mask_cache)
        prose = PLACEHOLDER_RE.sub(" PH ", mres.masked)
        total_body_words += len(re.findall(r"[A-Za-z0-9]+", prose))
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

    # 6. P0 Coined physics terms (\emph{...}/``...''/repeated non-standard 2-word modifiers & compounds)
    joined_body = "\n".join(txt for _loc, txt in body_lines_for_coined)
    coined_term_items = detect_coined_physics_terms(
        joined_body,
        is_raw_latex=True,
        allowed_compounds=allowed_compounds,
        allowed_jargon=allowed_jargon,
    )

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

    emitted_unpackable: set[str] = set()
    for term, locs in sorted(compound_locs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        is_def = any(term in dt for dt in defined_terms_lower)
        if not is_def:  # Focus on undefined coined compounds
            emitted_unpackable.add(term)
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

    # Build word-token inverted index over body_lines_for_coined to replace O(K x L) regex scans
    token_to_line_idxs: dict[str, set[int]] = defaultdict(set)
    for line_idx, (_loc, txt) in enumerate(body_lines_for_coined):
        for tok in set(_COI_TOK_RE.findall(txt.lower())):
            token_to_line_idxs[tok].add(line_idx)

    bigram_min_repeats = 4 if total_body_words >= 5000 else 2
    _coined_kind_rank = {
        "emphasized": 0,
        "repeated_compound": 1,
        "repeated_bigram": 2,
    }
    coined_candidates: list[dict[str, Any]] = []
    for citem in coined_term_items:
        norm = str(citem["normalized"])
        # Deduplicate terms already emitted under `unpackable_compound`
        if norm in emitted_unpackable:
            continue
        # Raise `repeated_bigram` repeat threshold on full-length manuscripts to suppress incidental pairs
        if citem.get("kind") == "repeated_bigram" and int(citem["count"]) < bigram_min_repeats:
            continue
        coined_candidates.append(citem)

    coined_candidates.sort(
        key=lambda x: (
            _coined_kind_rank.get(str(x.get("kind", "")), 9),
            -int(x["count"]),
            str(x["normalized"]),
        )
    )
    kept_coined = coined_candidates[:max_coined_terms] if max_coined_terms > 0 else coined_candidates
    if coined_stats is not None:
        coined_stats["total_coined_physics_terms"] = len(coined_candidates)
        coined_stats["emitted_coined_physics_terms"] = len(kept_coined)

    for citem in kept_coined:
        term = str(citem["term"])
        norm = str(citem["normalized"])

        pat = _phrase_pattern(norm)
        key_tokens = _COI_TOK_RE.findall(norm.lower())
        cand_idxs: list[int]
        if key_tokens:
            postings = [token_to_line_idxs.get(t) for t in key_tokens]
            if any(not p for p in postings):
                cand_idxs = []
            else:
                non_empty = sorted((p for p in postings if p is not None), key=len)
                hit_set = set(non_empty[0])
                for p in non_empty[1:]:
                    hit_set.intersection_update(p)
                    if not hit_set:
                        break
                cand_idxs = sorted(hit_set)
        else:
            cand_idxs = list(range(len(body_lines_for_coined)))

        locs: list[str] = []
        seen_locs: set[str] = set()
        for line_idx in cand_idxs:
            loc, txt = body_lines_for_coined[line_idx]
            if loc in seen_locs:
                continue
            if pat.search(txt):
                seen_locs.add(loc)
                locs.append(loc)
                if len(locs) >= 6:
                    break

        is_def = any(norm in dt for dt in defined_terms_lower)
        findings.append(
            JargonFinding(
                term=term,
                category="coined_physics_term",
                count=int(citem["count"]),
                defined_in_paper=is_def,
                locations=locs,
                suggestion=(
                    f"Candidate non-standard coined physics term '{term}' — verify whether a standard "
                    "literature name exists rather than coining a new label."
                ),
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
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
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

    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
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
            mres = _cached_mask_text(cleaned_line, mask_numbers=False, cache=mask_cache)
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


def _scan_structure(
    lines: list[SourceLine],
    *,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> tuple[list[SectionNode], dict[str, Any], list[str], dict[str, int]]:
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
        mres = _cached_mask_text(ln.text, mask_numbers=True, cache=mask_cache)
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


def _extract_figure_blocks(
    lines: list[SourceLine],
) -> tuple[list[dict[str, Any]], set[tuple[str, int]]]:
    """Parse all non-preamble `figure`/`figure*` environments and their caption line coordinates once."""
    by_file: dict[str, list[SourceLine]] = defaultdict(list)
    for ln in lines:
        if ln.region != "preamble":
            by_file[ln.file].append(ln)

    fig_blocks: list[dict[str, Any]] = []
    caption_line_keys: set[tuple[str, int]] = set()

    for fname, flines in by_file.items():
        joined = "\n".join(ln.text for ln in flines)
        line_starts: list[tuple[int, int, str]] = []
        offset = 0
        for ln in flines:
            line_starts.append((offset, ln.line_no, ln.region))
            offset += len(ln.text) + 1
        starts_only = [s for s, _, _ in line_starts]

        for fm in _FIG_ENV_RE.finditer(joined):
            body = fm.group(2)
            idx_pos = max(0, bisect_right(starts_only, fm.start()) - 1)
            _, fig_lineno, fig_region = line_starts[idx_pos]

            lbl_m = _LABEL_RE.search(body)
            label = lbl_m.group(1).strip() if lbl_m else None

            cap_text = ""
            cap_m = re.search(r"\\caption(?:\[[^\]]*\])?\s*\{", body)
            if cap_m:
                extracted = _extract_braced_arg(body, cap_m.end() - 1)
                if extracted:
                    cap_text = extracted[0].strip()
                    cap_start = fm.start(2) + cap_m.start()
                    cap_end = fm.start(2) + extracted[1]
                    for idx_ls, (start_off, lno, _reg) in enumerate(line_starts):
                        next_off = line_starts[idx_ls + 1][0] if idx_ls + 1 < len(line_starts) else len(joined)
                        if next_off > cap_start and start_off <= cap_end:
                            caption_line_keys.add((fname, lno))

            fig_blocks.append(
                {
                    "file": fname,
                    "line_no": fig_lineno,
                    "region": fig_region,
                    "body": body,
                    "label": label,
                    "cap_text": cap_text,
                }
            )

    return fig_blocks, caption_line_keys


def _scan_figures(
    lines: list[SourceLine],
    root_dir: Path,
    main_tex: Path,
    suspect_symbols: list[SymbolFinding],
    known_acronyms: set[str],
    custom_macros: dict[str, str],
    *,
    body_text: str = "",
    deprecated_terms: set[str] | None = None,
    run_pdf_sync: bool = False,
    fig_blocks: list[dict[str, Any]] | None = None,
    caption_line_keys: set[tuple[str, int]] | None = None,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    pdf_cache: dict[str, dict[str, Any]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> tuple[list[FigureFinding], set[tuple[str, int]], dict[str, Any]]:
    if fig_blocks is None or caption_line_keys is None:
        parsed_blocks, parsed_cap_keys = _extract_figure_blocks(lines)
        if fig_blocks is None:
            fig_blocks = parsed_blocks
        if caption_line_keys is None:
            caption_line_keys = parsed_cap_keys

    figures: list[FigureFinding] = []
    suspect_sym_set = {s.symbol for s in suspect_symbols}
    all_subfig_styles: set[str] = set()

    # Pre-flatten body text ONCE & map each figure label to body paragraphs explicitly citing it (P0-1)
    body_flat = flatten_latex_for_sync(body_text) if (run_pdf_sync and body_text) else ""
    ref_paras_by_label: dict[str, list[str]] = defaultdict(list)
    if run_pdf_sync:
        body_blocks = _iter_paragraph_blocks(
            lines,
            caption_line_keys,
            regions=("abstract", "main", "appendix", "supplement"),
            annotated_lines=annotated_lines,
        )
        for blk in body_blocks:
            btxt = blk["text"]
            seen_in_blk: set[str] = set()
            for rm in _ANY_REF_RE.finditer(btxt):
                for raw_key in rm.group(1).split(","):
                    lbl_key = raw_key.strip()
                    if lbl_key and lbl_key not in seen_in_blk:
                        seen_in_blk.add(lbl_key)
                        ref_paras_by_label[lbl_key].append(btxt)

    for fb in fig_blocks:
        fname = str(fb["file"])
        fig_lineno = int(fb["line_no"])
        body = str(fb["body"])
        label = fb["label"]
        cap_text = str(fb["cap_text"])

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
            cap_clean = _strip_draft_annotations(cap_text)
            mres = _cached_mask_text(cap_clean, mask_numbers=True, cache=mask_cache)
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

        pdf_preview = ""
        pdf_sync_issues: list[str] = []
        figure_abbr_clues: list[dict[str, str]] = []
        if run_pdf_sync:
            if label and label in ref_paras_by_label:
                fig_legend_tax_text = cap_text + "\n" + "\n".join(ref_paras_by_label[label])
            else:
                fig_legend_tax_text = cap_text
            seen_sync: set[str] = set()
            seen_abbr_clues: set[tuple[str, str, str]] = set()
            for img_path in imgs:
                if not img_path.lower().endswith(".pdf"):
                    continue
                pdf_info = _get_cached_pdf_info(img_path, pdf_cache)
                sync_res = check_pdf_caption_sync(
                    img_path,
                    cap_text,
                    body_text=body_text,
                    known_acronyms=known_acronyms,
                    deprecated_terms=deprecated_terms,
                    legend_tax_text=fig_legend_tax_text,
                    body_flat=body_flat,
                    pdf_info=pdf_info,
                )
                if not pdf_preview and sync_res.get("pdf_text_preview"):
                    pdf_preview = str(sync_res["pdf_text_preview"])
                for iss in sync_res.get("issues", []):
                    if iss not in seen_sync:
                        seen_sync.add(iss)
                        pdf_sync_issues.append(iss)
                for clue in sync_res.get("ambiguous_or_informal_abbrs", []):
                    if not isinstance(clue, dict):
                        continue
                    ckey = (
                        str(clue.get("kind", "")),
                        str(clue.get("token", "")),
                        str(clue.get("detail", "")),
                    )
                    if ckey not in seen_abbr_clues:
                        seen_abbr_clues.add(ckey)
                        figure_abbr_clues.append(
                            {
                                "kind": ckey[0],
                                "token": ckey[1],
                                "detail": ckey[2],
                            }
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
                pdf_text_preview=pdf_preview,
                pdf_sync_issues=pdf_sync_issues,
                figure_abbr_clues=figure_abbr_clues,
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
    pdf_sync_issue_count = sum(len(f.pdf_sync_issues) for f in figures)
    readiness = {
        "compiled_pdfs": pdf_candidates[:6],
        "pdf_renderer_backend": renderer_name,
        "pdf_renderer_target": renderer_target,
        "figure_count": len(figures),
        "inconsistent_subfigure_styles_across_paper": len(all_subfig_styles) > 1,
        "subfigure_styles_seen": sorted(all_subfig_styles),
        "pdf_sync_issue_count": pdf_sync_issue_count,
        "visual_review_focus": (
            "Pure readability & typesetting ONLY: check equation margin overflows, clipped tables/floats, "
            "illegible small font sizes, overlapping text/legends, and awkward page breaks. "
            "Do NOT police color palettes or aesthetics."
        ),
    }
    return figures, caption_line_keys, readiness


# ---------------------------------------------------------------------------
# P0 / Dual-Mode Whole-Manuscript Checks (Once-Used, Abstract Budget, Anchor Audit, Cohesion, Load, SM)
# ---------------------------------------------------------------------------

_NUMBER_RING_MACROS: frozenset[str] = frozenset({"\\Z", "\\Ftwo", "\\Fp", "\\Fq", "\\ZN"})
_STD_MATH_COMPOUND_SUFFIXES: frozenset[str] = frozenset(
    {
        "dimensional", "site", "sites", "body", "spin", "spins", "fold", "step", "steps",
        "order", "qubit", "qubits", "qudit", "qudits", "particle", "particles", "cell", "cells",
        "valued", "indexed", "dependent", "independent", "invariant", "symmetric", "breaking",
        "broken", "charged", "neutral", "real", "odd", "even", "like", "state", "states",
        "chain", "chains", "ring", "rings", "sector", "sectors", "component", "parameter",
        "mode", "point", "prime", "integer", "channel", "block", "loop", "layer", "leg",
        "band", "sublattice", "term", "terms", "operator", "operators", "cluster", "clusters",
        "symmetry", "symmetries", "duality", "dual", "self-dual", "spt", "spts",
    }
)
_MATH_PREFIX_COMPOUND_RE = re.compile(r"(<MATH_[1-9]\d*>)-([A-Za-z]+(?:-[A-Za-z]+)*)")
_OUTLOOK_TITLE_RE = re.compile(r"\b(?:discussion|outlook|conclusion|conclusions|summary)\b", re.IGNORECASE)
_OUTLOOK_NUMERIC_DETAIL_RE = re.compile(
    r"(?:\$?\b\d+\$?(?:[\s,\-\u2013\u2014]+(?:and\b)?[\s,\-\u2013\u2014]*\$?\b\d+\$?)*[\s\-]+(?:qubit|qudit|site|spin|node)s?\b)",
    re.IGNORECASE,
)
_SM_CITE_KEY_RE = re.compile(r"\\cite(?:\[([^\]]*)\])?\{([^}]+)\}")
_SM_LOCATOR_RE = re.compile(
    r"(?:\b(?:Secs?\.?|Sections?|Eqs?\.?|Equations?|Figs?\.?|Figures?|Tabs?\.?|Tables?|"
    r"Apps?\.?|Appendices?|Thms?\.?|Theorems?|Lemmas?|Props?\.?|Propositions?|"
    r"Defs?\.?|Definitions?|Cors?\.?|Corollar(?:y|ies)|Parts?)\b|"
    r"\\(?:ref|eqref|extref)\b|\bS\d+(?:\.\d+)?\b)",
    re.IGNORECASE,
)


def _is_number_ring_symbol(sym: str, custom_macros: dict[str, str]) -> bool:
    if sym in _NUMBER_RING_MACROS:
        return True
    if sym.startswith("\\mathbb"):
        return True
    exp = custom_macros.get(sym, "").strip()
    if exp and re.match(r"^\{?\\mathbb\b", exp):
        return True
    return False


def _resolve_scan_profile(
    lines: list[SourceLine],
    profile: str,
    *,
    sm_tex: Path | str | None,
) -> tuple[str, str]:
    """Return `(effective_report_profile, main_profile)` after validating `profile`."""
    norm = (profile or "auto").strip().lower()
    if norm not in VALID_LINT_PROFILES:
        raise ValueError(
            f"Invalid profile {profile!r}; expected one of: auto, prl_main, sm_appendix."
        )
    if norm != "auto":
        return norm, norm

    has_main = any(ln.region in ("abstract", "main") for ln in lines)
    has_sm = any(ln.region in ("appendix", "supplement") for ln in lines)
    if not has_main and has_sm:
        return "sm_appendix", "sm_appendix"

    preamble = "\n".join(ln.text for ln in lines if ln.region == "preamble")
    non_preamble_head = [ln.text for ln in lines if ln.region != "preamble"][:80]
    all_text_head = preamble + "\n" + "\n".join(non_preamble_head)
    if sm_tex is None and re.search(
        r"\\renewcommand\{\\thesection\}\{S|\\begin\{appendix\}|Supplemental\s+Material\s+for:",
        all_text_head,
    ):
        return "sm_appendix", "sm_appendix"
    is_explicit_prb = bool(
        re.search(r"\\documentclass\[[^\]]*\b(?:prb|prx|prr)\b", preamble, re.IGNORECASE)
    ) and not bool(
        re.search(r"\\documentclass\[[^\]]*\bprl\b", preamble, re.IGNORECASE)
    )
    if is_explicit_prb and sm_tex is None:
        return "prl_main", "prl_main"
    return "prl_main", "prl_main"


def _iter_paragraph_blocks(
    lines: list[SourceLine],
    caption_line_keys: set[tuple[str, int]],
    *,
    regions: tuple[str, ...],
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
) -> list[dict[str, Any]]:
    """Group non-math, non-float body `SourceLine`s into paragraph blocks with section labels."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    blocks: list[dict[str, Any]] = []
    cur_section = "(preamble)"
    cur_section_idx = 0
    in_float = False
    float_file = ""

    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    order: list[tuple[str, int]] = []

    for ann_idx, (ln, in_dm) in enumerate(annotated):
        if ln.file != float_file:
            in_float = False
            float_file = ln.file

        hm = _SECTION_HEAD_RE.search(ln.text)
        if hm and ln.region != "preamble":
            extracted = _extract_braced_arg(ln.text, hm.end() - 1)
            cur_section = extracted[0].strip() if extracted else cur_section
            cur_section_idx += 1

        if re.search(r"\\begin\{(?:figure|table)\*?\}", ln.text):
            in_float = True
            if re.search(r"\\end\{(?:figure|table)\*?\}", ln.text):
                in_float = False
            continue
        if in_float:
            if re.search(r"\\end\{(?:figure|table)\*?\}", ln.text):
                in_float = False
            continue

        if ln.region not in regions or in_dm:
            continue
        if (ln.file, ln.line_no) in caption_line_keys:
            continue
        # Skip standalone heading/environment boundary lines
        cleaned = _strip_draft_annotations(ln.text).strip()
        if not cleaned:
            continue
        if re.fullmatch(r"\\(?:letterhead|section|subsection|subsubsection|paragraph)\*?\{[^{}]*\}(?:\{[^{}]*\})?", cleaned):
            continue
        if re.fullmatch(r"\\(?:begin|end)\{[^}]+\}(?:\[[^\]]*\])?", cleaned):
            continue
        if re.match(
            r"^\\(?:setcounter|renewcommand|newcommand|providecommand|makeatletter|makeatother|"
            r"emergencystretch|tableofcontents|clearpage|newpage|part\*?|begingroup|endgroup|"
            r"squeezetable|maketitle|bibliographystyle|bibliography|input|include)\b",
            cleaned,
        ):
            continue
        if cleaned in (r"\[", r"\]", "$$", r"\maketitle"):
            continue

        key = (ln.file, ln.paragraph_id)
        if key not in grouped:
            grouped[key] = {
                "file": ln.file,
                "paragraph_id": ln.paragraph_id,
                "region": ln.region,
                "section": cur_section,
                "section_idx": cur_section_idx,
                "start_line": ln.line_no,
                "start_idx": ann_idx,
                "end_idx": ann_idx,
                "lines": [],
            }
            order.append(key)
        grouped[key]["end_idx"] = ann_idx
        grouped[key]["lines"].append(ln)

    for key in order:
        blk = grouped[key]
        blk["text"] = "\n".join(_strip_draft_annotations(x.text) for x in blk["lines"])
        blocks.append(blk)
    return blocks


_INDEX_ATOM = r"(?:\\ell|[a-z](?:'{1,2})?|\d+)"
_INDEX_SUB_CONTENT_RE = re.compile(
    rf"^(?:"
    rf"[+-]?{_INDEX_ATOM}(?:\s*[+-]\s*{_INDEX_ATOM})*"
    rf"|[+-]?{_INDEX_ATOM}(?:\s*[+-]\s*{_INDEX_ATOM})*\s*,\s*[+-]?{_INDEX_ATOM}(?:\s*[+-]\s*{_INDEX_ATOM})*"
    rf")$"
)
_NEG_POWER_SUFFIX_RE = re.compile(
    r"^\^\{?(?:-(?:\\ell|[a-z0-9]+)|\\dagger|\\top)\}?$"
)
_INDEX_SUP_SUFFIX_RE = re.compile(
    rf"^\^\{{?(?:[+-]?{_INDEX_ATOM}(?:\s*[+-]\s*{_INDEX_ATOM})*|\\dagger|\\top)\}}?$"
)
_SITE_SUB_SUFFIX_RE = re.compile(
    r"^_(?:\{([^{}]+)\}|([A-Za-z0-9]|\\ell))(?:\^\{?(?:[+-]?(?:\\ell|[A-Za-z0-9]+)|\\dagger|\\top|\*)\}?)*$"
)
_BARE_LOWER_DUMMY_RE = re.compile(
    r"\\(?:sum|prod|bigoplus|bigotimes|bigcup|bigcap)_\{?\s*([a-zA-Z])(?:\b|[=\\,\s])"
)


def _extract_bare_lower_stems_for_counts(math_tex: str) -> list[str]:
    """Extract bare single lowercase variable stems (e.g. `h`, `s`) for symbol-family frequency counts."""
    inner = math_tex.strip()
    if inner.startswith("$$") and inner.endswith("$$") and len(inner) >= 4:
        inner = inner[2:-2]
    elif inner.startswith(r"\[") and inner.endswith(r"\]") and len(inner) >= 4:
        inner = inner[2:-2]
    elif inner.startswith(r"\(") and inner.endswith(r"\)") and len(inner) >= 4:
        inner = inner[2:-2]
    elif inner.startswith("$") and inner.endswith("$") and len(inner) >= 2:
        inner = inner[1:-1]
    inner = re.sub(r"\\label\{[^}]*\}", " ", inner)
    inner = re.sub(r"\\(?:text|textrm|textbf|textit|mbox|mathrm|operatorname)\{[^{}]*\}", " ", inner)
    dummies = set(_BARE_LOWER_DUMMY_RE.findall(inner))
    no_cmds = re.sub(r"\\[A-Za-z@]+", " ", inner)
    no_sub = re.sub(r"[_^](?:\{[^{}]*\}|[A-Za-z0-9*])", " ", no_cmds)
    found: list[str] = []
    for m in re.finditer(r"(?<![A-Za-z])([a-z])(?![A-Za-z])", no_sub):
        ch = m.group(1)
        if ch not in dummies and ch not in found:
            found.append(ch)
    return found


def _scan_once_used_symbols_or_terms(
    lines: list[SourceLine],
    custom_macros: dict[str, str],
    rules: ProjectRules | None,
    *,
    caption_line_keys: set[tuple[str, int]] | None = None,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> list[OnceUsedFinding]:
    """Flag main-prose symbols & coined modifiers used exactly 1 time in main text."""
    known_syms = set(rules.known_symbols) if rules else set()
    allowed_compounds = set(rules.allowed_compounds) if rules else set()
    allowed_jargon = {j.strip().lower() for j in (rules.allowed_jargon if rules else []) if j.strip()}

    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    prose_sym_locs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dm_sym_counts: Counter[str] = Counter()
    all_base_counts: Counter[str] = Counter()
    stem_counts: Counter[str] = Counter()

    term_locs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    term_surface: dict[str, str] = {}

    for ln, in_dm in annotated:
        if ln.region != "main":
            continue
        if caption_line_keys and (ln.file, ln.line_no) in caption_line_keys:
            continue
        cleaned = _strip_draft_annotations(ln.text)
        loc = f"{ln.file}:{ln.line_no}"

        if in_dm:
            for tok in extract_local_symbol_tokens([cleaned], known_symbols=known_syms):
                dm_sym_counts[tok] += 1
                all_base_counts[tok[0]] += 1
                st = _symbol_base_stem(tok)
                if st:
                    stem_counts[st] += 1
            for ch in _extract_bare_lower_stems_for_counts(cleaned):
                stem_counts[ch] += 1
            continue

        mres = _cached_mask_text(cleaned, mask_numbers=False, cache=mask_cache)
        for ph, tex in mres.mapping.items():
            if ph.startswith("<DMATH_"):
                for tok in extract_local_symbol_tokens([tex], known_symbols=known_syms):
                    dm_sym_counts[tok] += 1
                    all_base_counts[tok[0]] += 1
                    st = _symbol_base_stem(tok)
                    if st:
                        stem_counts[st] += 1
                for ch in _extract_bare_lower_stems_for_counts(tex):
                    stem_counts[ch] += 1
            elif ph.startswith("<MATH_"):
                for tok in extract_local_symbol_tokens([tex], known_symbols=known_syms):
                    all_base_counts[tok[0]] += 1
                    st = _symbol_base_stem(tok)
                    if st:
                        stem_counts[st] += 1
                    prose_sym_locs[tok].append((loc, cleaned.strip()[:120]))
                for ch in _extract_bare_lower_stems_for_counts(tex):
                    stem_counts[ch] += 1

        # Terms: coined hyphenated compounds + math-prefixed compounds (\tau-equivariant, *-isomorphism)
        prose_only = PLACEHOLDER_RE.sub(" PH ", mres.masked)
        for cmp_tok in find_coined_compounds(prose_only, allowed_compounds=allowed_compounds):
            norm = cmp_tok.lower()
            if norm in allowed_jargon:
                continue
            term_surface.setdefault(norm, cmp_tok)
            term_locs[norm].append((loc, cleaned.strip()[:120]))

        for mm in _MATH_PREFIX_COMPOUND_RE.finditer(mres.masked):
            ph, suffix = mm.group(1), mm.group(2)
            raw_math = mres.mapping.get(ph, "")
            inner = raw_math.strip()
            if inner.startswith("$") and inner.endswith("$"):
                inner = inner[1:-1].strip()
            elif inner.startswith(r"\(") and inner.endswith(r"\)"):
                inner = inner[2:-2].strip()
            if not inner or len(inner) > 24 or any(op in inner for op in ("=", "<", ">", "\\sum", "\\prod")):
                continue
            if suffix.lower() in _STD_MATH_COMPOUND_SUFFIXES:
                continue
            surface = f"{inner}-{suffix}"
            norm = surface.lower()
            if (
                norm in STANDARD_HYPHEN_TERMS
                or norm in STANDARD_PHYSICS_PHRASES
                or norm in allowed_jargon
                or norm in {c.lower() for c in allowed_compounds}
            ):
                continue
            term_surface.setdefault(norm, surface)
            term_locs[norm].append((loc, cleaned.strip()[:120]))

    findings: list[OnceUsedFinding] = []
    for tok, occs in sorted(prose_sym_locs.items()):
        if len(occs) != 1 or dm_sym_counts[tok] > 0:
            continue
        if tok in _STD_MATH_COMMANDS or tok in known_syms or _is_number_ring_symbol(tok, custom_macros):
            continue
        if re.search(r"_\{\s*\}", tok):
            continue
        # Require a non-trivial local symbol: subscripted/superscripted, tracked Greek, \mathcal/\mathfrak, or custom macro
        is_tracked_greek = tok in TRACKED_GREEK_MACROS or any(
            tok.startswith(g) or f"{{{g}}}" in tok for g in TRACKED_GREEK_MACROS
        )
        is_decorated = tok.startswith(("\\mathcal", "\\mathfrak", "\\tilde", "\\widetilde", "\\hat", "\\widehat", "\\bar", "\\overline"))
        is_custom = tok in custom_macros
        is_sub_sup = bool(re.search(r"[_^]", tok))
        if not (is_tracked_greek or is_decorated or is_custom or is_sub_sup):
            continue
        # Exempt concrete site indices of frequent Pauli operators (e.g. Z_0, X_1, Z_{j+2})
        if re.match(r"^[XYZ]'?_", tok) and all_base_counts[tok[0]] >= 3:
            continue
        # Exempt negative powers/inverses and routine indexed/powered instances of frequent base symbol families
        stem = _symbol_base_stem(tok)
        if stem and tok.startswith(stem) and len(tok) > len(stem):
            tok_suffix = tok[len(stem) :].lstrip("'")
            if stem_counts[stem] >= 2 and _NEG_POWER_SUFFIX_RE.fullmatch(tok_suffix):
                continue
            if stem_counts[stem] >= 3:
                if _INDEX_SUP_SUFFIX_RE.fullmatch(tok_suffix):
                    continue
                m_sub = _SITE_SUB_SUFFIX_RE.fullmatch(tok_suffix)
                if m_sub:
                    sub_inner = (m_sub.group(1) or m_sub.group(2) or "").strip()
                    if _INDEX_SUB_CONTENT_RE.fullmatch(sub_inner):
                        continue
        loc, snippet = occs[0]
        findings.append(
            OnceUsedFinding(
                term=tok,
                kind="symbol",
                location=loc,
                context_snippet=snippet,
            )
        )

    for norm, occs in sorted(term_locs.items()):
        if len(occs) != 1:
            continue
        loc, snippet = occs[0]
        findings.append(
            OnceUsedFinding(
                term=term_surface[norm],
                kind="term",
                location=loc,
                context_snippet=snippet,
            )
        )

    return findings[:60]


def _scan_abstract_symbol_budget(
    lines: list[SourceLine],
    main_profile: str,
    rules: ProjectRules | None = None,
) -> dict[str, Any]:
    abs_lines = [
        cleaned
        for ln in lines
        if ln.region == "abstract"
        for cleaned in [re.sub(r"\\(?:begin|end)\{abstract\}", "", _strip_draft_annotations(ln.text)).strip()]
        if cleaned
    ]
    abs_text = "\n".join(abs_lines).strip()
    if not abs_text:
        return {"profile": main_profile, "checked": False, "disallowed_symbols": [], "count": 0, "passed": True}
    if main_profile != "prl_main":
        return {"profile": main_profile, "checked": False, "disallowed_symbols": [], "count": 0, "passed": True}
    disallowed = check_abstract_symbol_budget(
        abs_text,
        is_raw_latex=True,
        abstract_core_symbols=rules.abstract_core_symbols if rules else None,
        known_symbols=rules.known_symbols if rules else None,
    )
    return {
        "profile": main_profile,
        "checked": True,
        "disallowed_symbols": disallowed,
        "count": len(disallowed),
        "passed": len(disallowed) == 0,
    }


def _symbol_aliases_for_audit(sym: str, custom_macros: dict[str, str]) -> set[str]:
    aliases = set(expand_symbol_aliases(sym))
    if sym in custom_macros:
        aliases |= expand_symbol_aliases(custom_macros[sym])
    return {a for a in aliases if a}


def _scan_core_symbol_anchor_audit(
    lines: list[SourceLine],
    root_dir: Path,
    custom_macros: dict[str, str],
    caption_line_keys: set[tuple[str, int]],
    figures: list[FigureFinding],
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    pdf_cache: dict[str, dict[str, Any]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> list[CoreSymbolAuditItem]:
    """Audit Top-5 high-frequency main-text symbols for high-visibility first-use anchors."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    main_counts: Counter[str] = Counter()
    first_prose_hit: dict[str, tuple[int, SourceLine, str]] = {}
    first_any_hit: dict[str, tuple[int, SourceLine, str]] = {}
    display_eq_lines: list[tuple[int, SourceLine, set[str]]] = []

    main_line_keys = {(ln.file, ln.line_no) for ln in lines if ln.region == "main"}

    # Cache figure PDF extracted text + caption text per section/file (main region only; reuse pdf_cache)
    inline_pdf_texts_by_file: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for ln in lines:
        if ln.region != "main":
            continue
        for im in _INCLUDEGRAPHICS_RE.finditer(ln.text):
            resolved = _resolve_graphic_file(im.group(1).strip(), root_dir)
            if resolved is not None and str(resolved).lower().endswith(".pdf"):
                info = _get_cached_pdf_info(resolved, pdf_cache)
                if info.get("available") and info.get("full_text"):
                    inline_pdf_texts_by_file[ln.file].append((ln.line_no, str(info["full_text"])))

    fig_texts_by_file: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for fig in figures:
        if (fig.file, fig.line_no) not in main_line_keys:
            continue
        combined_fig_txt = fig.caption_preview + "\n" + fig.pdf_text_preview
        for img_path in fig.image_paths:
            if img_path.lower().endswith(".pdf"):
                info = _get_cached_pdf_info(img_path, pdf_cache)
                if info.get("available") and info.get("full_text"):
                    combined_fig_txt += "\n" + str(info["full_text"])
        if combined_fig_txt.strip():
            fig_texts_by_file[fig.file].append((fig.line_no, combined_fig_txt))

    for idx, (ln, in_dm) in enumerate(annotated):
        if ln.region != "main":
            continue
        cleaned = _strip_draft_annotations(ln.text)
        is_cap = (ln.file, ln.line_no) in caption_line_keys

        if in_dm:
            syms = _extract_symbols_from_math(cleaned, custom_macros)
            filtered = [s for s in syms if not _is_number_ring_symbol(s, custom_macros)]
            display_eq_lines.append((idx, ln, set(filtered)))
            for s in filtered:
                main_counts[s] += 1
                if s not in first_any_hit:
                    first_any_hit[s] = (idx, ln, s)
            continue

        mres = _cached_mask_text(cleaned, mask_numbers=False, cache=mask_cache)
        for ph, tex in mres.mapping.items():
            if not ph.startswith(("<MATH_", "<DMATH_")):
                continue
            syms = [
                s
                for s in _extract_symbols_from_math(tex, custom_macros)
                if not _is_number_ring_symbol(s, custom_macros)
            ]
            if ph.startswith("<DMATH_"):
                display_eq_lines.append((idx, ln, set(syms)))
            for s in syms:
                main_counts[s] += 1
                if s not in first_any_hit:
                    first_any_hit[s] = (idx, ln, tex)
                if not is_cap and ph.startswith("<MATH_") and s not in first_prose_hit:
                    first_prose_hit[s] = (idx, ln, tex)

    # Prefer non-trivial domain symbols (custom macros, Greek, decorated, H/O/S/Q) with >=3 main occurrences
    ranked = [
        (sym, cnt)
        for sym, cnt in sorted(main_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt >= 3 and sym not in {"X", "Y", "Z"}
    ][:5]
    if not ranked:
        ranked = [
            (sym, cnt)
            for sym, cnt in sorted(main_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if cnt >= 3
        ][:5]

    # Map paragraph_id -> lines in main (excluding captions/display-math-only lines)
    para_lines: dict[tuple[str, int], list[tuple[int, SourceLine]]] = defaultdict(list)
    for idx, (ln, in_dm) in enumerate(annotated):
        if ln.region == "main" and not in_dm and (ln.file, ln.line_no) not in caption_line_keys:
            para_lines[(ln.file, ln.paragraph_id)].append((idx, ln))

    # Map section boundaries in `annotated` for same-section figure lookup
    sec_id_by_idx: dict[int, int] = {}
    cur_sec = 0
    for idx, (ln, _dm) in enumerate(annotated):
        if _SECTION_HEAD_RE.search(ln.text):
            cur_sec += 1
        sec_id_by_idx[idx] = cur_sec

    items: list[CoreSymbolAuditItem] = []
    for sym, cnt in ranked:
        hit = first_prose_hit.get(sym) or first_any_hit.get(sym)
        if hit is None:
            continue
        hit_idx, hit_ln, hit_tex = hit
        loc_str = f"{hit_ln.file}:{hit_ln.line_no}"
        p_entries = para_lines.get((hit_ln.file, hit_ln.paragraph_id), [(hit_idx, hit_ln)])

        # Compute paragraph word count and word offset before first occurrence
        para_wc = 0
        word_offset = 0
        seen_hit = False
        for e_idx, e_ln in p_entries:
            e_clean = _strip_draft_annotations(e_ln.text)
            mres_e = mask_text(e_clean, mask_numbers=True, preserve_comments=False)
            if e_idx == hit_idx and not seen_hit:
                seen_hit = True
                pos = e_clean.find(hit_tex)
                prefix_raw = e_clean[:pos] if pos >= 0 else ""
                pref_m = mask_text(prefix_raw, mask_numbers=True, preserve_comments=False)
                pref_prose = PLACEHOLDER_RE.sub(" ", pref_m.masked)
                word_offset = para_wc + len(re.findall(r"[A-Za-z0-9]+", pref_prose))
            e_prose = PLACEHOLDER_RE.sub(" ", mres_e.masked)
            para_wc += len(re.findall(r"[A-Za-z0-9]+", e_prose))

        # Check high-visibility anchors
        anchor_type: str | None = None
        aliases = _symbol_aliases_for_audit(sym, custom_macros)

        # 1. Display equation in same paragraph or ±2 lines containing/defining symbol
        for eq_idx, eq_ln, eq_syms in display_eq_lines:
            if eq_ln.file != hit_ln.file:
                continue
            in_same_para = eq_ln.paragraph_id == hit_ln.paragraph_id
            near_lines = abs(eq_ln.line_no - hit_ln.line_no) <= 2 or abs(eq_idx - hit_idx) <= 4
            if (in_same_para or near_lines) and (sym in eq_syms or any(a in eq_ln.text for a in aliases)):
                anchor_type = "display_equation"
                break

        # 2. Same/adjacent line contains \emph/\textbf or sits inside definition/theorem
        if anchor_type is None:
            win_start = max(0, hit_idx - 2)
            win_end = min(len(annotated), hit_idx + 3)
            for w_idx in range(win_start, win_end):
                w_ln = annotated[w_idx][0]
                if w_ln.file != hit_ln.file:
                    continue
                if re.search(r"\\(?:emph|textbf)\{|\\begin\{(?:definition|theorem|proposition|lemma)\*?\}", w_ln.text):
                    if abs(w_ln.line_no - hit_ln.line_no) <= 1 or w_ln.paragraph_id == hit_ln.paragraph_id:
                        anchor_type = "definition_or_emphasis"
                        break

        # 3. Inline/same-section figure PDF text or caption explicitly featuring symbol or Greek Unicode glyph
        if anchor_type is None:
            hit_sec = sec_id_by_idx.get(hit_idx, 0)
            # Check inline PDFs in same file / section
            for img_lno, pdf_txt in [
                *inline_pdf_texts_by_file.get(hit_ln.file, []),
                *fig_texts_by_file.get(hit_ln.file, []),
            ]:
                # Match same section or within 25 lines
                img_idx = next(
                    (i for i, (xln, _) in enumerate(annotated) if xln.file == hit_ln.file and xln.line_no == img_lno),
                    None,
                )
                same_sec = img_idx is not None and sec_id_by_idx.get(img_idx, -1) == hit_sec
                if same_sec or abs(img_lno - hit_ln.line_no) <= 25:
                    if any(
                        (
                            re.search(r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])", pdf_txt)
                            if (a[0].isalnum() and a[-1].isalnum())
                            else (a in pdf_txt)
                        )
                        for a in aliases
                        if len(a) >= 1 and a not in {"(", ")"}
                    ):
                        anchor_type = "figure_anchor"
                        break

        has_anchor = anchor_type is not None
        buried = (not has_anchor) and (para_wc > 120) and (word_offset >= 25)
        items.append(
            CoreSymbolAuditItem(
                symbol=sym,
                occurrences_main=cnt,
                first_main=loc_str,
                paragraph_word_count=para_wc,
                has_high_visibility_anchor=has_anchor,
                anchor_type=anchor_type,
                buried=buried,
            )
        )

    return items


def _scan_inter_paragraph_cohesion(
    lines: list[SourceLine],
    custom_macros: dict[str, str],
    caption_line_keys: set[tuple[str, int]],
    rules: ProjectRules | None,
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> list[CohesionAlert]:
    """Run `INTER_PARAGRAPH_COHESION_CHECK` (defined_then_dropped, unintroduced_outlook_detail, fragmented_concept)."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    blocks = _iter_paragraph_blocks(
        lines,
        caption_line_keys,
        regions=("main",),
        annotated_lines=annotated,
    )
    if not blocks:
        return []

    known_syms = set(rules.known_symbols) if rules else set()
    known_acrs = set(COMMON_PHYSICS_ACRONYMS) | (set(rules.known_acronyms) if rules else set())
    alerts: list[CohesionAlert] = []

    # Pre-compute symbol sets, single mask result, and prose metadata per block
    block_mres: list[Any] = []
    block_syms: list[set[str]] = []
    block_emph_defs: list[set[str]] = []
    block_numbers: list[set[str]] = []
    block_acrs: list[set[str]] = []
    block_defined_acrs: list[set[str]] = []

    for blk in blocks:
        txt = blk["text"]
        mres = _cached_mask_text(txt, mask_numbers=False, cache=mask_cache)
        block_mres.append(mres)
        raw_maths = [v for k, v in mres.mapping.items() if k.startswith(("<MATH_", "<DMATH_"))]
        syms = set(extract_local_symbol_tokens(raw_maths, known_symbols=known_syms))
        block_syms.append(syms)

        prose_no_ph = PLACEHOLDER_RE.sub(" PH ", mres.masked)
        block_numbers.append(set(re.findall(r"\b\d+\b", txt)))
        block_defined_acrs.append(set(_ACRONYM_DEF_RE.findall(prose_no_ph)))
        block_acrs.append(
            {
                a
                for a in _ACRONYM_USE_RE.findall(prose_no_ph)
                if a != "PH" and a not in known_acrs
            }
        )

        emphs: set[str] = set()
        for em in _EXPLICIT_TERM_DEF_CUES_RE.finditer(txt):
            val = next((g for g in em.groups() if g), "")
            norm = re.sub(r"\s+", " ", val.strip().lower())
            if norm and len(norm.split()) >= 2 and norm not in STANDARD_PHYSICS_PHRASES:
                emphs.add(norm)
        block_emph_defs.append(emphs)

    # Collect display-math symbol events in document order (both prior & later display eqs count as uses)
    dm_events: list[tuple[int, int, set[str]]] = []
    dm_syms_by_sec: dict[int, set[str]] = defaultdict(set)
    cur_sec_idx = 0
    for ann_idx, (ln, in_dm) in enumerate(annotated):
        if _SECTION_HEAD_RE.search(ln.text) and ln.region != "preamble":
            cur_sec_idx += 1
        if ln.region == "main" and in_dm:
            dm_toks = set(extract_local_symbol_tokens([ln.text], known_symbols=known_syms))
            if dm_toks:
                dm_events.append((ann_idx, cur_sec_idx, dm_toks))
                dm_syms_by_sec[cur_sec_idx].update(dm_toks)

    # Precompute suffix unions of block symbols + section display-math symbols
    n_blocks = len(blocks)
    suffix_block_syms: list[set[str]] = [set() for _ in range(n_blocks + 1)]
    for j in range(n_blocks - 1, -1, -1):
        suffix_block_syms[j] = suffix_block_syms[j + 1] | block_syms[j]

    # 1. defined_then_dropped (skip symbols already established in prior paragraphs or prior display math)
    seen_dropped: set[str] = set()
    prior_syms: set[str] = set()
    dm_ptr = 0
    for i, blk in enumerate(blocks):
        blk_start_idx = int(blk.get("start_idx", 0))
        while dm_ptr < len(dm_events) and dm_events[dm_ptr][0] < blk_start_idx:
            prior_syms.update(dm_events[dm_ptr][2])
            dm_ptr += 1

        sec_idx = blk["section_idx"]
        same_sec_later = any(blocks[j]["section_idx"] == sec_idx for j in range(i + 1, n_blocks))
        if same_sec_later:
            prior_stems = {_symbol_base_stem(s) for s in prior_syms}
            all_later_syms = set(suffix_block_syms[i + 1])
            for s_idx, dm_set in dm_syms_by_sec.items():
                if s_idx >= sec_idx:
                    all_later_syms.update(dm_set)
            all_later_stems = {_symbol_base_stem(s) for s in all_later_syms}
            # Check symbols introduced with local naming/definition cues in this paragraph
            mres = block_mres[i]
            for ph, tex in mres.mapping.items():
                if not ph.startswith("<MATH_"):
                    continue
                pos = mres.masked.find(ph)
                ctx_win = mres.masked[max(0, pos - 45) : min(len(mres.masked), pos + len(ph) + 45)]
                has_intro_cue = bool(
                    _EXPLICIT_DEF_CUE_RE.search(ctx_win)
                    or _ROLE_NOUN_BEFORE_RE.search(mres.masked[max(0, pos - 35) : pos].rstrip(" ~"))
                    or re.search(r"\b(?:pins|fixes|yields|gives|assigns)\b", ctx_win, re.IGNORECASE)
                    or any(op in tex for op in ("=", ":=", r"\equiv"))
                )
                if not has_intro_cue:
                    continue
                for sym in extract_local_symbol_tokens([tex], known_symbols=known_syms):
                    if sym in seen_dropped or sym in _STD_MATH_COMMANDS or _is_number_ring_symbol(sym, custom_macros):
                        continue
                    if re.search(r"_\{\s*\}", sym):
                        continue
                    if re.match(r"^[XYZ]'?(?:_|$)", sym):
                        continue
                    # Must be local/named (tracked Greek with sub/sup, decorated, custom macro, or subscripted)
                    is_local = (
                        bool(re.search(r"[_^]", sym))
                        or sym in custom_macros
                        or sym.startswith(("\\mathcal", "\\mathfrak", "\\tilde", "\\widetilde"))
                    )
                    if not is_local:
                        continue
                    stem = _symbol_base_stem(sym)
                    # P0-2: Never flag a symbol already established in earlier paragraphs / display equations
                    if sym in prior_syms or (stem and stem in prior_stems):
                        continue
                    if sym not in all_later_syms and (not stem or stem not in all_later_stems):
                        seen_dropped.add(sym)
                        alerts.append(
                            CohesionAlert(
                                kind="defined_then_dropped",
                                target=sym,
                                location=f"{blk['file']}:{blk['start_line']}",
                                detail=(
                                    f"Symbol '{sym}' is introduced in '{blk['section']}' ({blk['file']}:{blk['start_line']}) "
                                    "but never referenced in subsequent paragraphs of this section or later main text."
                                ),
                            )
                        )

        prior_syms.update(block_syms[i])

    # 2. unintroduced_outlook_detail
    seen_outlook: set[str] = set()
    for i, blk in enumerate(blocks):
        if not _OUTLOOK_TITLE_RE.search(blk["section"]):
            continue
        prior_nums: set[str] = set()
        prior_acrs: set[str] = set()
        for j in range(i):
            if blocks[j]["section_idx"] < blk["section_idx"]:
                prior_nums.update(block_numbers[j])
                prior_acrs.update(block_acrs[j])
                prior_acrs.update(block_defined_acrs[j])

        txt = blk["text"]
        for m in _OUTLOOK_NUMERIC_DETAIL_RE.finditer(txt):
            span = re.sub(r"\s+", " ", m.group(0)).strip()
            nums = re.findall(r"\d+", span)
            if any(num not in prior_nums for num in nums):
                key = f"num:{span.lower()}"
                if key not in seen_outlook:
                    seen_outlook.add(key)
                    alerts.append(
                        CohesionAlert(
                            kind="unintroduced_outlook_detail",
                            target=span,
                            location=f"{blk['file']}:{blk['start_line']}",
                            detail=(
                                f"Outlook/Discussion section '{blk['section']}' introduces concrete numeric size "
                                f"'{span}' not established in earlier main-text sections."
                            ),
                        )
                    )

        for acr in sorted(block_acrs[i]):
            if acr not in prior_acrs and acr not in block_defined_acrs[i]:
                key = f"acr:{acr}"
                if key not in seen_outlook:
                    seen_outlook.add(key)
                    alerts.append(
                        CohesionAlert(
                            kind="unintroduced_outlook_detail",
                            target=acr,
                            location=f"{blk['file']}:{blk['start_line']}",
                            detail=(
                                f"Outlook/Discussion section '{blk['section']}' uses unexpanded acronym "
                                f"'{acr}' absent from earlier main-text sections."
                            ),
                        )
                    )

    # 3. fragmented_concept
    emph_occurrences: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for blk, emphs in zip(blocks, block_emph_defs):
        for term in emphs:
            emph_occurrences[term].append(blk)

    for term, occ_blks in sorted(emph_occurrences.items()):
        distinct_secs = {b["section_idx"] for b in occ_blks}
        if len(distinct_secs) < 2:
            continue
        later_has_xref = any(
            re.search(r"\\(?:ref|eqref|extref)\b|\bSec\.", b["text"])
            for b in occ_blks[1:]
        )
        if not later_has_xref:
            alerts.append(
                CohesionAlert(
                    kind="fragmented_concept",
                    target=term,
                    location=f"{occ_blks[0]['file']}:{occ_blks[0]['start_line']}",
                    detail=(
                        f"Concept '{term}' is re-defined across {len(distinct_secs)} separate main sections "
                        "without an explicit cross-reference."
                    ),
                )
            )

    return alerts[:40]


def _find_heaviest_paren_sentence(masked_text: str) -> tuple[int, str]:
    """Identify the sentence index and cleaned snippet with the highest prose-parenthetical load."""
    sents = split_prose_sentences_for_lint(masked_text)
    if not sents:
        return 0, re.sub(r"\s+", " ", PLACEHOLDER_RE.sub(" ", masked_text)).strip()[:100]
    best_idx = 0
    best_cnt = -1
    for s_idx, sent in enumerate(sents):
        p_cnt = count_prose_parentheticals(sent)
        if p_cnt > best_cnt:
            best_cnt = p_cnt
            best_idx = s_idx
    snippet = re.sub(r"\s+", " ", PLACEHOLDER_RE.sub(" ", sents[best_idx])).strip()[:100]
    return best_idx, snippet


_SETUP_DEF_SECTION_RE = re.compile(
    r"\b(?:setup|model|models|notation|definitions?|formalism|preliminar(?:y|ies)|conventions?)\b",
    re.IGNORECASE,
)
_DEF_PARA_CUE_RE = re.compile(
    r"\b(?:we\s+(?:define|introduce|denote|set|write)|"
    r"where\b[^.]{0,45}\b(?:denotes?|is|are|gives?|sets?)|"
    r"is\s+defined\s+(?:as|by)|stands\s+for)\b|:=|\\equiv|\\coloneqq",
    re.IGNORECASE,
)


def _is_setup_or_definition_block(
    blk: dict[str, Any],
    raw_blk: str,
    mres: Any,
    dm_line_indices: list[int],
) -> bool:
    """Heuristically identify routine PRL setup/notation/definition paragraphs."""
    sec_title = str(blk.get("section") or "")
    if _SETUP_DEF_SECTION_RE.search(sec_title):
        return True
    if not _DEF_PARA_CUE_RE.search(raw_blk):
        return False
    # Require nearby display equation or inline definitional equation (`=`, `:=`, `\equiv`, `\coloneqq`)
    start_i = int(blk.get("start_idx", 0))
    end_i = int(blk.get("end_idx", start_i))
    pos = bisect_right(dm_line_indices, start_i - 4)
    has_adjacent_dm = pos < len(dm_line_indices) and dm_line_indices[pos] <= end_i + 3
    if has_adjacent_dm:
        return True
    return any(
        any(op in v for op in ("=", ":=", r"\equiv", r"\coloneqq"))
        for k, v in mres.mapping.items()
        if k.startswith(("<MATH_", "<DMATH_"))
    )


def _scan_paragraph_and_sentence_loads(
    lines: list[SourceLine],
    caption_line_keys: set[tuple[str, int]],
    figures: list[FigureFinding],
    rules: ProjectRules | None,
    known_acronyms: set[str],
    main_profile: str,
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    fig_blocks: list[dict[str, Any]] | None = None,
    once_used_symbols: set[str] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
    remediation_cap: int | None = None,
    main_decay_words: int = DEFAULT_MAIN_SYMBOL_DECAY_WORDS,
    main_decay_sections: int = DEFAULT_MAIN_SYMBOL_DECAY_SECTIONS,
    sm_decay_words: int = DEFAULT_SM_SYMBOL_DECAY_WORDS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run three-track `CONCEPT_DENSITY_ALERT` & `SENTENCE_LOAD_METRICS` in document order with remediation."""
    from asr.density_remediation import build_density_remediation

    para_alerts: list[dict[str, Any]] = []
    remed_inputs: list[tuple[dict[str, Any], str, Any, str, str, set[str], dict[str, Any], dict[str, Any]]] = []
    sent_alerts: list[dict[str, Any]] = []

    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    blocks = _iter_paragraph_blocks(
        lines,
        caption_line_keys,
        regions=("main", "appendix", "supplement"),
        annotated_lines=annotated,
    )

    # Track top-level section index (level == 1: \section, \letterhead) in `main` across `annotated`
    top_sec_by_ann_idx: list[int] = []
    cur_top_sec = 0
    for ln, _in_dm in annotated:
        if ln.region == "main":
            hm_sec = _SECTION_HEAD_RE.search(_strip_draft_annotations(ln.text))
            if hm_sec and hm_sec.group(1) in ("section", "letterhead"):
                cur_top_sec += 1
        top_sec_by_ann_idx.append(cur_top_sec)

    # Collect display-math events in document order (Abstract does NOT pre-warm Main)
    dm_events: list[tuple[int, str, str]] = []
    dm_main_indices: list[int] = []
    for ann_idx, (ln, in_dm) in enumerate(annotated):
        if in_dm and ln.region in ("main", "appendix", "supplement"):
            dm_events.append((ann_idx, ln.region, _strip_draft_annotations(ln.text)))
            if ln.region == "main":
                dm_main_indices.append(ann_idx)

    exempt_set: set[str] = {s.strip() for s in (rules.known_symbols if rules else []) if s and s.strip()}
    seen_main_stems: set[str] = set()
    main_word_offset = 0
    last_seen_main: dict[str, tuple[int, int]] = {}
    entered_sm = main_profile == "sm_appendix"
    sm_word_offset = 0
    last_seen_sm: dict[str, int] = {}
    dm_ptr = 0

    def _enter_sm_if_needed(reg: str) -> None:
        nonlocal entered_sm, sm_word_offset, last_seen_sm
        if reg in ("appendix", "supplement") and not entered_sm:
            entered_sm = True
            sm_word_offset = 0
            last_seen_sm = {s: 0 for s in seen_main_stems}

    def _record_dm_event(reg: str, dm_text: str, ann_idx: int) -> None:
        _enter_sm_if_needed(reg)
        stems = extract_prose_symbol_stems([dm_text], known_symbols=exempt_set)
        if not stems:
            return
        if reg in ("appendix", "supplement") or entered_sm:
            for st in stems:
                last_seen_sm[st] = sm_word_offset
        else:
            seen_main_stems.update(stems)
            dm_sec = top_sec_by_ann_idx[ann_idx] if ann_idx < len(top_sec_by_ann_idx) else 0
            for st in stems:
                last_seen_main[st] = (main_word_offset, dm_sec)

    for blk in blocks:
        blk_start_idx = int(blk.get("start_idx", 0))
        while dm_ptr < len(dm_events) and dm_events[dm_ptr][0] < blk_start_idx:
            _record_dm_event(dm_events[dm_ptr][1], dm_events[dm_ptr][2], dm_events[dm_ptr][0])
            dm_ptr += 1

        reg = str(blk["region"])
        _enter_sm_if_needed(reg)
        prof = "sm_appendix" if reg in ("appendix", "supplement") else main_profile
        is_sm_ctx = prof == "sm_appendix"
        loc = f"{blk['file']}:{blk['start_line']}"
        blk_top_sec = top_sec_by_ann_idx[blk_start_idx] if blk_start_idx < len(top_sec_by_ann_idx) else 0

        raw_blk = blk["text"].replace("\r\n", "\n").replace("\r", "\n").strip()
        mres = _cached_mask_text(raw_blk, mask_numbers=True, cache=mask_cache)

        if is_sm_ctx:
            prior_set = set(last_seen_sm.keys())
            reintro_set = {
                s for s, prev_off in last_seen_sm.items() if (sm_word_offset - prev_off) >= sm_decay_words
            }
        else:
            prior_set = set(seen_main_stems)
            reintro_set = {
                s
                for s, (prev_off, prev_sec) in last_seen_main.items()
                if (main_word_offset - prev_off) >= main_decay_words
                or (blk_top_sec - prev_sec) >= main_decay_sections
            }

        is_def_para = (
            prof == "prl_main"
            and _is_setup_or_definition_block(blk, raw_blk, mres, dm_main_indices)
        )

        dens = compute_concept_density(
            raw_blk,
            is_raw_latex=True,
            rules=rules,
            known_acronyms=known_acronyms,
            profile=prof,
            is_definition_paragraph=is_def_para,
            prior_symbols=prior_set,
            reintroduced_symbols=reintro_set,
            exempt_symbols=exempt_set,
            mask_res=mres,
        )
        sload = analyze_sentence_load(
            raw_blk,
            is_raw_latex=True,
            profile=prof,
            mask_res=mres,
        )

        if dens["triggered"]:
            alert_item: dict[str, Any] = {
                "rule_id": "CONCEPT_DENSITY_ALERT",
                "region": reg,
                "section": blk["section"],
                "paragraph_id": blk["paragraph_id"],
                "location": loc,
                "profile": prof,
                "is_definition_paragraph": bool(dens.get("is_definition_paragraph", False)),
                "word_count": dens["word_count"],
                "concept_load": dens["concept_load"],
                "concept_density_per_100w": dens["concept_density_per_100w"],
                "new_symbols_count": dens["new_symbols_count"],
                "novel_symbols_count": dens.get("novel_symbols_count", dens["new_symbols_count"]),
                "reintroduced_symbols_count": dens.get("reintroduced_symbols_count", 0),
                "reused_symbols_count": dens.get("reused_symbols_count", 0),
                "active_symbols_count": dens.get("active_symbols_count", dens["new_symbols_count"]),
                "new_terms_count": dens["new_terms_count"],
                "prose_paren_pairs": dens["prose_paren_pairs"],
                "prose_cognitive_load": dens.get("prose_cognitive_load", 0.0),
                "prose_density_per_100w": dens.get("prose_density_per_100w", 0.0),
                "trigger_reasons": list(dens.get("trigger_reasons", [])),
            }
            para_alerts.append(alert_item)
            remed_inputs.append(
                (alert_item, raw_blk, mres, prof, reg, prior_set - reintro_set, dens, sload)
            )

        if sload["long_sentence_count"] > 0:
            long_list = sload.get("long_sentences") or []
            if long_list:
                worst_long = max(long_list, key=lambda x: int(x.get("word_count", 0)))
                culp_idx = int(worst_long.get("index", 0))
                culp_snip = str(worst_long.get("snippet", ""))[:100]
            else:
                culp_idx, culp_snip = 0, ""
            sent_alerts.append(
                {
                    "rule_id": "SENTENCE_LOAD_LONG_SENTENCE",
                    "region": reg,
                    "section": blk["section"],
                    "paragraph_id": blk["paragraph_id"],
                    "location": loc,
                    "profile": prof,
                    "max_sentence_words": sload["max_sentence_words"],
                    "long_sentence_count": sload["long_sentence_count"],
                    "prose_paren_count": sload["prose_paren_count"],
                    "max_sentence_parens": sload["max_sentence_parens"],
                    "sentence_load_level": sload["sentence_load_level"],
                    "culprit_sentence_index": culp_idx,
                    "culprit_sentence_snippet": culp_snip,
                }
            )
        if sload["max_sentence_parens"] >= 2 or sload["prose_paren_count"] >= 4:
            p_idx, p_snip = _find_heaviest_paren_sentence(mres.masked)
            sent_alerts.append(
                {
                    "rule_id": "SENTENCE_LOAD_PARENS",
                    "region": reg,
                    "section": blk["section"],
                    "paragraph_id": blk["paragraph_id"],
                    "location": loc,
                    "profile": prof,
                    "max_sentence_words": sload["max_sentence_words"],
                    "long_sentence_count": sload["long_sentence_count"],
                    "prose_paren_count": sload["prose_paren_count"],
                    "max_sentence_parens": sload["max_sentence_parens"],
                    "sentence_load_level": sload["sentence_load_level"],
                    "culprit_sentence_index": p_idx,
                    "culprit_sentence_snippet": p_snip,
                }
            )

        # Advance cumulative symbol state & SM word offset after evaluating this block
        raw_math_items = [v for k, v in mres.mapping.items() if k.startswith(("<MATH_", "<DMATH_"))]
        blk_stems = extract_prose_symbol_stems(raw_math_items, known_symbols=exempt_set)
        if is_sm_ctx:
            for st in blk_stems:
                last_seen_sm[st] = sm_word_offset
            sm_word_offset += int(dens.get("word_count", 0))
        else:
            seen_main_stems.update(blk_stems)
            for st in blk_stems:
                last_seen_main[st] = (main_word_offset, blk_top_sec)
            main_word_offset += int(dens.get("word_count", 0))

    # Attach compact remediation only to alerts that will be kept (avoids wasted work on truncated alerts)
    if remed_inputs:
        if remediation_cap is not None and len(remed_inputs) > remediation_cap:
            target_items = sorted(
                remed_inputs,
                key=lambda tup: (
                    0 if tup[0].get("region") == "main" else 1,
                    -len(tup[0].get("trigger_reasons") or ()),
                    -max(
                        float(tup[0].get("concept_density_per_100w", 0.0)),
                        float(tup[0].get("prose_density_per_100w", 0.0)),
                    ),
                    -float(tup[0].get("concept_load", 0.0)),
                    str(tup[0].get("location", "")),
                ),
            )[:remediation_cap]
        else:
            target_items = remed_inputs
        for alert_item, raw_blk, mres, prof, reg, seen_syms, dens, sload in target_items:
            remed = build_density_remediation(
                raw_blk,
                mask_res=mres,
                rules=rules,
                profile=prof,
                paper_once_used_symbols=(once_used_symbols if reg == "main" else None),
                seen_symbols=seen_syms,
                density_info=dens,
                sent_info=sload,
            )
            if remed:
                alert_item["remediation"] = remed

    # Also check figure captions for SENTENCE_LOAD_METRICS (reusing parsed fig_blocks)
    eff_fig_blocks = fig_blocks if fig_blocks is not None else _extract_figure_blocks(lines)[0]
    for fb in eff_fig_blocks:
        cap_raw = str(fb.get("cap_text", "")).strip()
        if not cap_raw:
            continue
        cap_text = _strip_draft_annotations(cap_raw).replace("\r\n", "\n").replace("\r", "\n").strip()
        if not cap_text:
            continue
        lbl = str(fb["label"]) if fb.get("label") else "figure"
        fname = str(fb["file"])
        fig_lno = int(fb["line_no"])
        fig_reg = str(fb["region"])
        prof = "sm_appendix" if fig_reg in ("appendix", "supplement") else main_profile
        cap_mres = _cached_mask_text(cap_text, mask_numbers=True, cache=mask_cache)
        sload = analyze_sentence_load(cap_text, is_raw_latex=True, profile=prof, mask_res=cap_mres)
        if sload["long_sentence_count"] > 0:
            long_list = sload.get("long_sentences") or []
            if long_list:
                worst_long = max(long_list, key=lambda x: int(x.get("word_count", 0)))
                culp_idx = int(worst_long.get("index", 0))
                culp_snip = str(worst_long.get("snippet", ""))[:100]
            else:
                culp_idx, culp_snip = 0, ""
            sent_alerts.append(
                {
                    "rule_id": "SENTENCE_LOAD_LONG_SENTENCE",
                    "region": fig_reg,
                    "section": f"figure:{lbl}",
                    "paragraph_id": 0,
                    "location": f"{fname}:{fig_lno}",
                    "profile": prof,
                    "max_sentence_words": sload["max_sentence_words"],
                    "long_sentence_count": sload["long_sentence_count"],
                    "prose_paren_count": sload["prose_paren_count"],
                    "max_sentence_parens": sload["max_sentence_parens"],
                    "sentence_load_level": sload["sentence_load_level"],
                    "culprit_sentence_index": culp_idx,
                    "culprit_sentence_snippet": culp_snip,
                }
            )
        if sload["max_sentence_parens"] >= 2 or sload["prose_paren_count"] >= 4:
            p_idx, p_snip = _find_heaviest_paren_sentence(cap_mres.masked)
            sent_alerts.append(
                {
                    "rule_id": "SENTENCE_LOAD_PARENS",
                    "region": fig_reg,
                    "section": f"figure:{lbl}",
                    "paragraph_id": 0,
                    "location": f"{fname}:{fig_lno}",
                    "profile": prof,
                    "max_sentence_words": sload["max_sentence_words"],
                    "long_sentence_count": sload["long_sentence_count"],
                    "prose_paren_count": sload["prose_paren_count"],
                    "max_sentence_parens": sload["max_sentence_parens"],
                    "sentence_load_level": sload["sentence_load_level"],
                    "culprit_sentence_index": p_idx,
                    "culprit_sentence_snippet": p_snip,
                }
            )

    return para_alerts, sent_alerts


_SM_REANCHOR_BACKREF_RE = re.compile(
    r"\\(?:ref|eqref|extref|cref|Cref|autoref)\s*\{|"
    r"\b(?:Secs?\.?|Sections?|Eqs?\.?|Equations?|Defs?\.?|Definitions?|"
    r"Thms?\.?|Theorems?|Lemmas?|Props?\.?|Propositions?|Cors?\.?|Corollar(?:y|ies)|"
    r"Apps?\.?|Appendices?)[\s~]+(?:\(?S?\d|[A-Z]\b|\\)",
    re.IGNORECASE,
)
_SM_LIST_DETECT_RE = re.compile(
    r"\\(?:begin|end)\{(?:itemize|enumerate)\}|\\item(?![A-Za-z])"
)
_SM_LIST_SPLIT_RE = re.compile(
    r"(?:\\begin\{(?:itemize|enumerate)\}(?:\[[^\]]*\])?"
    r"(?:\s*\\(?:setlength|setlist|itemsep|parskip|topsep|parsep)\b(?:\{[^{}]*\})*)*"
    r"|\\end\{(?:itemize|enumerate)\}"
    r"|\\item(?:\[[^\]]*\])?(?![A-Za-z]))"
)


def _split_sm_list_units(list_aware_text: str) -> list[str]:
    """Split an SM block containing `itemize`/`enumerate`/`\\item` into independent prose/item units."""
    if not _SM_LIST_DETECT_RE.search(list_aware_text):
        cleaned = list_aware_text.strip()
        return [cleaned] if cleaned else []
    units: list[str] = []
    for chunk in _SM_LIST_SPLIT_RE.split(list_aware_text):
        cleaned = chunk.strip()
        if cleaned:
            units.append(cleaned)
    return units


def _scan_dual_mode_and_sm_readability(
    lines: list[SourceLine],
    sections: list[SectionNode],
    caption_line_keys: set[tuple[str, int]],
    custom_macros: dict[str, str],
    rules: ProjectRules | None,
    main_profile: str,
    effective_profile: str,
    *,
    annotated_lines: list[tuple[SourceLine, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
    sm_decay_words: int = DEFAULT_SM_SYMBOL_DECAY_WORDS,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Run dual-mode `UNSPECIFIC_SM_CITE`, `SM_PARAGRAPH_WALL`, `SM_SYMBOL_REANCHOR_REMINDER`, `SM_ORPHAN_SECTION`."""
    dual_alerts: list[str] = []
    sm_alerts: list[dict[str, Any]] = []
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)

    # 1. UNSPECIFIC_SM_CITE in main text when main_profile == "prl_main"
    if main_profile == "prl_main":
        unspec_locs: list[str] = []
        for ln in lines:
            if ln.region != "main":
                continue
            cleaned = _strip_draft_annotations(ln.text)
            for cm in _SM_CITE_KEY_RE.finditer(cleaned):
                opt_bracket = cm.group(1) or ""
                keys = [k.strip() for k in cm.group(2).split(",")]
                if not any(re.search(r"\b(?:SM|Supp|Supplement|supp|supplemental)\b", k, re.IGNORECASE) for k in keys):
                    continue
                win_start = max(0, cm.start() - 60)
                win_end = min(len(cleaned), cm.end() + 60)
                window = cleaned[win_start:win_end]
                if _SM_LOCATOR_RE.search(opt_bracket) or _SM_LOCATOR_RE.search(window):
                    continue
                unspec_locs.append(f"{ln.file}:{ln.line_no}")
        if unspec_locs:
            dual_alerts.append(
                f"UNSPECIFIC_SM_CITE: Found {len(unspec_locs)} generic SM citation(s) without a specific "
                f"section/equation/figure locator ({', '.join(unspec_locs[:4])}) — cite e.g. `SM Sec.~Sx`."
            )

    # Determine whether SM/Appendix readability rules apply
    has_sm_lines = any(ln.region in ("appendix", "supplement") for ln in lines)
    sm_regions: tuple[str, ...]
    if effective_profile == "sm_appendix" and not has_sm_lines:
        sm_regions = ("main", "appendix", "supplement")
    elif has_sm_lines:
        sm_regions = ("appendix", "supplement")
    else:
        return dual_alerts, sm_alerts

    # 2. SM_PARAGRAPH_WALL (> 150 prose words per independent prose or list-item unit)
    sm_blocks = _iter_paragraph_blocks(
        lines,
        caption_line_keys,
        regions=sm_regions,
        annotated_lines=annotated,
    )
    for blk in sm_blocks:
        # Rebuild block text from `annotated[start_idx : end_idx + 1]` so `\begin{itemize}`/`\end{itemize}`
        # boundary lines (skipped by `_iter_paragraph_blocks`) stay visible for clean unit splitting.
        start_i = int(blk.get("start_idx", 0))
        end_i = int(blk.get("end_idx", start_i))
        raw_sub_lines: list[str] = []
        for sub_ln, sub_dm in annotated[start_i : end_i + 1]:
            if sub_ln.file != blk["file"] or sub_ln.paragraph_id != blk["paragraph_id"] or sub_dm:
                continue
            if (sub_ln.file, sub_ln.line_no) in caption_line_keys:
                continue
            cleaned_sub = _strip_draft_annotations(sub_ln.text)
            if cleaned_sub.strip():
                raw_sub_lines.append(cleaned_sub)
        list_aware = "\n".join(raw_sub_lines).replace("\r\n", "\n").replace("\r", "\n").strip()
        if not list_aware:
            list_aware = blk["text"].replace("\r\n", "\n").replace("\r", "\n").strip()

        has_list = bool(_SM_LIST_DETECT_RE.search(list_aware))
        units = _split_sm_list_units(list_aware) if has_list else [list_aware]
        unit_wcs: list[int] = []
        for unit in units:
            mres = _cached_mask_text(unit, mask_numbers=True, cache=mask_cache)
            prose = PLACEHOLDER_RE.sub(" ", mres.masked)
            unit_wcs.append(len(re.findall(r"[A-Za-z0-9]+", prose)))
        max_wc = max(unit_wcs, default=0)
        if max_wc > 150:
            unit_label = "list item / prose unit" if has_list else "paragraph"
            sm_alerts.append(
                {
                    "kind": "SM_PARAGRAPH_WALL",
                    "location": f"{blk['file']}:{blk['start_line']}",
                    "section": blk["section"],
                    "paragraph_id": blk["paragraph_id"],
                    "word_count": max_wc,
                    "detail": (
                        f"SM/Appendix {unit_label} at {blk['file']}:{blk['start_line']} has {max_wc} words (> 150w) — "
                        "split into shorter readable paragraphs."
                    ),
                }
            )

    # 3. SM_SYMBOL_REANCHOR_REMINDER (>= sm_decay_words absence strictly within SM/Appendix, resetting at main->SM boundary)
    known_syms = set(rules.known_symbols) if rules else set()
    sm_word_offset = 0
    last_seen_sm: dict[str, int] = {}
    reminded_syms: set[tuple[str, str]] = set()
    cur_sm_sec = "(SM)"

    def _is_reanchor_domain_sym(sym: str) -> bool:
        if sym in known_syms or _is_number_ring_symbol(sym, custom_macros) or sym in {"X", "Y", "Z"}:
            return False
        return (
            sym in custom_macros
            or sym in TRACKED_GREEK_MACROS
            or sym.startswith(("\\mathcal", "\\mathfrak"))
        )

    for ann_idx, (ln, in_dm) in enumerate(annotated):
        if ln.region not in sm_regions:
            continue
        hm = _SECTION_HEAD_RE.search(ln.text)
        if hm:
            extracted = _extract_braced_arg(ln.text, hm.end() - 1)
            if extracted:
                cur_sm_sec = extracted[0].strip()
        cleaned = _strip_draft_annotations(ln.text)

        if in_dm:
            # Refresh `last_seen_sm` inside display math without emitting reminders or running mask_text
            for sym in _extract_symbols_from_math(cleaned, custom_macros):
                if _is_reanchor_domain_sym(sym):
                    last_seen_sm[sym] = sm_word_offset
            continue

        mres = _cached_mask_text(cleaned, mask_numbers=True, cache=mask_cache)
        prose = PLACEHOLDER_RE.sub(" ", mres.masked)
        line_wc = len(re.findall(r"[A-Za-z0-9]+", prose))

        if (ln.file, ln.line_no) not in caption_line_keys:
            has_backref_nearby: bool | None = None
            for ph, tex in mres.mapping.items():
                if ph.startswith("<DMATH_"):
                    for sym in _extract_symbols_from_math(tex, custom_macros):
                        if _is_reanchor_domain_sym(sym):
                            last_seen_sm[sym] = sm_word_offset
                    continue
                if not ph.startswith("<MATH_"):
                    continue
                for sym in _extract_symbols_from_math(tex, custom_macros):
                    if not _is_reanchor_domain_sym(sym):
                        continue
                    prev_off = last_seen_sm.get(sym)
                    if prev_off is not None and (sm_word_offset - prev_off) >= sm_decay_words:
                        if has_backref_nearby is None:
                            prev_txt = (
                                annotated[ann_idx - 1][0].text
                                if ann_idx > 0 and annotated[ann_idx - 1][0].file == ln.file
                                else ""
                            )
                            next_txt = (
                                annotated[ann_idx + 1][0].text
                                if ann_idx + 1 < len(annotated) and annotated[ann_idx + 1][0].file == ln.file
                                else ""
                            )
                            has_backref_nearby = bool(
                                _SM_REANCHOR_BACKREF_RE.search(f"{prev_txt}\n{cleaned}\n{next_txt}")
                            )
                        if not has_backref_nearby:
                            rkey = (sym, cur_sm_sec)
                            if rkey not in reminded_syms:
                                reminded_syms.add(rkey)
                                sm_alerts.append(
                                    {
                                        "kind": "SM_SYMBOL_REANCHOR_REMINDER",
                                        "symbol": sym,
                                        "location": f"{ln.file}:{ln.line_no}",
                                        "section": cur_sm_sec,
                                        "gap_words": sm_word_offset - prev_off,
                                        "detail": (
                                            f"Symbol '{sym}' reappears in '{cur_sm_sec}' ({ln.file}:{ln.line_no}) after "
                                            f"{sm_word_offset - prev_off} SM words — restate its English name and definition back-reference."
                                        ),
                                    }
                                )
                    last_seen_sm[sym] = sm_word_offset

        sm_word_offset += line_wc

    # 4. SM_ORPHAN_SECTION (top-level SM \section labels & main-text references)
    main_lines = [ln for ln in lines if ln.region == "main"]
    has_separate_main = ("main" not in sm_regions) and len(main_lines) > 0
    main_blob = "\n".join(_strip_draft_annotations(ln.text) for ln in main_lines)
    main_ref_keys: set[str] = set()
    for rm in re.finditer(r"\\(?:ref|eqref|extref)\{([^}]+)\}", main_blob):
        for k in rm.group(1).split(","):
            if k.strip():
                main_ref_keys.add(k.strip())
    # Also detect explicit `SM Sec. S1`, `SM Secs. S1--S3`, `Sec. S2` in main text
    explicit_sm_sec_nums: set[int] = set()
    for smm in re.finditer(r"\bS(\d+)\s*(?:--|–|-)\s*S(\d+)\b", main_blob):
        lo, hi = int(smm.group(1)), int(smm.group(2))
        if 1 <= lo <= hi <= lo + 20:
            explicit_sm_sec_nums.update(range(lo, hi + 1))
    for smm in re.finditer(r"\b(?:SM\s+)?Secs?\.?[\s~]*S(\d+)\b", main_blob):
        explicit_sm_sec_nums.add(int(smm.group(1)))

    sm_top_secs = [s for s in sections if s.region in sm_regions and s.level == 1]
    # Build quick lookup from (file, line_no) -> index in `lines`
    line_pos_map = {(ln.file, ln.line_no): i for i, ln in enumerate(lines)}
    for sec_idx_1, sec in enumerate(sm_top_secs, start=1):
        idx_in_lines = line_pos_map.get((sec.file, sec.line_no))
        sec_label: str | None = None
        if idx_in_lines is not None:
            m_lbl = _LABEL_RE.search(lines[idx_in_lines].text)
            if m_lbl:
                sec_label = m_lbl.group(1).strip()
            elif idx_in_lines + 1 < len(lines) and lines[idx_in_lines + 1].file == sec.file:
                m_lbl2 = _LABEL_RE.search(lines[idx_in_lines + 1].text)
                if m_lbl2:
                    sec_label = m_lbl2.group(1).strip()

        is_orphan = False
        reason = ""
        if sec_label is None:
            is_orphan = True
            reason = "top-level SM section has no \\label{...} on its heading or immediately following line"
        elif has_separate_main and (sec_label not in main_ref_keys) and (sec_idx_1 not in explicit_sm_sec_nums):
            is_orphan = True
            reason = f"top-level SM section '\\label{{{sec_label}}}' (S{sec_idx_1}) is never referenced from Main Text"

        if is_orphan:
            sm_alerts.append(
                {
                    "kind": "SM_ORPHAN_SECTION",
                    "title": sec.title,
                    "label": sec_label,
                    "location": f"{sec.file}:{sec.line_no}",
                    "detail": f"SM section '{sec.title}' ({sec.file}:{sec.line_no}): {reason}.",
                }
            )

    # Summarize dual-mode & SM alerts into structure_alerts
    wall_cnt = sum(1 for a in sm_alerts if a["kind"] == "SM_PARAGRAPH_WALL")
    reanchor_cnt = sum(1 for a in sm_alerts if a["kind"] == "SM_SYMBOL_REANCHOR_REMINDER")
    orphan_items = [a for a in sm_alerts if a["kind"] == "SM_ORPHAN_SECTION"]
    if wall_cnt:
        dual_alerts.append(
            f"SM_PARAGRAPH_WALL: {wall_cnt} SM/Appendix paragraph(s) exceed 150 prose words — split for readability."
        )
    if reanchor_cnt:
        dual_alerts.append(
            f"SM_SYMBOL_REANCHOR_REMINDER: {reanchor_cnt} symbol re-occurrence(s) after >={sm_decay_words} SM words — restate English name & definition back-reference."
        )
    for orph in orphan_items[:5]:
        dual_alerts.append(f"SM_ORPHAN_SECTION: {orph['detail']}")

    return dual_alerts, sm_alerts


# ---------------------------------------------------------------------------
# Public API: scan_paper
# ---------------------------------------------------------------------------


def scan_paper(
    main_tex: Path | str,
    *,
    sm_tex: Path | str | None = None,
    rules_path: Path | str | None = None,
    profile: str = "auto",
    main_symbol_decay_words: int | None = None,
    main_symbol_decay_sections: int | None = None,
    sm_symbol_decay_words: int | None = None,
) -> tuple[PaperScanReport, ProjectRules | None]:
    """Deterministically scan a multi-file LaTeX manuscript across Layers A, B, and C."""
    norm_prof = (profile or "auto").strip().lower()
    if norm_prof not in VALID_LINT_PROFILES:
        raise ValueError(
            f"Invalid profile {profile!r}; expected one of: auto, prl_main, sm_appendix."
        )
    if main_symbol_decay_words is not None:
        main_symbol_decay_words = _parse_positive_int(main_symbol_decay_words, "main_symbol_decay_words")
    if main_symbol_decay_sections is not None:
        main_symbol_decay_sections = _parse_positive_int(main_symbol_decay_sections, "main_symbol_decay_sections")
    if sm_symbol_decay_words is not None:
        sm_symbol_decay_words = _parse_positive_int(sm_symbol_decay_words, "sm_symbol_decay_words")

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

    base_decay = effective_rules.symbol_decay if effective_rules is not None else SymbolDecayRules()
    eff_main_decay_words = (
        main_symbol_decay_words if main_symbol_decay_words is not None else base_decay.main_words
    )
    eff_main_decay_sections = (
        main_symbol_decay_sections
        if main_symbol_decay_sections is not None
        else base_decay.main_sections
    )
    eff_sm_decay_words = (
        sm_symbol_decay_words if sm_symbol_decay_words is not None else base_decay.sm_words
    )

    visited: set[Path] = set()
    files_scanned: list[str] = []
    missing_includes: list[str] = []
    state: dict[str, Any] = {"region": "preamble", "paragraph_id": 1, "para_has_content": False}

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
            "region": "preamble" if r"\begin{document}" in sm_raw else "supplement",
            "paragraph_id": int(state.get("paragraph_id", 1)) + 1,
            "para_has_content": False,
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

    effective_profile, main_profile = _resolve_scan_profile(lines, norm_prof, sm_tex=sm_tex)
    annotated_lines = _iter_lines_with_math_state(lines)
    pdf_cache: dict[str, dict[str, Any]] = {}
    mask_cache: dict[tuple[str, bool], Any] = {}

    custom_macros = _extract_custom_macros(lines)
    sections, struct_summary, struct_alerts, word_counts = _scan_structure(
        lines, mask_cache=mask_cache
    )
    acronym_issues, known_acronyms = _scan_acronyms(
        lines, effective_rules, annotated_lines=annotated_lines, mask_cache=mask_cache
    )
    redundant_acronym_redef, total_redundant_acronym_redef = _scan_redundant_acronym_redefinitions(
        lines, annotated_lines=annotated_lines, mask_cache=mask_cache
    )
    stacked_acronyms, total_stacked_acronyms = _scan_stacked_acronyms(
        lines, annotated_lines=annotated_lines, mask_cache=mask_cache
    )

    # Lightweight single parse of figure environments & caption coordinates (avoids double _scan_figures)
    fig_blocks, caption_line_keys = _extract_figure_blocks(lines)
    known_syms = set(effective_rules.known_symbols) if effective_rules else set()
    allowed_jargon = set(effective_rules.allowed_jargon) if effective_rules else set()
    suspect_symbols, defined_symbols = _scan_symbols(
        lines,
        custom_macros,
        caption_line_keys,
        known_syms,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
    )

    # Build body prose string (excluding caption lines) for PDF_TEXT_VS_CAPTION_SYNC
    body_text_for_sync = "\n".join(
        _strip_draft_annotations(ln.text)
        for ln in lines
        if ln.region in ("abstract", "main", "appendix", "supplement")
        and (ln.file, ln.line_no) not in caption_line_keys
    )
    deprecated_terms: set[str] = set()
    if effective_rules:
        deprecated_terms.update(effective_rules.banned_phrases)
        deprecated_terms.update(effective_rules.preferred_terms.keys())

    # Single figure scan with suspect symbols, scoped legend-tax isolation & cached PyMuPDF sync
    figures, _, visual_readiness = _scan_figures(
        lines,
        root_dir,
        main_path,
        suspect_symbols,
        set(known_acronyms),
        custom_macros,
        body_text=body_text_for_sync,
        deprecated_terms=deprecated_terms or None,
        run_pdf_sync=True,
        fig_blocks=fig_blocks,
        caption_line_keys=caption_line_keys,
        annotated_lines=annotated_lines,
        pdf_cache=pdf_cache,
        mask_cache=mask_cache,
    )
    coined_stats: dict[str, int] = {}
    jargon_findings = _scan_jargon_and_rules(
        lines,
        effective_rules,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
        max_coined_terms=15,
        coined_stats=coined_stats,
    )
    sm_notation_divergences = _scan_sm_notation_divergence(
        lines,
        caption_line_keys,
        known_syms,
        allowed_jargon,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
    )

    # P0 + P1 checks (reusing annotated_lines, pdf_cache, mask_cache & fig_blocks)
    once_used = _scan_once_used_symbols_or_terms(
        lines,
        custom_macros,
        effective_rules,
        caption_line_keys=caption_line_keys,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
    )
    once_used_sym_set = {item.term for item in once_used if item.kind == "symbol"}
    abstract_budget = _scan_abstract_symbol_budget(lines, main_profile, rules=effective_rules)
    core_symbol_audit = _scan_core_symbol_anchor_audit(
        lines,
        root_dir,
        custom_macros,
        caption_line_keys,
        figures,
        annotated_lines=annotated_lines,
        pdf_cache=pdf_cache,
        mask_cache=mask_cache,
    )
    cohesion_alerts = _scan_inter_paragraph_cohesion(
        lines,
        custom_macros,
        caption_line_keys,
        effective_rules,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
    )
    paragraph_load_alerts, sentence_load_alerts = _scan_paragraph_and_sentence_loads(
        lines,
        caption_line_keys,
        figures,
        effective_rules,
        set(known_acronyms),
        main_profile,
        annotated_lines=annotated_lines,
        fig_blocks=fig_blocks,
        once_used_symbols=once_used_sym_set,
        mask_cache=mask_cache,
        remediation_cap=60,
        main_decay_words=eff_main_decay_words,
        main_decay_sections=eff_main_decay_sections,
        sm_decay_words=eff_sm_decay_words,
    )
    dual_alerts, sm_readability_alerts = _scan_dual_mode_and_sm_readability(
        lines,
        sections,
        caption_line_keys,
        custom_macros,
        effective_rules,
        main_profile,
        effective_profile,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
        sm_decay_words=eff_sm_decay_words,
    )

    # v5.2.0 Visibility Lens Audits (reusing warm pdf_cache, fig_blocks, annotated_lines, mask_cache)
    progressive_disclosure_clues = audit_progressive_disclosure(
        lines,
        sections,
        caption_line_keys=caption_line_keys,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
    )
    notation_res = audit_notation_ergonomics(
        lines,
        custom_macros,
        caption_line_keys=caption_line_keys,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
    )
    notation_ergonomics_clues = list(notation_res.get("clues", []))

    all_figure_forward_spoilers = audit_figure_forward_spoilers(
        lines,
        sections,
        figures,
        custom_macros,
        defined_symbols,
        fig_blocks=fig_blocks,
        caption_line_keys=caption_line_keys,
        annotated_lines=annotated_lines,
        pdf_cache=pdf_cache,
    )
    total_figure_forward_spoilers = len(all_figure_forward_spoilers)
    figure_forward_spoilers = all_figure_forward_spoilers[:40]

    crossref_style_inventory = audit_crossref_style_uniformity(
        lines,
        annotated_lines=annotated_lines,
    )

    has_sm_lines = any(ln.region in ("appendix", "supplement") for ln in lines)
    sm_audit_active = has_sm_lines or effective_profile == "sm_appendix"
    sm_audit_regions: tuple[str, ...] = (
        ("main", "appendix", "supplement")
        if (effective_profile == "sm_appendix" and not has_sm_lines)
        else ("appendix", "supplement")
    )
    sm_structure_clues = audit_sm_structure(
        lines,
        sections,
        sm_regions=sm_audit_regions,
        active=sm_audit_active,
        mask_cache=mask_cache,
    )
    hygiene_observations = audit_hygiene_observations(
        lines,
        sm_regions=sm_audit_regions,
    )

    # v5.3.0 Visibility Lens Audits (glossary/domain screening + skim view + sequential reader path)
    glossary_res = audit_terminology_and_domain(
        lines,
        sections=sections,
        figures=figures,
        fig_blocks=fig_blocks,
        caption_line_keys=caption_line_keys,
        custom_macros=custom_macros,
        rules=effective_rules,
        annotated_lines=annotated_lines,
        pdf_cache=pdf_cache,
        mask_cache=mask_cache,
    )
    terminology_inventory = list(glossary_res.get("terminology_inventory", []))
    symbol_role_variants = list(glossary_res.get("symbol_role_variants", []))
    terminology_duplicate_clues = list(glossary_res.get("terminology_duplicate_clues", []))
    non_standard_glossary = list(glossary_res.get("non_standard_glossary", []))
    non_physics_domain_clues = list(glossary_res.get("non_physics_domain_clues", []))
    unexplained_specialist_terms = list(glossary_res.get("unexplained_specialist_terms", []))
    glossary_counts = glossary_res.get("counts") or {}

    skim_view = build_skim_view(
        lines,
        fig_blocks=fig_blocks,
        figures=figures,
        caption_line_keys=caption_line_keys,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
    )
    reader_path_clues = audit_reader_path(
        lines,
        sections=sections,
        custom_macros=custom_macros,
        rules=effective_rules,
        tone_rules=effective_rules.tone_rules if effective_rules is not None else None,
        symbol_decay=SymbolDecayRules(
            main_words=eff_main_decay_words,
            main_sections=eff_main_decay_sections,
            sm_words=eff_sm_decay_words,
        ),
        main_decay_words=eff_main_decay_words,
        main_decay_sections=eff_main_decay_sections,
        sm_decay_words=eff_sm_decay_words,
        fig_blocks=fig_blocks,
        caption_line_keys=caption_line_keys,
        annotated_lines=annotated_lines,
        mask_cache=mask_cache,
    )

    # Record exact full totals before priority-preserving MCP payload caps
    total_jargon_findings = len(jargon_findings)
    total_paragraph_load_alerts = len(paragraph_load_alerts)
    total_sentence_load_alerts = len(sentence_load_alerts)
    total_sm_readability_alerts = len(sm_readability_alerts)
    struct_summary["total_jargon_findings"] = total_jargon_findings
    struct_summary["total_coined_physics_terms"] = int(coined_stats.get("total_coined_physics_terms", 0))
    struct_summary["emitted_coined_physics_terms"] = int(coined_stats.get("emitted_coined_physics_terms", 0))
    struct_summary["total_paragraph_load_alerts"] = total_paragraph_load_alerts
    struct_summary["total_sentence_load_alerts"] = total_sentence_load_alerts
    struct_summary["total_sm_readability_alerts"] = total_sm_readability_alerts
    struct_summary["progressive_disclosure_machinery_hits"] = int(
        progressive_disclosure_clues.get("total_abstract_machinery_sentences", 0)
    )
    struct_summary["total_notation_ergonomics_clues"] = int(
        notation_res.get("total_clues", len(notation_ergonomics_clues))
    )
    struct_summary["notation_ergonomics_counts"] = dict(notation_res.get("counts", {}))
    struct_summary["total_figure_forward_spoilers"] = total_figure_forward_spoilers
    struct_summary["total_crossref_figure_minority_locations"] = int(
        crossref_style_inventory.get("figure_style", {}).get("total_minority_locations", 0)
    )
    struct_summary["total_crossref_eqref_minority_locations"] = int(
        crossref_style_inventory.get("eqref_style", {}).get("total_minority_locations", 0)
    )
    struct_summary["total_sm_micro_sections"] = int(sm_structure_clues.get("total_micro_sections", 0))
    struct_summary["total_comparison_tables"] = int(sm_structure_clues.get("total_comparison_tables", 0))
    struct_summary["total_draft_placeholders"] = int(hygiene_observations.get("total_draft_placeholders", 0))
    struct_summary["dangling_cross_doc_refs"] = int(hygiene_observations.get("dangling_cross_doc_refs", 0))
    struct_summary["total_terminology_inventory"] = int(
        glossary_counts.get("total_terminology_inventory", len(terminology_inventory))
    )
    struct_summary["total_symbol_role_variants"] = int(
        glossary_counts.get("total_symbol_role_variants", len(symbol_role_variants))
    )
    struct_summary["total_terminology_duplicate_clues"] = int(
        glossary_counts.get("total_terminology_duplicate_clues", len(terminology_duplicate_clues))
    )
    struct_summary["total_non_standard_glossary"] = int(
        glossary_counts.get("total_non_standard_glossary", len(non_standard_glossary))
    )
    struct_summary["total_non_physics_domain_clues"] = int(
        glossary_counts.get("total_non_physics_domain_clues", len(non_physics_domain_clues))
    )
    struct_summary["non_physics_domain_counts"] = dict(
        glossary_counts.get("non_physics_domain_counts", {})
    )
    struct_summary["total_unexplained_specialist_terms"] = int(
        glossary_counts.get("total_unexplained_specialist_terms", len(unexplained_specialist_terms))
    )
    struct_summary["total_skim_view_entries"] = int(
        skim_view.get("total_entries", len(skim_view.get("entries") or ()))
    )
    struct_summary["reader_path_counts"] = dict(reader_path_clues.get("counts", {}))
    struct_summary["total_redundant_acronym_redefinition"] = total_redundant_acronym_redef
    struct_summary["total_stacked_acronyms"] = total_stacked_acronyms

    peak_concept_density = (
        max(float(a["concept_density_per_100w"]) for a in paragraph_load_alerts)
        if paragraph_load_alerts
        else 0.0
    )

    _jargon_cat_rank = {
        "project_banned": 0,
        "project_preferred": 1,
        "non_academic_jargon": 2,
        "internal_shorthand": 3,
        "vague_metaphor": 4,
        "coined_physics_term": 5,
        "unpackable_compound": 6,
    }
    # Preserve confidence-ordered Top-15 ranking within `coined_physics_term` ahead of bulk `unpackable_compound`
    jargon_findings = [
        item
        for _idx, item in sorted(
            enumerate(jargon_findings),
            key=lambda pair: (
                _jargon_cat_rank.get(pair[1].category, 9),
                pair[0] if pair[1].category == "coined_physics_term" else -pair[1].count,
                pair[1].term.lower(),
            ),
        )
    ]
    jargon_findings = jargon_findings[:80]
    struct_summary["emitted_coined_physics_terms"] = sum(
        1 for item in jargon_findings if item.category == "coined_physics_term"
    )

    paragraph_load_alerts.sort(
        key=lambda a: (
            0 if a.get("region") == "main" else 1,
            -len(a.get("trigger_reasons") or ()),
            -max(
                float(a.get("concept_density_per_100w", 0.0)),
                float(a.get("prose_density_per_100w", 0.0)),
            ),
            -float(a.get("concept_load", 0.0)),
            str(a.get("location", "")),
        )
    )
    paragraph_load_alerts = paragraph_load_alerts[:60]

    sentence_load_alerts.sort(
        key=lambda a: (
            0 if a.get("region") == "main" else 1,
            0 if a.get("sentence_load_level") == "red" else 1,
            -int(a.get("max_sentence_words", 0)),
            -int(a.get("prose_paren_count", 0)),
            str(a.get("location", "")),
        )
    )
    sentence_load_alerts = sentence_load_alerts[:60]

    _sm_kind_rank = {
        "SM_ORPHAN_SECTION": 0,
        "SM_PARAGRAPH_WALL": 1,
        "SM_SYMBOL_REANCHOR_REMINDER": 2,
    }
    sm_readability_alerts.sort(
        key=lambda a: (
            _sm_kind_rank.get(str(a.get("kind", "")), 9),
            -int(a.get("word_count", 0)),
            -int(a.get("gap_words", 0)),
            str(a.get("location", "")),
        )
    )
    sm_readability_alerts = sm_readability_alerts[:80]

    if visual_readiness["inconsistent_subfigure_styles_across_paper"]:
        struct_alerts.append(
            f"SUBFIGURE_STYLE_MISMATCH: Captions mix subfigure label styles "
            f"({', '.join(visual_readiness['subfigure_styles_seen'])}) — unify across the paper."
        )
    if abstract_budget.get("checked") and not abstract_budget.get("passed", True):
        struct_alerts.append(
            f"ABSTRACT_SYMBOL_BUDGET: PRL abstract uses {abstract_budget['count']} disallowed variable/compound "
            f"symbol(s) ({', '.join(abstract_budget['disallowed_symbols'][:4])}) — prefer plain physical wording."
        )
    for item in core_symbol_audit:
        if item.buried:
            struct_alerts.append(
                f"BURIED_CORE_SYMBOL: {item.symbol} (x{item.occurrences_main}, Top-5) is buried in a "
                f"{item.paragraph_word_count}w paragraph at {item.first_main} without a display-equation, bold/emph, or figure anchor."
            )
    if cohesion_alerts:
        struct_alerts.append(
            f"INTER_PARAGRAPH_COHESION_CHECK: {len(cohesion_alerts)} cohesion alert(s) "
            f"(e.g. {cohesion_alerts[0].kind}: {cohesion_alerts[0].target} at {cohesion_alerts[0].location})."
        )
    if total_paragraph_load_alerts:
        struct_alerts.append(
            f"CONCEPT_DENSITY_ALERT: {total_paragraph_load_alerts} paragraph(s) exceed concept density budget "
            f"(peak {peak_concept_density:.1f}/100w)."
        )
    if total_sentence_load_alerts:
        struct_alerts.append(
            f"SENTENCE_LOAD_METRICS: {total_sentence_load_alerts} paragraph(s)/caption(s) exceed sentence-length "
            "or prose-parenthetical load limits."
        )
    for fig in figures:
        if fig.pdf_sync_issues:
            struct_alerts.append(
                f"PDF_TEXT_VS_CAPTION_SYNC: Figure '{fig.label or fig.file + ':' + str(fig.line_no)}' "
                f"has {len(fig.pdf_sync_issues)} sync issue(s) — {fig.pdf_sync_issues[0]}"
            )
    struct_alerts.extend(dual_alerts)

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
        once_used_symbols_or_terms=once_used,
        abstract_symbol_budget=abstract_budget,
        sections=sections,
        structure_summary=struct_summary,
        structure_alerts=struct_alerts,
        core_symbol_audit=core_symbol_audit,
        cohesion_alerts=cohesion_alerts,
        paragraph_load_alerts=paragraph_load_alerts,
        sentence_load_alerts=sentence_load_alerts,
        sm_readability_alerts=sm_readability_alerts,
        figures=figures,
        visual_review_readiness=visual_readiness,
        figure_forward_spoilers=figure_forward_spoilers,
        progressive_disclosure_clues=progressive_disclosure_clues,
        notation_ergonomics_clues=notation_ergonomics_clues,
        crossref_style_inventory=crossref_style_inventory,
        sm_structure_clues=sm_structure_clues,
        hygiene_observations=hygiene_observations,
        terminology_inventory=terminology_inventory,
        symbol_role_variants=symbol_role_variants,
        terminology_duplicate_clues=terminology_duplicate_clues,
        non_standard_glossary=non_standard_glossary,
        non_physics_domain_clues=non_physics_domain_clues,
        unexplained_specialist_terms=unexplained_specialist_terms,
        skim_view=skim_view,
        reader_path_clues=reader_path_clues,
        redundant_acronym_redefinition=redundant_acronym_redef,
        stacked_acronyms=stacked_acronyms,
        total_word_counts=word_counts,
        macro_review_protocol=MACRO_REVIEW_PROTOCOL,
        profile=effective_profile,
    )
    return report, effective_rules
