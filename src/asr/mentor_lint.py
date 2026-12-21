"""Advisory Readability & Notation Linter (ASR v4 — Two-Layer Rules).

Design contract:
- Purely ADVISORY warnings for human authors and upstream Brain Agents (`asr lint` /
  `asr audit` / `asr scan-paper`).
- NEVER blocks hard-gate validation (`validator.py`) and NEVER modifies Best-of-N reranker
  scores during model evaluation so model weights are judged honestly.
- **Layer 1 (Built-in Universal Defaults)**: strictly universal scientific readability and
  clarity checks (vague AI metaphors like `interaction's geometry`, `encode`, bare `shift`;
  syntactically unpackable coined hyphen stacks; long parentheticals hiding physics;
  grammar/quantifier clarity; unexpanded uncommon acronyms). Zero aesthetic/color policing
  and zero anti-AI-paranoia rules.
- **Layer 2 (Optional `.asr-rules.yaml` via `ProjectRules`)**: project/group-specific
  conventions (`banned_phrases`, `preferred_terms`, optional `$n+1$D` uppercase dimension
  check, optional max chained `=` cap, `known_acronyms`, `allowed_compounds`).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from asr.masker import PLACEHOLDER_RE, MaskResult, mask_text
from asr.rules import (
    STANDARD_HYPHEN_TERMS,
    STANDARD_PHYSICS_PHRASES,
    ProjectRules,
    _symbol_base_stem,
    check_abstract_symbol_budget,
    detect_coined_physics_terms,
    extract_prose_symbol_stems,
    find_coined_compounds,
)

# Universal readability: vague AI metaphors & hollow catch-all phrasing that obscure physics
UNIVERSAL_VAGUE_PATTERNS: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "R1_ai_buzzword_emergent",
        "vague_metaphor",
        "Overused buzzword 'emergent' — consider naming the concrete physical mechanism or phase.",
        re.compile(r"\bemergent\b", re.IGNORECASE),
    ),
    (
        "R1_ai_buzzword_exotic",
        "vague_metaphor",
        "Vague filler 'exotic' — replace with a concrete physical characterization.",
        re.compile(r"\bexotic\b", re.IGNORECASE),
    ),
    (
        "R1_ai_buzzword_fracturing_stresstest",
        "vague_metaphor",
        "Metaphorical jargon ('fracturing' / 'stress test') — prefer plain physics wording (e.g., 'test').",
        re.compile(r"\b(?:fracturing|stress[\s-]+test(?:s|ed|ing)?)\b", re.IGNORECASE),
    ),
    (
        "R1_anthropomorphic_identity",
        "vague_metaphor",
        "'the identity of ...' risks colliding with the mathematical identity operator — consider 'the role(s) of ...'.",
        re.compile(r"\bthe\s+identit(?:y|ies)\s+of\b", re.IGNORECASE),
    ),
    (
        "R2_vague_interaction_geometry",
        "vague_metaphor",
        "Ambiguous AI-coined phrase ('interaction/coupling/operator geometry') — specify the concrete physics (e.g., spatial support, site layout, or interaction graph) from the paper's definitions.",
        re.compile(
            r"\b(?:interaction(?:'s|s')?|coupling(?:'s)?|term(?:'s)?|hamiltonian(?:'s)?|operator(?:'s)?)\s+geometry\b",
            re.IGNORECASE,
        ),
    ),
    (
        "R2_vague_ai_metaphor",
        "vague_metaphor",
        "Vague literary metaphor ('tapestry' / 'blueprint' / 'machinery' / 'fabric of' / 'landscape of' / bare 'algebraic structure') — name the exact physical/mathematical object.",
        re.compile(
            r"\b(?:tapestry|blueprint|machinery|fabric\s+of|landscape\s+of|algebraic\s+structure)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "R2_vague_encode",
        "vague_metaphor",
        "Overused catch-all verb 'encode(s)' — specify the concrete physical or mathematical relation.",
        re.compile(r"\bencod(?:e|es|ed|ing)\b", re.IGNORECASE),
    ),
    (
        "R2_vague_bare_shift",
        "vague_metaphor",
        "Bare 'a shift' without specifying what shifts (phase factor, lattice translation by r sites, constant offset).",
        re.compile(r"\ba\s+shift\b(?!\s+(?:in|of|by)\s)", re.IGNORECASE),
    ),
    (
        "R2_vague_leave_open",
        "vague_metaphor",
        "Compressed idiom 'leave(s) ... open' can be ambiguous (open problem vs unfixed) — state directly.",
        re.compile(r"\bleav(?:e|es|ing)\s+[^.]{1,45}(?<!\bgap\s)(?<!\bgaps\s)\bopen\b", re.IGNORECASE),
    ),
    (
        "R3_overclaim_framing",
        "clarity",
        "Broad framing ('complete classification', 'necessary-and-sufficient', 'systematic method') — verify scope matches what is actually proved.",
        re.compile(
            r"\b(?:a\s+complete\s+classification|necessary[\s-]+and[\s-]+sufficient|a\s+systematic\s+(?:method|study|framework))\b",
            re.IGNORECASE,
        ),
    ),
)

# Backward-compatible alias for any external callers importing MENTOR_VOCAB_PATTERNS
MENTOR_VOCAB_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (rid, msg, pat) for rid, _cat, msg, pat in UNIVERSAL_VAGUE_PATTERNS
)

# Universal grammar & quantifier clarity checks (strictly readability, no personal style policing)
MENTOR_GRAMMAR_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "R8_additional_to",
        "Non-idiomatic 'Additional to' — use 'In addition to'.",
        re.compile(r"\badditional\s+to\b", re.IGNORECASE),
    ),
    (
        "R8_have_constraints",
        "Awkward 'have constraints' — prefer 'are subject to constraints' or 'obey constraints'.",
        re.compile(r"\b(?:have|has)\s+constraints\b", re.IGNORECASE),
    ),
    (
        "R8_ambiguous_one_possessive",
        "Potentially ambiguous quantifier 'one <noun>'s' — clarify 'any single', 'each', or 'a given'.",
        re.compile(r"\bone\s+[a-z]+'s\b", re.IGNORECASE),
    ),
)

# R12: CS/ML/audit-harness/engineering jargon leaking into physics journal prose
NON_ACADEMIC_JARGON_PATTERNS: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "R12_engineering_jargon",
        "non_academic_jargon",
        "Engineering/CS jargon ('benchmark') — in physics journals prefer 'numerical check', 'calibration', 'test case', or 'comparison'.",
        re.compile(r"\bbenchmark(?:s|ed|ing)?\b", re.IGNORECASE),
    ),
    (
        "R12_engineering_jargon",
        "non_academic_jargon",
        "Engineering/CS jargon ('pipeline') — prefer 'numerical procedure', 'calculation', 'scheme', or 'sequence of steps'.",
        re.compile(r"\bpipeline(?:s)?\b", re.IGNORECASE),
    ),
    (
        "R12_engineering_jargon",
        "non_academic_jargon",
        "Engineering/audit jargon ('protocol') — unless referring to an established quantum/experimental protocol (whitelist via 'allowed_jargon'), prefer 'procedure', 'criterion', 'prescription', or 'scheme'.",
        re.compile(r"\bprotocol(?:s)?\b", re.IGNORECASE),
    ),
    (
        "R12_engineering_jargon",
        "non_academic_jargon",
        "Audit/CS jargon ('certify'/'certification') — prefer 'verify', 'confirm', 'establish', 'bound', or 'prove' (matching the actual rigor level).",
        re.compile(r"\bcertif(?:y|ies|ied|ying|icate|icates|ication)\b", re.IGNORECASE),
    ),
    (
        "R12_engineering_jargon",
        "non_academic_jargon",
        "Informal engineering jargon ('sanity check') — prefer 'consistency check', 'cross-check', or 'test'.",
        re.compile(r"\bsanity[\s-]+check(?:s)?\b", re.IGNORECASE),
    ),
    (
        "R12_engineering_jargon",
        "non_academic_jargon",
        "Software engineering jargon ('harness') — prefer 'numerical test', 'code', or 'simulation setup'.",
        re.compile(r"\b(?:test[\s-]+)?harness(?:es)?\b", re.IGNORECASE),
    ),
    (
        "R12_engineering_jargon",
        "non_academic_jargon",
        "Software/ops jargon ('runbook'/'guardrail'/'telemetry'/'workflow') — prefer concrete physics phrasing ('procedure', 'criterion', 'diagnostics', 'calculation').",
        re.compile(r"\b(?:runbook(?:s)?|guardrail(?:s)?|telemetry|workflow(?:s)?)\b", re.IGNORECASE),
    ),
    (
        "R12_engineering_jargon",
        "non_academic_jargon",
        "ML/audit jargon ('ground truth'/'end-to-end'/'ablation'/'ledger') — prefer physics terminology ('exact reference', 'direct'/'full', 'control test'/'parameter sweep', 'summary'/'table').",
        re.compile(r"\b(?:ground[\s-]+truth|end[\s-]+to[\s-]+end|ablation(?:s)?|ledger(?:s)?)\b", re.IGNORECASE),
    ),
)

# Universal acronyms that do not need expansion inside a single body paragraph
COMMON_PHYSICS_ACRONYMS: frozenset[str] = frozenset(
    {
        "1D",
        "2D",
        "3D",
        "4D",
        "CFT",
        "QFT",
        "TQFT",
        "SPT",
        "SET",
        "MPS",
        "PEPS",
        "MPO",
        "DMRG",
        "VUMPS",
        "RG",
        "UV",
        "IR",
        "LSM",
        "KW",
        "TFIM",
        "CS",
        "CSL",
        "QSL",
        "QEC",
        "QCA",
        "GSD",
        "EE",
        "ES",
        "MIT",
        "MIPT",
        "BDI",
        "FCC",
        "BCC",
        "XY",
        "XXZ",
        "SYK",
        "NLSM",
        "WZ",
        "WZW",
        "SM",
        "PRL",
        "PRB",
        "PRX",
        "APS",
        "SU",
        "SO",
        "ZN",
        "CZ",
        "CNOT",
        "PBC",
        "OBC",
        "SSB",
        "GNS",
        "UCP",
        "ED",
        "QMC",
        "CPU",
        "GPU",
        "II",
        "III",
        "IV",
        "VI",
        "VII",
        "VIII",
        "IX",
        "XI",
    }
)


@dataclass
class MentorLintIssue:
    rule_id: str
    severity: str  # "info" | "warn"
    message: str
    span: str = ""
    category: str = "readability"  # "vague_metaphor" | "unpackable_compound" | "non_academic_jargon" | "internal_shorthand" | "coined_physics_term" | "readability" | "project_rule"


@dataclass
class MentorLintReport:
    issue_count: int
    issues: list[MentorLintIssue] = field(default_factory=list)
    metrics: dict[str, object] = field(default_factory=dict)
    remediation: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Compile a case-insensitive boundary-aware regex for a project phrase."""
    escaped = re.escape(phrase.strip())
    escaped = re.sub(r"\\ +", r"\\s+", escaped)
    prefix = r"\b" if phrase and phrase[0].isalnum() else ""
    suffix = r"\b" if phrase and phrase[-1].isalnum() else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def _is_jargon_exempt(matched: str, allowed_jargon: set[str]) -> bool:
    """Return True if a matched R12/R13 token is whitelisted by `allowed_jargon` (case-insensitive)."""
    if not allowed_jargon:
        return False
    m_low = re.sub(r"[\s-]+", " ", matched.strip().lower())
    for raw_allow in allowed_jargon:
        a_low = re.sub(r"[\s-]+", " ", raw_allow.strip().lower())
        if not a_low:
            continue
        if a_low.endswith("*"):
            if m_low.startswith(a_low[:-1]):
                return True
        elif m_low == a_low:
            return True
        elif m_low in (a_low + "s", a_low + "es", a_low + "ed", a_low + "ing"):
            return True
        elif a_low.endswith("y") and len(a_low) >= 4 and m_low.startswith(a_low[:-1]):
            return True
        elif len(a_low) >= 5 and m_low.startswith(a_low) and m_low[len(a_low) :] in {
            "s",
            "es",
            "ed",
            "ing",
            "y",
            "ies",
            "ied",
            "ying",
            "icate",
            "icates",
            "ication",
        }:
            return True
    return False


# R13: Code/table/script internal shorthand identifiers leaking into physics prose
_CODE_SHORTHAND_RE = re.compile(
    r"\b(?:top\d+|v\d+(?:\.\d+)?|q\d+[a-z]?|run\d+|case\d+|exp\d+|cfg\d+|step\d+|batch\d+|test\d+|model\d+)\b",
    re.IGNORECASE,
)
_MATH_TEXT_WRAPPER_RE = re.compile(r"\\(?:mathrm|text|textrm|mathsf|mathtt|operatorname)\{([^{}]+)\}")
_CAMEL_SHORTHAND_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Z][a-z])(?![A-Za-z0-9-])")
_CAP_DIGIT_SHORTHAND_RE = re.compile(r"\b([A-Z]\d{1,2})\b")
_LOCAL_SHORTHAND_DEF_RE = re.compile(r"\b[a-z][a-z-]{2,}\s+\(([A-Z](?:[a-z]|\d{1,2}))\)")

_REF_CUE_BEFORE_RE = re.compile(
    r"\b(?:Secs?\.?|Sections?|Lemmas?|Theorems?|Thms?\.?|Propositions?|Props?\.?|"
    r"Corollar(?:y|ies)|Cors?\.?|Tables?|Tabs?\.?|Figs?\.?|Figures?|Eqs?\.?|Equations?|"
    r"App(?:endix|endices|\.)?|Remarks?|Rems?\.?|Definitions?|Defs?\.?|Examples?|Exs?\.?|"
    r"SM|Refs?\.?|Parts?|Steps?|Items?|Cond(?:ition)?s?\.?)\s*(?:[~()]|\s)*$",
    re.IGNORECASE,
)
_S_RANGE_BEFORE_RE = re.compile(
    r"\bS\d+(?:\.\d+)?\s*(?:--|–|-|,|\band\b|\bto\b)\s*$",
    re.IGNORECASE,
)

# Common English 2-letter words, standard abbreviations, units/chemical elements, and common 2-letter surnames
_SAFE_TWO_LETTER_PROSE: frozenset[str] = frozenset(
    {
        # Common English 2-letter words
        "In", "It", "Is", "If", "Of", "On", "Or", "To", "At", "By", "As", "An",
        "No", "So", "We", "Do", "Be", "He", "Me", "My", "Up", "Us", "Go", "Am",
        "Oh", "Ok", "Ax", "Ox", "Ye", "Ah", "Eh", "Ha", "Hi", "Ho", "Lo", "Ma",
        "Pa", "Pi", "Um", "Uh",
        # Standard abbreviations & math operators
        "Eq", "Dr", "Mr", "Ms", "St", "Ch", "Ex", "Ed", "Pp", "Vs", "Cf", "Et",
        "Al", "Jr", "Sr", "Ph", "La", "Te", "Re", "Im", "Tr", "Id", "Su", "Sp",
        "Sl", "Gl", "Ad", "Op", "Th", "Nd", "Rd", "Eg", "Ie",
        # SI/physics units & chemical elements (Title-cased [A-Z][a-z])
        "Hz", "Oe", "Ry", "Wb", "Gy", "Sv", "Bq", "Ev", "Kb", "Db",
        "Li", "Ne", "Na", "Mg", "Si", "Ar", "Ca", "Sc", "Ti", "Cr", "Mn", "Fe",
        "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "Se", "Br", "Kr", "Rb", "Zr", "Nb",
        "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "Sn", "Sb", "Xe", "Cs", "Ba",
        "Ce", "Pr", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Er", "Tm", "Yb", "Lu",
        "Hf", "Ta", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "Rn",
        "Fr", "Ra", "Ac", "Np", "Pu", "Cm", "Bk", "Es", "Fm", "Md", "Lr", "Rf",
        "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts",
        "Og",
        # Common 2-letter physicist surnames / name particles
        "Gu", "Wu", "Xu", "Yu", "Hu", "Fu", "Tu", "Du", "Qi", "Ji", "Ko", "Bo",
        "Ng", "Le", "De", "Di", "Da", "El", "Ke", "Ve", "Sa", "Fa", "Wa", "Zi",
        "Xi", "Mu", "Nu",
    }
)

# Standard symmetry/physics [A-Z]\d tokens that should not trigger internal-shorthand warnings
_SAFE_PHYSICS_CAP_NUM: frozenset[str] = frozenset(
    {
        "Z2", "Z3", "Z4", "U1", "O2", "O3", "T1", "T2", "H0",
        "C2", "C3", "C4", "C6", "D4", "D6", "D8",
    }
)


def find_internal_shorthands(
    prose_no_ph: str,
    *,
    exempt: set[str] | None = None,
    raw_math_items: list[str] | None = None,
) -> list[str]:
    """Return script/table/experiment internal shorthand IDs leaking into prose or math text wrappers.

    Detects:
    1. Code/experiment IDs (`top4`, `v4`, `q2b`, `run1`, `case2`, `exp1`, `cfg1`, `step1`, `batch1`, `test1`, `model1`)
       in prose or inside math text wrappers (`\\mathrm{top4}`, `\\text{...}`).
    2. Unexpanded 2-char CamelCase script labels (`Ew`) excluding English words, abbreviations, units/elements,
       common surnames, hyphenated compounds, and locally defined labels.
    3. Unexpanded `[A-Z]\\d{1,2}` model/table labels (`E3`, `E5`, `E7`, `B1`, `R10`) excluding standard
       physics/symmetry labels (`Z2`, `U1`, `T1`, `T2`, `H0`, etc.) and section/theorem/figure references
       (`Sec. S5`, `Lemma S11`, `Fig. S2`, `Table S1`, `S5.1`, etc.).
    """
    exempt_exact = {e.strip() for e in (exempt or set()) if e.strip()}
    # Avoid 2-letter all-caps physics acronyms (e.g. "ED", "SM") accidentally exempting CamelCase shorthands
    exempt_ci = {e.lower() for e in exempt_exact if not (e.isupper() and len(e) == 2)}
    local_defs = set(_LOCAL_SHORTHAND_DEF_RE.findall(prose_no_ph))

    def _is_exempt(tok: str) -> bool:
        if tok in exempt_exact or tok in local_defs:
            return True
        if tok.lower() in exempt_ci:
            return True
        return _is_jargon_exempt(tok, exempt_ci)

    found: list[str] = []

    # 1. Lowercase/mixed alphanumeric code IDs in prose
    for m in _CODE_SHORTHAND_RE.finditer(prose_no_ph):
        tok = m.group(0)
        if not _is_exempt(tok):
            found.append(tok)

    # 1b. Code IDs inside math text wrappers (e.g. \mathrm{top4})
    if raw_math_items:
        for m_tex in raw_math_items:
            for wm in _MATH_TEXT_WRAPPER_RE.finditer(m_tex):
                for cm in _CODE_SHORTHAND_RE.finditer(wm.group(1)):
                    tok = cm.group(0)
                    if not _is_exempt(tok):
                        found.append(tok)

    # 2. Unexpanded 2-char CamelCase script/model labels (e.g. Ew)
    for m in _CAMEL_SHORTHAND_RE.finditer(prose_no_ph):
        tok = m.group(1)
        if tok in _SAFE_TWO_LETTER_PROSE or _is_exempt(tok):
            continue
        found.append(tok)

    # 3. Unexpanded [A-Z]\d{1,2} script/table labels (e.g. E3, E5, E7, B1, R10)
    for m in _CAP_DIGIT_SHORTHAND_RE.finditer(prose_no_ph):
        tok = m.group(1)
        if tok in _SAFE_PHYSICS_CAP_NUM or _is_exempt(tok):
            continue
        before = prose_no_ph[max(0, m.start() - 40) : m.start()]
        after = prose_no_ph[m.end() : m.end() + 4]
        if _REF_CUE_BEFORE_RE.search(before):
            continue
        if tok.startswith("S") and (
            _S_RANGE_BEFORE_RE.search(before) or re.match(r"^\.\d", after)
        ):
            continue
        found.append(tok)

    return found


# ---------------------------------------------------------------------------
# Dual-Mode Profile, Concept Density, Sentence Load & Phase 1.5 Advisory Rules
# ---------------------------------------------------------------------------

VALID_LINT_PROFILES: frozenset[str] = frozenset({"auto", "prl_main", "sm_appendix"})

_LINT_ABBR_DOT_RE = re.compile(
    r"\b(?:Fig|Figs|Eq|Eqs|Ref|Refs|Sec|Secs|App|Tab|cf|vs|i\.e|e\.g|et\s+al|Dr|Prof|No|Vol|pp?)\.",
    re.IGNORECASE,
)
_REF_PAREN_ONLY_RE = re.compile(
    r"^\s*(?:(?:see|cf\.|e\.g\.|i\.e\.|compare)\s+)?"
    r"(?:(?:Eqs?\.?|Figs?\.?|Secs?\.?|Apps?\.?|Tabs?\.?|Refs?\.?|SM\s+Secs?\.?|Tables?|Figures?|Equations?|Sections?)[\s~,]*)?"
    r"<(?:CITE|REF|LABEL)_[1-9]\d*>"
    r"(?:[\s,;~]*(?:and|or|--|–|-)?[\s~,]*"
    r"(?:(?:Eqs?\.?|Figs?\.?|Secs?\.?|Apps?\.?|Tabs?\.?|Refs?\.?)[\s~,]*)?"
    r"<(?:CITE|REF|LABEL)_[1-9]\d*>)*\s*$",
    re.IGNORECASE,
)
_SUBPANEL_TAG_PAREN_RE = re.compile(
    r"^\s*(?:[a-h]|i{1,3}|iv|v|vi{0,3})\s*$"
)
_ACRONYM_DEF_PAREN_RE = re.compile(r"^[A-Z][A-Z0-9]{1,5}$")
_HEADING_CMD_STRIP_RE = re.compile(
    r"\\(?:letterhead|section|subsection|subsubsection|paragraph|title)\*?\s*\{[^{}]*\}(?:\s*\{[^{}]*\})?"
)
_EXPLICIT_TERM_EMPH_RE = re.compile(r"\\emph\{([^{}]{2,80})\}|``([^'']{2,80})''")
_ACRONYM_DEF_IN_PROSE_RE = re.compile(r"\(([A-Z][A-Z0-9]{1,5})\)")


def resolve_lint_profile(
    profile: str,
    *,
    text: str = "",
    is_abstract: bool = False,
) -> str:
    """Resolve `profile` (`'auto' | 'prl_main' | 'sm_appendix'`) deterministically."""
    norm = (profile or "prl_main").strip().lower()
    if norm not in VALID_LINT_PROFILES:
        raise ValueError(
            f"Invalid profile {profile!r}; expected one of: auto, prl_main, sm_appendix."
        )
    if norm != "auto":
        return norm
    if is_abstract:
        return "prl_main"
    if re.search(
        r"\\appendix\b|\\begin\{appendix\}|\\renewcommand\{\\thesection\}\{S",
        text,
    ):
        return "sm_appendix"
    return "prl_main"


def extract_prose_parentheticals(masked_prose: str) -> list[str]:
    """Return non-citation, non-subpanel, non-acronym-definition `(...)` contents in masked prose."""
    kept: list[str] = []
    for raw_inner in re.findall(r"\(([^()]+)\)", masked_prose):
        inner = raw_inner.strip()
        if not inner:
            continue
        if _REF_PAREN_ONLY_RE.match(inner):
            continue
        if _SUBPANEL_TAG_PAREN_RE.match(inner):
            continue
        if _ACRONYM_DEF_PAREN_RE.match(inner):
            continue
        # Exclude pure math/number placeholder parentheticals like `(<MATH_3>)` or `(<MATH_1>, <MATH_2>)`
        if PLACEHOLDER_RE.search(inner):
            non_ph = PLACEHOLDER_RE.sub(" ", inner)
            if not re.search(r"[A-Za-z]{2,}", non_ph):
                continue
        kept.append(inner)
    return kept


def count_prose_parentheticals(masked_prose: str) -> int:
    """Count non-ref/non-subpanel/non-acronym parenthetical pairs in masked prose."""
    return len(extract_prose_parentheticals(masked_prose))


def split_prose_sentences_for_lint(masked_prose: str) -> list[str]:
    """Split masked physics prose into sentences without breaking `Eq.`/`Fig.`/`Ref.`/`SM Sec.` or parentheses."""
    cleaned = re.sub(
        r"\\(?:emph|textbf|textit|textrm|textsl|textsc)\{([^{}]*)\}",
        r"\1",
        masked_prose,
    )
    cleaned = _LINT_ABBR_DOT_RE.sub(lambda m: m.group(0).replace(".", "_DOT_"), cleaned)
    # Protect periods inside non-nested parentheses so parenthetical `(e.g. ...)` never splits
    cleaned = re.sub(
        r"\(([^()]+)\)",
        lambda m: "(" + m.group(1).replace(".", "_DOT_") + ")",
        cleaned,
    )
    parts = [
        p.replace("_DOT_", ".").strip()
        for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[<])", cleaned)
        if p.strip()
    ]
    return parts


def analyze_sentence_load(
    text: str,
    *,
    is_raw_latex: bool = True,
    profile: str = "prl_main",
    mask_res: MaskResult | None = None,
) -> dict[str, Any]:
    """Compute per-sentence word counts and non-ref prose parenthetical density (`SENTENCE_LOAD_METRICS`)."""
    resolved = resolve_lint_profile(profile, text=text)
    raw = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if mask_res is not None:
        masked = re.sub(r"<COMMENT_[1-9]\d*>", "", mask_res.masked).strip()
    elif is_raw_latex:
        mres = mask_text(raw, mask_numbers=True, preserve_comments=False)
        masked = mres.masked
    else:
        masked = raw

    sents = split_prose_sentences_for_lint(masked)
    sent_word_counts: list[int] = []
    sent_paren_counts: list[int] = []
    long_cap = 40 if resolved == "prl_main" else 55
    long_sentences: list[dict[str, Any]] = []

    for idx, sent in enumerate(sents):
        no_ph = PLACEHOLDER_RE.sub(" ", sent)
        w_cnt = len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", no_ph))
        p_cnt = count_prose_parentheticals(sent)
        sent_word_counts.append(w_cnt)
        sent_paren_counts.append(p_cnt)
        if w_cnt > long_cap:
            long_sentences.append(
                {
                    "index": idx,
                    "word_count": w_cnt,
                    "snippet": no_ph.strip()[:100],
                }
            )

    max_sent_words = max(sent_word_counts, default=0)
    long_sent_count = len(long_sentences)
    prose_paren_count = max(sum(sent_paren_counts), count_prose_parentheticals(masked))
    max_sent_parens = max(sent_paren_counts, default=0)

    if max_sent_parens >= 2 or prose_paren_count >= 4 or long_sent_count >= 2:
        level = "red"
    elif long_sent_count >= 1 or prose_paren_count >= 2:
        level = "yellow"
    else:
        level = "ok"

    return {
        "profile": resolved,
        "sentence_count": len(sents),
        "sentence_word_counts": sent_word_counts,
        "max_sentence_words": max_sent_words,
        "long_sentence_cap": long_cap,
        "long_sentence_count": long_sent_count,
        "long_sentences": long_sentences,
        "prose_paren_count": prose_paren_count,
        "max_sentence_parens": max_sent_parens,
        "sentence_load_level": level,
    }


# ---------------------------------------------------------------------------
# Track 3: Pure-English Cognitive Load (`analyze_prose_cognitive_load`)
# ---------------------------------------------------------------------------

# Closed-class function words + common finite academic verbs so noun-phrase stacks
# (`len >= 5` unexpanded content tokens) never bridge across verbs or clause connectors.
_PROSE_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        # Determiners & pronouns
        "a", "an", "the", "this", "that", "these", "those", "my", "our", "your", "his", "her", "its", "their",
        "i", "we", "you", "he", "she", "it", "they", "me", "us", "him", "them", "myself", "ourselves", "itself", "themselves",
        "each", "every", "either", "neither", "some", "any", "no", "none", "all", "both", "many", "much", "few", "several",
        "other", "another", "such", "own", "same", "one", "two", "three", "four", "five",
        # Prepositions
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "into", "onto", "upon", "over", "under", "above", "below",
        "between", "among", "through", "throughout", "across", "along", "around", "near", "beyond", "within", "without",
        "against", "toward", "towards", "during", "before", "after", "since", "until", "till", "via", "per", "about", "as",
        "like", "unlike", "despite", "except", "besides", "off", "out", "up", "down",
        # Conjunctions & subordinators
        "and", "or", "nor", "but", "yet", "so", "if", "unless", "whether", "while", "whereas", "although", "though",
        "because", "when", "whenever", "where", "wherever", "wherein", "whereby", "than", "then",
        "which", "who", "whom", "whose", "what", "whatever", "how", "however",
        # Auxiliaries & modals
        "be", "is", "am", "are", "was", "were", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "done",
        "can", "could", "may", "might", "must", "shall", "should", "will", "would",
        # Common adverbs & discourse markers
        "not", "never", "only", "just", "also", "even", "still", "already", "always", "often", "here", "there", "now", "thus",
        "hence", "therefore", "moreover", "furthermore", "nevertheless", "nonetheless", "instead", "otherwise",
        "consequently", "accordingly", "thereby", "meanwhile", "simultaneously", "similarly", "likewise", "conversely",
        "additionally", "specifically", "finally", "first", "second", "third", "next", "well", "very", "too", "quite", "rather",
        "almost", "nearly", "merely", "purely", "simply", "directly", "exactly", "precisely", "closely", "strongly", "weakly",
        "slowly", "rapidly", "quickly", "smoothly", "sharply", "cleanly", "naturally", "readily", "easily", "partially",
        "fully", "completely", "entirely", "strictly", "approximately", "roughly", "typically", "generally", "usually",
        "frequently", "repeatedly", "systematically", "concurrently", "jointly", "together", "alone",
        "away", "back", "forth", "outside", "inside", "elsewhere",
        # High-frequency academic main verbs
        "show", "shows", "showed", "shown", "find", "finds", "found", "give", "gives", "gave", "given",
        "make", "makes", "made", "take", "takes", "took", "taken", "use", "uses", "used", "using",
        "keep", "keeps", "kept", "hold", "holds", "held", "leave", "leaves", "left", "let", "lets",
        "get", "gets", "got", "become", "becomes", "became", "remain", "remains", "remained", "stay", "stays", "stayed",
        "seem", "seems", "appear", "appears", "occur", "occurs", "arise", "arises", "follow", "follows",
        "lead", "leads", "led", "yield", "yields", "produce", "produces", "induce", "induces", "cause", "causes",
        "drive", "drives", "drove", "force", "forces", "require", "requires", "need", "needs", "allow", "allows",
        "enable", "enables", "permit", "permits", "prevent", "prevents", "forbid", "forbids", "suppress", "suppresses",
        "enhance", "enhances", "increase", "increases", "decrease", "decreases", "reduce", "reduces", "grow", "grows",
        "decay", "decays", "vanish", "vanishes", "diverge", "diverges", "converge", "converges", "scale", "scales",
        "depend", "depends", "rely", "relies", "govern", "governs", "control", "controls", "determine", "determines",
        "define", "defines", "describe", "describes", "capture", "captures", "predict", "predicts", "confirm", "confirms",
        "reveal", "reveals", "indicate", "indicates", "suggest", "suggests", "imply", "implies", "reflect", "reflects",
        "demonstrate", "demonstrates", "establish", "establishes", "verify", "verifies", "prove", "proves",
        "clarify", "clarifies", "explain", "explains", "highlight", "highlights", "illustrate", "illustrates",
        "distinguish", "distinguishes", "separate", "separates", "combine", "combines", "couple", "couples",
        "connect", "connects", "map", "maps", "exchange", "exchanges", "transform", "transforms", "modify", "modifies",
        "alter", "alters", "change", "changes", "shift", "shifts", "break", "breaks", "preserve", "preserves",
        "maintain", "maintains", "restore", "restores", "destroy", "destroys", "create", "creates", "generate", "generates",
        "form", "forms", "build", "builds", "develop", "develops", "obtain", "obtains", "extract", "extracts",
        "compute", "computes", "evaluate", "evaluates", "measure", "measures", "observe", "observes", "detect", "detects",
        "compare", "compares", "match", "matches", "agree", "agrees", "differ", "differs", "compete", "competes",
        "dominate", "dominates", "exceed", "exceeds", "reach", "reaches", "approach", "approaches", "enter", "enters",
        "persist", "persists", "survive", "survives", "fail", "fails", "resist", "resists", "act", "acts",
        "host", "hosts", "carry", "carries", "bear", "bears", "contain", "contains", "include", "includes",
        "involve", "involves", "incorporate", "incorporates", "provide", "provides", "offer", "offers",
        "represent", "represents", "characterize", "characterizes", "classify", "classifies", "identify", "identifies",
        "resolve", "resolves", "constrain", "constrains", "restrict", "restricts", "limit", "limits",
        "obey", "obeys", "satisfy", "satisfies", "violate", "violates", "commute", "commutes",
        "facilitate", "facilitates", "necessitate", "necessitates", "complicate", "complicates", "contaminate", "contaminates",
        "disentangle", "disentangles", "guarantee", "guarantees", "infer", "infers", "conclude", "concludes",
        "assume", "assumes", "treat", "treats", "consider", "considers", "study", "studies", "examine", "examines",
        "test", "tests", "check", "checks", "prepare", "prepares", "track", "tracks", "probe", "probes",
        "tune", "tunes", "adjust", "adjusts", "apply", "applies", "add", "adds", "remove", "removes", "lift", "lifts",
        "open", "opens", "close", "closes", "split", "splits", "mix", "mixes", "hybridize", "hybridizes",
        "condense", "condenses", "oscillate", "oscillates", "propagate", "propagates", "scatter", "scatters",
        "relax", "relaxes", "thermalize", "thermalizes", "localize", "localizes", "dephase", "dephases",
        "flatten", "flattens", "broaden", "broadens", "soften", "softens", "pin", "pins", "collapse", "collapses",
        "absorb", "absorbs", "emit", "emits", "conduct", "conducts", "interact", "interacts", "behave", "behaves",
        "equal", "equals", "cancel", "cancels", "balance", "balances", "vary", "varies", "shrink", "shrinks",
        "melt", "melts", "halt", "halts", "arrest", "arrests", "trigger", "triggers", "lock", "locks",
        "mimic", "mimics", "suffer", "suffers", "contact", "contacts", "align", "aligns", "lack", "lacks",
        "exist", "exists", "extend", "extends", "span", "spans", "mediate", "mediates", "accelerate", "accelerates",
        "misidentify", "misidentifies", "degrade", "degrades", "exclude", "excludes", "rule", "rules",
        "signal", "signals", "reverse", "reverses", "mask", "masks", "obscure", "obscures", "intervene", "intervenes",
        "transfer", "transfers", "stabilize", "stabilizes", "destabilize", "destabilizes",
    }
)

# Math-definition clause exemptions (applied BEFORE stripping placeholders so routine
# `"where $x$ is ..."` or sentence-initial `"If $g > g_c$,"` never inflate clause load).
_PROSE_MATH_DEF_WHERE_RE = re.compile(
    r"\bwhere\s+(?:the\s+(?:[A-Za-z\-]+\s+){0,3})?<MATH_\d+>",
    re.IGNORECASE,
)
_PROSE_MATH_SIMPLE_COND_RE = re.compile(
    r"^\s*(?:If|When|For)\s+(?:the\s+(?:[A-Za-z\-]+\s+){0,2})?<MATH_\d+>(?:[^,]{0,25}),",
    re.IGNORECASE,
)
_PROSE_CAUSAL_RE = re.compile(
    r"\b(?:because|since|therefore|thus|hence|consequently|thereby|whereby|so\s+that|"
    r"inasmuch\s+as|owing\s+to|due\s+to|accordingly)\b",
    re.IGNORECASE,
)
_PROSE_CONCESSIVE_RE = re.compile(
    r"\b(?:although|though|even\s+though|whereas|while|however|nevertheless|nonetheless|"
    r"yet|instead|rather\s+than|despite|in\s+spite\s+of|conversely|in\s+contrast|"
    r"alternatively|unlike|on\s+the\s+other\s+hand)\b",
    re.IGNORECASE,
)
_PROSE_CONDITIONAL_RE = re.compile(
    r"\b(?:unless|provided(?:\s+that)?|assuming(?:\s+that)?|whenever|if|only\s+when|only\s+if|"
    r"as\s+long\s+as|subject\s+to|except\s+when|otherwise|barring)\b",
    re.IGNORECASE,
)
_PROSE_REL_PART_RE = re.compile(
    r"\b(?:which|wherein|whereby|whose|whom|whether)\b|"
    r"(?:,\s*(?:leading|resulting|yielding|giving|inducing|producing|implying|ensuring|"
    r"preventing|allowing|enabling|forcing|requiring|reflecting|indicating|revealing|"
    r"leaving|rendering|causing|driving|breaking|preserving|violating|maintaining|"
    r"generating|suppressing|enhancing|altering|shifting|confirming|combining|balancing)\b)",
    re.IGNORECASE,
)
_PROSE_WHERE_RE = re.compile(r"\bwhere\b", re.IGNORECASE)
_PROSE_HEAVY_PUNCT_RE = re.compile(r";|---|(?<=\s)--(?=\s)|\u2014")
_PROSE_PH_RANGE_DASH_RE = re.compile(r"(?<=>)--(?=<)")
_PROSE_MULTIWORD_ENUM_RE = re.compile(
    r"(?:[A-Za-z][A-Za-z\-']+\s+[A-Za-z][A-Za-z\-']+(?:\s+[A-Za-z][A-Za-z\-']+){0,3},\s+){2,}"
    r"(?:and|or)\s+[A-Za-z][A-Za-z\-']+\s+[A-Za-z][A-Za-z\-']+",
    re.IGNORECASE,
)
_PROSE_BUREAU_NOM_RE = re.compile(
    r"\bthe\s+[a-z]{4,}(?:tion|sion|ment|ance|ence|ity|ness)\s+of\b",
    re.IGNORECASE,
)
_PROSE_OF_CHAIN_RE = re.compile(
    r"\bof\s+(?:the\s+|a\s+|an\s+)?(?:[A-Za-z][A-Za-z\-']+\s+){1,6}of\b",
    re.IGNORECASE,
)


def analyze_prose_cognitive_load(
    masked_prose: str,
    *,
    profile: str = "prl_main",
) -> dict[str, Any]:
    """Compute math-deconfounded pure-English cognitive load (`prose_cognitive_load`).

    Zero-GPU, pure-stdlib, accepts already-masked text (zero extra `mask_text` calls).
    Combines two orthogonal readability axes:
      - Axis 1 (propositional / clause turns): causal/concessive/conditional pivots + `;`/`—`
        + non-math-defining subordinators/participial tack-ons + 1.5 * multi-word 3+ enumerations.
      - Axis 2 (nominalization & jammed noun stacks): bureaucratic `"the ...tion of"` / `"of...of"`
        chains + 1.5 * consecutive unexpanded content-word runs of length >= 5 (sparing standard
        3-4 word physics terms like `"density matrix renormalization group"`).
    """
    resolved = resolve_lint_profile(profile, text=masked_prose)
    cleaned = re.sub(r"<COMMENT_[1-9]\d*>", "", masked_prose.replace("\r\n", "\n").replace("\r", "\n"))
    cleaned = _HEADING_CMD_STRIP_RE.sub(" ", cleaned).strip()
    sents_masked = split_prose_sentences_for_lint(cleaned)

    prose_word_count = 0
    sent_clauses: list[float] = []
    total_pivots = 0
    total_subords = 0
    total_enums = 0
    total_bureau = 0
    stack5_count = 0

    for sm in sents_masked:
        s_deconf = _PROSE_MATH_DEF_WHERE_RE.sub(" ", sm)
        s_deconf = _PROSE_MATH_SIMPLE_COND_RE.sub(" ", s_deconf)
        # Collapse placeholder-to-placeholder range en-dashes (`<REF_1>--<REF_2>`) before spacing placeholders
        s_deconf = _PROSE_PH_RANGE_DASH_RE.sub(" ", s_deconf)

        # Keep `_PH_` as an explicit chunk boundary so math spans never bridge adjacent words into fake noun stacks
        s_ph = PLACEHOLDER_RE.sub(" _PH_ ", s_deconf)
        s_ph = re.sub(r"\\(?:emph|textbf|textit|textrm|textsl|textsc)\{([^{}]*)\}", r"\1", s_ph)
        s_ph = re.sub(r"\\[A-Za-z]+\*?", " ", s_ph)
        s_clean = re.sub(r"\s+", " ", s_ph.replace("_PH_", " ")).strip()
        if not s_clean:
            continue

        words = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", s_clean)
        prose_word_count += len(words)

        c_piv = (
            len(_PROSE_CAUSAL_RE.findall(s_clean))
            + len(_PROSE_CONCESSIVE_RE.findall(s_clean))
            + len(_PROSE_CONDITIONAL_RE.findall(s_clean))
            + len(_PROSE_HEAVY_PUNCT_RE.findall(s_clean))
        )
        c_sub = len(_PROSE_REL_PART_RE.findall(s_clean)) + len(_PROSE_WHERE_RE.findall(s_clean))
        c_en = len(_PROSE_MULTIWORD_ENUM_RE.findall(s_clean))

        sent_clauses.append(1.0 + c_piv + c_sub + c_en)
        total_pivots += c_piv
        total_subords += c_sub
        total_enums += c_en

        total_bureau += len(_PROSE_BUREAU_NOM_RE.findall(s_clean)) + len(_PROSE_OF_CHAIN_RE.findall(s_clean))

        chunks = re.split(r"(?:[,;:()\[\]\u2014]+|--+|_PH_)", s_ph)
        for ch in chunks:
            toks = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", ch)
            run_len = 0
            for tok in toks:
                tl = tok.lower()
                if tl in _PROSE_FUNCTION_WORDS or len(tl) <= 1:
                    if run_len >= 5:
                        stack5_count += 1
                    run_len = 0
                else:
                    run_len += 1
            if run_len >= 5:
                stack5_count += 1

    clause_turns = round(total_pivots + total_subords + 1.5 * total_enums, 2)
    nominal_stacks = total_bureau + stack5_count
    prose_load = round(clause_turns + total_bureau + 1.5 * stack5_count, 2)
    prose_dens = round(100.0 * prose_load / max(prose_word_count, 1), 2)
    max_sent_clauses = round(max(sent_clauses, default=1.0), 2)

    if resolved == "sm_appendix":
        prose_density_cap, prose_load_cap = 9.5, 6.0
    else:
        prose_density_cap, prose_load_cap = 7.5, 4.5

    triggered = (
        prose_word_count >= 25
        and prose_dens >= prose_density_cap
        and prose_load >= prose_load_cap
    )

    return {
        "profile": resolved,
        "prose_word_count": prose_word_count,
        "prose_clause_turns": clause_turns,
        "prose_logic_pivots": total_pivots,
        "prose_subords": total_subords,
        "prose_enums": total_enums,
        "prose_bureau_noms": total_bureau,
        "prose_noun_stacks": stack5_count,
        "prose_nominal_stacks": nominal_stacks,
        "prose_cognitive_load": prose_load,
        "prose_density_per_100w": prose_dens,
        "prose_density_cap": prose_density_cap,
        "prose_load_cap": prose_load_cap,
        "max_sentence_clauses": max_sent_clauses,
        "triggered": triggered,
    }


_SETUP_DEF_ROLES: frozenset[str] = frozenset({"setup", "definition"})


def compute_concept_density(
    text: str,
    *,
    is_raw_latex: bool = True,
    rules: ProjectRules | None = None,
    known_acronyms: set[str] | None = None,
    profile: str = "prl_main",
    role: str | None = None,
    is_definition_paragraph: bool = False,
    prior_symbols: set[str] | None = None,
    reintroduced_symbols: set[str] | None = None,
    exempt_symbols: set[str] | None = None,
    mask_res: MaskResult | None = None,
) -> dict[str, Any]:
    """Compute unified three-track paragraph cognitive load metrics (`CONCEPT_DENSITY_ALERT`).

    Track 1 (`novel_concept_load`): newly introduced symbol stems (weighted 0.5x in PRL
    `setup`/`definition` paragraphs, 1.0x elsewhere; + 0.5 * SM long-gap reintroduced symbols)
    + explicit/coined terms + prose parenthetical pairs.
    Track 2 (`active_symbol_crowding`): total simultaneous non-exempt symbols in one paragraph
    (catches paragraphs juggling >=8 / >=10 already-defined symbols in tight prose; full weight).
    Track 3 (`prose_cognitive_load`): pure-English logical-turn, bureaucratic nominalization,
    and 5+ content-word stack load (closes the 0-formula / 0-parenthetical blind spot; full weight).
    """
    resolved = resolve_lint_profile(profile, text=text)
    raw = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    if mask_res is not None:
        masked_no_cmt = re.sub(r"<COMMENT_[1-9]\d*>", "", mask_res.masked)
        prose = _HEADING_CMD_STRIP_RE.sub(" ", masked_no_cmt)
        present_math_phs = set(re.findall(r"<(?:MATH|DMATH)_[1-9]\d*>", prose))
        raw_math_items = [
            v for k, v in mask_res.mapping.items() if k in present_math_phs
        ]
    elif is_raw_latex:
        raw_no_head = _HEADING_CMD_STRIP_RE.sub(" ", raw)
        mres = mask_text(raw_no_head, mask_numbers=True, preserve_comments=False)
        prose = mres.masked
        raw_math_items = [
            v for k, v in mres.mapping.items() if k.startswith(("<MATH_", "<DMATH_"))
        ]
    else:
        prose = _HEADING_CMD_STRIP_RE.sub(" ", raw)
        raw_math_items = []

    prose_no_ph = PLACEHOLDER_RE.sub(" PH ", prose)
    words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", prose_no_ph)
    raw_word_count = len(words)
    n_words = max(raw_word_count, 1)

    # Separate static exempt whitelist (`rules.known_symbols` / `exempt_symbols`) from
    # manuscript-prior symbols (`prior_symbols`, which stay visible in Track 2 crowding).
    prior_raw = {s.strip() for s in (prior_symbols or set()) if s and s.strip()}
    reintro_raw = {s.strip() for s in (reintroduced_symbols or set()) if s and s.strip()}
    if exempt_symbols is not None:
        eff_exempt = {s.strip() for s in exempt_symbols if s and s.strip()}
    else:
        eff_exempt = {s.strip() for s in (rules.known_symbols if rules else []) if s and s.strip()}
        if prior_raw:
            prior_stem_check = {_symbol_base_stem(s) for s in prior_raw} | prior_raw
            eff_exempt = {
                s for s in eff_exempt if s not in prior_stem_check and _symbol_base_stem(s) not in prior_stem_check
            }

    prior_stems = {_symbol_base_stem(s) for s in prior_raw} | prior_raw
    reintro_stems = {_symbol_base_stem(s) for s in reintro_raw} | reintro_raw

    active_symbols = extract_prose_symbol_stems(raw_math_items, known_symbols=eff_exempt)
    novel_symbols: list[str] = []
    reintroduced_list: list[str] = []
    reused_symbols: list[str] = []
    for stem in active_symbols:
        if stem in reintro_stems:
            reintroduced_list.append(stem)
        elif stem in prior_stems:
            reused_symbols.append(stem)
        else:
            novel_symbols.append(stem)

    novel_symbols_count = len(novel_symbols)
    reintroduced_symbols_count = len(reintroduced_list)
    reused_symbols_count = len(reused_symbols)
    active_symbols_count = len(active_symbols)
    active_symbols_per_100w = round(100.0 * active_symbols_count / n_words, 2)

    # New terms: explicit \emph{...} / ``...'' / coined hyphen compounds / newly defined acronyms
    allowed_compounds = set(rules.allowed_compounds) if rules else set()
    unique_terms: set[str] = set()
    for em in _EXPLICIT_TERM_EMPH_RE.finditer(prose):
        inner = (em.group(1) or em.group(2) or "").strip()
        inner_clean = PLACEHOLDER_RE.sub(" ", inner)
        inner_clean = re.sub(r"\\[A-Za-z]+\*?", " ", inner_clean)
        toks = re.findall(r"[A-Za-z][A-Za-z'-]*", inner_clean)
        if toks:
            unique_terms.add(" ".join(toks).lower())
    for cmp_tok in find_coined_compounds(prose_no_ph, allowed_compounds=allowed_compounds):
        unique_terms.add(cmp_tok.lower())
    for acr in _ACRONYM_DEF_IN_PROSE_RE.findall(prose_no_ph):
        if acr != "PH":
            unique_terms.add(f"acr:{acr}")

    new_terms_count = len(unique_terms)
    prose_paren_pairs = count_prose_parentheticals(prose)

    # Track 1: Novel concept introduction budget
    # For PRL setup/definition paragraphs, routine new-symbol definitions are weighted at 0.5x
    # while explicit/coined terms, prose parentheticals, Track 2 crowding, and Track 3 prose load
    # remain at full weight.
    role_norm = (role or "").strip().lower()
    is_setup_or_def = bool(is_definition_paragraph or role_norm in _SETUP_DEF_ROLES)
    novel_symbol_weight = 0.5 if (resolved == "prl_main" and is_setup_or_def) else 1.0

    raw_concept_load = (
        novel_symbol_weight * novel_symbols_count
        + 0.5 * reintroduced_symbols_count
        + new_terms_count
        + prose_paren_pairs
    )
    concept_load: int | float = (
        int(raw_concept_load) if raw_concept_load == int(raw_concept_load) else round(raw_concept_load, 2)
    )
    density_per_100w = round(100.0 * raw_concept_load / n_words, 2)

    if resolved == "sm_appendix":
        density_cap, load_cap = 6.0, 5
        active_cap_count, active_cap_dens = 10, 14.0
    else:
        density_cap, load_cap = 4.0, 4
        active_cap_count, active_cap_dens = 8, 10.0

    novel_triggered = raw_word_count >= 25 and density_per_100w > density_cap and raw_concept_load >= load_cap

    # Track 2: Active symbol crowding budget
    active_crowding_triggered = (
        raw_word_count >= 25
        and active_symbols_count >= active_cap_count
        and active_symbols_per_100w > active_cap_dens
    )

    # Track 3: Pure-English prose cognitive load
    prose_info = analyze_prose_cognitive_load(prose, profile=resolved)
    prose_load_triggered = bool(prose_info["triggered"])

    trigger_reasons: list[str] = []
    if novel_triggered:
        trigger_reasons.append("novel_concept_load")
    if active_crowding_triggered:
        trigger_reasons.append("active_symbol_crowding")
    if prose_load_triggered:
        trigger_reasons.append("prose_cognitive_load")

    return {
        "profile": resolved,
        "word_count": raw_word_count,
        "new_symbols_count": novel_symbols_count,
        "new_symbols": novel_symbols,
        "novel_symbols_count": novel_symbols_count,
        "reintroduced_symbols_count": reintroduced_symbols_count,
        "reused_symbols_count": reused_symbols_count,
        "active_symbols_count": active_symbols_count,
        "active_symbols_per_100w": active_symbols_per_100w,
        "active_symbol_crowding_triggered": active_crowding_triggered,
        "new_terms_count": new_terms_count,
        "prose_paren_pairs": prose_paren_pairs,
        "concept_load": concept_load,
        "concept_density_per_100w": density_per_100w,
        "density_cap": density_cap,
        "load_cap": load_cap,
        "is_definition_paragraph": is_setup_or_def,
        "novel_symbol_weight": novel_symbol_weight,
        "prose_word_count": prose_info["prose_word_count"],
        "prose_clause_turns": prose_info["prose_clause_turns"],
        "prose_nominal_stacks": prose_info["prose_nominal_stacks"],
        "prose_cognitive_load": prose_info["prose_cognitive_load"],
        "prose_density_per_100w": prose_info["prose_density_per_100w"],
        "prose_load_triggered": prose_load_triggered,
        "max_sentence_clauses": prose_info["max_sentence_clauses"],
        "trigger_reasons": trigger_reasons,
        "triggered": bool(trigger_reasons),
    }


def build_density_remediation(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Compatibility forwarding wrapper for `asr.density_remediation.build_density_remediation`."""
    from asr.density_remediation import build_density_remediation as _impl

    return _impl(*args, **kwargs)


# ---------------------------------------------------------------------------
# Phase 1.5 Advisory Checks (Reusable by `mentor_lint`, `audit`, & `scanner`)
# ---------------------------------------------------------------------------

_MICRO_BRANCH_VERB_RE = re.compile(
    r"\b(?:extend|enlarge|modify|replace|generalize|supplement)\s+or\s+"
    r"(?:replace|modify|extend|complement)\b",
    re.IGNORECASE,
)
_MICRO_BRANCH_EITHER_RE = re.compile(
    r"\beither\s+[^.!?;]{3,65}\s+or\s+[^.!?;]{2,45}",
    re.IGNORECASE,
)
_MOTIVATION_ROLES: frozenset[str] = frozenset(
    {"motivation", "intro", "introduction", "abstract", "background", "context"}
)
_DISJUNCT_OK_ROLES: frozenset[str] = frozenset(
    {"", "motivation", "intro", "introduction", "abstract", "background", "context", "outlook", "discussion"}
)

_THIS_DISTINCT_RE = re.compile(
    r"\bThis\s+[^.!?]{1,60}\s+(?:is|are|remains?)\s+distinct\s+from\b",
    re.IGNORECASE,
)
_INITIAL_DISTINCT_UNLIKE_RE = re.compile(
    r"^\s*(?:Distinct\s+from|Unlike)\b",
    re.IGNORECASE,
)
_ANALOGY_BRIDGE_RE = re.compile(
    r"\b(?:correspond(?:s|ed|ing)?\s+to|analogous\s+to|in\s+analogy\s+(?:to|with)|for\s+instance)\b|"
    r"\bthe\s+(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:[A-Za-z0-9_<>\-]+[\s-]+){1,6}(?:are|is)\s+the\b",
    re.IGNORECASE,
)
_SCOPE_ROLES: frozenset[str] = frozenset(
    {"setup", "result", "theorem", "definition", "proposition", "lemma", "main_result"}
)
_SCOPE_CLAIM_RE = re.compile(
    r"\b(?:symmetry\s+class|duality\s+(?:map|transformation|relation)|self-dual(?:ity)?|"
    r"our\s+(?:theorem|proposition|result|lemma)|main\s+(?:theorem|result)|"
    r"swapping|every\s+hamiltonian|entire\s+(?:symmetry|model)\s+class)\b",
    re.IGNORECASE,
)
_CONCRETE_EXAMPLE_CUE_RE = re.compile(
    r"\b(?:e\.g\.|for\s+instance|for\s+example|explicitly|as\s+an\s+example|"
    r"concrete(?:ly)?|counterexample|such\s+as|namely)\b|"
    r"H_\{\\mathrm\{|\bH_0\s*=|\\ell\s*=\s*\d",
    re.IGNORECASE,
)


def check_micro_branching_in_motivation(
    prose_no_ph: str,
    *,
    role: str | None = None,
    is_abstract: bool = False,
) -> list[dict[str, str]]:
    """Detect non-load-bearing disjunctive lead-ins (`MICRO_BRANCHING_IN_MOTIVATION`)."""
    role_norm = (role or "").strip().lower()
    hits: list[dict[str, str]] = []
    if is_abstract or role_norm in _DISJUNCT_OK_ROLES:
        m = _MICRO_BRANCH_VERB_RE.search(prose_no_ph)
        if m:
            hits.append(
                {
                    "rule_id": "MICRO_BRANCHING_IN_MOTIVATION",
                    "severity": "info",
                    "category": "readability",
                    "span": m.group(0),
                    "message": (
                        "Non-load-bearing disjunctive lead-in in motivation/intro — commit to one clean "
                        "narrative framing instead of hedging with 'extend or replace'."
                    ),
                }
            )
            return hits
    if is_abstract or role_norm in _MOTIVATION_ROLES:
        m2 = _MICRO_BRANCH_EITHER_RE.search(prose_no_ph)
        if m2:
            hits.append(
                {
                    "rule_id": "MICRO_BRANCHING_IN_MOTIVATION",
                    "severity": "info",
                    "category": "readability",
                    "span": m2.group(0)[:90],
                    "message": (
                        "Branching 'either ... or ...' inside motivation/abstract — prune secondary branches "
                        "before locking the Skeleton IR."
                    ),
                }
            )
    return hits


def check_unanchored_defensive_hedge(masked_prose: str) -> list[dict[str, str]]:
    """Detect isolated defensive reviewer-warding clauses (`UNANCHORED_DEFENSIVE_HEDGE`)."""
    hits: list[dict[str, str]] = []
    for sent in split_prose_sentences_for_lint(masked_prose):
        has_anchor = bool(re.search(r"<(?:CITE|REF)_[1-9]\d*>|\\(?:cite|ref|eqref)\b", sent))
        if has_anchor:
            continue
        m = _THIS_DISTINCT_RE.search(sent) or _INITIAL_DISTINCT_UNLIKE_RE.search(sent)
        if m:
            hits.append(
                {
                    "rule_id": "UNANCHORED_DEFENSIVE_HEDGE",
                    "severity": "info",
                    "category": "readability",
                    "span": PLACEHOLDER_RE.sub(" PH ", sent).strip()[:90],
                    "message": (
                        "Unanchored defensive contrast ('distinct from' / 'Unlike ...' without citation/section "
                        "anchor) — prune as `[weight: cut_candidate]` or anchor to a concrete reference."
                    ),
                }
            )
            break
    return hits


def check_analogy_object(prose_no_ph: str) -> list[dict[str, str]]:
    """Flag prose equivalence/analogy bridges (`ANALOGY_OBJECT_CHECK`) to verify LHS vs RHS objects."""
    m = _ANALOGY_BRIDGE_RE.search(prose_no_ph)
    if not m:
        return []
    return [
        {
            "rule_id": "ANALOGY_OBJECT_CHECK",
            "severity": "info",
            "category": "readability",
            "span": m.group(0)[:90],
            "message": (
                "Prose equivalence/analogy bridge detected — verify LHS and RHS are genuinely the same "
                "mathematical object (not a mere count coincidence)."
            ),
        }
    ]


def check_scope_misreading_stress_test(
    text: str,
    *,
    role: str | None = None,
    is_abstract: bool = False,
    is_raw_latex: bool = True,
    mask_res: MaskResult | None = None,
) -> list[dict[str, str]]:
    """Emit advisory `SCOPE_MISREADING_STRESS_TEST` when setup/result/theorem or symmetry/duality claims lack a concrete example cue."""
    role_norm = (role or "").strip().lower()
    if is_abstract and role_norm not in _SCOPE_ROLES:
        return []
    if mask_res is not None:
        prose_no_ph = PLACEHOLDER_RE.sub(" PH ", re.sub(r"<COMMENT_[1-9]\d*>", "", mask_res.masked))
    elif is_raw_latex:
        mres = mask_text(text.replace("\r\n", "\n"), mask_numbers=True, preserve_comments=False)
        prose_no_ph = PLACEHOLDER_RE.sub(" PH ", mres.masked)
    else:
        prose_no_ph = PLACEHOLDER_RE.sub(" PH ", text)

    triggered = role_norm in _SCOPE_ROLES
    if not triggered and role_norm not in _MOTIVATION_ROLES:
        triggered = bool(_SCOPE_CLAIM_RE.search(prose_no_ph))
    if not triggered:
        return []

    if _CONCRETE_EXAMPLE_CUE_RE.search(text) or _CONCRETE_EXAMPLE_CUE_RE.search(prose_no_ph):
        return []

    return [
        {
            "rule_id": "SCOPE_MISREADING_STRESS_TEST",
            "severity": "info",
            "category": "readability",
            "span": f"role={role_norm or 'auto'}",
            "message": (
                "Scope-misreading stress test: clarify the model/symmetry-class scope and add a concrete "
                "example (e.g., `for instance`, `e.g.`) only where a skimming reader could misread the scope."
            ),
        }
    ]


def detect_phase15_advisory_flags(
    text: str,
    *,
    is_raw_latex: bool = True,
    role: str | None = None,
    is_abstract: bool = False,
    allowed_compounds: set[str] | None = None,
    allowed_jargon: set[str] | None = None,
    include_coined_terms: bool = True,
    mask_res: MaskResult | None = None,
) -> list[dict[str, str]]:
    """Run all deterministic Phase 1.5 advisory checks (reused by `mentor_lint`, `audit`, and `scanner`)."""
    raw = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    active_mres: MaskResult | None = mask_res
    if active_mres is None and is_raw_latex:
        active_mres = mask_text(raw, mask_numbers=True, preserve_comments=False)
    if active_mres is not None:
        masked = re.sub(r"<COMMENT_[1-9]\d*>", "", active_mres.masked)
    else:
        masked = raw
    prose_no_ph = PLACEHOLDER_RE.sub(" PH ", masked)

    flags: list[dict[str, str]] = []
    flags.extend(
        check_micro_branching_in_motivation(
            prose_no_ph, role=role, is_abstract=is_abstract
        )
    )
    flags.extend(check_unanchored_defensive_hedge(masked))
    flags.extend(check_analogy_object(prose_no_ph))
    flags.extend(
        check_scope_misreading_stress_test(
            raw,
            role=role,
            is_abstract=is_abstract,
            is_raw_latex=is_raw_latex,
            mask_res=active_mres,
        )
    )
    if include_coined_terms:
        for item in detect_coined_physics_terms(
            raw,
            is_raw_latex=is_raw_latex,
            allowed_compounds=allowed_compounds,
            allowed_jargon=allowed_jargon,
            mask_res=active_mres,
        ):
            flags.append(
                {
                    "rule_id": "COINED_PHYSICS_TERM",
                    "severity": "info",
                    "category": "coined_physics_term",
                    "span": str(item["term"]),
                    "message": (
                        f"Candidate non-standard coined physics term '{item['term']}' — verify whether a "
                        "standard literature name exists before locking the Skeleton IR."
                    ),
                }
            )
    return flags


def lint_physics_prose(
    text: str,
    *,
    is_raw_latex: bool = True,
    known_acronyms: set[str] | None = None,
    rules: ProjectRules | None = None,
    profile: str = "prl_main",
    role: str | None = None,
    is_abstract: bool = False,
    prior_symbols: set[str] | None = None,
    exempt_symbols: set[str] | None = None,
    mask_res: MaskResult | None = None,
) -> MentorLintReport:
    """Run advisory universal readability lints + optional `.asr-rules.yaml` checks on a paragraph.

    Works on either raw LaTeX (masked once internally and shared across all sub-checks)
    or already-masked placeholder text (`is_raw_latex=False`), or a caller-provided `mask_res`.
    """
    issues: list[MentorLintIssue] = []

    raw_text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    resolved_profile = resolve_lint_profile(profile, text=raw_text, is_abstract=is_abstract)
    active_mask_res: MaskResult | None = mask_res
    if is_raw_latex and active_mask_res is None:
        active_mask_res = mask_text(raw_text, mask_numbers=True, preserve_comments=True)
    if active_mask_res is not None:
        prose = active_mask_res.masked
        raw_math_items = [
            v for k, v in active_mask_res.mapping.items() if k.startswith(("<MATH_", "<DMATH_"))
        ]
    else:
        prose = raw_text
        raw_math_items = []

    prose_no_ph = PLACEHOLDER_RE.sub(" PH ", prose)
    words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", prose_no_ph)
    n_words = max(len(words), 1)
    allowed_jargon = {j.strip() for j in (rules.allowed_jargon if rules else []) if j.strip()}

    # 1. Universal vague AI-metaphor & hollow catch-all checks
    vague_hits: list[str] = []
    for rule_id, cat, msg, pat in UNIVERSAL_VAGUE_PATTERNS:
        m = pat.search(prose_no_ph)
        if m:
            vague_hits.append(m.group(0))
            issues.append(
                MentorLintIssue(
                    rule_id=rule_id,
                    severity="warn",
                    message=msg,
                    span=m.group(0),
                    category=cat,
                )
            )

    # 1b. R12: Non-academic CS/ML/engineering/audit-harness jargon
    non_academic_hits: list[str] = []
    for rule_id, cat, msg, pat in NON_ACADEMIC_JARGON_PATTERNS:
        matched_spans = [
            m.group(0)
            for m in pat.finditer(prose_no_ph)
            if not _is_jargon_exempt(m.group(0), allowed_jargon)
        ]
        if matched_spans:
            non_academic_hits.extend(matched_spans)
            issues.append(
                MentorLintIssue(
                    rule_id=rule_id,
                    severity="warn",
                    message=msg,
                    span=", ".join(dict.fromkeys(matched_spans))[:90],
                    category=cat,
                )
            )

    # 2. Universal grammar & quantifier clarity checks
    for rule_id, msg, pat in MENTOR_GRAMMAR_PATTERNS:
        m = pat.search(prose_no_ph)
        if m:
            issues.append(
                MentorLintIssue(
                    rule_id=rule_id,
                    severity="warn",
                    message=msg,
                    span=m.group(0),
                    category="readability",
                )
            )

    # 3. Syntactically unpackable coined hyphenated-compound density
    allowed_compounds = set(rules.allowed_compounds) if rules else set()
    coined_hyphens = find_coined_compounds(prose_no_ph, allowed_compounds=allowed_compounds)
    coined_per_100 = round(100.0 * len(coined_hyphens) / n_words, 2)
    if len(coined_hyphens) >= 3 and coined_per_100 >= 2.5:
        issues.append(
            MentorLintIssue(
                rule_id="R4_hyphenated_jargon_density",
                severity="warn",
                message=(
                    f"High density of non-standard hyphenated compounds ({len(coined_hyphens)} in "
                    f"{n_words} words) — unpack syntactically self-evident compounds into natural phrases."
                ),
                span=", ".join(coined_hyphens[:5]),
                category="unpackable_compound",
            )
        )

    # 4. Parenthetical clutter (long explanatory parentheticals or >=4 parentheticals)
    parens = re.findall(r"\(([^()]+)\)", prose)
    long_parens = [
        p.strip()
        for p in parens
        if len(re.findall(r"[A-Za-z0-9]+", PLACEHOLDER_RE.sub(" PH ", p))) >= 6
        and not re.match(r"^(?:see|cf\.|i\.e\.|e\.g\.|Fig|Eq|Ref|Sec|App)\b", p.strip(), re.IGNORECASE)
    ]
    for lp in long_parens[:2]:
        issues.append(
            MentorLintIssue(
                rule_id="R7_long_parenthetical",
                severity="warn",
                message="Long explanatory parenthetical (>=6 words) — avoid hiding core physical conditions or motivations inside parentheses.",
                span=f"({lp[:90]})",
                category="readability",
            )
        )
    if len(parens) >= 4:
        issues.append(
            MentorLintIssue(
                rule_id="R7_parenthetical_clutter",
                severity="info",
                message=f"High parenthetical count ({len(parens)} pairs in one paragraph) — check if some can be folded into natural prose.",
                span=f"{len(parens)} parentheticals",
                category="readability",
            )
        )

    # 5. Excessive ', which' clauses
    comma_which = re.findall(r",\s+which\b", prose_no_ph, re.IGNORECASE)
    if len(comma_which) >= 3:
        issues.append(
            MentorLintIssue(
                rule_id="R8_excessive_comma_which",
                severity="info",
                message=f"Repeated ', which' non-restrictive clauses ({len(comma_which)} times) — verify antecedents are unambiguous and consider splitting.",
                span=f"{len(comma_which)}x ', which'",
                category="readability",
            )
        )

    # 6. Unexpanded uncommon acronyms (respects COMMON_PHYSICS_ACRONYMS + known_acronyms + rules)
    exempt = set(COMMON_PHYSICS_ACRONYMS) | (known_acronyms or set())
    if rules:
        exempt |= set(rules.known_acronyms)
    defined_here = set(re.findall(r"\(([A-Z][A-Z0-9]{1,5})\)", prose_no_ph))
    found_acronyms = sorted(set(re.findall(r"\b([A-Z]{3,6})\b", prose_no_ph)))
    unexpanded = [a for a in found_acronyms if a not in exempt and a not in defined_here and a != "PH"]
    if unexpanded:
        issues.append(
            MentorLintIssue(
                rule_id="R10_unexpanded_acronym",
                severity="info",
                message="Uncommon acronym(s) not expanded in this paragraph — ensure first main-text occurrence (from Intro) defines them.",
                span=", ".join(unexpanded[:6]),
                category="readability",
            )
        )

    # 6b. R13: Unexpanded internal script/code/table shorthand identifiers
    shorthand_exempt = exempt | allowed_jargon
    shorthand_hits = find_internal_shorthands(
        prose_no_ph,
        exempt=shorthand_exempt,
        raw_math_items=raw_math_items,
    )
    if shorthand_hits:
        issues.append(
            MentorLintIssue(
                rule_id="R13_internal_shorthand_id",
                severity="warn",
                message=(
                    "Internal script/table/code identifier(s) leaking into prose — replace with descriptive "
                    "physical names or standard mathematical notation (or whitelist via 'allowed_jargon')."
                ),
                span=", ".join(dict.fromkeys(shorthand_hits))[:90],
                category="internal_shorthand",
            )
        )

    # 7. Optional Layer-2 Project / Group Rules (`.asr-rules.yaml` — OFF unless configured)
    if rules is not None:
        for phrase in rules.banned_phrases:
            m = _phrase_pattern(phrase).search(prose_no_ph)
            if m:
                issues.append(
                    MentorLintIssue(
                        rule_id="PROJECT_BANNED_PHRASE",
                        severity="warn",
                        message=f"Disallowed by project rulebook (`.asr-rules.yaml`): avoid '{phrase}'.",
                        span=m.group(0),
                        category="project_rule",
                    )
                )
        for old_term, new_term in rules.preferred_terms.items():
            m = _phrase_pattern(old_term).search(prose_no_ph)
            if m:
                issues.append(
                    MentorLintIssue(
                        rule_id="PROJECT_PREFERRED_TERM",
                        severity="warn",
                        message=f"Project terminology preference: replace '{old_term}' with '{new_term}'.",
                        span=m.group(0),
                        category="project_rule",
                    )
                )
        if is_raw_latex and rules.notation_rules.uppercase_dimension_d:
            dim_lower = re.findall(r"(?:\b[1-4]d\b|\$[^$]{1,8}\$d\b)", raw_text)
            if dim_lower:
                issues.append(
                    MentorLintIssue(
                        rule_id="R11_lowercase_dimension",
                        severity="warn",
                        message="Lowercase dimension notation detected — project rulebook prefers uppercase 'D' (e.g., '$n+1$D', '2D').",
                        span=", ".join(dim_lower[:4]),
                        category="project_rule",
                    )
                )
        if is_raw_latex and rules.notation_rules.max_chained_equalities is not None:
            cap = rules.notation_rules.max_chained_equalities
            for m_tex in raw_math_items:
                eq_cnt = len(re.findall(r"(?<![<>!:=\\])=(?!=)", m_tex))
                if eq_cnt > cap:
                    issues.append(
                        MentorLintIssue(
                            rule_id="R11_long_equality_chain",
                            severity="info",
                            message=f"Chained equality with {eq_cnt} '=' signs exceeds project cap of {cap}.",
                            span=m_tex[:80],
                            category="project_rule",
                        )
                    )
                    break

    # 8. P0 Concept Density Budget (`CONCEPT_DENSITY_ALERT` — Three-Track)
    density_info = compute_concept_density(
        raw_text,
        is_raw_latex=is_raw_latex,
        rules=rules,
        known_acronyms=known_acronyms,
        profile=resolved_profile,
        role=role,
        prior_symbols=prior_symbols,
        exempt_symbols=exempt_symbols,
        mask_res=active_mask_res,
    )
    if density_info["triggered"]:
        reasons: list[str] = list(density_info.get("trigger_reasons") or [])
        reason_parts: list[str] = []
        if "novel_concept_load" in reasons:
            reintro_txt = (
                f" + 0.5x{density_info['reintroduced_symbols_count']} reintroduced"
                if density_info.get("reintroduced_symbols_count", 0)
                else ""
            )
            sym_w = float(density_info.get("novel_symbol_weight", 1.0))
            sym_txt = (
                f"{sym_w:g}x{density_info['novel_symbols_count']} setup/def symbols"
                if sym_w != 1.0
                else f"{density_info['novel_symbols_count']} novel symbols"
            )
            reason_parts.append(
                f"novel load {density_info['concept_density_per_100w']}/100w > "
                f"{density_info['density_cap']}/100w (load={density_info['concept_load']} = "
                f"{sym_txt}{reintro_txt} + "
                f"{density_info['new_terms_count']} terms + {density_info['prose_paren_pairs']} prose parens)"
            )
        if "active_symbol_crowding" in reasons:
            reason_parts.append(
                f"active symbol crowding ({density_info['active_symbols_count']} distinct symbols, "
                f"{density_info['active_symbols_per_100w']}/100w; {density_info['reused_symbols_count']} reused)"
            )
        if "prose_cognitive_load" in reasons:
            reason_parts.append(
                f"dense prose clauses/noun stacks ({density_info['prose_density_per_100w']}/100w, "
                f"prose_load={density_info['prose_cognitive_load']} = "
                f"{density_info['prose_clause_turns']} clause turns + "
                f"{density_info['prose_nominal_stacks']} nominal/stack units)"
            )
        span_text = (
            f"load={density_info['concept_load']} ({density_info['concept_density_per_100w']}/100w)"
            if "novel_concept_load" in reasons
            else (
                f"active_syms={density_info['active_symbols_count']} ({density_info['active_symbols_per_100w']}/100w)"
                if "active_symbol_crowding" in reasons
                else f"prose_load={density_info['prose_cognitive_load']} ({density_info['prose_density_per_100w']}/100w)"
            )
        )
        issues.append(
            MentorLintIssue(
                rule_id="CONCEPT_DENSITY_ALERT",
                severity="warn",
                message=(
                    f"High paragraph concept density [{', '.join(reasons)}]: "
                    f"{'; '.join(reason_parts)} — split, simplify nested clauses, or move technical scaffolding to SM."
                ),
                span=span_text,
                category="readability",
            )
        )

    # 9. P0 Abstract Symbol Budget (`ABSTRACT_SYMBOL_BUDGET`)
    abstract_disallowed: list[str] = []
    if is_abstract and resolved_profile == "prl_main":
        abstract_disallowed = check_abstract_symbol_budget(
            raw_text,
            is_raw_latex=is_raw_latex,
            mask_res=active_mask_res,
            abstract_core_symbols=rules.abstract_core_symbols if rules is not None else None,
            known_symbols=(
                exempt_symbols
                if exempt_symbols is not None
                else (rules.known_symbols if rules is not None else None)
            ),
        )
        if abstract_disallowed:
            issues.append(
                MentorLintIssue(
                    rule_id="ABSTRACT_SYMBOL_BUDGET",
                    severity="warn",
                    message=(
                        "PRL abstract contains variable/compound math symbols outside the minimal "
                        "allowlist (Pauli-$[XYZ]$, $\\mathbb{Z}_2$, $\\mathbb{Z}_N$, $\\mathrm{U}(1)$, "
                        "$1\\mathrm{D}$/$2\\mathrm{D}$/$3\\mathrm{D}$) — replace with plain physical wording."
                    ),
                    span=", ".join(abstract_disallowed[:5])[:90],
                    category="readability",
                )
            )

    # 10. P0 Coined Physics Term Census (`COINED_PHYSICS_TERM`)
    coined_term_hits = detect_coined_physics_terms(
        raw_text,
        is_raw_latex=is_raw_latex,
        allowed_compounds=allowed_compounds,
        allowed_jargon=allowed_jargon,
        mask_res=active_mask_res,
    )
    for citem in coined_term_hits:
        issues.append(
            MentorLintIssue(
                rule_id="COINED_PHYSICS_TERM",
                severity="info",
                message=(
                    f"Candidate non-standard coined physics term '{citem['term']}' — verify whether a "
                    "standard literature term exists rather than coining a new label."
                ),
                span=str(citem["term"]),
                category="coined_physics_term",
            )
        )

    # 11. P0 Sentence Load & Prose Parenthetical Tax (`SENTENCE_LOAD_METRICS`)
    sent_info = analyze_sentence_load(
        raw_text,
        is_raw_latex=is_raw_latex,
        profile=resolved_profile,
        mask_res=active_mask_res,
    )
    if sent_info["long_sentence_count"] > 0:
        issues.append(
            MentorLintIssue(
                rule_id="SENTENCE_LOAD_LONG_SENTENCE",
                severity="warn",
                message=(
                    f"Long sentence ({sent_info['max_sentence_words']} words > "
                    f"{sent_info['long_sentence_cap']}w {resolved_profile} cap) — split into shorter causal sentences."
                ),
                span=f"max={sent_info['max_sentence_words']}w ({sent_info['long_sentence_count']} long)",
                category="readability",
            )
        )
    if sent_info["max_sentence_parens"] >= 2 or sent_info["prose_paren_count"] >= 4:
        issues.append(
            MentorLintIssue(
                rule_id="SENTENCE_LOAD_PARENS",
                severity="warn",
                message=(
                    f"High prose parenthetical load (max/sentence={sent_info['max_sentence_parens']}, "
                    f"paragraph={sent_info['prose_paren_count']}, excluding refs/subpanels/acronyms) — "
                    "weave parenthetical conditions directly into prose."
                ),
                span=f"max_sent={sent_info['max_sentence_parens']}, para={sent_info['prose_paren_count']}",
                category="readability",
            )
        )

    # 12. Phase 1.5 Advisory Checks (Micro-Branching, Unanchored Hedges, Analogy Object, Scope Stress Test)
    phase15_flags = detect_phase15_advisory_flags(
        raw_text,
        is_raw_latex=is_raw_latex,
        role=role,
        is_abstract=is_abstract,
        allowed_compounds=allowed_compounds,
        allowed_jargon=allowed_jargon,
        include_coined_terms=False,
        mask_res=active_mask_res,
    )
    for pf in phase15_flags:
        issues.append(
            MentorLintIssue(
                rule_id=pf["rule_id"],
                severity=pf["severity"],
                message=pf["message"],
                span=pf["span"],
                category=pf["category"],
            )
        )

    # 13. Actionable Density Remediation (attached lazily when density or sentence load triggers)
    remediation: dict[str, Any] | None = None
    if (
        density_info["triggered"]
        or sent_info["long_sentence_count"] > 0
        or sent_info["max_sentence_parens"] >= 2
        or sent_info["prose_paren_count"] >= 4
    ):
        try:
            from asr.density_remediation import build_density_remediation as _build_remediation
        except ImportError:
            _build_remediation = None  # type: ignore[assignment]
        if _build_remediation is not None:
            remediation = (
                _build_remediation(
                    raw_text,
                    is_raw_latex=is_raw_latex,
                    mask_res=active_mask_res,
                    rules=rules,
                    profile=resolved_profile,
                    role=role,
                    seen_symbols=prior_symbols,
                    exempt_symbols=exempt_symbols,
                    density_info=density_info,
                    sent_info=sent_info,
                )
                or None
            )

    metrics: dict[str, object] = {
        "profile": resolved_profile,
        "word_count": n_words,
        "coined_hyphens": len(coined_hyphens),
        "coined_hyphens_per_100w": coined_per_100,
        "coined_compounds": sorted(set(coined_hyphens))[:12],
        "vague_metaphor_count": len(vague_hits),
        "non_academic_jargon_count": len(non_academic_hits),
        "internal_shorthand_count": len(shorthand_hits),
        "parenthetical_count": len(parens),
        "long_parenthetical_count": len(long_parens),
        "comma_which_count": len(comma_which),
        "concept_load": density_info["concept_load"],
        "new_symbols_count": density_info["new_symbols_count"],
        "novel_symbols_count": density_info["novel_symbols_count"],
        "reintroduced_symbols_count": density_info["reintroduced_symbols_count"],
        "reused_symbols_count": density_info["reused_symbols_count"],
        "active_symbols_count": density_info["active_symbols_count"],
        "active_symbols_per_100w": density_info["active_symbols_per_100w"],
        "active_symbol_crowding_triggered": density_info["active_symbol_crowding_triggered"],
        "new_terms_count": density_info["new_terms_count"],
        "prose_paren_pairs": density_info["prose_paren_pairs"],
        "concept_density_per_100w": density_info["concept_density_per_100w"],
        "is_definition_paragraph": density_info["is_definition_paragraph"],
        "prose_word_count": density_info["prose_word_count"],
        "prose_clause_turns": density_info["prose_clause_turns"],
        "prose_nominal_stacks": density_info["prose_nominal_stacks"],
        "prose_cognitive_load": density_info["prose_cognitive_load"],
        "prose_density_per_100w": density_info["prose_density_per_100w"],
        "prose_load_triggered": density_info["prose_load_triggered"],
        "max_sentence_clauses": density_info["max_sentence_clauses"],
        "concept_density_trigger_reasons": density_info["trigger_reasons"],
        "max_sentence_words": sent_info["max_sentence_words"],
        "long_sentence_count": sent_info["long_sentence_count"],
        "prose_paren_count": sent_info["prose_paren_count"],
        "max_sentence_parens": sent_info["max_sentence_parens"],
        "sentence_load_level": sent_info["sentence_load_level"],
        "coined_physics_terms": [c["term"] for c in coined_term_hits][:12],
        "abstract_disallowed_symbols": abstract_disallowed[:12],
    }
    return MentorLintReport(
        issue_count=len(issues),
        issues=issues,
        metrics=metrics,
        remediation=remediation,
    )
