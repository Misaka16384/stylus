"""Deterministic Anti-Drift Audit & Step-1 Skeleton Gate for ASR.

Provides:
1. `check_skeleton_drift`: Step-1 gate (Original Draft -> Paragraph Skeleton IR) enforcing
   order-independent LaTeX/citation/number conservation alongside `validate_skeleton` and
   deterministic semantic drift alerts.
2. `audit_draft`: Cross-step audit (Original Draft <-> Final Candidate) enforcing hard
   entity conservation, structural prose hygiene, 6 deterministic drift alert classes,
   advisory `mentor_lint` (R1-R11), optional graceful `physanchor lint`, and a numbered
   `claim_checklist` (S1..Sk + P1..Pm) with an actionable Brain-Agent verification protocol.
"""

from __future__ import annotations

import itertools
import re
import shutil
import subprocess
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from asr.config import ValidationConfig
from asr.masker import (
    PLACEHOLDER_RE,
    MaskResult,
    _scan_balanced,
    _skip_ws,
    diff_placeholder_bounds,
    expected_placeholder_bounds,
    extract_placeholders,
    mask_text,
    split_skeleton_sections,
    unmask_text,
)
from asr.density_remediation import (
    HARD_CAUSAL_OPEN_RE,
    SOFT_ANAPHORIC_OPEN_RE,
    TOPIC_SHIFT_OPEN_RE,
    _call_with_supported_kwargs,
    jaccard_similarity,
)
from asr.mentor_lint import (
    _phrase_pattern,
    analyze_sentence_load,
    compute_concept_density,
    detect_phase15_advisory_flags,
    lint_physics_prose,
    resolve_lint_profile,
)
from asr.postprocess import (
    check_and_restore_locked_terms,
    compile_locked_predicate_pattern,
    extract_locked_terms,
    extract_skeleton_weights,
    match_locked_predicates,
    select_active_project_locks,
)
from asr.prompting import INERT_PREV_TOKEN_RE
from asr.rules import (
    PaperContext,
    ProjectRules,
    extract_prose_symbol_stems,
    merge_rules_and_context,
)
from asr.validator import (
    ABBR_DOT_RE,
    CHAT_PREAMBLE_RE,
    INVENTED_LATEX_RE,
    IR_TAG_RE,
    LIST_OR_HEADING_RE,
    ROLE_LINE_RE,
    SKELETON_PROOF_TAG_RE,
    SKELETON_TENTATIVE_TAG_RE,
    STRONG_CERTAINTY_WORDS,
    _has_malformed_placeholders,
    is_negated_in_clause,
    prose_word_count,
    validate_skeleton,
)


HIGH_RISK_ALERT_CODES: frozenset[str] = frozenset(
    {
        "NEGATION_SHIFT",
        "QUANTIFIER_SHIFT",
        "DROPPED_CONDITION",
        "CERTAINTY_INFLATION",
        "SIGN_OR_BOUND_SHIFT",
        "MISSING_LOCKED_TERM",
        "MISSING_MATH_QUALIFIER",
        "CONCEPT_SUBSTITUTION",
        "ENTITY_BINDING_SHIFT",
    }
)

# Full set of high-severity fidelity-blocking drift alerts (preserves v4.3 HIGH_RISK_ALERT_CODES contract
# while enforcing author term-gloss conservation across check-skeleton, draft, redraft, and audit).
FIDELITY_BLOCKING_ALERT_CODES: frozenset[str] = HIGH_RISK_ALERT_CODES | frozenset(
    {
        "DROPPED_TERM_GLOSS",
    }
)


AGENT_AUDIT_PROTOCOL = (
    "AGENT AUDIT PROTOCOL (Mandatory before accepting any drafted paragraph):\n"
    "1. Hard & Fidelity Gate: If `hard_passed` is False OR `fidelity_passed` is False "
    "(`high_alert_count > 0`), reject immediately and resolve every item in `hard_errors` "
    "and `missing_premises`.\n"
    "2. Drift Alerts: Inspect every item in `drift_alerts` (NEGATION_SHIFT, QUANTIFIER_SHIFT, "
    "DROPPED_CONDITION, DROPPED_TERM_GLOSS, CERTAINTY_INFLATION, SIGN_OR_BOUND_SHIFT, MISSING_LOCKED_TERM, "
    "MISSING_MATH_QUALIFIER, CONCEPT_SUBSTITUTION, ENTITY_BINDING_SHIFT, PAREN_PATCH_REGRESSION, "
    "MISSING_TERMS, DEPRECATED_TERM_RETAINED) against the original text.\n"
    "3. Claim-by-Claim Checklist: For every item in `claim_checklist` (S1..Sk and any P1..Pm), compare "
    "against the candidate and classify as ENTAILED | STRENGTHENED | INVERTED | DROPPED | INVENTED. "
    "Accept ONLY when 100% of items are ENTAILED (zero STRENGTHENED, INVERTED, DROPPED, or INVENTED).\n"
    "4. Iron Law (No Parenthetical Premise-Patching): Prefer selecting a Tier-0 zero-drift Best-of-N "
    "candidate without rewriting. NEVER stuff dropped premises, conditions, or math relations into "
    "`(...)` parentheses (triggers PAREN_PATCH_REGRESSION). Whenever `fidelity_passed` is False or "
    "`missing_premises` is non-empty, call guided redraft (`redraft_latex_paragraph` / `stylus redraft`) "
    "with `missing_premises` so Comet natively weaves them into prose. Reserve surgical edits strictly "
    "for 1-2 word typo/ref/punctuation fixes with zero new parentheticals, and re-run `stylus audit` "
    "(or `asr audit`) to confirm zero regressions.\n"
    "5. Advisory Hygiene: Review `mentor_lint` (universal readability + optional `.asr-rules.yaml`) and "
    "optional `physanchor_lint` without breaking fidelity."
)


@dataclass
class DriftAlert:
    code: str  # NEGATION_SHIFT | QUANTIFIER_SHIFT | DROPPED_CONDITION | DROPPED_TERM_GLOSS | CERTAINTY_INFLATION | MISSING_TERMS | MISSING_LOCKED_TERM | SIGN_OR_BOUND_SHIFT | DEPRECATED_TERM_RETAINED | MISSING_MATH_QUALIFIER | CONCEPT_SUBSTITUTION | ENTITY_BINDING_SHIFT | PAREN_PATCH_REGRESSION | DENSITY_REGRESSION | INERT_PREV_TOKEN_LEAK
    severity: str  # "high" | "medium"
    detail: str
    original_matches: list[str] = field(default_factory=list)
    candidate_matches: list[str] = field(default_factory=list)


@dataclass
class ClaimCheckItem:
    id: str  # "S1", "S2", ... or "P1", "P2", ...
    source: str  # "original_sentence" | "skeleton_point" | "skeleton_condition" | "skeleton_caveat"
    text: str
    latex_anchors: list[str] = field(default_factory=list)
    related_alerts: list[str] = field(default_factory=list)


@dataclass
class SkeletonCheckReport:
    passed: bool
    detected_variant: str  # "physanchor_ir" | "plain_bullets"
    hard_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    drift_alerts: list[DriftAlert] = field(default_factory=list)
    word_ratio: float = 0.0
    original_word_count: int = 0
    skeleton_word_count: int = 0
    input_vague_phrases: list[dict[str, str]] = field(default_factory=list)
    locked_terms: list[str] = field(default_factory=list)
    weight_summary: dict[str, list[str]] = field(default_factory=dict)
    cut_candidates: list[str] = field(default_factory=list)
    phase15_flags: list[dict[str, str]] = field(default_factory=list)
    density_assessment: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    hard_passed: bool
    hard_errors: list[str]
    drift_alerts: list[DriftAlert]
    entity_summary: dict[str, dict[str, int]]
    mentor_lint: dict[str, Any]
    physanchor_lint: dict[str, Any] | None
    claim_checklist: list[ClaimCheckItem]
    agent_audit_protocol: str
    word_ratio: float
    locked_terms: list[str] = field(default_factory=list)
    missing_locked_terms: list[str] = field(default_factory=list)
    high_alert_count: int = 0
    fidelity_passed: bool = True
    missing_premises: list[str] = field(default_factory=list)
    density_comparison: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.hard_passed

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Entity extraction & normalization (order-independent)
# ---------------------------------------------------------------------------

_TEXT_IN_MATH_RE = re.compile(r"\\(?:text|textrm|textbf|textit|mbox)\{[^{}]*\}")
_DISPLAY_EQ_ENV_RE = re.compile(
    r"^\\begin\{(equation\*?)\}(.*)\\end\{\1\}$",
    re.DOTALL,
)
_ANY_ENV_RE = re.compile(
    r"^\\begin\{([^}]+)\}(.*)\\end\{([^}]+)\}$",
    re.DOTALL,
)
_LABEL_IN_MATH_RE = re.compile(r"\\label\s*\{([^}]+)\}")


def _normalize_math_inner(inner: str) -> str:
    """Normalize whitespace and TeX-equivalent relation macros inside math without altering semantics."""
    # Protect `\text{...}` blocks so internal words don't get collapsed into one token.
    text_blocks: list[str] = []

    def _stash_text(m: re.Match[str]) -> str:
        idx = len(text_blocks)
        cleaned = re.sub(r"\s+", " ", m.group(0).strip())
        text_blocks.append(cleaned)
        return f"__ASRTEXT{idx}__"

    s = _TEXT_IN_MATH_RE.sub(_stash_text, inner)
    s = re.sub(r"\s+", " ", s.strip())

    # Canonicalize equivalent TeX relation commands
    s = re.sub(r"\\leq(?![A-Za-z])", r"\\le", s)
    s = re.sub(r"\\leqslant(?![A-Za-z])", r"\\le", s)
    s = re.sub(r"\\geq(?![A-Za-z])", r"\\ge", s)
    s = re.sub(r"\\geqslant(?![A-Za-z])", r"\\ge", s)
    s = re.sub(r"\\ne(?![A-Za-z])", r"\\neq", s)

    # Remove TeX-insignificant space before a `\command` (`L \times L` == `L\times L`)
    s = re.sub(r"\s+(?=\\[A-Za-z])", "", s)
    # Remove space after `\command` when followed by a non-letter (`\ge 2` == `\ge2`, `\mathrm {i}` == `\mathrm{i}`)
    s = re.sub(r"(\\[A-Za-z]+)\s+(?=[^A-Za-z\s])", r"\1", s)
    # Remove spaces around ASCII math operators and delimiters
    s = re.sub(r"\s*([=+\-<>,;:^_()\[\]{}|/])\s*", r"\1", s)
    # Normalize single-token TeX sub/superscript braces (`\mathbb{Z}_{2}` == `\mathbb{Z}_2`, `E_{0}` == `E_0`)
    s = re.sub(r"([_^])\{([A-Za-z0-9])\}", r"\1\2", s)
    s = re.sub(r"\s+", " ", s).strip()

    for idx, block in enumerate(text_blocks):
        s = s.replace(f"__ASRTEXT{idx}__", block)
    return s


def _extract_math_interior(raw: str) -> str:
    """Return the mathematical interior of an inline or display math span."""
    s = raw.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        return s[2:-2]
    if s.startswith("\\[") and s.endswith("\\]") and len(s) >= 4:
        return s[2:-2]
    if s.startswith("\\(") and s.endswith("\\)") and len(s) >= 4:
        return s[2:-2]
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        return s[1:-1]
    m = _ANY_ENV_RE.match(s)
    if m:
        return m.group(2)
    return s


def _normalize_math(raw: str) -> str:
    """Normalize inline/display math delimiters and TeX-insignificant whitespace."""
    s = raw.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        return f"\\[{_normalize_math_inner(s[2:-2])}\\]"
    if s.startswith("\\[") and s.endswith("\\]") and len(s) >= 4:
        return f"\\[{_normalize_math_inner(s[2:-2])}\\]"
    if s.startswith("\\(") and s.endswith("\\)") and len(s) >= 4:
        return f"${_normalize_math_inner(s[2:-2])}$"
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        return f"${_normalize_math_inner(s[1:-1])}$"

    m_eq = _DISPLAY_EQ_ENV_RE.match(s)
    if m_eq:
        inner_norm = _normalize_math_inner(m_eq.group(2))
        # Unlabeled `equation` / `equation*` normalizes cleanly with `\[...\]` / `$$...$$`,
        # while any `\label{...}` stays inside `inner_norm` so dropping a label always hard-fails.
        return f"\\[{inner_norm}\\]"

    m_env = _ANY_ENV_RE.match(s)
    if m_env and m_env.group(1) == m_env.group(3):
        env_name = m_env.group(1).strip()
        inner_norm = _normalize_math_inner(m_env.group(2))
        return f"\\begin{{{env_name}}}{inner_norm}\\end{{{env_name}}}"

    return _normalize_math_inner(s)


def _extract_brace_arg(raw_macro: str) -> str:
    """Extract the final required `{...}` argument of a LaTeX macro like `\\cite[opt]{a,b}`."""
    n = len(raw_macro)
    if not raw_macro.startswith("\\"):
        return raw_macro.strip()
    j = 1
    while j < n and raw_macro[j].isalpha():
        j += 1
    if j < n and raw_macro[j] == "*":
        j += 1
    pos = j
    # Skip up to 2 optional `[...]` arguments
    for _ in range(2):
        probe = _skip_ws(raw_macro, pos)
        if probe < n and raw_macro[probe] == "[":
            end = _scan_balanced(raw_macro, probe, "[", "]")
            if end is None:
                break
            pos = end
        else:
            break
    probe = _skip_ws(raw_macro, pos)
    if probe < n and raw_macro[probe] == "{":
        end = _scan_balanced(raw_macro, probe, "{", "}")
        if end is not None:
            return raw_macro[probe + 1 : end - 1]
    # Fallback
    lbrace = raw_macro.rfind("{")
    rbrace = raw_macro.rfind("}")
    if lbrace != -1 and rbrace > lbrace:
        return raw_macro[lbrace + 1 : rbrace]
    return raw_macro.strip()


def _extract_cite_optional_arg(raw_cite: str) -> str:
    """Extract and normalize optional `[...]` pinpoint argument(s) of `\\cite[Thm.~1.5]{key}`."""
    n = len(raw_cite)
    if not raw_cite.startswith("\\"):
        return ""
    j = 1
    while j < n and raw_cite[j].isalpha():
        j += 1
    if j < n and raw_cite[j] == "*":
        j += 1
    pos = j
    opts: list[str] = []
    for _ in range(2):
        probe = _skip_ws(raw_cite, pos)
        if probe < n and raw_cite[probe] == "[":
            end = _scan_balanced(raw_cite, probe, "[", "]")
            if end is None:
                break
            inner = raw_cite[probe + 1 : end - 1]
            norm = inner.replace("~", " ").replace("\\,", " ").replace("–", "--")
            norm = re.sub(r"\s+", " ", norm).strip().lower()
            if norm:
                opts.append(norm)
            pos = end
        else:
            break
    return " | ".join(opts)


def _extract_cite_keys(raw_cite: str) -> list[str]:
    arg = _extract_brace_arg(raw_cite)
    return [k.strip() for k in arg.split(",") if k.strip()]


def _extract_ref_keys(raw_ref: str) -> list[str]:
    arg = _extract_brace_arg(raw_ref)
    return [k.strip() for k in arg.split(",") if k.strip()]


def _normalize_label(raw_label: str) -> str:
    return _extract_brace_arg(raw_label).strip()


def _normalize_macro(raw_macro: str) -> str:
    return re.sub(r"\s+", " ", raw_macro.strip())


def _normalize_number(raw_num: str) -> str:
    s = raw_num.strip()
    s = s.replace("\\,", " ").replace("~", " ")
    s = s.replace("\\%", "%")
    s = re.sub(r"(?:\\pm|\+/-|\+-)", "±", s)
    s = s.replace("\\times", "×")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+%", "%", s)
    s = re.sub(r"\s*±\s*", " ± ", s)
    return s


@dataclass
class _ExtractedEntities:
    math: Counter[str]
    citations: set[str]
    refs: set[str]
    labels: Counter[str]
    macros: Counter[str]
    numbers: Counter[str]


def _extract_entities_from_mask(res: MaskResult) -> _ExtractedEntities:
    math: Counter[str] = Counter()
    citations: set[str] = set()
    refs: set[str] = set()
    labels: Counter[str] = Counter()
    macros: Counter[str] = Counter()
    numbers: Counter[str] = Counter()

    for tok, raw in res.mapping.items():
        if tok.startswith(("<MATH_", "<DMATH_")):
            math[_normalize_math(raw)] += 1
        elif tok.startswith("<CITE_"):
            for key in _extract_cite_keys(raw):
                citations.add(key)
        elif tok.startswith("<REF_"):
            for key in _extract_ref_keys(raw):
                refs.add(key)
        elif tok.startswith("<LABEL_"):
            labels[_normalize_label(raw)] += 1
        elif tok.startswith("<MACRO_"):
            macros[_normalize_macro(raw)] += 1
        elif tok.startswith("<NUM_"):
            numbers[_normalize_number(raw)] += 1

    return _ExtractedEntities(
        math=math,
        citations=citations,
        refs=refs,
        labels=labels,
        macros=macros,
        numbers=numbers,
    )


def _extract_entity_bounds_from_raw(
    raw_text: str,
    *,
    mask_numbers: bool = True,
    preserve_comments: bool = False,
) -> tuple[_ExtractedEntities, _ExtractedEntities] | None:
    """For raw LaTeX skeletons with `[POINTS]`, return `(min_entities, max_entities)`."""
    split = split_skeleton_sections(raw_text)
    if split is None:
        return None
    points_text, aux_text = split
    pts_ent = _extract_entities_from_mask(
        mask_text(points_text, mask_numbers=mask_numbers, preserve_comments=preserve_comments)
    )
    aux_ent = _extract_entities_from_mask(
        mask_text(aux_text, mask_numbers=mask_numbers, preserve_comments=preserve_comments)
    )

    def _bound_counters(pts_c: Counter[str], aux_c: Counter[str]) -> tuple[Counter[str], Counter[str]]:
        lo_c: Counter[str] = Counter()
        hi_c: Counter[str] = Counter()
        for key in set(pts_c) | set(aux_c):
            p = pts_c.get(key, 0)
            a = aux_c.get(key, 0)
            if p > 0:
                lo_c[key] = p
                hi_c[key] = p + a
            elif a > 0:
                lo_c[key] = 1
                hi_c[key] = a
        return lo_c, hi_c

    math_lo, math_hi = _bound_counters(pts_ent.math, aux_ent.math)
    lbl_lo, lbl_hi = _bound_counters(pts_ent.labels, aux_ent.labels)
    mac_lo, mac_hi = _bound_counters(pts_ent.macros, aux_ent.macros)
    num_lo, num_hi = _bound_counters(pts_ent.numbers, aux_ent.numbers)
    cites = pts_ent.citations | aux_ent.citations
    refs = pts_ent.refs | aux_ent.refs

    return (
        _ExtractedEntities(
            math=math_lo,
            citations=set(cites),
            refs=set(refs),
            labels=lbl_lo,
            macros=mac_lo,
            numbers=num_lo,
        ),
        _ExtractedEntities(
            math=math_hi,
            citations=set(cites),
            refs=set(refs),
            labels=lbl_hi,
            macros=mac_hi,
            numbers=num_hi,
        ),
    )


def _compare_entities(
    orig: _ExtractedEntities,
    cand: _ExtractedEntities,
    *,
    orig_max: _ExtractedEntities | None = None,
) -> tuple[dict[str, dict[str, int]], list[str]]:
    """Compare normalized entities and return `(entity_summary, hard_errors)`."""
    summary: dict[str, dict[str, int]] = {}
    errors: list[str] = []
    hi_ent = orig_max if orig_max is not None else orig

    def _check_counter(cls_name: str, a_min: Counter[str], a_max: Counter[str], b: Counter[str]) -> None:
        missing, extra = diff_placeholder_bounds(b, a_min, a_max)
        summary[cls_name] = {
            "original_count": sum(a_min.values()),
            "candidate_count": sum(b.values()),
            "missing": len(missing),
            "extra": len(extra),
        }
        if missing:
            errors.append(f"missing_{cls_name}:{', '.join(missing[:5])}")
        if extra:
            errors.append(f"extra_{cls_name}:{', '.join(extra[:5])}")

    def _check_set(cls_name: str, a: set[str], b: set[str]) -> None:
        missing = sorted(a - b)
        extra = sorted(b - a)
        summary[cls_name] = {
            "original_count": len(a),
            "candidate_count": len(b),
            "missing": len(missing),
            "extra": len(extra),
        }
        if missing:
            errors.append(f"missing_{cls_name}:{', '.join(missing[:8])}")
        if extra:
            errors.append(f"extra_{cls_name}:{', '.join(extra[:8])}")

    _check_counter("math", orig.math, hi_ent.math, cand.math)
    # Citations and cross-refs: compare unique target key sets so splitting/merging
    # `\cite{a,b}` or deduplicating repeated `\eqref{eq:1}` passes while any dropped
    # or invented key still hard-fails.
    _check_set("citations", orig.citations, cand.citations)
    _check_set("refs", orig.refs, cand.refs)
    _check_counter("labels", orig.labels, hi_ent.labels, cand.labels)
    _check_counter("macros", orig.macros, hi_ent.macros, cand.macros)
    _check_counter("numbers", orig.numbers, hi_ent.numbers, cand.numbers)

    return summary, errors


def _canonicalize_masked_pair(
    orig_res: MaskResult,
    other_res: MaskResult,
) -> tuple[str, str]:
    """Assign identical canonical placeholder IDs to identical normalized entities across two masked texts.

    Allows `validate_skeleton` to run cleanly even when raw LaTeX entities are reordered
    or `\\cite{a,b}` is split/reordered between original text and skeleton.
    """
    kind_tables: dict[str, dict[str, str]] = {
        "MATH": {},
        "CITE": {},
        "REF": {},
        "LABEL": {},
        "MACRO": {},
        "NUM": {},
        "COMMENT": {},
    }

    def _canon_tok(kind: str, key: str) -> str:
        tbl = kind_tables[kind]
        if key not in tbl:
            tbl[key] = f"<{kind}_{len(tbl) + 1}>"
        return tbl[key]

    def _rewrite(res: MaskResult) -> str:
        def _sub(m: re.Match[str]) -> str:
            tok = m.group(0)
            if tok not in res.mapping:
                return tok
            raw = res.mapping[tok]
            if tok.startswith(("<MATH_", "<DMATH_")):
                return _canon_tok("MATH", _normalize_math(raw))
            if tok.startswith("<CITE_"):
                keys = _extract_cite_keys(raw)
                return " ".join(_canon_tok("CITE", k) for k in keys) if keys else tok
            if tok.startswith("<REF_"):
                keys = _extract_ref_keys(raw)
                return " ".join(_canon_tok("REF", k) for k in keys) if keys else tok
            if tok.startswith("<LABEL_"):
                return _canon_tok("LABEL", _normalize_label(raw))
            if tok.startswith("<MACRO_"):
                return _canon_tok("MACRO", _normalize_macro(raw))
            if tok.startswith("<NUM_"):
                return _canon_tok("NUM", _normalize_number(raw))
            if tok.startswith("<COMMENT_"):
                return _canon_tok("COMMENT", raw.strip())
            return tok

        return PLACEHOLDER_RE.sub(_sub, res.masked)

    return _rewrite(orig_res), _rewrite(other_res)


# ---------------------------------------------------------------------------
# Prose cleaning helpers for drift detection
# ---------------------------------------------------------------------------

_FMT_MACRO_RE = re.compile(
    r"\\(?:emph|textbf|textit|textrm|textsl|textsc|textsf|underline|text)\{([^{}]*)\}"
)
_STRAY_TEX_CMD_RE = re.compile(r"\\[A-Za-z]+\*?")

# General LaTeX diacritic / accent normalization (never touches control words like `\cite`, `\vec`, `\url`)
_TEX_DOTLESS_IJ_ACCENT_RE = re.compile(
    r"\{\\(?:['`^\"~=.]|[uvHcdbrk](?:\s+|(?=[{\\])))\s*(?:\{\\([ij])\}|\\([ij]))\s*\}|"
    r"(?<!\\)\\(?:['`^\"~=.]|[uvHcdbrk](?:\s+|(?=\{)))\s*(?:\{\\([ij])\}|\\([ij])\b)"
)
_TEX_SYMBOL_ACCENT_RE = re.compile(
    r"\{\\['`^\"~=.](?:\{([A-Za-z])\}|\s*([A-Za-z]))\}|"
    r"(?<!\\)\\['`^\"~=.](?:\{([A-Za-z])\}| ?([A-Za-z]))"
)
_TEX_LETTER_ACCENT_RE = re.compile(
    r"\{\\[uvHcdbrk](?:\{([A-Za-z])\}|\s+([A-Za-z]))\}|"
    r"(?<!\\)\\[uvHcdbrk](?:\{([A-Za-z])\}|[ \t]+([A-Za-z]))|"
    r"\{\\t\{([A-Za-z]{2})\}\}|(?<!\\)\\t\{([A-Za-z]{2})\}"
)
_TEX_SPECIAL_LETTER_MAP: dict[str, str] = {
    "l": "l",
    "L": "L",
    "o": "o",
    "O": "O",
    "aa": "a",
    "AA": "A",
    "ae": "ae",
    "AE": "AE",
    "oe": "oe",
    "OE": "OE",
    "ss": "ss",
    "SS": "SS",
    "i": "i",
    "j": "j",
}
_TEX_SPECIAL_LETTER_RE = re.compile(
    r"\{\\(l|L|o|O|aa|AA|ae|AE|oe|OE|ss|SS|i|j)\}|"
    r"(?<!\\)\\(l|L|o|O|aa|AA|ae|AE|oe|OE|ss|SS)(?:\{\}|[ \t]+(?=[A-Za-z])|(?![A-Za-z]))|"
    r"(?<!\\)\\([ij])\{\}"
)
_UNICODE_SPECIAL_LETTERS: dict[str, str] = {
    "ł": "l",
    "Ł": "L",
    "ø": "o",
    "Ø": "O",
    "ß": "ss",
    "ẞ": "SS",
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "đ": "d",
    "Đ": "D",
    "ð": "d",
    "Ð": "D",
}


def _normalize_tex_accents(text: str) -> str:
    """Fold LaTeX accent macros (`moir\\'e`, `R{\\'e}nyi`, `Erd\\H{o}s`, `\\v Cech`, `Jamio\\l kowski`,
    `Gau\\ss`) and Unicode alphabetic diacritics (`moiré`, `Rényi`, `ß`) to plain ASCII letters without
    altering math operators (e.g. `≠`, `≤`, `≥`) or LaTeX control words (`\\cite`, `\\vec`, `\\url`)."""
    if not text:
        return text
    s = text
    if "\\" in s:
        s = _TEX_DOTLESS_IJ_ACCENT_RE.sub(
            lambda m: next((g for g in m.groups() if g), ""), s
        )
        s = _TEX_SYMBOL_ACCENT_RE.sub(
            lambda m: next((g for g in m.groups() if g), ""), s
        )
        s = _TEX_LETTER_ACCENT_RE.sub(
            lambda m: next((g for g in m.groups() if g), ""), s
        )
        s = _TEX_SPECIAL_LETTER_RE.sub(
            lambda m: _TEX_SPECIAL_LETTER_MAP.get(next((g for g in m.groups() if g), ""), ""), s
        )
    if not s.isascii():
        out_chars: list[str] = []
        for ch in s:
            if ch in _UNICODE_SPECIAL_LETTERS:
                out_chars.append(_UNICODE_SPECIAL_LETTERS[ch])
            elif ord(ch) > 127 and ch.isalpha():
                decomp = unicodedata.normalize("NFKD", ch)
                out_chars.append("".join(c for c in decomp if unicodedata.category(c) != "Mn"))
            else:
                out_chars.append(ch)
        s = "".join(out_chars)
    return s


def _clean_prose_for_drift(masked_text: str, *, strip_ir_tags: bool = False) -> str:
    """Return plain prose text with placeholders, IR tags, accents, and LaTeX command names cleaned."""
    s = PLACEHOLDER_RE.sub(" PH ", masked_text)
    if strip_ir_tags:
        s = ROLE_LINE_RE.sub(" ", s)
        s = IR_TAG_RE.sub(" ", s)
    # Normalize TeX accents before unwrapping formatting macros (so `\emph{R{\'e}nyi}` unwraps cleanly)
    s = _normalize_tex_accents(s)
    # Unwrap simple text-formatting macros (handle one level of nesting)
    for _ in range(2):
        s = _FMT_MACRO_RE.sub(r"\1", s)
    s = _STRAY_TEX_CMD_RE.sub(" ", s)
    return s


# ---------------------------------------------------------------------------
# 6 Deterministic Drift Detectors
# ---------------------------------------------------------------------------

# 1) NEGATION_SHIFT
_NOT_ONLY_IDIOM_RE = re.compile(r"\bnot\s+only\b", re.IGNORECASE)
# Weak / contingent negation modality ($\neg \Box P \equiv \Diamond \neg P$), distinct from
# strong / universal negation (`does not`, `no longer`, `cannot`, `never`, `fails to`).
_WEAK_NEG_RE = re.compile(
    r"\b(?:"
    r"needs?\s+not(?:\s+(?:necessarily|always|generally|in\s+general))?"
    r"|(?:do|does|did)\s+not\s+(?:need|have)\s+to"
    r"|(?:is|are|was|were|be|been|being)\s+not\s+(?:required|forced|obliged|guaranteed|bound)\s+to"
    r"|(?:may|might|can|could)\s+fail\s+to"
    r"|(?:may|might)\s+not(?:\s+(?:necessarily|always|generally|in\s+general))?"
    r"|(?:(?:do|does|did|is|are|was|were|will|would|should|must|can|could|has|have|had)\s+)?not"
    r"(?:\s*,?\s*in\s+general\s*,?|\s+(?:necessarily|always|generally|guaranteed\s+to|required\s+to|forced\s+to|obliged\s+to))"
    r"|(?:cannot|can\s+not)\s+(?:necessarily|always|generally|in\s+general)"
    r")\b",
    re.IGNORECASE,
)
# Clause-initial `In general, <subject> does/do/is/are/will not ...` (comma excludes `in general relativity`)
_CLAUSE_INITIAL_IN_GENERAL_NEG_RE = re.compile(
    r"(\bin\s+general\s*,[^.!?;:\n]{0,80}?)\b((?:do|does|did|is|are|was|were|will|would)\s+not)\b",
    re.IGNORECASE,
)
# Clause-final `<aux> not <predicate> in general` (excludes `in general relativity` and stops at clause breaks)
_CLAUSE_FINAL_IN_GENERAL_NEG_RE = re.compile(
    r"\b((?:do|does|did|is|are|was|were|will|would)\s+not|cannot|can\s+not)\b"
    r"([^.!?;:\n,()]{1,80}?)\bin\s+general\b(?!\s+relativity\b)",
    re.IGNORECASE,
)
# Unambiguous mathematical/physics morphological negations equivalent to `not <stem>`
_MORPH_NEG_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "bounded": ("unbounded",),
    "correlated": ("uncorrelated",),
    "coupled": ("uncoupled",),
    "gapped": ("ungapped",),
    "broken": ("unbroken",),
    "twisted": ("untwisted",),
    "charged": ("uncharged",),
    "paired": ("unpaired",),
    "occupied": ("unoccupied",),
    "defined": ("undefined",),
    "known": ("unknown",),
    "reducible": ("irreducible",),
    "dependent": ("independent",),
    "commensurate": ("incommensurate",),
    "equivalent": ("inequivalent",),
    "compatible": ("incompatible",),
    "complete": ("incomplete",),
    "consistent": ("inconsistent",),
    "finite": ("infinite",),
    "invertible": ("uninvertible",),
}
_DOUBLE_NEG_NONZERO_RE = re.compile(
    r"\b(?:(?:does|do|did|will|would|can|could|may|might)\s+(?:not|never)|"
    r"cannot|can\s+not|not|never|fail(?:s|ed|ing)?\s+to)\s+vanish(?:es|ed|ing)?\b",
    re.IGNORECASE,
)
_NONZERO_RE = re.compile(r"\bnon-?(?:zero|vanishing)\b", re.IGNORECASE)
_VANISH_RE = re.compile(r"\bvanish(?:es|ed|ing)?\b", re.IGNORECASE)
_GENERAL_NEG_RE = re.compile(
    r"\b(?:does\s+not|do\s+not|did\s+not|no\s+longer|cannot|can\s+not|not|no(?!\.)|never|"
    r"without|fail(?:s|ed|ing)?\s+to|absence\s+of|lack(?:s|ed|ing)?|free\s+of|devoid\s+of|"
    r"neither|nor)\b",
    re.IGNORECASE,
)
_CONTRAST_NEG_RE = re.compile(r"\b(?:unlike|rather\s+than)\b", re.IGNORECASE)

# Standard APS closed-up physics `non*` forms normalized to canonical `non-*` form
_APS_CLOSED_NON_STEMS: tuple[str, ...] = (
    "trivial",
    "local",
    "abelian",
    "hermitian",
    "unitary",
    "invertible",
    "interacting",
    "equilibrium",
    "perturbative",
    "degenerate",
    "linear",
    "magnetic",
    "chiral",
    "universal",
    "analytic",
    "compact",
    "reciprocal",
    "thermal",
    "monotonic",
    "negative",
    "positive",
    "adiabatic",
    "uniform",
    "stoquastic",
    "orientable",
    "commuting",
    "commutative",
    "relativistic",
    "exponential",
    "orthogonal",
    "conservative",
    "dissipative",
    "integrable",
    "ergodic",
    "extensive",
    "convex",
    "holonomic",
    "singular",
    "collinear",
    "coplanar",
    "centrosymmetric",
    "fermi",
    "standard",
    "classical",
    "gaussian",
    "markovian",
    "periodic",
    "overlapping",
    "crossing",
    "minimal",
    "renormalizable",
    "stationary",
    "resonant",
    "topological",
    "symmetric",
    "conserved",
)
_NON_SPELL_NORM: dict[str, str] = {f"non{stem}": f"non-{stem}" for stem in _APS_CLOSED_NON_STEMS}
_NON_PREFIX_RE = re.compile(
    r"\b(?:non-[A-Za-z]+(?:-[A-Za-z]+)*|"
    + "|".join(sorted(_NON_SPELL_NORM.keys()))
    + r")\b",
    re.IGNORECASE,
)


def _strip_not_only_idiom(prose: str) -> str:
    """Neutralize additive `'not only'` idiom so de-AI-ifying `'not only ... but also'` does not trip negation/only alerts."""
    return _NOT_ONLY_IDIOM_RE.sub(" ", prose)


_NOT_FOLLOWING_STEM_RE = re.compile(r"(?:[ \t]+|[ \t]*\n[ \t]*)([A-Za-z]{3,}(?:-[A-Za-z]+)*)\b")
_NEG_BRIDGE_ADV = r"(?:yet|still|even|already|well|fully|truly|ever|[A-Za-z]{3,}ly)"
_NEG_BRIDGE_FRAG = (
    rf"(?:{_NEG_BRIDGE_ADV}\s+)?"
    r"(?:(?:be|been|being|get|gotten|remain|stay|become)\s+)?"
    rf"(?:{_NEG_BRIDGE_ADV}(?:\s+and\s+{_NEG_BRIDGE_ADV})?\s+){{0,2}}"
)
_NEG_PRED_BRIDGE_RE = re.compile(
    rf"(?:[ \t]+|[ \t]*\n[ \t]*){_NEG_BRIDGE_FRAG}([A-Za-z]{{3,}}(?:-[A-Za-z]+)*)\b",
    re.IGNORECASE,
)
_NEG_PRED_TRIGGER_TOKS: frozenset[str] = frozenset(
    {"not", "do not", "does not", "did not", "cannot", "can not", "never", "no longer", "neither", "nor"}
)
# Non-negating `un-` words (Latin `uni-`, prepositions, reversative actions, contrastives) that
# must NEVER participate in dynamic `un<stem> <-> not <stem>` reconciliation.
_NON_NEG_UN_WORDS: frozenset[str] = frozenset(
    {
        "unable",  # handled as impossibility predicate in `_OBSTRUCTION_PREDICATE_RE`
        "unary",
        "unbraid",
        "unbraided",
        "unbraiding",
        "uncover",
        "uncovered",
        "uncovering",
        "under",
        "underestimate",
        "underestimated",
        "underestimates",
        "underestimating",
        "undergo",
        "undergoes",
        "undergoing",
        "undergone",
        "underlain",
        "underlay",
        "underlie",
        "underlies",
        "underlying",
        "underneath",
        "underpin",
        "underpinned",
        "underpinning",
        "underpins",
        "underscore",
        "underscored",
        "underscores",
        "underscoring",
        "understand",
        "understanding",
        "understands",
        "understood",
        "undertake",
        "undertaken",
        "undertakes",
        "undertaking",
        "undo",
        "undone",
        "unearth",
        "unearthed",
        "unearthing",
        "unfold",
        "unfolded",
        "unfolding",
        "uniaxial",
        "unidirectional",
        "unification",
        "unified",
        "unifies",
        "unify",
        "unifying",
        "uniform",
        "uniformity",
        "uniformly",
        "unimodal",
        "union",
        "unions",
        "unique",
        "uniquely",
        "uniqueness",
        "unit",
        "unital",
        "unitary",
        "unite",
        "united",
        "unites",
        "uniting",
        "units",
        "unity",
        "univalent",
        "universal",
        "universality",
        "universally",
        "universe",
        "unleash",
        "unleashed",
        "unleashing",
        "unless",
        "unlike",
        "unlikely",
        "unlock",
        "unlocked",
        "unlocking",
        "unmask",
        "unmasked",
        "unmasking",
        "unpack",
        "unpacked",
        "unpacking",
        "unplug",
        "unplugged",
        "unravel",
        "unraveled",
        "unraveling",
        "unrest",
        "unroll",
        "unrolled",
        "unrolling",
        "unseat",
        "unseated",
        "unsettle",
        "unsettled",
        "untangle",
        "untangled",
        "untie",
        "untied",
        "until",
        "unveil",
        "unveiled",
        "unwind",
        "unwinding",
        "unwound",
        "unwrap",
        "unwrapped",
        "unwrapping",
    }
)
_IRREGULAR_PARTICIPLE_BASES: dict[str, tuple[str, ...]] = {
    "broken": ("break", "breaks", "broke"),
    "seen": ("see", "sees", "saw"),
    "known": ("know", "knows", "knew"),
    "written": ("write", "writes", "wrote"),
    "driven": ("drive", "drives", "drove"),
    "frozen": ("freeze", "freezes", "froze"),
    "chosen": ("choose", "chooses", "chose"),
    "bound": ("bind", "binds"),
    "found": ("find", "finds"),
    "held": ("hold", "holds"),
    "split": ("splits",),
    "shown": ("show", "shows", "showed"),
    "grown": ("grow", "grows", "grew"),
    "drawn": ("draw", "draws", "drew"),
    "woven": ("weave", "weaves", "wove"),
    "taken": ("take", "takes", "took"),
    "given": ("give", "gives", "gave"),
    "shaken": ("shake", "shakes", "shook"),
    "proven": ("prove", "proves", "proved"),
}
# Unnegated obstruction / impossibility predicates semantically equivalent to strong prohibition (`cannot`, `not allowed`)
_OBSTRUCTION_PREDICATE_RE = re.compile(
    r"\b(?:"
    r"preclud(?:e|es|ed|ing)"
    r"|forbid(?:s|ding|den)?|forbade"
    r"|prevent(?:s|ed|ing)?"
    r"|prohibit(?:s|ed|ing)?"
    r"|rul(?:e|es|ed|ing)\s+(?:out\b|(?:(?:the|a|an|this|that|these|those|such|any|it|them|all)\s+)?[A-Za-z0-9-]+(?:\s+[A-Za-z0-9-]+){0,3}\s+out\b)"
    r"|exclud(?:e|es|ed)(?!-)"
    r"|(?:is|are|was|were|be|been|being)\s+(?:(?:not|never|yet|still|also|[A-Za-z]{2,}ly)\s+){0,3}barred"
    r"|(?:do|does|did|will|would|can|could|may|might|must|shall|should|need|to|never|also|strictly|completely|effectively)\s+(?:(?:not|never|[A-Za-z]{2,}ly)\s+){0,2}bars?"
    r"|bar(?:s|red|ring)?\s+(?:the\s+|a\s+|an\s+|any\s+)?[A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z0-9-]+){0,4}\s+from"
    r"|impossib(?:le|ility)"
    r"|unable"
    r")\b",
    re.IGNORECASE,
)
# Left-side clause-local epistemic/scope hedges governing a general negation (`likely lack` -> `may not generally`)
# Negative lookbehind prevents adjectival `the/a/most likely <noun> does not ...` from acting as a hedge.
_EPISTEMIC_HEDGE_LEFT_ALL_RE = re.compile(
    r"(?<!\bthe\s)(?<!\ba\s)(?<!\ban\s)(?<!\bthis\s)(?<!\bthat\s)(?<!\bthese\s)(?<!\bthose\s)"
    r"(?<!\bmost\s)(?<!\bmore\s)(?<!\bless\s)(?<!\bvery\s)(?<!\bits\s)(?<!\btheir\s)(?<!\bour\s)\blikely\b|"
    r"\b(?:"
    r"probably|presumably|possibly|potentially|arguably|plausibly|seemingly|apparently|"
    r"may|might|could(?!\s+not\b)|generally|typically|usually|in\s+general(?!\s+relativity\b)"
    r")\b",
    re.IGNORECASE,
)
# Tighter left-side modal-only hedge set for reverse (`weak_neg` -> hedged `general`) so
# `need not -> likely/typically/usually does not` stays strictly blocked
_EPISTEMIC_HEDGE_LEFT_MODAL_RE = re.compile(
    r"\b(?:may|might|could(?!\s+not\b))\b",
    re.IGNORECASE,
)
# Right-side clause-local universal-scope adverbs (`does not hold in general`, `does not hold necessarily`)
_NEG_RIGHT_SCOPE_RE = re.compile(
    r"\b(?:in\s+general(?!\s+relativity\b)|necessarily|always|generally)\b",
    re.IGNORECASE,
)
_UNLIKELY_RE = re.compile(r"\bunlikely\b", re.IGNORECASE)
_NEG_CLAUSE_BREAK_RE = re.compile(
    r"[.!?;:\n,()]|"
    r"\b(?:and|but|while|whereas|that|which|who|whom|whose|where|when|whenever|"
    r"if|unless|until|because|since|although|though|before|after|whether|so\s+that)\b",
    re.IGNORECASE,
)
_NEITHER_PRECEDING_COPULA_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|remain(?:s|ed)?|becom(?:e|es|ing)|became|seem(?:s|ed)?|appear(?:s|ed)?)"
    r"(?:\s+[A-Za-z]{2,}ly)?\s*$",
    re.IGNORECASE,
)
_NEITHER_INNER_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|has|have|had|do|does|did|can|could|may|might|must|will|would|shall|should|"
    r"remain(?:s|ed)?|stay(?:s|ed)?|becom(?:e|es)|became|get(?:s)?|got)\b",
    re.IGNORECASE,
)


def _extract_negation_profile(
    prose: str,
) -> tuple[dict[str, int], Counter[str], Counter[str], Counter[str], list[str], str]:
    """Extract negation sub-group counts, `non-<X>` terms, `not <stem>` stems, general negated
    predicate stems, surface tokens, and cleaned text."""
    surface: list[str] = []
    counts = {"general": 0, "weak_neg": 0, "vanish": 0, "nonzero": 0, "contrast": 0}
    prefixes: Counter[str] = Counter()
    not_stems: Counter[str] = Counter()
    neg_pred_stems: Counter[str] = Counter()

    work = _strip_not_only_idiom(prose)

    # Consume weak / contingent negation modality FIRST (`need not`, `does not necessarily`,
    # `may fail to`, `may not`, `not always`, `not generally`, `not in general`) so it stays distinct
    # from strong negation (`does not`, `no longer`, `cannot`, `never`) and `does not vanish`.
    def _consume_weak_neg(m: re.Match[str]) -> str:
        counts["weak_neg"] += 1
        surface.append(re.sub(r"\s+", " ", m.group(0).strip().lower()))
        return " "

    work = _WEAK_NEG_RE.sub(_consume_weak_neg, work)

    # Also treat clause-initial `In general, <subject> does/do/is/are not ...` as weak negation
    def _consume_in_general_neg(m: re.Match[str]) -> str:
        counts["weak_neg"] += 1
        neg_part = re.sub(r"\s+", " ", m.group(2).strip().lower())
        surface.append(f"in general ... {neg_part}")
        return m.group(1) + " "

    work = _CLAUSE_INITIAL_IN_GENERAL_NEG_RE.sub(_consume_in_general_neg, work)

    # Also treat same-clause `does/do/is/are/cannot ... in general` as weak negation (`\neg\forall`)
    def _consume_final_in_general_neg(m: re.Match[str]) -> str:
        # Guard against crossing a subordinating clause boundary between `not` and `in general`
        if _NEG_CLAUSE_BREAK_RE.search(m.group(2)):
            return m.group(0)
        counts["weak_neg"] += 1
        neg_part = re.sub(r"\s+", " ", m.group(1).strip().lower())
        surface.append(f"{neg_part} ... in general")
        return " " + m.group(2) + " "

    work = _CLAUSE_FINAL_IN_GENERAL_NEG_RE.sub(_consume_final_in_general_neg, work)

    # Handle `does not vanish` / `never vanishes` -> equivalent to `nonzero`
    def _consume_double_neg(m: re.Match[str]) -> str:
        counts["nonzero"] += 1
        surface.append(re.sub(r"\s+", " ", m.group(0).strip().lower()))
        return " "

    work = _DOUBLE_NEG_NONZERO_RE.sub(_consume_double_neg, work)

    # Consume `nonzero` / `non-zero` / `nonvanishing` / `non-vanishing` before `non-<X>`
    def _consume_nonzero(m: re.Match[str]) -> str:
        counts["nonzero"] += 1
        surface.append(m.group(0).lower())
        return " "

    work = _NONZERO_RE.sub(_consume_nonzero, work)

    for m in _NON_PREFIX_RE.finditer(work):
        tok = m.group(0).lower()
        norm = _NON_SPELL_NORM.get(tok, tok)
        prefixes[norm] += 1
        surface.append(tok)

    for m in _VANISH_RE.finditer(work):
        counts["vanish"] += 1
        surface.append(m.group(0).lower())

    for m in _GENERAL_NEG_RE.finditer(work):
        tok = re.sub(r"\s+", " ", m.group(0).strip().lower())
        counts["general"] += 1
        surface.append(tok)
        if tok == "not":
            m_stem = _NOT_FOLLOWING_STEM_RE.match(work, m.end())
            if m_stem:
                stem = m_stem.group(1).lower()
                if not stem.startswith("non-") and stem not in _NON_SPELL_NORM:
                    not_stems[stem] += 1
        if tok in _NEG_PRED_TRIGGER_TOKS:
            m_pred = _NEG_PRED_BRIDGE_RE.match(work, m.end())
            if m_pred:
                p_stem = m_pred.group(1).lower()
                if not p_stem.startswith("non-") and p_stem not in _NON_SPELL_NORM:
                    neg_pred_stems[p_stem] += 1

    for m in _CONTRAST_NEG_RE.finditer(work):
        counts["contrast"] += 1
        surface.append(m.group(0).lower())

    return counts, prefixes, not_stems, neg_pred_stems, surface, work


def _stem_inflection_forms(stem: str) -> set[str]:
    """Return general English verbal/participial surface forms corresponding to `stem`."""
    forms: set[str] = {stem}
    # Normalize British/American -ise/-ize variants
    if re.search(r"is(?:ed|ing|es|e|able)$", stem):
        forms.add(re.sub(r"is(ed|ing|es|e|able)$", r"iz\1", stem))
    elif re.search(r"iz(?:ed|ing|es|e|able)$", stem):
        forms.add(re.sub(r"iz(ed|ing|es|e|able)$", r"is\1", stem))
    for base_stem in list(forms):
        irreg = _IRREGULAR_PARTICIPLE_BASES.get(base_stem)
        if irreg:
            forms.update(irreg)
        if base_stem.endswith("ied") and len(base_stem) >= 6:
            base_y = base_stem[:-3] + "y"
            forms.update({base_y, base_stem[:-3] + "ies"})
        elif base_stem.endswith("ed") and len(base_stem) >= 5:
            forms.update({base_stem[:-1], base_stem[:-1] + "s", base_stem[:-2], base_stem[:-2] + "s"})
            if len(base_stem) >= 6 and base_stem[-3] == base_stem[-4] and base_stem[-3].isalpha():
                forms.update({base_stem[:-3], base_stem[:-3] + "s"})
        elif base_stem.endswith("ing") and len(base_stem) >= 6:
            base = base_stem[:-3]
            forms.update({base, base + "s", base + "e", base + "es", base + "ed"})
    return {f for f in forms if len(f) >= 3}


def _reconcile_dynamic_un_negations(
    un_side_prose: str,
    neg_side_prose: str,
    neg_side_work: str,
    neg_side_pred_stems: Counter[str],
    neg_side_cnt: dict[str, int],
    un_side_cnt: dict[str, int],
) -> None:
    """Reconcile surplus unnegated morphological `un<stem>` / `un-<stem>` words against explicit
    negations of `<stem>` (`not <stem>`, `do/does not <stem>`, `cannot be <stem>`, elliptical
    `not <stem>, nor <aux> ...`, and subject-coordinated `neither X nor Y <aux> <stem>`)."""
    if neg_side_cnt["general"] <= un_side_cnt["general"]:
        return

    def _collect_un_words(prose: str) -> tuple[Counter[str], Counter[str]]:
        tot_cnt: Counter[str] = Counter()
        unneg_cnt: Counter[str] = Counter()
        for m in re.finditer(r"\bun-?([a-z]{4,})\b", prose, re.IGNORECASE):
            stem = m.group(1).lower()
            w = f"un{stem}"
            if w in _NON_NEG_UN_WORDS:
                continue
            tot_cnt[w] += 1
            if not is_negated_in_clause(prose, m.start()):
                unneg_cnt[w] += 1
        return tot_cnt, unneg_cnt

    un_tot, un_unneg = _collect_un_words(un_side_prose)
    if not un_unneg:
        return
    other_un_tot, _ = _collect_un_words(neg_side_prose)
    neg_sents = [s for s in re.split(r"[.!?;\n]+", neg_side_work) if s.strip()]

    for un_word in sorted(un_unneg.keys()):
        if neg_side_cnt["general"] <= un_side_cnt["general"]:
            break
        surplus = max(0, min(un_unneg[un_word], un_tot[un_word] - other_un_tot.get(un_word, 0)))
        if surplus <= 0:
            continue
        stem = un_word[2:]
        forms = _stem_inflection_forms(stem)
        avail_neg = sum(neg_side_pred_stems.get(f, 0) for f in forms)

        stem_alt = "|".join(re.escape(f) for f in sorted(forms))
        direct_pat = re.compile(
            rf"\b(?:not|do\s+not|does\s+not|did\s+not|cannot|can\s+not|never|no\s+longer)\s+{_NEG_BRIDGE_FRAG}(?:{stem_alt})\b",
            re.IGNORECASE,
        )
        neither_nor_pat = re.compile(
            rf"\bneither\b([^.!?;:\n]{{1,100}})\bnor\b([^.!?;:\n]{{1,80}})\b(?:{stem_alt})\b",
            re.IGNORECASE,
        )

        for sent in neg_sents:
            # Elliptical `... are not [adv] renormalized, nor/and neither is the spin sector` shares `<stem>`
            m_dir = direct_pat.search(sent)
            if m_dir is not None and not re.search(
                r"\bneither\b[^.!?;:\n]{1,100}\bnor\b", sent, re.IGNORECASE
            ):
                tail = sent[m_dir.end() :]
                avail_neg += len(
                    re.findall(
                        r"\b(?:nor|and\s+neither)\s+(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would)\b",
                        tail,
                        re.IGNORECASE,
                    )
                )
            # Subject-coordinated `Neither X nor Y is [adv] <stem>` carries 2 general negations on `<stem>`,
            # EXCLUDING predicate coordination (`X is neither A nor <stem>`, `Neither X is A nor is Y <stem>`).
            for m_nn in neither_nor_pat.finditer(sent):
                prefix_before_neither = sent[: m_nn.start()]
                between_neither_nor = m_nn.group(1)
                between_nor_stem = m_nn.group(2)
                if _NEITHER_PRECEDING_COPULA_RE.search(prefix_before_neither):
                    continue
                if _NEITHER_INNER_VERB_RE.search(between_neither_nor):
                    continue
                # Require a verb/copula between `nor <NP2>` and `<stem>`, and skip if `nor` directly bridged `<stem>`
                if not _NEITHER_INNER_VERB_RE.search(between_nor_stem):
                    continue
                if _NEG_PRED_BRIDGE_RE.fullmatch(between_nor_stem + stem):
                    continue
                avail_neg += 2

        paired = min(surplus, avail_neg, neg_side_cnt["general"] - un_side_cnt["general"])
        if paired > 0:
            neg_side_cnt["general"] -= paired


def _count_unnegated_and_total(prose: str, pattern: re.Pattern[str]) -> tuple[int, int]:
    """Return `(total_matches, unnegated_matches)` of `pattern` in `prose`."""
    total = 0
    unneg = 0
    for m in pattern.finditer(prose):
        total += 1
        if not is_negated_in_clause(prose, m.start()) and not re.search(
            r"\b(?:not|never|no)\b", m.group(0), re.IGNORECASE
        ):
            unneg += 1
    return total, unneg


def _count_hedged_general_negations(
    work: str,
    left_hedge_re: re.Pattern[str],
    right_scope_re: re.Pattern[str] = _NEG_RIGHT_SCOPE_RE,
) -> int:
    """Count `_GENERAL_NEG_RE` hits in `work` governed by a same-clause left epistemic/modal hedge
    or a same-clause right universal-scope adverb (`in general`, `necessarily`, `always`, `generally`)."""
    hedged = 0
    for m in _GENERAL_NEG_RE.finditer(work):
        # Find local simple-clause boundaries around `m` (stops at punctuation, coordinators, & subordinators)
        left_start = max(0, m.start() - 80)
        left_slice = work[left_start : m.start()]
        last_brk = None
        for brk in _NEG_CLAUSE_BREAK_RE.finditer(left_slice):
            last_brk = brk
        if last_brk is not None:
            left_slice = left_slice[last_brk.end() :]

        right_end = min(len(work), m.end() + 60)
        right_slice = work[m.end() : right_end]
        first_brk = _NEG_CLAUSE_BREAK_RE.search(right_slice)
        if first_brk is not None:
            right_slice = right_slice[: first_brk.start()]

        if left_hedge_re.search(left_slice) or right_scope_re.search(right_slice):
            hedged += 1
    return hedged


def _split_skeleton_points_and_conditions_prose(
    raw_text: str | None,
    *,
    mask_numbers: bool = True,
) -> tuple[str, str] | None:
    """If `raw_text` is a Skeleton IR with both `[POINTS]` and `[CONDITIONS]`/`[CAVEATS]`,
    return `(points_prose, conditions_prose)` for overlap-aware count deduplication."""
    if not raw_text:
        return None
    norm = _normalize_newlines(raw_text)
    if "[points]" not in norm.lower() or (
        "[conditions]" not in norm.lower() and "[caveats]" not in norm.lower()
    ):
        return None
    points_lines: list[str] = []
    cond_lines: list[str] = []
    cur_sec: str | None = None
    for ln in norm.splitlines():
        hm = re.match(
            r"^\s*\[(ROLE|TRANSITION|POINTS|CONDITIONS|CAVEATS|LOCKED_TERMS)\](.*)$",
            ln,
            re.IGNORECASE,
        )
        if hm:
            cur_sec = hm.group(1).upper()
            rest = hm.group(2).strip()
            if rest:
                if cur_sec in ("CONDITIONS", "CAVEATS"):
                    cond_lines.append(rest)
                elif cur_sec in ("POINTS", "TRANSITION"):
                    points_lines.append(rest)
            continue
        if cur_sec in ("CONDITIONS", "CAVEATS"):
            cond_lines.append(ln)
        elif cur_sec in ("POINTS", "TRANSITION"):
            points_lines.append(ln)
    if not points_lines or not cond_lines:
        return None
    p_mask = mask_text("\n".join(points_lines), mask_numbers=mask_numbers, preserve_comments=False)
    c_mask = mask_text("\n".join(cond_lines), mask_numbers=mask_numbers, preserve_comments=False)
    return (
        _clean_prose_for_drift(p_mask.masked, strip_ir_tags=True),
        _clean_prose_for_drift(c_mask.masked, strip_ir_tags=True),
    )


def _check_negation_shift(
    orig_prose: str,
    cand_prose: str,
    *,
    orig_skel_parts: tuple[str, str] | None = None,
    cand_skel_parts: tuple[str, str] | None = None,
) -> DriftAlert | None:
    o_cnt, o_pref, o_not_stems, o_neg_pred, o_surf, o_work = _extract_negation_profile(orig_prose)
    c_cnt, c_pref, c_not_stems, c_neg_pred, c_surf, c_work = _extract_negation_profile(cand_prose)

    # 1. Detect dynamic closed-up `non<stem>` forms not in `_NON_SPELL_NORM` (e.g. `nonstabilizer`)
    def _collect_dynamic_closed_non(
        target_work: str,
        target_pref: Counter[str],
        other_pref: Counter[str],
        other_not_stems: Counter[str],
    ) -> None:
        candidate_stems: set[str] = set()
        for p in other_pref:
            if p.startswith("non-"):
                stem = p[4:]
                if len(stem) >= 3 and f"non{stem}" not in _NON_SPELL_NORM:
                    candidate_stems.add(stem)
        for stem in other_not_stems:
            if len(stem) >= 3 and "-" not in stem and f"non{stem}" not in _NON_SPELL_NORM:
                candidate_stems.add(stem)
        for stem in candidate_stems:
            hits = re.findall(rf"\bnon{re.escape(stem)}\b", target_work, re.IGNORECASE)
            if hits:
                target_pref[f"non-{stem}"] += len(hits)

    _collect_dynamic_closed_non(c_work, c_pref, o_pref, o_not_stems)
    _collect_dynamic_closed_non(o_work, o_pref, c_pref, c_not_stems)

    # 2. Reconcile equivalent single-negation pairs: `non-<stem>` / `non<stem>` <-> `not <stem>`
    for stem, n_cnt in c_not_stems.items():
        pref = f"non-{stem}"
        surplus = max(0, o_pref.get(pref, 0) - c_pref.get(pref, 0))
        paired = min(n_cnt, surplus)
        if paired > 0:
            c_cnt["general"] -= paired
            c_pref[pref] += paired

    for stem, n_cnt in o_not_stems.items():
        pref = f"non-{stem}"
        surplus = max(0, c_pref.get(pref, 0) - o_pref.get(pref, 0))
        paired = min(n_cnt, surplus)
        if paired > 0:
            o_cnt["general"] -= paired
            o_pref[pref] += paired

    # 3. Reconcile irregular morphological negations (`not finite` <-> `infinite`, `not reducible` <-> `irreducible`, etc.)
    for stem, n_cnt in o_not_stems.items():
        alts = tuple(a for a in _MORPH_NEG_EQUIVALENTS.get(stem, ()) if a != f"un{stem}")
        if not alts or o_cnt["general"] <= c_cnt["general"]:
            continue
        alt_pat = re.compile(r"\b(?:" + "|".join(re.escape(a) for a in alts) + r")\b", re.IGNORECASE)
        surplus = max(0, len(alt_pat.findall(c_work)) - len(alt_pat.findall(o_work)))
        paired = min(n_cnt, surplus, o_cnt["general"] - c_cnt["general"])
        if paired > 0:
            o_cnt["general"] -= paired

    for stem, n_cnt in c_not_stems.items():
        alts = tuple(a for a in _MORPH_NEG_EQUIVALENTS.get(stem, ()) if a != f"un{stem}")
        if not alts or c_cnt["general"] <= o_cnt["general"]:
            continue
        alt_pat = re.compile(r"\b(?:" + "|".join(re.escape(a) for a in alts) + r")\b", re.IGNORECASE)
        surplus = max(0, len(alt_pat.findall(o_work)) - len(alt_pat.findall(c_work)))
        paired = min(n_cnt, surplus, c_cnt["general"] - o_cnt["general"])
        if paired > 0:
            c_cnt["general"] -= paired

    # 3b. Dynamic morphological `un<stem> <-> not <stem>` reconciliation (both directions,
    # safe against non-negating `un-` words, negated `un<stem>`, and supporting elliptical `nor` / `neither...nor`)
    _reconcile_dynamic_un_negations(orig_prose, cand_prose, c_work, c_neg_pred, c_cnt, o_cnt)
    _reconcile_dynamic_un_negations(cand_prose, orig_prose, o_work, o_neg_pred, o_cnt, c_cnt)

    # 3c. Reconcile unnegated obstruction/impossibility verbs (`precludes/forbids/prevents/prohibits/rules out/excludes/bars/unable`)
    # against explicit strong negation (`cannot`, `not`, etc.); total-count surplus guard keeps
    # `does not forbid -> forbids` polarity inversions strictly blocked.
    if o_cnt["general"] != c_cnt["general"]:
        o_obstr_tot, o_obstr_unneg = _count_unnegated_and_total(orig_prose, _OBSTRUCTION_PREDICATE_RE)
        c_obstr_tot, c_obstr_unneg = _count_unnegated_and_total(cand_prose, _OBSTRUCTION_PREDICATE_RE)
        if c_cnt["general"] > o_cnt["general"]:
            surplus = max(0, min(o_obstr_unneg, o_obstr_tot - c_obstr_tot))
            paired = min(surplus, c_cnt["general"] - o_cnt["general"])
            if paired > 0:
                c_cnt["general"] -= paired
        elif o_cnt["general"] > c_cnt["general"]:
            surplus = max(0, min(c_obstr_unneg, c_obstr_tot - o_obstr_tot))
            paired = min(surplus, o_cnt["general"] - c_cnt["general"])
            if paired > 0:
                o_cnt["general"] -= paired

    # 3d. Reconcile epistemic-hedged general negation (`likely lack`, `may lack`, `probably does not`,
    # `generally lack`, `does not ... in general`, `unlikely`) <-> `weak_neg` (`may not`, `may not generally`,
    # `does not generally`), while keeping true `\neg\forall -> \forall\neg` collapses (`need not -> does not/no longer`,
    # `need not -> likely/typically does not`, `need not -> unlikely`) and unhedged `does not -> may not` strictly blocked.
    if c_cnt["weak_neg"] > o_cnt["weak_neg"] and o_cnt["general"] > c_cnt["general"]:
        o_hedged = _count_hedged_general_negations(o_work, _EPISTEMIC_HEDGE_LEFT_ALL_RE)
        c_hedged = _count_hedged_general_negations(c_work, _EPISTEMIC_HEDGE_LEFT_ALL_RE)
        surplus = max(0, o_hedged - c_hedged)
        paired = min(surplus, c_cnt["weak_neg"] - o_cnt["weak_neg"], o_cnt["general"] - c_cnt["general"])
        if paired > 0:
            o_cnt["general"] -= paired
            o_cnt["weak_neg"] += paired
    elif o_cnt["weak_neg"] > c_cnt["weak_neg"] and c_cnt["general"] > o_cnt["general"]:
        o_hedged = _count_hedged_general_negations(o_work, _EPISTEMIC_HEDGE_LEFT_MODAL_RE)
        c_hedged = _count_hedged_general_negations(c_work, _EPISTEMIC_HEDGE_LEFT_MODAL_RE)
        surplus = max(0, c_hedged - o_hedged)
        paired = min(surplus, o_cnt["weak_neg"] - c_cnt["weak_neg"], c_cnt["general"] - o_cnt["general"])
        if paired > 0:
            c_cnt["general"] -= paired
            c_cnt["weak_neg"] += paired

    # Forward-only `unlikely` -> `weak_neg` (`is unlikely to exhibit` -> `may not exhibit`);
    # reverse (`need not` -> `is unlikely to`) stays blocked as a certainty/likelihood escalation.
    if c_cnt["weak_neg"] > o_cnt["weak_neg"]:
        o_unl_tot, o_unl_unneg = _count_unnegated_and_total(orig_prose, _UNLIKELY_RE)
        c_unl_tot, _ = _count_unnegated_and_total(cand_prose, _UNLIKELY_RE)
        surplus = max(0, min(o_unl_unneg, o_unl_tot - c_unl_tot))
        paired = min(surplus, c_cnt["weak_neg"] - o_cnt["weak_neg"])
        if paired > 0:
            c_cnt["weak_neg"] -= paired

    # 4. Deduplicate `nonzero` counts echoed across both `[POINTS]` and `[CONDITIONS]`/`[CAVEATS]`
    # in Skeleton IR so natural prose merging (`2 -> 1` or `1 -> 2`) does not false-positive
    # while true drops (`>=1 -> 0`) remain hard-blocked.
    if orig_skel_parts is not None and o_cnt["nonzero"] > c_cnt["nonzero"] > 0:
        p_cnt, _, _, _, _, _ = _extract_negation_profile(orig_skel_parts[0])
        cd_cnt, _, _, _, _, _ = _extract_negation_profile(orig_skel_parts[1])
        if p_cnt["nonzero"] >= 1 and cd_cnt["nonzero"] >= 1 and p_cnt["nonzero"] <= c_cnt["nonzero"] <= o_cnt["nonzero"]:
            o_cnt["nonzero"] = c_cnt["nonzero"]
    if cand_skel_parts is not None and c_cnt["nonzero"] > o_cnt["nonzero"] > 0:
        p_cnt, _, _, _, _, _ = _extract_negation_profile(cand_skel_parts[0])
        cd_cnt, _, _, _, _, _ = _extract_negation_profile(cand_skel_parts[1])
        if p_cnt["nonzero"] >= 1 and cd_cnt["nonzero"] >= 1 and p_cnt["nonzero"] <= o_cnt["nonzero"] <= c_cnt["nonzero"]:
            c_cnt["nonzero"] = o_cnt["nonzero"]

    diffs: list[str] = []
    for k in ("general", "weak_neg", "vanish", "nonzero", "contrast"):
        if o_cnt[k] != c_cnt[k]:
            diffs.append(f"{k}:{o_cnt[k]}->{c_cnt[k]}")

    o_pref_set = set(o_pref.keys())
    c_pref_set = set(c_pref.keys())

    dropped_pref = sorted(o_pref_set - c_pref_set)
    added_pref = sorted(c_pref_set - o_pref_set)
    if dropped_pref:
        diffs.append(f"dropped_prefix:{','.join(dropped_pref)}")
    if added_pref:
        diffs.append(f"added_prefix:{','.join(added_pref)}")

    if not diffs:
        return None

    return DriftAlert(
        code="NEGATION_SHIFT",
        severity="high",
        detail=f"Negation or polarity markers changed between original and candidate ({'; '.join(diffs)}).",
        original_matches=sorted(set(o_surf)),
        candidate_matches=sorted(set(c_surf)),
    )


# 2) QUANTIFIER_SHIFT
_NEG_ANY_NPI_RE = re.compile(
    r"\b(?:not|no|never|without|cannot|can\s+not|hardly|scarcely|neither|nor|"
    r"absence\s+of|lack(?:s|ed|ing)?|free\s+of|independent\s+of|devoid\s+of)"
    r"(?:\s+\w+){0,3}\s+any\b",
    re.IGNORECASE,
)
_QUANTIFIER_GROUPS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "universal",
        re.compile(
            r"\b(?:for\s+all|(?<!\bat\s)all|every|each(?!\s+other\b)|per(?!\s+(?:se|cent)\b)|any|always|arbitrary)\b",
            re.IGNORECASE,
        ),
    ),
    ("existential", re.compile(r"\b(?:there\s+exists?|some)\b", re.IGNORECASE)),
    ("uniqueness", re.compile(r"\bunique(?:ly)?\b", re.IGNORECASE)),
    ("exclusivity", re.compile(r"\b(?:only|solely|exclusively|iff)\b", re.IGNORECASE)),
    ("sufficiency", re.compile(r"\bsufficient\b", re.IGNORECASE)),
    ("necessity", re.compile(r"\bnecessar(?:y|ily)\b", re.IGNORECASE)),
    ("lower_bound", re.compile(r"\bat\s+least\b", re.IGNORECASE)),
    ("upper_bound", re.compile(r"\bat\s+most\b", re.IGNORECASE)),
)
_EXACT_COUNT_QUANTIFIERS: frozenset[str] = frozenset(
    {"exclusivity", "uniqueness", "sufficiency", "necessity"}
)
_STRICT_UNIVERSAL_RE = re.compile(r"\b(?:always|arbitrary)\b", re.IGNORECASE)


def _strip_npi_any(prose: str) -> str:
    """Neutralize negative-polarity 'any' (e.g., 'without any', 'in the absence of any') before universal quantifier scan."""
    return _NEG_ANY_NPI_RE.sub(lambda m: re.sub(r"\bany\b$", "", m.group(0), flags=re.IGNORECASE), prose)


def _check_quantifier_shift(orig_prose: str, cand_prose: str) -> DriftAlert | None:
    o_work = _WEAK_NEG_RE.sub(" ", _strip_npi_any(_strip_not_only_idiom(orig_prose)))
    c_work = _WEAK_NEG_RE.sub(" ", _strip_npi_any(_strip_not_only_idiom(cand_prose)))

    orig_by_grp: dict[str, list[str]] = {}
    cand_by_grp: dict[str, list[str]] = {}
    for name, pat in _QUANTIFIER_GROUPS:
        o_hits = [m.group(0).lower() for m in pat.finditer(o_work)]
        c_hits = [m.group(0).lower() for m in pat.finditer(c_work)]
        if o_hits:
            orig_by_grp[name] = o_hits
        if c_hits:
            cand_by_grp[name] = c_hits

    changed_groups: list[str] = []
    orig_matches: list[str] = []
    cand_matches: list[str] = []

    for name, _ in _QUANTIFIER_GROUPS:
        o_hits_list = orig_by_grp.get(name, [])
        c_hits_list = cand_by_grp.get(name, [])
        o_has = bool(o_hits_list)
        c_has = bool(c_hits_list)
        if o_has != c_has:
            changed_groups.append(
                f"{name}:{'present' if o_has else 'absent'}->{'present' if c_has else 'absent'}"
            )
            orig_matches.extend(o_hits_list)
            cand_matches.extend(c_hits_list)
        elif name in _EXACT_COUNT_QUANTIFIERS and len(o_hits_list) != len(c_hits_list):
            changed_groups.append(f"{name}:{len(o_hits_list)}->{len(c_hits_list)}")
            orig_matches.extend(o_hits_list)
            cand_matches.extend(c_hits_list)
        elif len(c_hits_list) < len(o_hits_list):
            changed_groups.append(f"{name}:{len(o_hits_list)}->{len(c_hits_list)}")
            orig_matches.extend(o_hits_list)
            cand_matches.extend(c_hits_list)

    # Also catch newly introduced unnegated strong absolutes (`always`, `arbitrary`) even if `all` existed
    o_strict = {
        m.group(0).lower()
        for m in _STRICT_UNIVERSAL_RE.finditer(o_work)
        if not is_negated_in_clause(o_work, m.start())
    }
    c_strict = {
        m.group(0).lower()
        for m in _STRICT_UNIVERSAL_RE.finditer(c_work)
        if not is_negated_in_clause(c_work, m.start())
    }
    added_strict = sorted(c_strict - o_strict)
    if added_strict and "universal" not in " ".join(changed_groups):
        changed_groups.append(f"added_strong_universal:{','.join(added_strict)}")
        cand_matches.extend(added_strict)

    if not changed_groups:
        return None

    return DriftAlert(
        code="QUANTIFIER_SHIFT",
        severity="high",
        detail=f"Logical quantifier scope shifted ({'; '.join(changed_groups)}).",
        original_matches=sorted(set(orig_matches)),
        candidate_matches=sorted(set(cand_matches)),
    )


# 3) DROPPED_CONDITION
_CE_NP_WORD = (
    r"(?!(?:no|not|never|none|neither|nor|nothing|without|cannot|"
    r"is|are|was|were|be|been|being|has|have|had|do|does|did|"
    r"will|would|shall|should|may|might|must|can|could|"
    r"holds?|satisf(?:y|ies)|obey(?:s)?|vanish(?:es)?|commut(?:e|es)|"
    r"and|or|but|if|when|whenever|unless|while|whereas|because|since|"
    r"although|though|that|which|who|where|then|exist|exists|ph)\b)"
    r"[A-Za-z0-9-]+"
)
_CE_NP_PHRASE = (
    r"(?:such\s+(?:an?\s+)?|an?\s+|the\s+|any\s+(?:such\s+)?)"
    rf"(?:PH\s+)?{_CE_NP_WORD}(?:\s+{_CE_NP_WORD}){{0,4}}(?:\s+PH)?"
)
_CONDITIONAL_EXISTENCE_BODY = (
    r"(?:"
    rf"(?:(?<!only\s)if|when|whenever|provided(?:\s+that)?|assuming(?:\s+that)?)\s+"
    rf"(?:(?:it|one|any|{_CE_NP_PHRASE})\s+exists?|they\s+exist)|"
    rf"should\s+(?:it|they|one|any|{_CE_NP_PHRASE})\s+exist|"
    r"(?:assuming|contingent\s+on|conditional\s+on)\s+(?:its|their)\s+existence"
    r")"
)
_CONDITIONAL_EXISTENCE_RE = re.compile(
    rf"\b{_CONDITIONAL_EXISTENCE_BODY}\b",
    re.IGNORECASE,
)

_CONDITION_GROUPS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "conditional_existence",
        "high",
        _CONDITIONAL_EXISTENCE_RE,
    ),
    (
        "assumption",
        "high",
        re.compile(
            r"\b(?:assuming|provided\s+that|under\s+the\s+assumption|subject\s+to)\b|"
            r"(?:^|[,;(—–]\s*)provided\b(?!\s+(?:by|in|on|at|for|with|to|from|as|into)\b)|"
            r"\bprovided\s+(?:PH|[A-Za-z0-9]+)\s+(?:is|are|was|were|remains?|satisf(?:y|ies)|obey(?:s)?|exceed(?:s)?|vanish(?:es)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "conditional_whenever",
        "high",
        re.compile(
            r"\b(?:whenever|if\s+and\s+only\s+if|iff|only\s+if|unless|"
            r"except\s+(?:when|for|where)|restricted\s+to|conditioned\s+on)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "divisibility_modulo",
        "high",
        re.compile(r"\b(?:divides|divisible\s+by|modulo|commensurate)\b", re.IGNORECASE),
    ),
    (
        "variational_bound",
        "high",
        re.compile(
            r"\b(?:variational(?:ly)?|upper\s+bounds?|lower\s+bounds?|single[\s-]+quasiparticle)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "spectral_qualifier",
        "high",
        re.compile(
            r"\b(?:multiplicity[\s-]+free|square[\s-]*free|frustration[\s-]+free|"
            r"translation[\s-]+invariant|reflection[\s-]+invariant|self[\s-]+dual)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sufficiently_large",
        "high",
        re.compile(r"\bsufficiently\s+large\b", re.IGNORECASE),
    ),
    (
        "sufficiently_small",
        "high",
        re.compile(r"\bsufficiently\s+small\b", re.IGNORECASE),
    ),
    (
        "limit_regime",
        "high",
        re.compile(
            r"\b(?:in\s+the\s+limit|in\s+the\s+(?!thermodynamic\b)[a-z-]+\s+limit|asymptotically)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "thermodynamic_limit",
        "high",
        re.compile(r"\bthermodynamic\s+limit\b", re.IGNORECASE),
    ),
    (
        "perturbative",
        "high",
        re.compile(r"\b(?:perturbatively|to\s+leading\s+order|at\s+leading\s+order)\b", re.IGNORECASE),
    ),
    (
        "low_energy",
        "high",
        re.compile(r"\blow[\s-]+energy\b", re.IGNORECASE),
    ),
    (
        "finite_size",
        "high",
        re.compile(r"\bfinite[\s-]+size\b", re.IGNORECASE),
    ),
    (
        "open_boundary",
        "high",
        re.compile(r"(?:\bopen[\s-]+boundary\b|\bOBC\b)", re.IGNORECASE),
    ),
    (
        "periodic_boundary",
        "high",
        re.compile(r"(?:\bperiodic[\s-]+boundary\b|\bPBC\b)", re.IGNORECASE),
    ),
    (
        "zero_temperature",
        "high",
        re.compile(r"\bzero[\s-]+temperature\b", re.IGNORECASE),
    ),
    (
        "mean_field",
        "high",
        re.compile(r"\bmean[\s-]+field\b", re.IGNORECASE),
    ),
    (
        "weak_coupling",
        "high",
        re.compile(r"\b(?:weak[\s-]+coupling|weakly\s+coupled)\b", re.IGNORECASE),
    ),
    (
        "strong_coupling",
        "high",
        re.compile(r"\b(?:strong[\s-]+coupling|strongly\s+coupled)\b", re.IGNORECASE),
    ),
    (
        "approximation_caveat",
        "high",
        re.compile(r"\b(?:up\s+to|neglecting|ignoring)\b", re.IGNORECASE),
    ),
    (
        "framework_scope",
        "medium",
        re.compile(r"\bwithin\s+the\s+framework\b", re.IGNORECASE),
    ),
    (
        "tentative_hedge",
        "high",
        re.compile(
            r"\b(?:suggest(?:s|ed|ing)?|indicat(?:e|es|ed|ing)|conjectur(?:e|ed|es|ing))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "algebraic_qualifier",
        "high",
        re.compile(
            r"\b(?:irreducib(?:le|ility|ly)|faithful(?:ly|ness)?|primitive(?:ly|ness)?|"
            r"(?<!non-)unital(?:ity)?|injectiv(?:e|ity|ely)|surjectiv(?:e|ity|ely)|"
            r"bijectiv(?:e|ity|ely)|full[\s-]+rank|finite[\s-]+rank|"
            r"quasi[\s-]?equivalen(?:t|ce)|(?<!not )bounded(?:ness)?|trivial\s+center|"
            r"anti-?commut(?:e|es|ed|ing|ator|ation)|annihilat(?:e|es|ed|ing|ion))\b",
            re.IGNORECASE,
        ),
    ),
)

# Sub-patterns within compound condition groups whose members are physically distinct
# (keeping one must NOT mask dropping another, e.g. keeping `variational` while dropping `upper bound`
# or keeping `translation-invariant` while dropping `multiplicity-free`).
_INDEPENDENT_CONDITION_SUBGROUPS: dict[str, tuple[tuple[re.Pattern[str], re.Pattern[str]], ...]] = {
    "conditional_existence": (
        (
            _CONDITIONAL_EXISTENCE_RE,
            _CONDITIONAL_EXISTENCE_RE,
        ),
    ),
    "variational_bound": (
        (
            re.compile(r"\bvariational(?:ly)?\b", re.IGNORECASE),
            re.compile(r"\bvariational(?:ly)?\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bupper\s+bounds?\b", re.IGNORECASE),
            re.compile(r"\bupper\s+bounds?\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\blower\s+bounds?\b", re.IGNORECASE),
            re.compile(r"\blower\s+bounds?\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bsingle[\s-]+quasiparticle\b", re.IGNORECASE),
            re.compile(r"\bsingle[\s-]+quasiparticles?\b", re.IGNORECASE),
        ),
    ),
    "spectral_qualifier": (
        (
            re.compile(r"\bmultiplicity[\s-]+free\b", re.IGNORECASE),
            re.compile(r"\bmultiplicity[\s-]+free\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bsquare[\s-]*free\b", re.IGNORECASE),
            re.compile(r"\bsquare[\s-]*free\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bfrustration[\s-]+free\b", re.IGNORECASE),
            re.compile(r"\bfrustration[\s-]+free\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\btranslation[\s-]+invariant\b", re.IGNORECASE),
            re.compile(r"\btranslation(?:al)?[\s-]+invarian(?:t|ce)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\breflection[\s-]+invariant\b", re.IGNORECASE),
            re.compile(r"\breflection[\s-]+invarian(?:t|ce)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bself[\s-]+dual\b", re.IGNORECASE),
            re.compile(r"\bself[\s-]+dual(?:ity)?\b", re.IGNORECASE),
        ),
    ),
    "algebraic_qualifier": (
        (
            re.compile(r"\birreducib(?:le|ility|ly)\b", re.IGNORECASE),
            re.compile(r"\birreducib(?:le|ility|ly)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bfaithful(?:ly|ness)?\b", re.IGNORECASE),
            re.compile(r"\bfaithful(?:ly|ness)?\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bprimitive(?:ly|ness)?\b", re.IGNORECASE),
            re.compile(r"\bprimitive(?:ly|ness)?\b", re.IGNORECASE),
        ),
        (
            re.compile(r"(?<!non-)\bunital(?:ity)?\b", re.IGNORECASE),
            re.compile(r"(?<!non-)\bunital(?:ity)?\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\binjectiv(?:e|ity|ely)\b", re.IGNORECASE),
            re.compile(r"\binjectiv(?:e|ity|ely)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bsurjectiv(?:e|ity|ely)\b", re.IGNORECASE),
            re.compile(r"\bsurjectiv(?:e|ity|ely)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bbijectiv(?:e|ity|ely)\b", re.IGNORECASE),
            re.compile(r"\bbijectiv(?:e|ity|ely)\b", re.IGNORECASE),
        ),
        (
            re.compile(
                r"\bnormal(?:,?\s+(?:and\s+)?(?!(?:of|to|in|on|at|by|for|with|from|into|over|under|"
                r"the|that|which|this|these|those|is|are|was|were|has|have|had|not)\b)[A-Za-z-]{3,}){0,2}"
                r"\s+(?:states?|representations?|maps?|functionals?|morphisms?|"
                r"automorphisms?|endomorphisms?|operators?|subgroups?|forms?|order(?:ed|ing)?|"
                r"homomorphisms?|isomorphisms?|extensions?)\b|"
                r"\b(?:is|are|remains?)\s+normal\b",
                re.IGNORECASE,
            ),
            re.compile(r"\bnormal(?:ity)?\b", re.IGNORECASE),
        ),
        (
            re.compile(
                r"\bsimple(?:\s*,?\s+(?:dominant|leading|maximal|largest|unit|peripheral|top|"
                r"Perron(?:--|–|-)Frobenius|isolated|unique|real|positive|non-?degenerate)){0,2}\s+"
                r"(?:eigenvalues?|spectrum|spectra|roots?|poles?|"
                r"zeros?|algebras?|modules?|groups?|factors?|sectors?|fixed\s+points?)\b|"
                r"\b(?:eigenvalues?|roots?|poles?|zeros?|algebras?|modules?)\s+"
                r"(?:PH\s+)?(?:is|are|remains?)\s+(?:strictly\s+)?simple\b",
                re.IGNORECASE,
            ),
            re.compile(r"\bsimpl(?:e|icity)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bfull[\s-]+rank\b", re.IGNORECASE),
            re.compile(r"\bfull[\s-]+rank\b", re.IGNORECASE),
        ),
        (
            re.compile(r"(?<!non-)(?<!not )\binvertib(?:le|ility)\b", re.IGNORECASE),
            re.compile(r"(?<!non-)\binvertib(?:le|ility)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bfinite[\s-]+rank\b", re.IGNORECASE),
            re.compile(r"\bfinite[\s-]+rank\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bquasi[\s-]?equivalen(?:t|ce)\b", re.IGNORECASE),
            re.compile(r"\bquasi[\s-]?equivalen(?:t|ce)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bunitar(?:ily|y)\s+equivalen(?:t|ce)\b", re.IGNORECASE),
            re.compile(r"\bunitar(?:ily|y)\s+equivalen(?:t|ce)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"(?<!not )\bbounded(?:ness)?\b", re.IGNORECASE),
            re.compile(r"(?<!not )\bbounded(?:ness)?\b", re.IGNORECASE),
        ),
        (
            re.compile(
                r"\btrivial\s+center\b|\bcenter\s+(?:(?:PH|that|which)\s+){0,2}(?:is|are|remains?)\s+trivial\b|"
                r"\bcentrally\s+trivial\b|\btriviality\s+of\s+(?:the\s+)?center\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\btrivial\s+center\b|\bcenter\s+(?:(?:PH|that|which)\s+){0,2}(?:is|are|remains?)\s+trivial\b|"
                r"\bcentrally\s+trivial\b|\btriviality\s+of\s+(?:the\s+)?center\b",
                re.IGNORECASE,
            ),
        ),
        (
            re.compile(
                r"\bfactor(?:s|ed|ing|iz(?:e|es|ed|ing|ation))?"
                r"(?:\s+(?:of\s+)?(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)|\s+[A-Za-z]+ly){0,2}\s+through\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bfactor(?:s|ed|ing|iz(?:e|es|ed|ing|ation))?"
                r"(?:\s+(?:of\s+)?(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)|\s+[A-Za-z]+ly){0,2}\s+through\b",
                re.IGNORECASE,
            ),
        ),
        (
            re.compile(
                r"\bextend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}\s+uniquely\s+to\b|"
                r"\bunique(?:ly)?\s+(?:extend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}|"
                r"extension(?:\s+of\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+))?)\s+to\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bextend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}\s+uniquely\s+to\b|"
                r"\bunique(?:ly)?\s+(?:extend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}|"
                r"extension(?:\s+of\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+))?)\s+to\b",
                re.IGNORECASE,
            ),
        ),
        (
            re.compile(r"\banti-?commut(?:e|es|ed|ing|ator|ation)\b", re.IGNORECASE),
            re.compile(r"\banti-?commut(?:e|es|ed|ing|ator|ation)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"\bannihilat(?:e|es|ed|ing|ion)\b", re.IGNORECASE),
            re.compile(
                r"\bannihilat(?:e|es|ed|ing|ion)\b|"
                r"\b(?:maps?|sends?)\s+(?:PH|[A-Za-z0-9_]+)\s+to\s+(?:zero|0)\b",
                re.IGNORECASE,
            ),
        ),
    ),
}


def _strip_internal_ph(match_str: str) -> str:
    """Remove internal `PH` placeholder markers before surfacing match strings in alerts/premises."""
    cleaned = re.sub(r"\bPH\b", " ", match_str)
    return re.sub(r"\s+", " ", cleaned).strip(" ,;(—–")


def _check_dropped_condition(orig_prose: str, cand_prose: str) -> DriftAlert | None:
    dropped_labels: list[str] = []
    orig_matches: list[str] = []
    max_sev = "medium"

    # Neutralize conditional-existence clauses before checking generic `assumption` /
    # `conditional_whenever` so equivalent paraphrases (`provided it exists` <-> `if it exists`,
    # `whenever it exists` <-> `if it exists`, `assuming it exists` <-> `if it exists`)
    # never false-positive, while unrelated assumptions remain strictly enforced.
    orig_no_ce = _CONDITIONAL_EXISTENCE_RE.sub(" ", orig_prose)
    cand_no_ce = _CONDITIONAL_EXISTENCE_RE.sub(" ", cand_prose)

    for name, sev, pat in _CONDITION_GROUPS:
        cur_orig = orig_no_ce if name in ("assumption", "conditional_whenever") else orig_prose
        cur_cand = cand_no_ce if name in ("assumption", "conditional_whenever") else cand_prose

        sub_pats = _INDEPENDENT_CONDITION_SUBGROUPS.get(name)
        if sub_pats is not None:
            grp_dropped = False
            for orig_sub_pat, cand_sub_pat in sub_pats:
                sub_hits = [
                    _strip_internal_ph(m.group(0)).lower()
                    for m in orig_sub_pat.finditer(cur_orig)
                ]
                if sub_hits and not cand_sub_pat.search(cur_cand):
                    grp_dropped = True
                    orig_matches.extend(sub_hits)
            if grp_dropped:
                dropped_labels.append(name)
                if sev == "high":
                    max_sev = "high"
            continue

        o_hits = [_strip_internal_ph(m.group(0)).lower() for m in pat.finditer(cur_orig)]
        if o_hits and not pat.search(cur_cand):
            dropped_labels.append(name)
            orig_matches.extend(o_hits)
            if sev == "high":
                max_sev = "high"

    if not dropped_labels:
        return None

    return DriftAlert(
        code="DROPPED_CONDITION",
        severity=max_sev,
        detail=f"Physical regime, assumption, or epistemic qualifier from original absent in candidate ({', '.join(dropped_labels)}).",
        original_matches=sorted(set(orig_matches)),
        candidate_matches=[],
    )


# 4) CERTAINTY_INFLATION
_TENTATIVE_SOURCE_RE = re.compile(
    r"\b(?:suggest(?:s|ed|ing)?|indicat(?:e|es|ed|ing)|conjectur(?:e|ed|es|ing)|"
    r"numerical(?:ly)?|heuristic(?:ally)?|plausibl[ey]|appear(?:s|ed)?\s+to|seem(?:s|ed)?\s+to|"
    r"may|might|tentatively|hint(?:s|ed)?\s+at)\b",
    re.IGNORECASE,
)
_ESCALATION_VERBS_RE = re.compile(
    r"\b(?:demonstrat(?:e|es|ed|ing)|establish(?:es|ed|ing)?|confirm(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)
_EXACT_METHOD_NOUN_RE = re.compile(r"\bexact[\s-]+diagonalization\b", re.IGNORECASE)
_ORIG_PROOF_TERM_RE = re.compile(
    r"\b(?:prov(?:e|es|ed|ing|en)|proof|theorem|lemma|rigorous(?:ly)?)\b",
    re.IGNORECASE,
)


def _check_certainty_inflation(
    orig_prose: str,
    cand_prose: str,
    *,
    skeleton_text: str | None = None,
    cand_raw_for_rigor: str | None = None,
) -> DriftAlert | None:
    inflated: list[str] = []
    orig_scan = _EXACT_METHOD_NOUN_RE.sub(" ", orig_prose)
    cand_scan = _EXACT_METHOD_NOUN_RE.sub(" ", cand_prose)
    orig_hedges = sorted({m.group(0).lower() for m in _TENTATIVE_SOURCE_RE.finditer(orig_scan)})

    has_proof_tag = bool(skeleton_text and SKELETON_PROOF_TAG_RE.search(skeleton_text))
    has_tentative_tag = bool(skeleton_text and SKELETON_TENTATIVE_TAG_RE.search(skeleton_text))

    for pat in STRONG_CERTAINTY_WORDS:
        cand_hits = [
            m.group(0).lower()
            for m in pat.finditer(cand_scan)
            if not is_negated_in_clause(cand_scan, m.start())
        ]
        if not cand_hits:
            continue
        orig_has_unnegated = any(
            not is_negated_in_clause(orig_scan, m.start())
            for m in pat.finditer(orig_scan)
        )
        if not orig_has_unnegated:
            inflated.extend(cand_hits)
        elif has_tentative_tag and not has_proof_tag:
            for word in cand_hits:
                if word.startswith(("prov", "rigor")):
                    inflated.append(word)

    # Also catch escalating tentative hedges (`suggests`/`indicates`/`conjectures`) to unnegated
    # `demonstrates`/`establishes`/`confirms`
    if orig_hedges:
        orig_has_escalation = any(
            not is_negated_in_clause(orig_scan, m.start())
            for m in _ESCALATION_VERBS_RE.finditer(orig_scan)
        )
        if not orig_has_escalation:
            for m in _ESCALATION_VERBS_RE.finditer(cand_scan):
                if not is_negated_in_clause(cand_scan, m.start()):
                    inflated.append(m.group(0).lower())

    # If checking a skeleton itself, flag `[rigor: proof]` when original is explicitly hedged and lacks unnegated proof language
    if cand_raw_for_rigor and SKELETON_PROOF_TAG_RE.search(cand_raw_for_rigor) and orig_hedges:
        orig_has_proof = any(
            not is_negated_in_clause(orig_scan, m.start())
            for m in _ORIG_PROOF_TERM_RE.finditer(orig_scan)
        )
        if not orig_has_proof:
            inflated.append("[rigor: proof]")

    inflated = sorted(set(inflated))
    if not inflated:
        return None

    return DriftAlert(
        code="CERTAINTY_INFLATION",
        severity="high",
        detail=f"Candidate introduces stronger certainty language absent from original ({', '.join(inflated)}).",
        original_matches=orig_hedges,
        candidate_matches=inflated,
    )


# 5) MISSING_TERMS
_HYPHEN_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z][A-Za-z0-9]*)+\b")
_GENERIC_HYPHEN_STOP: frozenset[str] = frozenset(
    {
        "well-known",
        "well-established",
        "so-called",
        "long-standing",
        "state-of-the-art",
        "in-depth",
        "up-to-date",
        "step-by-step",
        "day-to-day",
        "real-world",
        "high-level",
        "low-level",
        "follow-up",
        "built-in",
        "hands-on",
    }
)
_ACRONYM_LONG_RE = re.compile(r"\b([A-Z]{3,7}|[A-Z]{2,5}\d)\b")
_ACRONYM_SHORT_PHYSICS: frozenset[str] = frozenset(
    {"RG", "UV", "IR", "KW", "CS", "EE", "ES", "XY", "WZ", "SM", "CZ"}
)
_ACRONYM_STOP: frozenset[str] = frozenset(
    {
        "PH",
        "II",
        "III",
        "IV",
        "VI",
        "VII",
        "VIII",
        "IX",
        "XI",
        "XII",
        "XIII",
        "FIG",
        "FIGS",
        "EQS",
        "SEC",
        "SECS",
        "APP",
        "REF",
        "REFS",
        "TAB",
        "THE",
        "AND",
        "FOR",
        "NOT",
        "ALL",
        "ARE",
        "BUT",
        "CAN",
        "HAS",
        "ITS",
        "MAY",
        "NEW",
        "ONE",
        "OUR",
        "OUT",
        "TWO",
        "USE",
        "WAY",
        "WHO",
        "WHY",
        "YOU",
        "ROLE",
        "POINTS",
        "CONDITIONS",
        "CAVEATS",
        "TRANSITION",
    }
)
_ACRONYM_EXPANSION_ALIASES: dict[str, re.Pattern[str]] = {
    "PBC": re.compile(r"\bperiodic[\s-]+boundar(?:y|ies)\b", re.IGNORECASE),
    "OBC": re.compile(r"\bopen[\s-]+boundar(?:y|ies)\b", re.IGNORECASE),
}


def _extract_distinctive_terms(prose: str) -> tuple[list[str], list[str]]:
    hyphens: list[str] = []
    seen_h: set[str] = set()
    for m in _HYPHEN_TERM_RE.finditer(prose):
        tok = m.group(0)
        low = tok.lower()
        if len(tok) <= 4 or low in _GENERIC_HYPHEN_STOP:
            continue
        if low.startswith("ph-") or low.endswith("-ph"):
            continue
        if low not in seen_h:
            seen_h.add(low)
            hyphens.append(tok)

    acronyms: list[str] = []
    seen_a: set[str] = set()
    for m in _ACRONYM_LONG_RE.finditer(prose):
        tok = m.group(1)
        if tok in _ACRONYM_STOP or tok in seen_a:
            continue
        seen_a.add(tok)
        acronyms.append(tok)
    for m in re.finditer(r"\b([A-Z]{2})\b", prose):
        tok = m.group(1)
        if tok in _ACRONYM_SHORT_PHYSICS and tok not in seen_a:
            seen_a.add(tok)
            acronyms.append(tok)

    return hyphens, acronyms


def _term_present_in_candidate(term: str, cand_prose: str, cand_raw: str) -> bool:
    parts = [re.escape(p) for p in term.split("-")]
    if len(parts) > 1:
        low_term = term.lower()
        # Allow valid morphological nominalizations (`quasi-equivalent` <-> `quasi-equivalence`,
        # `translation-invariant` <-> `translation invariance`, `self-dual` <-> `self-duality`).
        if low_term == "quasi-equivalent":
            return bool(re.search(r"\bquasi[\s-]?equivalen(?:t|ce)\b", cand_prose, re.IGNORECASE))
        if low_term.endswith("-invariant") and len(parts) == 2:
            return bool(
                re.search(
                    rf"\b{parts[0]}(?:al)?[\s-]+invarian(?:t|ce)\b",
                    cand_prose,
                    re.IGNORECASE,
                )
            )
        if low_term.endswith("-dual") and len(parts) == 2:
            return bool(
                re.search(rf"\b{parts[0]}[\s-]+dual(?:ity)?\b", cand_prose, re.IGNORECASE)
            )
        # Match hyphenated or space-separated form (`subsystem-symmetry` or `subsystem symmetry`),
        # and allow `non-invertible` <-> `noninvertible` / `not invertible`.
        if low_term.startswith("non-") and len(parts) == 2:
            pat = re.compile(
                rf"\b(?:{parts[0]}[\s-]?{parts[1]}|not\s+{parts[1]})\b",
                re.IGNORECASE,
            )
        elif low_term.startswith("non-"):
            stem_pat = r"[\s-]+".join(parts[1:])
            pat = re.compile(rf"\b(?:{parts[0]}[\s-]+{stem_pat}|not\s+{stem_pat})\b", re.IGNORECASE)
        else:
            pat = re.compile(rf"\b{r'[\s-]+'.join(parts)}\b", re.IGNORECASE)
        return bool(pat.search(cand_prose))

    # Acronym check (case-sensitive in prose or inside \mathrm/\text in raw math)
    pat_acr = re.compile(rf"\b{re.escape(term)}\b")
    if pat_acr.search(cand_prose) or pat_acr.search(cand_raw):
        return True
    alias_pat = _ACRONYM_EXPANSION_ALIASES.get(term)
    if alias_pat and alias_pat.search(cand_prose):
        return True
    return False


def _check_missing_terms(
    orig_prose: str,
    cand_prose: str,
    cand_raw: str,
    *,
    approved_rephrases: dict[str, str] | None = None,
) -> DriftAlert | None:
    orig_hyphens, orig_acronyms = _extract_distinctive_terms(orig_prose)
    exempt_lower: set[str] = set()
    if approved_rephrases:
        for old_term in approved_rephrases:
            old_clean = old_term.strip()
            if not old_clean:
                continue
            # If this deprecated/coined phrase was in the original and removed in candidate,
            # exempt its component hyphenated/acronym terms from false MISSING_TERMS alarms.
            if _phrase_pattern(old_clean).search(orig_prose) and not _phrase_pattern(old_clean).search(cand_prose):
                exempt_lower.add(old_clean.lower())
                o_h, o_a = _extract_distinctive_terms(old_clean)
                for tok in o_h + o_a:
                    exempt_lower.add(tok.lower())

    missing: list[str] = []
    for term in orig_hyphens + orig_acronyms:
        if term.lower() in exempt_lower:
            continue
        if not _term_present_in_candidate(term, cand_prose, cand_raw):
            missing.append(term)

    if not missing:
        return None

    return DriftAlert(
        code="MISSING_TERMS",
        severity="medium",
        detail=f"Distinctive technical term(s) or acronym(s) from original missing in candidate ({', '.join(missing[:8])}).",
        original_matches=missing,
        candidate_matches=[],
    )


def _check_retained_deprecated_terms(
    cand_prose: str,
    approved_rephrases: dict[str, str] | None,
) -> DriftAlert | None:
    """Flag if a vague/deprecated phrase mapped in `approved_rephrases` or `.asr-rules.yaml` still survives in candidate."""
    if not approved_rephrases:
        return None
    retained: list[str] = []
    suggestions: list[str] = []
    for old_term, new_term in approved_rephrases.items():
        old_clean = old_term.strip()
        if not old_clean:
            continue
        m = _phrase_pattern(old_clean).search(cand_prose)
        if m:
            retained.append(m.group(0))
            suggestions.append(f"'{old_clean}' -> '{new_term.strip()}'")
    if not retained:
        return None
    return DriftAlert(
        code="DEPRECATED_TERM_RETAINED",
        severity="medium",
        detail=f"Deprecated or vague phrase still present in candidate ({'; '.join(suggestions[:5])}).",
        original_matches=sorted(set(retained)),
        candidate_matches=sorted(set(retained)),
    )


# 6) SIGN_OR_BOUND_SHIFT
_CMP_TOKEN_RE = re.compile(
    r"\\(?:leqslant|leq|le)(?![A-Za-z])|"
    r"\\(?:geqslant|geq|ge)(?![A-Za-z])|"
    r"\\ll(?![A-Za-z])|"
    r"\\gg(?![A-Za-z])|"
    r"\\(?:neq|ne)(?![A-Za-z])|"
    r"\\approx(?![A-Za-z])|"
    r"\\(?:simeq|sim)(?![A-Za-z])|"
    r"\\pm(?![A-Za-z])|"
    r"\\mp(?![A-Za-z])|"
    r"<=|>=|<<|>>|!=|≤|≥|≪|≫|≠|≈|≃|∼|±|∓|"
    r"(?<!\\left)(?<!<)<(?![<=-])|"
    r"(?<!\\right)(?<![>-])>(?!>)"
)
_CMP_CANON: dict[str, str] = {
    "\\le": "\\le",
    "\\leq": "\\le",
    "\\leqslant": "\\le",
    "<=": "\\le",
    "≤": "\\le",
    "\\ge": "\\ge",
    "\\geq": "\\ge",
    "\\geqslant": "\\ge",
    ">=": "\\ge",
    "≥": "\\ge",
    "\\ll": "\\ll",
    "<<": "\\ll",
    "≪": "\\ll",
    "\\gg": "\\gg",
    ">>": "\\gg",
    "≫": "\\gg",
    "\\neq": "\\neq",
    "\\ne": "\\neq",
    "!=": "\\neq",
    "≠": "\\neq",
    "\\approx": "\\approx",
    "≈": "\\approx",
    "\\sim": "\\sim",
    "\\simeq": "\\sim",
    "≃": "\\sim",
    "∼": "\\sim",
    "\\pm": "\\pm",
    "±": "\\pm",
    "\\mp": "\\mp",
    "∓": "\\mp",
    "<": "<",
    ">": ">",
}
_MATH_SIGNED_ONE_RE = re.compile(r"(?<![0-9])([+-])\s*1(?![0-9.])")
_PROSE_SIGNED_ONE_RE = re.compile(r"(?<![A-Za-z0-9])([+-])\s*1(?![0-9.])")
_PROSE_SIGN_PARITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("positive", re.compile(r"(?<!non-)\bpositive(?:ly)?\b", re.IGNORECASE)),
    ("negative", re.compile(r"(?<!non-)\bnegative(?:ly)?\b", re.IGNORECASE)),
    (
        "even",
        re.compile(
            r"\beven-(?!handed\b|tempered\b)[a-z]+\b|"
            r"\beven\s+(?:parit(?:y|ies)|integers?|numbers?|sites?|bonds?|links?|ind(?:ex|ices)|"
            r"sublattices?|sectors?|harmonics?|powers?|legs?|layers?|windings?|spins?|"
            r"system\s+sizes?|sizes?|lengths?|dimensions?|multiples?|values?|channels?|ranks?|"
            r"chains?|rings?|lattices?|orders?)\b|"
            r"\b(?:for|with|at|on|of|an|the|any|every|each|all|when|where|only|both)\s+even\s+(?:PH\b|[A-Za-z]\b)|"
            r"\b(?:is|are|was|were|be|being|been|remains?|becomes?|stays?|equals?)\s+even\b"
            r"(?![\s-]+(?:more|less|greater|smaller|larger|higher|lower|stronger|weaker|better|"
            r"worse|further|closer|easier|harder|faster|slower|sooner|later|longer|shorter|older|"
            r"newer|too|so|very|quite|still|yet|now|then|here|there|in|on|at|for|with|without|"
            r"under|by|to|from|if|when|though|while|after|before))|"
            r"\beven\s*(?:/|or|and)\s*odd\b|\bodd\s*(?:/|or|and)\s*even\b",
            re.IGNORECASE,
        ),
    ),
    ("odd", re.compile(r"\bodd\b", re.IGNORECASE)),
)
_MATH_PLUS_RE = re.compile(r"(?<![+-])\+(?![+-])")
_MATH_MINUS_RE = re.compile(r"(?<![<+-])-(?![>+-])")


def _normalize_newlines(text: str) -> str:
    """Normalize Windows CRLF and legacy CR line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _extract_sign_and_bound_tokens(mask_res: MaskResult, prose_clean: str) -> Counter[str]:
    counts: Counter[str] = Counter()

    # 1. Scan raw math interiors for comparison operators, explicit ±1, and net +/- signs
    for tok, raw in mask_res.mapping.items():
        if not tok.startswith(("<MATH_", "<DMATH_")):
            continue
        inner = _extract_math_interior(raw)
        # Remove \text{...} and \label{...} inside math before operator scanning
        inner_ops = _LABEL_IN_MATH_RE.sub(" ", _TEXT_IN_MATH_RE.sub(" ", inner))
        for m in _CMP_TOKEN_RE.finditer(inner_ops):
            canon = _CMP_CANON.get(m.group(0), m.group(0))
            counts[canon] += 1
        for m in _MATH_SIGNED_ONE_RE.finditer(inner_ops):
            counts[f"{m.group(1)}1"] += 1
        # Track math `+` and `-` signs (catches `$-J$` -> `$+J$`, `$H_0 + V$` -> `$H_0 - V$`)
        plus_n = len(_MATH_PLUS_RE.findall(inner_ops))
        minus_n = len(_MATH_MINUS_RE.findall(inner_ops))
        if plus_n:
            counts["math:+"] += plus_n
        if minus_n:
            counts["math:-"] += minus_n

    # 2. Scan placeholder-stripped prose for explicit operators, ±1, and sign/parity qualifiers
    # Strip inert `### PREV_END` placeholders (`<EXPR>`, `<CITE>`, `<REF>`, `<TERM>`, `<NUM>`)
    # first so their angle brackets never misclassify as `<` / `>` bound shifts.
    prose_for_ops = INERT_PREV_TOKEN_RE.sub(" ", prose_clean)
    for m in _CMP_TOKEN_RE.finditer(prose_for_ops):
        canon = _CMP_CANON.get(m.group(0), m.group(0))
        counts[canon] += 1
    for m in _PROSE_SIGNED_ONE_RE.finditer(prose_for_ops):
        counts[f"{m.group(1)}1"] += 1
    for label, pat in _PROSE_SIGN_PARITY_PATTERNS:
        hits = pat.findall(prose_for_ops)
        if hits:
            counts[label] += len(hits)

    return counts


def _find_leaked_inert_prev_tokens(orig_masked: str, cand_masked: str) -> list[str]:
    """Return deduplicated inert `### PREV_END` tokens leaked in `cand_masked` but absent in `orig_masked`."""
    orig_inert = set(INERT_PREV_TOKEN_RE.findall(orig_masked))
    leaked: list[str] = []
    seen: set[str] = set()
    for m in INERT_PREV_TOKEN_RE.finditer(cand_masked):
        tok = m.group(0)
        if tok not in orig_inert and tok not in seen:
            seen.add(tok)
            leaked.append(tok)
    return leaked


def _check_inert_prev_token_leak(orig_res: MaskResult, cand_res: MaskResult) -> DriftAlert | None:
    leaked = _find_leaked_inert_prev_tokens(orig_res.masked, cand_res.masked)
    if not leaked:
        return None
    return DriftAlert(
        code="INERT_PREV_TOKEN_LEAK",
        severity="medium",
        detail=(
            f"Candidate leaks inert ### PREV_END context placeholder token(s) "
            f"({', '.join(leaked[:5])}); regenerate or remove leaked context tokens."
        ),
        original_matches=[],
        candidate_matches=leaked,
    )


def _count_prose_sign_parity(prose_clean: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    prose_for_ops = INERT_PREV_TOKEN_RE.sub(" ", prose_clean)
    for label, pat in _PROSE_SIGN_PARITY_PATTERNS:
        hits = pat.findall(prose_for_ops)
        if hits:
            counts[label] += len(hits)
    return counts


def _check_sign_or_bound_shift(
    orig_res: MaskResult,
    cand_res: MaskResult,
    orig_prose: str,
    cand_prose: str,
    *,
    orig_skel_parts: tuple[str, str] | None = None,
    cand_skel_parts: tuple[str, str] | None = None,
) -> DriftAlert | None:
    o_cnt = _extract_sign_and_bound_tokens(orig_res, orig_prose)
    c_cnt = _extract_sign_and_bound_tokens(cand_res, cand_prose)

    # Deduplicate prose parity/sign qualifiers (`odd`, `even`, `positive`, `negative`) echoed
    # across both `[POINTS]` and `[CONDITIONS]`/`[CAVEATS]` in Skeleton IR; polarity flips and
    # complete drops (`>=1 -> 0`) remain strictly blocked.
    if orig_skel_parts is not None:
        p_par = _count_prose_sign_parity(orig_skel_parts[0])
        cd_par = _count_prose_sign_parity(orig_skel_parts[1])
        for lbl in ("odd", "even", "positive", "negative"):
            if (
                o_cnt[lbl] > c_cnt[lbl] > 0
                and p_par[lbl] >= 1
                and cd_par[lbl] >= 1
                and p_par[lbl] <= c_cnt[lbl] <= o_cnt[lbl]
            ):
                o_cnt[lbl] = c_cnt[lbl]
    if cand_skel_parts is not None:
        p_par = _count_prose_sign_parity(cand_skel_parts[0])
        cd_par = _count_prose_sign_parity(cand_skel_parts[1])
        for lbl in ("odd", "even", "positive", "negative"):
            if (
                c_cnt[lbl] > o_cnt[lbl] > 0
                and p_par[lbl] >= 1
                and cd_par[lbl] >= 1
                and p_par[lbl] <= o_cnt[lbl] <= c_cnt[lbl]
            ):
                c_cnt[lbl] = o_cnt[lbl]

    if o_cnt == c_cnt:
        return None

    o_only = sorted((o_cnt - c_cnt).elements())
    c_only = sorted((c_cnt - o_cnt).elements())
    return DriftAlert(
        code="SIGN_OR_BOUND_SHIFT",
        severity="high",
        detail=(
            f"Comparison operator, sign, or parity qualifier changed "
            f"(removed={o_only or 'none'}, added={c_only or 'none'})."
        ),
        original_matches=sorted(set(o_only)),
        candidate_matches=sorted(set(c_only)),
    )


# 7) MISSING_MATH_QUALIFIER
_MATH_HYPHEN_QUALIFIER_RE = re.compile(r"(<MATH_[1-9]\d*>)-(?!-)([A-Za-z]+(?:-[A-Za-z]+)*)")
_MATH_QUAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "and",
        "the",
        "for",
        "but",
        "not",
        "with",
        "from",
        "into",
        "that",
        "this",
        "which",
        "when",
        "where",
        "while",
        "are",
        "was",
        "were",
        "has",
        "have",
    }
)


def _extract_math_qualifiers_from_mask(mask_res: MaskResult) -> list[tuple[str, str, str]]:
    """Return deduplicated `(norm_math, raw_surface, suffix)` tuples from `<MATH_k>-<suffix>` compounds."""
    results: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _MATH_HYPHEN_QUALIFIER_RE.finditer(mask_res.masked):
        tok = m.group(1)
        suffix = m.group(2)
        low_suf = suffix.lower()
        if len(suffix) < 3 or low_suf in _MATH_QUAL_STOPWORDS:
            continue
        raw_math = mask_res.mapping.get(tok, tok)
        norm_math = _normalize_math(raw_math) if tok in mask_res.mapping else tok
        key = (norm_math, low_suf)
        if key in seen:
            continue
        seen.add(key)
        results.append((norm_math, f"{raw_math}-{suffix}", suffix))
    return results


def _qualifier_stem(word: str) -> str:
    w = word.lower()
    if len(w) <= 4:
        return w
    for suf in (
        "ically",
        "ance",
        "ence",
        "ity",
        "ies",
        "ing",
        "ied",
        "ion",
        "ant",
        "ent",
        "tic",
        "ic",
        "al",
        "ed",
        "es",
        "ly",
    ):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    for suf in ("y", "e", "s"):
        if w.endswith(suf) and len(w) - 1 >= 5:
            return w[:-1]
    return w[:5] if len(w) >= 6 else w


def _word_matches_qualifier(cand_word: str, target: str) -> bool:
    cw = cand_word.lower()
    tw = target.lower()
    if cw == tw:
        return True
    if tw == "body":
        return cw in ("body", "bodies")
    if tw == "breaking":
        return cw in ("breaking", "break", "breaks", "broken")
    if len(tw) <= 4:
        return cw == tw or cw == f"{tw}s"
    stem = _qualifier_stem(tw)
    return cw.startswith(stem)


def _sentence_slice_around(masked_text: str, start: int, end: int) -> tuple[str, str]:
    """Return `(left_clause, right_clause)` bounded by sentence punctuation without breaking abbreviations."""
    protected = _SENT_ABBR_RE.sub(lambda m: m.group(0).replace(".", "_"), masked_text)
    protected = ABBR_DOT_RE.sub(lambda m: m.group(0).replace(".", "_"), protected)

    left_bound = 0
    for ch in (".", "!", "?", ";", "\n"):
        idx = protected.rfind(ch, 0, start)
        if idx != -1 and idx + 1 > left_bound:
            left_bound = idx + 1

    right_bound = len(masked_text)
    for ch in (".", "!", "?", ";", "\n"):
        idx = protected.find(ch, end)
        if idx != -1 and idx < right_bound:
            right_bound = idx

    return masked_text[left_bound:start], masked_text[end:right_bound]


def _check_missing_math_qualifier(orig_res: MaskResult, cand_res: MaskResult) -> DriftAlert | None:
    orig_quals = _extract_math_qualifiers_from_mask(orig_res)
    if not orig_quals:
        return None

    cand_masked = cand_res.masked
    cand_math_positions: dict[str, list[tuple[int, int]]] = {}
    for m in PLACEHOLDER_RE.finditer(cand_masked):
        tok = m.group(0)
        if not tok.startswith("<MATH_"):
            continue
        raw_math = cand_res.mapping.get(tok)
        norm_math = _normalize_math(raw_math) if raw_math is not None else tok
        cand_math_positions.setdefault(norm_math, []).append((m.start(), m.end()))

    missing_surfaces: list[str] = []
    for norm_math, raw_surface, suffix in orig_quals:
        positions = cand_math_positions.get(norm_math, [])
        if not positions:
            missing_surfaces.append(raw_surface)
            continue

        target_parts = [p for p in suffix.split("-") if len(p) >= 3] or [suffix]
        survived = False
        for m_start, m_end in positions:
            left_raw, right_raw = _sentence_slice_around(cand_masked, m_start, m_end)
            left_clean = _clean_prose_for_drift(left_raw, strip_ir_tags=True)
            right_clean = _clean_prose_for_drift(right_raw, strip_ir_tags=True)
            left_words = [w for w in re.findall(r"[A-Za-z]+", left_clean) if w.lower() != "ph"][-5:]
            right_words = [w for w in re.findall(r"[A-Za-z]+", right_clean) if w.lower() != "ph"][:5]
            window_words = left_words + right_words
            if all(any(_word_matches_qualifier(w, tp) for w in window_words) for tp in target_parts):
                survived = True
                break

        if not survived:
            missing_surfaces.append(raw_surface)

    if not missing_surfaces:
        return None

    return DriftAlert(
        code="MISSING_MATH_QUALIFIER",
        severity="high",
        detail=(
            f"Math-prefixed qualifier compound(s) from original missing or detached in candidate "
            f"({', '.join(missing_surfaces[:8])})."
        ),
        original_matches=missing_surfaces,
        candidate_matches=[],
    )


# 8) CONCEPT_SUBSTITUTION
# Tuple schema:
#   (rule_name, orig_pat, cand_pat, require_unnegated_cand, require_unnegated_orig, count_aware)
# `count_aware=True` compares multiset counts (`len(c_orig) < len(o_orig)` and `len(c_cand) > len(o_cand)`)
# so dense multi-sentence proof paragraphs never silently mask a predicate substitution.
_CONCEPT_SUBSTITUTION_RULES: tuple[
    tuple[str, re.Pattern[str], re.Pattern[str], bool, bool, bool], ...
] = (
    (
        "bound_to_exact_gap",
        re.compile(r"\b(?:variational(?:ly)?|upper\s+bounds?|lower\s+bounds?|quasiparticles?)\b", re.IGNORECASE),
        re.compile(r"\b(?:bulk\s+gaps?|spectral\s+gaps?|exact\s+gaps?|energy\s+gaps?)\b", re.IGNORECASE),
        False,
        False,
        False,
    ),
    (
        "multiplet_to_minima",
        re.compile(r"\b(?:multiplets?|manifolds?)\b|(?<!non-)(?<!non)\bdegenerate\b", re.IGNORECASE),
        re.compile(r"\b(?:minima|minimum|unique\s+ground\s+states?)\b", re.IGNORECASE),
        False,
        False,
        False,
    ),
    (
        "obstruction_to_existence",
        re.compile(
            r"\b(?:forbid(?:s|ding|den)?|forbade|exclud(?:e|es|ed|ing)|rules?\s+out|"
            r"preclud(?:e|es|ed|ing)|obstruct(?:s|ed|ing|ion)?|no\s+unique\s+gapped)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:guarantees?|ensures?|admits?\s+a\s+unique\s+gapped|exists?\s+a\s+unique\s+gapped)\b",
            re.IGNORECASE,
        ),
        True,
        False,
        False,
    ),
    (
        "sufficiency_to_necessity",
        re.compile(r"\bsufficient\b", re.IGNORECASE),
        re.compile(r"\bnecessar(?:y|ily)\b", re.IGNORECASE),
        False,
        False,
        False,
    ),
    (
        "necessity_to_sufficiency",
        re.compile(r"\bnecessar(?:y|ily)\b", re.IGNORECASE),
        re.compile(r"\bsufficient\b", re.IGNORECASE),
        False,
        False,
        False,
    ),
    # High-precision academic / mathematical predicate verbs (count-aware & inflection-safe)
    (
        "obstruction_weakened",
        re.compile(
            r"\b(?:forbid(?:s|ding|den)?|forbade|exclud(?:e|es|ed|ing|sion)|"
            r"preclud(?:e|es|ed|ing)|rul(?:e|es|ed|ing)\s+out|"
            r"prohibit(?:s|ed|ing|ion)?|obstruct(?:s|ed|ing|ion)?|incompatible\s+with)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:suppress(?:es|ed|ing|ion)?|disfavor(?:s|ed|ing)?|disfavour(?:s|ed|ing)?|"
            r"reduc(?:e|es|ed|ing)|weaken(?:s|ed|ing)?|discourag(?:e|es|ed|ing)|"
            r"inhibit(?:s|ed|ing)?|hinder(?:s|ed|ing)?|dampen(?:s|ed|ing)?|"
            r"mitigat(?:e|es|ed|ing)|diminish(?:es|ed|ing)?|limit(?:s|ed|ing)?|"
            r"restrict(?:s|ed|ing)?)\b",
            re.IGNORECASE,
        ),
        True,
        True,
        True,
    ),
    (
        "factorization_weakened",
        re.compile(
            r"\bfactor(?:s|ed|ing|iz(?:e|es|ed|ing|ation))?"
            r"(?:\s+(?:of\s+)?(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)|\s+[A-Za-z]+ly){0,2}\s+through\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:depend(?:s|ed|ing)?\s+on|pass(?:es|ed|ing)?\s+through|involv(?:e|es|ed|ing)|"
            r"go(?:es)?\s+through|went\s+through|proceed(?:s|ed|ing)?\s+through|"
            r"relat(?:e|es|ed|ing)\s+to|acts?\s+(?:via|through)|expressed\s+(?:via|through))\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "extension_weakened",
        re.compile(
            r"\bextend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}(?:\s+[A-Za-z]+ly){0,2}\s+to\b|"
            r"\bextension(?:\s+of\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+))?\s+to\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:map(?:s|ped|ping)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,3}(?:\s+[A-Za-z]+ly)?\s+(?:to|into)|"
            r"induc(?:e|es|ed|ing)|assign(?:s|ed|ing)?\s+to|"
            r"correspond(?:s|ed|ing)?\s+to|give(?:s|n)?\s+rise\s+to|yield(?:s|ed|ing)?|"
            r"lead(?:s|ing)?\s+to|led\s+to|defin(?:e|es|ed|ing)|acts?\s+on)\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "quasi_equivalence_substituted",
        re.compile(r"\bquasi[\s-]?equivalen(?:t|ce)\b", re.IGNORECASE),
        re.compile(
            r"\b(?:unitar(?:ily|y)\s+equivalen(?:t|ce)|isomorph(?:ic|ism)|similar(?:ity)?)\b|"
            r"(?<!quasi-)(?<!quasi )(?<!non-)\bequivalen(?:t|ce)\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "unitary_equivalence_substituted",
        re.compile(r"\bunitar(?:ily|y)\s+equivalen(?:t|ce)\b", re.IGNORECASE),
        re.compile(
            r"\b(?:quasi[\s-]?equivalen(?:t|ce)|isomorph(?:ic|ism)|similar(?:ity)?)\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "determination_weakened",
        re.compile(
            r"\b(?:"
            r"forc(?:e|es|ed|ing)"
            r"|(?<!gauge )(?<!gauge-)fix(?:es|ing)?"
            r"|(?:(?:is|are|was|were|be|been|being|remains?|stays?)\s+(?:[a-z]+ly\s+)?fixed|fixed\s+by)"
            r"|determin(?:e|es|ed|ing)"
            r"|enforc(?:e|es|ed|ing)"
            r"|compel(?:s|led|ling)"
            r"|dictat(?:e|es|ed|ing)"
            r"|pin(?:s|ned|ning)?\s+down"
            r")\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:favor(?:s|ed|ing)?|favour(?:s|ed|ing)?|suggest(?:s|ed|ing)?|"
            r"indicat(?:e|es|ed|ing)|tend(?:s|ed|ing)?\s+to|affect(?:s|ed|ing)?|"
            r"influenc(?:e|es|ed|ing)|bias(?:es|ed|ing)?|alter(?:s|ed|ing)?|"
            r"modif(?:y|ies|ied|ying)|encourag(?:e|es|ed|ing)|promot(?:e|es|ed|ing)|"
            r"prefer(?:s|red|ring)?|shap(?:e|es|ed|ing))\b",
            re.IGNORECASE,
        ),
        True,
        True,
        True,
    ),
    (
        "implication_weakened",
        re.compile(
            r"\b(?:guarante(?:e|es|ed|ing)|impl(?:y|ies|ied|ying|ication)|"
            r"entail(?:s|ed|ing|ment)?|ensur(?:e|es|ed|ing)|necessitat(?:e|es|ed|ing))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:suggest(?:s|ed|ing)?|indicat(?:e|es|ed|ing)|"
            r"support(?:s|ed|ing)?(?!\s+(?:in|on|within)\b)|hint(?:s|ed|ing)?\s+at|"
            r"point(?:s|ed|ing)?\s+to|favor(?:s|ed|ing)?|favour(?:s|ed|ing)?|"
            r"tend(?:s|ed|ing)?\s+to|plausibl[ey])\b",
            re.IGNORECASE,
        ),
        True,
        True,
        True,
    ),
    (
        "span_substituted",
        re.compile(r"(?<!-)\bspan(?:s|ned|ning)?\b", re.IGNORECASE),
        re.compile(
            r"\b(?:cover(?:s|ed|ing)?|generat(?:e|es|ed|ing)|l(?:ie|ies|ying)\s+in|lay\s+in|"
            r"contain(?:s|ed|ing)?\s+in|liv(?:e|es|ing)\s+in|belong(?:s|ed|ing)?\s+to|"
            r"resid(?:e|es|ed|ing)\s+in|sit(?:s|ting)?\s+in|embed(?:s|ded|ding)?\s+in|"
            r"subset\s+of)\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "convergence_weakened",
        re.compile(r"\bconverg(?:e|es|ed|ing|ence)\b", re.IGNORECASE),
        re.compile(
            r"\b(?:approach(?:es|ed|ing)?|approximat(?:e|es|ed|ing|ion)|"
            r"tend(?:s|ed|ing)?\s+toward|near(?:s|ed|ing)?|resembl(?:e|es|ed|ing)|"
            r"(?:is|are|stay(?:s|ed|ing)?)\s+close\s+to)\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "commutation_substituted",
        re.compile(r"(?<!anti-)(?<!non-)\bcommut(?:e|es|ed|ing|ation|ative)\b", re.IGNORECASE),
        re.compile(
            r"\b(?:preserv(?:e|es|ed|ing|ation)|stabiliz(?:e|es|ed|ing)|"
            r"(?:leav(?:e|es|ing)?|left)(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,4}\s+invariant|"
            r"respect(?:s|ed|ing)?|anti-?commut(?:e|es|ed|ing|ation)|"
            r"acts?\s+on|intertwin(?:e|es|ed|ing))\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "anticommutation_substituted",
        re.compile(r"\banti-?commut(?:e|es|ed|ing|ator|ation)\b", re.IGNORECASE),
        re.compile(
            r"(?<!anti-)(?<!non-)\bcommut(?:e|es|ed|ing|ator|ation)\b|"
            r"\b(?:preserv(?:e|es|ed|ing)|stabiliz(?:e|es|ed|ing))\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "annihilation_substituted",
        re.compile(r"\bannihilat(?:e|es|ed|ing|ion)\b", re.IGNORECASE),
        re.compile(
            r"\b(?:preserv(?:e|es|ed|ing)|stabiliz(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|"
            r"suppress(?:es|ed|ing)?|weaken(?:s|ed|ing)?|acts?\s+on|"
            r"alter(?:s|ed|ing)?|modif(?:y|ies|ied))\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "cancellation_weakened",
        re.compile(r"\bcancel(?:s|ed|led|ing|ling|lation|lations)?\b", re.IGNORECASE),
        re.compile(
            r"\b(?:suppress(?:es|ed|ing)?|reduc(?:e|es|ed|ing)|diminish(?:es|ed|ing)?|"
            r"weaken(?:s|ed|ing)?|compensat(?:e|es|ed|ing)|persist(?:s|ed|ing)?|"
            r"surviv(?:e|es|ed|ing)|adds?\s+up)\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "preservation_weakened",
        re.compile(
            r"\b(?:preserv(?:e|es|ed|ing|ation)|stabiliz(?:e|es|ed|ing)|"
            r"(?:leav(?:e|es|ing)?|left)(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,4}\s+invariant)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:break(?:s|ing)?|broke|broken|violat(?:e|es|ed|ing)|destabiliz(?:e|es|ed|ing)|"
            r"destroy(?:s|ed|ing)?|affect(?:s|ed|ing)?|influenc(?:e|es|ed|ing)|"
            r"favor(?:s|ed|ing)?|favour(?:s|ed|ing)?|alter(?:s|ed|ing)?|"
            r"modif(?:y|ies|ied)|approximately\s+preserv(?:e|es|ed|ing))\b",
            re.IGNORECASE,
        ),
        True,
        True,
        True,
    ),
    (
        "satisfaction_weakened",
        re.compile(r"\b(?:obey(?:s|ed|ing)?|satisf(?:y|ies|ied|ying)|fulfill(?:s|ed|ing)?)\b", re.IGNORECASE),
        re.compile(
            r"\b(?:approximat(?:e|es|ed|ing)|resembl(?:e|es|ed|ing)|violat(?:e|es|ed|ing)|"
            r"break(?:s|ing)?|contradict(?:s|ed|ing)?|tends?\s+to\s+(?:obey|satisfy))\b",
            re.IGNORECASE,
        ),
        True,
        True,
        True,
    ),
    (
        "support_locality_weakened",
        re.compile(
            r"\bsupported\s+(?:in|on|within)\b|"
            r"\bsupport\s+(?:lies?\s+in|is\s+contained\s+in|is\s+confined\s+to|in|on|within)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:localiz(?:ed|es|ing)\s+(?:near|around)|"
            r"concentrat(?:ed|es|ing)\s+(?:in|on|near|around)|"
            r"center(?:ed|s|ing)\s+(?:at|on|around)|associat(?:ed|es)\s+with|"
            r"acts?\s+(?:on|near)|liv(?:e|es|ing)\s+(?:on|near))\b",
            re.IGNORECASE,
        ),
        False,
        False,
        True,
    ),
    (
        "implementation_weakened",
        re.compile(r"\bimplement(?:s|ed|ing|ation)?\b", re.IGNORECASE),
        re.compile(
            r"\b(?:approximat(?:e|es|ed|ing)|model(?:s|ed|led|ing|ling)|describ(?:e|es|ed|ing)|"
            r"suggest(?:s|ed|ing)?|indicat(?:e|es|ed|ing)|mimic(?:s|ked|king)?|"
            r"emulat(?:e|es|ed|ing))\b",
            re.IGNORECASE,
        ),
        True,
        True,
        True,
    ),
)


def _collect_pattern_hits(
    prose: str,
    pat: re.Pattern[str],
    *,
    unnegated_only: bool = False,
    negated_only: bool = False,
) -> list[str]:
    if unnegated_only:
        return [
            _strip_internal_ph(m.group(0)).lower()
            for m in pat.finditer(prose)
            if not is_negated_in_clause(prose, m.start())
        ]
    if negated_only:
        return [
            _strip_internal_ph(m.group(0)).lower()
            for m in pat.finditer(prose)
            if is_negated_in_clause(prose, m.start())
        ]
    return [_strip_internal_ph(m.group(0)).lower() for m in pat.finditer(prose)]


def _check_concept_substitution(
    orig_prose: str,
    cand_prose: str,
    *,
    locked_predicates: list[dict[str, Any]] | None = None,
) -> DriftAlert | None:
    triggered: list[str] = []
    orig_matches: list[str] = []
    cand_matches: list[str] = []

    # Neutralize weak-negation idioms (`does not necessarily`) before checking sufficiency <-> necessity
    orig_no_weak = _WEAK_NEG_RE.sub(" ", orig_prose)
    cand_no_weak = _WEAK_NEG_RE.sub(" ", cand_prose)

    for (
        rule_name,
        orig_pat,
        cand_pat,
        require_unnegated_cand,
        require_unnegated_orig,
        count_aware,
    ) in _CONCEPT_SUBSTITUTION_RULES:
        scan_orig = (
            orig_no_weak
            if rule_name in ("sufficiency_to_necessity", "necessity_to_sufficiency")
            else orig_prose
        )
        scan_cand = (
            cand_no_weak
            if rule_name in ("sufficiency_to_necessity", "necessity_to_sufficiency")
            else cand_prose
        )

        if count_aware and require_unnegated_orig and require_unnegated_cand:
            # Polarity-partitioned count check: compares unnegated->unnegated and negated->negated
            # separately so contrastive negation stays zero-FP while negated precision-verb downgrades
            # (`does not forbid -> does not suppress`, `need not preserve -> need not affect`) are caught!
            matched_partitions: list[tuple[list[str], list[str]]] = []
            for is_neg in (False, True):
                o_part = _collect_pattern_hits(
                    scan_orig, orig_pat, unnegated_only=(not is_neg), negated_only=is_neg
                )
                if not o_part:
                    continue
                c_orig_part = _collect_pattern_hits(
                    scan_cand, orig_pat, unnegated_only=(not is_neg), negated_only=is_neg
                )
                if len(c_orig_part) >= len(o_part):
                    continue
                o_cand_part = _collect_pattern_hits(
                    scan_orig, cand_pat, unnegated_only=(not is_neg), negated_only=is_neg
                )
                c_cand_part = _collect_pattern_hits(
                    scan_cand, cand_pat, unnegated_only=(not is_neg), negated_only=is_neg
                )
                if len(c_cand_part) <= len(o_cand_part):
                    continue
                dropped_orig = list((Counter(o_part) - Counter(c_orig_part)).elements()) or o_part
                added_cand = list((Counter(c_cand_part) - Counter(o_cand_part)).elements()) or c_cand_part
                matched_partitions.append((dropped_orig, added_cand))
            if matched_partitions:
                triggered.append(rule_name)
                for dropped_orig, added_cand in matched_partitions:
                    orig_matches.extend(dropped_orig)
                    cand_matches.extend(added_cand)
            continue

        o_hits = _collect_pattern_hits(scan_orig, orig_pat, unnegated_only=require_unnegated_orig)
        if not o_hits:
            continue

        if count_aware:
            c_orig_hits = _collect_pattern_hits(scan_cand, orig_pat, unnegated_only=require_unnegated_orig)
            if len(c_orig_hits) >= len(o_hits):
                continue
            o_cand_hits = _collect_pattern_hits(scan_orig, cand_pat, unnegated_only=require_unnegated_cand)
            c_cand_hits = _collect_pattern_hits(scan_cand, cand_pat, unnegated_only=require_unnegated_cand)
            if len(c_cand_hits) <= len(o_cand_hits):
                continue
            dropped_orig = list((Counter(o_hits) - Counter(c_orig_hits)).elements()) or o_hits
            added_cand = list((Counter(c_cand_hits) - Counter(o_cand_hits)).elements()) or c_cand_hits
            triggered.append(rule_name)
            orig_matches.extend(dropped_orig)
            cand_matches.extend(added_cand)
        else:
            if orig_pat.search(scan_cand):
                continue
            if require_unnegated_cand:
                orig_already_has_cand = any(
                    not is_negated_in_clause(scan_orig, m.start())
                    for m in cand_pat.finditer(scan_orig)
                )
                if orig_already_has_cand:
                    continue
                c_hits = _collect_pattern_hits(scan_cand, cand_pat, unnegated_only=True)
            else:
                if cand_pat.search(scan_orig):
                    continue
                c_hits = _collect_pattern_hits(scan_cand, cand_pat, unnegated_only=False)

            if c_hits:
                triggered.append(rule_name)
                orig_matches.extend(o_hits)
                cand_matches.extend(c_hits)

    # Also enforce project-level `.asr-rules.yaml` `locked_predicates` `forbid_substitutes`
    for pred in locked_predicates or ():
        term = str(pred.get("term") or "").strip()
        forbid_subs = [str(s).strip() for s in (pred.get("forbid_substitutes") or []) if str(s).strip()]
        if not term or not forbid_subs:
            continue
        forms = list(pred.get("forms") or [])
        o_pat = compile_locked_predicate_pattern(term, forms=forms)
        o_hits = _collect_pattern_hits(orig_prose, o_pat)
        if not o_hits:
            continue
        c_orig_hits = _collect_pattern_hits(cand_prose, o_pat)
        if len(c_orig_hits) >= len(o_hits):
            continue
        sub_pats = [compile_locked_predicate_pattern(sub) for sub in forbid_subs]
        added_subs: list[str] = []
        for sp in sub_pats:
            o_sub = _collect_pattern_hits(orig_prose, sp)
            c_sub = _collect_pattern_hits(cand_prose, sp)
            if len(c_sub) > len(o_sub):
                added_subs.extend(list((Counter(c_sub) - Counter(o_sub)).elements()) or c_sub)
        if added_subs:
            triggered.append(f"project_predicate:{term}")
            orig_matches.extend(list((Counter(o_hits) - Counter(c_orig_hits)).elements()) or o_hits)
            cand_matches.extend(added_subs)

    if not triggered:
        return None

    return DriftAlert(
        code="CONCEPT_SUBSTITUTION",
        severity="high",
        detail=(
            f"High-precision physical concept or mathematical predicate replaced with conflicting substitute "
            f"({', '.join(triggered)})."
        ),
        original_matches=sorted(set(orig_matches)),
        candidate_matches=sorted(set(cand_matches)),
    )


# 9) ENTITY_BINDING_SHIFT (Math/Number cross-sentence + Citation/Ref claim & clause binding)
_CITE_REF_BINDING_STOPWORDS: frozenset[str] = frozenset(
    {
        "that",
        "this",
        "these",
        "those",
        "with",
        "from",
        "into",
        "have",
        "been",
        "were",
        "which",
        "where",
        "when",
        "while",
        "whereas",
        "such",
        "their",
        "there",
        "here",
        "then",
        "than",
        "only",
        "more",
        "most",
        "some",
        "each",
        "both",
        "very",
        "just",
        "thus",
        "hence",
        "therefore",
        "moreover",
        "furthermore",
        "however",
        "also",
        "note",
        "recall",
        "indeed",
        "namely",
        "specifically",
        "particular",
        "result",
        "results",
        "argument",
        "proof",
        "statement",
        "claim",
        "paper",
        "work",
        "study",
        "author",
        "authors",
        "shown",
        "show",
        "shows",
        "following",
        "follow",
        "follows",
        "using",
        "used",
        "establish",
        "establishes",
        "established",
        "prove",
        "proves",
        "proved",
        "proven",
        "yield",
        "yields",
        "give",
        "gives",
        "given",
        "building",
        "according",
        "compare",
        "details",
        "since",
        "because",
        "although",
        "though",
        "under",
        "over",
        "between",
        "through",
        "across",
        "within",
        "without",
        "about",
        "after",
        "before",
        "above",
        "below",
        "other",
        "same",
        "first",
        "second",
        "third",
        "finally",
        "respectively",
        "similarly",
        "analogously",
        "theorem",
        "theorems",
        "proposition",
        "propositions",
        "lemma",
        "lemmas",
        "corollary",
        "corollaries",
        "section",
        "sections",
        "equation",
        "equations",
        "figure",
        "figures",
        "appendix",
        "refs",
        "secs",
        "figs",
        "thms",
        "props",
        "lems",
        "cors",
        "defs",
    }
)
_CLAUSE_PRIMARY_SPLIT_RE = re.compile(
    r"[;:]\s+|(?:\s*(?:---|—)\s+)|,\s+(?:but|while|whereas|yet|although|though|since|because)\b\s*|\b(?:while|whereas)\b\s*",
    re.IGNORECASE,
)
# In Skeleton IR, bullet-opening `Heading: body` colons belong to a single claim and must not
# be blindly split on `:`; multi-citation finite-clause colons are handled in the secondary pass.
_CLAUSE_PRIMARY_SPLIT_SKEL_RE = re.compile(
    r";\s+|(?:\s*(?:---|—)\s+)|,\s+(?:but|while|whereas|yet|although|though|since|because)\b\s*|\b(?:while|whereas)\b\s*",
    re.IGNORECASE,
)
_CLAUSE_SUB_COMMA_SPLIT_RE = re.compile(
    r",\s+(?=(?:with|where|via|along\s+with|together\s+with|as\s+well\s+as|"
    r"followed\s+by|complemented\s+by|[a-z]{3,}ing)\b)",
    re.IGNORECASE,
)
_CLAUSE_SUB_LINKER_SPLIT_RE = re.compile(
    r"\s+(?:to\s+(?:establish|show|prove|obtain|derive|yield|deduce|construct|conclude|ensure|guarantee|verify|identify)|"
    r"whence|whereby|thereby|yielding|implying|giving|ensuring|showing|proving|establishing)\b\s*",
    re.IGNORECASE,
)
_ATTRIBUTION_LEADIN_RE = re.compile(
    r"^\s*(?:and\s+)?(?:by|from|following|per|as\s+(?:shown\s+)?in|see|cf\.?|"
    r"in\s+(?:ref\.?|refs\.?|sec\.?|secs\.?|section|eq\.?|eqs\.?|equation|fig\.?|figs\.?|figure|"
    r"app\.?|appendix|table|tab\.?|thm\.?|theorem|lem\.?|lemma|prop\.?|proposition|"
    r"def\.?|definition|cor\.?|corollary|<CITE_|<REF_|\\(?:cite|ref|eqref|cref|Cref|autoref)))\b",
    re.IGNORECASE,
)
# Unambiguous finite verbs / copulas / auxiliaries ONLY — deliberately excludes past-participle
# adjectives (`extended`, `fixed`, `derived`, `defined`, `required`, `obtained`) and noun homographs
# (`factors`, `scales`, `studies`, `needs`) that routinely appear in verbless bullet headings.
_FINITE_CLAUSE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|has|have|had|do|does|did|can|could|may|might|must|will|would|shall|should|"
    r"vanish(?:es)?|commut(?:e|es)|impl(?:y|ies)|satisf(?:y|ies)|prov(?:e|es)|yield(?:s)?|"
    r"forbid(?:s)?|forbade|preclud(?:e|es)|prevent(?:s)?|prohibit(?:s)?|exclud(?:e|es)|"
    r"requir(?:e|es)|depend(?:s)?|remain(?:s)?|becom(?:e|es)|admit(?:s)?|exhibit(?:s)?|"
    r"obey(?:s)?|converg(?:e|es)|diverg(?:e|es)|establish(?:es)?|demonstrat(?:e|es)|"
    r"obtain(?:s)?|deriv(?:e|es)|comput(?:e|es)|defin(?:e|es)|construct(?:s)?|consider(?:s)?|"
    r"analyz(?:e|es)|examin(?:e|es)|explor(?:e|es))\b",
    re.IGNORECASE,
)
_STANDALONE_PAREN_CITE_LEAD_RE = re.compile(
    r"^\(\s*(?:see|cf\.?|compare|also|for\s+(?:details|a\s+proof|proof|discussion)|details\s+in|"
    r"ref\.?|refs\.?|eq\.?|eqs\.?|fig\.?|figs\.?|sec\.?|secs\.?|"
    r"app\.?|appendix|lemma|lem\.?|thm\.?|theorem|prop\.?|proposition|cor\.?|corollary|"
    r"def\.?|definition|<CITE_|<REF_|\\(?:cite|ref|eqref|cref|Cref|autoref))",
    re.IGNORECASE,
)
_SKEL_SECTION_HEADER_RE = re.compile(
    r"^\s*\[(ROLE|TRANSITION|POINTS|CONDITIONS|CAVEATS|LOCKED_TERMS)\](.*)$",
    re.IGNORECASE,
)
_SKEL_HEADER_LINE_RE = re.compile(
    r"^\s*\[(?:ROLE|TRANSITION|POINTS|CONDITIONS|CAVEATS|LOCKED_TERMS)\]",
    re.IGNORECASE,
)


def _extract_sentence_math_num_anchors(
    sent: str,
    *,
    mask_numbers: bool = True,
) -> dict[str, str]:
    """Return `{canonical_anchor_key: raw_surface}` for math and number entities in `sent`."""
    m_res = mask_text(sent, mask_numbers=mask_numbers, preserve_comments=False)
    anchors: dict[str, str] = {}
    if m_res.total_placeholders > 0:
        for tok, raw in m_res.mapping.items():
            if tok.startswith(("<MATH_", "<DMATH_")):
                key = f"math:{_normalize_math(raw)}"
                anchors.setdefault(key, raw.strip())
            elif tok.startswith("<NUM_"):
                key = f"num:{_normalize_number(raw)}"
                anchors.setdefault(key, raw.strip())
    else:
        for tok in extract_placeholders(sent):
            if tok.startswith(("<MATH_", "<DMATH_", "<NUM_")):
                anchors.setdefault(tok, tok)
    return anchors


def _extract_raw_cite_ref_records(
    text: str,
    *,
    mask_numbers: bool = True,
) -> list[tuple[str, str, str]]:
    """Return `(pinpoint_id, base_id, raw_surface)` for all `<CITE_k>` and `<REF_k>` in `text`."""
    m_res = mask_text(text, mask_numbers=mask_numbers, preserve_comments=False)
    records: list[tuple[str, str, str]] = []
    for pm in PLACEHOLDER_RE.finditer(m_res.masked):
        tok = pm.group(0)
        raw = m_res.mapping.get(tok)
        if raw is not None:
            surf = raw.strip()
            if tok.startswith("<CITE_"):
                keys = _extract_cite_keys(raw)
                opt = _extract_cite_optional_arg(raw)
                for key in keys:
                    base_id = f"cite:{key}"
                    pin_id = f"cite:{key}[{opt}]" if (len(keys) == 1 and opt) else base_id
                    records.append((pin_id, base_id, surf))
            elif tok.startswith("<REF_"):
                for key in _extract_ref_keys(raw):
                    rid = f"ref:{key}"
                    records.append((rid, rid, surf))
        elif tok.startswith(("<CITE_", "<REF_")):
            # Preserve pre-masked `<CITE_k>`/`<REF_k>` tokens even if raw numbers also got masked
            records.append((tok, tok, tok))
    return records


def _extract_clause_anchor_weights(
    clause: str,
    *,
    mask_numbers: bool = True,
) -> dict[str, float]:
    """Return weighted claim signature (`math`/`num` weight=3.0, distinctive prose stems weight=1.0)."""
    weights: dict[str, float] = {}
    m_res = mask_text(clause, mask_numbers=mask_numbers, preserve_comments=False)
    for pm in PLACEHOLDER_RE.finditer(m_res.masked):
        tok = pm.group(0)
        raw = m_res.mapping.get(tok)
        if raw is not None:
            if tok.startswith(("<MATH_", "<DMATH_")):
                weights[f"math:{_normalize_math(raw)}"] = 3.0
            elif tok.startswith("<NUM_"):
                weights[f"num:{_normalize_number(raw)}"] = 3.0
        elif tok.startswith(("<MATH_", "<DMATH_", "<NUM_")):
            weights[tok] = 3.0

    prose = _clean_prose_for_drift(m_res.masked, strip_ir_tags=True)
    for acr in re.findall(r"\b[A-Z]{2,5}\b", prose):
        if acr != "PH" and acr not in _ACRONYM_STOP:
            weights[f"acr:{acr}"] = 1.5
    for word in re.findall(r"[A-Za-z]{4,}", prose):
        lw = word.lower()
        if lw == "ph" or lw in _CITE_REF_BINDING_STOPWORDS:
            continue
        stem = _qualifier_stem(lw)
        if len(stem) >= 3:
            weights[f"w:{stem}"] = 1.0
    return weights


def _weighted_anchor_sim(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    inter = sum(min(a[k], b[k]) for k in a.keys() & b.keys())
    union = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in a.keys() | b.keys())
    return (inter / union) if union > 0.0 else 0.0


def _coalesce_clause_parts(parts: list[str], *, mask_numbers: bool = True) -> list[str]:
    """Coalesce attribution-only lead-ins forward and non-substantive trailing co-citations backward."""
    cleaned = [p.strip() for p in parts if p and p.strip()]
    if len(cleaned) <= 1:
        return cleaned

    def _is_substantive(u_text: str) -> bool:
        w = _extract_clause_anchor_weights(u_text, mask_numbers=mask_numbers)
        has_math = any(k.startswith(("math:", "num:", "<MATH_", "<DMATH_", "<NUM_")) for k in w)
        acr_cnt = sum(1 for k in w if k.startswith("acr:"))
        stem_cnt = sum(1 for k in w if k.startswith("w:"))
        return has_math or (acr_cnt + stem_cnt) >= 2

    def _cr_ids(u_text: str) -> set[str]:
        return {pin_id for pin_id, _, _ in _extract_raw_cite_ref_records(u_text, mask_numbers=mask_numbers)}

    coalesced: list[str] = []
    i = 0
    n_parts = len(cleaned)
    while i < n_parts:
        cur = cleaned[i]
        if not _is_substantive(cur):
            is_leadin = bool(_ATTRIBUTION_LEADIN_RE.match(cur))
            if i + 1 < n_parts and (not coalesced or is_leadin):
                # Do not swallow a non-leadin clause carrying its own anchor & distinct citation
                # forward into a neighboring clause that owns a disjoint citation (e.g. `in systems~<CITE_2>, with ... <CITE_3>`).
                if not is_leadin:
                    cur_w = sum(_extract_clause_anchor_weights(cur, mask_numbers=mask_numbers).values())
                    cur_cr = _cr_ids(cur)
                    nxt_cr = _cr_ids(cleaned[i + 1])
                    if cur_w >= 1.0 and cur_cr and nxt_cr and cur_cr.isdisjoint(nxt_cr):
                        coalesced.append(cur)
                        i += 1
                        continue
                cleaned[i + 1] = f"{cur} {cleaned[i + 1]}".strip()
                i += 1
                continue
            if coalesced:
                # Likewise do not swallow a non-leadin anchored cited clause backward into a
                # preceding clause owning a disjoint citation (`... <CITE_1>; in systems~<CITE_2>, with ... <CITE_3>`).
                if not is_leadin:
                    cur_w = sum(_extract_clause_anchor_weights(cur, mask_numbers=mask_numbers).values())
                    cur_cr = _cr_ids(cur)
                    prev_cr = _cr_ids(coalesced[-1])
                    if cur_w >= 1.0 and cur_cr and prev_cr and cur_cr.isdisjoint(prev_cr):
                        coalesced.append(cur)
                        i += 1
                        continue
                coalesced[-1] = f"{coalesced[-1]} {cur}".strip()
                i += 1
                continue
        coalesced.append(cur)
        i += 1
    return [c for c in coalesced if c]


def _split_comma_and_clauses(masked_part: str) -> list[str]:
    """Split on `, and ` ONLY when it separates independent clauses (never Oxford-comma NP lists)."""
    out: list[str] = []
    start = 0
    for m in re.finditer(r",\s+and\b\s*", masked_part, re.IGNORECASE):
        left = masked_part[start : m.start()]
        seg = left.rsplit(",", 1)[-1]
        seg_prose = _clean_prose_for_drift(seg, strip_ir_tags=True)
        has_cr_left = bool(re.search(r"<(?:CITE|REF)_[1-9]\d*>", left))
        has_verb_seg = bool(_FINITE_CLAUSE_VERB_RE.search(seg_prose))
        has_clause_subj_seg = bool(
            re.search(r"\b(?:we|they|it|there|this|these|those)\b", seg_prose, re.IGNORECASE)
        )
        if has_cr_left or has_verb_seg or has_clause_subj_seg:
            chunk = left.strip()
            if chunk:
                out.append(chunk)
            start = m.end()
    tail = masked_part[start:].strip()
    if tail:
        out.append(tail)
    return out or [masked_part.strip()]


def _ends_with_near_cite_ref(masked_chunk: str) -> bool:
    """Return True if a CITE/REF placeholder sits near the end of `masked_chunk` (<=3 trailing words)."""
    last_end = -1
    for m in PLACEHOLDER_RE.finditer(masked_chunk):
        if m.group(0).startswith(("<CITE_", "<REF_")):
            last_end = m.end()
    if last_end < 0:
        return False
    tail = PLACEHOLDER_RE.sub(" ", masked_chunk[last_end:])
    return len(re.findall(r"[A-Za-z]{2,}", tail)) <= 3


def _is_standalone_paren_cite_sent(clause: str, *, mask_numbers: bool = True) -> bool:
    """Return True for short parenthetical citation-pointer sentences like `(See Lemma C.5 of <CITE_1>.)`."""
    s = clause.strip()
    if len(s) < 6 or not s.startswith("(") or not s.endswith(")"):
        return False
    if _scan_balanced(s, 0, "(", ")") != len(s):
        return False
    if not _STANDALONE_PAREN_CITE_LEAD_RE.match(s):
        return False
    m_res = mask_text(s, mask_numbers=mask_numbers, preserve_comments=False)
    if any(tok.startswith(("<MATH_", "<DMATH_")) for tok in extract_placeholders(m_res.masked)):
        return False
    if prose_word_count(m_res.masked) > 12:
        return False
    return bool(_extract_raw_cite_ref_records(s, mask_numbers=mask_numbers))


def _split_sentence_into_clauses(
    sent: str,
    *,
    mask_numbers: bool = True,
    is_skeleton: bool = False,
) -> list[str]:
    """Partition one sentence into substantive claim clauses while keeping co-cited refs unified."""
    m_res = mask_text(sent, mask_numbers=mask_numbers, preserve_comments=False)
    masked = m_res.masked

    primary_re = _CLAUSE_PRIMARY_SPLIT_SKEL_RE if is_skeleton else _CLAUSE_PRIMARY_SPLIT_RE
    raw_primary = [p.strip() for p in primary_re.split(masked) if p and p.strip()]
    raw_parts: list[str] = []
    for rp in raw_primary:
        raw_parts.extend(_split_comma_and_clauses(rp))
    if not raw_parts:
        raw_parts = [masked.strip()]

    def _chunk_cr_sets(chunks: list[str]) -> list[set[str]]:
        return [
            {pin_id for pin_id, _, _ in _extract_raw_cite_ref_records(u, mask_numbers=mask_numbers)}
            for u in chunks
        ]

    # Secondary splits ONLY when one chunk carries >=2 distinct CITE/REF tokens and splitting
    # separates citations into >=2 distinct substantive clauses.
    unmasked_parts: list[str] = []
    for part in raw_parts:
        cr_tokens = [
            tok for tok in extract_placeholders(part) if tok.startswith(("<CITE_", "<REF_"))
        ]
        if len(set(cr_tokens)) >= 2:
            # 1. Explicit participial/prepositional sub-clause comma boundary (`, with ...`, `, where ...`, `, <verb>ing ...`)
            sub_comma_chunks = [c.strip() for c in _CLAUSE_SUB_COMMA_SPLIT_RE.split(part) if c.strip()]
            if len(sub_comma_chunks) >= 2:
                unmasked_sc = [unmask_text(c, m_res.mapping, strict=False) for c in sub_comma_chunks]
                coalesced_sc = _coalesce_clause_parts(unmasked_sc, mask_numbers=mask_numbers)
                if len(coalesced_sc) >= 2:
                    sc_cr = _chunk_cr_sets(coalesced_sc)
                    sc_with_cr = [s for s in sc_cr if s]
                    if len(sc_with_cr) >= 2 and len(set().union(*sc_with_cr)) >= 2:
                        unmasked_parts.extend(coalesced_sc)
                        continue

            # 2. General comma boundary (`, `) separating independent cited clauses
            comma_chunks = [c.strip() for c in re.split(r",\s+", part) if c.strip()]
            if len(comma_chunks) >= 2:
                unmasked_commas = [unmask_text(c, m_res.mapping, strict=False) for c in comma_chunks]
                coalesced_commas = _coalesce_clause_parts(unmasked_commas, mask_numbers=mask_numbers)
                if len(coalesced_commas) >= 2:
                    cr_per_clause = _chunk_cr_sets(coalesced_commas)
                    clauses_with_cr = [s for s in cr_per_clause if s]
                    if len(clauses_with_cr) >= 2 and len(set().union(*clauses_with_cr)) >= 2:
                        unmasked_parts.extend(coalesced_commas)
                        continue

            # 3. Bare ` and ` ONLY when it separates >=2 distinct citations across real clause boundaries
            # (never hijacking internal noun-phrase coordination like `local algebras and superselection sectors`)
            sub_chunks = [c.strip() for c in re.split(r"\s+\band\b\s+", part, flags=re.IGNORECASE) if c.strip()]
            if len(sub_chunks) >= 2:
                unmasked_subs = [unmask_text(c, m_res.mapping, strict=False) for c in sub_chunks]
                sub_weights = [
                    sum(_extract_clause_anchor_weights(u, mask_numbers=mask_numbers).values())
                    for u in unmasked_subs
                ]
                sub_cr = _chunk_cr_sets(unmasked_subs)
                sub_with_cr = [s for s in sub_cr if s]
                if (
                    all(w >= 3.0 for w in sub_weights)
                    and len(sub_with_cr) >= 2
                    and len(set().union(*sub_with_cr)) >= 2
                ):
                    finite_cr_chunks = sum(
                        1
                        for u, s in zip(unmasked_subs, sub_cr)
                        if s and _FINITE_CLAUSE_VERB_RE.search(_clean_prose_for_drift(u, strip_ir_tags=True))
                    )
                    near_end_pre_and = any(
                        _ends_with_near_cite_ref(mc)
                        for mc, s in zip(sub_chunks[:-1], sub_cr[:-1])
                        if s
                    )
                    if finite_cr_chunks >= 2 or near_end_pre_and:
                        unmasked_parts.extend(unmasked_subs)
                        continue

            # 4. Explicit purpose / consequence linkers (`to establish`, `whence`, `yielding`, ...)
            linker_chunks = [c.strip() for c in _CLAUSE_SUB_LINKER_SPLIT_RE.split(part) if c.strip()]
            if len(linker_chunks) >= 2:
                unmasked_linkers = [unmask_text(c, m_res.mapping, strict=False) for c in linker_chunks]
                coalesced_linkers = _coalesce_clause_parts(unmasked_linkers, mask_numbers=mask_numbers)
                if len(coalesced_linkers) >= 2:
                    cr_per_l = _chunk_cr_sets(coalesced_linkers)
                    l_with_cr = [s for s in cr_per_l if s]
                    if len(l_with_cr) >= 2 and len(set().union(*l_with_cr)) >= 2:
                        unmasked_parts.extend(coalesced_linkers)
                        continue

            # 5. In Skeleton IR only, allow splitting on `:` ONLY when BOTH sides are full finite-verb
            # clauses carrying distinct citations (never splitting bullet-opening `Heading: body`)
            if is_skeleton:
                colon_chunks = [c.strip() for c in re.split(r":\s+", part) if c.strip()]
                if len(colon_chunks) >= 2:
                    unmasked_col = [unmask_text(c, m_res.mapping, strict=False) for c in colon_chunks]
                    col_weights = [
                        sum(_extract_clause_anchor_weights(u, mask_numbers=mask_numbers).values())
                        for u in unmasked_col
                    ]
                    col_cr = _chunk_cr_sets(unmasked_col)
                    col_with_cr = [s for s in col_cr if s]
                    finite_col = sum(
                        1
                        for u, s in zip(unmasked_col, col_cr)
                        if s and _FINITE_CLAUSE_VERB_RE.search(_clean_prose_for_drift(u, strip_ir_tags=True))
                    )
                    if (
                        all(w >= 3.0 for w in col_weights)
                        and len(col_with_cr) >= 2
                        and len(set().union(*col_with_cr)) >= 2
                        and finite_col >= 2
                    ):
                        unmasked_parts.extend(unmasked_col)
                        continue
        unmasked_parts.append(unmask_text(part, m_res.mapping, strict=False).strip())

    return _coalesce_clause_parts(unmasked_parts, mask_numbers=mask_numbers)


def _split_claim_clauses(
    text: str,
    *,
    is_skeleton: bool = False,
    points_only: bool = False,
    mask_numbers: bool = True,
) -> list[str]:
    """Split prose or Skeleton IR into atomic claim clauses for citation/ref binding checks."""
    norm = _normalize_newlines(text).strip()
    if not norm:
        return []

    def _append_sentence_clauses(target: list[str], sent: str, *, skel: bool) -> None:
        sent_clauses = _split_sentence_into_clauses(sent, mask_numbers=mask_numbers, is_skeleton=skel)
        if (
            target
            and len(sent_clauses) == 1
            and _is_standalone_paren_cite_sent(sent_clauses[0], mask_numbers=mask_numbers)
        ):
            target[-1] = f"{target[-1]} {sent_clauses[0]}".strip()
        else:
            target.extend(sent_clauses)

    if is_skeleton:
        cleaned, _ = extract_locked_terms(norm)
        has_points_header = bool(re.search(r"(?im)^\s*\[POINTS\]", cleaned))
        cur_sec: str | None = None
        sec_lines: list[tuple[str | None, str]] = []
        for raw_ln in cleaned.splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            hm = _SKEL_SECTION_HEADER_RE.match(s)
            if hm:
                cur_sec = hm.group(1).upper()
                rest = hm.group(2).strip()
                if not rest:
                    continue
                s = rest
            if cur_sec in ("ROLE", "LOCKED_TERMS"):
                continue
            s = IR_TAG_RE.sub("", s).strip()
            s = re.sub(r"^[-*•]\s+", "", s).strip()
            if s:
                sec_lines.append((cur_sec, s))

        # Collect citation/ref IDs owned by `[POINTS]` so `[TRANSITION]` lines carrying exclusive
        # citations remain protected against swaps while citation-less / echoed `[TRANSITION]`,
        # `[CONDITIONS]`, and `[CAVEATS]` lines never compete with `[POINTS]` claims.
        points_cr_ids: set[str] = set()
        if points_only and has_points_header:
            for sec, s in sec_lines:
                if sec == "POINTS":
                    points_cr_ids.update(
                        pin_id for pin_id, _, _ in _extract_raw_cite_ref_records(s, mask_numbers=mask_numbers)
                    )

        clauses: list[str] = []
        for sec, s in sec_lines:
            if points_only:
                if sec in ("CONDITIONS", "CAVEATS"):
                    continue
                if sec == "TRANSITION":
                    trans_ids = {
                        pin_id for pin_id, _, _ in _extract_raw_cite_ref_records(s, mask_numbers=mask_numbers)
                    }
                    if not trans_ids or (has_points_header and trans_ids.issubset(points_cr_ids)):
                        continue
                elif has_points_header and sec != "POINTS":
                    continue
            elif sec in ("TRANSITION", "CONDITIONS", "CAVEATS"):
                # In `check_skeleton_drift` (`cand_is_skeleton=True`), only keep non-`[POINTS]`
                # bullets that actually carry a citation/ref so detached citations floated into
                # `[CONDITIONS]` are caught without letting prose-only condition bullets compete.
                if not _extract_raw_cite_ref_records(s, mask_numbers=mask_numbers):
                    continue
            for sent in _split_raw_sentences(s, mask_numbers=mask_numbers):
                _append_sentence_clauses(clauses, sent, skel=True)
        return clauses

    clauses = []
    for sent in _split_raw_sentences(norm, mask_numbers=mask_numbers):
        _append_sentence_clauses(clauses, sent, skel=False)
    return clauses


def _resolve_cite_ref_id_mode(
    orig_raw: str,
    cand_raw: str,
    *,
    mask_numbers: bool = True,
) -> set[str]:
    """Return pinpoint IDs that should be tracked distinctly (preserving same-key theorem pinpoints)."""
    o_recs = _extract_raw_cite_ref_records(orig_raw, mask_numbers=mask_numbers)
    c_recs = _extract_raw_cite_ref_records(cand_raw, mask_numbers=mask_numbers)
    o_pins_by_base: dict[str, set[str]] = {}
    for pin_id, base_id, _ in o_recs:
        o_pins_by_base.setdefault(base_id, set()).add(pin_id)
    c_pin_set = {pin_id for pin_id, _, _ in c_recs}
    distinct_pins: set[str] = set()
    for base_id, pins in o_pins_by_base.items():
        if len(pins) >= 2:
            distinct_pins.update(pins)
        else:
            only_pin = next(iter(pins))
            if only_pin != base_id and only_pin in c_pin_set:
                distinct_pins.add(only_pin)
    return distinct_pins


def _check_citation_ref_binding(
    orig_raw: str,
    cand_raw: str,
    *,
    orig_is_skeleton: bool = False,
    cand_is_skeleton: bool = False,
    mask_numbers: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    """Detect cross-sentence, intra-sentence clause, and sliding citation/ref misbindings."""
    orig_clauses = _split_claim_clauses(
        orig_raw,
        is_skeleton=orig_is_skeleton,
        points_only=orig_is_skeleton,
        mask_numbers=mask_numbers,
    )
    cand_clauses = _split_claim_clauses(
        cand_raw,
        is_skeleton=cand_is_skeleton,
        points_only=False,
        mask_numbers=mask_numbers,
    )
    if len(orig_clauses) < 2 or len(cand_clauses) < 2:
        return [], [], []

    pinpoint_ids = _resolve_cite_ref_id_mode(orig_raw, cand_raw, mask_numbers=mask_numbers)

    def _clause_cr_map(clause: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for pin_id, base_id, surf in _extract_raw_cite_ref_records(clause, mask_numbers=mask_numbers):
            cid = pin_id if pin_id in pinpoint_ids else base_id
            out.setdefault(cid, surf)
        return out

    orig_sigs = [_extract_clause_anchor_weights(c, mask_numbers=mask_numbers) for c in orig_clauses]
    cand_sigs = [_extract_clause_anchor_weights(c, mask_numbers=mask_numbers) for c in cand_clauses]

    orig_owners: dict[str, set[int]] = {}
    cand_owners: dict[str, set[int]] = {}
    cr_surface: dict[str, str] = {}
    for i, clause in enumerate(orig_clauses):
        for cid, surf in _clause_cr_map(clause).items():
            orig_owners.setdefault(cid, set()).add(i)
            cr_surface.setdefault(cid, surf)
    for a, clause in enumerate(cand_clauses):
        for cid, surf in _clause_cr_map(clause).items():
            cand_owners.setdefault(cid, set()).add(a)
            cr_surface.setdefault(cid, surf)

    # Track single-occurrence exclusive citations/refs AND multi-occurrence repeated citations/refs
    exclusive_cr: list[tuple[str, int, int]] = []
    repeated_cr: list[tuple[str, set[int], set[int]]] = []
    for cid, o_set in orig_owners.items():
        c_set = cand_owners.get(cid)
        if not c_set:
            continue
        if len(o_set) == 1 and len(c_set) == 1:
            exclusive_cr.append((cid, next(iter(o_set)), next(iter(c_set))))
        elif len(o_set) >= 1 and len(c_set) >= 1:
            repeated_cr.append((cid, o_set, c_set))

    if not exclusive_cr and not repeated_cr:
        return [], [], []

    # Precompute clause-to-clause similarity matrix `sim[a][i] = sim(cand[a], orig[i])`
    sim_co: list[list[float]] = [
        [_weighted_anchor_sim(cand_sigs[a], orig_sigs[i]) for i in range(len(orig_clauses))]
        for a in range(len(cand_clauses))
    ]

    findings: list[str] = []
    orig_matches: list[str] = []
    cand_matches: list[str] = []
    flagged_cids: set[str] = set()

    # 1. Pairwise citation/ref swap (cross-sentence OR intra-sentence clauses), including
    # discriminative-residual comparison for clauses sharing the same mathematical symbols
    for idx1 in range(len(exclusive_cr)):
        cid1, o1, c1 = exclusive_cr[idx1]
        for idx2 in range(idx1 + 1, len(exclusive_cr)):
            cid2, o2, c2 = exclusive_cr[idx2]
            if o1 == o2 or c1 == c2:
                continue
            w1 = sum(orig_sigs[o1].values())
            w2 = sum(orig_sigs[o2].values())
            if w1 < 2.0 or w2 < 2.0:
                continue
            orig_pair_sim = _weighted_anchor_sim(orig_sigs[o1], orig_sigs[o2])
            is_swap = False
            if orig_pair_sim < 0.65:
                kept1 = sim_co[c1][o1]
                swap1 = sim_co[c1][o2]
                kept2 = sim_co[c2][o2]
                swap2 = sim_co[c2][o1]
                if (
                    swap1 >= 0.25
                    and swap2 >= 0.25
                    and swap1 > kept1 + 0.12
                    and swap2 > kept2 + 0.12
                ):
                    is_swap = True

            if not is_swap and orig_pair_sim >= 0.50:
                # Two clauses share heavy math/context anchors (e.g. same objects $\omega, \pi, \mathcal{A}$
                # with different predicates `irreducible` vs `faithful`): compare non-shared residuals.
                shared_keys = orig_sigs[o1].keys() & orig_sigs[o2].keys()
                d_o1 = {k: v for k, v in orig_sigs[o1].items() if k not in shared_keys}
                d_o2 = {k: v for k, v in orig_sigs[o2].items() if k not in shared_keys}
                if sum(d_o1.values()) >= 1.0 and sum(d_o2.values()) >= 1.0:
                    d_c1 = {k: v for k, v in cand_sigs[c1].items() if k not in shared_keys}
                    d_c2 = {k: v for k, v in cand_sigs[c2].items() if k not in shared_keys}
                    d_kept1 = _weighted_anchor_sim(d_c1, d_o1)
                    d_swap1 = _weighted_anchor_sim(d_c1, d_o2)
                    d_kept2 = _weighted_anchor_sim(d_c2, d_o2)
                    d_swap2 = _weighted_anchor_sim(d_c2, d_o1)
                    if (
                        d_swap1 >= 0.50
                        and d_swap2 >= 0.50
                        and d_swap1 >= d_kept1 + 0.35
                        and d_swap2 >= d_kept2 + 0.35
                    ):
                        is_swap = True

            if is_swap:
                s1 = cr_surface[cid1]
                s2 = cr_surface[cid2]
                findings.append(f"citation/ref swap: {s1} <-> {s2}")
                orig_matches.extend([s1, s2])
                cand_matches.extend([s1, s2])
                flagged_cids.add(cid1)
                flagged_cids.add(cid2)

    # 2. Single citation/ref sliding onto a different claim clause (or detached into bare skeleton bullet)
    for cid, o_idx, c_idx in exclusive_cr:
        if cid in flagged_cids:
            continue
        if sum(orig_sigs[o_idx].values()) < 2.0:
            continue
        best_c_for_o = max(range(len(cand_clauses)), key=lambda b: sim_co[b][o_idx])
        kept_sim = sim_co[c_idx][o_idx]
        orig_survived_sim = sim_co[best_c_for_o][o_idx]

        # Catch detached/floated citations in Skeleton IR (e.g. `\cite` moved into bare `[CONDITIONS]` bullet)
        if (
            cand_is_skeleton
            and not orig_is_skeleton
            and sum(cand_sigs[c_idx].values()) < 2.0
            and best_c_for_o != c_idx
            and kept_sim < 0.10
            and orig_survived_sim >= 0.45
        ):
            surf = cr_surface[cid]
            findings.append(
                f"citation/ref detached: {surf} separated from claim #{o_idx + 1}"
            )
            orig_matches.append(surf)
            cand_matches.append(surf)
            flagged_cids.add(cid)
            continue

        if sum(cand_sigs[c_idx].values()) < 2.0:
            continue
        best_o_for_c = max(range(len(orig_clauses)), key=lambda j: sim_co[c_idx][j])
        if best_o_for_c == o_idx or best_c_for_o == c_idx:
            continue
        other_claim_sim = sim_co[c_idx][best_o_for_c]
        if (
            other_claim_sim >= 0.28
            and orig_survived_sim >= 0.28
            and other_claim_sim >= kept_sim + 0.15
            and orig_survived_sim >= kept_sim + 0.15
        ):
            surf = cr_surface[cid]
            findings.append(
                f"citation/ref misbound: {surf} moved from claim #{o_idx + 1} to claim #{best_o_for_c + 1}"
            )
            orig_matches.append(surf)
            cand_matches.append(surf)
            flagged_cids.add(cid)

    # 3. Repeated same-key citations/refs: max-weight bipartite occurrence matching catches sliding/swaps
    for cid, o_set, c_set in repeated_cr:
        if cid in flagged_cids:
            continue
        o_list = sorted(o_set)
        c_list = sorted(c_set)
        pairs: list[tuple[int, int]] = []
        if len(o_list) <= 6 and len(c_list) <= 6:
            if len(o_list) <= len(c_list):
                best_score = -1.0
                best_perm: tuple[int, ...] = ()
                for perm in itertools.permutations(c_list, len(o_list)):
                    sc = sum(sim_co[c_i][o_i] for o_i, c_i in zip(o_list, perm))
                    if sc > best_score:
                        best_score = sc
                        best_perm = perm
                pairs = list(zip(o_list, best_perm))
            else:
                best_score = -1.0
                best_perm = ()
                for perm in itertools.permutations(o_list, len(c_list)):
                    sc = sum(sim_co[c_i][o_i] for o_i, c_i in zip(perm, c_list))
                    if sc > best_score:
                        best_score = sc
                        best_perm = perm
                pairs = list(zip(best_perm, c_list))
        else:
            used_o: set[int] = set()
            used_c: set[int] = set()
            all_edges = sorted(
                ((sim_co[c_i][o_i], o_i, c_i) for o_i in o_list for c_i in c_list),
                reverse=True,
            )
            for _sc, o_i, c_i in all_edges:
                if o_i not in used_o and c_i not in used_c:
                    used_o.add(o_i)
                    used_c.add(c_i)
                    pairs.append((o_i, c_i))

        for o_idx, c_idx in pairs:
            if sum(orig_sigs[o_idx].values()) < 2.0 or sum(cand_sigs[c_idx].values()) < 2.0:
                continue
            best_o_for_c = max(range(len(orig_clauses)), key=lambda j: sim_co[c_idx][j])
            best_c_for_o = max(range(len(cand_clauses)), key=lambda b: sim_co[b][o_idx])
            if best_o_for_c in o_set or best_c_for_o in c_set:
                continue
            kept_sim = sim_co[c_idx][o_idx]
            other_claim_sim = sim_co[c_idx][best_o_for_c]
            orig_survived_sim = sim_co[best_c_for_o][o_idx]
            if (
                other_claim_sim >= 0.28
                and orig_survived_sim >= 0.28
                and other_claim_sim >= kept_sim + 0.15
                and orig_survived_sim >= kept_sim + 0.15
            ):
                surf = cr_surface[cid]
                findings.append(
                    f"citation/ref misbound: {surf} moved from claim #{o_idx + 1} to claim #{best_o_for_c + 1}"
                )
                orig_matches.append(surf)
                cand_matches.append(surf)
                flagged_cids.add(cid)
                break

    return findings, orig_matches, cand_matches


def _check_entity_binding_shift(
    orig_raw: str,
    cand_raw: str,
    *,
    mask_numbers: bool = True,
    include_math_num: bool = True,
    orig_is_skeleton: bool = False,
    cand_is_skeleton: bool = False,
) -> DriftAlert | None:
    swapped_pairs: list[str] = []
    orig_matches: list[str] = []
    cand_matches: list[str] = []

    if include_math_num and not orig_is_skeleton and not cand_is_skeleton:
        orig_sents = _split_raw_sentences(orig_raw, mask_numbers=mask_numbers)
        cand_sents = _split_raw_sentences(cand_raw, mask_numbers=mask_numbers)
        if len(orig_sents) >= 2 and len(cand_sents) >= 2:
            anchor_surface: dict[str, str] = {}
            orig_sent_anchors: list[set[str]] = []
            for sent in orig_sents:
                amap = _extract_sentence_math_num_anchors(sent, mask_numbers=mask_numbers)
                for k, surf in amap.items():
                    anchor_surface.setdefault(k, surf)
                orig_sent_anchors.append(set(amap.keys()))

            anchor_owners: dict[str, set[int]] = {}
            for s_idx, ancs in enumerate(orig_sent_anchors):
                for anc in ancs:
                    anchor_owners.setdefault(anc, set()).add(s_idx)

            exclusive_owner: dict[str, int] = {
                anc: next(iter(owners))
                for anc, owners in anchor_owners.items()
                if len(owners) == 1
            }
            orig_exclusives: dict[int, set[str]] = {}
            for anc, owner_idx in exclusive_owner.items():
                orig_exclusives.setdefault(owner_idx, set()).add(anc)

            qualified_orig_sents = {i for i, ancs in orig_exclusives.items() if len(ancs) >= 2}
            if len(qualified_orig_sents) >= 2:
                cand_sent_anchors: list[set[str]] = []
                cand_anchor_sents: dict[str, set[int]] = {}
                for c_idx, sent in enumerate(cand_sents):
                    amap = _extract_sentence_math_num_anchors(sent, mask_numbers=mask_numbers)
                    aset = set(amap.keys())
                    cand_sent_anchors.append(aset)
                    for anc in aset:
                        cand_anchor_sents.setdefault(anc, set()).add(c_idx)

                for c_idx, c_ancs in enumerate(cand_sent_anchors):
                    by_owner: dict[int, set[str]] = {}
                    for anc in c_ancs:
                        owner = exclusive_owner.get(anc)
                        if owner is not None:
                            by_owner.setdefault(owner, set()).add(anc)
                    if len(by_owner) < 2:
                        continue

                    for owner_i, present_i in by_owner.items():
                        if owner_i not in qualified_orig_sents:
                            continue
                        full_i = orig_exclusives[owner_i]
                        if len(present_i) >= len(full_i):
                            continue
                        separated_i = [
                            rem
                            for rem in sorted(full_i - present_i)
                            if bool(cand_anchor_sents.get(rem, set()) - {c_idx})
                        ]
                        if not separated_i:
                            continue

                        other_owners = sorted(o for o in by_owner if o != owner_i)
                        other_ancs = [
                            anchor_surface[a]
                            for o in other_owners
                            for a in sorted(by_owner[o])
                        ]
                        present_i_surf = [anchor_surface[a] for a in sorted(present_i)]
                        separated_i_surf = [anchor_surface[a] for a in separated_i]

                        swapped_pairs.append(
                            f"C{c_idx + 1} mixes S{owner_i + 1}({', '.join(present_i_surf)}) "
                            f"with {', '.join(f'S{o + 1}' for o in other_owners)}({', '.join(other_ancs)}) "
                            f"while separating {', '.join(separated_i_surf)}"
                        )
                        orig_matches.extend(present_i_surf)
                        orig_matches.extend(separated_i_surf)
                        cand_matches.extend(present_i_surf)
                        cand_matches.extend(other_ancs)

    cr_findings, cr_orig, cr_cand = _check_citation_ref_binding(
        orig_raw,
        cand_raw,
        orig_is_skeleton=orig_is_skeleton,
        cand_is_skeleton=cand_is_skeleton,
        mask_numbers=mask_numbers,
    )
    swapped_pairs.extend(cr_findings)
    orig_matches.extend(cr_orig)
    cand_matches.extend(cr_cand)

    if not swapped_pairs:
        return None

    return DriftAlert(
        code="ENTITY_BINDING_SHIFT",
        severity="high",
        detail=(
            f"Entity or citation/reference claim binding shifted "
            f"({'; '.join(swapped_pairs[:4])})."
        ),
        original_matches=sorted(set(orig_matches)),
        candidate_matches=sorted(set(cand_matches)),
    )


# 10) PAREN_PATCH_REGRESSION
_CITE_REF_PAREN_BOILERPLATE_RE = re.compile(
    r"(?:<(?:CITE|REF)_[1-9]\d*>|"
    r"\b(?:see|cf|e\.g|i\.e|also|and|or|in|of|from|Eqs?|Figs?|Refs?|Secs?|Apps?|Tabs?|"
    r"Tables?|Section|Sections|Appendix|Appendices|Figure|Figures|Equation|Equations|"
    r"Reference|References)\b\.?|"
    r"[\s,;:.~/-]+)",
    re.IGNORECASE,
)
_PAREN_MATH_COND_RE = re.compile(
    r"\\(?:mid|le|leq|leqslant|ge|geq|geqslant|neq|ne|equiv|in)(?![A-Za-z])|"
    r"<=|>=|!=|[≤≥≠∈≡]|"
    r"(?<!\\left)(?<!<)<(?![<=-])|"
    r"(?<!\\right)(?<![>-])>(?!>)|"
    r"="
)
_PAREN_COND_CUE_RE = re.compile(
    r"\b(?:assuming|whenever|unless|provided\s+that)\b|"
    r"\bprovided\b(?!\s+(?:by|in|on|at|for|with|to|from|as|into)\b)",
    re.IGNORECASE,
)


def _is_cite_or_ref_paren(inner_masked: str) -> bool:
    if not re.search(r"<(?:CITE|REF)_[1-9]\d*>", inner_masked):
        return False
    return _CITE_REF_PAREN_BOILERPLATE_RE.sub("", inner_masked) == ""


def _extract_premise_patch_parens(mask_res: MaskResult) -> list[str]:
    """Return unmasked non-citation/non-ref parentheticals containing >=6 prose words, a math condition, or a condition cue."""
    masked = mask_res.masked
    patches: list[str] = []
    i = 0
    n = len(masked)
    while i < n:
        if masked[i] == "(":
            end = _scan_balanced(masked, i, "(", ")")
            if end is not None:
                inner = masked[i + 1 : end - 1]
                if not _is_cite_or_ref_paren(inner):
                    is_patch = False
                    if prose_word_count(inner) >= 6:
                        is_patch = True
                    else:
                        for pm in PLACEHOLDER_RE.finditer(inner):
                            tok = pm.group(0)
                            if tok.startswith(("<MATH_", "<DMATH_")) and tok in mask_res.mapping:
                                raw_inner = _extract_math_interior(mask_res.mapping[tok])
                                clean_inner = _LABEL_IN_MATH_RE.sub(" ", _TEXT_IN_MATH_RE.sub(" ", raw_inner))
                                if _PAREN_MATH_COND_RE.search(clean_inner):
                                    is_patch = True
                                    break
                        if not is_patch:
                            inner_prose = _clean_prose_for_drift(inner, strip_ir_tags=True)
                            if _PAREN_COND_CUE_RE.search(inner_prose):
                                is_patch = True
                    if is_patch:
                        unmasked = unmask_text(inner, mask_res.mapping, strict=False).strip()
                        patches.append(f"({unmasked})")
                i = end
                continue
        i += 1
    return patches


def _check_paren_patch_regression(orig_res: MaskResult, cand_res: MaskResult) -> DriftAlert | None:
    orig_patches = _extract_premise_patch_parens(orig_res)
    cand_patches = _extract_premise_patch_parens(cand_res)
    if len(cand_patches) <= len(orig_patches):
        return None
    return DriftAlert(
        code="PAREN_PATCH_REGRESSION",
        severity="medium",
        detail=(
            f"Candidate introduces extra parenthetical premise/condition patch(es) "
            f"({len(orig_patches)}->{len(cand_patches)}); weave premises into prose or redraft instead."
        ),
        original_matches=orig_patches[:5],
        candidate_matches=cand_patches[:5],
    )


# 11) DROPPED_TERM_GLOSS (Author Inline Term-Gloss Conservation)
@dataclass
class TermGloss:
    """Author-written inline term definition/gloss extracted from source text."""

    term: str
    gloss: str
    pattern: str  # "paren" | "appositive" | "by_mean" | "defined_as"
    core_stems: list[str]
    span: tuple[int, int]


_GLOSS_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as",
        "into", "onto", "upon", "over", "under", "between", "among", "through", "across",
        "within", "without", "about", "after", "before", "during", "since", "until", "via",
        "and", "or", "nor", "but", "yet", "so", "if", "then", "than", "that", "which",
        "who", "whom", "whose", "where", "when", "while", "whereas", "although", "though",
        "because", "whether", "this", "these", "those", "it", "its", "they", "their", "them",
        "we", "our", "us", "one", "ones", "all", "every", "each", "any", "some", "no", "not",
        "non", "such", "same", "other", "another", "both", "either", "neither", "only", "just",
        "also", "even", "still", "very", "more", "most", "less", "least", "much", "many",
        "be", "is", "am", "are", "was", "were", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "done",
        "can", "could", "may", "might", "must", "shall", "should", "will", "would",
        "here", "there", "now", "thus", "hence", "therefore",
        "ie", "eg", "cf", "vs", "etc", "ph",
        "namely", "meaning", "means", "meant", "defined", "define", "defines", "defining",
        "called", "termed", "known", "referred", "refers", "refer", "denotes", "denote",
        "denoting", "equivalently", "roughly", "informally", "simply", "precisely",
        "specifically", "literally", "often", "usually", "always", "having",
    }
)

_GLOSS_NON_TERM_VERBS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
        "show", "shows", "showed", "shown", "prove", "proves", "proved", "proven",
        "find", "finds", "found", "obtain", "obtains", "obtained", "yield", "yields",
        "yielded", "give", "gives", "gave", "given", "use", "uses", "used", "using",
        "consider", "considers", "considered", "assume", "assumes", "assumed",
        "suppose", "note", "notes", "noted", "see", "seen", "hold", "holds", "held",
        "satisfy", "satisfies", "satisfied", "obey", "obeys", "obeyed", "add", "adds",
        "require", "requires", "required", "imply", "implies", "implied",
        "describe", "describes", "described", "write", "writes", "written",
    }
)

_NON_GLOSS_PAREN_PREFIX_RE = re.compile(
    r"^(?:<(?:CITE|REF)_[1-9]\d*>|"
    r"(?:see|cf\.?|compare|ref\.?|refs\.?|eq\.?|eqs\.?|fig\.?|figs\.?|"
    r"sec\.?|secs\.?|app\.?|appendix|table|tab\.?|sm\b|supplemental|"
    r"end\s+matter|main\s+text|extended\s+data|"
    r"where|when|if|unless|whenever|assuming|provided|subject\s+to|"
    r"for|with|at|in|on|from|by|under|over|between|through|without|"
    r"up\s+to|neglecting|ignoring|here|note\s+that|recall|remember|"
    r"respectively|similarly|conversely|moreover|however|instead|"
    r"hereafter|henceforth|throughout|above|below|not\s+shown|colou?r\s+online|"
    r"which\s+we|that\s+we|to\s+be\s+(?:defined|discussed|shown|derived|proved|computed)|"
    r"first\s+(?:introduced|proposed|studied|derived|obtained|proved|discovered)|"
    r"(?:(?:previously|recently|originally|numerically|analytically|experimentally)\s+)?"
    r"(?:introduced|proposed|studied|derived|obtained|computed|evaluated|calculated|measured|"
    r"chosen|selected|fixed|taken|set|used|shown|plotted|discussed|reviewed)\s+"
    r"(?:by|in|via|using|from|for|at|with|to|numerically|analytically)|"
    r"e\.g\.?|for\s+example|for\s+instance|such\s+as|"
    r"as\s+(?:in|shown|defined|discussed|noted|proved|explained|above|below)|"
    r"and\s+similarly|or\s+vice\s+versa)\b)",
    re.IGNORECASE,
)

_PLOT_STYLE_ANCHOR_WORDS: frozenset[str] = frozenset(
    {
        "line", "lines", "curve", "curves", "circle", "circles", "square", "squares",
        "triangle", "triangles", "diamond", "diamonds", "cross", "crosses", "star", "stars",
        "dot", "dots", "marker", "markers", "symbol", "symbols", "bar", "bars", "arrow",
        "arrows", "band", "bands", "region", "regions", "box", "boxes", "histogram",
        "contour", "contours", "panel", "panels", "inset", "insets", "shown", "plotted",
        "online",
    }
)
_PLOT_STYLE_ALL_WORDS: frozenset[str] = _PLOT_STYLE_ANCHOR_WORDS | frozenset(
    {
        "red", "blue", "green", "black", "gray", "grey", "orange", "purple", "yellow",
        "cyan", "magenta", "brown", "pink", "dark", "light", "white", "color", "colour",
        "solid", "dashed", "dotted", "dash", "thick", "thin", "bold", "open", "filled",
        "closed", "hollow", "empty", "shaded", "colored", "coloured", "vertical",
        "horizontal", "top", "bottom", "left", "right", "upper", "lower", "middle",
        "center", "centre", "main", "indicated", "marked", "data",
    }
)

_TRAILING_CITE_REF_PAREN_RE = re.compile(
    r"(?:<(?:CITE|REF|LABEL)_[1-9]\d*>[\s,.;:]*)+$"
)

_PAREN_GLOSS_LEADIN_RE = re.compile(
    r"^(?:(?:or\s+)?equivalently\s*,?\s*|i\.e\.,?\s*|namely\s*,?\s*|that\s+is\s*,?\s*|"
    r"meaning\s+(?:that\s+)?|defined\s+(?:as|to\s+be)\s+|or\s+)",
    re.IGNORECASE,
)

_APP_COMMA_STOP_WORDS = (
    r"and|or|but|while|whereas|which|where|when|if|so|thus|hence|yet|nor|"
    r"of|over|on|in|for|at|to|from|by|under|across|into|through|with|without|via|as|"
    r"acting|satisfying|admitting|obeying|vanishing|holding|giving|yielding|mapping|relating|"
    r"is|are|was|were|be|been|has|have|had|can|could|may|might|will|would|shall|should|must|"
    r"admits?|satisf(?:y|ies)|obeys?|holds?|gives?|yields?|shows?|proves?|implies?|requires?|"
    r"we|it|they|this|these|those|there|each|every|all|such|both|neither|either|"
    r"states?|operators?|algebras?|spaces?|rings?|domains?|matrices|matrix|maps?|channels?|"
    r"systems?|models?|chains?|functionals?|elements?|ideals?|points?|vectors?|functions?|"
    r"modes?|phases?|fields?|sets?|groups?|representations?"
)

_APP_COMMA_STOP_RE = re.compile(
    r",\s*(?:(?:" + _APP_COMMA_STOP_WORDS + r")\b|<[A-Z]+_[1-9]\d*>|[A-Za-z-]+\s*[.;!?])",
    re.IGNORECASE,
)
_DEF_COMMA_STOP_RE = re.compile(
    r",\s*(?:where|which|and\s+hence|and\s+thus|so\s+that)\b",
    re.IGNORECASE,
)

_APPOSITIVE_GLOSS_PREFIX_RE = re.compile(
    r"(?:,\s*|(?:---|--|—)\s*)"
    r"(?:\bi\.e\.(?![A-Za-z])|\b(?:namely|meaning|that\s+is(?:\s+to\s+say)?)\b)[,\s:]*",
    re.IGNORECASE,
)

_EMDASH_APPOSITIVE_PREFIX_RE = re.compile(
    r"(?:---|—)\s*(?=(?:a|an|the)\s+)",
    re.IGNORECASE,
)
_EMDASH_META_ASIDE_RE = re.compile(
    r"(?:<(?:CITE|REF)_[1-9]\d*>|"
    r"\b(?:section|sec\.?|appendix|app\.?|figure|fig\.?|panel|table|tab\.?|"
    r"paper|work|study|result|topic|focus|consequence|discussed|shown|plotted|"
    r"revisit|below|above|next|previous)\b)",
    re.IGNORECASE,
)

_BY_MEAN_PREFIX_RE = re.compile(
    r"\bby\s+(?:the\s+term\s+|the\s+|a\s+|an\s+)?"
    r"((?:<MATH_[1-9]\d*>-[A-Za-z][A-Za-z0-9\s'-]{0,40}?|[A-Za-z][A-Za-z0-9\s'-]{1,45}?))"
    r"(?:\s*<MATH_[1-9]\d*>)?\s*,?\s*we\s+mean\s+",
    re.IGNORECASE,
)

_DEFINED_AS_PREFIX_RE = re.compile(
    r"(?:^|[.;!?]\s+|\n)\s*"
    r"(?:(?:Here|Specifically|Formally|Precisely|Recall\s+that|Note\s+that|"
    r"In\s+this\s+(?:paper|work|section))\s*,?\s+)?"
    r"(?:the\s+|a\s+|an\s+)?"
    r"((?:<MATH_[1-9]\d*>-[A-Za-z][A-Za-z0-9\s'-]{0,40}?|[A-Za-z][A-Za-z0-9\s'-]{2,45}?))"
    r"(?:\s*<MATH_[1-9]\d*>)?\s+"
    r"(?:is|are)\s+defined\s+(?:as|to\s+be)\s+",
    re.IGNORECASE,
)

_WE_DEFINE_PREFIX_RE = re.compile(
    r"(?:^|[.;!?]\s+|\n)\s*"
    r"(?:(?:Here|Specifically|Formally|Precisely)\s*,?\s+)?"
    r"we\s+define\s+(?:the\s+|a\s+|an\s+)"
    r"((?:<MATH_[1-9]\d*>-[A-Za-z][A-Za-z0-9\s'-]{0,40}?|[A-Za-z][A-Za-z0-9\s'-]{2,45}?))"
    r"(?:\s*<MATH_[1-9]\d*>)?\s+"
    r"(?:as|to\s+be)\s+",
    re.IGNORECASE,
)

_GLOSS_CANON_MAP: dict[str, str] = {
    "center": "centr",
    "centers": "centr",
    "centre": "centr",
    "centres": "centr",
    "central": "centr",
    "centrally": "centr",
    "analogue": "analog",
    "analogues": "analog",
    "analog": "analog",
    "analogs": "analog",
    "analogous": "analog",
    "analogously": "analog",
    "neighbour": "neighbor",
    "neighbours": "neighbor",
    "neighbouring": "neighbor",
    "neighbourhood": "neighbor",
    "neighbourhoods": "neighbor",
    "neighbor": "neighbor",
    "neighbors": "neighbor",
    "neighboring": "neighbor",
    "neighborhood": "neighbor",
    "neighborhoods": "neighbor",
    "continuous": "continu",
    "continuously": "continu",
    "continuity": "continu",
    "finite": "finit",
    "finitely": "finit",
    "trivial": "trivi",
    "trivially": "trivi",
    "algebra": "algebra",
    "algebras": "algebra",
    "algebraic": "algebra",
    "isometry": "isometr",
    "isometries": "isometr",
    "isometric": "isometr",
    "topology": "topolog",
    "topologies": "topolog",
    "topological": "topolog",
    "topologically": "topolog",
    "quantity": "quantit",
    "quantities": "quantit",
    "approximation": "approximat",
    "approximations": "approximat",
    "different": "differ",
    "differently": "differ",
    "difference": "differ",
    "differences": "differ",
    "accuracy": "accurat",
    "distance": "distanc",
    "distances": "distanc",
    "range": "range",
    "ranges": "range",
}


def _gloss_token_stem(word: str) -> str:
    w = word.lower().strip("'-")
    if not w:
        return ""
    mapped = _GLOSS_CANON_MAP.get(w)
    if mapped is not None:
        return mapped
    # Normalize common British -is- spellings
    w = re.sub(r"is(ation|ed|ing|er|ers)$", r"iz\1", w)
    if len(w) <= 3:
        return w
    for suf in (
        "ically",
        "ation",
        "ition",
        "ment",
        "ness",
        "ance",
        "ence",
        "ity",
        "ies",
        "ing",
        "ied",
        "ion",
        "ous",
        "ive",
        "ant",
        "ent",
        "tic",
        "ic",
        "al",
        "ed",
        "es",
        "ly",
    ):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    if w.endswith("s") and len(w) >= 4 and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if w.endswith("e") and len(w) >= 6:
        w = w[:-1]
    return w


_LABEL_META_PAREN_RE = re.compile(
    r"^(?:(?:with|for)\s+)?"
    r"(?:(?:equation|eq\.?|eqs\.?|fig\.?|figs\.?|figure|table|tab\.?|sec\.?|secs\.?|section|"
    r"app\.?|appendix|thm\.?|theorem|lem\.?|lemma|prop\.?|proposition|def\.?|definition|"
    r"cor\.?|corollary)\s+)?"
    r"(?:(?:label(?:ed|s)?|tag(?:ged)?)\s*:?\s*)?"
    r"<LABEL_[1-9]\d*>(?:\s*(?:,|;|and)\s*<LABEL_[1-9]\d*>)*[\s,.;:]*$",
    re.IGNORECASE,
)
_LABEL_META_INLINE_RE = re.compile(
    r"\b(?:(?:equation|eq\.?|eqs\.?|fig\.?|figs\.?|figure|table|tab\.?|sec\.?|secs\.?|section|"
    r"app\.?|appendix|thm\.?|theorem|lem\.?|lemma|prop\.?|proposition|def\.?|definition|"
    r"cor\.?|corollary)\s+)?(?:label(?:ed|s)?|tag(?:ged)?)\s*:?\s*<LABEL_[1-9]\d*>",
    re.IGNORECASE,
)
_INLINE_CITE_REF_ASIDE_RE = re.compile(
    r"(?:\b(?:see|cf\.?|compare)\s+)?\b(?:Ref|Refs|Eq|Eqs|Fig|Figs|Sec|Secs|App|Tab|"
    r"Appendix|Section|Figure|Equation|Table)s?\.?\s*~?\s*<(?:CITE|REF|LABEL)_[1-9]\d*>",
    re.IGNORECASE,
)


def _is_label_meta_paren(inner_masked: str) -> bool:
    """Return True if a parenthetical is a LaTeX `<LABEL_k>` meta-annotation rather than a term gloss."""
    if "<LABEL_" not in inner_masked:
        return False
    if _LABEL_META_PAREN_RE.match(inner_masked):
        return True
    if _LABEL_META_INLINE_RE.search(inner_masked):
        rem = _LABEL_META_INLINE_RE.sub(" ", inner_masked)
        rem = _CITE_REF_PAREN_BOILERPLATE_RE.sub(" ", rem)
        rem = PLACEHOLDER_RE.sub(" ", rem)
        rem_words = [w for w in re.findall(r"[A-Za-z]{3,}", rem) if w.lower() not in _GLOSS_STOPWORDS]
        if len(rem_words) <= 2:
            return True
    return False


# Conservative domain-general neutral prose synonym equivalence classes for gloss preservation matching
# (strictly neutral non-technical prose words; never merges distinct physics/math predicates)
_GLOSS_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"analog", "akin", "similar", "resembl", "comparabl", "counterpart", "reminisc"}),
    frozenset({"count", "number", "quantit", "amount"}),
    frozenset({"averag", "mean"}),
    frozenset({"adjac", "neighbor"}),
    frozenset({"approx", "approximat"}),
    frozenset({"rapid", "fast", "quick"}),
    frozenset({"distinct", "differ"}),
    frozenset({"precis", "accurat"}),
    frozenset({"distanc", "range"}),
    frozenset({"size", "magnitud"}),
    frozenset({"numer", "multipl"}),
)
_GLOSS_SYNONYM_LOOKUP: dict[str, frozenset[str]] = {
    st: grp for grp in _GLOSS_SYNONYM_GROUPS for st in grp
}


def _trim_unbalanced_parens(body: str) -> str:
    """Trim any unclosed `(` or unmatched `)` suffix from a gloss body (fallback for malformed input)."""
    if "(" not in body and ")" not in body:
        return body
    stack: list[int] = []
    for idx, ch in enumerate(body):
        if ch == "(":
            stack.append(idx)
        elif ch == ")":
            if stack:
                stack.pop()
            else:
                return body[:idx]
    if stack:
        return body[: stack[0]]
    return body


def _scan_balanced_gloss_body(
    work: str,
    start: int,
    *,
    mode: str,
    min_len: int = 4,
    max_len: int = 220,
) -> tuple[str, int] | None:
    """Scan a gloss body starting at `start` while keeping nested `(...)` balanced so internal
    `;`/`,`/`.` inside nested parentheticals never truncate the gloss or emit unbalanced `(`."""
    n = len(work)
    limit = min(n, start + max_len)
    depth = 0
    i = start

    while i < limit:
        ch = work[i]
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            if depth > 0:
                depth -= 1
                i += 1
                continue
            # Closing an outer parenthetical that wraps this gloss trigger
            break
        if depth == 0:
            if mode == "emdash":
                if work.startswith("---", i):
                    body = work[start:i]
                    if len(body.strip()) >= min_len:
                        return body, i + 3
                    return None
                if ch == "—":
                    body = work[start:i]
                    if len(body.strip()) >= min_len:
                        return body, i + 1
                    return None
                if ch in ".;!?\n":
                    return None
            else:
                if ch in ";!?\n—" or work.startswith("---", i) or work.startswith("--", i):
                    break
                if ch == "." and not (i + 1 < n and work[i + 1].isdigit()):
                    break
                if ch == ",":
                    if mode == "appositive" and _APP_COMMA_STOP_RE.match(work, i):
                        break
                    if mode == "defined_as" and _DEF_COMMA_STOP_RE.match(work, i):
                        break
        i += 1

    if mode == "emdash":
        return None

    raw_body = work[start:i]
    span_end = i
    if depth > 0:
        trimmed = _trim_unbalanced_parens(raw_body)
        span_end = start + len(trimmed)
        raw_body = trimmed

    if len(raw_body.strip()) < min_len:
        return None
    return raw_body, span_end


def _extract_gloss_stems(text: str) -> list[str]:
    """Extract ordered, deduplicated content-word stems from prose text (ignoring math, placeholders & stopwords)."""
    work = text
    if "$" in work or r"\(" in work or r"\[" in work or r"\begin{" in work:
        work = mask_text(work, mask_numbers=False, preserve_comments=False).masked
    cleaned = _INLINE_CITE_REF_ASIDE_RE.sub(" ", work)
    cleaned = PLACEHOLDER_RE.sub(" ", cleaned)
    cleaned = _normalize_tex_accents(cleaned)
    for _ in range(2):
        cleaned = _FMT_MACRO_RE.sub(r"\1", cleaned)
    cleaned = _STRAY_TEX_CMD_RE.sub(" ", cleaned)
    stems: list[str] = []
    seen: set[str] = set()
    for raw_tok in re.findall(r"[A-Za-z]{3,}", cleaned):
        low = raw_tok.lower()
        if low in _GLOSS_STOPWORDS:
            continue
        st = _gloss_token_stem(low)
        if not st or st in _GLOSS_STOPWORDS or len(st) < 3:
            continue
        if st not in seen:
            seen.add(st)
            stems.append(st)
    return stems


def is_gloss_preserved_in_prose(
    gloss_text: str,
    cand_prose: str,
    *,
    term_text: str = "",
    orig_outside_prose: str = "",
) -> bool:
    """Return True if the core defining content of `gloss_text` survives in `cand_prose`."""
    term_stems = set(_extract_gloss_stems(term_text))
    core_stems = [s for s in _extract_gloss_stems(gloss_text) if s not in term_stems]
    if not core_stems:
        return True
    cand_stems = set(_extract_gloss_stems(cand_prose))

    def _stem_matched(st: str) -> bool:
        if st in cand_stems:
            return True
        syns = _GLOSS_SYNONYM_LOOKUP.get(st)
        if syns and any(syn in cand_stems for syn in syns):
            return True
        if len(st) >= 6:
            return any(
                (cs.startswith(st) or st.startswith(cs))
                for cs in cand_stems
                if len(cs) >= 6
            )
        return False

    matched_core = sum(1 for st in core_stems if _stem_matched(st))
    if len(core_stems) <= 2:
        if matched_core < len(core_stems):
            return False
    elif matched_core / len(core_stems) < 0.65:
        return False

    if orig_outside_prose:
        outside_stems = set(_extract_gloss_stems(orig_outside_prose))
        unique_stems = [st for st in core_stems if st not in outside_stems]
        if unique_stems:
            matched_unique = sum(1 for st in unique_stems if _stem_matched(st))
            if len(unique_stems) == 1:
                if matched_unique < 1:
                    return False
            elif len(unique_stems) == 2:
                # When a >=3-stem gloss already passes >=65% core recall, outside-prose overlap
                # shrinking unique_stems to 2 must not eliminate the 1-word paraphrase allowance;
                # still require >=1/2 unique stems so pure outside-prose spillover (0/2) stays blocked.
                req_unique = 1 if len(core_stems) >= 3 else 2
                if matched_unique < req_unique:
                    return False
            elif matched_unique / len(unique_stems) < 0.65:
                return False

    return True


def _is_plot_or_layout_paren(inner_masked: str) -> bool:
    """Return True if parenthetical prose is purely a figure/plot style or panel descriptor."""
    prose = PLACEHOLDER_RE.sub(" ", inner_masked)
    words = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", prose)]
    content = [w for w in words if w not in _GLOSS_STOPWORDS]
    if not content:
        return False
    return any(w in _PLOT_STYLE_ANCHOR_WORDS for w in content) and all(
        w in _PLOT_STYLE_ALL_WORDS for w in content
    )


def _prepare_masked_for_gloss_scan(masked_text: str) -> str:
    """Strip IR headers/tags and formatting wrappers while keeping placeholders & punctuation intact."""
    s = ROLE_LINE_RE.sub(" ", masked_text)
    s = IR_TAG_RE.sub(" ", s)
    s = re.sub(r"(?m)^\s*[-*•]\s+", "", s)
    for _ in range(2):
        s = _FMT_MACRO_RE.sub(r"\1", s)
    s = s.replace("``", "").replace("''", "").replace('"', "")
    return s


def _extract_preceding_term_phrase(
    prefix: str,
    *,
    mapping: dict[str, str] | None = None,
) -> str:
    """Extract the 1-3 word term immediately preceding an inline gloss trigger, or '' if invalid."""
    trimmed = prefix.rstrip()
    if not trimmed:
        return ""
    # Allow an optional single math symbol between term and paren, e.g. `a factor $\mathcal{M}$ (...)`
    m_math = re.search(r"\s*<MATH_[1-9]\d*>$", trimmed)
    if m_math:
        trimmed = trimmed[: m_math.start()].rstrip()
    if not trimmed or trimmed[-1] in ".;:!?([{—–-":
        return ""
    # Stop at nearest clause boundary
    clause_tail = re.split(r"[.,;:!?(\[\n—]", trimmed)[-1].strip()
    # Preserve math-prefixed compounds like `$C^*$-algebra` without leaking `<MATH_1>` token text
    m_mc = re.search(r"(<MATH_[1-9]\d*>)([-][A-Za-z][A-Za-z0-9'-]*)$", clause_tail)
    if m_mc:
        math_tok, suffix = m_mc.group(1), m_mc.group(2)
        if mapping and math_tok in mapping:
            return f"{mapping[math_tok]}{suffix}"
        return suffix.lstrip("-")
    clause_no_ph = PLACEHOLDER_RE.sub(" ", clause_tail)
    raw_words = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", clause_no_ph)
    if not raw_words:
        return ""
    last_low = raw_words[-1].lower()
    if last_low in _GLOSS_STOPWORDS or last_low in _GLOSS_NON_TERM_VERBS or len(raw_words[-1]) < 2:
        return ""
    kept: list[str] = []
    for tok in reversed(raw_words[-3:]):
        tl = tok.lower()
        if tl in _GLOSS_STOPWORDS or tl in _GLOSS_NON_TERM_VERBS:
            break
        kept.append(tok)
    kept.reverse()
    return " ".join(kept)


def _split_skeleton_gloss_sections(masked_text: str) -> tuple[str, str] | None:
    """If `masked_text` is a Skeleton IR with both `[POINTS]` and `[CONDITIONS]`/`[CAVEATS]`,
    return `(points_masked, cond_masked)` so restated condition glosses can be deduplicated and
    `[POINTS]` outside-prose checks are not contaminated by `[CONDITIONS]` echoes."""
    low = masked_text.lower()
    if "[points]" not in low or ("[conditions]" not in low and "[caveats]" not in low):
        return None
    points_lines: list[str] = []
    cond_lines: list[str] = []
    cur_sec: str | None = None
    for ln in _normalize_newlines(masked_text).splitlines():
        hm = _SKEL_SECTION_HEADER_RE.match(ln)
        if hm:
            cur_sec = hm.group(1).upper()
            rest = hm.group(2).strip()
            if rest:
                if cur_sec in ("CONDITIONS", "CAVEATS"):
                    cond_lines.append(rest)
                elif cur_sec in ("POINTS", "TRANSITION"):
                    points_lines.append(rest)
            continue
        if cur_sec in ("CONDITIONS", "CAVEATS"):
            cond_lines.append(ln)
        elif cur_sec in ("POINTS", "TRANSITION"):
            points_lines.append(ln)
    if not points_lines or not cond_lines:
        return None
    return "\n".join(points_lines), "\n".join(cond_lines)


def _extract_glosses_from_prepared(
    work: str,
    mapping: dict[str, str],
) -> list[TermGloss]:
    """Scan prepared masked prose text for inline term glosses."""
    if not work.strip():
        return []

    glosses: list[TermGloss] = []
    covered_spans: list[tuple[int, int]] = []
    seen_gloss_keys: set[str] = set()

    def _can_register_span(s: int, e: int, *, allow_supersede_paren: bool = False) -> list[int] | None:
        """Return indices of strictly-contained inner `paren` glosses to supersede, or None if blocked."""
        supersede: list[int] = []
        for idx, gl in enumerate(glosses):
            cs, ce = gl.span
            if e <= cs or s >= ce:
                continue
            if allow_supersede_paren and gl.pattern == "paren" and s <= cs and ce <= e:
                supersede.append(idx)
            else:
                return None
        return supersede

    def _register(
        term: str,
        raw_body_masked: str,
        pattern: str,
        span: tuple[int, int],
        *,
        supersede_indices: list[int] | None = None,
    ) -> None:
        body_clean = raw_body_masked.strip(" \t\r\n,;:—–-")
        if not body_clean or _is_cite_or_ref_paren(body_clean) or _is_label_meta_paren(body_clean):
            return
        if prose_word_count(body_clean) > 35:
            return
        clean_term = unmask_text(term.strip(), mapping, strict=False).strip()
        term_stems = set(_extract_gloss_stems(clean_term))
        core_stems = [st for st in _extract_gloss_stems(body_clean) if st not in term_stems]
        if pattern in ("appositive", "by_mean"):
            if len(core_stems) < 1 or (len(core_stems) == 1 and len(core_stems[0]) < 5):
                return
        elif len(core_stems) < 2:
            return
        unmasked_gloss = unmask_text(body_clean, mapping, strict=False)
        unmasked_gloss = re.sub(r"\s+", " ", unmasked_gloss).strip(" ,;:")
        if not unmasked_gloss:
            return
        key = unmasked_gloss.lower()
        if key in seen_gloss_keys:
            return
        if supersede_indices:
            for idx in sorted(supersede_indices, reverse=True):
                old_gl = glosses.pop(idx)
                covered_spans.pop(idx)
                seen_gloss_keys.discard(old_gl.gloss.lower())
        seen_gloss_keys.add(key)
        covered_spans.append(span)
        glosses.append(
            TermGloss(
                term=clean_term,
                gloss=unmasked_gloss,
                pattern=pattern,
                core_stems=core_stems,
                span=span,
            )
        )

    def _is_valid_explicit_term(raw_term: str) -> bool:
        toks = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", PLACEHOLDER_RE.sub(" ", raw_term))
        if not toks:
            return False
        return toks[0].lower() not in _GLOSS_STOPWORDS and toks[-1].lower() not in _GLOSS_NON_TERM_VERBS

    # 1. Parenthetical glosses: `<term> (<gloss>)`
    i = 0
    n = len(work)
    while i < n:
        if work[i] == "(":
            end = _scan_balanced(work, i, "(", ")")
            if end is not None:
                inner = work[i + 1 : end - 1].strip()
                if (
                    inner
                    and not _is_cite_or_ref_paren(inner)
                    and not _is_label_meta_paren(inner)
                    and not re.fullmatch(r"[A-Z0-9-]{2,8}s?", inner)
                    and not re.fullmatch(r"[a-zA-Z0-9]{1,3}|[ivxIVX]{1,4}", inner)
                    and not _NON_GLOSS_PAREN_PREFIX_RE.match(inner)
                    and not _TRAILING_CITE_REF_PAREN_RE.search(inner)
                    and not _is_plot_or_layout_paren(inner)
                ):
                    term = _extract_preceding_term_phrase(
                        work[max(0, i - 90) : i],
                        mapping=mapping,
                    )
                    if term:
                        body = _PAREN_GLOSS_LEADIN_RE.sub("", inner).strip()
                        _register(term, body, "paren", (i, end))
                i = end
                continue
        i += 1

    # 2. Appositive `i.e.` / `namely` / `meaning` / `that is` glosses (balanced-paren scan)
    for m in _APPOSITIVE_GLOSS_PREFIX_RE.finditer(work):
        scanned = _scan_balanced_gloss_body(work, m.end(), mode="appositive", min_len=4, max_len=220)
        if scanned is None:
            continue
        raw_body, span_end = scanned
        sup = _can_register_span(m.start(), span_end, allow_supersede_paren=True)
        if sup is None:
            continue
        body = raw_body.strip()
        if not body or _NON_GLOSS_PAREN_PREFIX_RE.match(body) or _is_plot_or_layout_paren(body):
            continue
        term = _extract_preceding_term_phrase(
            work[max(0, m.start() - 90) : m.start()],
            mapping=mapping,
        )
        if term:
            _register(term, body, "appositive", (m.start(), span_end), supersede_indices=sup)

    # 2b. Paired em-dash appositive glosses: `<term>---the/a/an <gloss>---` (balanced-paren scan)
    for m in _EMDASH_APPOSITIVE_PREFIX_RE.finditer(work):
        scanned = _scan_balanced_gloss_body(work, m.end(), mode="emdash", min_len=8, max_len=180)
        if scanned is None:
            continue
        raw_body, span_end = scanned
        sup = _can_register_span(m.start(), span_end, allow_supersede_paren=True)
        if sup is None:
            continue
        body = raw_body.strip()
        if (
            not body
            or _NON_GLOSS_PAREN_PREFIX_RE.match(body)
            or _is_plot_or_layout_paren(body)
            or _EMDASH_META_ASIDE_RE.search(body)
        ):
            continue
        term = _extract_preceding_term_phrase(
            work[max(0, m.start() - 90) : m.start()],
            mapping=mapping,
        )
        if term:
            _register(term, body, "appositive", (m.start(), span_end), supersede_indices=sup)

    # 3. `By X we mean Y` (balanced-paren scan)
    for m in _BY_MEAN_PREFIX_RE.finditer(work):
        scanned = _scan_balanced_gloss_body(work, m.end(), mode="by_mean", min_len=6, max_len=220)
        if scanned is None:
            continue
        raw_body, span_end = scanned
        sup = _can_register_span(m.start(), span_end, allow_supersede_paren=True)
        if sup is None:
            continue
        term = m.group(1).strip()
        body = raw_body.strip()
        if body and _is_valid_explicit_term(term):
            _register(term, body, "by_mean", (m.start(), span_end), supersede_indices=sup)

    # 4. `X is defined as Y` and `We define X as Y` (prose definitions, balanced-paren scan)
    for def_pat in (_DEFINED_AS_PREFIX_RE, _WE_DEFINE_PREFIX_RE):
        for m in def_pat.finditer(work):
            scanned = _scan_balanced_gloss_body(work, m.end(), mode="defined_as", min_len=6, max_len=220)
            if scanned is None:
                continue
            raw_body, span_end = scanned
            sup = _can_register_span(m.start(), span_end, allow_supersede_paren=True)
            if sup is None:
                continue
            term = m.group(1).strip()
            body = raw_body.strip()
            if not body or not _is_valid_explicit_term(term):
                continue
            if _NON_GLOSS_PAREN_PREFIX_RE.match(body):
                continue
            if re.match(r"^(?:the\s+)?<(?:MATH|DMATH)_[1-9]\d*>", body, re.IGNORECASE):
                continue
            _register(term, body, "defined_as", (m.start(), span_end), supersede_indices=sup)

    return glosses


def _extract_term_glosses_with_work(m_res: MaskResult) -> list[tuple[TermGloss, str]]:
    """Return `(TermGloss, outside_masked)` pairs with `[POINTS]`-vs-`[CONDITIONS]` dedup for Skeleton IR."""
    sec_split = _split_skeleton_gloss_sections(m_res.masked)
    if sec_split is None:
        work = _prepare_masked_for_gloss_scan(m_res.masked)
        return [
            (gl, work[: gl.span[0]] + " " + work[gl.span[1] :])
            for gl in _extract_glosses_from_prepared(work, m_res.mapping)
        ]

    points_masked, cond_masked = sec_split
    points_work = _prepare_masked_for_gloss_scan(points_masked)
    cond_work = _prepare_masked_for_gloss_scan(cond_masked)

    points_glosses = _extract_glosses_from_prepared(points_work, m_res.mapping)
    cond_glosses_raw = _extract_glosses_from_prepared(cond_work, m_res.mapping)

    # `[POINTS]` glosses isolate `outside_masked` to `[POINTS]` so `[CONDITIONS]` echoes never shrink `unique_stems`.
    results: list[tuple[TermGloss, str]] = [
        (gl, points_work[: gl.span[0]] + " " + points_work[gl.span[1] :])
        for gl in points_glosses
    ]
    seen_keys = {gl.gloss.lower() for gl in points_glosses}
    points_prose_stems = set(_extract_gloss_stems(_clean_prose_for_drift(points_masked, strip_ir_tags=True)))
    points_gloss_stem_sets = [
        set(pg.core_stems) | set(_extract_gloss_stems(pg.term))
        for pg in points_glosses
    ]

    for cg in cond_glosses_raw:
        if cg.gloss.lower() in seen_keys:
            continue
        if cg.core_stems:
            # 1. Skip if 100% of defining stems already live in `[POINTS]` prose
            if all(st in points_prose_stems for st in cg.core_stems):
                continue
            # 2. Skip if `cg` restates an existing `[POINTS]` gloss (avoids suppressing unique
            #    `[CONDITIONS]` glosses that merely share incidental nouns with `[POINTS]`).
            restates_points_gloss = any(
                (ov := sum(1 for st in cg.core_stems if st in pg_stems)) == len(cg.core_stems)
                or (ov >= 2 and (ov / len(cg.core_stems)) >= 0.5)
                for pg_stems in points_gloss_stem_sets
            )
            if restates_points_gloss:
                continue
        seen_keys.add(cg.gloss.lower())
        # Non-deduplicated `[CONDITIONS]` glosses include `points_work` in `outside_masked` so
        # incidental `[POINTS]` words cannot excuse dropping the unique defining stems of `cg`.
        cond_outside = points_work + " " + cond_work[: cg.span[0]] + " " + cond_work[cg.span[1] :]
        results.append((cg, cond_outside))

    return results


def extract_term_glosses(
    text: str,
    *,
    mask_res: MaskResult | None = None,
    mask_numbers: bool = True,
) -> list[TermGloss]:
    """Extract author-written inline term definitions/glosses from raw or masked LaTeX prose."""
    m_res = (
        mask_res
        if mask_res is not None
        else mask_text(_normalize_newlines(text).strip(), mask_numbers=mask_numbers, preserve_comments=False)
    )
    return [gl for gl, _ in _extract_term_glosses_with_work(m_res)]


def _check_dropped_term_gloss(
    orig_res: MaskResult,
    cand_prose: str,
    *,
    approved_rephrases: dict[str, str] | None = None,
) -> DriftAlert | None:
    """Flag when an author-written inline term gloss from original is silently dropped in candidate."""
    gloss_items = _extract_term_glosses_with_work(orig_res)
    if not gloss_items:
        return None

    dropped: list[TermGloss] = []

    for gl, outside_masked in gloss_items:
        eff_gloss = gl.gloss
        outside_prose = _clean_prose_for_drift(outside_masked, strip_ir_tags=True)

        # If the glossed TERM itself was retired via `approved_rephrases`, skip its gloss;
        # if a phrase INSIDE the gloss was rephrased, substitute it rather than disabling the check.
        if approved_rephrases:
            skip_retired_term = False
            for old_key, new_val in approved_rephrases.items():
                ok = old_key.strip()
                nv = str(new_val).strip() if new_val is not None else ""
                if not ok:
                    continue
                pat_old = _phrase_pattern(ok)
                if gl.term and pat_old.search(gl.term) and not pat_old.search(cand_prose):
                    skip_retired_term = True
                    break
                if pat_old.search(eff_gloss) and nv:
                    eff_gloss = pat_old.sub(nv, eff_gloss)
                    outside_prose = pat_old.sub(nv, outside_prose)
            if skip_retired_term:
                continue

        if not is_gloss_preserved_in_prose(
            eff_gloss,
            cand_prose,
            term_text=gl.term,
            orig_outside_prose=outside_prose,
        ):
            dropped.append(gl)

    if not dropped:
        return None

    summary_parts = [
        f"'{gl.term}': '{gl.gloss}'" if gl.term else f"'{gl.gloss}'"
        for gl in dropped[:4]
    ]
    return DriftAlert(
        code="DROPPED_TERM_GLOSS",
        severity="high",
        detail=(
            f"Author inline term explanation/gloss from original silently dropped in candidate "
            f"({'; '.join(summary_parts)}); preserve the gloss (unpacking parentheses into an "
            f"appositive clause is allowed) or run guided redraft."
        ),
        original_matches=[gl.gloss for gl in dropped],
        candidate_matches=[],
    )


# ---------------------------------------------------------------------------
# Mandatory Premise Auto-Extractor & Lightweight Drift Evaluator (v4.3 Public API)
# ---------------------------------------------------------------------------

_MATH_CONDITION_OP_RE = re.compile(
    r"\\(?:mid|le|leq|leqslant|ge|geq|geqslant|neq|ne|in|equiv)(?![A-Za-z])|"
    r"<=|>=|!=|[≤≥≠∈≡]|"
    r"(?<!\\left)(?<!<)<(?![<=-])|"
    r"(?<!\\right)(?<![>-])>(?!>)"
)
_MANDATORY_PROSE_QUALIFIER_RE = re.compile(
    r"\b(?:"
    # Conditional-existence premise clauses (placed before bare `whenever` so full clause matches)
    + _CONDITIONAL_EXISTENCE_BODY
    + r"|"
    r"multiplicity[\s-]+free|square[\s-]*free|frustration[\s-]+free|"
    r"translation[\s-]+invariant|reflection[\s-]+invariant|"
    r"single[\s-]+quasiparticle|upper\s+bounds?|lower\s+bounds?|"
    r"variational(?:ly)?|multiplets?|whenever|if\s+and\s+only\s+if|"
    r"thermodynamic\s+limit|periodic[\s-]+boundary|open[\s-]+boundary|"
    r"odd[\s-]+body|even[\s-]+body|"
    # Weak / contingent negation modality
    r"needs?\s+not(?:\s+(?:necessarily|always|generally|in\s+general))?|"
    r"(?:do|does|did)\s+not\s+(?:need|have)\s+to|"
    r"(?:is|are|was|were|be|been|being)\s+not\s+(?:required|forced|obliged|guaranteed|bound)\s+to|"
    r"(?:may|might|can|could)\s+fail\s+to|"
    r"(?:may|might)\s+not(?:\s+(?:necessarily|always|generally|in\s+general))?|"
    r"(?:(?:do|does|did|is|are|was|were|will|would|should|must|can|could|has|have|had)\s+)?not"
    r"(?:\s*,?\s*in\s+general\s*,?|\s+(?:necessarily|always|generally|guaranteed\s+to|required\s+to|forced\s+to|obliged\s+to))|"
    r"(?:cannot|can\s+not)\s+(?:necessarily|always|generally|in\s+general)|"
    # High-precision algebraic / mathematical qualifiers & unique technical predicates
    r"irreducib(?:le|ility)|faithful(?:ly|ness)?|primitive(?:ly|ness)?|"
    r"(?<!non-)unital(?:ity)?|injectiv(?:e|ity)|surjectiv(?:e|ity)|bijectiv(?:e|ity)|"
    r"normal(?:,?\s+(?:and\s+)?(?!(?:of|to|in|on|at|by|for|with|from|into|over|under|"
    r"the|that|which|this|these|those|is|are|was|were|has|have|had|not)\b)[A-Za-z-]{3,}){0,2}\s+"
    r"(?:states?|representations?|maps?|functionals?|morphisms?|"
    r"automorphisms?|endomorphisms?|operators?|subgroups?|forms?|order(?:ed|ing)?|"
    r"homomorphisms?|isomorphisms?|extensions?)|"
    r"simple(?:\s*,?\s+(?:dominant|leading|maximal|largest|unit|peripheral|top|"
    r"Perron(?:--|–|-)Frobenius|isolated|unique|real|positive|non-?degenerate)){0,2}\s+"
    r"(?:eigenvalues?|spectrum|spectra|roots?|poles?|"
    r"zeros?|algebras?|modules?|groups?|factors?|sectors?|fixed\s+points?)|"
    r"full[\s-]+rank|(?<!non-)(?<!not )invertib(?:le|ility)|finite[\s-]+rank|"
    r"quasi[\s-]?equivalen(?:t|ce)|unitar(?:ily|y)\s+equivalen(?:t|ce)|(?<!not )bounded(?:ness)?|"
    r"trivial\s+center|centrally\s+trivial|"
    r"factor(?:s|ed|ing|iz(?:e|es|ed|ing|ation))?"
    r"(?:\s+(?:of\s+)?(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)|\s+[A-Za-z]+ly){0,2}\s+through|"
    r"extend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}\s+uniquely\s+to|"
    r"unique(?:ly)?\s+(?:extend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}|"
    r"extension(?:\s+of\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+))?)\s+to|"
    r"anti-?commut(?:e|es|ed|ing|ation)"
    r")\b",
    re.IGNORECASE,
)

_PROSE_QUALIFIER_EQUIVALENCE_FAMILIES: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (_CONDITIONAL_EXISTENCE_RE, _CONDITIONAL_EXISTENCE_RE),
    (_WEAK_NEG_RE, _WEAK_NEG_RE),
    (
        re.compile(r"\birreducib(?:le|ility|ly)\b", re.IGNORECASE),
        re.compile(r"\birreducib(?:le|ility|ly)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\bfaithful(?:ly|ness)?\b", re.IGNORECASE),
        re.compile(r"\bfaithful(?:ly|ness)?\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\bprimitive(?:ly|ness)?\b", re.IGNORECASE),
        re.compile(r"\bprimitive(?:ly|ness)?\b", re.IGNORECASE),
    ),
    (
        re.compile(r"(?<!non-)\bunital(?:ity)?\b", re.IGNORECASE),
        re.compile(r"(?<!non-)\bunital(?:ity)?\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\binjectiv(?:e|ity|ely)\b", re.IGNORECASE),
        re.compile(r"\binjectiv(?:e|ity|ely)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\bsurjectiv(?:e|ity|ely)\b", re.IGNORECASE),
        re.compile(r"\bsurjectiv(?:e|ity|ely)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\bbijectiv(?:e|ity|ely)\b", re.IGNORECASE),
        re.compile(r"\bbijectiv(?:e|ity|ely)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\bnormal[\s,a-z-]+\b", re.IGNORECASE),
        re.compile(r"\bnormal(?:ity)?\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\bsimple[\s,a-z–-]+\b", re.IGNORECASE),
        re.compile(r"\bsimpl(?:e|icity)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"(?<!non-)\binvertib(?:le|ility)\b", re.IGNORECASE),
        re.compile(r"(?<!non-)\binvertib(?:le|ility)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\bquasi[\s-]?equivalen(?:t|ce)\b", re.IGNORECASE),
        re.compile(r"\bquasi[\s-]?equivalen(?:t|ce)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\bunitar(?:ily|y)\s+equivalen(?:t|ce)\b", re.IGNORECASE),
        re.compile(r"\bunitar(?:ily|y)\s+equivalen(?:t|ce)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"(?<!not )\bbounded(?:ness)?\b", re.IGNORECASE),
        re.compile(r"(?<!not )\bbounded(?:ness)?\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\b(?:trivial\s+center|centrally\s+trivial)\b", re.IGNORECASE),
        re.compile(
            r"\btrivial\s+center\b|\bcenter\s+(?:(?:PH|that|which)\s+){0,2}(?:is|are|remains?)\s+trivial\b|"
            r"\bcentrally\s+trivial\b|\btriviality\s+of\s+(?:the\s+)?center\b",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(
            r"\bfactor(?:s|ed|ing|iz(?:e|es|ed|ing|ation))?"
            r"(?:\s+(?:of\s+)?(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)|\s+[A-Za-z]+ly){0,2}\s+through\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bfactor(?:s|ed|ing|iz(?:e|es|ed|ing|ation))?"
            r"(?:\s+(?:of\s+)?(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)|\s+[A-Za-z]+ly){0,2}\s+through\b",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(
            r"\bextend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}\s+uniquely\s+to\b|"
            r"\bunique(?:ly)?\s+(?:extend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}|"
            r"extension(?:\s+of\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+))?)\s+to\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bextend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}\s+uniquely\s+to\b|"
            r"\bunique(?:ly)?\s+(?:extend(?:s|ed|ing)?(?:\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+)){0,2}|"
            r"extension(?:\s+of\s+(?:the\s+)?(?:PH|[A-Za-z0-9_-]+))?)\s+to\b",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"\banti-?commut(?:e|es|ed|ing|ation)\b", re.IGNORECASE),
        re.compile(r"\banti-?commut(?:e|es|ed|ing|ator|ation)\b", re.IGNORECASE),
    ),
)


def has_prose_qualifier_equivalence_family(qualifier: str) -> bool:
    """Return True if `qualifier` belongs to a semantic equivalence family (e.g. `need not`, `trivial center`)."""
    q = re.sub(r"\s+", " ", (qualifier or "").strip())
    if not q:
        return False
    return any(trigger.search(q) for trigger, _ in _PROSE_QUALIFIER_EQUIVALENCE_FAMILIES)


def is_prose_qualifier_present(
    qualifier: str,
    text: str,
    *,
    is_clean_prose: bool = False,
) -> bool:
    """Return True when `qualifier` (or an exact mathematical/modality equivalent) appears in `text` prose."""
    pq = re.sub(r"\s+", " ", qualifier.strip())
    if not pq or not text:
        return False

    if is_clean_prose:
        cand_prose = text
    else:
        m = mask_text(_normalize_newlines(text), mask_numbers=False, preserve_comments=False)
        cand_prose = _clean_prose_for_drift(m.masked, strip_ir_tags=True)

    low_pq = pq.lower()
    if "periodic" in low_pq and "boundary" in low_pq and re.search(r"\bPBC\b", cand_prose):
        return True
    if "open" in low_pq and "boundary" in low_pq and re.search(r"\bOBC\b", cand_prose):
        return True
    if low_pq == "if and only if" and re.search(r"\biff\b", cand_prose, re.IGNORECASE):
        return True
    if "translation" in low_pq and "invariant" in low_pq and re.search(
        r"\btranslation(?:al)?[\s-]+invarian(?:t|ce)\b", cand_prose, re.IGNORECASE
    ):
        return True
    if "reflection" in low_pq and "invariant" in low_pq and re.search(
        r"\breflection[\s-]+invarian(?:t|ce)\b", cand_prose, re.IGNORECASE
    ):
        return True
    if low_pq in ("variational", "variationally") and re.search(
        r"\bvariational(?:ly)?\b", cand_prose, re.IGNORECASE
    ):
        return True
    if low_pq in ("square-free", "square free", "squarefree"):
        return bool(re.search(r"\bsquare[\s-]*free\b", cand_prose, re.IGNORECASE))

    for qual_pat, cand_pat in _PROSE_QUALIFIER_EQUIVALENCE_FAMILIES:
        if qual_pat.fullmatch(pq):
            return bool(cand_pat.search(cand_prose))

    parts = [re.escape(p) for p in re.split(r"[\s-]+", pq) if p]
    if not parts:
        return False
    tail_s = "" if parts[-1].lower().endswith("s") else "s?"
    pat = re.compile(rf"\b{r'[\s-]+'.join(parts)}{tail_s}\b", re.IGNORECASE)
    return bool(pat.search(cand_prose))


def extract_mandatory_premises(text: str) -> dict[str, list[str]]:
    """Extract mandatory mathematical conditions, math-prefixed qualifiers, and prose qualifiers from `text`."""
    norm_text = _normalize_newlines(text).strip()
    if not norm_text:
        return {"math_conditions": [], "math_qualifiers": [], "prose_qualifiers": []}

    m_res = mask_text(norm_text, mask_numbers=False, preserve_comments=False)

    # 1. Inline math spans carrying relational/divisibility/membership conditions
    math_conditions: list[str] = []
    seen_mc: set[str] = set()
    for pm in PLACEHOLDER_RE.finditer(m_res.masked):
        tok = pm.group(0)
        if not tok.startswith("<MATH_") or tok not in m_res.mapping:
            continue
        raw = m_res.mapping[tok].strip()
        inner = _extract_math_interior(raw)
        clean_inner = _LABEL_IN_MATH_RE.sub(" ", _TEXT_IN_MATH_RE.sub(" ", inner))
        if _MATH_CONDITION_OP_RE.search(clean_inner):
            norm_key = _normalize_math(raw)
            if norm_key not in seen_mc:
                seen_mc.add(norm_key)
                math_conditions.append(raw)

    # 2. Math-prefixed hyphen compounds (`$\tau$-invariant`, `$G$-symmetric`, ...)
    math_qualifiers = [surf for _, surf, _ in _extract_math_qualifiers_from_mask(m_res)]

    # 3. Exact surface hits of high-precision prose qualifiers, weak-negation modality, and algebraic qualifiers
    prose_clean = _clean_prose_for_drift(m_res.masked, strip_ir_tags=True)
    prose_qualifiers: list[str] = []
    seen_pq: set[str] = set()
    for m in _MANDATORY_PROSE_QUALIFIER_RE.finditer(prose_clean):
        hit = _strip_internal_ph(m.group(0))
        key = hit.lower()
        if hit and key not in seen_pq:
            seen_pq.add(key)
            prose_qualifiers.append(hit)

    return {
        "math_conditions": math_conditions,
        "math_qualifiers": math_qualifiers,
        "prose_qualifiers": prose_qualifiers,
    }


def _run_drift_alerts(
    orig_res: MaskResult,
    cand_res: MaskResult,
    *,
    orig_prose: str,
    cand_prose: str,
    cand_raw: str,
    orig_raw: str | None = None,
    skeleton_text: str | None = None,
    cand_raw_for_rigor: str | None = None,
    include_missing_terms: bool = True,
    include_entity_binding: bool = False,
    include_math_num_binding: bool = True,
    orig_is_skeleton: bool = False,
    cand_is_skeleton: bool = False,
    include_paren_patch: bool = False,
    mask_numbers: bool = True,
    approved_rephrases: dict[str, str] | None = None,
    locked_predicates: list[dict[str, Any]] | None = None,
) -> list[DriftAlert]:
    alerts: list[DriftAlert] = []

    orig_skel_parts = _split_skeleton_points_and_conditions_prose(
        orig_raw, mask_numbers=mask_numbers
    )
    cand_skel_parts = _split_skeleton_points_and_conditions_prose(
        cand_raw, mask_numbers=mask_numbers
    )

    neg = _check_negation_shift(
        orig_prose,
        cand_prose,
        orig_skel_parts=orig_skel_parts,
        cand_skel_parts=cand_skel_parts,
    )
    if neg:
        alerts.append(neg)

    quant = _check_quantifier_shift(orig_prose, cand_prose)
    if quant:
        alerts.append(quant)

    cond = _check_dropped_condition(orig_prose, cand_prose)
    if cond:
        alerts.append(cond)

    dropped_gloss = _check_dropped_term_gloss(
        orig_res,
        cand_prose,
        approved_rephrases=approved_rephrases,
    )
    if dropped_gloss:
        alerts.append(dropped_gloss)

    cert = _check_certainty_inflation(
        orig_prose,
        cand_prose,
        skeleton_text=skeleton_text,
        cand_raw_for_rigor=cand_raw_for_rigor,
    )
    if cert:
        alerts.append(cert)

    math_qual = _check_missing_math_qualifier(orig_res, cand_res)
    if math_qual:
        alerts.append(math_qual)

    concept_sub = _check_concept_substitution(
        orig_prose,
        cand_prose,
        locked_predicates=locked_predicates,
    )
    if concept_sub:
        alerts.append(concept_sub)

    if include_entity_binding and orig_raw is not None:
        binding = _check_entity_binding_shift(
            orig_raw,
            cand_raw,
            mask_numbers=mask_numbers,
            include_math_num=include_math_num_binding,
            orig_is_skeleton=orig_is_skeleton,
            cand_is_skeleton=cand_is_skeleton,
        )
        if binding:
            alerts.append(binding)

    if include_missing_terms:
        terms = _check_missing_terms(
            orig_prose,
            cand_prose,
            cand_raw,
            approved_rephrases=approved_rephrases,
        )
        if terms:
            alerts.append(terms)

    retained = _check_retained_deprecated_terms(cand_prose, approved_rephrases)
    if retained:
        alerts.append(retained)

    sign = _check_sign_or_bound_shift(
        orig_res,
        cand_res,
        orig_prose,
        cand_prose,
        orig_skel_parts=orig_skel_parts,
        cand_skel_parts=cand_skel_parts,
    )
    if sign:
        alerts.append(sign)

    inert_leak = _check_inert_prev_token_leak(orig_res, cand_res)
    if inert_leak:
        alerts.append(inert_leak)

    if include_paren_patch:
        paren = _check_paren_patch_regression(orig_res, cand_res)
        if paren:
            alerts.append(paren)

    return alerts


def evaluate_candidate_drift(
    source_text: str,
    candidate_text: str,
    *,
    skeleton_text: str | None = None,
    locked_terms: list[str] | None = None,
    approved_rephrases: dict[str, str] | None = None,
    rules: ProjectRules | None = None,
    locked_predicates: list[dict[str, Any]] | None = None,
    mask_numbers: bool = True,
) -> list[DriftAlert]:
    """Run lightweight deterministic drift checks (including locked terms, predicates, citation binding, and paren patch).

    Designed for per-candidate Best-of-N scoring without full `mentor_lint`, `physanchor`,
    or `claim_checklist` overhead.
    """
    orig_strip = _normalize_newlines(source_text).strip()
    cand_strip = _normalize_newlines(candidate_text).strip()

    skel_locked: list[str] = []
    if skeleton_text is not None:
        skel_norm, skel_locked = extract_locked_terms(_normalize_newlines(skeleton_text))
    else:
        skel_norm = None

    active_proj_terms, active_proj_preds = select_active_project_locks(orig_strip, rules)
    if locked_predicates:
        seen_lp = {str(p.get("term", "")).strip().lower() for p in active_proj_preds}
        for pred in locked_predicates:
            t = str(pred.get("term", "")).strip()
            if t and t.lower() not in seen_lp:
                seen_lp.add(t.lower())
                active_proj_preds.append(pred)

    merged_locked_terms: list[str] = []
    seen_locked: set[str] = set()
    for raw_term in [*skel_locked, *(locked_terms or []), *active_proj_terms]:
        term = raw_term.strip()
        if term and term not in seen_locked:
            seen_locked.add(term)
            merged_locked_terms.append(term)

    if not cand_strip:
        all_missing_empty = list(merged_locked_terms)
        for p in active_proj_preds:
            t = str(p.get("term", "")).strip()
            if t and t not in all_missing_empty:
                all_missing_empty.append(t)
        if all_missing_empty:
            return [
                DriftAlert(
                    code="MISSING_LOCKED_TERM",
                    severity="high",
                    detail=f"Locked term(s) missing in candidate ({', '.join(all_missing_empty)}).",
                    original_matches=list(all_missing_empty),
                    candidate_matches=[],
                )
            ]
        return []

    source_is_skeleton = bool(IR_TAG_RE.search(orig_strip) or LIST_OR_HEADING_RE.search(orig_strip))
    orig_m = mask_text(orig_strip, mask_numbers=mask_numbers, preserve_comments=False)
    cand_m = mask_text(cand_strip, mask_numbers=mask_numbers, preserve_comments=False)

    orig_prose = _clean_prose_for_drift(orig_m.masked, strip_ir_tags=True)
    cand_prose = _clean_prose_for_drift(cand_m.masked, strip_ir_tags=False)

    alerts = _run_drift_alerts(
        orig_m,
        cand_m,
        orig_prose=orig_prose,
        cand_prose=cand_prose,
        cand_raw=cand_strip,
        orig_raw=orig_strip,
        skeleton_text=skel_norm,
        include_missing_terms=True,
        include_entity_binding=True,
        include_math_num_binding=not source_is_skeleton,
        orig_is_skeleton=source_is_skeleton,
        cand_is_skeleton=False,
        include_paren_patch=True,
        mask_numbers=mask_numbers,
        approved_rephrases=approved_rephrases,
        locked_predicates=active_proj_preds or None,
    )

    missing_locked: list[str] = []
    if merged_locked_terms:
        _, missing_locked, _ = check_and_restore_locked_terms(cand_strip, merged_locked_terms)
    if active_proj_preds:
        _, missing_preds = match_locked_predicates(cand_strip, active_proj_preds)
        seen_ml = {t.lower() for t in missing_locked}
        for pred in missing_preds:
            t = str(pred.get("term", "")).strip()
            if t and t.lower() not in seen_ml:
                seen_ml.add(t.lower())
                missing_locked.append(t)

    if missing_locked:
        alerts.append(
            DriftAlert(
                code="MISSING_LOCKED_TERM",
                severity="high",
                detail=f"Locked term(s) or predicate(s) missing in candidate ({', '.join(missing_locked)}).",
                original_matches=list(missing_locked),
                candidate_matches=[],
            )
        )

    return alerts


def _collect_input_vague_phrases(
    original_text: str,
    *,
    is_raw_latex: bool,
    known_acronyms: set[str] | None = None,
    rules: ProjectRules | None = None,
) -> list[dict[str, str]]:
    """Surface semantically vague AI metaphors or project-rule violations in the input draft."""
    rep = lint_physics_prose(
        original_text,
        is_raw_latex=is_raw_latex,
        known_acronyms=known_acronyms,
        rules=rules,
    )
    return [
        {
            "rule_id": item.rule_id,
            "category": item.category,
            "span": item.span,
            "message": item.message,
        }
        for item in rep.issues
        if item.category in ("vague_metaphor", "project_rule")
    ]


# ---------------------------------------------------------------------------
# Public API 1: check_skeleton_drift (Step-1 Gate)
# ---------------------------------------------------------------------------


def _skeleton_prose_for_phase15(skeleton_clean: str) -> str:
    """Flatten Skeleton IR headers, rigor tags, and bullet prefixes for Phase 1.5 advisory scans."""
    lines: list[str] = []
    for raw_ln in skeleton_clean.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        s = ROLE_LINE_RE.sub("", s).strip()
        s = IR_TAG_RE.sub("", s).strip()
        s = re.sub(r"^[-*•]\s+", "", s).strip()
        if s:
            lines.append(s)
    return " ".join(lines)


def _collect_phase15_flags(
    orig_strip: str,
    skel_strip: str,
    *,
    orig_is_premasked: bool,
    skel_is_premasked: bool,
    detected_role: str | None,
    is_abstract_role: bool,
    effective_rules: ProjectRules | None,
) -> list[dict[str, str]]:
    """Collect deduplicated Phase 1.5 advisory flags across original draft and skeleton."""
    allowed_compounds = set(effective_rules.allowed_compounds) if effective_rules else None
    allowed_jargon = set(effective_rules.allowed_jargon) if effective_rules else None

    flags: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(item: dict[str, str]) -> None:
        key = (str(item.get("rule_id", "")), str(item.get("span", "")).lower())
        if key not in seen:
            seen.add(key)
            flags.append(item)

    if orig_strip:
        for item in detect_phase15_advisory_flags(
            orig_strip,
            is_raw_latex=not orig_is_premasked,
            role=detected_role,
            is_abstract=is_abstract_role,
            allowed_compounds=allowed_compounds,
            allowed_jargon=allowed_jargon,
            include_coined_terms=True,
        ):
            _add(item)

    skel_plain = _skeleton_prose_for_phase15(skel_strip)
    if skel_plain:
        for item in detect_phase15_advisory_flags(
            skel_plain,
            is_raw_latex=not skel_is_premasked,
            role=detected_role,
            is_abstract=is_abstract_role,
            allowed_compounds=allowed_compounds,
            allowed_jargon=allowed_jargon,
            include_coined_terms=True,
        ):
            if orig_strip and item.get("rule_id") == "SCOPE_MISREADING_STRESS_TEST":
                continue
            _add(item)

    return flags


_SKEL_DENSITY_HEADER_RE = re.compile(
    r"^\s*\[(ROLE|TRANSITION|POINTS|CONDITIONS|CAVEATS|LOCKED_TERMS)\](.*)$",
    re.IGNORECASE,
)
_SKEL_DENSITY_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.+)$")
_SKEL_DENSITY_WEIGHT_RE = re.compile(r"\[weight\s*:\s*([a-z_]+)\]", re.IGNORECASE)


def assess_skeleton_density(
    raw_skeleton: str,
    *,
    profile: str = "prl_main",
    rules: ProjectRules | None = None,
    entity_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Assess pre-draft Skeleton IR cognitive & entity load before handing off to Comet 4.0.

    Returns a structured `density_assessment` with `recommended_action` in
    ``{"keep", "prune_cut_candidates", "split_paragraph"}`` and, when splitting is
    recommended, a bullet-level `suggested_split` that routes `[CONDITIONS]`/`[CAVEATS]`
    bullets by symbol affinity. Never recommends splitting `[ROLE] abstract`.
    """
    norm = _normalize_newlines(raw_skeleton)
    role_match = re.search(
        r"^\s*\[ROLE\]\s*([A-Za-z_]+)\b",
        norm,
        re.IGNORECASE | re.MULTILINE,
    )
    detected_role = role_match.group(1).lower() if role_match else None
    is_abstract = detected_role == "abstract"

    resolved_profile = resolve_lint_profile(profile, text=norm, is_abstract=is_abstract)
    known_syms = set(rules.known_symbols) if rules else set()

    cur_sec = "POINTS"
    bullets: list[dict[str, Any]] = []
    for ln in norm.splitlines():
        hm = _SKEL_DENSITY_HEADER_RE.match(ln)
        if hm:
            cur_sec = hm.group(1).upper()
            continue
        if cur_sec == "LOCKED_TERMS":
            continue
        bm = _SKEL_DENSITY_BULLET_RE.match(ln)
        if not bm:
            continue
        raw_bullet = bm.group(1).strip()
        weights = [w.lower() for w in _SKEL_DENSITY_WEIGHT_RE.findall(raw_bullet)]
        is_cut = "cut_candidate" in weights
        clean_bullet = _SKEL_DENSITY_WEIGHT_RE.sub("", raw_bullet)
        clean_bullet, _ = extract_locked_terms(clean_bullet)
        clean_no_rigor = IR_TAG_RE.sub("", clean_bullet).strip()

        mres = mask_text(clean_no_rigor, mask_numbers=True, preserve_comments=False)
        phs = extract_placeholders(mres.masked)
        math_raws: list[str] = []
        for p in phs:
            if not p.startswith(("<MATH_", "<DMATH_")):
                continue
            if p in mres.mapping:
                math_raws.append(mres.mapping[p])
            elif entity_mapping and p in entity_mapping:
                math_raws.append(entity_mapping[p])

        new_stems = extract_prose_symbol_stems(math_raws, known_symbols=known_syms)
        active_stems = extract_prose_symbol_stems(math_raws, known_symbols=None)
        wc = prose_word_count(mres.masked)
        rwc = wc + len(phs)
        bullets.append(
            {
                "bullet_index": len(bullets),
                "section": cur_sec,
                "is_cut_candidate": is_cut,
                "text": clean_no_rigor,
                "word_count": wc,
                "reading_words": rwc,
                "placeholder_count": len(phs),
                "new_stems": new_stems,
                "active_stems": active_stems,
            }
        )

    def _compute_metrics(blist: list[dict[str, Any]]) -> dict[str, Any]:
        pts = sum(1 for b in blist if b["section"] == "POINTS")
        conds = sum(1 for b in blist if b["section"] == "CONDITIONS")
        cavs = sum(1 for b in blist if b["section"] == "CAVEATS")
        total_b = len(blist)
        skel_rw = sum(int(b["reading_words"]) for b in blist)
        est_w = round(skel_rw * 1.15)
        ph_cnt = sum(int(b["placeholder_count"]) for b in blist)
        new_syms = sorted(set().union(*(set(b["new_stems"]) for b in blist))) if blist else []
        act_syms = sorted(set().union(*(set(b["active_stems"]) for b in blist))) if blist else []
        return {
            "points_count": pts,
            "conditions_count": conds,
            "caveats_count": cavs,
            "total_bullets": total_b,
            "skeleton_words": skel_rw,
            "estimated_prose_words": est_w,
            "placeholder_count": ph_cnt,
            "distinct_new_symbols": len(new_syms),
            "distinct_active_symbols": len(act_syms),
        }

    if is_abstract:
        caps = {"bullets": 5, "words": 150, "placeholders": 8, "new_syms": 5, "active_syms": 6}
    elif resolved_profile == "sm_appendix":
        caps = {"bullets": 8, "words": 195, "placeholders": 14, "new_syms": 8, "active_syms": 10}
    else:
        caps = {"bullets": 6, "words": 165, "placeholders": 10, "new_syms": 6, "active_syms": 8}

    def _check_overload(m: dict[str, Any]) -> list[str]:
        reasons: list[str] = []
        if m["total_bullets"] > caps["bullets"]:
            reasons.append(f"bullets:{m['total_bullets']}>{caps['bullets']}")
        if m["estimated_prose_words"] > caps["words"]:
            reasons.append(f"est_words:{m['estimated_prose_words']}>{caps['words']}")
        if m["placeholder_count"] > caps["placeholders"]:
            reasons.append(f"placeholders:{m['placeholder_count']}>{caps['placeholders']}")
        if m["distinct_new_symbols"] > caps["new_syms"]:
            reasons.append(f"new_symbols:{m['distinct_new_symbols']}>{caps['new_syms']}")
        elif m["distinct_active_symbols"] > caps["active_syms"]:
            reasons.append(f"active_symbols:{m['distinct_active_symbols']}>{caps['active_syms']}")
        return reasons

    all_m = _compute_metrics(bullets)
    kept_bullets = [b for b in bullets if not b["is_cut_candidate"]]
    cut_bullets = [b for b in bullets if b["is_cut_candidate"]]
    pruned_m = _compute_metrics(kept_bullets)

    reasons_all = _check_overload(all_m)
    reasons_pruned = _check_overload(pruned_m)
    overloaded = bool(reasons_all)
    split_allowed = not is_abstract
    points_kept = [b for b in kept_bullets if b["section"] == "POINTS"]
    suggested_split: dict[str, Any] | None = None

    if not overloaded:
        rec_action = "prune_cut_candidates" if cut_bullets else "keep"
    elif cut_bullets and not reasons_pruned:
        rec_action = "prune_cut_candidates"
    elif split_allowed and len(points_kept) >= 3:
        rec_action = "split_paragraph"
        total_w = max(sum(int(b["reading_words"]) for b in points_kept), 1)
        total_l = max(
            sum(
                int(b["reading_words"]) + 4 * len(b["active_stems"]) + 2 * int(b["placeholder_count"])
                for b in points_kept
            ),
            1,
        )
        best_k = 0
        best_sc = -1e9
        cw = 0
        cl = 0
        for k in range(len(points_kept) - 1):
            b_cur = points_kept[k]
            b_nxt = points_kept[k + 1]
            cw += int(b_cur["reading_words"])
            cl += (
                int(b_cur["reading_words"])
                + 4 * len(b_cur["active_stems"])
                + 2 * int(b_cur["placeholder_count"])
            )
            wf = cw / total_w
            lf = cl / total_l
            sc = 0.8 * (1.0 - abs(lf - 0.5) * 2.0) + 0.6 * (1.0 - abs(wf - 0.5) * 2.0)
            nxt_txt = str(b_nxt["text"])
            if HARD_CAUSAL_OPEN_RE.match(nxt_txt):
                sc -= 2.5
            elif SOFT_ANAPHORIC_OPEN_RE.match(nxt_txt):
                sc -= 1.5
            if TOPIC_SHIFT_OPEN_RE.match(nxt_txt):
                sc += 1.2
            left_s: set[str] = set().union(*(set(x["active_stems"]) for x in points_kept[: k + 1]))
            right_s: set[str] = set().union(*(set(x["active_stems"]) for x in points_kept[k + 1 :]))
            if left_s or right_s:
                sc += 0.8 * (1.0 - jaccard_similarity(left_s, right_s))
            if sc > best_sc:
                best_sc = sc
                best_k = k

        p1_pts = points_kept[: best_k + 1]
        p2_pts = points_kept[best_k + 1 :]
        p1_syms: set[str] = set().union(*(set(x["active_stems"]) for x in p1_pts)) if p1_pts else set()
        p2_syms: set[str] = set().union(*(set(x["active_stems"]) for x in p2_pts)) if p2_pts else set()

        p1_conds: list[dict[str, Any]] = []
        p2_conds: list[dict[str, Any]] = []
        shared_conds: list[dict[str, Any]] = []
        for b in kept_bullets:
            if b["section"] == "POINTS":
                continue
            bs = set(b["active_stems"])
            ov1 = len(bs & p1_syms)
            ov2 = len(bs & p2_syms)
            if ov1 > ov2:
                p1_conds.append(b)
            elif ov2 > ov1:
                p2_conds.append(b)
            else:
                shared_conds.append(b)

        p1_all = p1_pts + p1_conds
        p2_all = p2_pts + p2_conds
        suggested_split = {
            "split_after_point_index": best_k,
            "paragraph_1_bullets": [
                {
                    "bullet_index": b["bullet_index"],
                    "section": b["section"],
                    "snippet": str(b["text"])[:75],
                }
                for b in p1_all
            ],
            "paragraph_2_bullets": [
                {
                    "bullet_index": b["bullet_index"],
                    "section": b["section"],
                    "snippet": str(b["text"])[:75],
                }
                for b in p2_all
            ],
            "shared_conditions_or_caveats": [
                {
                    "bullet_index": b["bullet_index"],
                    "section": b["section"],
                    "snippet": str(b["text"])[:75],
                }
                for b in shared_conds
            ],
            "dropped_cut_candidates": [
                {
                    "bullet_index": b["bullet_index"],
                    "section": b["section"],
                    "snippet": str(b["text"])[:75],
                }
                for b in cut_bullets
            ],
            "estimated_words_p1": round(sum(int(b["reading_words"]) for b in p1_all) * 1.15),
            "estimated_words_p2": round(sum(int(b["reading_words"]) for b in p2_all) * 1.15),
        }
    else:
        rec_action = "prune_cut_candidates"

    return {
        "profile": resolved_profile,
        "role": detected_role,
        "overloaded": overloaded,
        "split_allowed": split_allowed,
        "recommended_action": rec_action,
        "overload_reasons": reasons_all,
        "overload_reasons_after_prune": reasons_pruned,
        "metrics": all_m,
        "metrics_after_prune": pruned_m if cut_bullets else None,
        "cut_candidate_count": len(cut_bullets),
        "suggested_split": suggested_split,
    }


def check_skeleton_drift(
    original_text: str,
    skeleton_text: str,
    *,
    variant: str = "auto",
    mask_numbers: bool = True,
    rules: ProjectRules | None = None,
    context: PaperContext | None = None,
    approved_rephrases: dict[str, str] | None = None,
    profile: str = "prl_main",
    strict_density: bool = False,
    strict_alerts: bool = False,
) -> SkeletonCheckReport:
    """Validate Step-1 fidelity (Original Draft -> Paragraph Skeleton IR).

    Handles raw LaTeX inputs, already-masked inputs, and raw-original + masked-skeleton
    pairs cleanly, including reordered LaTeX entities, split/reordered citations, and CRLF line endings.
    """
    original_text = _normalize_newlines(original_text)
    skeleton_text = _normalize_newlines(skeleton_text)
    skeleton_no_weights, weight_summary = extract_skeleton_weights(
        skeleton_text, drop_cut_candidates=False
    )
    cut_candidates = list(weight_summary.get("cut_candidate", []))
    skeleton_clean, extracted_locked_terms = extract_locked_terms(skeleton_no_weights)

    effective_rules, effective_acronyms, merged_rephrases = merge_rules_and_context(
        rules=rules,
        context=context,
    )
    if approved_rephrases:
        merged_rephrases.update(approved_rephrases)

    if variant == "auto":
        detected_variant = (
            "physanchor_ir"
            if ("[POINTS]" in skeleton_clean or "[ROLE]" in skeleton_clean)
            else "plain_bullets"
        )
    elif variant in ("physanchor_ir", "plain_bullets"):
        detected_variant = variant
    else:
        raise ValueError(
            f"Unsupported skeleton variant '{variant}'. Expected 'auto', 'physanchor_ir', or 'plain_bullets'."
        )

    orig_strip = original_text.strip()
    skel_strip = skeleton_clean.strip()

    active_proj_terms, active_proj_preds = select_active_project_locks(orig_strip, effective_rules)
    all_report_locked_terms = list(extracted_locked_terms)
    seen_rep_locked = {t.lower() for t in all_report_locked_terms}
    for t in [*active_proj_terms, *(str(p.get("term", "")).strip() for p in active_proj_preds)]:
        if t and t.lower() not in seen_rep_locked:
            seen_rep_locked.add(t.lower())
            all_report_locked_terms.append(t)

    def _append_missing_project_locks(target_text: str, alerts_list: list[DriftAlert]) -> None:
        miss: list[str] = []
        if active_proj_terms:
            _, m_terms, _ = check_and_restore_locked_terms(target_text, active_proj_terms)
            miss.extend(m_terms)
        if active_proj_preds:
            _, m_preds = match_locked_predicates(target_text, active_proj_preds)
            seen_m = {x.lower() for x in miss}
            for pred in m_preds:
                pt = str(pred.get("term", "")).strip()
                if pt and pt.lower() not in seen_m:
                    seen_m.add(pt.lower())
                    miss.append(pt)
        if miss:
            alerts_list.append(
                DriftAlert(
                    code="MISSING_LOCKED_TERM",
                    severity="high",
                    detail=f"Project locked term(s) or predicate(s) from original missing in skeleton ({', '.join(miss)}).",
                    original_matches=miss,
                    candidate_matches=[],
                )
            )

    def _apply_strict_alerts(alerts_list: list[DriftAlert], errors_list: list[str]) -> None:
        if not strict_alerts:
            return
        for alert in alerts_list:
            if alert.severity == "high":
                tag = f"high_drift_alert:{alert.code}"
                if tag not in errors_list:
                    errors_list.append(tag)

    orig_pre_ph = extract_placeholders(orig_strip)
    skel_pre_ph = extract_placeholders(skel_strip)
    has_comment_ph = bool(re.search(r"<COMMENT_\d+>", skel_strip))

    orig_m = mask_text(orig_strip, mask_numbers=mask_numbers, preserve_comments=has_comment_ph)
    orig_is_premasked = bool(orig_pre_ph and orig_m.total_placeholders == 0)
    input_vague = _collect_input_vague_phrases(
        orig_strip,
        is_raw_latex=not orig_is_premasked,
        known_acronyms=effective_acronyms or None,
        rules=effective_rules,
    )

    role_match = re.search(
        r"^\s*\[ROLE\]\s*([A-Za-z_]+)\b",
        skeleton_clean,
        re.IGNORECASE | re.MULTILINE,
    )
    detected_role = role_match.group(1).lower() if role_match else None
    is_abstract_role = detected_role == "abstract"

    weight_warnings: list[str] = []
    if cut_candidates:
        weight_warnings.append(f"unpruned_cut_candidates:{len(cut_candidates)}")

    if not skel_strip:
        orig_m_empty = mask_text(orig_strip, mask_numbers=mask_numbers, preserve_comments=False)
        phase15_flags = _collect_phase15_flags(
            orig_strip,
            "",
            orig_is_premasked=orig_is_premasked,
            skel_is_premasked=False,
            detected_role=detected_role,
            is_abstract_role=is_abstract_role,
            effective_rules=effective_rules,
        )
        return SkeletonCheckReport(
            passed=False,
            detected_variant=detected_variant,
            hard_errors=["empty_skeleton"],
            warnings=list(weight_warnings),
            drift_alerts=[],
            word_ratio=0.0,
            original_word_count=prose_word_count(orig_m_empty.masked),
            skeleton_word_count=0,
            input_vague_phrases=input_vague,
            locked_terms=all_report_locked_terms,
            weight_summary=weight_summary,
            cut_candidates=cut_candidates,
            phase15_flags=phase15_flags,
        )

    skel_m = mask_text(skel_strip, mask_numbers=mask_numbers, preserve_comments=has_comment_ph)
    skel_is_premasked = bool(skel_pre_ph and skel_m.total_placeholders == 0)
    phase15_flags = _collect_phase15_flags(
        orig_strip,
        skel_strip,
        orig_is_premasked=orig_is_premasked,
        skel_is_premasked=skel_is_premasked,
        detected_role=detected_role,
        is_abstract_role=is_abstract_role,
        effective_rules=effective_rules,
    )

    hard_errors: list[str] = []
    warnings: list[str] = list(weight_warnings)

    def _apply_skeleton_density(entity_map: dict[str, str] | None = None) -> dict[str, Any]:
        assessment = assess_skeleton_density(
            skeleton_text,
            profile=profile,
            rules=effective_rules,
            entity_mapping=entity_map,
        )
        if assessment.get("overloaded"):
            warn_tag = f"skeleton_overload:{assessment['recommended_action']}"
            if warn_tag not in warnings:
                warnings.append(warn_tag)
            unprunable_reasons = assessment.get("overload_reasons_after_prune") or []
            if strict_density and unprunable_reasons:
                err_tag = f"skeleton_overload:{','.join(unprunable_reasons[:3])}"
                if err_tag not in hard_errors:
                    hard_errors.append(err_tag)
        return assessment

    # Case A: Both already masked (no raw LaTeX detected)
    if orig_pre_ph and skel_pre_ph and orig_m.total_placeholders == 0 and skel_m.total_placeholders == 0:
        vrep = validate_skeleton(orig_strip, skel_strip, prompt_variant=detected_variant)
        hard_errors.extend(vrep.hard_errors)
        warnings.extend(vrep.warnings)
        density_assessment = _apply_skeleton_density()
        orig_prose = _clean_prose_for_drift(orig_strip, strip_ir_tags=False)
        skel_prose = _clean_prose_for_drift(skel_strip, strip_ir_tags=True)
        drift_alerts = _run_drift_alerts(
            orig_m,
            skel_m,
            orig_prose=orig_prose,
            cand_prose=skel_prose,
            cand_raw=skel_strip,
            orig_raw=orig_strip,
            cand_raw_for_rigor=skel_strip,
            include_missing_terms=False,
            include_entity_binding=True,
            include_math_num_binding=False,
            orig_is_skeleton=False,
            cand_is_skeleton=True,
            approved_rephrases=merged_rephrases or None,
            locked_predicates=active_proj_preds or None,
        )
        _append_missing_project_locks(skel_strip, drift_alerts)
        _apply_strict_alerts(drift_alerts, hard_errors)
        return SkeletonCheckReport(
            passed=(len(hard_errors) == 0),
            detected_variant=detected_variant,
            hard_errors=hard_errors,
            warnings=warnings,
            drift_alerts=drift_alerts,
            word_ratio=vrep.word_ratio,
            original_word_count=vrep.source_word_count,
            skeleton_word_count=vrep.candidate_word_count,
            input_vague_phrases=input_vague,
            locked_terms=all_report_locked_terms,
            weight_summary=weight_summary,
            cut_candidates=cut_candidates,
            phase15_flags=phase15_flags,
            density_assessment=density_assessment,
        )

    # Case B: Raw original + already-masked skeleton (e.g., user ran `asr mask` then wrote masked skeleton)
    if not orig_pre_ph and orig_m.total_placeholders > 0 and skel_pre_ph:
        vrep = validate_skeleton(orig_m.masked, skel_strip, prompt_variant=detected_variant)
        hard_errors.extend(vrep.hard_errors)
        warnings.extend(vrep.warnings)
        density_assessment = _apply_skeleton_density(entity_map=orig_m.mapping)
        # Unmask skeleton with original mapping (non-strict) so math/sign drift alerts can inspect interiors
        skel_unmasked = unmask_text(skel_strip, orig_m.mapping, strict=False)
        skel_unmasked_m = mask_text(skel_unmasked, mask_numbers=mask_numbers, preserve_comments=has_comment_ph)
        orig_prose = _clean_prose_for_drift(orig_m.masked, strip_ir_tags=False)
        skel_prose = _clean_prose_for_drift(skel_strip, strip_ir_tags=True)
        drift_alerts = _run_drift_alerts(
            orig_m,
            skel_unmasked_m,
            orig_prose=orig_prose,
            cand_prose=skel_prose,
            cand_raw=skel_unmasked,
            orig_raw=orig_strip,
            cand_raw_for_rigor=skel_strip,
            include_missing_terms=False,
            include_entity_binding=True,
            include_math_num_binding=False,
            orig_is_skeleton=False,
            cand_is_skeleton=True,
            approved_rephrases=merged_rephrases or None,
            locked_predicates=active_proj_preds or None,
        )
        _append_missing_project_locks(skel_unmasked, drift_alerts)
        _apply_strict_alerts(drift_alerts, hard_errors)
        return SkeletonCheckReport(
            passed=(len(hard_errors) == 0),
            detected_variant=detected_variant,
            hard_errors=hard_errors,
            warnings=warnings,
            drift_alerts=drift_alerts,
            word_ratio=vrep.word_ratio,
            original_word_count=vrep.source_word_count,
            skeleton_word_count=vrep.candidate_word_count,
            input_vague_phrases=input_vague,
            locked_terms=all_report_locked_terms,
            weight_summary=weight_summary,
            cut_candidates=cut_candidates,
            phase15_flags=phase15_flags,
            density_assessment=density_assessment,
        )

    # Case C: Raw original + Raw skeleton (or plain prose with zero LaTeX entities)
    orig_entities = _extract_entities_from_mask(orig_m)
    skel_entities = _extract_entities_from_mask(skel_m)
    _summary, entity_errors = _compare_entities(orig_entities, skel_entities)
    hard_errors.extend(entity_errors)

    # Also verify any literal pre-existing placeholders if present
    if orig_pre_ph or skel_pre_ph:
        o_ph_c = Counter(orig_pre_ph)
        s_ph_c = Counter(skel_pre_ph)
        if o_ph_c != s_ph_c:
            miss_ph = sorted((o_ph_c - s_ph_c).elements())
            extra_ph = sorted((s_ph_c - o_ph_c).elements())
            if miss_ph:
                hard_errors.append(f"missing_placeholders:{','.join(miss_ph)}")
            if extra_ph:
                hard_errors.append(f"extra_or_duplicated_placeholders:{','.join(extra_ph)}")

    # Canonicalize placeholder IDs by entity content so reordered LaTeX passes `validate_skeleton`
    orig_canon, skel_canon = _canonicalize_masked_pair(orig_m, skel_m)
    vrep = validate_skeleton(orig_canon, skel_canon, prompt_variant=detected_variant)

    # Merge structural errors from `validate_skeleton` without duplicating raw entity placeholder diffs
    for err in vrep.hard_errors:
        if err.startswith(("missing_placeholders:", "extra_or_duplicated_placeholders:")):
            continue
        hard_errors.append(err)
    warnings.extend(vrep.warnings)
    density_assessment = _apply_skeleton_density()

    orig_prose = _clean_prose_for_drift(orig_m.masked, strip_ir_tags=False)
    skel_prose = _clean_prose_for_drift(skel_m.masked, strip_ir_tags=True)
    drift_alerts = _run_drift_alerts(
        orig_m,
        skel_m,
        orig_prose=orig_prose,
        cand_prose=skel_prose,
        cand_raw=skel_strip,
        orig_raw=orig_strip,
        cand_raw_for_rigor=skel_strip,
        include_missing_terms=False,
        include_entity_binding=True,
        include_math_num_binding=False,
        orig_is_skeleton=False,
        cand_is_skeleton=True,
        approved_rephrases=merged_rephrases or None,
        locked_predicates=active_proj_preds or None,
    )
    _append_missing_project_locks(skel_strip, drift_alerts)
    _apply_strict_alerts(drift_alerts, hard_errors)

    return SkeletonCheckReport(
        passed=(len(hard_errors) == 0),
        detected_variant=detected_variant,
        hard_errors=hard_errors,
        warnings=warnings,
        drift_alerts=drift_alerts,
        word_ratio=vrep.word_ratio,
        original_word_count=vrep.source_word_count,
        skeleton_word_count=vrep.candidate_word_count,
        input_vague_phrases=input_vague,
        locked_terms=all_report_locked_terms,
        weight_summary=weight_summary,
        cut_candidates=cut_candidates,
        phase15_flags=phase15_flags,
        density_assessment=density_assessment,
    )


# ---------------------------------------------------------------------------
# Claim Checklist Construction & Optional PhysAnchor Dynamic Lint
# ---------------------------------------------------------------------------

_SENT_ABBR_RE = re.compile(
    r"\b(?:Fig|Figs|Eq|Eqs|Ref|Refs|Sec|Secs|App|Tab|Ch|Vol|No|"
    r"Thm|Thms|Prop|Props|Lem|Lems|Cor|Cors|Def|Defs|"
    r"cf|vs|i\.e|e\.g|et\s+al|Dr|Prof)\.",
    re.IGNORECASE,
)
_BULLET_LINE_RE = re.compile(r"^\s*[-*•]\s+(.+)$")


def _dmath_boundary_mode(raw_dmath: str) -> str:
    """Classify whether a display-math block ends mid-sentence, explicitly ends a sentence, or is neutral."""
    if not raw_dmath:
        return "neutral"
    inner = _extract_math_interior(raw_dmath)
    inner = _LABEL_IN_MATH_RE.sub(" ", inner)
    inner = re.sub(r"\\(?:nonumber|notag)\b|\\tag\*?\{[^{}]*\}", " ", inner)
    inner = re.sub(r"(?:\\(?:quad|qquad|,|;|!|:)|~|\s)+$", "", inner)
    # Unwrap trailing `\text{...}` / `\mathrm{...}` if present so terminal punctuation inside `\text{...}` is seen
    m_trail_txt = re.search(r"\\(?:text|textrm|mathrm)\{([^{}]*)\}\s*$", inner)
    if m_trail_txt:
        inner = (inner[: m_trail_txt.start()] + " " + m_trail_txt.group(1)).rstrip()
        inner = re.sub(r"(?:\\(?:quad|qquad|,|;|!|:)|~|\s)+$", "", inner)
    if not inner:
        return "neutral"
    if inner[-1] in ",;:=+-":
        return "mid_sentence"
    if inner[-1] in ".!?":
        return "sentence_end"
    return "neutral"


def _split_raw_sentences(original_text: str, *, mask_numbers: bool = True) -> list[str]:
    """Split raw LaTeX text into sentences while preserving abbreviations and math blocks."""
    text = _normalize_newlines(original_text).strip()
    if not text:
        return []
    m_res = mask_text(text, mask_numbers=mask_numbers, preserve_comments=False)
    masked = m_res.masked
    protected = _SENT_ABBR_RE.sub(lambda m: m.group(0).replace(".", "_DOT_"), masked)
    protected = ABBR_DOT_RE.sub(lambda m: m.group(0).replace(".", "_DOT_"), protected)

    # Mark sentence boundaries immediately following display-math blocks `<DMATH_k>`
    def _mark_dmath_break(m: re.Match[str]) -> str:
        tok = m.group(1)
        nxt = m.group(2)
        mode = _dmath_boundary_mode(m_res.mapping.get(tok, ""))
        if mode == "mid_sentence":
            return m.group(0)
        if mode == "sentence_end":
            return f"{tok}\x1f{nxt}"
        # Neutral / pre-masked `<DMATH_k>`: split before capitalized new sentence (`By ...`, `(See ...)`)
        # or equation-reference subject (`(<REF_3>) yields ...`, not trailing `(<REF_3>).`)
        if re.match(r"^(?:[A-Z]|\([A-Z])", nxt):
            return f"{tok}\x1f{nxt}"
        if re.match(r"^\(<(?:REF|CITE)_[1-9]\d*>\)\s+[A-Za-z]{2,}", nxt):
            return f"{tok}\x1f{nxt}"
        return m.group(0)

    protected = re.sub(
        r"(<DMATH_[1-9]\d*>)\s+(\(<(?:REF|CITE)_[1-9]\d*>\)\s+[A-Za-z]{2,}|\([A-Z]|[A-Z0-9(\[<\"'`\\])",
        _mark_dmath_break,
        protected,
    )

    raw_chunks = re.split(
        r"\x1f|(?:(?<=[.!?])|(?<=[.!?][)\]'\"])|(?<=[.!?]''))\s+(?=[A-Z0-9(\[<\"'`\\])",
        protected,
    )
    sentences: list[str] = []
    for chunk in raw_chunks:
        cleaned = chunk.replace("_DOT_", ".").strip()
        if not cleaned:
            continue
        restored = unmask_text(cleaned, m_res.mapping, strict=False).strip()
        if restored:
            sentences.append(restored)
    return sentences


def _extract_anchors_for_item(text: str, *, mask_numbers: bool = True) -> list[str]:
    m_res = mask_text(text, mask_numbers=mask_numbers, preserve_comments=False)
    anchors: list[str] = []
    seen: set[str] = set()
    for val in m_res.mapping.values():
        v = val.strip()
        if v and v not in seen:
            seen.add(v)
            anchors.append(v)
    return anchors


def _find_related_alerts(
    item_text: str,
    drift_alerts: list[DriftAlert],
    *,
    attach_unmatched_global: bool = False,
) -> list[str]:
    low = item_text.lower()
    related: list[str] = []
    for alert in drift_alerts:
        matched = False
        if not alert.original_matches and attach_unmatched_global:
            matched = True
        for token in alert.original_matches:
            t = token.strip()
            if not t:
                continue
            if t.startswith("math:"):
                sym = t[5:]
                if sym in item_text:
                    matched = True
                    break
            elif t.startswith("\\"):
                # Match normalized TeX operator variants (\le / \leq, \ge / \geq, \neq / \ne)
                variants = [t]
                if t == "\\le":
                    variants.extend(["\\leq", "\\leqslant", "<=", "≤"])
                elif t == "\\ge":
                    variants.extend(["\\geq", "\\geqslant", ">=", "≥"])
                elif t == "\\neq":
                    variants.extend(["\\ne", "!=", "≠"])
                elif t == "\\sim":
                    variants.extend(["\\simeq", "≃", "∼"])
                elif t == "\\pm":
                    variants.append("±")
                elif t == "\\mp":
                    variants.append("∓")
                if any(v in item_text for v in variants):
                    matched = True
                    break
            elif t in ("<", ">", "+1", "-1") or "$" in t or "\\(" in t or "\\[" in t or t.startswith("<"):
                if t in item_text or t.lower() in low:
                    matched = True
                    break
            elif not (t[0].isalnum() or t[0] == "_") or not (t[-1].isalnum() or t[-1] == "_"):
                if t.lower() in low:
                    matched = True
                    break
            else:
                if re.search(rf"\b{re.escape(t.lower())}\b", low):
                    matched = True
                    break
        if matched and alert.code not in related:
            related.append(alert.code)
    return related


def _build_claim_checklist(
    original_text: str,
    skeleton_text: str | None,
    drift_alerts: list[DriftAlert],
    *,
    mask_numbers: bool = True,
) -> list[ClaimCheckItem]:
    items: list[ClaimCheckItem] = []

    sentences = _split_raw_sentences(original_text, mask_numbers=mask_numbers)
    single_sent = len(sentences) == 1
    for idx, sent in enumerate(sentences, start=1):
        items.append(
            ClaimCheckItem(
                id=f"S{idx}",
                source="original_sentence",
                text=sent,
                latex_anchors=_extract_anchors_for_item(sent, mask_numbers=mask_numbers),
                related_alerts=_find_related_alerts(
                    sent, drift_alerts, attach_unmatched_global=single_sent
                ),
            )
        )

    if skeleton_text and skeleton_text.strip():
        section = "skeleton_point"
        p_idx = 0
        for line in _normalize_newlines(skeleton_text).splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            upper = stripped.upper()
            if upper.startswith("[POINTS]"):
                section = "skeleton_point"
                continue
            if upper.startswith("[CONDITIONS]"):
                section = "skeleton_condition"
                continue
            if upper.startswith("[CAVEATS]"):
                section = "skeleton_caveat"
                continue
            if upper.startswith(("[ROLE]", "[TRANSITION]")):
                continue
            m_bullet = _BULLET_LINE_RE.match(line)
            if m_bullet:
                p_idx += 1
                bullet_text = m_bullet.group(1).strip()
                items.append(
                    ClaimCheckItem(
                        id=f"P{p_idx}",
                        source=section,
                        text=bullet_text,
                        latex_anchors=_extract_anchors_for_item(bullet_text, mask_numbers=mask_numbers),
                        related_alerts=_find_related_alerts(bullet_text, drift_alerts),
                    )
                )

    return items


def _run_optional_physanchor_lint(physanchor_toml: Path | str | None) -> dict[str, Any] | None:
    if physanchor_toml is None:
        return None
    toml_path = Path(physanchor_toml)
    if not toml_path.is_file():
        return {
            "ran": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "note": f"physanchor manifest not found: {toml_path}",
        }
    cli = shutil.which("physanchor")
    if cli is None:
        return {
            "ran": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "note": "physanchor CLI not installed; skipped dynamic lint",
        }
    try:
        proc = subprocess.run(
            [cli, "lint", "--manifest", str(toml_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            check=False,
        )
        return {
            "ran": True,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "note": f"physanchor lint exited with code {proc.returncode}",
        }
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return {
            "ran": False,
            "returncode": None,
            "stdout": out,
            "stderr": err,
            "note": "physanchor lint timed out after 10s",
        }
    except OSError as exc:
        return {
            "ran": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "note": f"Failed to execute physanchor lint: {exc}",
        }


def _summarize_premasked_placeholders(
    orig_ph: list[str],
    cand_ph: list[str],
    *,
    orig_min: Counter[str] | None = None,
    orig_max: Counter[str] | None = None,
) -> dict[str, dict[str, int]]:
    kind_map = {
        "DMATH": "math",
        "MATH": "math",
        "CITE": "citations",
        "REF": "refs",
        "LABEL": "labels",
        "MACRO": "macros",
        "NUM": "numbers",
    }
    lo_counts = orig_min if orig_min is not None else Counter(orig_ph)
    hi_counts = orig_max if orig_max is not None else Counter(lo_counts)
    orig_min_by_cls: dict[str, Counter[str]] = {c: Counter() for c in ("math", "citations", "refs", "labels", "macros", "numbers")}
    orig_max_by_cls: dict[str, Counter[str]] = {c: Counter() for c in ("math", "citations", "refs", "labels", "macros", "numbers")}
    cand_by_cls: dict[str, Counter[str]] = {c: Counter() for c in ("math", "citations", "refs", "labels", "macros", "numbers")}
    for tok, cnt in lo_counts.items():
        m = PLACEHOLDER_RE.fullmatch(tok)
        if m and m.group("kind") in kind_map:
            orig_min_by_cls[kind_map[m.group("kind")]][tok] += cnt
    for tok, cnt in hi_counts.items():
        m = PLACEHOLDER_RE.fullmatch(tok)
        if m and m.group("kind") in kind_map:
            orig_max_by_cls[kind_map[m.group("kind")]][tok] += cnt
    for tok in cand_ph:
        m = PLACEHOLDER_RE.fullmatch(tok)
        if m and m.group("kind") in kind_map:
            cand_by_cls[kind_map[m.group("kind")]][tok] += 1

    summary: dict[str, dict[str, int]] = {}
    for cls in ("math", "citations", "refs", "labels", "macros", "numbers"):
        a_min = orig_min_by_cls[cls]
        a_max = orig_max_by_cls[cls]
        b = cand_by_cls[cls]
        missing, extra = diff_placeholder_bounds(b, a_min, a_max)
        summary[cls] = {
            "original_count": sum(a_min.values()),
            "candidate_count": sum(b.values()),
            "missing": len(missing),
            "extra": len(extra),
        }
    return summary


def _collect_missing_premises(
    orig_strip: str,
    cand_strip: str,
    cand_m: MaskResult,
    cand_prose: str,
    drift_alerts: list[DriftAlert],
    missing_locked_terms: list[str],
) -> list[str]:
    """Build an actionable, deduplicated list of dropped premises ready for guided redraft."""
    missing: list[str] = []
    seen_lower: set[str] = set()

    def _add(item: str) -> None:
        cleaned = re.sub(r"\s+", " ", item.strip())
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            missing.append(cleaned)

    for term in missing_locked_terms:
        _add(term)

    orig_premises = extract_mandatory_premises(orig_strip)
    if orig_premises["math_conditions"]:
        cand_math_norms = {
            _normalize_math(raw)
            for tok, raw in cand_m.mapping.items()
            if tok.startswith(("<MATH_", "<DMATH_"))
        }
        for mc in orig_premises["math_conditions"]:
            if _normalize_math(mc) not in cand_math_norms and mc not in cand_strip:
                _add(mc)

    for alert in drift_alerts:
        if alert.code == "MISSING_MATH_QUALIFIER":
            for match in alert.original_matches:
                _add(match)

    for pq in orig_premises["prose_qualifiers"]:
        if not is_prose_qualifier_present(pq, cand_prose, is_clean_prose=True):
            _add(pq)

    for alert in drift_alerts:
        if alert.code in ("DROPPED_CONDITION", "CONCEPT_SUBSTITUTION", "DROPPED_TERM_GLOSS"):
            for match in alert.original_matches:
                _add(match)
        elif alert.code == "NEGATION_SHIFT" and "weak_neg:" in alert.detail:
            m_wn = re.search(r"weak_neg:(\d+)->(\d+)", alert.detail)
            if m_wn and int(m_wn.group(2)) < int(m_wn.group(1)):
                weak_origs = [m for m in alert.original_matches if _WEAK_NEG_RE.fullmatch(m.strip())]
                added_weak = False
                for wm in weak_origs:
                    if not re.search(rf"\b{re.escape(wm)}\b", cand_prose, re.IGNORECASE):
                        _add(wm)
                        added_weak = True
                if not added_weak and weak_origs:
                    _add(weak_origs[0])

    return missing


def compute_audit_density_comparison(
    orig_text: str,
    cand_text: str,
    *,
    is_raw_latex: bool = True,
    orig_mask_res: MaskResult | None = None,
    cand_mask_res: MaskResult | None = None,
    rules: ProjectRules | None = None,
    prior_symbols: set[str] | None = None,
    exempt_symbols: set[str] | None = None,
    profile: str = "auto",
) -> tuple[dict[str, Any], DriftAlert | None]:
    """Compare original vs candidate concept density & sentence load and emit medium `DENSITY_REGRESSION`.

    Reuses pre-computed `orig_mask_res` / `cand_mask_res` when supported by `mentor_lint`
    helpers, reads optional `prose_cognitive_load` safely, and guards against false positives
    when prose is tightened while preserving identical math symbols.
    """
    probe_text = f"{orig_text}\n{cand_text}" if (profile or "auto").strip().lower() == "auto" else cand_text
    resolved = resolve_lint_profile(profile, text=probe_text)

    o_dens = _call_with_supported_kwargs(
        compute_concept_density,
        orig_text,
        is_raw_latex=is_raw_latex,
        rules=rules,
        profile=resolved,
        prior_symbols=prior_symbols,
        exempt_symbols=exempt_symbols,
        mask_res=orig_mask_res,
    )
    c_dens = _call_with_supported_kwargs(
        compute_concept_density,
        cand_text,
        is_raw_latex=is_raw_latex,
        rules=rules,
        profile=resolved,
        prior_symbols=prior_symbols,
        exempt_symbols=exempt_symbols,
        mask_res=cand_mask_res,
    )
    o_sent = _call_with_supported_kwargs(
        analyze_sentence_load,
        orig_text,
        is_raw_latex=is_raw_latex,
        profile=resolved,
        mask_res=orig_mask_res,
    )
    c_sent = _call_with_supported_kwargs(
        analyze_sentence_load,
        cand_text,
        is_raw_latex=is_raw_latex,
        profile=resolved,
        mask_res=cand_mask_res,
    )

    long_cap = int(c_sent["long_sentence_cap"])
    o_load = float(o_dens["concept_load"])
    c_load = float(c_dens["concept_load"])
    d_load = round(c_load - o_load, 2)
    d_dens = round(
        float(c_dens["concept_density_per_100w"]) - float(o_dens["concept_density_per_100w"]),
        2,
    )
    d_max_sw = int(c_sent["max_sentence_words"]) - int(o_sent["max_sentence_words"])
    d_parens = int(c_sent["prose_paren_count"]) - int(o_sent["prose_paren_count"])
    d_max_sp = int(c_sent["max_sentence_parens"]) - int(o_sent["max_sentence_parens"])

    o_prose_load = float(o_dens.get("prose_cognitive_load", 0.0) or 0.0)
    c_prose_load = float(c_dens.get("prose_cognitive_load", 0.0) or 0.0)
    o_prose_dens = float(o_dens.get("prose_density_per_100w", 0.0) or 0.0)
    c_prose_dens = float(c_dens.get("prose_density_per_100w", 0.0) or 0.0)
    d_prose_load = round(c_prose_load - o_prose_load, 2)
    d_prose_dens = round(c_prose_dens - o_prose_dens, 2)

    reg_reasons: list[str] = []
    if int(c_sent["max_sentence_words"]) > long_cap and d_max_sw >= 8:
        reg_reasons.append(
            f"max_sentence_words:{o_sent['max_sentence_words']}->{c_sent['max_sentence_words']}(cap={long_cap})"
        )
    if (int(c_sent["max_sentence_parens"]) >= 2 and d_max_sp >= 1) or (
        int(c_sent["prose_paren_count"]) >= 3 and d_parens >= 2
    ):
        reg_reasons.append(
            f"prose_parens:{o_sent['prose_paren_count']}(max {o_sent['max_sentence_parens']}/sent)->"
            f"{c_sent['prose_paren_count']}(max {c_sent['max_sentence_parens']}/sent)"
        )
    if bool(c_dens["triggered"]) and d_load >= 2.0 and d_dens >= 1.5:
        reg_reasons.append(
            f"concept_load:{o_dens['concept_load']}->{c_dens['concept_load']} "
            f"({o_dens['concept_density_per_100w']}->{c_dens['concept_density_per_100w']}/100w)"
        )
    if bool(c_dens.get("prose_load_triggered")) and d_prose_load >= 2.0 and d_prose_dens >= 2.0:
        reg_reasons.append(
            f"prose_cognitive_load:{o_prose_load:.1f}->{c_prose_load:.1f} "
            f"({o_prose_dens:.1f}->{c_prose_dens:.1f}/100w)"
        )

    improved = not reg_reasons and (
        (int(o_sent["max_sentence_words"]) > long_cap and d_max_sw <= -6)
        or (int(o_sent["prose_paren_count"]) >= 2 and d_parens <= -1)
        or (bool(o_dens["triggered"]) and d_load <= -2.0)
        or (bool(o_dens.get("prose_load_triggered")) and d_prose_load <= -2.0)
    )
    verdict = "regressed" if reg_reasons else ("improved" if improved else "neutral")

    comp: dict[str, Any] = {
        "profile": resolved,
        "original": {
            "word_count": int(o_dens["word_count"]),
            "concept_load": o_dens["concept_load"],
            "concept_density_per_100w": float(o_dens["concept_density_per_100w"]),
            "prose_cognitive_load": o_prose_load,
            "prose_density_per_100w": o_prose_dens,
            "max_sentence_words": int(o_sent["max_sentence_words"]),
            "long_sentence_count": int(o_sent["long_sentence_count"]),
            "prose_paren_count": int(o_sent["prose_paren_count"]),
            "max_sentence_parens": int(o_sent["max_sentence_parens"]),
            "sentence_load_level": str(o_sent["sentence_load_level"]),
        },
        "candidate": {
            "word_count": int(c_dens["word_count"]),
            "concept_load": c_dens["concept_load"],
            "concept_density_per_100w": float(c_dens["concept_density_per_100w"]),
            "prose_cognitive_load": c_prose_load,
            "prose_density_per_100w": c_prose_dens,
            "max_sentence_words": int(c_sent["max_sentence_words"]),
            "long_sentence_count": int(c_sent["long_sentence_count"]),
            "prose_paren_count": int(c_sent["prose_paren_count"]),
            "max_sentence_parens": int(c_sent["max_sentence_parens"]),
            "sentence_load_level": str(c_sent["sentence_load_level"]),
        },
        "delta": {
            "word_count": int(c_dens["word_count"]) - int(o_dens["word_count"]),
            "concept_load": d_load,
            "concept_density_per_100w": d_dens,
            "prose_cognitive_load": d_prose_load,
            "prose_density_per_100w": d_prose_dens,
            "max_sentence_words": d_max_sw,
            "prose_paren_count": d_parens,
            "max_sentence_parens": d_max_sp,
        },
        "verdict": verdict,
        "regression_reasons": reg_reasons,
    }

    alert: DriftAlert | None = None
    if reg_reasons:
        alert = DriftAlert(
            code="DENSITY_REGRESSION",
            severity="medium",
            detail=(
                f"Candidate is denser or harder to parse than original ({'; '.join(reg_reasons)}) — "
                "split long compound sentences or weave parentheticals into prose."
            ),
            original_matches=[
                f"max_sent={o_sent['max_sentence_words']}w",
                f"parens={o_sent['prose_paren_count']}",
                f"load={o_dens['concept_load']}",
            ],
            candidate_matches=[
                f"max_sent={c_sent['max_sentence_words']}w",
                f"parens={c_sent['prose_paren_count']}",
                f"load={c_dens['concept_load']}",
            ],
        )
    return comp, alert


# ---------------------------------------------------------------------------
# Public API 2: audit_draft (Cross-Step Original <-> Candidate Audit)
# ---------------------------------------------------------------------------


def audit_draft(
    original_text: str,
    candidate_text: str,
    *,
    skeleton_text: str | None = None,
    validation_config: ValidationConfig | None = None,
    physanchor_toml: Path | str | None = None,
    known_acronyms: set[str] | None = None,
    mask_numbers: bool = True,
    rules: ProjectRules | None = None,
    context: PaperContext | None = None,
    approved_rephrases: dict[str, str] | None = None,
    locked_terms: list[str] | None = None,
    strict_alerts: bool = False,
    profile: str = "auto",
) -> AuditReport:
    """Run deterministic cross-step fidelity audit between original draft and candidate prose."""
    cfg = validation_config or ValidationConfig()
    hard_errors: list[str] = []

    effective_rules, effective_acronyms, merged_rephrases = merge_rules_and_context(
        rules=rules,
        context=context,
        extra_known_acronyms=known_acronyms,
    )
    prior_syms = (
        {s.strip() for s in context.defined_symbols if s and s.strip()}
        if context is not None and context.defined_symbols
        else None
    )
    if rules is not None:
        exempt_syms: set[str] | None = {s.strip() for s in rules.known_symbols if s and s.strip()}
    elif context is not None:
        exempt_syms = set()
    else:
        exempt_syms = None
    if approved_rephrases:
        merged_rephrases.update(approved_rephrases)

    orig_strip = _normalize_newlines(original_text).strip()
    cand_strip = _normalize_newlines(candidate_text).strip()

    skel_locked: list[str] = []
    if skeleton_text is not None:
        skel_norm, skel_locked = extract_locked_terms(_normalize_newlines(skeleton_text))
    else:
        skel_norm = None

    lock_probe_src = f"{orig_strip}\n{skel_norm}" if skel_norm else orig_strip
    active_proj_terms, active_proj_preds = select_active_project_locks(lock_probe_src, effective_rules)

    merged_locked_terms: list[str] = []
    seen_locked: set[str] = set()
    for raw_term in [*skel_locked, *(locked_terms or []), *active_proj_terms]:
        term = raw_term.strip()
        if term and term not in seen_locked:
            seen_locked.add(term)
            merged_locked_terms.append(term)

    report_locked_terms = list(merged_locked_terms)
    seen_rep_locked = {t.lower() for t in report_locked_terms}
    for pred in active_proj_preds:
        pt = str(pred.get("term", "")).strip()
        if pt and pt.lower() not in seen_rep_locked:
            seen_rep_locked.add(pt.lower())
            report_locked_terms.append(pt)

    orig_m = mask_text(orig_strip, mask_numbers=mask_numbers, preserve_comments=False)
    cand_m = mask_text(cand_strip, mask_numbers=mask_numbers, preserve_comments=False)

    orig_pre_ph = extract_placeholders(orig_strip)
    cand_pre_ph = extract_placeholders(cand_strip)
    orig_pre_min, orig_pre_max = expected_placeholder_bounds(orig_strip)

    if orig_pre_ph and orig_m.total_placeholders == 0 and cand_m.total_placeholders == 0:
        entity_summary = _summarize_premasked_placeholders(
            orig_pre_ph,
            cand_pre_ph,
            orig_min=orig_pre_min,
            orig_max=orig_pre_max,
        )
        entity_errors: list[str] = []
    else:
        raw_bounds = _extract_entity_bounds_from_raw(
            orig_strip,
            mask_numbers=mask_numbers,
            preserve_comments=False,
        )
        cand_entities = _extract_entities_from_mask(cand_m)
        if raw_bounds is not None:
            orig_entities_min, orig_entities_max = raw_bounds
            entity_summary, entity_errors = _compare_entities(
                orig_entities_min,
                cand_entities,
                orig_max=orig_entities_max,
            )
        else:
            orig_entities = _extract_entities_from_mask(orig_m)
            entity_summary, entity_errors = _compare_entities(orig_entities, cand_entities)

    if not cand_strip:
        hard_errors.append("empty_output")
        missing_locked_empty = list(report_locked_terms)
        empty_alerts: list[DriftAlert] = []
        if missing_locked_empty:
            for term in missing_locked_empty:
                hard_errors.append(f"missing_locked_term:{term}")
            empty_alerts.append(
                DriftAlert(
                    code="MISSING_LOCKED_TERM",
                    severity="high",
                    detail=(
                        f"Locked term(s) missing in candidate "
                        f"({', '.join(missing_locked_empty)})."
                    ),
                    original_matches=list(missing_locked_empty),
                    candidate_matches=[],
                )
            )
        high_alert_count_empty = sum(1 for a in empty_alerts if a.severity == "high")
        missing_premises_empty = _collect_missing_premises(
            orig_strip,
            "",
            cand_m,
            "",
            empty_alerts,
            missing_locked_empty,
        )
        mentor = _call_with_supported_kwargs(
            lint_physics_prose,
            "",
            is_raw_latex=True,
            known_acronyms=effective_acronyms or None,
            rules=effective_rules,
            prior_symbols=prior_syms,
            exempt_symbols=exempt_syms,
        ).to_dict()
        pa_lint = _run_optional_physanchor_lint(physanchor_toml)
        checklist = _build_claim_checklist(orig_strip, skel_norm, empty_alerts, mask_numbers=mask_numbers)
        return AuditReport(
            hard_passed=False,
            hard_errors=hard_errors,
            drift_alerts=empty_alerts,
            entity_summary=entity_summary,
            mentor_lint=mentor,
            physanchor_lint=pa_lint,
            claim_checklist=checklist,
            agent_audit_protocol=AGENT_AUDIT_PROTOCOL,
            word_ratio=0.0,
            locked_terms=report_locked_terms,
            missing_locked_terms=missing_locked_empty,
            high_alert_count=high_alert_count_empty,
            fidelity_passed=False,
            missing_premises=missing_premises_empty,
        )

    hard_errors.extend(entity_errors)

    # Check pre-existing / leaked placeholders
    if not orig_pre_ph and cand_pre_ph:
        hard_errors.append(f"leaked_placeholders:{','.join(sorted(set(cand_pre_ph))[:5])}")
    elif orig_pre_ph:
        c_ph = Counter(cand_pre_ph)
        miss_ph, extra_ph = diff_placeholder_bounds(c_ph, orig_pre_min, orig_pre_max)
        if miss_ph:
            hard_errors.append(f"missing_placeholders:{','.join(miss_ph)}")
        if extra_ph:
            hard_errors.append(f"extra_or_duplicated_placeholders:{','.join(extra_ph)}")

    malformed = _has_malformed_placeholders(cand_strip)
    if malformed:
        hard_errors.append(f"malformed_placeholders:{','.join(malformed[:5])}")

    leaked_inert = _find_leaked_inert_prev_tokens(orig_m.masked, cand_m.masked)
    if leaked_inert:
        hard_errors.append(f"inert_prev_token_leak:{','.join(leaked_inert[:5])}")

    # Structural prose hygiene checks
    if CHAT_PREAMBLE_RE.search(cand_strip) or "<think>" in cand_strip or "</think>" in cand_strip:
        hard_errors.append("chat_or_think_leakage")

    if IR_TAG_RE.search(cand_strip):
        hard_errors.append("ir_tag_leakage")

    if LIST_OR_HEADING_RE.search(cand_strip):
        hard_errors.append("markdown_list_or_heading_injection")

    orig_paras = [p for p in re.split(r"\n\s*\n", orig_strip) if p.strip()]
    cand_paras = [p for p in re.split(r"\n\s*\n", cand_strip) if p.strip()]
    if not cfg.allow_multi_paragraph and len(orig_paras) <= 1 and len(cand_paras) > 1:
        hard_errors.append(f"unexpected_paragraph_split:{len(cand_paras)}")

    # Detect unclosed/dangling raw LaTeX delimiters that `mask_text` could not mask
    orig_no_ph = PLACEHOLDER_RE.sub(" ", orig_m.masked)
    cand_no_ph = PLACEHOLDER_RE.sub(" ", cand_m.masked)
    orig_raw = len(INVENTED_LATEX_RE.findall(orig_no_ph))
    cand_raw = len(INVENTED_LATEX_RE.findall(cand_no_ph))
    if cand_raw > orig_raw:
        hard_errors.append(f"unmatched_or_invented_latex:src={orig_raw},cand={cand_raw}")

    # Word ratio (prose words excluding placeholders)
    orig_wc = prose_word_count(orig_m.masked)
    cand_wc = prose_word_count(cand_m.masked)
    word_ratio = round(cand_wc / orig_wc, 3) if orig_wc > 0 else 0.0

    # Deterministic drift alerts (including context-aware approved_rephrases)
    orig_is_skeleton = bool(IR_TAG_RE.search(orig_strip) or LIST_OR_HEADING_RE.search(orig_strip))
    orig_prose = _clean_prose_for_drift(orig_m.masked, strip_ir_tags=orig_is_skeleton)
    cand_prose = _clean_prose_for_drift(cand_m.masked, strip_ir_tags=False)
    drift_alerts = _run_drift_alerts(
        orig_m,
        cand_m,
        orig_prose=orig_prose,
        cand_prose=cand_prose,
        cand_raw=cand_strip,
        orig_raw=orig_strip,
        skeleton_text=skel_norm,
        include_missing_terms=True,
        include_entity_binding=True,
        include_math_num_binding=not orig_is_skeleton,
        orig_is_skeleton=orig_is_skeleton,
        cand_is_skeleton=False,
        include_paren_patch=True,
        mask_numbers=mask_numbers,
        approved_rephrases=merged_rephrases or None,
        locked_predicates=active_proj_preds or None,
    )

    # Read-only locked-term & project-predicate verification (never mutates candidate_text)
    missing_locked_terms: list[str] = []
    if merged_locked_terms:
        _, missing_locked_terms, _ = check_and_restore_locked_terms(
            cand_strip, merged_locked_terms
        )
    if active_proj_preds:
        _, missing_proj_preds = match_locked_predicates(cand_strip, active_proj_preds)
        seen_ml = {t.lower() for t in missing_locked_terms}
        for pred in missing_proj_preds:
            pt = str(pred.get("term", "")).strip()
            if pt and pt.lower() not in seen_ml:
                seen_ml.add(pt.lower())
                missing_locked_terms.append(pt)
    if missing_locked_terms:
        for term in missing_locked_terms:
            hard_errors.append(f"missing_locked_term:{term}")
        drift_alerts.append(
            DriftAlert(
                code="MISSING_LOCKED_TERM",
                severity="high",
                detail=(
                    f"Locked term(s) or predicate(s) missing in candidate "
                    f"({', '.join(missing_locked_terms)})."
                ),
                original_matches=list(missing_locked_terms),
                candidate_matches=[],
            )
        )

    # Original <-> Candidate readability / density comparison (medium advisory `DENSITY_REGRESSION`)
    pair_is_premasked = bool(
        orig_pre_ph and orig_m.total_placeholders == 0 and cand_m.total_placeholders == 0
    )
    density_comparison, density_alert = compute_audit_density_comparison(
        orig_strip,
        cand_strip,
        is_raw_latex=not pair_is_premasked,
        orig_mask_res=orig_m if not pair_is_premasked else None,
        cand_mask_res=cand_m if not pair_is_premasked else None,
        rules=effective_rules,
        prior_symbols=prior_syms,
        exempt_symbols=exempt_syms,
        profile=profile,
    )
    if density_alert is not None:
        drift_alerts.append(density_alert)

    high_alerts = [a for a in drift_alerts if a.severity == "high"]
    high_alert_count = len(high_alerts)
    if strict_alerts and high_alerts:
        for alert in high_alerts:
            err_tag = f"high_drift_alert:{alert.code}"
            if err_tag not in hard_errors:
                hard_errors.append(err_tag)

    missing_premises = _collect_missing_premises(
        orig_strip,
        cand_strip,
        cand_m,
        cand_prose,
        drift_alerts,
        missing_locked_terms,
    )

    # Advisory mentor lint (universal readability + optional `.asr-rules.yaml`, reusing `cand_m` when lossless)
    mentor_profile = density_comparison.get("profile", "prl_main")
    mentor = _call_with_supported_kwargs(
        lint_physics_prose,
        cand_strip,
        is_raw_latex=not pair_is_premasked,
        known_acronyms=effective_acronyms or None,
        rules=effective_rules,
        profile=mentor_profile,
        prior_symbols=prior_syms,
        exempt_symbols=exempt_syms,
        mask_res=cand_m if (not pair_is_premasked and "%" not in cand_strip) else None,
    ).to_dict()

    # Optional PhysAnchor dynamic lint
    pa_lint = _run_optional_physanchor_lint(physanchor_toml)

    # Numbered claim checklist (S1..Sk + P1..Pm)
    checklist = _build_claim_checklist(
        orig_strip,
        skel_norm,
        drift_alerts,
        mask_numbers=mask_numbers,
    )

    hard_passed = len(hard_errors) == 0 and len(missing_locked_terms) == 0
    fidelity_passed = hard_passed and high_alert_count == 0

    return AuditReport(
        hard_passed=hard_passed,
        hard_errors=hard_errors,
        drift_alerts=drift_alerts,
        entity_summary=entity_summary,
        mentor_lint=mentor,
        physanchor_lint=pa_lint,
        claim_checklist=checklist,
        agent_audit_protocol=AGENT_AUDIT_PROTOCOL,
        word_ratio=word_ratio,
        locked_terms=report_locked_terms,
        missing_locked_terms=missing_locked_terms,
        high_alert_count=high_alert_count,
        fidelity_passed=fidelity_passed,
        missing_premises=missing_premises,
        density_comparison=density_comparison,
    )


def inspect_text_locks(
    text: str,
    *,
    rules: ProjectRules | None = None,
    context: PaperContext | None = None,
    mask_numbers: bool = True,
) -> dict[str, Any]:
    """Preview all explicit, project-level, auto-premise, and citation/ref binding locks active on `text`."""
    norm = _normalize_newlines(text).strip()
    effective_rules, _, _ = merge_rules_and_context(rules=rules, context=context)

    no_weights, _ = extract_skeleton_weights(norm, drop_cut_candidates=False)
    clean_text, explicit_locked = extract_locked_terms(no_weights)
    proj_terms, proj_preds = select_active_project_locks(clean_text, effective_rules)
    mandatory = extract_mandatory_premises(clean_text)

    m_clean = mask_text(clean_text, mask_numbers=mask_numbers, preserve_comments=False)
    clean_prose = _clean_prose_for_drift(m_clean.masked, strip_ir_tags=True)
    builtin_guarded_predicates: list[dict[str, Any]] = []
    for (
        rule_name,
        orig_pat,
        _cand_pat,
        _req_unneg_cand,
        _req_unneg_orig,
        count_aware,
    ) in _CONCEPT_SUBSTITUTION_RULES:
        if not count_aware:
            continue
        hits = sorted(set(_collect_pattern_hits(clean_prose, orig_pat)))
        if hits:
            builtin_guarded_predicates.append({"rule": rule_name, "matches": hits})

    is_skel = bool(IR_TAG_RE.search(clean_text) or LIST_OR_HEADING_RE.search(clean_text))
    clauses = _split_claim_clauses(
        clean_text,
        is_skeleton=is_skel,
        points_only=is_skel,
        mask_numbers=mask_numbers,
    )
    tracked_refs: list[dict[str, Any]] = []
    seen_cr: set[tuple[int, str]] = set()
    for c_idx, clause in enumerate(clauses, start=1):
        for pin_id, base_id, surf in _extract_raw_cite_ref_records(clause, mask_numbers=mask_numbers):
            cid = pin_id if pin_id != base_id else base_id
            key = (c_idx, cid)
            if key in seen_cr:
                continue
            seen_cr.add(key)
            anchors = _extract_clause_anchor_weights(clause, mask_numbers=mask_numbers)
            math_anchors = sorted(k[5:] for k in anchors if k.startswith("math:"))
            tracked_refs.append(
                {
                    "id": cid,
                    "surface": surf,
                    "clause_index": c_idx,
                    "clause_math_anchors": math_anchors[:6],
                }
            )

    glosses = [
        {"term": g.term, "gloss": g.gloss, "pattern": g.pattern}
        for g in extract_term_glosses(clean_text, mask_res=m_clean, mask_numbers=mask_numbers)
    ]

    return {
        "rules_path": effective_rules.source_path if effective_rules is not None else None,
        "explicit_locked_terms": explicit_locked,
        "project_locked_terms": proj_terms,
        "project_locked_predicates": proj_preds,
        "builtin_guarded_predicates": builtin_guarded_predicates,
        "mandatory_premises": mandatory,
        "author_term_glosses": glosses,
        "tracked_citations_and_refs": tracked_refs,
    }
