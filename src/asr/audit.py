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

import re
import shutil
import subprocess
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
    extract_placeholders,
    mask_text,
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
    extract_locked_terms,
    extract_skeleton_weights,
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


def _compare_entities(
    orig: _ExtractedEntities,
    cand: _ExtractedEntities,
) -> tuple[dict[str, dict[str, int]], list[str]]:
    """Compare normalized entities and return `(entity_summary, hard_errors)`."""
    summary: dict[str, dict[str, int]] = {}
    errors: list[str] = []

    def _check_counter(cls_name: str, a: Counter[str], b: Counter[str]) -> None:
        missing = sorted((a - b).elements())
        extra = sorted((b - a).elements())
        summary[cls_name] = {
            "original_count": sum(a.values()),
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

    _check_counter("math", orig.math, cand.math)
    # Citations and cross-refs: compare unique target key sets so splitting/merging
    # `\cite{a,b}` or deduplicating repeated `\eqref{eq:1}` passes while any dropped
    # or invented key still hard-fails.
    _check_set("citations", orig.citations, cand.citations)
    _check_set("refs", orig.refs, cand.refs)
    _check_counter("labels", orig.labels, cand.labels)
    _check_counter("macros", orig.macros, cand.macros)
    _check_counter("numbers", orig.numbers, cand.numbers)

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


def _clean_prose_for_drift(masked_text: str, *, strip_ir_tags: bool = False) -> str:
    """Return plain prose text with placeholders, IR tags, and LaTeX command names cleaned."""
    s = PLACEHOLDER_RE.sub(" PH ", masked_text)
    if strip_ir_tags:
        s = ROLE_LINE_RE.sub(" ", s)
        s = IR_TAG_RE.sub(" ", s)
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
_DOUBLE_NEG_NONZERO_RE = re.compile(
    r"\b(?:(?:does|do|did|will|would|can|could|may|might)\s+(?:not|never)|"
    r"cannot|can\s+not|not|never|fail(?:s|ed|ing)?\s+to)\s+vanish(?:es|ed|ing)?\b",
    re.IGNORECASE,
)
_NONZERO_RE = re.compile(r"\bnon-?(?:zero|vanishing)\b", re.IGNORECASE)
_VANISH_RE = re.compile(r"\bvanish(?:es|ed|ing)?\b", re.IGNORECASE)
_GENERAL_NEG_RE = re.compile(
    r"\b(?:does\s+not|do\s+not|did\s+not|cannot|can\s+not|not|no(?!\.)|never|"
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


def _extract_negation_profile(
    prose: str,
) -> tuple[dict[str, int], Counter[str], Counter[str], list[str], str]:
    """Extract negation sub-group counts, `non-<X>` terms, `not <stem>` stems, surface tokens, and cleaned text."""
    surface: list[str] = []
    counts = {"general": 0, "vanish": 0, "nonzero": 0, "contrast": 0}
    prefixes: Counter[str] = Counter()
    not_stems: Counter[str] = Counter()

    work = _strip_not_only_idiom(prose)

    # Handle `does not vanish` / `never vanishes` -> equivalent to `nonzero`
    def _consume_double_neg(m: re.Match[str]) -> str:
        counts["nonzero"] += 1
        surface.append(m.group(0).lower())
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
        tok = m.group(0).lower()
        counts["general"] += 1
        surface.append(tok)
        if tok == "not":
            m_stem = _NOT_FOLLOWING_STEM_RE.match(work, m.end())
            if m_stem:
                stem = m_stem.group(1).lower()
                if not stem.startswith("non-") and stem not in _NON_SPELL_NORM:
                    not_stems[stem] += 1

    for m in _CONTRAST_NEG_RE.finditer(work):
        counts["contrast"] += 1
        surface.append(m.group(0).lower())

    return counts, prefixes, not_stems, surface, work


def _check_negation_shift(orig_prose: str, cand_prose: str) -> DriftAlert | None:
    o_cnt, o_pref, o_not_stems, o_surf, o_work = _extract_negation_profile(orig_prose)
    c_cnt, c_pref, c_not_stems, c_surf, c_work = _extract_negation_profile(cand_prose)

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

    diffs: list[str] = []
    for k in ("general", "vanish", "nonzero", "contrast"):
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
            r"\b(?:for\s+all|(?<!\bat\s)all|every|each(?!\s+other\b)|any|always|arbitrary)\b",
            re.IGNORECASE,
        ),
    ),
    ("existential", re.compile(r"\b(?:there\s+exists?|some)\b", re.IGNORECASE)),
    ("uniqueness", re.compile(r"\bunique(?:ly)?\b", re.IGNORECASE)),
    ("exclusivity", re.compile(r"\b(?:only|iff)\b", re.IGNORECASE)),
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
    o_work = _strip_npi_any(_strip_not_only_idiom(orig_prose))
    c_work = _strip_npi_any(_strip_not_only_idiom(cand_prose))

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
_CONDITION_GROUPS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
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
)

# Sub-patterns within compound condition groups whose members are physically distinct
# (keeping one must NOT mask dropping another, e.g. keeping `variational` while dropping `upper bound`
# or keeping `translation-invariant` while dropping `multiplicity-free`).
_INDEPENDENT_CONDITION_SUBGROUPS: dict[str, tuple[tuple[re.Pattern[str], re.Pattern[str]], ...]] = {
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
}


def _check_dropped_condition(orig_prose: str, cand_prose: str) -> DriftAlert | None:
    dropped_labels: list[str] = []
    orig_matches: list[str] = []
    max_sev = "medium"

    for name, sev, pat in _CONDITION_GROUPS:
        sub_pats = _INDEPENDENT_CONDITION_SUBGROUPS.get(name)
        if sub_pats is not None:
            grp_dropped = False
            for orig_sub_pat, cand_sub_pat in sub_pats:
                sub_hits = [m.group(0).strip(" ,;(—–").lower() for m in orig_sub_pat.finditer(orig_prose)]
                if sub_hits and not cand_sub_pat.search(cand_prose):
                    grp_dropped = True
                    orig_matches.extend(sub_hits)
            if grp_dropped:
                dropped_labels.append(name)
                if sev == "high":
                    max_sev = "high"
            continue

        o_hits = [m.group(0).strip(" ,;(—–").lower() for m in pat.finditer(orig_prose)]
        if o_hits and not pat.search(cand_prose):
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
        # Match hyphenated or space-separated form (`subsystem-symmetry` or `subsystem symmetry`),
        # and allow `non-invertible` <-> `noninvertible` / `not invertible`.
        if term.lower().startswith("non-") and len(parts) == 2:
            pat = re.compile(
                rf"\b(?:{parts[0]}[\s-]?{parts[1]}|not\s+{parts[1]})\b",
                re.IGNORECASE,
            )
        elif term.lower().startswith("non-"):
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


def _check_sign_or_bound_shift(
    orig_res: MaskResult,
    cand_res: MaskResult,
    orig_prose: str,
    cand_prose: str,
) -> DriftAlert | None:
    o_cnt = _extract_sign_and_bound_tokens(orig_res, orig_prose)
    c_cnt = _extract_sign_and_bound_tokens(cand_res, cand_prose)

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
_CONCEPT_SUBSTITUTION_RULES: tuple[tuple[str, re.Pattern[str], re.Pattern[str], bool], ...] = (
    (
        "bound_to_exact_gap",
        re.compile(r"\b(?:variational(?:ly)?|upper\s+bounds?|lower\s+bounds?|quasiparticles?)\b", re.IGNORECASE),
        re.compile(r"\b(?:bulk\s+gaps?|spectral\s+gaps?|exact\s+gaps?|energy\s+gaps?)\b", re.IGNORECASE),
        False,
    ),
    (
        "multiplet_to_minima",
        re.compile(r"\b(?:multiplets?|manifolds?)\b|(?<!non-)(?<!non)\bdegenerate\b", re.IGNORECASE),
        re.compile(r"\b(?:minima|minimum|unique\s+ground\s+states?)\b", re.IGNORECASE),
        False,
    ),
    (
        "obstruction_to_existence",
        re.compile(
            r"\b(?:forbid(?:s|ding|den)?|rules?\s+out|preclud(?:e|es|ed|ing)|"
            r"obstruct(?:s|ed|ing|ion)?|no\s+unique\s+gapped)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:guarantees?|ensures?|admits?\s+a\s+unique\s+gapped|exists?\s+a\s+unique\s+gapped)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "sufficiency_to_necessity",
        re.compile(r"\bsufficient\b", re.IGNORECASE),
        re.compile(r"\bnecessar(?:y|ily)\b", re.IGNORECASE),
        False,
    ),
    (
        "necessity_to_sufficiency",
        re.compile(r"\bnecessar(?:y|ily)\b", re.IGNORECASE),
        re.compile(r"\bsufficient\b", re.IGNORECASE),
        False,
    ),
)


def _check_concept_substitution(orig_prose: str, cand_prose: str) -> DriftAlert | None:
    triggered: list[str] = []
    orig_matches: list[str] = []
    cand_matches: list[str] = []

    for rule_name, orig_pat, cand_pat, require_unnegated_cand in _CONCEPT_SUBSTITUTION_RULES:
        o_hits = [m.group(0).lower() for m in orig_pat.finditer(orig_prose)]
        if not o_hits or orig_pat.search(cand_prose):
            continue

        if require_unnegated_cand:
            orig_already_has_cand = any(
                not is_negated_in_clause(orig_prose, m.start())
                for m in cand_pat.finditer(orig_prose)
            )
            if orig_already_has_cand:
                continue
            c_hits = [
                m.group(0).lower()
                for m in cand_pat.finditer(cand_prose)
                if not is_negated_in_clause(cand_prose, m.start())
            ]
        else:
            if cand_pat.search(orig_prose):
                continue
            c_hits = [m.group(0).lower() for m in cand_pat.finditer(cand_prose)]

        if c_hits:
            triggered.append(rule_name)
            orig_matches.extend(o_hits)
            cand_matches.extend(c_hits)

    if not triggered:
        return None

    return DriftAlert(
        code="CONCEPT_SUBSTITUTION",
        severity="high",
        detail=(
            f"High-precision physical concept replaced with conflicting substitute "
            f"({', '.join(triggered)})."
        ),
        original_matches=sorted(set(orig_matches)),
        candidate_matches=sorted(set(cand_matches)),
    )


# 9) ENTITY_BINDING_SHIFT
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


def _check_entity_binding_shift(
    orig_raw: str,
    cand_raw: str,
    *,
    mask_numbers: bool = True,
) -> DriftAlert | None:
    orig_sents = _split_raw_sentences(orig_raw, mask_numbers=mask_numbers)
    cand_sents = _split_raw_sentences(cand_raw, mask_numbers=mask_numbers)
    if len(orig_sents) < 2 or len(cand_sents) < 2:
        return None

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
    if len(qualified_orig_sents) < 2:
        return None

    cand_sent_anchors: list[set[str]] = []
    cand_anchor_sents: dict[str, set[int]] = {}
    for c_idx, sent in enumerate(cand_sents):
        amap = _extract_sentence_math_num_anchors(sent, mask_numbers=mask_numbers)
        aset = set(amap.keys())
        cand_sent_anchors.append(aset)
        for anc in aset:
            cand_anchor_sents.setdefault(anc, set()).add(c_idx)

    swapped_pairs: list[str] = []
    orig_matches: list[str] = []
    cand_matches: list[str] = []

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

    if not swapped_pairs:
        return None

    return DriftAlert(
        code="ENTITY_BINDING_SHIFT",
        severity="high",
        detail=(
            f"Cross-sentence parameter/value entity binding shifted "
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

_APPOSITIVE_GLOSS_RE = re.compile(
    r"(?:,\s*|(?:---|--|—)\s*)"
    r"(?:\bi\.e\.(?![A-Za-z])|\b(?:namely|meaning|that\s+is(?:\s+to\s+say)?)\b)[,\s:]*"
    r"((?:[^,.;!?\n—\)]|,(?!\s*(?:(?:"
    + _APP_COMMA_STOP_WORDS
    + r")\b|<[A-Z]+_[1-9]\d*>|[A-Za-z-]+\s*[.;!?]))){4,220}?)"
    r"(?=(?:,\s*(?:(?:"
    + _APP_COMMA_STOP_WORDS
    + r")\b|<[A-Z]+_[1-9]\d*>|[A-Za-z-]+\s*[.;!?])|;|---|--|—|\.(?!\d)|\)|$))",
    re.IGNORECASE,
)

_EMDASH_APPOSITIVE_GLOSS_RE = re.compile(
    r"(?:---|—)\s*((?:a|an|the)\s+[^.;!?\n—]{8,180}?)\s*(?:---|—)",
    re.IGNORECASE,
)
_EMDASH_META_ASIDE_RE = re.compile(
    r"(?:<(?:CITE|REF)_[1-9]\d*>|"
    r"\b(?:section|sec\.?|appendix|app\.?|figure|fig\.?|panel|table|tab\.?|"
    r"paper|work|study|result|topic|focus|consequence|discussed|shown|plotted|"
    r"revisit|below|above|next|previous)\b)",
    re.IGNORECASE,
)

_BY_MEAN_GLOSS_RE = re.compile(
    r"\bby\s+(?:the\s+term\s+|the\s+|a\s+|an\s+)?"
    r"((?:<MATH_[1-9]\d*>-[A-Za-z][A-Za-z0-9\s'-]{0,40}?|[A-Za-z][A-Za-z0-9\s'-]{1,45}?))"
    r"(?:\s*<MATH_[1-9]\d*>)?\s*,?\s*we\s+mean\s+"
    r"([^.;!?\n—]{6,220}?)(?=(?:;|---|--|—|\.(?!\d)|$))",
    re.IGNORECASE,
)

_DEFINED_AS_GLOSS_RE = re.compile(
    r"(?:^|[.;!?]\s+|\n)\s*"
    r"(?:(?:Here|Specifically|Formally|Precisely|Recall\s+that|Note\s+that|"
    r"In\s+this\s+(?:paper|work|section))\s*,?\s+)?"
    r"(?:the\s+|a\s+|an\s+)?"
    r"((?:<MATH_[1-9]\d*>-[A-Za-z][A-Za-z0-9\s'-]{0,40}?|[A-Za-z][A-Za-z0-9\s'-]{2,45}?))"
    r"(?:\s*<MATH_[1-9]\d*>)?\s+"
    r"(?:is|are)\s+defined\s+(?:as|to\s+be)\s+"
    r"([^.;!?\n—]{6,220}?)(?=(?:,\s*(?:where|which|and\s+hence|and\s+thus|so\s+that)\b|;|---|--|—|\.(?!\d)|$))",
    re.IGNORECASE,
)

_WE_DEFINE_GLOSS_RE = re.compile(
    r"(?:^|[.;!?]\s+|\n)\s*"
    r"(?:(?:Here|Specifically|Formally|Precisely)\s*,?\s+)?"
    r"we\s+define\s+(?:the\s+|a\s+|an\s+)"
    r"((?:<MATH_[1-9]\d*>-[A-Za-z][A-Za-z0-9\s'-]{0,40}?|[A-Za-z][A-Za-z0-9\s'-]{2,45}?))"
    r"(?:\s*<MATH_[1-9]\d*>)?\s+"
    r"(?:as|to\s+be)\s+"
    r"([^.;!?\n—]{6,220}?)(?=(?:,\s*(?:where|which|and\s+hence|and\s+thus|so\s+that)\b|;|---|--|—|\.(?!\d)|$))",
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
    "neighbourhood": "neighbor",
    "neighbourhoods": "neighbor",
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


def _extract_gloss_stems(text: str) -> list[str]:
    """Extract ordered, deduplicated content-word stems from prose text (ignoring math, placeholders & stopwords)."""
    work = text
    if "$" in work or r"\(" in work or r"\[" in work or r"\begin{" in work:
        work = mask_text(work, mask_numbers=False, preserve_comments=False).masked
    cleaned = PLACEHOLDER_RE.sub(" ", work)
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
            if len(unique_stems) <= 2:
                if matched_unique < len(unique_stems):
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
    work = _prepare_masked_for_gloss_scan(m_res.masked)
    if not work.strip():
        return []

    glosses: list[TermGloss] = []
    covered_spans: list[tuple[int, int]] = []
    seen_gloss_keys: set[str] = set()

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= cs or s >= ce) for cs, ce in covered_spans)

    def _register(term: str, raw_body_masked: str, pattern: str, span: tuple[int, int]) -> None:
        body_clean = raw_body_masked.strip(" \t\r\n,;:—–-")
        if not body_clean or _is_cite_or_ref_paren(body_clean):
            return
        if prose_word_count(body_clean) > 35:
            return
        clean_term = unmask_text(term.strip(), m_res.mapping, strict=False).strip()
        term_stems = set(_extract_gloss_stems(clean_term))
        core_stems = [st for st in _extract_gloss_stems(body_clean) if st not in term_stems]
        if pattern in ("appositive", "by_mean"):
            if len(core_stems) < 1 or (len(core_stems) == 1 and len(core_stems[0]) < 5):
                return
        elif len(core_stems) < 2:
            return
        unmasked_gloss = unmask_text(body_clean, m_res.mapping, strict=False)
        unmasked_gloss = re.sub(r"\s+", " ", unmasked_gloss).strip(" ,;:")
        if not unmasked_gloss:
            return
        key = unmasked_gloss.lower()
        if key in seen_gloss_keys:
            return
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
                    and not re.fullmatch(r"[A-Z0-9-]{2,8}s?", inner)
                    and not re.fullmatch(r"[a-zA-Z0-9]{1,3}|[ivxIVX]{1,4}", inner)
                    and not _NON_GLOSS_PAREN_PREFIX_RE.match(inner)
                    and not _is_plot_or_layout_paren(inner)
                ):
                    term = _extract_preceding_term_phrase(
                        work[max(0, i - 90) : i],
                        mapping=m_res.mapping,
                    )
                    if term:
                        body = _PAREN_GLOSS_LEADIN_RE.sub("", inner).strip()
                        _register(term, body, "paren", (i, end))
                i = end
                continue
        i += 1

    # 2. Appositive `i.e.` / `namely` / `meaning` / `that is` glosses
    for m in _APPOSITIVE_GLOSS_RE.finditer(work):
        if _overlaps(m.start(), m.end()):
            continue
        body = m.group(1).strip()
        if _NON_GLOSS_PAREN_PREFIX_RE.match(body) or _is_plot_or_layout_paren(body):
            continue
        term = _extract_preceding_term_phrase(
            work[max(0, m.start() - 90) : m.start()],
            mapping=m_res.mapping,
        )
        if term:
            _register(term, body, "appositive", (m.start(), m.end()))

    # 2b. Paired em-dash appositive glosses: `<term>---the/a/an <gloss>---`
    for m in _EMDASH_APPOSITIVE_GLOSS_RE.finditer(work):
        if _overlaps(m.start(), m.end()):
            continue
        body = m.group(1).strip()
        if (
            _NON_GLOSS_PAREN_PREFIX_RE.match(body)
            or _is_plot_or_layout_paren(body)
            or _EMDASH_META_ASIDE_RE.search(body)
        ):
            continue
        term = _extract_preceding_term_phrase(
            work[max(0, m.start() - 90) : m.start()],
            mapping=m_res.mapping,
        )
        if term:
            _register(term, body, "appositive", (m.start(), m.end()))

    # 3. `By X we mean Y`
    for m in _BY_MEAN_GLOSS_RE.finditer(work):
        if _overlaps(m.start(), m.end()):
            continue
        term = m.group(1).strip()
        body = m.group(2).strip()
        if _is_valid_explicit_term(term):
            _register(term, body, "by_mean", (m.start(), m.end()))

    # 4. `X is defined as Y` and `We define X as Y` (prose definitions, ignoring formula-only math definitions)
    for def_pat in (_DEFINED_AS_GLOSS_RE, _WE_DEFINE_GLOSS_RE):
        for m in def_pat.finditer(work):
            if _overlaps(m.start(), m.end()):
                continue
            term = m.group(1).strip()
            body = m.group(2).strip()
            if not _is_valid_explicit_term(term):
                continue
            if _NON_GLOSS_PAREN_PREFIX_RE.match(body):
                continue
            if re.match(r"^(?:the\s+)?<(?:MATH|DMATH)_[1-9]\d*>", body, re.IGNORECASE):
                continue
            _register(term, body, "defined_as", (m.start(), m.end()))

    return glosses


def _check_dropped_term_gloss(
    orig_res: MaskResult,
    cand_prose: str,
    *,
    approved_rephrases: dict[str, str] | None = None,
) -> DriftAlert | None:
    """Flag when an author-written inline term gloss from original is silently dropped in candidate."""
    glosses = extract_term_glosses("", mask_res=orig_res)
    if not glosses:
        return None

    work = _prepare_masked_for_gloss_scan(orig_res.masked)
    dropped: list[TermGloss] = []

    for gl in glosses:
        eff_gloss = gl.gloss
        outside_masked = work[: gl.span[0]] + " " + work[gl.span[1] :]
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
    r"multiplicity[\s-]+free|square[\s-]*free|frustration[\s-]+free|"
    r"translation[\s-]+invariant|reflection[\s-]+invariant|"
    r"single[\s-]+quasiparticle|upper\s+bounds?|lower\s+bounds?|"
    r"variational(?:ly)?|multiplets?|whenever|if\s+and\s+only\s+if|"
    r"thermodynamic\s+limit|periodic[\s-]+boundary|open[\s-]+boundary|"
    r"odd[\s-]+body|even[\s-]+body"
    r")\b",
    re.IGNORECASE,
)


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

    # 3. Exact surface hits of high-precision prose qualifiers
    prose_clean = _clean_prose_for_drift(m_res.masked, strip_ir_tags=True)
    prose_qualifiers: list[str] = []
    seen_pq: set[str] = set()
    for m in _MANDATORY_PROSE_QUALIFIER_RE.finditer(prose_clean):
        hit = re.sub(r"\s+", " ", m.group(0).strip())
        key = hit.lower()
        if key not in seen_pq:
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
    include_paren_patch: bool = False,
    mask_numbers: bool = True,
    approved_rephrases: dict[str, str] | None = None,
) -> list[DriftAlert]:
    alerts: list[DriftAlert] = []

    neg = _check_negation_shift(orig_prose, cand_prose)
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

    concept_sub = _check_concept_substitution(orig_prose, cand_prose)
    if concept_sub:
        alerts.append(concept_sub)

    if include_entity_binding and orig_raw is not None:
        binding = _check_entity_binding_shift(orig_raw, cand_raw, mask_numbers=mask_numbers)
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

    sign = _check_sign_or_bound_shift(orig_res, cand_res, orig_prose, cand_prose)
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
    mask_numbers: bool = True,
) -> list[DriftAlert]:
    """Run lightweight deterministic drift checks (including locked terms and parenthetical patch check).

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

    merged_locked_terms: list[str] = []
    seen_locked: set[str] = set()
    for raw_term in [*skel_locked, *(locked_terms or [])]:
        term = raw_term.strip()
        if term and term not in seen_locked:
            seen_locked.add(term)
            merged_locked_terms.append(term)

    if not cand_strip:
        if merged_locked_terms:
            return [
                DriftAlert(
                    code="MISSING_LOCKED_TERM",
                    severity="high",
                    detail=f"Locked term(s) missing in candidate ({', '.join(merged_locked_terms)}).",
                    original_matches=list(merged_locked_terms),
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
        include_entity_binding=not source_is_skeleton,
        include_paren_patch=True,
        mask_numbers=mask_numbers,
        approved_rephrases=approved_rephrases,
    )

    if merged_locked_terms:
        _, missing_locked, _ = check_and_restore_locked_terms(cand_strip, merged_locked_terms)
        if missing_locked:
            alerts.append(
                DriftAlert(
                    code="MISSING_LOCKED_TERM",
                    severity="high",
                    detail=f"Locked term(s) missing in candidate ({', '.join(missing_locked)}).",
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
            locked_terms=extracted_locked_terms,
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
            cand_raw_for_rigor=skel_strip,
            include_missing_terms=False,
            approved_rephrases=merged_rephrases or None,
        )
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
            locked_terms=extracted_locked_terms,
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
            cand_raw_for_rigor=skel_strip,
            include_missing_terms=False,
            approved_rephrases=merged_rephrases or None,
        )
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
            locked_terms=extracted_locked_terms,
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
        cand_raw_for_rigor=skel_strip,
        include_missing_terms=False,
        approved_rephrases=merged_rephrases or None,
    )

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
        locked_terms=extracted_locked_terms,
        weight_summary=weight_summary,
        cut_candidates=cut_candidates,
        phase15_flags=phase15_flags,
        density_assessment=density_assessment,
    )


# ---------------------------------------------------------------------------
# Claim Checklist Construction & Optional PhysAnchor Dynamic Lint
# ---------------------------------------------------------------------------

_SENT_ABBR_RE = re.compile(
    r"\b(?:Fig|Figs|Eq|Eqs|Ref|Refs|Sec|Secs|App|Tab|Ch|Vol|No|cf|vs|i\.e|e\.g|et\s+al|Dr|Prof)\.",
    re.IGNORECASE,
)
_BULLET_LINE_RE = re.compile(r"^\s*[-*•]\s+(.+)$")


def _split_raw_sentences(original_text: str, *, mask_numbers: bool = True) -> list[str]:
    """Split raw LaTeX text into sentences while preserving abbreviations and math blocks."""
    text = _normalize_newlines(original_text).strip()
    if not text:
        return []
    m_res = mask_text(text, mask_numbers=mask_numbers, preserve_comments=False)
    masked = m_res.masked
    protected = _SENT_ABBR_RE.sub(lambda m: m.group(0).replace(".", "_DOT_"), masked)
    protected = ABBR_DOT_RE.sub(lambda m: m.group(0).replace(".", "_DOT_"), protected)
    raw_chunks = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[<\"'`\\])", protected)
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
    orig_by_cls: dict[str, Counter[str]] = {c: Counter() for c in ("math", "citations", "refs", "labels", "macros", "numbers")}
    cand_by_cls: dict[str, Counter[str]] = {c: Counter() for c in ("math", "citations", "refs", "labels", "macros", "numbers")}
    for tok in orig_ph:
        m = PLACEHOLDER_RE.fullmatch(tok)
        if m and m.group("kind") in kind_map:
            orig_by_cls[kind_map[m.group("kind")]][tok] += 1
    for tok in cand_ph:
        m = PLACEHOLDER_RE.fullmatch(tok)
        if m and m.group("kind") in kind_map:
            cand_by_cls[kind_map[m.group("kind")]][tok] += 1

    summary: dict[str, dict[str, int]] = {}
    for cls in ("math", "citations", "refs", "labels", "macros", "numbers"):
        a = orig_by_cls[cls]
        b = cand_by_cls[cls]
        summary[cls] = {
            "original_count": sum(a.values()),
            "candidate_count": sum(b.values()),
            "missing": sum((a - b).values()),
            "extra": sum((b - a).values()),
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
        low_pq = pq.lower()
        if "periodic" in low_pq and "boundary" in low_pq and re.search(r"\bPBC\b", cand_prose):
            continue
        if "open" in low_pq and "boundary" in low_pq and re.search(r"\bOBC\b", cand_prose):
            continue
        if low_pq == "if and only if" and re.search(r"\biff\b", cand_prose, re.IGNORECASE):
            continue
        if "translation" in low_pq and "invariant" in low_pq and re.search(
            r"\btranslation(?:al)?[\s-]+invarian(?:t|ce)\b", cand_prose, re.IGNORECASE
        ):
            continue
        if "reflection" in low_pq and "invariant" in low_pq and re.search(
            r"\breflection[\s-]+invarian(?:t|ce)\b", cand_prose, re.IGNORECASE
        ):
            continue
        if low_pq in ("variational", "variationally") and re.search(
            r"\bvariational(?:ly)?\b", cand_prose, re.IGNORECASE
        ):
            continue
        if low_pq in ("square-free", "square free", "squarefree"):
            if re.search(r"\bsquare[\s-]*free\b", cand_prose, re.IGNORECASE):
                continue
            _add(pq)
            continue
        parts = [re.escape(p) for p in re.split(r"[\s-]+", pq) if p]
        if not parts:
            continue
        tail_s = "" if parts[-1].lower().endswith("s") else "s?"
        pat = re.compile(rf"\b{r'[\s-]+'.join(parts)}{tail_s}\b", re.IGNORECASE)
        if not pat.search(cand_prose):
            _add(pq)

    for alert in drift_alerts:
        if alert.code in ("DROPPED_CONDITION", "CONCEPT_SUBSTITUTION", "DROPPED_TERM_GLOSS"):
            for match in alert.original_matches:
                _add(match)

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

    merged_locked_terms: list[str] = []
    seen_locked: set[str] = set()
    for raw_term in [*skel_locked, *(locked_terms or [])]:
        term = raw_term.strip()
        if term and term not in seen_locked:
            seen_locked.add(term)
            merged_locked_terms.append(term)

    orig_m = mask_text(orig_strip, mask_numbers=mask_numbers, preserve_comments=False)
    cand_m = mask_text(cand_strip, mask_numbers=mask_numbers, preserve_comments=False)

    orig_pre_ph = extract_placeholders(orig_strip)
    cand_pre_ph = extract_placeholders(cand_strip)

    if orig_pre_ph and orig_m.total_placeholders == 0 and cand_m.total_placeholders == 0:
        entity_summary = _summarize_premasked_placeholders(orig_pre_ph, cand_pre_ph)
        entity_errors: list[str] = []
    else:
        orig_entities = _extract_entities_from_mask(orig_m)
        cand_entities = _extract_entities_from_mask(cand_m)
        entity_summary, entity_errors = _compare_entities(orig_entities, cand_entities)

    if not cand_strip:
        hard_errors.append("empty_output")
        missing_locked_empty = list(merged_locked_terms)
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
            locked_terms=merged_locked_terms,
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
        o_ph = Counter(orig_pre_ph)
        c_ph = Counter(cand_pre_ph)
        if o_ph != c_ph:
            miss_ph = sorted((o_ph - c_ph).elements())
            extra_ph = sorted((c_ph - o_ph).elements())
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
    orig_prose = _clean_prose_for_drift(orig_m.masked, strip_ir_tags=False)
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
        include_paren_patch=True,
        mask_numbers=mask_numbers,
        approved_rephrases=merged_rephrases or None,
    )

    # Read-only locked-term verification (never mutates candidate_text)
    missing_locked_terms: list[str] = []
    if merged_locked_terms:
        _, missing_locked_terms, _ = check_and_restore_locked_terms(
            cand_strip, merged_locked_terms
        )
        if missing_locked_terms:
            for term in missing_locked_terms:
                hard_errors.append(f"missing_locked_term:{term}")
            drift_alerts.append(
                DriftAlert(
                    code="MISSING_LOCKED_TERM",
                    severity="high",
                    detail=(
                        f"Locked term(s) missing in candidate "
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
        locked_terms=merged_locked_terms,
        missing_locked_terms=missing_locked_terms,
        high_alert_count=high_alert_count,
        fidelity_passed=fidelity_passed,
        missing_premises=missing_premises,
        density_comparison=density_comparison,
    )
