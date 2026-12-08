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
from asr.mentor_lint import _phrase_pattern, lint_physics_prose
from asr.postprocess import check_and_restore_locked_terms, extract_locked_terms
from asr.rules import PaperContext, ProjectRules, merge_rules_and_context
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
    prose_word_count,
    validate_skeleton,
)


AGENT_AUDIT_PROTOCOL = (
    "AGENT AUDIT PROTOCOL (Mandatory before accepting any drafted paragraph):\n"
    "1. Hard Gate: If `hard_passed` is False, reject immediately and resolve every item in `hard_errors`.\n"
    "2. Drift Alerts: Inspect every item in `drift_alerts` (NEGATION_SHIFT, QUANTIFIER_SHIFT, "
    "DROPPED_CONDITION, CERTAINTY_INFLATION, MISSING_TERMS, MISSING_LOCKED_TERM, "
    "SIGN_OR_BOUND_SHIFT, DEPRECATED_TERM_RETAINED) against the original text.\n"
    "3. Claim-by-Claim Checklist: For every item in `claim_checklist` (S1..Sk and any P1..Pm), compare "
    "against the candidate and classify as ENTAILED | STRENGTHENED | INVERTED | DROPPED | INVENTED. "
    "Accept ONLY when 100% of items are ENTAILED (zero STRENGTHENED, INVERTED, DROPPED, or INVENTED).\n"
    "4. Iron Law: Prefer selecting a clean Best-of-N candidate without rewriting. If a 1-2 word surgical "
    "patch is applied, re-run `asr audit` to confirm zero regressions.\n"
    "5. Advisory Hygiene: Review `mentor_lint` (universal readability + optional `.asr-rules.yaml`) and "
    "optional `physanchor_lint` without breaking fidelity."
)


@dataclass
class DriftAlert:
    code: str  # NEGATION_SHIFT | QUANTIFIER_SHIFT | DROPPED_CONDITION | CERTAINTY_INFLATION | MISSING_TERMS | MISSING_LOCKED_TERM | SIGN_OR_BOUND_SHIFT | DEPRECATED_TERM_RETAINED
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


def _extract_negation_profile(prose: str) -> tuple[dict[str, int], Counter[str], list[str]]:
    """Extract negation sub-group counts, `non-<X>` terms, and matched surface tokens."""
    surface: list[str] = []
    counts = {"general": 0, "vanish": 0, "nonzero": 0, "contrast": 0}
    prefixes: Counter[str] = Counter()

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
        counts["general"] += 1
        surface.append(m.group(0).lower())

    for m in _CONTRAST_NEG_RE.finditer(work):
        counts["contrast"] += 1
        surface.append(m.group(0).lower())

    return counts, prefixes, surface


def _check_negation_shift(orig_prose: str, cand_prose: str) -> DriftAlert | None:
    o_cnt, o_pref, o_surf = _extract_negation_profile(orig_prose)
    c_cnt, c_pref, c_surf = _extract_negation_profile(cand_prose)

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
            r"\b(?:for\s+all|(?<!\bat\s)all|every|any|always|arbitrary)\b",
            re.IGNORECASE,
        ),
    ),
    ("existential", re.compile(r"\b(?:there\s+exists?|some)\b", re.IGNORECASE)),
    ("uniqueness", re.compile(r"\bunique(?:ly)?\b", re.IGNORECASE)),
    ("exclusivity", re.compile(r"\bonly\b", re.IGNORECASE)),
    ("sufficiency", re.compile(r"\bsufficient\b", re.IGNORECASE)),
    ("necessity", re.compile(r"\bnecessar(?:y|ily)\b", re.IGNORECASE)),
    ("lower_bound", re.compile(r"\bat\s+least\b", re.IGNORECASE)),
    ("upper_bound", re.compile(r"\bat\s+most\b", re.IGNORECASE)),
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
        elif name == "exclusivity" and len(o_hits_list) != len(c_hits_list):
            # Dropping a second `only` relaxes a distinct physical restriction
            changed_groups.append(f"{name}:{len(o_hits_list)}->{len(c_hits_list)}")
            orig_matches.extend(o_hits_list)
            cand_matches.extend(c_hits_list)

    # Also catch newly introduced strong absolutes (`always`, `arbitrary`) even if `all` existed
    o_strict = {m.group(0).lower() for m in _STRICT_UNIVERSAL_RE.finditer(o_work)}
    c_strict = {m.group(0).lower() for m in _STRICT_UNIVERSAL_RE.finditer(c_work)}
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


def _check_dropped_condition(orig_prose: str, cand_prose: str) -> DriftAlert | None:
    dropped_labels: list[str] = []
    orig_matches: list[str] = []
    max_sev = "medium"

    for name, sev, pat in _CONDITION_GROUPS:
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
        m = pat.search(cand_scan)
        if not m:
            continue
        word = m.group(0).lower()
        if not pat.search(orig_scan):
            inflated.append(word)
        elif has_tentative_tag and not has_proof_tag and word.startswith(("prov", "rigor")):
            inflated.append(word)

    # Also catch escalating tentative hedges (`suggests`/`indicates`/`conjectures`) to `demonstrates`/`establishes`/`confirms`
    if orig_hedges:
        for m in _ESCALATION_VERBS_RE.finditer(cand_scan):
            if not _ESCALATION_VERBS_RE.search(orig_scan):
                inflated.append(m.group(0).lower())

    # If checking a skeleton itself, flag `[rigor: proof]` when original is explicitly hedged and lacks proof language
    if cand_raw_for_rigor and SKELETON_PROOF_TAG_RE.search(cand_raw_for_rigor) and orig_hedges:
        orig_has_proof = bool(
            re.search(r"\b(?:prov(?:e|es|ed|ing|en)|proof|theorem|lemma|rigorous(?:ly)?)\b", orig_scan, re.IGNORECASE)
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
        # and allow `non-invertible` <-> `noninvertible`.
        if term.lower().startswith("non-") and len(parts) == 2:
            pat = re.compile(rf"\b{parts[0]}[\s-]?{parts[1]}\b", re.IGNORECASE)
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
    for m in _CMP_TOKEN_RE.finditer(prose_clean):
        canon = _CMP_CANON.get(m.group(0), m.group(0))
        counts[canon] += 1
    for m in _PROSE_SIGNED_ONE_RE.finditer(prose_clean):
        counts[f"{m.group(1)}1"] += 1
    for label, pat in _PROSE_SIGN_PARITY_PATTERNS:
        hits = pat.findall(prose_clean)
        if hits:
            counts[label] += len(hits)

    return counts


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


def _run_drift_alerts(
    orig_res: MaskResult,
    cand_res: MaskResult,
    *,
    orig_prose: str,
    cand_prose: str,
    cand_raw: str,
    skeleton_text: str | None = None,
    cand_raw_for_rigor: str | None = None,
    include_missing_terms: bool = True,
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

    cert = _check_certainty_inflation(
        orig_prose,
        cand_prose,
        skeleton_text=skeleton_text,
        cand_raw_for_rigor=cand_raw_for_rigor,
    )
    if cert:
        alerts.append(cert)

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


def check_skeleton_drift(
    original_text: str,
    skeleton_text: str,
    *,
    variant: str = "auto",
    mask_numbers: bool = True,
    rules: ProjectRules | None = None,
    context: PaperContext | None = None,
    approved_rephrases: dict[str, str] | None = None,
) -> SkeletonCheckReport:
    """Validate Step-1 fidelity (Original Draft -> Paragraph Skeleton IR).

    Handles raw LaTeX inputs, already-masked inputs, and raw-original + masked-skeleton
    pairs cleanly, including reordered LaTeX entities, split/reordered citations, and CRLF line endings.
    """
    original_text = _normalize_newlines(original_text)
    skeleton_text = _normalize_newlines(skeleton_text)
    skeleton_clean, extracted_locked_terms = extract_locked_terms(skeleton_text)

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

    if not skel_strip:
        orig_m_empty = mask_text(orig_strip, mask_numbers=mask_numbers, preserve_comments=False)
        return SkeletonCheckReport(
            passed=False,
            detected_variant=detected_variant,
            hard_errors=["empty_skeleton"],
            warnings=[],
            drift_alerts=[],
            word_ratio=0.0,
            original_word_count=prose_word_count(orig_m_empty.masked),
            skeleton_word_count=0,
            input_vague_phrases=input_vague,
            locked_terms=extracted_locked_terms,
        )

    skel_m = mask_text(skel_strip, mask_numbers=mask_numbers, preserve_comments=has_comment_ph)

    hard_errors: list[str] = []
    warnings: list[str] = []

    # Case A: Both already masked (no raw LaTeX detected)
    if orig_pre_ph and skel_pre_ph and orig_m.total_placeholders == 0 and skel_m.total_placeholders == 0:
        vrep = validate_skeleton(orig_strip, skel_strip, prompt_variant=detected_variant)
        hard_errors.extend(vrep.hard_errors)
        warnings.extend(vrep.warnings)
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
        )

    # Case B: Raw original + already-masked skeleton (e.g., user ran `asr mask` then wrote masked skeleton)
    if not orig_pre_ph and orig_m.total_placeholders > 0 and skel_pre_ph:
        vrep = validate_skeleton(orig_m.masked, skel_strip, prompt_variant=detected_variant)
        hard_errors.extend(vrep.hard_errors)
        warnings.extend(vrep.warnings)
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
            elif t in ("<", ">", "+1", "-1"):
                if t in item_text:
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
) -> AuditReport:
    """Run deterministic cross-step fidelity audit between original draft and candidate prose."""
    cfg = validation_config or ValidationConfig()
    hard_errors: list[str] = []

    effective_rules, effective_acronyms, merged_rephrases = merge_rules_and_context(
        rules=rules,
        context=context,
        extra_known_acronyms=known_acronyms,
    )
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
        mentor = lint_physics_prose(
            "",
            is_raw_latex=True,
            known_acronyms=effective_acronyms or None,
            rules=effective_rules,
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
        skeleton_text=skel_norm,
        include_missing_terms=True,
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

    # Advisory mentor lint (universal readability + optional `.asr-rules.yaml`)
    mentor = lint_physics_prose(
        cand_strip,
        is_raw_latex=True,
        known_acronyms=effective_acronyms or None,
        rules=effective_rules,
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

    return AuditReport(
        hard_passed=(len(hard_errors) == 0 and len(missing_locked_terms) == 0),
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
    )
