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

from asr.masker import PLACEHOLDER_RE, mask_text
from asr.rules import ProjectRules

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

# Standard physics hyphenated terms exempt from R4 coined-compound counting
STANDARD_HYPHEN_TERMS: frozenset[str] = frozenset(
    {
        "non-abelian",
        "non-hermitian",
        "non-interacting",
        "non-local",
        "non-trivial",
        "non-unitary",
        "non-orientable",
        "non-invertible",
        "non-clifford",
        "non-stabilizer",
        "non-palindromic",
        "non-degenerate",
        "non-equilibrium",
        "non-perturbative",
        "non-linear",
        "many-body",
        "short-range",
        "long-range",
        "finite-range",
        "time-reversal",
        "symmetry-protected",
        "symmetry-broken",
        "symmetry-breaking",
        "symmetry-enriched",
        "translation-invariant",
        "frustration-free",
        "self-dual",
        "self-duality",
        "order-disorder",
        "first-order",
        "second-order",
        "one-dimensional",
        "two-dimensional",
        "three-dimensional",
        "higher-dimensional",
        "lower-dimensional",
        "odd-dimensional",
        "even-dimensional",
        "sub-dimensional",
        "nearest-neighbor",
        "next-nearest-neighbor",
        "real-space",
        "momentum-space",
        "ground-state",
        "steady-state",
        "finite-size",
        "finite-temperature",
        "zero-energy",
        "zero-temperature",
        "low-energy",
        "high-energy",
        "well-known",
        "well-established",
        "well-defined",
        "so-called",
        "on-site",
        "in-plane",
        "out-of-plane",
        "bulk-boundary",
        "bulk-edge",
        "string-net",
        "coupled-wire",
        "coupled-layer",
        "point-group",
        "space-time",
        "chern-simons",
        "wess-zumino",
        "kramers-wannier",
        "landau-ginzburg",
        "landau-ginzburg-wilson",
        "rokhsar-kivelson",
        "xu-moore",
        "x-cube",
        "cross-entropy",
        "area-law",
        "volume-law",
        "power-law",
        "qubit-based",
        "spin-liquid",
        "multi-channel",
        "single-site",
        "one-site",
        "two-site",
        "two-body",
        "three-body",
        "four-body",
        "odd-body",
        "even-body",
        "two-spin",
        "three-spin",
        "seven-spin",
        "free-fermion",
        "exact-diagonalization",
        "tensor-network",
        "matrix-product",
        "measurement-induced",
        "condensed-matter",
        "field-theoretic",
        "topological-charge",
        "system-environment",
        "system-size-dependent",
        "system-size-independent",
        "higher-order",
        "operator-algebraic",
        "position-dependent",
        "half-chain",
        "square-free",
        "multiplicity-free",
        "locality-preserving",
        "support-preserving",
        "no-go",
        "controlled-z",
        "even-span",
        "odd-span",
        "open-boundary",
        "periodic-boundary",
        "infinite-volume",
        "single-qudit",
        "mean-field",
        "weak-coupling",
        "strong-coupling",
        "double-exponential",
    }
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
    category: str = "readability"  # "vague_metaphor" | "unpackable_compound" | "readability" | "project_rule"


@dataclass
class MentorLintReport:
    issue_count: int
    issues: list[MentorLintIssue] = field(default_factory=list)
    metrics: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Compile a case-insensitive boundary-aware regex for a project phrase."""
    escaped = re.escape(phrase.strip())
    escaped = re.sub(r"\\ +", r"\\s+", escaped)
    prefix = r"\b" if phrase and phrase[0].isalnum() else ""
    suffix = r"\b" if phrase and phrase[-1].isalnum() else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


_STANDARD_COUNT_COMPOUND_RE = re.compile(
    r"^(?:one|two|three|four|five|six|seven|eight|nine|ten|single|double|triple|multi|few|many|"
    r"odd|even|half|full|unit|finite|infinite|short|long|nearest|next|low|high|zero|first|second|third)"
    r"-(?:site|body|spin|cell|fold|step|layer|leg|band|qubit|qudit|particle|component|"
    r"sublattice|parameter|term|mode|point|prime|integer|dimensional|channel|sector|block|loop)$",
    re.IGNORECASE,
)

_EXTRA_STANDARD_MATH_HYPHENS: frozenset[str] = frozenset(
    {
        "self-adjoint",
        "non-residue",
        "non-scalar",
        "non-zero",
        "non-negative",
        "non-positive",
        "non-empty",
        "non-singular",
        "non-vanishing",
        "non-commuting",
        "non-commutative",
        "non-orthogonal",
        "non-collinear",
        "non-coplanar",
        "straight-line",
        "right-hand",
        "left-hand",
        "closed-form",
        "eigen-state",
        "spin-orbit",
        "particle-hole",
        "electron-electron",
        "electron-phonon",
        "spin-spin",
        "site-dependent",
        "time-dependent",
        "time-independent",
        "scale-invariant",
        "gauge-invariant",
        "parity-odd",
        "parity-even",
        "anti-unitary",
        "anti-hermitian",
        "quasi-local",
        "quasi-periodic",
        "quasi-particle",
        "semi-infinite",
        "semi-classical",
        "pseudo-spin",
        "super-exchange",
        "coarse-grained",
        "fine-tuned",
        "well-separated",
        "pair-wise",
    }
)


def find_coined_compounds(
    prose_no_ph: str,
    *,
    allowed_compounds: set[str] | None = None,
) -> list[str]:
    """Return non-standard hyphenated compound tokens (excluding standard physics & project whitelist)."""
    extra_ok = {c.lower() for c in (allowed_compounds or set())}
    found: list[str] = []
    for tok in re.findall(r"\b[A-Za-z]+(?:-[A-Za-z]+)+\b", prose_no_ph):
        low = tok.lower()
        if (
            low in STANDARD_HYPHEN_TERMS
            or low in _EXTRA_STANDARD_MATH_HYPHENS
            or low in extra_ok
            or _STANDARD_COUNT_COMPOUND_RE.match(low)
        ):
            continue
        if low.startswith("ph-") or low.endswith("-ph") or len(tok) <= 4:
            continue
        found.append(tok)
    return found


def lint_physics_prose(
    text: str,
    *,
    is_raw_latex: bool = True,
    known_acronyms: set[str] | None = None,
    rules: ProjectRules | None = None,
) -> MentorLintReport:
    """Run advisory universal readability lints + optional `.asr-rules.yaml` checks on a paragraph.

    Works on either raw LaTeX (masked internally for prose analysis while checking optional
    notation rules on raw math) or already-masked placeholder text (`is_raw_latex=False`).
    """
    issues: list[MentorLintIssue] = []

    raw_text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if is_raw_latex:
        mask_res = mask_text(raw_text, mask_numbers=True, preserve_comments=True)
        prose = mask_res.masked
        raw_math_items = [v for k, v in mask_res.mapping.items() if k.startswith(("<MATH_", "<DMATH_"))]
    else:
        prose = raw_text
        raw_math_items = []

    prose_no_ph = PLACEHOLDER_RE.sub(" PH ", prose)
    words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", prose_no_ph)
    n_words = max(len(words), 1)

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

    metrics: dict[str, object] = {
        "word_count": n_words,
        "coined_hyphens": len(coined_hyphens),
        "coined_hyphens_per_100w": coined_per_100,
        "coined_compounds": sorted(set(coined_hyphens))[:12],
        "vague_metaphor_count": len(vague_hits),
        "parenthetical_count": len(parens),
        "long_parenthetical_count": len(long_parens),
        "comma_which_count": len(comma_which),
    }
    return MentorLintReport(issue_count=len(issues), issues=issues, metrics=metrics)
