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
    category: str = "readability"  # "vague_metaphor" | "unpackable_compound" | "non_academic_jargon" | "internal_shorthand" | "readability" | "project_rule"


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

    metrics: dict[str, object] = {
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
    }
    return MentorLintReport(issue_count=len(issues), issues=issues, metrics=metrics)
