"""Whole-manuscript terminology inventory, symbol-role drift, CS/ML domain & specialist-term clues.

Design contract (Visibility Lens Only — Zero Soft Pass/Fail Verdicts):
- Scans across 6 regions (`abstract`, `main`, `caption`, `figure_pdf`, `appendix`, `supplement`)
  and emits strictly factual inventories, clusters, domain clues, specialist-term first-use
  locators, counts, and `file:line` locations (`terminology_inventory`, `symbol_role_variants`,
  `terminology_duplicate_clues`, `non_standard_glossary`, `non_physics_domain_clues`,
  `unexplained_specialist_terms`).
- Never emits soft pass/fail verdicts, never blocks builds, and never modifies reranker scores.
- Acyclic dependency graph: imports only stdlib + `asr.manuscript_audits`, `asr.masker`,
  `asr.mentor_lint`, `asr.pdf_render`, `asr.rules` (NEVER `asr.scanner` or `asr.build_check`).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from typing import Any

from asr.manuscript_audits import (
    FigureFindingLike,
    SectionNodeLike,
    SourceLineLike,
    _cached_mask_text,
    _collapse_ws,
    _extract_braced_arg,
    _get_cached_pdf_info,
    _iter_lines_with_math_state,
    _strip_draft_annotations,
    _strip_tex_comment,
    _unmask_placeholders,
)
from asr.masker import PLACEHOLDER_RE, _scan_balanced
from asr.mentor_lint import _is_jargon_exempt, split_prose_sentences_for_lint
from asr.pdf_render import UNICODE_TO_LATEX_GREEK
from asr.rules import (
    _EXTRA_STANDARD_MATH_HYPHENS,
    _STANDARD_COUNT_COMPOUND_RE,
    STANDARD_HYPHEN_TERMS,
    STANDARD_PHYSICS_PHRASES,
    TRACKED_GREEK_MACROS,
    ProjectRules,
    _normalize_physics_phrase,
    extract_local_symbol_tokens,
    find_coined_compounds,
)

SIX_REGIONS: tuple[str, ...] = (
    "abstract",
    "main",
    "caption",
    "figure_pdf",
    "appendix",
    "supplement",
)

TERMINOLOGY_INVENTORY_CAP = 80
SYMBOL_ROLE_VARIANTS_CAP = 40
TERMINOLOGY_DUPLICATE_CLUES_CAP = 40
NON_STANDARD_GLOSSARY_CAP = 60
NON_PHYSICS_DOMAIN_CLUES_CAP = 40
UNEXPLAINED_SPECIALIST_TERMS_CAP = 50

# ---------------------------------------------------------------------------
# Regexes & Lexical Tables
# ---------------------------------------------------------------------------

_FIG_ENV_LOCAL_RE = re.compile(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", re.DOTALL)
_LABEL_LOCAL_RE = re.compile(r"\\label\{([^}]+)\}")
_SECTION_CMD_LINE_RE = re.compile(
    r"\\(?:letterhead|section|subsection|subsubsection|paragraph|title)\*?\s*\{[^{}]*\}(?:\s*\{[^{}]*\})?"
)
_RUNIN_EMPH_HEAD_RE = re.compile(r"^\s*\\(?:emph|textit)\{([^{}]{2,80}?)\}[.:]?\s*(?:---|--|—)")
_EXPLICIT_EMPH_RE = re.compile(r"\\emph\{([^{}]{2,80})\}")
_EXPLICIT_QUOTE_RE = re.compile(r"``([^'']{2,80})''")
_EXPLICIT_DEF_PHRASE_RE = re.compile(
    r"\b(?:called|termed|referred\s+to\s+as|known\s+as|denoted\s+(?:as|by)|named)\s+"
    r"(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z0-9-]+){0,3})",
    re.IGNORECASE,
)

_EMPH_STRUCTURAL_PREFIX_RE = re.compile(
    r"^(?:step|stage|case|part|claim|fact|proof|note|remark|example|property|condition|item|check)\b",
    re.IGNORECASE,
)

_GENERIC_EXPLICIT_PHRASES: frozenset[str] = frozenset(
    {
        "in particular", "for example", "for instance", "at least", "at most",
        "if and only if", "as well as", "on the other hand", "in general",
        "in fact", "in contrast", "in principle", "a priori", "et al",
        "any single", "every single", "not only", "even if", "only if",
        "such that", "so that", "more generally", "strictly speaking", "up to",
        "vice versa", "de facto", "in situ", "ad hoc", "per se",
    }
)

_TEMPLATE_AND_META_PHRASES: frozenset[str] = frozenset(
    {
        "main text", "supplemental material", "appendix section", "present work",
        "this work", "this paper", "this letter", "prior work", "previous work",
        "future work", "same time", "other hand", "first place", "second place",
        "following way", "particular case", "general case", "special case",
        "exact form", "explicit form", "left side", "right side",
        "left hand", "right hand", "upper bound", "lower bound",
    }
)

# Closed-class words, verbs, and template nouns that cannot start or end a glossary NP
_NP_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "this", "that", "these", "those", "my", "our", "your", "his", "her",
        "its", "their", "i", "we", "you", "he", "she", "it", "they", "me", "us", "him", "them",
        "each", "every", "either", "neither", "some", "any", "no", "none", "all", "both",
        "many", "much", "few", "several", "various", "certain", "other", "another", "such",
        "same", "different", "similar", "in", "on", "at", "to", "for", "of", "with", "by",
        "from", "into", "onto", "upon", "over", "under", "above", "below", "between", "among",
        "through", "throughout", "across", "along", "around", "near", "beyond", "within",
        "without", "against", "toward", "towards", "during", "before", "after", "since",
        "until", "till", "via", "per", "about", "as", "like", "unlike", "despite", "except",
        "and", "or", "nor", "but", "yet", "so", "if", "unless", "whether", "while", "whereas",
        "although", "though", "because", "when", "whenever", "where", "wherever", "wherein",
        "whereby", "than", "then", "which", "who", "whom", "whose", "what", "how", "however",
        "be", "is", "am", "are", "was", "were", "been", "being", "have", "has", "had",
        "having", "do", "does", "did", "doing", "done", "can", "could", "may", "might",
        "must", "shall", "should", "will", "would", "not", "never", "only", "just", "also",
        "even", "still", "already", "always", "often", "here", "there", "now", "thus", "hence",
        "therefore", "moreover", "furthermore", "nevertheless", "nonetheless", "instead",
        "otherwise", "consequently", "accordingly", "thereby", "meanwhile", "similarly",
        "likewise", "conversely", "additionally", "specifically", "finally", "respectively",
        "explicitly", "directly", "previously", "well", "very", "too", "quite", "rather",
        "almost", "nearly", "merely", "purely", "simply", "more", "most", "less", "least",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "ph", "fig", "figs", "eq", "eqs", "ref", "refs", "sec", "secs", "app", "tab", "tabs",
        "et", "al", "cf", "vs", "eg", "ie",
    }
)

_NP_VERBS_AND_PARTICIPLES: frozenset[str] = frozenset(
    {
        "show", "shows", "showed", "shown", "showing",
        "find", "finds", "found", "finding",
        "give", "gives", "gave", "given", "giving",
        "make", "makes", "made", "making",
        "take", "takes", "took", "taken", "taking",
        "use", "uses", "used", "using",
        "keep", "keeps", "kept", "hold", "holds", "held",
        "leave", "leaves", "left", "let", "lets",
        "get", "gets", "got", "become", "becomes", "became",
        "remain", "remains", "remained", "seem", "seems", "appear", "appears",
        "occur", "occurs", "occurred", "arise", "arises", "arose",
        "follow", "follows", "followed", "following",
        "lead", "leads", "led", "yield", "yields", "yielded",
        "produce", "produces", "produced", "induce", "induces", "induced",
        "cause", "causes", "caused", "require", "requires", "required",
        "need", "needs", "needed", "allow", "allows", "allowed",
        "enable", "enables", "enabled", "permit", "permits", "permitted",
        "prevent", "prevents", "prevented", "forbid", "forbids", "forbidden",
        "suppress", "suppresses", "suppressed", "enhance", "enhances", "enhanced",
        "increase", "increases", "increased", "decrease", "decreases", "decreased",
        "reduce", "reduces", "reduced", "grow", "grows", "grew",
        "depend", "depends", "depended", "rely", "relies", "relied",
        "determine", "determines", "determined", "define", "defines", "defined", "defining",
        "describe", "describes", "described", "describing",
        "capture", "captures", "captured", "predict", "predicts", "predicted",
        "confirm", "confirms", "confirmed", "reveal", "reveals", "revealed",
        "indicate", "indicates", "indicated", "suggest", "suggests", "suggested",
        "imply", "implies", "implied", "reflect", "reflects", "reflected",
        "demonstrate", "demonstrates", "demonstrated", "establish", "establishes", "established",
        "verify", "verifies", "verified", "prove", "proves", "proved", "proven",
        "explain", "explains", "explained", "highlight", "highlights", "highlighted",
        "illustrate", "illustrates", "illustrated", "distinguish", "distinguishes", "distinguished",
        "separate", "separates", "separated", "combine", "combines", "combined",
        "connect", "connects", "connected", "modify", "modifies", "modified",
        "alter", "alters", "altered", "preserve", "preserves", "preserved",
        "maintain", "maintains", "maintained", "restore", "restores", "restored",
        "destroy", "destroys", "destroyed", "create", "creates", "created",
        "generate", "generates", "generated", "build", "builds", "built",
        "develop", "develops", "developed", "obtain", "obtains", "obtained",
        "extract", "extracts", "extracted", "compute", "computes", "computed",
        "evaluate", "evaluates", "evaluated", "measure", "measures", "measured",
        "observe", "observes", "observed", "detect", "detects", "detected",
        "compare", "compares", "compared", "match", "matches", "matched",
        "agree", "agrees", "agreed", "differ", "differs", "differed",
        "compete", "competes", "competed", "dominate", "dominates", "dominated",
        "exceed", "exceeds", "exceeded", "reach", "reaches", "reached",
        "approach", "approaches", "approached", "enter", "enters", "entered",
        "persist", "persists", "persisted", "carry", "carries", "carried",
        "bear", "bears", "bore", "contain", "contains", "contained",
        "include", "includes", "included", "including", "involve", "involves", "involved",
        "provide", "provides", "provided", "offer", "offers", "offered",
        "represent", "represents", "represented", "characterize", "characterizes", "characterized",
        "classify", "classifies", "classified", "identify", "identifies", "identified",
        "resolve", "resolves", "resolved", "constrain", "constrains", "constrained",
        "restrict", "restricts", "restricted", "obey", "obeys", "obeyed",
        "satisfy", "satisfies", "satisfied", "violate", "violates", "violated",
        "commute", "commutes", "commuted", "guarantee", "guarantees", "guaranteed",
        "infer", "infers", "inferred", "conclude", "concludes", "concluded",
        "assume", "assumes", "assumed", "treat", "treats", "treated",
        "consider", "considers", "considered", "study", "studies", "studied",
        "examine", "examines", "examined", "check", "checks", "checked",
        "apply", "applies", "applied", "add", "adds", "added",
        "remove", "removes", "removed", "cancel", "cancels", "canceled", "cancelled",
        "vary", "varies", "varied", "extend", "extends", "extended",
        "called", "termed", "named", "known", "denoted", "referred",
        "written", "expressed", "related", "associated", "given", "fixed", "chosen",
        "corresponding", "satisfying", "respecting", "vanishing", "nonvanishing",
        "acting", "starting", "ending", "beginning", "following", "preceding",
    }
)

_NP_NON_HEAD_ADJECTIVES: frozenset[str] = frozenset(
    {
        "large", "small", "high", "low", "new", "old", "good", "bad", "clear", "simple",
        "exact", "direct", "full", "total", "general", "special", "particular", "unique",
        "trivial", "nontrivial", "non-trivial", "finite", "infinite", "local", "nonlocal",
        "non-local", "global", "uniform", "constant", "symmetric", "invariant", "gapped",
        "gapless", "critical", "orthogonal", "unitary", "hermitian", "abelian", "non-abelian",
        "linear", "nonlinear", "non-linear", "explicit", "implicit", "arbitrary", "random",
        "distinct", "identical", "equal", "equivalent", "proportional", "positive", "negative",
        "zero", "nonzero", "non-zero", "even", "odd", "real", "complex", "effective",
        "renormalized", "bare", "auxiliary", "physical", "spatial", "temporal", "internal",
        "external", "initial", "final", "early", "late", "previous", "prior", "subsequent",
        "above", "below", "first", "second", "third", "last", "next", "single", "double",
        "multiple", "available", "present", "absent", "possible", "impossible", "necessary",
        "sufficient", "true", "false", "valid", "invalid", "consistent", "consistent",
        "standard", "conventional", "generic", "typical", "specific", "relevant", "respective",
        "corresponding", "analogous", "opposite", "adjacent", "neighboring", "nearest",
        "long", "short", "wide", "narrow", "deep", "shallow", "strong", "weak", "fast", "slow",
        "pure", "mixed", "open", "closed", "free", "bound", "coupled", "decoupled",
        "driven", "static", "dynamic", "dynamical", "topological", "quantum", "classical",
        "thermal", "numerical", "analytical", "theoretical", "experimental",
    }
)

_NP_COMMON_ADVERBS: frozenset[str] = frozenset(
    {
        "simply", "merely", "purely", "directly", "indirectly", "explicitly", "implicitly",
        "precisely", "exactly", "approximately", "roughly", "typically", "generally",
        "usually", "frequently", "repeatedly", "systematically", "concurrently", "jointly",
        "closely", "strongly", "weakly", "slowly", "rapidly", "quickly", "smoothly",
        "sharply", "cleanly", "naturally", "readily", "easily", "partially", "fully",
        "completely", "entirely", "strictly", "simultaneously", "respectively", "specifically",
        "previously", "similarly", "accordingly", "consequently", "furthermore", "additionally",
        "initially", "finally", "originally", "eventually", "locally", "globally", "spatially",
        "temporally", "physically", "mathematically", "numerically", "analytically",
        "theoretically", "experimentally", "effectively", "essentially", "basically",
        "nearly", "almost", "already", "always", "often", "never", "still", "even", "only",
        "also", "just", "well", "very", "quite", "rather", "too", "highly",
        "elsewhere", "otherwise", "meanwhile", "moreover", "nonetheless", "nevertheless",
        "instead", "subsequently", "currently", "presently", "recently", "formerly",
        "nearby", "inside", "outside", "overall", "altogether", "conversely", "alternatively",
    }
)

_NP_GENERIC_META_WORDS: frozenset[str] = frozenset(
    {
        "section", "sections", "figure", "figures", "table", "tables", "equation",
        "equations", "appendix", "appendices", "theorem", "theorems", "lemma", "lemmas",
        "proposition", "propositions", "corollary", "corollaries", "remark", "remarks",
        "definition", "definitions", "example", "examples", "paper", "letter", "work",
        "manuscript", "draft", "subsection", "subsubsection", "panel", "panels",
    }
)

# Ultra-generic head nouns that shouldn't form noisy `shared_head_overlap` clusters without overlap/symbols
_ULTRA_GENERIC_HEADS: frozenset[str] = frozenset(
    {
        "system", "model", "state", "case", "value", "number", "type", "form", "part",
        "point", "limit", "term", "way", "set", "class", "property", "condition",
        "result", "effect", "behavior", "feature", "structure", "order",
    }
)

# Two-tier CS / software / ML domain-register patterns (Issue #4)
_CS_ENGINEERING_IMPORT_STEMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wrapper", re.compile(r"\bwrappers?\b", re.IGNORECASE)),
    ("payload", re.compile(r"\bpayloads?\b", re.IGNORECASE)),
    ("schema", re.compile(r"\bschemas?\b", re.IGNORECASE)),
    ("checksum", re.compile(r"\bchecksums?\b", re.IGNORECASE)),
    ("token", re.compile(r"\btokens?\b", re.IGNORECASE)),
    ("flag", re.compile(r"\bflags?\b", re.IGNORECASE)),
    ("dispatcher", re.compile(r"\bdispatchers?\b", re.IGNORECASE)),
    ("router", re.compile(r"\brouters?\b", re.IGNORECASE)),
    ("cache", re.compile(r"\bcaches?\b", re.IGNORECASE)),
    ("scaffold", re.compile(r"\bscaffolds?\b", re.IGNORECASE)),
    ("blueprint", re.compile(r"\bblueprints?\b", re.IGNORECASE)),
    ("surrogate", re.compile(r"\bsurrogates?\b", re.IGNORECASE)),
    ("classifier", re.compile(r"\bclassifiers?\b", re.IGNORECASE)),
    ("latent", re.compile(r"\blatent\b", re.IGNORECASE)),
    ("embedding", re.compile(r"\bembeddings?\b", re.IGNORECASE)),
    ("overhead", re.compile(r"\boverheads?\b", re.IGNORECASE)),
    ("bottleneck", re.compile(r"\bbottlenecks?\b", re.IGNORECASE)),
    ("footprint", re.compile(r"\bfootprints?\b", re.IGNORECASE)),
    ("fingerprint", re.compile(r"\bfingerprints?\b", re.IGNORECASE)),
    ("benchmark", re.compile(r"\bbenchmark(?:s|ed|ing)?\b", re.IGNORECASE)),
    ("pipeline", re.compile(r"\bpipelines?\b", re.IGNORECASE)),
    ("harness", re.compile(r"\b(?:test[\s-]+)?harness(?:es)?\b", re.IGNORECASE)),
    ("runbook", re.compile(r"\brunbooks?\b", re.IGNORECASE)),
    ("guardrail", re.compile(r"\bguardrails?\b", re.IGNORECASE)),
    ("telemetry", re.compile(r"\btelemetry\b", re.IGNORECASE)),
    ("workflow", re.compile(r"\bworkflows?\b", re.IGNORECASE)),
    ("ground-truth", re.compile(r"\bground[\s-]+truth\b", re.IGNORECASE)),
    ("end-to-end", re.compile(r"\bend[\s-]+to[\s-]+end\b", re.IGNORECASE)),
    ("ablation", re.compile(r"\bablations?\b", re.IGNORECASE)),
    ("ledger", re.compile(r"\bledgers?\b", re.IGNORECASE)),
    ("certif*", re.compile(r"\bcertif(?:y|ies|ied|ying|icate|icates|ication)\b", re.IGNORECASE)),
    ("sanity-check", re.compile(r"\bsanity[\s-]+checks?\b", re.IGNORECASE)),
    ("feature vector", re.compile(r"\bfeature\s+vectors?\b", re.IGNORECASE)),
    ("metadata", re.compile(r"\bmetadata\b", re.IGNORECASE)),
    ("parser", re.compile(r"\bparsers?\b", re.IGNORECASE)),
    ("serializer", re.compile(r"\bserializers?\b", re.IGNORECASE)),
    ("handler", re.compile(r"\bhandlers?\b", re.IGNORECASE)),
    ("adapter", re.compile(r"\badapters?\b", re.IGNORECASE)),
)

_CONTEXT_SENSITIVE_CS_STEMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("register", re.compile(r"\bregisters?\b", re.IGNORECASE)),
    ("decoder", re.compile(r"\bdecoders?\b", re.IGNORECASE)),
    ("encoder", re.compile(r"\bencoders?\b", re.IGNORECASE)),
    ("oracle", re.compile(r"\boracles?\b", re.IGNORECASE)),
    ("kernel", re.compile(r"\bkernels?\b", re.IGNORECASE)),
    ("protocol", re.compile(r"\bprotocols?\b", re.IGNORECASE)),
)

# Role-noun extraction patterns around <MATH_k>
_NP_CHUNK_RE = r"[A-Za-z][A-Za-z0-9-]*(?:\s+(?:of\s+)?[A-Za-z][A-Za-z0-9-]*){0,4}"
_BEFORE_MATH_PAIR_RE = re.compile(
    rf"({_NP_CHUNK_RE})\s+(?:is\s+denoted\s+(?:by|as)\s+|denoted\s+(?:by|as)\s+|is\s+)?"
    rf"(<MATH_[1-9]\d*>)"
)
_BEFORE_PAREN_MATH_PAIR_RE = re.compile(
    rf"({_NP_CHUNK_RE})\s*\(\s*(<MATH_[1-9]\d*>)\s*\)"
)
_AFTER_MATH_PAIR_RE = re.compile(
    rf"(<MATH_[1-9]\d*>)\s+(?:denotes?|represents?|is|are|gives?|labels?|counts?|measures?)\s+"
    rf"(?:the\s+|a\s+|an\s+)?({_NP_CHUNK_RE})"
)
_LET_MATH_BE_RE = re.compile(
    rf"\blet\s+(<MATH_[1-9]\d*>)\s+be\s+(?:the\s+|a\s+|an\s+)?({_NP_CHUNK_RE})",
    re.IGNORECASE,
)
_MATH_PAREN_DESC_RE = re.compile(
    rf"(<MATH_[1-9]\d*>)\s*\(\s*(?:the\s+|a\s+|an\s+)?({_NP_CHUNK_RE})\s*\)"
)

# Plain-text (figure_pdf) symbol-noun pairings
_GREEK_UNI_CLASS = "".join(re.escape(g) for g in sorted(UNICODE_TO_LATEX_GREEK))
_PDF_SYM_PAT = rf"(?:[{_GREEK_UNI_CLASS}]|[A-Z](?:_[A-Za-z0-9]+)?)"
_PDF_BEFORE_SYM_RE = re.compile(
    rf"\b({_NP_CHUNK_RE})\s*(?:\(\s*({_PDF_SYM_PAT})\s*\)|:\s*({_PDF_SYM_PAT})\b|\s+({_PDF_SYM_PAT})\b)"
)
_PDF_SYM_COLON_NP_RE = re.compile(
    rf"(?<![A-Za-z])({_PDF_SYM_PAT})\s*(?::|=|\bis\b)\s*(?:the\s+|a\s+|an\s+)?({_NP_CHUNK_RE})"
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _singularize_word(word: str) -> str:
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "zes", "ses")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "as", "os")):
        return w[:-1]
    return w


def _singularize_phrase(norm: str) -> str:
    toks = norm.split()
    if not toks:
        return norm
    toks[-1] = _singularize_word(toks[-1])
    return " ".join(toks)


def _extract_caption_line_keys_local(lines: list[SourceLineLike]) -> set[tuple[str, int]]:
    """Lightweight fallback to identify figure caption lines when caller omits `caption_line_keys`."""
    by_file: dict[str, list[SourceLineLike]] = defaultdict(list)
    for ln in lines:
        if ln.region != "preamble":
            by_file[ln.file].append(ln)

    cap_keys: set[tuple[str, int]] = set()
    for fname, flines in by_file.items():
        joined = "\n".join(ln.text for ln in flines)
        line_starts: list[tuple[int, int]] = []
        off = 0
        for ln in flines:
            line_starts.append((off, ln.line_no))
            off += len(ln.text) + 1
        for fm in _FIG_ENV_LOCAL_RE.finditer(joined):
            body = fm.group(2)
            cap_m = re.search(r"\\caption(?:\[[^\]]*\])?\s*\{", body)
            if not cap_m:
                continue
            end = _scan_balanced(body, cap_m.end() - 1, "{", "}")
            if end is None:
                continue
            cap_start = fm.start(2) + cap_m.start()
            cap_end = fm.start(2) + end
            for idx_ls, (start_off, lno) in enumerate(line_starts):
                next_off = line_starts[idx_ls + 1][0] if idx_ls + 1 < len(line_starts) else len(joined)
                if next_off > cap_start and start_off <= cap_end:
                    cap_keys.add((fname, lno))
    return cap_keys


def _clean_latex_to_prose_for_np(masked_text: str) -> str:
    s = _SECTION_CMD_LINE_RE.sub(" ", masked_text)
    s = re.sub(r"\\(?:emph|textbf|textit|textrm|textsl|textsc|text)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?", " ", s)
    s = re.sub(r"\\(?:label|ref|eqref|extref|cref|Cref|autoref|cite|url|href)\*?\{[^{}]*\}", " ", s)
    s = re.sub(r"\\[A-Za-z@]+\*?", " ", s)
    s = s.replace("``", " ").replace("''", " ").replace("~", " ")
    s = PLACEHOLDER_RE.sub(" _PH_ ", s)
    return s


def _clean_phrase_tokens(
    raw_phrase: str,
    *,
    allow_single_role: bool = False,
    take_prefix: bool = False,
) -> tuple[str, str] | None:
    """Clean a candidate English noun phrase; return `(surface, normalized)` or None if invalid."""
    s = raw_phrase.strip(" \t\n\r.,;:!?()[]{}\"'`~")
    if not s:
        return None
    s = re.sub(r"\\[A-Za-z@]+\*?", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None

    # Split into raw word tokens
    raw_toks = [t.strip(".,;:!?()[]{}\"'`") for t in s.split()]
    raw_toks = [t for t in raw_toks if t and re.search(r"[A-Za-z]", t)]
    if not raw_toks:
        return None

    # Strip leading determiners, prepositions, verbs, adverbs, and conjunctions
    while raw_toks:
        low0 = raw_toks[0].lower()
        if (
            low0 in _NP_STOPWORDS
            or low0 in _NP_VERBS_AND_PARTICIPLES
            or low0 in _NP_COMMON_ADVERBS
            or low0 in _NP_GENERIC_META_WORDS
        ):
            raw_toks.pop(0)
        else:
            break

    # Strip trailing stopwords/verbs/adverbs/dangling prepositions
    while raw_toks:
        low_last = raw_toks[-1].lower()
        if (
            low_last in _NP_STOPWORDS
            or low_last in _NP_VERBS_AND_PARTICIPLES
            or low_last in _NP_COMMON_ADVERBS
            or low_last in _NP_GENERIC_META_WORDS
        ):
            raw_toks.pop()
        else:
            break

    if not raw_toks:
        return None

    # Trim at any internal finite verb/clause boundary (except "of")
    cleaned_toks: list[str] = []
    for idx, tok in enumerate(raw_toks):
        low = tok.lower()
        if low == "of" and idx > 0 and idx + 1 < len(raw_toks):
            cleaned_toks.append(tok)
            continue
        is_break = (
            low in _NP_STOPWORDS
            or low in _NP_VERBS_AND_PARTICIPLES
            or low in _NP_COMMON_ADVERBS
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9'-]*", tok)
        )
        if is_break:
            if take_prefix and cleaned_toks:
                break
            cleaned_toks = []
            continue
        cleaned_toks.append(tok)

    if not cleaned_toks:
        return None

    # Cap at 4 words; reject trailing bare adjective unless explicit or multi-word role
    if len(cleaned_toks) > 4:
        cleaned_toks = cleaned_toks[:4] if take_prefix else cleaned_toks[-4:]
        while cleaned_toks and cleaned_toks[0].lower() == "of":
            cleaned_toks.pop(0)
        while cleaned_toks and cleaned_toks[-1].lower() == "of":
            cleaned_toks.pop()

    if not cleaned_toks:
        return None

    head_low = cleaned_toks[-1].lower()
    if head_low in _NP_NON_HEAD_ADJECTIVES or head_low in _NP_GENERIC_META_WORDS:
        return None
    if len(cleaned_toks[-1]) < 2:
        return None
    if not allow_single_role and len(cleaned_toks) == 1 and "-" not in cleaned_toks[0]:
        return None
    if len(cleaned_toks) == 1 and cleaned_toks[0].isupper() and len(cleaned_toks[0]) <= 5:
        return None

    surface = " ".join(cleaned_toks)
    norm = _normalize_physics_phrase(surface)
    if norm in _GENERIC_EXPLICIT_PHRASES or norm in _TEMPLATE_AND_META_PHRASES:
        return None
    if _EMPH_STRUCTURAL_PREFIX_RE.match(norm):
        return None
    return surface, norm


def _extract_multiword_np_spans(prose_clean: str) -> list[tuple[str, str]]:
    """Extract contiguous 2- and 3-word physics noun phrases from cleaned prose."""
    results: list[tuple[str, str]] = []
    # Split on punctuation / _PH_ / newlines so phrases never cross clauses or math placeholders
    chunks = re.split(r"(?:_PH_|[,.;:!?()\[\]{}\n])+", prose_clean)
    for chunk in chunks:
        words = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", chunk)
        if len(words) < 2:
            continue
        n = len(words)
        i = 0
        while i < n:
            w = words[i]
            wl = w.lower()
            if (
                wl in _NP_STOPWORDS
                or wl in _NP_VERBS_AND_PARTICIPLES
                or wl in _NP_COMMON_ADVERBS
                or wl in _NP_GENERIC_META_WORDS
                or w.isupper()
                or len(w) < 2
            ):
                i += 1
                continue
            # Grow contiguous content-word run
            j = i + 1
            while j < n:
                wj = words[j]
                wjl = wj.lower()
                if (
                    wjl in _NP_STOPWORDS
                    or wjl in _NP_VERBS_AND_PARTICIPLES
                    or wjl in _NP_COMMON_ADVERBS
                    or wjl in _NP_GENERIC_META_WORDS
                    or wj.isupper()
                    or len(wj) < 2
                ):
                    break
                j += 1
            run = words[i:j]
            run_len = len(run)
            if run_len >= 2:
                # Extract 2-word and 3-word windows ending in a valid noun head
                for win in (2, 3):
                    for k in range(0, run_len - win + 1):
                        sub = run[k : k + win]
                        # Skip TitleCase proper-noun pairs (e.g. author names) unless hyphenated/lowercase head
                        if all(t[0].isupper() and not t.isupper() for t in sub):
                            continue
                        head_l = sub[-1].lower()
                        if head_l in _NP_NON_HEAD_ADJECTIVES or head_l in _NP_GENERIC_META_WORDS:
                            continue
                        # Avoid starting a phrase with a bare participle/non-modifier
                        surf = " ".join(sub)
                        norm = _normalize_physics_phrase(surf)
                        if norm in _GENERIC_EXPLICIT_PHRASES or norm in _TEMPLATE_AND_META_PHRASES:
                            continue
                        if _EMPH_STRUCTURAL_PREFIX_RE.match(norm):
                            continue
                        results.append((surf, norm))
            i = j + 1
    return results


def _canonical_symbol_from_math(tex: str, custom_macros: dict[str, str]) -> str | None:
    """Return a single canonical math symbol when `tex` represents a single symbol or `LHS = ...`."""
    inner = tex.strip()
    if inner.startswith("$$") and inner.endswith("$$") and len(inner) >= 4:
        inner = inner[2:-2].strip()
    elif inner.startswith(r"\[") and inner.endswith(r"\]") and len(inner) >= 4:
        inner = inner[2:-2].strip()
    elif inner.startswith(r"\(") and inner.endswith(r"\)") and len(inner) >= 4:
        inner = inner[2:-2].strip()
    elif inner.startswith("$") and inner.endswith("$") and len(inner) >= 2:
        inner = inner[1:-1].strip()
    if not inner:
        return None
    # Skip dimension tags like `2D`, `3\mathrm{D}`, `(1+1)D`, pure numbers
    compact = re.sub(r"\s+", "", inner)
    if re.fullmatch(r"(?:[1-4](?:\\mathrm\{D\}|D)|\([1-3]\+1\)(?:\\mathrm\{D\}|D)|[+-]?\d+(?:\.\d+)?)", compact):
        return None
    # If relational / assignment expression, inspect LHS only
    m_rel = re.search(r"(=|:=|\\equiv|\\coloneqq|<|>|\\le|\\ge|\\leq|\\geq|\\sim|\\approx|\\propto)", inner)
    target = inner[: m_rel.start()].strip() if m_rel else inner
    if not target or len(target) > 40:
        return None
    syms = extract_local_symbol_tokens([f"${target}$"], known_symbols=None)
    # Also retain custom macros if present
    for mc in re.findall(r"\\[A-Za-z@]+", target):
        if mc in custom_macros and mc not in syms:
            syms.insert(0, mc)
    if len(syms) == 1:
        sym = syms[0]
        if sym in {"D", "1D", "2D", "3D"} or sym.startswith("\\mathbb"):
            return None
        return sym
    return None


def _normalize_pdf_symbol_token(raw_sym: str) -> str | None:
    s = raw_sym.strip()
    if not s:
        return None
    if s[0] in UNICODE_TO_LATEX_GREEK:
        rest = s[1:]
        return UNICODE_TO_LATEX_GREEK[s[0]] + rest
    if re.fullmatch(r"[A-Z](?:_[A-Za-z0-9]+)?", s) and s != "D":
        return s
    return None


def _semantic_head_for_term(norm: str) -> str:
    """Return semantic head noun (handling `<noun> of <object>` so `number of sites` -> `sites`)."""
    toks = norm.split()
    if not toks:
        return ""
    if "of" in toks:
        idx = toks.index("of")
        if idx + 1 < len(toks):
            return _singularize_word(toks[-1])
    return _singularize_word(toks[-1])


def _structural_head_noun(norm: str) -> str:
    toks = norm.split()
    if not toks:
        return ""
    return _singularize_word(toks[-1])


def _classify_symbol_variant_pair(t1: str, t2: str) -> str:
    """Classify a pair of terms bound to the same symbol as synonym_drift vs dual_object."""
    h1 = _semantic_head_for_term(t1)
    h2 = _semantic_head_for_term(t2)
    if h1 and h1 == h2:
        return "synonym_drift_on_symbol"
    w1 = { _singularize_word(w) for w in re.split(r"[\s-]+", t1) if w and w not in _NP_STOPWORDS }
    w2 = { _singularize_word(w) for w in re.split(r"[\s-]+", t2) if w and w not in _NP_STOPWORDS }
    # Remove generic quantity wrappers (`number`, `set`, `value`, `type`) from overlap test
    q_wrappers = {"number", "count", "amount", "set", "family", "value", "size"}
    c1 = w1 - q_wrappers
    c2 = w2 - q_wrappers
    if c1 and c2:
        jacc = len(c1 & c2) / len(c1 | c2)
        if jacc >= 0.45:
            return "synonym_drift_on_symbol"
    return "dual_object_candidate"


_GENERIC_HYPHEN_SKIP: frozenset[str] = frozenset(
    {
        "well-known", "well-established", "well-defined", "so-called",
        "in-plane", "out-of-plane", "on-site", "pair-wise", "et-al",
        "one-dimensional", "two-dimensional", "three-dimensional",
        "higher-dimensional", "lower-dimensional", "first-order", "second-order",
        "higher-order", "lower-order",
    }
)


def _match_domain_clues_in_text(
    text: str,
    *,
    allowed_jargon: set[str],
    allowed_compounds: set[str],
) -> list[tuple[str, str, str, int, int]]:
    """Return list of `(matched_surface, matched_stem, tier, start, end)` in `text` respecting whitelists."""
    exempt = allowed_jargon | allowed_compounds
    hits: list[tuple[str, str, str, int, int]] = []
    for tier, patterns in (
        ("cs_engineering_import", _CS_ENGINEERING_IMPORT_STEMS),
        ("context_sensitive_cs_adjacent", _CONTEXT_SENSITIVE_CS_STEMS),
    ):
        for stem, pat in patterns:
            for m in pat.finditer(text):
                matched = m.group(0)
                if _is_jargon_exempt(matched, exempt) or _is_jargon_exempt(stem, exempt):
                    continue
                hits.append((matched, stem, tier, m.start(), m.end()))
    return hits


def _expand_domain_object_phrase(prose: str, match_start: int, match_end: int, matched: str) -> str:
    """Expand a matched CS/ML word into its local noun-phrase object name (e.g. `constraint wrapper`)."""
    before = prose[max(0, match_start - 40) : match_start]
    after = prose[match_end : min(len(prose), match_end + 35)]
    m_before = re.search(r"([A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z][A-Za-z0-9-]*)?)\s*$", before)
    prefix_words: list[str] = []
    if m_before:
        for w in m_before.group(1).split():
            wl = w.lower()
            if (
                wl not in _NP_STOPWORDS
                and wl not in _NP_VERBS_AND_PARTICIPLES
                and wl not in _NP_COMMON_ADVERBS
                and wl not in _NP_GENERIC_META_WORDS
                and wl not in {"ph"}
            ):
                prefix_words.append(w)
            else:
                prefix_words = []
    m_after = re.match(r"^\s+([A-Za-z][A-Za-z0-9-]*)\b", after)
    suffix_words: list[str] = []
    if m_after:
        aw = m_after.group(1)
        awl = aw.lower()
        if (
            awl not in _NP_STOPWORDS
            and awl not in _NP_VERBS_AND_PARTICIPLES
            and awl not in _NP_COMMON_ADVERBS
            and awl not in _NP_NON_HEAD_ADJECTIVES
            and awl not in _NP_GENERIC_META_WORDS
            and awl not in {"ph"}
        ):
            suffix_words.append(aw)
    parts = prefix_words[-1:] + [matched] + (suffix_words[:1] if not prefix_words else [])
    cand = " ".join(parts).strip()
    return cand if cand else matched


# ---------------------------------------------------------------------------
# Main Public Entry Point
# ---------------------------------------------------------------------------


def audit_terminology_and_domain(
    lines: list[SourceLineLike],
    *,
    sections: list[SectionNodeLike] | None = None,
    figures: list[FigureFindingLike] | None = None,
    fig_blocks: list[dict[str, Any]] | None = None,
    caption_line_keys: set[tuple[str, int]] | None = None,
    custom_macros: dict[str, str] | None = None,
    rules: ProjectRules | None = None,
    annotated_lines: list[tuple[SourceLineLike, bool]] | None = None,
    pdf_cache: dict[str, dict[str, Any]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> dict[str, Any]:
    """Audit terminology inventory, symbol-role drift, duplicate clues, non-standard glossary, and domain register.

    Strictly Visibility Lens Only — returns bounded lists + pre-cap counts across the 6 manuscript regions.
    """
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    eff_macros = dict(custom_macros or {})
    if caption_line_keys is not None:
        eff_cap_keys = caption_line_keys
    elif fig_blocks:
        # Derive caption line keys if fig_blocks provided without explicit set
        eff_cap_keys = _extract_caption_line_keys_local(lines)
    else:
        eff_cap_keys = _extract_caption_line_keys_local(lines)

    allowed_compounds = {c.strip() for c in (rules.allowed_compounds if rules else []) if c.strip()}
    allowed_jargon = {j.strip() for j in (rules.allowed_jargon if rules else []) if j.strip()}
    canonical_terms_norm: set[str] = set()
    if rules and rules.canonical_glossary:
        for canon_k in rules.canonical_glossary:
            nk = _normalize_physics_phrase(canon_k)
            if nk:
                canonical_terms_norm.add(nk)
                canonical_terms_norm.add(_singularize_phrase(nk))

    # Aggregators
    # term_records[norm] -> metadata
    term_records: dict[str, dict[str, Any]] = {}
    # hyphen_records[norm] -> occurrences of all non-boilerplate hyphenated tokens (for orthographic variant pairing)
    hyphen_records: dict[str, list[tuple[str, str, str, list[str]]]] = defaultdict(list)
    # compound_records[norm] -> metadata (subset/extra for non_standard_glossary)
    compound_records: dict[str, dict[str, Any]] = {}
    # symbol_roles[symbol][norm_term] -> metadata
    symbol_roles: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    # domain_records[(norm_term, matched_stem, tier)] -> metadata
    domain_records: dict[tuple[str, str, str], dict[str, Any]] = {}

    _KIND_PRIORITY = {
        "explicit_def": 0,
        "explicit_emph": 1,
        "explicit_quote": 2,
        "coined_compound": 3,
        "recurring_phrase": 4,
    }

    def _record_term(
        surface: str,
        norm: str,
        kind: str,
        region: str,
        loc: str,
        paired_syms: list[str] | None = None,
    ) -> None:
        if not norm or len(norm) < 3:
            return
        rec = term_records.get(norm)
        if rec is None:
            rec = {
                "term": surface,
                "normalized": norm,
                "kind": kind,
                "total_count": 0,
                "region_counts": {r: 0 for r in SIX_REGIONS},
                "first_location": loc,
                "locations": [],
                "_loc_set": set(),
                "paired_symbols": [],
                "_sym_set": set(),
            }
            term_records[norm] = rec
        else:
            if _KIND_PRIORITY.get(kind, 9) < _KIND_PRIORITY.get(rec["kind"], 9):
                rec["kind"] = kind
                rec["term"] = surface
        rec["total_count"] += 1
        if region in rec["region_counts"]:
            rec["region_counts"][region] += 1
        if loc not in rec["_loc_set"] and len(rec["locations"]) < 6:
            rec["_loc_set"].add(loc)
            rec["locations"].append(loc)
        for s in paired_syms or ():
            if s and s not in rec["_sym_set"] and len(rec["paired_symbols"]) < 6:
                rec["_sym_set"].add(s)
                rec["paired_symbols"].append(s)

    def _record_compound(
        surface: str,
        norm: str,
        region: str,
        loc: str,
        paired_syms: list[str] | None = None,
    ) -> None:
        rec = compound_records.get(norm)
        if rec is None:
            rec = {
                "term": surface,
                "normalized": norm,
                "kind": "coined_compound",
                "count": 0,
                "regions": [],
                "_reg_set": set(),
                "first_definition": loc,
                "paired_symbols": [],
                "_sym_set": set(),
            }
            compound_records[norm] = rec
        rec["count"] += 1
        if region not in rec["_reg_set"]:
            rec["_reg_set"].add(region)
            rec["regions"].append(region)
        for s in paired_syms or ():
            if s and s not in rec["_sym_set"]:
                rec["_sym_set"].add(s)
                rec["paired_symbols"].append(s)

    def _record_symbol_role(
        sym: str,
        surface: str,
        norm: str,
        region: str,
        loc: str,
    ) -> None:
        if not sym or not norm:
            return
        by_term = symbol_roles[sym]
        trec = by_term.get(norm)
        if trec is None:
            trec = {
                "term": surface,
                "count": 0,
                "regions": [],
                "_reg_set": set(),
                "locations": [],
                "_loc_set": set(),
            }
            by_term[norm] = trec
        trec["count"] += 1
        if region not in trec["_reg_set"]:
            trec["_reg_set"].add(region)
            trec["regions"].append(region)
        if loc not in trec["_loc_set"] and len(trec["locations"]) < 4:
            trec["_loc_set"].add(loc)
            trec["locations"].append(loc)

    def _record_domain_clue(
        surface: str,
        matched_stem: str,
        tier: str,
        region: str,
        loc: str,
        paired_symbol: str | None = None,
    ) -> None:
        norm_t = _normalize_physics_phrase(surface)
        if not norm_t:
            return
        key = (norm_t, matched_stem, tier)
        drec = domain_records.get(key)
        if drec is None:
            drec = {
                "term": surface,
                "matched_stem": matched_stem,
                "tier": tier,
                "count": 0,
                "regions": [],
                "_reg_set": set(),
                "first_location": loc,
                "locations": [],
                "_loc_set": set(),
                "paired_symbol": paired_symbol,
            }
            domain_records[key] = drec
        drec["count"] += 1
        if region not in drec["_reg_set"]:
            drec["_reg_set"].add(region)
            drec["regions"].append(region)
        if loc not in drec["_loc_set"] and len(drec["locations"]) < 6:
            drec["_loc_set"].add(loc)
            drec["locations"].append(loc)
        if drec["paired_symbol"] is None and paired_symbol is not None:
            drec["paired_symbol"] = paired_symbol

    # Helper to process a prose unit (TeX line or figure_pdf line)
    def _scan_tex_unit(raw_text: str, region: str, loc: str) -> None:
        cleaned = _strip_draft_annotations(_strip_tex_comment(raw_text)).strip()
        if not cleaned:
            return
        # Skip run-in heading command prefix if present so title isn't misparsed as emphasized glossary term
        rm_runin = _RUNIN_EMPH_HEAD_RE.match(cleaned)
        if rm_runin:
            cleaned = cleaned[rm_runin.end() :].strip()
            if not cleaned:
                return
        # Skip pure section heading lines or preamble/env lines
        if re.fullmatch(
            r"\\(?:letterhead|section|subsection|subsubsection|paragraph)\*?\{[^{}]*\}(?:\{[^{}]*\})?",
            cleaned,
        ):
            return
        if re.fullmatch(r"\\(?:begin|end)\{[^}]+\}(?:\[[^\]]*\])?", cleaned):
            return

        mres = _cached_mask_text(cleaned, mask_numbers=True, cache=mask_cache)
        masked = mres.masked

        # Resolve single-symbol placeholders on this line
        ph_to_sym: dict[str, str] = {}
        for ph, tex in mres.mapping.items():
            if ph.startswith("<MATH_"):
                csym = _canonical_symbol_from_math(tex, eff_macros)
                if csym:
                    ph_to_sym[ph] = csym

        # Local symbol pairing patterns
        line_paired_syms_by_norm: dict[str, list[str]] = defaultdict(list)

        for pat, sym_first in (
            (_BEFORE_MATH_PAIR_RE, False),
            (_BEFORE_PAREN_MATH_PAIR_RE, False),
            (_AFTER_MATH_PAIR_RE, True),
            (_LET_MATH_BE_RE, True),
            (_MATH_PAREN_DESC_RE, True),
        ):
            for pm in pat.finditer(masked):
                if sym_first:
                    ph_tok, raw_np = pm.group(1), pm.group(2)
                else:
                    raw_np, ph_tok = pm.group(1), pm.group(2)
                sym = ph_to_sym.get(ph_tok)
                if not sym:
                    continue
                cleaned_np = _clean_phrase_tokens(raw_np, allow_single_role=True, take_prefix=sym_first)
                if not cleaned_np:
                    continue
                surf_np, norm_np = cleaned_np
                # If `<single word> <MATH_k>` is immediately followed by `<MATH_k> is/denotes/...`,
                # `<MATH_k>` is the subject of the verb rather than an appositive of the preceding word.
                if (
                    not sym_first
                    and pat is _BEFORE_MATH_PAIR_RE
                    and " " not in norm_np
                    and "-" not in norm_np
                    and re.match(
                        r"^\s+(?:denotes?|represents?|is|are|gives?|labels?|counts?|measures?)\b",
                        masked[pm.end() :],
                    )
                ):
                    continue
                _record_symbol_role(sym, surf_np, norm_np, region, loc)
                if sym not in line_paired_syms_by_norm[norm_np]:
                    line_paired_syms_by_norm[norm_np].append(sym)

        # Strip section commands for explicit & NP scanning
        masked_no_head = _SECTION_CMD_LINE_RE.sub(" ", masked)

        # 1. Explicit \emph{...}, ``...'', and `called/termed/...`
        explicit_norms_here: set[str] = set()
        for em in _EXPLICIT_EMPH_RE.finditer(masked_no_head):
            raw_in = em.group(1)
            syms_in = [
                ph_to_sym[m.group(0)]
                for m in PLACEHOLDER_RE.finditer(raw_in)
                if m.group(0) in ph_to_sym
            ]
            no_ph = PLACEHOLDER_RE.sub(" ", raw_in)
            cleaned_np = _clean_phrase_tokens(no_ph, allow_single_role=True)
            if cleaned_np:
                surf, norm = cleaned_np
                # Allow 1-word emph only if hyphenated or paired with symbol
                if " " in norm or "-" in norm or syms_in:
                    explicit_norms_here.add(norm)
                    p_syms = list(dict.fromkeys(syms_in + line_paired_syms_by_norm.get(norm, [])))
                    _record_term(surf, norm, "explicit_emph", region, loc, p_syms)

        for qm in _EXPLICIT_QUOTE_RE.finditer(masked_no_head):
            raw_in = qm.group(1)
            syms_in = [
                ph_to_sym[m.group(0)]
                for m in PLACEHOLDER_RE.finditer(raw_in)
                if m.group(0) in ph_to_sym
            ]
            no_ph = PLACEHOLDER_RE.sub(" ", raw_in)
            cleaned_np = _clean_phrase_tokens(no_ph, allow_single_role=True)
            if cleaned_np:
                surf, norm = cleaned_np
                if " " in norm or "-" in norm or syms_in:
                    explicit_norms_here.add(norm)
                    p_syms = list(dict.fromkeys(syms_in + line_paired_syms_by_norm.get(norm, [])))
                    _record_term(surf, norm, "explicit_quote", region, loc, p_syms)

        for dm in _EXPLICIT_DEF_PHRASE_RE.finditer(masked_no_head):
            raw_in = dm.group(1)
            after_slice = masked_no_head[dm.end() : dm.end() + 24]
            syms_after = [
                ph_to_sym[m.group(0)]
                for m in PLACEHOLDER_RE.finditer(after_slice)
                if m.group(0) in ph_to_sym
            ]
            cleaned_np = _clean_phrase_tokens(raw_in, allow_single_role=True)
            if cleaned_np:
                surf, norm = cleaned_np
                if " " in norm or "-" in norm or syms_after:
                    explicit_norms_here.add(norm)
                    p_syms = list(dict.fromkeys(syms_after + line_paired_syms_by_norm.get(norm, [])))
                    _record_term(surf, norm, "explicit_def", region, loc, p_syms)

        # 2. Prose multi-word physics noun phrases
        prose_clean = _clean_latex_to_prose_for_np(masked_no_head)
        for surf, norm in _extract_multiword_np_spans(prose_clean):
            if norm in explicit_norms_here:
                continue  # Avoid double-counting same span on the same line
            _record_term(surf, norm, "recurring_phrase", region, loc, line_paired_syms_by_norm.get(norm))

        # 3. Hyphenated compounds (coined -> non_standard_glossary; all non-boilerplate -> orthographic twin check)
        prose_no_ph_plain = re.sub(r"\s+", " ", prose_clean.replace("_PH_", " PH "))
        for raw_hyp in re.findall(r"\b[A-Za-z]{2,}(?:-[A-Za-z]{2,})+\b", prose_no_ph_plain):
            norm_h = _normalize_physics_phrase(raw_hyp)
            if norm_h in _GENERIC_HYPHEN_SKIP or norm_h.startswith("ph-") or norm_h.endswith("-ph") or len(raw_hyp) <= 4:
                continue
            if norm_h not in explicit_norms_here:
                hyphen_records[norm_h].append((raw_hyp, region, loc, list(line_paired_syms_by_norm.get(norm_h, ()))))

        for cmp_tok in find_coined_compounds(prose_no_ph_plain, allowed_compounds=allowed_compounds):
            norm_c = _normalize_physics_phrase(cmp_tok)
            if _is_jargon_exempt(norm_c, allowed_jargon | allowed_compounds):
                continue
            _record_compound(cmp_tok, norm_c, region, loc, line_paired_syms_by_norm.get(norm_c))
            if norm_c not in explicit_norms_here:
                _record_term(cmp_tok, norm_c, "recurring_phrase", region, loc, line_paired_syms_by_norm.get(norm_c))

        # 4. Non-physics / CS / ML domain clues
        prose_for_domain = prose_clean.replace("_PH_", " ")
        for matched_surf, matched_stem, tier, m_start, m_end in _match_domain_clues_in_text(
            prose_for_domain,
            allowed_jargon=allowed_jargon,
            allowed_compounds=allowed_compounds,
        ):
            expanded = _expand_domain_object_phrase(prose_for_domain, m_start, m_end, matched_surf)
            if _is_jargon_exempt(expanded, allowed_jargon | allowed_compounds):
                continue
            exp_norm = _normalize_physics_phrase(expanded)
            paired_s = (line_paired_syms_by_norm.get(exp_norm) or [None])[0]
            _record_domain_clue(expanded, matched_stem, tier, region, loc, paired_symbol=paired_s)

    # Scan TeX lines across abstract, main, caption, appendix, supplement
    for ln, in_dm in annotated:
        if ln.region == "preamble" or in_dm:
            continue
        if ln.region not in ("abstract", "main", "appendix", "supplement"):
            continue
        eff_region = "caption" if (ln.file, ln.line_no) in eff_cap_keys else ln.region
        loc = f"{ln.file}:{ln.line_no}"
        _scan_tex_unit(ln.text, eff_region, loc)

    # Scan embedded figure PDF text under region="figure_pdf"
    if figures:
        for fig in figures:
            fig_loc = f"figure:{fig.label}" if fig.label else f"figure:{fig.file}:{fig.line_no}"
            pdf_chunks: list[str] = []
            for img_path in fig.image_paths:
                if str(img_path).lower().endswith(".pdf"):
                    info = _get_cached_pdf_info(img_path, pdf_cache)
                    if info.get("available") and info.get("full_text"):
                        pdf_chunks.append(str(info["full_text"]))
            pdf_text = "\n".join(pdf_chunks).strip()
            if not pdf_text and fig.pdf_text_preview:
                pdf_text = str(fig.pdf_text_preview).strip()
            if not pdf_text:
                continue

            for raw_pdf_line in pdf_text.splitlines():
                pdf_line = raw_pdf_line.strip()
                if not pdf_line:
                    continue

                # Symbol <-> NP pairing in PDF text
                pdf_paired_syms: dict[str, list[str]] = defaultdict(list)
                for pm in _PDF_BEFORE_SYM_RE.finditer(pdf_line):
                    raw_np = pm.group(1)
                    raw_sym = pm.group(2) or pm.group(3) or pm.group(4) or ""
                    csym = _normalize_pdf_symbol_token(raw_sym)
                    cleaned_np = _clean_phrase_tokens(raw_np, allow_single_role=True)
                    if csym and cleaned_np:
                        surf_np, norm_np = cleaned_np
                        _record_symbol_role(csym, surf_np, norm_np, "figure_pdf", fig_loc)
                        if csym not in pdf_paired_syms[norm_np]:
                            pdf_paired_syms[norm_np].append(csym)

                for pm in _PDF_SYM_COLON_NP_RE.finditer(pdf_line):
                    raw_sym, raw_np = pm.group(1), pm.group(2)
                    csym = _normalize_pdf_symbol_token(raw_sym)
                    cleaned_np = _clean_phrase_tokens(raw_np, allow_single_role=True, take_prefix=True)
                    if csym and cleaned_np:
                        surf_np, norm_np = cleaned_np
                        _record_symbol_role(csym, surf_np, norm_np, "figure_pdf", fig_loc)
                        if csym not in pdf_paired_syms[norm_np]:
                            pdf_paired_syms[norm_np].append(csym)

                # Multi-word NPs in figure_pdf
                for surf, norm in _extract_multiword_np_spans(pdf_line):
                    _record_term(surf, norm, "recurring_phrase", "figure_pdf", fig_loc, pdf_paired_syms.get(norm))

                # Hyphenated compounds in figure_pdf
                for raw_hyp in re.findall(r"\b[A-Za-z]{2,}(?:-[A-Za-z]{2,})+\b", pdf_line):
                    norm_h = _normalize_physics_phrase(raw_hyp)
                    if norm_h in _GENERIC_HYPHEN_SKIP or norm_h.startswith("ph-") or norm_h.endswith("-ph") or len(raw_hyp) <= 4:
                        continue
                    hyphen_records[norm_h].append((raw_hyp, "figure_pdf", fig_loc, list(pdf_paired_syms.get(norm_h, ()))))

                for cmp_tok in find_coined_compounds(pdf_line, allowed_compounds=allowed_compounds):
                    norm_c = _normalize_physics_phrase(cmp_tok)
                    if _is_jargon_exempt(norm_c, allowed_jargon | allowed_compounds):
                        continue
                    _record_compound(cmp_tok, norm_c, "figure_pdf", fig_loc, pdf_paired_syms.get(norm_c))
                    _record_term(cmp_tok, norm_c, "recurring_phrase", "figure_pdf", fig_loc, pdf_paired_syms.get(norm_c))

                # CS/ML domain clues in figure_pdf
                for matched_surf, matched_stem, tier, m_start, m_end in _match_domain_clues_in_text(
                    pdf_line,
                    allowed_jargon=allowed_jargon,
                    allowed_compounds=allowed_compounds,
                ):
                    expanded = _expand_domain_object_phrase(pdf_line, m_start, m_end, matched_surf)
                    if _is_jargon_exempt(expanded, allowed_jargon | allowed_compounds):
                        continue
                    exp_norm = _normalize_physics_phrase(expanded)
                    paired_s = (pdf_paired_syms.get(exp_norm) or [None])[0]
                    _record_domain_clue(expanded, matched_stem, tier, "figure_pdf", fig_loc, paired_symbol=paired_s)

    # Promote hyphenated tokens whose unhyphenated twin exists in `term_records` (e.g. `unit cell` <-> `unit-cell`)
    for norm_h, occ_list in hyphen_records.items():
        if norm_h in term_records:
            continue
        spaced_twin = norm_h.replace("-", " ")
        if spaced_twin in term_records or _singularize_phrase(spaced_twin) in term_records:
            for surf_h, reg_h, loc_h, psyms_h in occ_list:
                _record_term(surf_h, norm_h, "recurring_phrase", reg_h, loc_h, psyms_h)

    # -----------------------------------------------------------------------
    # 1. Build `terminology_inventory` (explicit terms + recurring >= 2 phrases)
    # -----------------------------------------------------------------------
    raw_inventory: list[dict[str, Any]] = []
    for norm, rec in term_records.items():
        is_explicit = rec["kind"] in ("explicit_emph", "explicit_quote", "explicit_def")
        has_spaced_twin = ("-" in norm) and (
            norm.replace("-", " ") in term_records
            or _singularize_phrase(norm.replace("-", " ")) in term_records
        )
        if not is_explicit and not has_spaced_twin and rec["total_count"] < 2:
            continue
        raw_inventory.append(
            {
                "term": rec["term"],
                "normalized": norm,
                "kind": rec["kind"],
                "total_count": rec["total_count"],
                "region_counts": rec["region_counts"],
                "first_location": rec["first_location"],
                "locations": rec["locations"][:6],
                "paired_symbols": rec["paired_symbols"][:6],
            }
        )

    raw_inventory.sort(
        key=lambda item: (
            -int(item["total_count"]),
            -sum(1 for v in item["region_counts"].values() if v > 0),
            str(item["normalized"]),
        )
    )
    total_terminology_inventory = len(raw_inventory)
    terminology_inventory = raw_inventory[:TERMINOLOGY_INVENTORY_CAP]

    # -----------------------------------------------------------------------
    # 2. Build `symbol_role_variants` (#3 synonym_drift_on_symbol & #6 dual_object_candidate)
    # -----------------------------------------------------------------------
    raw_sym_variants: list[dict[str, Any]] = []
    for sym, by_term in symbol_roles.items():
        # Collapse singular/plural surface duplicates when identical under singularization
        merged_terms: dict[str, dict[str, Any]] = {}
        for norm_t, trec in by_term.items():
            sing_key = _singularize_phrase(norm_t)
            mrec = merged_terms.get(sing_key)
            if mrec is None:
                merged_terms[sing_key] = {
                    "term": trec["term"],
                    "norm": norm_t,
                    "count": trec["count"],
                    "regions": list(trec["regions"]),
                    "locations": list(trec["locations"]),
                }
            else:
                mrec["count"] += trec["count"]
                for r in trec["regions"]:
                    if r not in mrec["regions"]:
                        mrec["regions"].append(r)
                for l in trec["locations"]:
                    if l not in mrec["locations"] and len(mrec["locations"]) < 4:
                        mrec["locations"].append(l)

        if len(merged_terms) < 2:
            continue

        variants_list = sorted(
            merged_terms.values(),
            key=lambda v: (-int(v["count"]), str(v["term"]).lower()),
        )
        # Classify pair relations among variants
        pair_kinds: set[str] = set()
        for i_idx in range(len(variants_list)):
            for j_idx in range(i_idx + 1, len(variants_list)):
                pair_kinds.add(
                    _classify_symbol_variant_pair(
                        variants_list[i_idx]["norm"],
                        variants_list[j_idx]["norm"],
                    )
                )
        if len(variants_list) >= 3 and len(pair_kinds) > 1:
            clue_kind = "mixed"
        elif "synonym_drift_on_symbol" in pair_kinds and "dual_object_candidate" not in pair_kinds:
            clue_kind = "synonym_drift_on_symbol"
        elif "dual_object_candidate" in pair_kinds and "synonym_drift_on_symbol" not in pair_kinds:
            clue_kind = "dual_object_candidate"
        else:
            clue_kind = "mixed"

        total_occ = sum(int(v["count"]) for v in variants_list)
        sample_names = ", ".join(f"'{v['term']}'" for v in variants_list[:4])
        raw_sym_variants.append(
            {
                "symbol": sym,
                "variant_count": len(variants_list),
                "clue_kind": clue_kind,
                "variants": [
                    {
                        "term": v["term"],
                        "count": v["count"],
                        "regions": v["regions"],
                        "locations": v["locations"][:4],
                    }
                    for v in variants_list
                ],
                "detail": (
                    f"Symbol '{sym}' is paired with {len(variants_list)} distinct English terms "
                    f"({sample_names}) [{clue_kind}]."
                ),
                "_sort_occ": total_occ,
            }
        )

    raw_sym_variants.sort(
        key=lambda x: (-int(x["variant_count"]), -int(x["_sort_occ"]), str(x["symbol"]))
    )
    for item in raw_sym_variants:
        item.pop("_sort_occ", None)
    total_symbol_role_variants = len(raw_sym_variants)
    symbol_role_variants = raw_sym_variants[:SYMBOL_ROLE_VARIANTS_CAP]

    # -----------------------------------------------------------------------
    # 3. Build `terminology_duplicate_clues`
    # -----------------------------------------------------------------------
    # Work from all inventory items (pre-cap, up to top 200 by count for bounded runtime)
    inv_for_cluster = raw_inventory[:200]
    inv_by_norm: dict[str, dict[str, Any]] = {item["normalized"]: item for item in inv_for_cluster}
    dup_clues: list[dict[str, Any]] = []
    seen_cluster_keys: set[tuple[str, tuple[str, ...]]] = set()

    def _add_cluster(
        cluster_kind: str,
        members: list[dict[str, Any]],
        head_noun: str,
        detail: str,
    ) -> None:
        terms_sorted = sorted({str(m["normalized"]) for m in members})
        if len(terms_sorted) < 2:
            return
        ckey = (cluster_kind, tuple(terms_sorted))
        if ckey in seen_cluster_keys:
            return
        seen_cluster_keys.add(ckey)

        region_summary: dict[str, dict[str, int]] = {}
        locs: list[str] = []
        loc_seen: set[str] = set()
        for m in sorted(members, key=lambda x: str(x["normalized"])):
            t_norm = str(m["normalized"])
            region_summary[t_norm] = {
                r: int(c) for r, c in m["region_counts"].items() if int(c) > 0
            }
            for l in m["locations"]:
                if l not in loc_seen and len(locs) < 6:
                    loc_seen.add(l)
                    locs.append(l)

        dup_clues.append(
            {
                "cluster_kind": cluster_kind,
                "terms": terms_sorted,
                "head_noun": head_noun,
                "region_summary": region_summary,
                "locations": locs,
                "detail": detail,
            }
        )

    # (a) orthographic_variant: collapse spaces/hyphens + singularize -> catches `unit cell` vs `unit-cell`, `non-local` vs `nonlocal`
    ortho_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in inv_for_cluster:
        norm = str(item["normalized"])
        ortho_key = re.sub(r"[\s-]+", "", _singularize_phrase(norm))
        ortho_groups[ortho_key].append(item)

    ortho_clustered_pairs: set[frozenset[str]] = set()
    for ortho_key, members in ortho_groups.items():
        if len(members) < 2:
            continue
        # Require at least one genuine hyphen/spacing difference (not pure singular vs plural)
        no_plural_keys = {re.sub(r"[\s-]+", " ", _singularize_phrase(str(m["normalized"]))) for m in members}
        distinct_spaced = {str(m["normalized"]).replace("-", " ") for m in members}
        # Trigger if hyphen/spacing differs (either `"unit cell"` vs `"unit-cell"` or `"non-local"` vs `"nonlocal"`)
        has_hyphen_or_space_diff = (
            len({str(m["normalized"]).replace("-", "") for m in members}) > 1
            or any("-" in str(m["normalized"]) for m in members)
            and any("-" not in str(m["normalized"]) for m in members)
            or len(no_plural_keys) > 1
        )
        if not has_hyphen_or_space_diff and len(distinct_spaced) <= 1:
            continue
        head_n = _structural_head_noun(str(members[0]["normalized"]))
        names = ", ".join(f"'{m['normalized']}'" for m in members[:4])
        _add_cluster(
            "orthographic_variant",
            members,
            head_n,
            f"Orthographic/hyphenation variants detected: {names}.",
        )
        for i_m in range(len(members)):
            for j_m in range(i_m + 1, len(members)):
                ortho_clustered_pairs.add(
                    frozenset((str(members[i_m]["normalized"]), str(members[j_m]["normalized"])))
                )

    # (b) & (c) Group by structural head noun for region_split_synonym & shared_head_overlap
    by_head: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in inv_for_cluster:
        norm = str(item["normalized"])
        # Only multi-word or hyphenated terms have meaningful modifier + head noun
        if " " not in norm and "-" not in norm:
            continue
        head_n = _structural_head_noun(norm)
        if len(head_n) < 3:
            continue
        by_head[head_n].append(item)

    def _dominant_bucket(rc: dict[str, int]) -> str:
        main_c = rc.get("main", 0) + rc.get("abstract", 0)
        aux_c = rc.get("caption", 0) + rc.get("figure_pdf", 0) + rc.get("appendix", 0) + rc.get("supplement", 0)
        if main_c > 0 and aux_c == 0:
            return "main_only"
        if aux_c > 0 and main_c == 0:
            return "aux_only"
        if aux_c > main_c * 1.5:
            return "aux_dominant"
        if main_c > aux_c * 1.5:
            return "main_dominant"
        return "balanced"

    for head_n, members in sorted(by_head.items()):
        # Collapse exact singular/plural duplicates before checking distinct modifiers
        dedup_members: dict[str, dict[str, Any]] = {}
        for m in members:
            sk = _singularize_phrase(str(m["normalized"]))
            if sk not in dedup_members or m["total_count"] > dedup_members[sk]["total_count"]:
                dedup_members[sk] = m
        uniq_members = list(dedup_members.values())
        if len(uniq_members) < 2:
            continue

        # Check region_split_synonym across members sharing the head noun
        main_side = [
            m for m in uniq_members if _dominant_bucket(m["region_counts"]) in ("main_only", "main_dominant")
        ]
        aux_side = [
            m for m in uniq_members if _dominant_bucket(m["region_counts"]) in ("aux_only", "aux_dominant")
        ]
        if main_side and aux_side:
            split_pair = [main_side[0], aux_side[0]]
            if frozenset((split_pair[0]["normalized"], split_pair[1]["normalized"])) not in ortho_clustered_pairs:
                _add_cluster(
                    "region_split_synonym",
                    split_pair,
                    head_n,
                    (
                        f"Terms sharing head '{head_n}' split across regions: "
                        f"'{split_pair[0]['normalized']}' (main-dominant) vs "
                        f"'{split_pair[1]['normalized']}' (caption/figure_pdf/SM-dominant)."
                    ),
                )

        # Check shared_head_overlap (skip ultra-generic heads unless paired with a common symbol or modifier overlap)
        is_ultra_generic = head_n in _ULTRA_GENERIC_HEADS
        # Evaluate pairs with distinct normalized strings (not already clustered as orthographic_variant)
        overlap_members: list[dict[str, Any]] = []
        for idx_a in range(len(uniq_members)):
            for idx_b in range(idx_a + 1, len(uniq_members)):
                ma, mb = uniq_members[idx_a], uniq_members[idx_b]
                na, nb = str(ma["normalized"]), str(mb["normalized"])
                if frozenset((na, nb)) in ortho_clustered_pairs:
                    continue
                mods_a = set(re.split(r"[\s-]+", na)) - {head_n, head_n + "s"}
                mods_b = set(re.split(r"[\s-]+", nb)) - {head_n, head_n + "s"}
                shared_syms = set(ma["paired_symbols"]) & set(mb["paired_symbols"])
                has_mod_overlap = bool(mods_a & mods_b)
                # For domain-specific heads (e.g. coupling, gap, subspace, invariant, defect, operator),
                # pairing two distinct multi-word terms with the same head noun is high-signal for #3
                if not is_ultra_generic or has_mod_overlap or shared_syms:
                    if ma not in overlap_members:
                        overlap_members.append(ma)
                    if mb not in overlap_members:
                        overlap_members.append(mb)
        if 2 <= len(overlap_members) <= 6:
            names = ", ".join(f"'{m['normalized']}'" for m in overlap_members)
            _add_cluster(
                "shared_head_overlap",
                overlap_members,
                head_n,
                f"Terms sharing head noun '{head_n}' may denote overlapping concepts: {names}.",
            )

    _DUP_PRIORITY = {
        "orthographic_variant": 0,
        "region_split_synonym": 1,
        "shared_head_overlap": 2,
    }
    dup_clues.sort(
        key=lambda c: (
            _DUP_PRIORITY.get(str(c["cluster_kind"]), 9),
            -len(c["terms"]),
            str(c["head_noun"]),
            tuple(c["terms"]),
        )
    )
    total_terminology_duplicate_clues = len(dup_clues)
    terminology_duplicate_clues = dup_clues[:TERMINOLOGY_DUPLICATE_CLUES_CAP]

    # -----------------------------------------------------------------------
    # 4. Build `non_physics_domain_clues` (cap 40) & map back to non-standard glossary
    # -----------------------------------------------------------------------
    raw_domain_clues: list[dict[str, Any]] = []
    domain_by_norm: dict[str, str] = {}  # term_norm -> highest-priority tier
    tier_counts = {"cs_engineering_import": 0, "context_sensitive_cs_adjacent": 0}

    for (_norm_t, matched_stem, tier), drec in domain_records.items():
        tier_counts[tier] += 1
        norm_t = _normalize_physics_phrase(drec["term"])
        prev_tier = domain_by_norm.get(norm_t)
        if prev_tier is None or (prev_tier != "cs_engineering_import" and tier == "cs_engineering_import"):
            domain_by_norm[norm_t] = tier
        if tier == "cs_engineering_import":
            detail = (
                f"Non-physics CS/software/ML stem '{matched_stem}' in '{drec['term']}' "
                f"({drec['count']}x) — verify whether a physics-idiomatic name applies."
            )
        else:
            detail = (
                f"Context-sensitive CS-adjacent stem '{matched_stem}' in '{drec['term']}' "
                f"({drec['count']}x) — verify subfield-native usage (e.g., QEC/QIP vs general theory)."
            )
        raw_domain_clues.append(
            {
                "term": drec["term"],
                "matched_stem": matched_stem,
                "tier": tier,
                "count": drec["count"],
                "regions": drec["regions"],
                "first_location": drec["first_location"],
                "locations": drec["locations"][:6],
                "paired_symbol": drec["paired_symbol"],
                "detail": detail,
            }
        )

    raw_domain_clues.sort(
        key=lambda x: (
            0 if x["tier"] == "cs_engineering_import" else 1,
            -int(x["count"]),
            str(x["term"]).lower(),
        )
    )
    total_non_physics_domain_clues = len(raw_domain_clues)
    non_physics_domain_clues = raw_domain_clues[:NON_PHYSICS_DOMAIN_CLUES_CAP]

    # -----------------------------------------------------------------------
    # 5. Build `non_standard_glossary` (cap 60)
    # -----------------------------------------------------------------------
    exempt_compounds_norm = {_normalize_physics_phrase(c) for c in allowed_compounds}
    exempt_jargon_norm = {_normalize_physics_phrase(j) for j in allowed_jargon}

    def _is_standard_or_exempt(norm: str) -> bool:
        cands = {norm, _singularize_phrase(norm)}
        for c in cands:
            if (
                c in STANDARD_PHYSICS_PHRASES
                or c in STANDARD_HYPHEN_TERMS
                or c in _EXTRA_STANDARD_MATH_HYPHENS
                or c in exempt_compounds_norm
                or c in exempt_jargon_norm
                or c in canonical_terms_norm
                or _STANDARD_COUNT_COMPOUND_RE.match(c)
                or _is_jargon_exempt(c, allowed_jargon | allowed_compounds)
            ):
                return True
        return False

    def _find_domain_tier_for_term(surface: str, norm: str) -> str | None:
        if norm in domain_by_norm:
            return domain_by_norm[norm]
        hits = _match_domain_clues_in_text(
            surface,
            allowed_jargon=allowed_jargon,
            allowed_compounds=allowed_compounds,
        )
        if not hits:
            return None
        if any(t == "cs_engineering_import" for _m, _s, t, _st, _en in hits):
            return "cs_engineering_import"
        return hits[0][2]

    ns_candidates: dict[str, dict[str, Any]] = {}

    for item in raw_inventory:
        norm = str(item["normalized"])
        if _is_standard_or_exempt(norm):
            continue
        regions_present = [r for r in SIX_REGIONS if item["region_counts"].get(r, 0) > 0]
        p_syms = item["paired_symbols"]
        d_tier = _find_domain_tier_for_term(str(item["term"]), norm)
        ns_candidates[norm] = {
            "term": item["term"],
            "normalized": norm,
            "kind": item["kind"],
            "count": int(item["total_count"]),
            "regions": regions_present,
            "first_definition": item["first_location"],
            "paired_symbol": p_syms[0] if p_syms else None,
            "has_domain_clue": d_tier is not None,
            "domain_tier": d_tier,
        }

    for norm_c, crec in compound_records.items():
        if _is_standard_or_exempt(norm_c):
            continue
        if norm_c in ns_candidates:
            if ns_candidates[norm_c]["kind"] == "recurring_phrase":
                ns_candidates[norm_c]["kind"] = "coined_compound"
            continue
        d_tier = _find_domain_tier_for_term(str(crec["term"]), norm_c)
        ns_candidates[norm_c] = {
            "term": crec["term"],
            "normalized": norm_c,
            "kind": "coined_compound",
            "count": int(crec["count"]),
            "regions": list(crec["regions"]),
            "first_definition": crec["first_definition"],
            "paired_symbol": crec["paired_symbols"][0] if crec["paired_symbols"] else None,
            "has_domain_clue": d_tier is not None,
            "domain_tier": d_tier,
        }

    raw_ns_list = sorted(
        ns_candidates.values(),
        key=lambda x: (
            0 if x["has_domain_clue"] else 1,
            _KIND_PRIORITY.get(str(x["kind"]), 9),
            -int(x["count"]),
            str(x["normalized"]),
        ),
    )
    total_non_standard_glossary = len(raw_ns_list)
    non_standard_glossary = raw_ns_list[:NON_STANDARD_GLOSSARY_CAP]

    # -----------------------------------------------------------------------
    # 6. Build `unexplained_specialist_terms` (cap 50, Visibility Lens Only)
    # -----------------------------------------------------------------------
    spec_res = audit_unexplained_specialist_terms(
        lines,
        caption_line_keys=eff_cap_keys,
        rules=rules,
        annotated_lines=annotated,
        mask_cache=mask_cache,
    )
    unexplained_specialist_terms = list(spec_res["unexplained_specialist_terms"])
    total_unexplained_specialist_terms = int(spec_res["total_unexplained_specialist_terms"])

    return {
        "terminology_inventory": terminology_inventory,
        "symbol_role_variants": symbol_role_variants,
        "terminology_duplicate_clues": terminology_duplicate_clues,
        "non_standard_glossary": non_standard_glossary,
        "non_physics_domain_clues": non_physics_domain_clues,
        "unexplained_specialist_terms": unexplained_specialist_terms,
        "counts": {
            "total_terminology_inventory": total_terminology_inventory,
            "total_symbol_role_variants": total_symbol_role_variants,
            "total_terminology_duplicate_clues": total_terminology_duplicate_clues,
            "total_non_standard_glossary": total_non_standard_glossary,
            "total_non_physics_domain_clues": total_non_physics_domain_clues,
            "non_physics_domain_counts": tier_counts,
            "total_unexplained_specialist_terms": total_unexplained_specialist_terms,
        },
    }


# ---------------------------------------------------------------------------
# Specialist Mathematical-Physics First-Use Visibility Locator
# ---------------------------------------------------------------------------

# Tuple of (canonical_name, domain, is_acronym, regex_pattern).
# Curated strictly from generic textbook cross-disciplinary mathematical-physics terminology
# outside standard graduate physics core curricula.
SPECIALIST_TERM_LEXICON: tuple[tuple[str, str, bool, re.Pattern[str]], ...] = (
    # --- Operator algebras & functional analysis ---
    (
        "Radon--Nikodym",
        "operator_algebras",
        False,
        re.compile(
            r"\bRadon(?:--|–|-|\s+)Nikodym(?:\s+(?:derivative|theorem|cocycle|operator))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Kaplansky",
        "operator_algebras",
        False,
        re.compile(
            r"\bKaplansky(?:'s)?(?:\s+density(?:\s+theorem)?|\s+theorem)?\b",
        ),
    ),
    (
        "Cuntz",
        "operator_algebras",
        False,
        re.compile(
            r"\bCuntz(?:(?:--|–|-)Krieger)?(?:\s+(?:algebra|isometr(?:y|ies)|state|representation)s?)?\b",
        ),
    ),
    (
        "Choi",
        "operator_algebras",
        False,
        re.compile(
            r"\bChoi(?:(?:--|–|-)Jamio(?:[lł]|\\l\{\}|\\l\s+)kowski)?(?:'s)?(?:\s+(?:matrix|matrices|state|isomorphism|duality|representation|operator|theorem))?\b",
        ),
    ),
    (
        "Tomita--Takesaki",
        "operator_algebras",
        False,
        re.compile(
            r"\bTomita(?:--|–|-|\s+)Takesaki(?:\s+(?:modular\s+)?(?:theory|theorem|conjugation|operator))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Gelfand--Naimark--Segal",
        "operator_algebras",
        False,
        re.compile(
            r"\bGelfand(?:--|–|-|\s+)Naimark(?:(?:--|–|-|\s+)Segal)?(?:\s+(?:construction|representation|theorem|Hilbert\s+space))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "GNS",
        "operator_algebras",
        True,
        re.compile(r"\bGNS\b"),
    ),
    (
        "ultraweakly continuous",
        "operator_algebras",
        False,
        re.compile(
            r"\bultraweak(?:ly)?(?:\s+(?:continuous|continuity|topology|closed|closure))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ultrastrongly continuous",
        "operator_algebras",
        False,
        re.compile(
            r"\bultrastrong(?:ly)?(?:\s+(?:continuous|continuity|topology|closed|closure))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "weak-star",
        "operator_algebras",
        False,
        re.compile(
            r"\bweak(?:[\s-]+star|-?\*(?![A-Za-z0-9]))"
            r"(?:\s+(?:topology|continuous|continuity|closed|compact|limit|convergence))?(?:\b|(?<=\*))",
            re.IGNORECASE,
        ),
    ),
    (
        "Stinespring",
        "operator_algebras",
        False,
        re.compile(
            r"\bStinespring(?:'s)?(?:\s+(?:dilation|representation|isometry|theorem))?\b",
        ),
    ),
    (
        "Kadison--Schwarz",
        "operator_algebras",
        False,
        re.compile(
            r"\bKadison(?:--|–|-|\s+)Schwarz(?:\s+inequality)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Petz recovery",
        "operator_algebras",
        False,
        re.compile(
            r"\bPetz(?:'s)?\s+(?:recovery|transpose)(?:\s+(?:map|channel))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Arveson extension",
        "operator_algebras",
        False,
        re.compile(
            r"\bArveson(?:'s)?\s+extension(?:\s+theorem)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bicommutant",
        "operator_algebras",
        False,
        re.compile(r"\bbicommutant(?:\s+theorem)?\b", re.IGNORECASE),
    ),
    (
        "predual",
        "operator_algebras",
        False,
        re.compile(r"\bpreduals?\b", re.IGNORECASE),
    ),
    (
        "hyperfinite",
        "operator_algebras",
        False,
        re.compile(r"\bhyperfinite(?:\s+(?:factor|von\s+Neumann\s+algebra|subfactor))?\b", re.IGNORECASE),
    ),
    (
        "Banach--Alaoglu",
        "operator_algebras",
        False,
        re.compile(r"\bBanach(?:--|–|-|\s+)Alaoglu(?:\s+theorem)?\b", re.IGNORECASE),
    ),
    (
        "Hahn--Banach",
        "operator_algebras",
        False,
        re.compile(r"\bHahn(?:--|–|-|\s+)Banach(?:\s+theorem)?\b", re.IGNORECASE),
    ),
    (
        "Krein--Milman",
        "operator_algebras",
        False,
        re.compile(r"\bKrein(?:--|–|-|\s+)Milman(?:\s+theorem)?\b", re.IGNORECASE),
    ),
    (
        "Riesz--Markov",
        "operator_algebras",
        False,
        re.compile(r"\bRiesz(?:--|–|-|\s+)Markov(?:(?:--|–|-|\s+)Kakutani)?(?:\s+theorem)?\b", re.IGNORECASE),
    ),
    (
        "Stone--Weierstrass",
        "operator_algebras",
        False,
        re.compile(r"\bStone(?:--|–|-|\s+)Weierstrass(?:\s+theorem)?\b", re.IGNORECASE),
    ),
    (
        "Connes cocycle",
        "operator_algebras",
        False,
        re.compile(r"\bConnes(?:'s)?\s+(?:cocycle|embedding)(?:\s+(?:derivative|problem|theorem))?\b", re.IGNORECASE),
    ),
    (
        "Haagerup",
        "operator_algebras",
        False,
        re.compile(r"\bHaagerup(?:'s)?(?:\s+(?:standard\s+form|approximation\s+property|theorem))?\b"),
    ),
    (
        "Jones index",
        "operator_algebras",
        False,
        re.compile(r"\bJones\s+index\b", re.IGNORECASE),
    ),
    # --- Commutative algebra, linear algebra & number theory ---
    (
        "Casoratian",
        "algebra_number_theory",
        False,
        re.compile(r"\bCasoratians?\b", re.IGNORECASE),
    ),
    (
        "Gram matrix",
        "algebra_number_theory",
        False,
        re.compile(r"\bGram(?:ian|\s+(?:matrix|matrices|determinant))\b", re.IGNORECASE),
    ),
    (
        "Smith normal form",
        "algebra_number_theory",
        False,
        re.compile(r"\bSmith\s+normal\s+form\b", re.IGNORECASE),
    ),
    (
        "Hermite normal form",
        "algebra_number_theory",
        False,
        re.compile(r"\bHermite\s+normal\s+form\b", re.IGNORECASE),
    ),
    (
        "Noetherian",
        "algebra_number_theory",
        False,
        re.compile(r"\bNoetherian(?:\s+(?:ring|module|algebra|space)s?)?\b", re.IGNORECASE),
    ),
    (
        "Artinian",
        "algebra_number_theory",
        False,
        re.compile(r"\bArtinian(?:\s+(?:ring|module|algebra)s?)?\b", re.IGNORECASE),
    ),
    (
        "principal ideal domain",
        "algebra_number_theory",
        False,
        re.compile(r"\bprincipal\s+ideal\s+domains?\b", re.IGNORECASE),
    ),
    (
        "PID",
        "algebra_number_theory",
        True,
        re.compile(r"\bPID\b"),
    ),
    (
        "unique factorization domain",
        "algebra_number_theory",
        False,
        re.compile(r"\bunique\s+factorization\s+domains?\b", re.IGNORECASE),
    ),
    (
        "UFD",
        "algebra_number_theory",
        True,
        re.compile(r"\bUFD\b"),
    ),
    (
        "Euclidean domain",
        "algebra_number_theory",
        False,
        re.compile(r"\bEuclidean\s+domains?\b", re.IGNORECASE),
    ),
    (
        "Dedekind domain",
        "algebra_number_theory",
        False,
        re.compile(r"\bDedekind\s+domains?\b", re.IGNORECASE),
    ),
    (
        "Groebner basis",
        "algebra_number_theory",
        False,
        re.compile(r"\bGr(?:oe|o|ö|\\\"o|\\\"\{o\})bner\s+bas(?:is|es)\b", re.IGNORECASE),
    ),
    (
        "cyclotomic",
        "algebra_number_theory",
        False,
        re.compile(r"\bcyclotomic(?:\s+(?:polynomial|field|integer|extension)s?)?\b", re.IGNORECASE),
    ),
    (
        "Bezout identity",
        "algebra_number_theory",
        False,
        re.compile(
            r"\bB(?:e|é|\\'e|\\'\{e\})zout(?:'s)?(?:\s+(?:identity|theorem|lemma|domain))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Krull dimension",
        "algebra_number_theory",
        False,
        re.compile(r"\bKrull\s+dimension\b", re.IGNORECASE),
    ),
    (
        "Nullstellensatz",
        "algebra_number_theory",
        False,
        re.compile(r"\b(?:Hilbert(?:'s)?\s+)?Nullstellensatz\b", re.IGNORECASE),
    ),
    (
        "syzygy",
        "algebra_number_theory",
        False,
        re.compile(r"\bsyzyg(?:y|ies)\b", re.IGNORECASE),
    ),
    (
        "Wedderburn",
        "algebra_number_theory",
        False,
        re.compile(r"\b(?:Artin(?:--|–|-)?)?Wedderburn(?:\s+(?:theorem|decomposition))?\b", re.IGNORECASE),
    ),
    (
        "Moore--Penrose",
        "algebra_number_theory",
        False,
        re.compile(r"\bMoore(?:--|–|-|\s+)Penrose(?:\s+(?:pseudoinverse|inverse))?\b", re.IGNORECASE),
    ),
    (
        "Sylvester matrix",
        "algebra_number_theory",
        False,
        re.compile(r"\bSylvester(?:'s)?\s+(?:matrix|equation|criterion|law)\b", re.IGNORECASE),
    ),
    # --- Topology, algebraic topology & category theory ---
    (
        "Hausdorff",
        "topology_category",
        False,
        re.compile(r"\bHausdorff(?:\s+(?:space|topology|dimension|metric|distance)s?)?\b"),
    ),
    (
        "Tychonoff",
        "topology_category",
        False,
        re.compile(r"\bTychonoff(?:'s)?(?:\s+theorem)?\b"),
    ),
    (
        "Baire category",
        "topology_category",
        False,
        re.compile(r"\bBaire(?:'s)?\s+category(?:\s+theorem)?\b", re.IGNORECASE),
    ),
    (
        "Kunneth formula",
        "topology_category",
        False,
        re.compile(r"\bK(?:u|ü|\\\"u|\\\"\{u\})nneth(?:\s+(?:formula|theorem))?\b", re.IGNORECASE),
    ),
    (
        "Mayer--Vietoris",
        "topology_category",
        False,
        re.compile(r"\bMayer(?:--|–|-|\s+)Vietoris(?:\s+(?:sequence|theorem))?\b", re.IGNORECASE),
    ),
    (
        "Atiyah--Hirzebruch",
        "topology_category",
        False,
        re.compile(r"\bAtiyah(?:--|–|-|\s+)Hirzebruch(?:\s+spectral\s+sequence)?\b", re.IGNORECASE),
    ),
    (
        "Hochschild--Serre",
        "topology_category",
        False,
        re.compile(
            r"\b(?:Lyndon(?:--|–|-|\s+))?Hochschild(?:--|–|-|\s+)Serre(?:\s+spectral\s+sequence)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "spectral sequence",
        "topology_category",
        False,
        re.compile(r"\bspectral\s+sequences?\b", re.IGNORECASE),
    ),
    (
        "Pontryagin dual",
        "topology_category",
        False,
        re.compile(r"\bPontryagin\s+dual(?:ity|s)?\b", re.IGNORECASE),
    ),
    (
        "universal coefficient theorem",
        "topology_category",
        False,
        re.compile(r"\buniversal\s+coefficient\s+theorem\b", re.IGNORECASE),
    ),
    (
        "Drinfeld center",
        "topology_category",
        False,
        re.compile(r"\bDrinfeld\s+center\b", re.IGNORECASE),
    ),
    (
        "Morita equivalence",
        "topology_category",
        False,
        re.compile(r"\bMorita\s+equivalen(?:ce|t)\b", re.IGNORECASE),
    ),
    (
        "Frobenius--Schur indicator",
        "topology_category",
        False,
        re.compile(r"\bFrobenius(?:--|–|-|\s+)Schur(?:\s+indicators?)?\b", re.IGNORECASE),
    ),
    (
        "Yoneda lemma",
        "topology_category",
        False,
        re.compile(r"\bYoneda(?:'s)?(?:\s+(?:lemma|embedding))?\b"),
    ),
    (
        "Grothendieck",
        "topology_category",
        False,
        re.compile(r"\bGrothendieck(?:\s+(?:group|ring|topology|construction))?\b"),
    ),
    (
        "sheaf",
        "topology_category",
        False,
        re.compile(r"\b(?:pre)?shea(?:f|ves)\b", re.IGNORECASE),
    ),
    (
        "CW complex",
        "topology_category",
        False,
        re.compile(r"\bCW[\s-]+complex(?:es)?\b"),
    ),
    (
        "Eilenberg--MacLane",
        "topology_category",
        False,
        re.compile(r"\bEilenberg(?:--|–|-|\s+)MacLane(?:\s+spaces?)?\b", re.IGNORECASE),
    ),
    (
        "Steenrod",
        "topology_category",
        False,
        re.compile(r"\bSteenrod(?:\s+(?:squares?|operations?|algebra))?\b"),
    ),
    (
        "Stiefel--Whitney",
        "topology_category",
        False,
        re.compile(r"\bStiefel(?:--|–|-|\s+)Whitney(?:\s+class(?:es)?)?\b", re.IGNORECASE),
    ),
    (
        "Postnikov",
        "topology_category",
        False,
        re.compile(r"\bPostnikov(?:\s+(?:tower|invariant|class)s?)?\b"),
    ),
    (
        "Picard group",
        "topology_category",
        False,
        re.compile(r"\bPicard\s+group\b", re.IGNORECASE),
    ),
    (
        "Witt group",
        "topology_category",
        False,
        re.compile(r"\bWitt\s+(?:group|equivalence|class)\b", re.IGNORECASE),
    ),
    # --- Analysis, probability & geometry ---
    (
        "Sobolev",
        "analysis_probability",
        False,
        re.compile(r"\bSobolev(?:\s+(?:space|norm|inequality|embedding)s?)?\b"),
    ),
    (
        "Frechet",
        "analysis_probability",
        False,
        re.compile(r"\bFr(?:e|é|\\'e|\\'\{e\})chet(?:\s+(?:space|derivative|algebra)s?)?\b"),
    ),
    (
        "Lipschitz",
        "analysis_probability",
        False,
        re.compile(r"\bLipschitz(?:\s+(?:continuous|continuity|constant|bound)s?)?\b"),
    ),
    (
        "Holder inequality",
        "analysis_probability",
        False,
        re.compile(r"\bH(?:o|ö|\\\"o|\\\"\{o\})lder(?:'s)?\s+(?:continuous|continuity|inequality|exponent)\b"),
    ),
    (
        "Borel--Cantelli",
        "analysis_probability",
        False,
        re.compile(r"\bBorel(?:--|–|-|\s+)Cantelli(?:\s+lemma)?\b", re.IGNORECASE),
    ),
    (
        "martingale",
        "analysis_probability",
        False,
        re.compile(r"\bmartingales?\b", re.IGNORECASE),
    ),
    (
        "Wasserstein",
        "analysis_probability",
        False,
        re.compile(r"\bWasserstein(?:\s+(?:distance|metric))?\b"),
    ),
    (
        "Pinsker inequality",
        "analysis_probability",
        False,
        re.compile(r"\bPinsker(?:'s)?\s+inequality\b", re.IGNORECASE),
    ),
    (
        "Fannes--Audenaert",
        "analysis_probability",
        False,
        re.compile(r"\bFannes(?:--|–|-|\s+)Audenaert(?:\s+inequality)?\b", re.IGNORECASE),
    ),
    (
        "Alicki--Fannes",
        "analysis_probability",
        False,
        re.compile(r"\bAlicki(?:--|–|-|\s+)Fannes(?:(?:--|–|-|\s+)Winter)?(?:\s+inequality)?\b", re.IGNORECASE),
    ),
    (
        "Caratheodory",
        "analysis_probability",
        False,
        re.compile(r"\bCarath(?:e|é|\\'e|\\'\{e\})odory(?:'s)?(?:\s+theorem)?\b"),
    ),
    (
        "Kahler",
        "analysis_probability",
        False,
        re.compile(r"\bK(?:a|ä|\\\"a|\\\"\{a\})hler(?:\s+(?:manifold|metric|form|potential)s?)?\b"),
    ),
    (
        "paracompact",
        "analysis_probability",
        False,
        re.compile(r"\bparacompact(?:ness)?\b", re.IGNORECASE),
    ),
    (
        "metrizable",
        "analysis_probability",
        False,
        re.compile(r"\bmetrizable\b", re.IGNORECASE),
    ),
    (
        "Schwartz space",
        "analysis_probability",
        False,
        re.compile(r"\bSchwartz\s+(?:space|functions?|class)\b", re.IGNORECASE),
    ),
    (
        "tempered distribution",
        "analysis_probability",
        False,
        re.compile(r"\btempered\s+distributions?\b", re.IGNORECASE),
    ),
    # --- Algebraic QFT / mathematical physics niche formalisms ---
    (
        "Wightman",
        "math_physics_niche",
        False,
        re.compile(r"\bWightman(?:\s+(?:axioms?|functions?|distributions?))?\b"),
    ),
    (
        "Osterwalder--Schrader",
        "math_physics_niche",
        False,
        re.compile(r"\bOsterwalder(?:--|–|-|\s+)Schrader(?:\s+(?:axioms?|positivity|reconstruction|theorem))?\b", re.IGNORECASE),
    ),
    (
        "Haag--Kastler",
        "math_physics_niche",
        False,
        re.compile(r"\bHaag(?:--|–|-|\s+)Kastler(?:\s+(?:axioms?|net|framework))?\b", re.IGNORECASE),
    ),
    (
        "Reeh--Schlieder",
        "math_physics_niche",
        False,
        re.compile(r"\bReeh(?:--|–|-|\s+)Schlieder(?:\s+theorem)?\b", re.IGNORECASE),
    ),
    (
        "Bisognano--Wichmann",
        "math_physics_niche",
        False,
        re.compile(r"\bBisognano(?:--|–|-|\s+)Wichmann(?:\s+theorem)?\b", re.IGNORECASE),
    ),
    (
        "Araki--Woods",
        "math_physics_niche",
        False,
        re.compile(r"\bAraki(?:--|–|-|\s+)Woods(?:\s+(?:factor|representation|classification))?\b", re.IGNORECASE),
    ),
    (
        "Doplicher--Haag--Roberts",
        "math_physics_niche",
        False,
        re.compile(r"\bDoplicher(?:--|–|-|\s+)Haag(?:--|–|-|\s+)Roberts(?:\s+(?:analysis|theory|sectors?))?\b", re.IGNORECASE),
    ),
)

_SPEC_DEF_ENV_BEGIN_RE = re.compile(
    r"\\begin\{(?:definition|notation|convention)\*?\}",
    re.IGNORECASE,
)
_SPEC_DEF_ENV_END_RE = re.compile(
    r"\\end\{(?:definition|notation|convention)\*?\}",
    re.IGNORECASE,
)
_SPEC_AUTHOR_CITE_AFTER_RE = re.compile(
    r"^(?:\s+et\s+al\.|\s+and\s+[A-Z][a-z]+|\s*(?:~|\s)*<CITE_[1-9]\d*>|"
    r"\s*\((?:19|20)\d{2}[a-z]?(?:,\s*(?:19|20)\d{2}[a-z]?)*\)|"
    r"\s+in\s+(?:Refs?\.?[\s~]*)?<CITE_[1-9]\d*>|"
    r"\s+(?:proved|showed|introduced|established|proposed|constructed|demonstrated|formulated|observed|studied)\b)"
)
_SPEC_AUTHOR_CITE_BEFORE_RE = re.compile(
    r"(?:\b(?:by|due\s+to|of|following)\s+$|"
    r"(?:^|[\s,(;])(?:[A-Z]\.(?:-[A-Z]\.)?|[A-Z]\.\s*[A-Z]\.)\s*$)",
    re.IGNORECASE,
)
_SPEC_AUTHOR_INITIAL_BEFORE_RE = re.compile(
    r"(?:^|[\s,(;])(?:[A-Z]\.(?:-[A-Z]\.)?|[A-Z]\.\s*[A-Z]\.)\s*$"
)
_SPEC_CITE_REF_PAREN_RE = re.compile(
    r"^(?:[\s,;:.~/-]|<(?:CITE|REF)_[1-9]\d*>|"
    r"\b(?:see|cf|e\.g|also|and|or|in|of|from|Eqs?|Figs?|Refs?|Secs?|Apps?|Tabs?|"
    r"Tables?|Section|Sections|Appendix|Appendices|Figure|Figures|Equation|Equations|"
    r"Reference|References|SM|Supplemental|Material)\b\.?)+$",
    re.IGNORECASE,
)
_SPEC_DEFER_PAREN_PREFIX_RE = re.compile(
    r"^(?:see|cf\.?|compare|for\s+(?:details|more\s+details|a\s+review|review|proof|background)|"
    r"(?:discussed|defined|introduced|reviewed|proved|shown|derived|summarized)\s+(?:in|below|above|later)|"
    r"in\s+(?:the\s+)?(?:Sec\.?|Section|App\.?|Appendix|Ref\.?|Refs\.?|SM\b|Supplemental))\b",
    re.IGNORECASE,
)
_SPEC_AFTER_DEF_CUE_RE = re.compile(
    r"^(?:[\s,;:~]*(?:<MATH_[1-9]\d*>)?[\s,;:~]*)"
    r"(?:"
    r"(?:i\.e\.(?![A-Za-z])|(?:namely|that\s+is(?:\s+to\s+say)?|in\s+other\s+words|meaning\s+(?:that\s+)?)\b|equivalently\s*,)"
    r"|(?:is|are)?\s*defined\s+(?:as|by|to\s+be)\b"
    r"|(?:we\s+mean|stands\s+for|refers?\s+to|denotes?)\b"
    r"|which\s+(?:is|are)\s+(?:a|an|the)\s+[A-Za-z]"
    r"|whose\s+(?:entries|elements|matrix\s+elements|generators|rows|columns|ideals|points|center)\s+(?:are|is|satisf(?:y|ies)|have|has)\b"
    r"|(?:(?:is|are)\s+)?generated\s+by\s+(?:isometries|operators|elements|a\s+single)\b"
    r"|(?:is|are)\s+(?:a|an|the)\s+(?:(?:von\s+Neumann|commutative|integral|topological|unitary|discrete|continuous|"
    r"algebraic|canonical|unique|generalized|linear|nonlinear|quantum|classical|dual|exact|bounded)\s+)*"
    r"(?:analogue|analog|determinant|ratio|density|matrix|ring|algebra|space|operator|map|channel|state|"
    r"sequence|invariant|group|category|measure|functional|representation|construction|duality|isomorphism|"
    r"theorem|property|condition|criterion|distance|metric|norm|bound|inequality)\b"
    r"|(?:measures?|quantif(?:y|ies)|characterizes?|relates?|encodes?|generalizes?)\s+(?:the|a|an)\s+[A-Za-z]"
    r")",
    re.IGNORECASE,
)
_SPEC_BEFORE_DEF_CUE_RE = re.compile(
    r"(?:\b(?:we\s+define|defined\s+as|called|termed|known\s+as|referred\s+to\s+as)\s+(?:the\s+|a\s+|an\s+)?$|"
    r"\bby\s+(?:the\s+|a\s+|an\s+)?$)",
    re.IGNORECASE,
)
_SPEC_NEXT_SENT_STRICT_ANAPHOR_RE = re.compile(
    r"^\s*(?:Namely|That\s+is(?:\s+to\s+say)?|In\s+other\s+words|"
    r"(?:It|This|These)\s+(?:is\s+defined|are\s+defined|denotes?|refers?\s+to|consists?\s+of|means))\b",
    re.IGNORECASE,
)
_SPEC_NEXT_SENT_SOFT_OPENER_RE = re.compile(
    r"^\s*(?:Here|Specifically|Recall\s+that|Formally|Precisely)\b",
    re.IGNORECASE,
)
_SPEC_NEXT_SENT_CUE_RE = re.compile(
    r"(?:\bi\.e\.(?![A-Za-z])|\b(?:namely|that\s+is(?:\s+to\s+say)?|defined\s+(?:as|by|to\s+be)|we\s+mean|"
    r"stands\s+for|refers?\s+to|denotes?|means\s+that|is\s+(?:called|termed)|"
    r"whose\s+(?:entries|elements|matrix\s+elements|generators|ideals|points|center)|generated\s+by)\b)",
    re.IGNORECASE,
)
_SPEC_STAR_MATH_RE = re.compile(r"^\$\s*(?:\^?\{?\s*(?:\*|\\ast)\s*\}?)\s*\$$")
_INITIAL_DOT_SENTINEL = "\x01"
_SPEC_INIT_PAIR_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z])\.(?=\s*-\s*[A-Z]\.|\s+[A-Z]\.)")
_SPEC_INIT_AFTER_SENTINEL_RE = re.compile(r"(?<=\x01\s)([A-Z])\.(?=\s+[A-Z][a-z])")
_SPEC_INIT_CTX_RE = re.compile(
    r"((?:\b(?:by|from|following|of|and|with|see)|[,;(]|-)\s*[A-Z])\.(?=\s+[A-Z][a-z])",
    re.IGNORECASE,
)


def _split_sentences_for_specialist_scan(masked_text: str) -> list[str]:
    """Split masked prose into sentences without fracturing author initials like `M.-D. Choi` or `S. Choi`."""
    protected = _SPEC_INIT_PAIR_RE.sub(lambda m: f"{m.group(1)}{_INITIAL_DOT_SENTINEL}", masked_text)
    protected = _SPEC_INIT_AFTER_SENTINEL_RE.sub(
        lambda m: f"{m.group(1)}{_INITIAL_DOT_SENTINEL}", protected
    )
    protected = _SPEC_INIT_CTX_RE.sub(lambda m: f"{m.group(1)}{_INITIAL_DOT_SENTINEL}", protected)
    return [s.replace(_INITIAL_DOT_SENTINEL, ".") for s in split_prose_sentences_for_lint(protected)]
_SPEC_DEF_OP_RE = re.compile(r":=|\\coloneqq|\\equiv|\\triangleq")
_SPEC_TRIVIAL_RHS_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d+)?|[A-Za-z]|\\infty|\\pi|\\mathrm\{[A-Za-z]\})$"
)
_SPEC_EXPLAIN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as",
        "and", "or", "if", "is", "are", "be", "see", "cf", "ref", "eq", "fig", "sec", "app",
        "sm", "here", "where", "when", "ph", "eg", "ie", "etc",
    }
)


def _normalize_specialist_key(text: str) -> str:
    s = text.strip()
    s = re.sub(r"\\l\{\}|\\l\s+|ł", "l", s)
    s = re.sub(r"\\\"\{?o\}?|ö", "o", s)
    s = re.sub(r"\\\"\{?u\}?|ü", "u", s)
    s = re.sub(r"\\\"\{?a\}?|ä", "a", s)
    s = re.sub(r"\\'\{?e\}?|é", "e", s)
    s = re.sub(r"(?:--|–|-|\s)+", " ", s.lower())
    return s.strip()


def _is_specialist_whitelisted(
    canonical: str,
    surface: str,
    is_acronym: bool,
    rules: ProjectRules | None,
) -> bool:
    if rules is None:
        return False
    if is_acronym:
        known_acr = {a.strip().upper() for a in rules.known_acronyms if a and a.strip()}
        if canonical.upper() in known_acr or surface.upper() in known_acr:
            return True

    exempt_raw = set(rules.allowed_jargon) | set(rules.allowed_compounds) | set(rules.known_acronyms)
    if not exempt_raw:
        return False
    if _is_jargon_exempt(surface, exempt_raw) or _is_jargon_exempt(canonical, exempt_raw):
        return True

    exempt_norm = {_normalize_specialist_key(x) for x in exempt_raw if x and x.strip()}
    if _normalize_specialist_key(canonical) in exempt_norm or _normalize_specialist_key(surface) in exempt_norm:
        return True
    return False


def _math_span_is_defining_equation(raw_math: str, *, is_display: bool) -> bool:
    """Return True if a math span looks like a genuine defining equation (not `$N = 4$`)."""
    inner = raw_math.strip()
    if inner.startswith(("$$", r"\[", r"\(")) and len(inner) >= 4:
        inner = inner[2:-2]
    elif inner.startswith("$") and inner.endswith("$") and len(inner) >= 2:
        inner = inner[1:-1]
    else:
        inner = re.sub(r"^\\begin\{[^}]+\}|\\end\{[^}]+\}$", "", inner)
    inner = re.sub(r"\\label\{[^}]*\}", " ", inner).strip()
    if not inner:
        return False
    if _SPEC_DEF_OP_RE.search(inner):
        return True
    if "=" not in inner:
        return False
    lhs, rhs = inner.split("=", 1)
    lhs_c = re.sub(r"\s+", "", lhs)
    rhs_c = re.sub(r"\s+", "", rhs).rstrip(".,;")
    if not lhs_c or not rhs_c:
        return False
    if _SPEC_TRIVIAL_RHS_RE.fullmatch(rhs_c):
        return False
    if is_display:
        return True
    return len(rhs_c) >= 4 or any(ch in rhs_c for ch in ("\\", "_", "^", "(", "[", "{", "+", "-", "*", "/"))


def _paren_explains_term(inner_masked: str, mapping: dict[str, str], *, is_acronym: bool) -> bool:
    """Return True if an inline `(...)` immediately after a specialist term explains it."""
    stripped = inner_masked.strip()
    if (
        not stripped
        or _SPEC_CITE_REF_PAREN_RE.fullmatch(stripped)
        or _SPEC_DEFER_PAREN_PREFIX_RE.match(stripped)
    ):
        return False
    for pm in PLACEHOLDER_RE.finditer(stripped):
        tok = pm.group(0)
        if tok.startswith(("<MATH_", "<DMATH_")) and tok in mapping:
            if _math_span_is_defining_equation(mapping[tok], is_display=False):
                return True
    prose = PLACEHOLDER_RE.sub(" ", stripped)
    prose = re.sub(r"\\(?:emph|textbf|textit|textrm|textsl|textsc|text)\{([^{}]*)\}", r"\1", prose)
    prose = re.sub(r"\\[A-Za-z@]+\*?", " ", prose)
    words = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", prose)]
    content_words = [w for w in words if w not in _SPEC_EXPLAIN_STOPWORDS]
    return len(content_words) >= 2


def _prepare_sent_for_specialist_scan(sent_masked: str, mapping: dict[str, str]) -> str:
    """Unwrap lightweight formatting macros and tiny star-only math (`$*$` / `$^*$`) for regex matching."""
    out = re.sub(
        r"\\(?:emph|textbf|textit|textrm|textsl|textsc|text)\{([^{}]*)\}",
        r"\1",
        sent_masked,
    )
    if "<MATH_" in out:
        def _repl_star(m: re.Match[str]) -> str:
            tok = m.group(0)
            raw = mapping.get(tok, "")
            if raw and _SPEC_STAR_MATH_RE.fullmatch(raw.strip()):
                return "*"
            return tok

        out = PLACEHOLDER_RE.sub(_repl_star, out)
    return out


def _dmath_explains_term_in_sent(
    *,
    is_before_term: bool,
    between_text: str,
) -> bool:
    """Return True only when an adjacent display equation is syntactically tied to THIS term."""
    clean_between = re.sub(r"\s+", " ", between_text).strip()
    if is_before_term:
        if len(clean_between) <= 65 and not re.search(r"[.;!?]", clean_between):
            if re.search(
                r"\b(?:where|which\s+defines?|defines?|denotes?|is\s+(?:called|termed|known\s+as|the|a|an))\b",
                clean_between,
                re.IGNORECASE,
            ):
                return True
        return False

    if re.search(r"[.;!?]", clean_between):
        return False
    short_tail = re.sub(r"<MATH_[1-9]\d*>", "", clean_between).strip(" ,:~")
    if len(short_tail) <= 22 and not re.search(
        r"\b(?:to\s+(?:compute|obtain|find|bound|show|prove|analyze|evaluate)|we\s+[a-z]+)\b",
        short_tail,
        re.IGNORECASE,
    ):
        if not short_tail or re.fullmatch(
            r"(?:as|via|by|with|of|for|is|are|reads|obeying|satisfying|(?:is|are)\s+(?:given|defined)\s+(?:by|as)|"
            r"given\s+by|defined\s+(?:as|by)|taking\s+the\s+form|takes\s+the\s+form)",
            short_tail,
            re.IGNORECASE,
        ):
            return True
    if len(short_tail) <= 55 and re.match(
        r"^(?:(?:is|are)\s+(?:defined|given)|reads|takes\s+the\s+form|satisf(?:y|ies)|obeys?)\b",
        short_tail,
        re.IGNORECASE,
    ):
        return True
    return False


def _has_local_specialist_explanation(
    sent_masked: str,
    match_start: int,
    match_end: int,
    *,
    is_acronym: bool,
    mapping: dict[str, str],
    term_pattern: re.Pattern[str] | None = None,
    canonical: str = "",
    other_specialist_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
    sent_specialist_count: int = 1,
    next_sent_masked: str | None = None,
    prev_dmath_defining: bool = False,
    next_dmath_defining: bool = False,
) -> bool:
    """Check whether a specialist term occurrence has an inline gloss or adjacent defining eq (~1 sentence)."""
    if prev_dmath_defining and _dmath_explains_term_in_sent(
        is_before_term=True,
        between_text=sent_masked[:match_start],
    ):
        return True
    if next_dmath_defining and _dmath_explains_term_in_sent(
        is_before_term=False,
        between_text=sent_masked[match_end:],
    ):
        return True

    before_slice = sent_masked[max(0, match_start - 40) : match_start]
    after_short = sent_masked[match_end : min(len(sent_masked), match_end + 28)]
    after_long = sent_masked[match_end : min(len(sent_masked), match_end + 180)]
    after_long_post_acr = re.sub(
        r"^\s*\([A-Z][A-Za-z0-9-]{1,7}\)"
        r"(?:\s+(?:construction|representation|theorem|lemma|algebra|domain|ring|"
        r"matrix|matrices|state|map|space|condition|property|form|isomorphism|duality))?",
        "",
        after_long,
        count=1,
    )
    if sent_masked[:match_start].rstrip().endswith("(") and after_long_post_acr.lstrip().startswith(")"):
        after_long_post_acr = re.sub(
            r"^\s*\)"
            r"(?:\s+(?:construction|representation|theorem|lemma|algebra|domain|ring|"
            r"matrix|matrices|state|map|space|condition|property|form|isomorphism|duality))?",
            "",
            after_long_post_acr,
            count=1,
        )

    # 1. Acronym preceded by multi-word expansion: `principal ideal domain (PID)`
    if is_acronym:
        before_full = sent_masked[:match_start]
        if before_full.rstrip().endswith("("):
            pre_text = before_full.rstrip()[:-1].rstrip()
            pre_words = re.findall(r"[A-Za-z][A-Za-z'-]*", pre_text[-90:])
            if len(pre_words) >= 2:
                return True

    # 2. Inline explanatory parenthetical right after the term (before comma/sentence punctuation)
    p_rel = after_short.find("(")
    if p_rel != -1 and not re.search(r"[,.;!?]", after_short[:p_rel]):
        abs_p = match_end + p_rel
        p_end = _scan_balanced(sent_masked, abs_p, "(", ")")
        if p_end is not None:
            inner = sent_masked[abs_p + 1 : p_end - 1]
            if _paren_explains_term(inner, mapping, is_acronym=is_acronym):
                return True

    # 3. Inline appositive comma/em-dash clause immediately after term
    m_app_explicit = re.match(
        r"^(?:\s*,\s*(?:i\.e\.(?![A-Za-z])|(?:namely|that\s+is(?:\s+to\s+say)?|meaning|which\s+(?:is|are))\b)[,\s]*|"
        r"\s*(?:---|--|—)\s*)"
        r"([^.;!?\n—]{6,160}?)(?=(?:,|;|---|--|—|\.(?!\d)|$))",
        after_long_post_acr,
        re.IGNORECASE,
    )
    if m_app_explicit:
        app_body = m_app_explicit.group(1)
        if not _SPEC_CITE_REF_PAREN_RE.fullmatch(app_body.strip()):
            app_words = [
                w.lower()
                for w in re.findall(r"[A-Za-z]{2,}", PLACEHOLDER_RE.sub(" ", app_body))
                if w.lower() not in _SPEC_EXPLAIN_STOPWORDS
            ]
            if len(app_words) >= 2:
                return True

    m_app_bare = re.match(
        r"^\s*,\s*(?:a|an|the)\s+([^,.;!?\n—]{12,160}?)(?=(?:,|;|---|--|—|\.(?!\d)|$))",
        after_long_post_acr,
        re.IGNORECASE,
    )
    if m_app_bare:
        app_body = m_app_bare.group(1)
        tail_after = after_long_post_acr[m_app_bare.end() :]
        is_coord_list = bool(re.match(r"^\s*,\s*(?:and|or)\s+", tail_after, re.IGNORECASE))
        if not is_coord_list and not _SPEC_CITE_REF_PAREN_RE.fullmatch(app_body.strip()):
            raw_app_toks = re.findall(r"[A-Za-z]{2,}", PLACEHOLDER_RE.sub(" ", app_body))
            has_def_rel = bool(
                re.search(
                    r"\b(?:of|with|where|that|which|whose|defined|generated|consisting|satisfying|relating)\b",
                    app_body,
                    re.IGNORECASE,
                )
            )
            if len(raw_app_toks) >= 4 and has_def_rel:
                return True

    # 4. Localized definition / reformulation cues attached to THIS term occurrence
    if _SPEC_AFTER_DEF_CUE_RE.match(after_long_post_acr):
        return True
    if _SPEC_BEFORE_DEF_CUE_RE.search(before_slice):
        if re.search(r"\bby\s+(?:the\s+|a\s+|an\s+)?$", before_slice, re.IGNORECASE):
            if re.match(r"^[^.;!?\n]{0,40}\bwe\s+mean\b", after_long, re.IGNORECASE):
                return True
        else:
            return True

    # 5. Defining math equation syntactically linked to THIS term in the same sentence
    for pm in PLACEHOLDER_RE.finditer(sent_masked):
        tok = pm.group(0)
        if tok not in mapping:
            continue
        if tok.startswith("<DMATH_"):
            if _math_span_is_defining_equation(mapping[tok], is_display=True):
                if pm.start() >= match_end and _dmath_explains_term_in_sent(
                    is_before_term=False,
                    between_text=sent_masked[match_end : pm.start()],
                ):
                    return True
                if pm.end() <= match_start and _dmath_explains_term_in_sent(
                    is_before_term=True,
                    between_text=sent_masked[pm.end() : match_start],
                ):
                    return True
        elif tok.startswith("<MATH_"):
            if not _math_span_is_defining_equation(mapping[tok], is_display=False):
                continue
            if pm.start() >= match_end:
                dist = pm.start() - match_end
                if dist <= 35:
                    between = sent_masked[match_end : pm.start()].strip()
                    if not re.search(r"[,.;!?]", between) and (
                        not between
                        or re.fullmatch(
                            r"(?::|is|are|(?:is|are)\s+(?:defined\s+(?:as|by)|given\s+by)|"
                            r"defined\s+(?:as|by)|given\s+by|with\s+(?:entries|elements|matrix\s+elements)|"
                            r"reads|obeying|satisfying|where)",
                            between,
                            re.IGNORECASE,
                        )
                    ):
                        return True
            elif pm.end() <= match_start:
                dist = match_start - pm.end()
                if dist <= 35:
                    between = sent_masked[pm.end() : match_start].strip()
                    if not re.search(r"[,.;!?]", between) and re.search(
                        r"^(?:is|are|defines?|denotes?|gives?|called|termed)\b",
                        between,
                        re.IGNORECASE,
                    ):
                        return True

    # 6. Immediately following sentence (~1 sentence window)
    if next_sent_masked:
        nxt_scan = _prepare_sent_for_specialist_scan(next_sent_masked, mapping)
        # 6a. Next sentence explicitly repeats THIS specialist term and locally defines/explains it
        if term_pattern is not None:
            for m_next in term_pattern.finditer(nxt_scan):
                if _has_local_specialist_explanation(
                    nxt_scan,
                    m_next.start(),
                    m_next.end(),
                    is_acronym=is_acronym,
                    mapping=mapping,
                    term_pattern=None,
                    canonical=canonical,
                    next_sent_masked=None,
                    prev_dmath_defining=False,
                    next_dmath_defining=False,
                ):
                    return True

        # 6b. Anaphoric next sentence (`Namely, ...`, `That is, ...`, `It is defined as ...`,
        # or `Specifically, i.e., ...`) — ONLY when sentence 1 did not introduce multiple competing
        # specialist terms and sentence 2 does not explicitly target a different specialist term.
        targets_other_term = bool(
            other_specialist_patterns
            and any(
                other_canon != canonical and other_pat.search(nxt_scan)
                for other_canon, other_pat in other_specialist_patterns
            )
        )
        if not targets_other_term and sent_specialist_count <= 1:
            has_next_def_eq = any(
                tok in mapping
                and _math_span_is_defining_equation(mapping[tok], is_display=tok.startswith("<DMATH_"))
                for tok in (m.group(0) for m in PLACEHOLDER_RE.finditer(next_sent_masked))
                if tok.startswith(("<MATH_", "<DMATH_"))
            )
            has_next_def_cue = bool(_SPEC_NEXT_SENT_CUE_RE.search(nxt_scan))
            if _SPEC_NEXT_SENT_STRICT_ANAPHOR_RE.search(nxt_scan) and (
                has_next_def_cue
                or has_next_def_eq
                or len(
                    [
                        w
                        for w in re.findall(r"[A-Za-z]{3,}", PLACEHOLDER_RE.sub(" ", nxt_scan))
                        if w.lower() not in _SPEC_EXPLAIN_STOPWORDS
                    ]
                )
                >= 4
            ):
                return True
            if _SPEC_NEXT_SENT_SOFT_OPENER_RE.search(nxt_scan) and (has_next_def_cue or has_next_def_eq):
                return True

    return False


def audit_unexplained_specialist_terms(
    lines: list[SourceLineLike],
    *,
    caption_line_keys: set[tuple[str, int]] | None = None,
    rules: ProjectRules | None = None,
    annotated_lines: list[tuple[SourceLineLike, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
    max_entries: int = UNEXPLAINED_SPECIALIST_TERMS_CAP,
) -> dict[str, Any]:
    """Visibility-lens locator surfacing first uses of specialist mathematical-physics terms lacking nearby explanations.

    Zero soft pass/fail verdicts and zero build downgrades; respects `.asr-rules.yaml`
    whitelists (`known_acronyms`, `allowed_jargon`, `allowed_compounds`).
    """
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    eff_cap_keys = (
        caption_line_keys if caption_line_keys is not None else _extract_caption_line_keys_local(lines)
    )

    blocks: list[dict[str, Any]] = []
    cur_prose: dict[str, Any] | None = None
    cur_dmath: dict[str, Any] | None = None
    in_def_env = False
    def_env_file = ""

    def _flush_prose() -> None:
        nonlocal cur_prose
        if cur_prose is not None and cur_prose["lines"]:
            blocks.append(cur_prose)
        cur_prose = None

    def _flush_dmath() -> None:
        nonlocal cur_dmath
        if cur_dmath is not None and cur_dmath["texts"]:
            blocks.append(cur_dmath)
        cur_dmath = None

    for ln, in_dm in annotated:
        if ln.file != def_env_file:
            in_def_env = False
            def_env_file = ln.file
        if ln.region == "preamble":
            _flush_prose()
            _flush_dmath()
            continue
        if ln.region not in ("abstract", "main", "appendix", "supplement"):
            continue

        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text)).strip()
        if _SPEC_DEF_ENV_BEGIN_RE.search(cleaned):
            in_def_env = True

        if in_dm:
            _flush_prose()
            if cur_dmath is None or cur_dmath["file"] != ln.file:
                _flush_dmath()
                cur_dmath = {"kind": "dmath", "file": ln.file, "texts": []}
            if cleaned:
                cur_dmath["texts"].append(cleaned)
            if _SPEC_DEF_ENV_END_RE.search(cleaned):
                in_def_env = False
            continue

        _flush_dmath()
        if not cleaned:
            continue
        if re.fullmatch(
            r"\\(?:letterhead|section|subsection|subsubsection|paragraph)\*?\{[^{}]*\}(?:\{[^{}]*\})?",
            cleaned,
        ) or re.fullmatch(r"\\(?:begin|end)\{[^}]+\}(?:\[[^\]]*\])?", cleaned):
            if _SPEC_DEF_ENV_END_RE.search(cleaned):
                in_def_env = False
            continue

        eff_reg = "caption" if (ln.file, ln.line_no) in eff_cap_keys else ln.region
        loc = f"{ln.file}:{ln.line_no}"
        if (
            cur_prose is None
            or cur_prose["file"] != ln.file
            or cur_prose["paragraph_id"] != ln.paragraph_id
            or cur_prose["region"] != eff_reg
        ):
            _flush_prose()
            cur_prose = {
                "kind": "prose",
                "file": ln.file,
                "paragraph_id": ln.paragraph_id,
                "region": eff_reg,
                "lines": [],
            }
        cur_prose["lines"].append((cleaned, loc, in_def_env))

        if _SPEC_DEF_ENV_END_RE.search(cleaned):
            in_def_env = False

    _flush_prose()
    _flush_dmath()

    dmath_is_defining: dict[int, bool] = {}
    for idx_b, blk in enumerate(blocks):
        if blk["kind"] == "dmath":
            combined_dm = "\n".join(blk["texts"])
            dmath_is_defining[idx_b] = _math_span_is_defining_equation(combined_dm, is_display=True)

    records: dict[str, dict[str, Any]] = {}

    for idx_b, blk in enumerate(blocks):
        if blk["kind"] != "prose":
            continue
        items = blk["lines"]
        joined = "\n".join(t for t, _loc, _def in items)
        mres = _cached_mask_text(joined, mask_numbers=False, cache=mask_cache)
        sents = _split_sentences_for_specialist_scan(mres.masked)
        if not sents:
            continue

        prev_dm_def = (
            idx_b > 0
            and blocks[idx_b - 1]["kind"] == "dmath"
            and blocks[idx_b - 1]["file"] == blk["file"]
            and dmath_is_defining.get(idx_b - 1, False)
        )
        next_dm_def = (
            idx_b + 1 < len(blocks)
            and blocks[idx_b + 1]["kind"] == "dmath"
            and blocks[idx_b + 1]["file"] == blk["file"]
            and dmath_is_defining.get(idx_b + 1, False)
        )

        line_offsets: list[int] = []
        off = 0
        for txt, _loc, _in_def in items:
            line_offsets.append(off)
            off += len(txt) + 1

        cursor = 0
        for s_idx, sm in enumerate(sents):
            unm_sent = _unmask_placeholders(sm, mres.mapping)
            probe_toks = [t for t in re.split(r"\s+", unm_sent.strip()) if t][:3]
            pos = -1
            if len(probe_toks) >= 2:
                phrase = " ".join(probe_toks[:2])
                found_p = joined.find(phrase, cursor)
                if found_p != -1:
                    pos = found_p
            if pos == -1:
                for pt in probe_toks:
                    found_i = joined.find(pt, cursor)
                    if found_i != -1:
                        pos = found_i
                        break
            if pos == -1:
                pos = cursor
            else:
                cursor = pos + max(1, min(len(unm_sent) // 2, 24))
            li = max(0, bisect_right(line_offsets, pos) - 1)
            _line_txt, s_loc, s_in_def = items[li]

            sent_prev_dm_def = s_idx == 0 and prev_dm_def
            sent_next_dm_def = s_idx == len(sents) - 1 and next_dm_def
            nxt_sm = sents[s_idx + 1] if s_idx + 1 < len(sents) else None

            sent_scan = _prepare_sent_for_specialist_scan(sm, mres.mapping)

            sent_hits: list[tuple[str, str, bool, re.Pattern[str], re.Match[str], str]] = []
            for canonical, domain, is_acronym, pat in SPECIALIST_TERM_LEXICON:
                for m in pat.finditer(sent_scan):
                    surface = m.group(0).strip()
                    if not surface:
                        continue
                    if (
                        not is_acronym
                        and " " not in surface
                        and "-" not in surface
                        and "–" not in surface
                        and surface[0].isupper()
                        and not surface.lower().endswith(("ian", "ians"))
                    ):
                        after_m = sent_scan[m.end() : m.end() + 45]
                        before_m = sent_scan[max(0, m.start() - 25) : m.start()]
                        if _SPEC_AUTHOR_CITE_AFTER_RE.match(after_m):
                            continue
                        if _SPEC_AUTHOR_INITIAL_BEFORE_RE.search(before_m):
                            continue
                        raw_pos = joined.find(surface, pos)
                        if raw_pos != -1 and _SPEC_AUTHOR_INITIAL_BEFORE_RE.search(
                            joined[max(0, raw_pos - 25) : raw_pos]
                        ):
                            continue
                        if _SPEC_AUTHOR_CITE_BEFORE_RE.search(before_m) and re.match(
                            r"^\s*(?:,|;|\.|in\s+(?:Refs?\.?[\s~]*)?<CITE_|<CITE_|$)", after_m
                        ):
                            continue

                    if _is_specialist_whitelisted(canonical, surface, is_acronym, rules):
                        continue
                    sent_hits.append((canonical, domain, is_acronym, pat, m, surface))

            distinct_sent_terms = [(c, p) for c, _d, _a, p, _m, _s in sent_hits]
            distinct_sent_canon_count = len({c for c, _p in distinct_sent_terms})

            for canonical, domain, is_acronym, pat, m, surface in sent_hits:
                m_loc = s_loc
                m_in_def = s_in_def
                surf_pos = joined.find(surface, pos)
                if surf_pos != -1 and surf_pos < pos + len(unm_sent) + 80:
                    m_li = max(0, bisect_right(line_offsets, surf_pos) - 1)
                    _, m_loc, m_in_def = items[m_li]

                explained_here = m_in_def or _has_local_specialist_explanation(
                    sent_scan,
                    m.start(),
                    m.end(),
                    is_acronym=is_acronym,
                    mapping=mres.mapping,
                    term_pattern=pat,
                    canonical=canonical,
                    other_specialist_patterns=distinct_sent_terms,
                    sent_specialist_count=distinct_sent_canon_count,
                    next_sent_masked=nxt_sm,
                    prev_dmath_defining=sent_prev_dm_def,
                    next_dmath_defining=sent_next_dm_def,
                )

                sent_key = (idx_b, s_idx)
                rec = records.get(canonical)
                if rec is None:
                    rec = {
                        "term": surface,
                        "canonical": canonical,
                        "domain": domain,
                        "first_location": m_loc,
                        "_first_sent_key": sent_key,
                        "region": blk["region"],
                        "total_count": 0,
                        "regions": [],
                        "_reg_set": set(),
                        "locations": [],
                        "_loc_set": set(),
                        "first_explained": explained_here,
                        "explained_later_at": None,
                        "excerpt": _collapse_ws(unm_sent, limit=180),
                    }
                    records[canonical] = rec
                else:
                    if not rec["first_explained"] and explained_here:
                        if rec["_first_sent_key"] == sent_key:
                            rec["first_explained"] = True
                        elif rec["explained_later_at"] is None:
                            rec["explained_later_at"] = m_loc

                rec["total_count"] += 1
                if blk["region"] not in rec["_reg_set"]:
                    rec["_reg_set"].add(blk["region"])
                    rec["regions"].append(blk["region"])
                if m_loc not in rec["_loc_set"] and len(rec["locations"]) < 6:
                    rec["_loc_set"].add(m_loc)
                    rec["locations"].append(m_loc)

    _REGION_RANK = {
        "abstract": 0,
        "main": 1,
        "caption": 2,
        "appendix": 3,
        "supplement": 4,
    }
    unexplained: list[dict[str, Any]] = []
    for rec in records.values():
        if rec["first_explained"]:
            continue
        later_note = (
            f" (later explanation cue at {rec['explained_later_at']})"
            if rec["explained_later_at"]
            else ""
        )
        unexplained.append(
            {
                "term": rec["term"],
                "canonical": rec["canonical"],
                "domain": rec["domain"],
                "first_location": rec["first_location"],
                "region": rec["region"],
                "total_count": rec["total_count"],
                "regions": rec["regions"],
                "locations": rec["locations"],
                "explained_later_at": rec["explained_later_at"],
                "excerpt": rec["excerpt"],
                "detail": (
                    f"Specialist term '{rec['term']}' ({rec['domain']}) first appears at "
                    f"{rec['first_location']} ({rec['region']}) without a nearby inline explanation "
                    f"or defining equation{later_note}."
                ),
            }
        )

    unexplained.sort(
        key=lambda item: (
            _REGION_RANK.get(str(item["region"]), 9),
            -int(item["total_count"]),
            str(item["first_location"]),
            str(item["canonical"]).lower(),
        )
    )
    total_unexplained = len(unexplained)
    return {
        "rule_id": "UNEXPLAINED_SPECIALIST_TERMS",
        "unexplained_specialist_terms": unexplained[:max_entries],
        "total_unexplained_specialist_terms": total_unexplained,
    }
