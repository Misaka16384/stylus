"""Visibility-lens skim view and sequential reader-path locators (Stylus v5.3.0 / v5.6.0).

Design contract (Visibility Lens Only — Zero Soft Pass/Fail Verdicts):
- Emits `skim_view` (`SKIM_VIEW`) and `reader_path_clues` (`READER_PATH_CLUES`) across 6 factual
  locators: `main_symbol_decay_clues`, `symbol_heavy_stretches`, `tone_and_question_clues`,
  `narrative_and_lexical_clues` (including `ambiguous_spatial_backref` and
  `concessive_hedge_cluster`), `subscript_proliferation_clues`, and `main_theorem_arrival`.
- Never emits soft pass/fail verdicts, never blocks builds, and never modifies reranker scores.
- Acyclic dependency graph: imports only stdlib + `asr.manuscript_audits`, `asr.masker`,
  `asr.mentor_lint`, `asr.rules` (NEVER `asr.scanner` or `asr.build_check`).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from typing import Any

from asr.manuscript_audits import (
    FigureFindingLike,
    SectionNodeLike,
    SourceLineLike,
    _LocalSectionNode,
    _cached_mask_text,
    _collapse_ws,
    _extract_braced_arg,
    _iter_lines_with_math_state,
    _iter_main_paragraph_blocks,
    _iter_subscripts,
    _normalize_subscript_content,
    _strip_draft_annotations,
    _strip_tex_comment,
    _unmask_placeholders,
)
from asr.masker import PLACEHOLDER_RE, _scan_balanced
from asr.mentor_lint import split_prose_sentences_for_lint
from asr.rules import (
    DEFAULT_MAIN_SYMBOL_DECAY_SECTIONS,
    DEFAULT_MAIN_SYMBOL_DECAY_WORDS,
    DEFAULT_SM_SYMBOL_DECAY_WORDS,
    TRACKED_GREEK_MACROS,
    ProjectRules,
    SymbolDecayRules,
    ToneRules,
    _symbol_base_stem,
    extract_local_symbol_tokens,
    extract_prose_symbol_stems,
)

SKIM_VIEW_CAP = 120
MAIN_SYMBOL_DECAY_CAP = 40
SYMBOL_HEAVY_STRETCHES_CAP = 30
TONE_AND_QUESTION_CAP = 40
NARRATIVE_AND_LEXICAL_CAP = 60
AMBIGUOUS_SPATIAL_BACKREF_CAP = 20
CONCESSIVE_HEDGE_CLUSTER_CAP = 15
SUBSCRIPT_PROLIFERATION_CAP = 40

# ---------------------------------------------------------------------------
# Regexes & Constants
# ---------------------------------------------------------------------------

_SECTION_HEAD_RE = re.compile(r"\\(section|subsection|subsubsection|paragraph|letterhead)\*?\s*\{")
_RUNIN_EMPH_HEAD_RE = re.compile(r"^\s*\\(?:emph|textit)\{([^{}]{2,80}?)\}[.:]?\s*(?:---|--|—)")
_FIG_ENV_RE = re.compile(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", re.DOTALL)
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_INTRO_TITLE_RE = re.compile(r"\bintro(?:duction)?\b", re.IGNORECASE)
_THEOREM_START_RE = re.compile(
    r"\\begin\{(?:theorem|proposition|lemma|corollary|claim|mainresult|result)\*?\}",
    re.IGNORECASE,
)
_THEOREM_HEADING_RE = re.compile(
    r"\b(?:main\s+result|theorem|main\s+theorem|classification)\b",
    re.IGNORECASE,
)
_EARLY_EXAMPLE_RE = re.compile(
    r"\\begin\{example\*?\}|"
    r"\b(?:for\s+example|as\s+a\s+concrete\s+(?:example|instance|case|illustration)|"
    r"consider\s+(?:the\s+)?(?:simplest|concrete|toy|minimal)\s+(?:case|example|model|instance)|"
    r"worked\s+example|concrete\s+(?:example|instance)|to\s+build\s+intuition)\b",
    re.IGNORECASE,
)

_NUMBER_RING_MACROS: frozenset[str] = frozenset({"\\Z", "\\Ftwo", "\\Fp", "\\Fq", "\\ZN"})
_BACKREF_OR_REANCHOR_RE = re.compile(
    r"\\(?:eqref|extref)\s*\{|"
    r"\\(?:ref|cref|Cref|autoref)\s*\{(?!\s*fig:)|"
    r"\b(?:Secs?\.?|Sections?|Eqs?\.?|Equations?|Defs?\.?|Definitions?|"
    r"Thms?\.?|Theorems?|Lemmas?|Props?\.?|Propositions?|Cors?\.?|Corollar(?:y|ies)|"
    r"Apps?\.?|Appendices?)[\s~]+(?:\(?S?\d|[A-Z]\b|\\)|"
    r"\b(?:recall(?:ed|ing)?|remember|reintroduce[sd]?|denote[sd]?|define[sd]?|"
    r"stands\s+for|we\s+(?:define|introduce|denote|recall))\b|"
    r":=|\\equiv|\\coloneqq",
    re.IGNORECASE,
)

_FIG_REF_RE = re.compile(
    r"\\(?:ref|cref|Cref|autoref)\{fig:[^}]*\}|\bFigs?\.|\bFigures?\b",
    re.IGNORECASE,
)
_PHYSICAL_ARG_CUE_RE = re.compile(
    r"\b(?:physically|intuitively|in\s+plain\s+terms|in\s+other\s+words|geometrically|"
    r"pictorially|schematically|intuition|physical\s+picture|physical\s+meaning|"
    r"physical\s+argument|analog(?:y|ous)|for\s+example|for\s+instance|"
    r"corresponds?\s+(?:physically\s+)?to|represents?\s+the|interprete?d\s+as)\b",
    re.IGNORECASE,
)

_URL_OR_CMD_STRIP_RE = re.compile(
    r"\\(?:url|href|path|texttt|cite|ref|eqref|extref|cref|Cref|autoref|label)\*?\{[^{}]*\}(?:\{[^{}]*\})?|"
    r"https?://\S+|\\[A-Za-z@]+\*?"
)

# Narrative & lexical clue patterns
_FLAT_PIVOT_RE = re.compile(
    r"\bTo\s+(?:answer|address)\s+this(?:\s+question)?\s*,\s*we\s+"
    r"(?:show|prove|demonstrate|establish|find)\b",
    re.IGNORECASE,
)

_FINITE_VERBS_AFTER_THIS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "has", "have", "had", "can", "could", "may",
        "might", "must", "will", "would", "shall", "should", "does", "do", "did",
        "shows", "showed", "proves", "proved", "demonstrates", "demonstrated",
        "establishes", "established", "implies", "implied", "indicates", "indicated",
        "suggests", "suggested", "reveals", "revealed", "yields", "yielded",
        "gives", "gave", "leads", "led", "means", "meant", "requires", "required",
        "allows", "allowed", "enables", "enabled", "ensures", "ensured",
        "prevents", "prevented", "forces", "forced", "makes", "made",
        "leaves", "left", "keeps", "kept", "remains", "remained", "follows",
        "arises", "occurs", "holds", "breaks", "preserves", "generalizes",
        "extends", "reduces", "simplifies", "completes", "concludes", "confirms",
        "clarifies", "explains", "motivates", "reflects", "highlights",
    }
)
_DANGLING_THIS_RE = re.compile(r"^This\s+([a-z]+)\b")

_VAGUE_ABSTRACT_NOUN_RE = re.compile(r"\b(structures?|patterns?|architectures?)\b", re.IGNORECASE)
_STANDARD_ABSTRACT_COLLOCATIONS_BEFORE: frozenset[str] = frozenset(
    {
        "band", "crystal", "lattice", "electronic", "fine", "hyperfine",
        "multiplet", "causal", "level", "shell", "subband", "magnetic", "spin",
        "domain", "vortex", "phase", "interference", "diffraction", "moire",
        "moiré", "nodal", "speckle", "standing-wave", "crystal-field",
        "energy-level", "entanglement", "excitation", "spectrum",
    }
)
_ABSTRACT_EXPLICIT_DEF_RE = re.compile(
    r"\b(?:we\s+define|is\s+defined\s+as|defined\s+(?:as|by)|called|termed|denoted)\b|\\emph\{",
    re.IGNORECASE,
)

_PROPAGATE_RE = re.compile(r"\bpropagat(?:e|es|ed|ing)\b", re.IGNORECASE)
_PROPAGATE_PHYSICS_CTX_RE = re.compile(
    r"\b(?:wave|waves|light[\s-]?cone|propagator|green'?s?\s+function|dynamical|"
    r"dynamics|excitation|excitations|quasiparticle|quasiparticles|magnon|phonon|"
    r"photon|spinon|soliton|front|pulse|signal|velocity|speed|lieb[\s-]?robinson|"
    r"time[\s-]?evolution|ballistic|diffusive|causal)\b",
    re.IGNORECASE,
)
_SET_ASIDE_RE = re.compile(r"\bsett?(?:ing)?\s+aside\b", re.IGNORECASE)

_SYMMETRY_TYPES_RE = re.compile(
    r"\b(time[\s-]reversal|inversion|reflection|spatial\s+reflection|parity|"
    r"translation(?:al)?|rotation(?:al)?|particle[\s-]hole|chiral|sublattice|"
    r"gauge|global|subsystem|modulated|higher[\s-]form|dipole|multipole|"
    r"permutation|exchange|spin[\s-]rotation|spin[\s-]flip|ising|"
    r"u\(1\)|z_?2|z_?n|su\(2\)|so\(3\)|c_?[2346]|pt|cp|cpt)"
    r"(?:\s+(?:and|or|,)\s+(?:time[\s-]reversal|inversion|reflection|parity|translation(?:al)?|rotation(?:al)?|particle[\s-]hole|chiral|gauge|global|subsystem|u\(1\)|z_?2|su\(2\)))*"
    r"\s+(?:symmetr(?:y|ies)|invariance)\b|"
    r"(<MATH_[1-9]\d*>)[-\s]+symmetr(?:y|ic)\b",
    re.IGNORECASE,
)
_SYMMETRY_MOD_ITEM_RE = re.compile(
    r"\b(time[\s-]reversal|inversion|reflection|spatial\s+reflection|parity|"
    r"translation(?:al)?|rotation(?:al)?|particle[\s-]hole|chiral|sublattice|"
    r"gauge|global|subsystem|modulated|higher[\s-]form|dipole|multipole|"
    r"permutation|exchange|spin[\s-]rotation|spin[\s-]flip|ising|"
    r"u\(1\)|z_?2|z_?n|su\(2\)|so\(3\)|c_?[2346]|pt|cp|cpt)\b",
    re.IGNORECASE,
)
_BARE_SYMMETRIC_RE = re.compile(r"\bsymmetric\b", re.IGNORECASE)
_SYMMETRIC_DISAMBIG_BEFORE_RE = re.compile(
    r"(?:time[\s-]reversal|inversion|reflection|parity|translation(?:al)?|"
    r"rotation(?:al)?|particle[\s-]hole|chiral|sublattice|gauge|global|"
    r"subsystem|modulated|spin[\s-]rotation|spin[\s-]flip|ising|"
    r"u\(1\)|z_?2|z_?n|su\(2\)|so\(3\)|c_?[2346]|pt|cp|cpt|<MATH_[1-9]\d*>)[-\s]+$",
    re.IGNORECASE,
)
_SYMMETRIC_DISAMBIG_AFTER_RE = re.compile(
    r"^\s*(?:under|with\s+respect\s+to|bilinear|matrix|matrices|tensor|tensors|form|forms|polynomial)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# v5.6.0 Narrative Visibility Clues: ambiguous_spatial_backref & concessive_hedge_cluster
# ---------------------------------------------------------------------------

_SPATIAL_DISCOURSE_NOUNS = (
    r"results?|equations?|formulas?|formulae|expressions?|relations?|identit(?:y|ies)|"
    r"inequalit(?:y|ies)|bounds?|estimates?|derivations?|arguments?|discussions?|"
    r"analyses|analysis|constructions?|definitions?|descriptions?|summaries|summary|"
    r"figures?|plots?|panels?|tables?|diagrams?|schematics?|theorems?|lemmas?|"
    r"propositions?|corollar(?:y|ies)|claims?|remarks?|examples?|procedures?|methods?|"
    r"steps?|calculations?|computations?|proofs?|conditions?|assumptions?|criteria|"
    r"criterion|rules?|properties|observations?|findings?|comparisons?|data|"
    r"measurements?|predictions?|conclusions?|statements?|models?|setups?|mechanisms?|"
    r"mappings?|transformations?|correspondences?"
)
_SPATIAL_DISCOURSE_PARTICIPLES = (
    r"shown|discussed|derived|defined|described|summarized|outlined|noted|stated|"
    r"mentioned|proved|proven|established|demonstrated|obtained|presented|illustrated|"
    r"tabulated|listed|detailed|explained|introduced|constructed|computed|calculated|"
    r"given|reported|analyzed|analysed|reviewed|argued|indicated|sketched|formulated|"
    r"verified|confirmed|checked"
)
_SPATIAL_ACTIVE_VERBS = (
    r"show|discuss|derive|define|describe|summarize|outline|note|state|prove|"
    r"establish|demonstrate|present|illustrate|list|detail|explain|introduce|"
    r"construct|compute|calculate|report|analyze|analyse|review|argue|sketch|"
    r"formulate|verify|confirm|check|revisit|return\s+to|"
    r"showed|discussed|derived|defined|described|summarized|outlined|noted|stated|"
    r"proved|established|demonstrated|explained|argued|verified|confirmed"
)

_SPATIAL_BACKREF_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hyphen",
        re.compile(
            r"\b(?:above|below)-(?:mentioned|discussed|defined|derived|described|"
            r"shown|stated|noted|listed|outlined|summarized|cited|presented|obtained|"
            r"given|constructed|established|proved|proven)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prenom",
        re.compile(
            rf"\b(?:the|these|those|our)\s+(?:above|below)\s+(?:{_SPATIAL_DISCOURSE_NOUNS})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "postnom",
        re.compile(
            rf"\b(?:the|these|those|our|this)\s+(?:[A-Za-z-]+\s+){{0,2}}?"
            rf"(?:{_SPATIAL_DISCOURSE_NOUNS})\s+(?:immediately\s+|just\s+|right\s+)?(above|below)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "active",
        re.compile(
            rf"\b(?:as\s+)?we\s+(?:{_SPATIAL_ACTIVE_VERBS})\s+"
            r"(?:immediately\s+|just\s+|right\s+)?(above|below)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "participle",
        re.compile(
            rf"\b(?:as\s+(?:seen|{_SPATIAL_DISCOURSE_PARTICIPLES})|"
            rf"(?:{_SPATIAL_DISCOURSE_PARTICIPLES}))\s+"
            r"(?:immediately\s+|just\s+|right\s+)?(above|below)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "see",
        re.compile(
            r"\b(?:see|cf\.?)\s+(?:immediately\s+|just\s+|right\s+)?(above|below)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "from_init",
        re.compile(
            r"(?:^|(?<=[;:.!?]\s)|(?<=[;:.!?]))\s*From\s+(above|below)\b"
            r"(?=\s*[,;:]|\s+(?:we|it|one|this|these|the\s+(?:same|resulting|preceding|following))\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "from_infer",
        re.compile(
            r"\b(?:follows?|following|evident|clear|obvious|apparent|"
            r"deduc(?:ed|ing)|infer(?:red|ring)|conclud(?:ed|ing)|"
            r"substitut(?:ed|ing)|insert(?:ed|ing))\s+"
            r"(?:directly\s+|immediately\s+)?from\s+(above|below)\b",
            re.IGNORECASE,
        ),
    ),
)

_SPATIAL_BOUND_OR_DIR_BEFORE_RE = re.compile(
    r"\b(?:bound(?:ed|s|ing|edness)?|limit(?:ed|ing)?|dominat(?:ed|es|ing)|"
    r"majoriz(?:ed|es|ing)|minoriz(?:ed|es|ing)|approach(?:es|ed|ing)?|"
    r"tend(?:s|ed|ing)?|converg(?:es|ed|ing)?|diverge(?:s|d|ing)?|"
    r"cutoff|cut\s+off|illuminat(?:ed|es|ing)|view(?:ed|s|ing)|incident|"
    r"imping(?:e|es|ed|ing)|cool(?:ed|s|ing)|heat(?:ed|s|ing)|"
    r"press(?:ed|es|ing)|push(?:ed|es|ing)|pull(?:ed|s|ing))\b",
    re.IGNORECASE,
)
_SPATIAL_BOUND_BY_OR_BOTH_AFTER_RE = re.compile(
    r"^\s*(?:by\b|(?:and|or)\s+(?:from\s+)?(?:above|below)\b)",
    re.IGNORECASE,
)
_SPATIAL_MATH_OR_NUM_AFTER_RE = re.compile(r"^\s*(?:<MATH_|<DMATH_|<NUM_|\d)")
_SPATIAL_PREP_OBJ_AFTER_RE = re.compile(
    r"^\s*(?:"
    r"the|a|an|these|those|its|their|our|my|your|any|some|each|every|all|no|"
    r"(?:this|that)\s+(?:gap|threshold|critical|fermi|cutoff|energy|energies|temperature|"
    r"value|values|limit|limits|bound|bounds|level|levels|point|points|scale|scales|"
    r"regime|density|filling|doping|frequency|mass|momentum|field|barrier|ceiling|floor|"
    r"surface|plane|line|curve|axis|dimension|order|number|rate|pressure|voltage|current|"
    r"flux|noise|baseline|background|band|edge|well|horizon|plate|substrate|peak|minimum|"
    r"maximum|mean|average|median|onset|crossover|saturation|percolation)|"
    r"zero|one|two|three|four|half|unity|full|both|certain|such|"
    r"critical|fermi|room|ambient|curie|neel|néel|debye|planck|schwinger|electroweak|"
    r"chiral|dirac|weyl|landau|unruh|hawking|bkt|kosterlitz|quantum|classical|thermal|"
    r"chemical|magnetic|electric|optical|superconducting|normal|metallic|insulating|"
    r"bulk|surface|edge|ground|excited|vacuum|continuum|upper|lower|bare|renormalized|"
    r"effective|finite|infinite|small|large|high|low|nonzero|non-zero|positive|negative|"
    r"integer|real|threshold|gap|cutoff|band|filling|doping|density|energy|energies|"
    r"temperature|temperatures|pressure|frequency|frequencies|mass|masses|momentum|"
    r"momenta|field|fields|flux|voltage|current|coupling|scale|scales|dimension|"
    r"dimensions|limit|limits|bound|bounds|barrier|well|ceiling|floor|horizon|plane|"
    r"axis|line|curve|plate|substrate|noise|baseline|background|saturation|percolation|"
    r"jamming|localization|melting|freezing|boiling|crossover|onset|peak|minimum|"
    r"maximum|mean|average|median|level|levels|point|points|regime|regimes|window|"
    r"range|value|values|order"
    r")\b",
    re.IGNORECASE,
)
_SPATIAL_ACTIVE_THRESHOLD_AFTER_RE = re.compile(
    r"^\s*(?:the\s+)?(?:gap|threshold|critical|fermi|cutoff|energy|energies|"
    r"temperature|temperatures|half[\s-]filling|mobility|ceiling|floor|barrier|"
    r"saturation|percolation|band\s+edge|ground\s+state)\b",
    re.IGNORECASE,
)
_SPATIAL_CLAUSE_DELIM_RE = re.compile(r"[,;:!?]|---|--|—")
_SPATIAL_EXPLICIT_REF_ANCHOR_RE = re.compile(
    r"<REF_[1-9]\d*>|"
    r"\\(?:ref|eqref|extref|Extref|cref|Cref|autoref)\s*\{|"
    r"\b(?:Eqs?\.?|Equations?|Figs?\.?|Figures?|Secs?\.?|Sections?|"
    r"Tables?|Tabs?\.?|Theorems?|Thms?\.?|Lemmas?|Propositions?|Props?\.?|"
    r"Corollar(?:y|ies)|Cors?\.?|App(?:endix|endices|\.)?)"
    r"[\s~]*(?:\(?S?\d|[IVX]+\b|[A-Z](?:\.\d+)?\b|<REF_)|"
    r"\bAppendix\b|\bAppendices\b"
)

_CONCESSIVE_MARKER_RE = re.compile(
    r"\b(however|although|though|yet|nevertheless|nonetheless|albeit|whereas)\b",
    re.IGNORECASE,
)
_HOWEVER_DEGREE_AFTER_RE = re.compile(
    r"^\s*(?:small|large|weak|strong|slow|fast|close|far|long|short|high|low|"
    r"many|much|tiny|brief|slight|subtle|general|complex|simple|rapid|gradual|"
    r"narrow|wide|thin|thick|deep|shallow|steep|flat|rare|frequent|distant|near|"
    r"hard|soft|sharp|smooth|rough|fine|coarse|dense|sparse|clean|dirty)\b",
    re.IGNORECASE,
)
_YET_BEFORE_NONCONCESSIVE_RE = re.compile(
    r"(?:\b(?:as|never|nor)\s+|\bnot\s+(?:[A-Za-z'-]+\s+){0,3})$",
    re.IGNORECASE,
)
_YET_AFTER_NONCONCESSIVE_RE = re.compile(
    r"^\s*(?:to|another|more|again|further)\b",
    re.IGNORECASE,
)
_CAUSAL_MARKER_RE = re.compile(r"\b(because|since)\b", re.IGNORECASE)
_SINCE_TEMPORAL_BEFORE_RE = re.compile(r"\b(?:ever|long)\s+$", re.IGNORECASE)
_SINCE_TEMPORAL_AFTER_RE = re.compile(
    r"^\s*(?:"
    r"(?:the\s+)?(?:1[89]\d\d|20\d\d)s?\b|"
    r"(?:then|yesterday|earlier|previously|initially|originally|recently|ancient|"
    r"early|late|mid-\d|time\b|t\s*=)|"
    r"(?:the\s+|its\s+|their\s+|our\s+)?(?:discovery|advent|introduction|proposal|"
    r"prediction|observation|realization|invention|seminal|pioneering|original|"
    r"initial|early|first|last|previous|prior|preceding|inception|onset|beginning|"
    r"start|birth|formulation|publication|work\s+of|papers?\s+of|experiments?|"
    r"measurements?)\b"
    r")",
    re.IGNORECASE,
)
_SINCE_MATH_TIME_AFTER_RE = re.compile(r"^\s*(<MATH_[1-9]\d*>)(?=\s*[,;.])")
_TIME_ORIGIN_MATH_RE = re.compile(r"^\$?\s*(?:t|t_0|\\tau|\\tau_0)\s*(?:=|\$|$)")
_INLINE_WRAPPER_UNWRAP_RE = re.compile(
    r"\\(?:emph|textbf|textit|textrm|textsl|textsc|textnormal|textup|textsf)\{([^{}]*)\}"
)

# Routine subscripts exempt from subscript_proliferation_clues
_ROUTINE_SUBSCRIPTS: frozenset[str] = frozenset(
    {"i", "j", "k", "l", "m", "n", "0", "1", "2"}
)
_OPERATOR_BASES_IGNORE: frozenset[str] = frozenset(
    {
        r"\sum", r"\prod", r"\int", r"\oint", r"\lim", r"\max", r"\min",
        r"\sup", r"\inf", r"\log", r"\exp", r"\det", r"\dim", r"\ker",
        r"\bigcup", r"\bigcap", r"\bigoplus", r"\bigotimes", r"\mathbb",
        r"\mathcal", r"\mathfrak", r"\mathrm", r"\text", r"\textrm",
        r"\mathbf", r"\boldsymbol", r"\bm", r"\mathsf", r"\mathtt",
    }
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _extract_fig_captions_local(
    lines: list[SourceLineLike],
) -> tuple[list[dict[str, Any]], set[tuple[str, int]]]:
    """Parse figure environments and caption line keys when caller does not pass `fig_blocks`."""
    by_file: dict[str, list[SourceLineLike]] = defaultdict(list)
    for ln in lines:
        if ln.region != "preamble":
            by_file[ln.file].append(ln)

    fig_blocks: list[dict[str, Any]] = []
    cap_keys: set[tuple[str, int]] = set()

    for fname, flines in by_file.items():
        joined = "\n".join(ln.text for ln in flines)
        line_starts: list[tuple[int, int, str]] = []
        off = 0
        for ln in flines:
            line_starts.append((off, ln.line_no, ln.region))
            off += len(ln.text) + 1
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
                            cap_keys.add((fname, lno))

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

    return fig_blocks, cap_keys


def _first_sentence_from_raw(
    raw_text: str,
    *,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
    limit: int = 260,
) -> str:
    cleaned = _strip_draft_annotations(_strip_tex_comment(raw_text)).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(
        r"\\(?:letterhead|section|subsection|subsubsection|paragraph|title)\*?\s*\{[^{}]*\}(?:\s*\{[^{}]*\})?",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\\(?:begin|end)\{[^}]+\}(?:\[[^\]]*\])?", " ", cleaned)
    cleaned = re.sub(r"\\label\{[^{}]*\}", " ", cleaned).strip()
    if not cleaned:
        return ""
    mres = _cached_mask_text(cleaned, mask_numbers=False, cache=mask_cache)
    sents = split_prose_sentences_for_lint(mres.masked)
    first_masked = sents[0] if sents else mres.masked
    unmasked = _unmask_placeholders(first_masked, mres.mapping)
    return _collapse_ws(unmasked, limit=limit)


def _has_local_backref_or_reanchor(
    masked_line: str,
    mapping: dict[str, str],
    ph: str,
    ln: SourceLineLike,
    prev_ln: SourceLineLike | None,
    next_ln: SourceLineLike | None,
) -> bool:
    """Check only the current sentence / +/-120-char local window around `ph` for backrefs or redefinitions."""
    sents = split_prose_sentences_for_lint(masked_line)
    target_sent = masked_line
    sent_idx = -1
    for i, s in enumerate(sents):
        if ph in s:
            target_sent = s
            sent_idx = i
            break

    ph_pos = target_sent.find(ph)
    if ph_pos == -1:
        local_win = masked_line
        at_line_start = True
        at_line_end = True
    else:
        win_start = max(0, ph_pos - 120)
        win_end = min(len(target_sent), ph_pos + len(ph) + 120)
        local_win = target_sent[win_start:win_end]
        at_line_start = (sent_idx <= 0) and (win_start == 0)
        at_line_end = (sent_idx == -1 or sent_idx == len(sents) - 1) and (win_end == len(target_sent))

    # Only borrow <=120-char continuation fragments from adjacent lines within the SAME paragraph
    prefix_frag = ""
    if (
        at_line_start
        and prev_ln is not None
        and prev_ln.file == ln.file
        and prev_ln.paragraph_id == ln.paragraph_id
        and prev_ln.region == "main"
    ):
        prev_clean = _strip_draft_annotations(_strip_tex_comment(prev_ln.text)).strip()
        if prev_clean and not prev_clean.endswith((".", "!", "?")):
            prefix_frag = prev_clean[-120:]

    suffix_frag = ""
    if (
        at_line_end
        and next_ln is not None
        and next_ln.file == ln.file
        and next_ln.paragraph_id == ln.paragraph_id
        and next_ln.region == "main"
    ):
        cur_tail = target_sent.rstrip()
        if not cur_tail.endswith((".", "!", "?")):
            next_clean = _strip_draft_annotations(_strip_tex_comment(next_ln.text)).strip()
            if next_clean:
                suffix_frag = next_clean[:120]

    unmasked_win = _unmask_placeholders(local_win, mapping)
    combined = " ".join(part for part in (prefix_frag, unmasked_win, suffix_frag) if part)
    return bool(_BACKREF_OR_REANCHOR_RE.search(combined))


def _is_number_ring_symbol(sym: str, custom_macros: dict[str, str]) -> bool:
    if sym in _NUMBER_RING_MACROS or sym.startswith("\\mathbb"):
        return True
    exp = custom_macros.get(sym, "").strip()
    if exp and re.match(r"^\{?\\mathbb\b", exp):
        return True
    return False


def _unwrap_inline_prose_macros(text: str) -> str:
    """Unwrap simple text-formatting macros while preserving placeholder tokens."""
    out = text
    for _ in range(3):
        nxt = _INLINE_WRAPPER_UNWRAP_RE.sub(r"\1", out)
        if nxt == out:
            break
        out = nxt
    return out


def _immediate_clause_around(text: str, start: int, end: int, *, radius: int = 120) -> str:
    """Return the immediate clause around `[start, end]`, bounded by punctuation and `±radius`."""
    left_bound = max(0, start - radius)
    right_bound = min(len(text), end + radius)
    left_slice = text[left_bound:start]
    right_slice = text[end:right_bound]

    c_start = left_bound
    for dm in _SPATIAL_CLAUSE_DELIM_RE.finditer(left_slice):
        c_start = left_bound + dm.end()

    c_end = right_bound
    rm = _SPATIAL_CLAUSE_DELIM_RE.search(right_slice)
    if rm is not None:
        c_end = end + rm.start()

    return text[c_start:c_end]


def _find_ambiguous_spatial_backrefs(masked_sent: str) -> list[str]:
    """Return bare floating spatial back-reference spans in a single masked prose sentence.

    Explicitly exempts genuine physical/mathematical comparisons & bounds (e.g. `above the gap`,
    `below $T_c$`, `bounded from above by`, `approaches from below`) and spatial references
    anchored to an explicit `Eq.`/`Fig.`/`Sec.`/`Table`/`Theorem`/`Lemma`/`Proposition`/
    `Appendix`/`\\ref`/`\\eqref`/`\\extref`/`\\cref` reference in the immediate clause.
    """
    sent_clean = _unwrap_inline_prose_macros(masked_sent)
    if not re.search(r"\b(?:above|below)\b", sent_clean, re.IGNORECASE):
        return []

    raw_hits: list[tuple[int, int, str, str]] = []  # (start, end, kind_tag, span)
    for kind_tag, pat in _SPATIAL_BACKREF_PATTERNS:
        for m in pat.finditer(sent_clean):
            span = m.group(0).strip()
            s_idx = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
            e_idx = m.end()
            after_txt = sent_clean[e_idx:]
            clause = _immediate_clause_around(sent_clean, s_idx, e_idx)

            # 1. Explicit cross-reference anchor in immediate clause -> exempt
            if _SPATIAL_EXPLICIT_REF_ANCHOR_RE.search(clause):
                continue

            # 2. Bound / one-sided limit / physical direction negative controls
            if kind_tag in ("from_init", "from_infer", "participle", "postnom"):
                if _SPATIAL_BOUND_BY_OR_BOTH_AFTER_RE.search(after_txt):
                    continue
                before_local = sent_clean[max(0, s_idx - 50) : s_idx]
                if kind_tag in ("from_init", "from_infer") and _SPATIAL_BOUND_OR_DIR_BEFORE_RE.search(before_local):
                    continue

            # 3. Prepositional physical comparison/threshold negative controls
            if kind_tag in ("postnom", "participle", "see", "from_init", "from_infer"):
                if _SPATIAL_MATH_OR_NUM_AFTER_RE.search(after_txt):
                    continue
                if _SPATIAL_PREP_OBJ_AFTER_RE.search(after_txt):
                    continue
            elif kind_tag == "active":
                if _SPATIAL_MATH_OR_NUM_AFTER_RE.search(after_txt):
                    continue
                if _SPATIAL_ACTIVE_THRESHOLD_AFTER_RE.search(after_txt):
                    continue

            raw_hits.append((s_idx, e_idx, kind_tag, span))

    if not raw_hits:
        return []

    # Deduplicate overlapping hits (e.g. `the results discussed above`), keeping the longest span
    raw_hits.sort(key=lambda t: (t[0], -(t[1] - t[0])))
    kept: list[tuple[int, int, str]] = []
    for s_idx, e_idx, _tag, span in raw_hits:
        if kept and s_idx < kept[-1][1]:
            if (e_idx - s_idx) > (kept[-1][1] - kept[-1][0]):
                kept[-1] = (s_idx, e_idx, span)
            continue
        kept.append((s_idx, e_idx, span))
    return [span for _s, _e, span in kept]


def _detect_concessive_hedge_cluster(
    masked_para: str,
    mapping: dict[str, str],
) -> tuple[int, int, list[str]]:
    """Count concessive pivots and causal `because`/`since` connectors in a masked paragraph."""
    para_clean = _unwrap_inline_prose_macros(masked_para)
    # Remove non-math placeholders cleanly while keeping `<MATH_k>` for temporal `since $t=0$` check
    para_clean = re.sub(
        r"<(?:DMATH|CITE|REF|LABEL|MACRO|NUM|COMMENT)_[1-9]\d*>",
        " PH ",
        para_clean,
    )

    events: list[tuple[int, str, str]] = []  # (pos, kind, marker_lower)
    concessive_count = 0
    causal_count = 0

    for m in _CONCESSIVE_MARKER_RE.finditer(para_clean):
        tok = m.group(1).lower()
        before = para_clean[max(0, m.start() - 35) : m.start()]
        after = para_clean[m.end() : min(len(para_clean), m.end() + 40)]
        if tok == "however" and _HOWEVER_DEGREE_AFTER_RE.search(after):
            continue
        if tok == "yet":
            if _YET_BEFORE_NONCONCESSIVE_RE.search(before) or _YET_AFTER_NONCONCESSIVE_RE.search(after):
                continue
        concessive_count += 1
        events.append((m.start(), "concessive", tok))

    for m in _CAUSAL_MARKER_RE.finditer(para_clean):
        tok = m.group(1).lower()
        if tok == "since":
            before = para_clean[max(0, m.start() - 25) : m.start()]
            after = para_clean[m.end() : min(len(para_clean), m.end() + 60)]
            if _SINCE_TEMPORAL_BEFORE_RE.search(before) or _SINCE_TEMPORAL_AFTER_RE.search(after):
                continue
            m_math = _SINCE_MATH_TIME_AFTER_RE.search(after)
            if m_math:
                raw_math = mapping.get(m_math.group(1), "")
                if _TIME_ORIGIN_MATH_RE.search(raw_math):
                    continue
        causal_count += 1
        events.append((m.start(), "causal", tok))

    events.sort(key=lambda e: e[0])
    return concessive_count, causal_count, [tok for _pos, _k, tok in events]


# ---------------------------------------------------------------------------
# Public Entry Point 1: build_skim_view
# ---------------------------------------------------------------------------


def build_skim_view(
    lines: list[SourceLineLike],
    *,
    fig_blocks: list[dict[str, Any]] | None = None,
    figures: list[FigureFindingLike] | None = None,
    caption_line_keys: set[tuple[str, int]] | None = None,
    annotated_lines: list[tuple[SourceLineLike, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
    max_entries: int = SKIM_VIEW_CAP,
) -> dict[str, Any]:
    """Extract first sentence of every `main` paragraph plus all figure captions in document order."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    if fig_blocks is None or caption_line_keys is None:
        parsed_fb, parsed_ck = _extract_fig_captions_local(lines)
        eff_fig_blocks = fig_blocks if fig_blocks is not None else parsed_fb
        eff_cap_keys = caption_line_keys if caption_line_keys is not None else parsed_ck
    else:
        eff_fig_blocks = fig_blocks
        eff_cap_keys = caption_line_keys

    # Map (file, line_no) -> order index in `annotated`
    line_order_map: dict[tuple[str, int], int] = {
        (ln.file, ln.line_no): idx for idx, (ln, _in_dm) in enumerate(annotated)
    }

    main_blocks = _iter_main_paragraph_blocks(lines, eff_cap_keys, annotated)
    ordered_items: list[tuple[int, int, dict[str, Any]]] = []

    for blk in main_blocks:
        first_sent = _first_sentence_from_raw(blk["text"], mask_cache=mask_cache, limit=260)
        if not first_sent:
            continue
        order_idx = int(blk.get("start_idx", 0))
        ordered_items.append(
            (
                order_idx,
                0,
                {
                    "kind": "paragraph_lead",
                    "section": str(blk.get("section") or "(opening)"),
                    "location": f"{blk['file']}:{blk['start_line']}",
                    "first_sentence": first_sent,
                },
            )
        )

    for fb in eff_fig_blocks:
        cap_raw = str(fb.get("cap_text") or "").strip()
        if not cap_raw:
            continue
        first_sent = _first_sentence_from_raw(cap_raw, mask_cache=mask_cache, limit=260)
        if not first_sent:
            continue
        fname = str(fb["file"])
        lno = int(fb["line_no"])
        lbl = str(fb["label"]) if fb.get("label") else f"figure:{fname}:{lno}"
        order_idx = line_order_map.get((fname, lno), len(annotated))
        ordered_items.append(
            (
                order_idx,
                1,
                {
                    "kind": "figure_caption",
                    "section": lbl,
                    "location": f"{fname}:{lno}",
                    "first_sentence": first_sent,
                },
            )
        )

    ordered_items.sort(key=lambda tup: (tup[0], tup[1]))
    all_entries = [item for _idx, _sub, item in ordered_items]
    total_entries = len(all_entries)

    return {
        "rule_id": "SKIM_VIEW",
        "entries": all_entries[:max_entries],
        "total_entries": total_entries,
        "truncated": total_entries > max_entries,
    }


# ---------------------------------------------------------------------------
# Public Entry Point 2: audit_reader_path
# ---------------------------------------------------------------------------


def audit_reader_path(
    lines: list[SourceLineLike],
    *,
    sections: list[SectionNodeLike] | None = None,
    custom_macros: dict[str, str] | None = None,
    rules: ProjectRules | None = None,
    tone_rules: ToneRules | None = None,
    symbol_decay: SymbolDecayRules | None = None,
    main_decay_words: int | None = None,
    main_decay_sections: int | None = None,
    sm_decay_words: int | None = None,
    fig_blocks: list[dict[str, Any]] | None = None,
    caption_line_keys: set[tuple[str, int]] | None = None,
    annotated_lines: list[tuple[SourceLineLike, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> dict[str, Any]:
    """Run all 6 sequential reader-path visibility-lens locators (`READER_PATH_CLUES`)."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    eff_macros = dict(custom_macros or {})
    if caption_line_keys is not None:
        eff_cap_keys = caption_line_keys
    else:
        _, eff_cap_keys = _extract_fig_captions_local(lines)

    eff_tone = tone_rules or (rules.tone_rules if rules is not None else ToneRules())
    base_decay = symbol_decay or (rules.symbol_decay if rules is not None else SymbolDecayRules())
    eff_main_words = (
        main_decay_words if main_decay_words is not None else base_decay.main_words
    )
    eff_main_sections = (
        main_decay_sections if main_decay_sections is not None else base_decay.main_sections
    )
    eff_sm_words = (
        sm_decay_words if sm_decay_words is not None else base_decay.sm_words
    )
    for name, val in (
        ("main_decay_words", eff_main_words),
        ("main_decay_sections", eff_main_sections),
        ("sm_decay_words", eff_sm_words),
    ):
        if val < 1:
            raise ValueError(f"`{name}` must be >= 1 (got {val}).")

    exempt_syms: set[str] = {s.strip() for s in (rules.known_symbols if rules else []) if s and s.strip()}

    # -----------------------------------------------------------------------
    # 1. Parse main paragraph blocks + section structure once
    # -----------------------------------------------------------------------
    detected_main_secs: list[_LocalSectionNode] = []
    main_blocks = _iter_main_paragraph_blocks(
        lines, eff_cap_keys, annotated, detected_sections_out=detected_main_secs
    )

    # Determine intro vs body cutoff in `main` for `tone_and_question_clues`
    intro_sec_ranges: list[tuple[int, int]] = []  # inclusive line indices? Use section index!
    has_explicit_intro = False
    intro_sec_indices: set[int] = set()
    for idx_1, sec in enumerate(detected_main_secs, start=1):
        if _INTRO_TITLE_RE.search(sec.title):
            has_explicit_intro = True
            intro_lvl = sec.level
            for idx_k in range(idx_1, len(detected_main_secs) + 1):
                if idx_k > idx_1 and detected_main_secs[idx_k - 1].level <= intro_lvl:
                    break
                intro_sec_indices.add(idx_k)
            break

    first_thm_ann_idx: int | None = None
    for ann_idx, (ln, _in_dm) in enumerate(annotated):
        if ln.region == "main" and _THEOREM_START_RE.search(ln.text):
            first_thm_ann_idx = ann_idx
            break

    # -----------------------------------------------------------------------
    # 2. main_symbol_decay_clues, tone_and_question_clues, narrative_and_lexical_clues,
    #    subscript_proliferation_clues, and main_theorem_arrival
    # -----------------------------------------------------------------------
    # Pre-scan whole manuscript for distinct symmetry types (needed for bare `symmetric`)
    symmetry_types_seen: set[str] = set()
    for ln, in_dm in annotated:
        if ln.region == "preamble" or in_dm:
            continue
        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text))
        if not cleaned.strip():
            continue
        mres = _cached_mask_text(cleaned, mask_numbers=True, cache=mask_cache)
        for sm in _SYMMETRY_TYPES_RE.finditer(mres.masked):
            span_txt = sm.group(0)
            if sm.group(2):
                raw_mod = mres.mapping.get(sm.group(2), sm.group(2))
                norm_mod = re.sub(r"[\s-]+", " ", raw_mod.strip().lower())
                if norm_mod:
                    symmetry_types_seen.add(norm_mod)
            else:
                for im in _SYMMETRY_MOD_ITEM_RE.finditer(span_txt):
                    norm_mod = re.sub(r"[\s-]+", " ", im.group(1).strip().lower())
                    if norm_mod:
                        symmetry_types_seen.add(norm_mod)

    has_multiple_symmetries = len(symmetry_types_seen) >= 2

    # Tracking states
    main_symbol_decay_clues: list[dict[str, Any]] = []
    # sym -> (word_offset, top_sec_idx, location, section_title)
    last_seen_main: dict[str, tuple[int, int, str, str]] = {}
    emitted_decay_keys: set[tuple[str, str]] = set()
    main_word_offset = 0
    cur_top_sec_idx = 0
    cur_sec_idx_all = 0
    cur_sec_title = "(opening)"

    tone_and_question_clues: list[dict[str, Any]] = []
    narrative_and_lexical_clues: list[dict[str, Any]] = []
    narrative_total_precap = 0
    ambiguous_spatial_backref_total = 0
    concessive_hedge_cluster_total = 0

    # Subscript proliferation tracking: base_symbol -> {sub_key -> surface}, locs
    sub_variants_by_base: dict[str, dict[str, str]] = defaultdict(dict)
    sub_locs_by_base: dict[str, list[str]] = defaultdict(list)
    sub_loc_seen: dict[str, set[str]] = defaultdict(set)

    # Theorem arrival tracking
    thm_arrival_loc: str | None = None
    thm_arrival_sec: str | None = None
    words_before_first_thm: int | None = None
    first_example_loc: str | None = None

    def _is_tracked_decay_sym(sym: str) -> bool:
        if not sym or sym in exempt_syms or _is_number_ring_symbol(sym, eff_macros):
            return False
        if sym in {"D"}:
            return False
        return (
            sym in eff_macros
            or sym in TRACKED_GREEK_MACROS
            or sym.startswith(("\\mathcal", "\\mathfrak", "\\tilde", "\\widetilde", "\\hat", "\\widehat", "\\bar", "\\overline"))
            or "_" in sym
            or (len(sym) == 1 and sym.isupper())
        )

    def _record_subscripts_in_span(span_text: str, loc: str) -> None:
        for base, raw_sub in _iter_subscripts(span_text):
            if base in _OPERATOR_BASES_IGNORE or base.startswith(r"\mathbb"):
                continue
            norm_sub = _normalize_subscript_content(raw_sub)
            if not norm_sub or norm_sub in _ROUTINE_SUBSCRIPTS:
                continue
            # Collapse simple base stem if accented
            base_key = _symbol_base_stem(base) or base
            if base_key in _OPERATOR_BASES_IGNORE or base_key.startswith(r"\mathbb"):
                continue
            if norm_sub not in sub_variants_by_base[base_key]:
                sub_variants_by_base[base_key][norm_sub] = f"{base}_{raw_sub}"
            if loc not in sub_loc_seen[base_key] and len(sub_locs_by_base[base_key]) < 6:
                sub_loc_seen[base_key].add(loc)
                sub_locs_by_base[base_key].append(loc)

    # Reset section counters cleanly per pass across `annotated`
    in_float = False
    float_file = ""
    prev_region = ""
    cur_file = ""
    cur_para_id = -1
    para_sentence_buf: list[tuple[str, str, str, str]] = []  # (cleaned_line, loc, region, sec_title)

    def _flush_narrative_para(buf: list[tuple[str, str, str, str]]) -> None:
        nonlocal narrative_total_precap, ambiguous_spatial_backref_total, concessive_hedge_cluster_total
        if not buf:
            return
        joined_para = "\n".join(item[0] for item in buf)
        mres_p = _cached_mask_text(joined_para, mask_numbers=False, cache=mask_cache)
        sents = split_prose_sentences_for_lint(mres_p.masked)
        # Approximate line location per sentence using token probe
        cursor = 0
        line_offsets: list[int] = []
        off = 0
        for txt, _l, _r, _s in buf:
            line_offsets.append(off)
            off += len(txt) + 1

        for sm in sents:
            unm_sent = _unmask_placeholders(sm, mres_p.mapping)
            probe_toks = [t for t in re.split(r"\s+", unm_sent.strip()) if t][:2]
            pos = -1
            for pt in probe_toks:
                idx = joined_para.find(pt, cursor)
                if idx != -1:
                    pos = idx
                    break
            if pos == -1:
                pos = cursor
            else:
                cursor = pos + 1
            li = max(0, bisect_right(line_offsets, pos) - 1)
            _txt, s_loc, s_reg, _s_sec = buf[li]

            sent_prose = PLACEHOLDER_RE.sub(" PH ", sm)
            sent_prose = re.sub(r"\\(?:emph|textbf|textit|textrm|textsl|textsc)\{([^{}]*)\}", r"\1", sent_prose)

            # 1. flat_pivot
            m_fp = _FLAT_PIVOT_RE.search(sent_prose)
            if m_fp:
                narrative_total_precap += 1
                narrative_and_lexical_clues.append(
                    {
                        "kind": "flat_pivot",
                        "span": m_fp.group(0),
                        "location": s_loc,
                        "region": s_reg,
                        "detail": (
                            f"Flat pivot '{m_fp.group(0)}' at {s_loc} — consider a two-beat method-then-result pivot."
                        ),
                    }
                )

            # 2. dangling_this
            m_dt = _DANGLING_THIS_RE.match(sent_prose.strip())
            if m_dt and m_dt.group(1) in _FINITE_VERBS_AFTER_THIS:
                narrative_total_precap += 1
                narrative_and_lexical_clues.append(
                    {
                        "kind": "dangling_this",
                        "span": m_dt.group(0),
                        "location": s_loc,
                        "region": s_reg,
                        "detail": (
                            f"Sentence-initial dangling '{m_dt.group(0)}' at {s_loc} — supply the concrete noun head."
                        ),
                    }
                )

            # 3. vague_abstract_noun
            if not _ABSTRACT_EXPLICIT_DEF_RE.search(unm_sent):
                for m_van in _VAGUE_ABSTRACT_NOUN_RE.finditer(sent_prose):
                    before_toks = re.findall(r"[A-Za-z-]+", sent_prose[: m_van.start()])
                    prev_word = before_toks[-1].lower() if before_toks else ""
                    if prev_word in _STANDARD_ABSTRACT_COLLOCATIONS_BEFORE:
                        continue
                    narrative_total_precap += 1
                    narrative_and_lexical_clues.append(
                        {
                            "kind": "vague_abstract_noun",
                            "span": m_van.group(0),
                            "location": s_loc,
                            "region": s_reg,
                            "detail": (
                                f"Undefined abstract noun '{m_van.group(0)}' at {s_loc} — replace with the concrete physical/mathematical object."
                            ),
                        }
                    )

            # 4. physics_overloaded_verb
            for m_prop in _PROPAGATE_RE.finditer(sent_prose):
                if not _PROPAGATE_PHYSICS_CTX_RE.search(sent_prose):
                    narrative_total_precap += 1
                    narrative_and_lexical_clues.append(
                        {
                            "kind": "physics_overloaded_verb",
                            "span": m_prop.group(0),
                            "location": s_loc,
                            "region": s_reg,
                            "detail": (
                                f"Physics-overloaded verb '{m_prop.group(0)}' outside explicit dynamics/propagator/wave context at {s_loc}."
                            ),
                        }
                    )
            for m_sa in _SET_ASIDE_RE.finditer(sent_prose):
                narrative_total_precap += 1
                narrative_and_lexical_clues.append(
                    {
                        "kind": "physics_overloaded_verb",
                        "span": m_sa.group(0),
                        "location": s_loc,
                        "region": s_reg,
                        "detail": f"Stiff idiom '{m_sa.group(0)}' at {s_loc} — prefer direct physics phrasing.",
                    }
                )

            # 5. bare_overloaded_qualifier
            if has_multiple_symmetries:
                for m_sym in _BARE_SYMMETRIC_RE.finditer(sm):
                    before_w = sm[max(0, m_sym.start() - 35) : m_sym.start()]
                    after_w = sm[m_sym.end() : min(len(sm), m_sym.end() + 35)]
                    if _SYMMETRIC_DISAMBIG_BEFORE_RE.search(before_w) or _SYMMETRIC_DISAMBIG_AFTER_RE.search(after_w):
                        continue
                    narrative_total_precap += 1
                    narrative_and_lexical_clues.append(
                        {
                            "kind": "bare_overloaded_qualifier",
                            "span": m_sym.group(0),
                            "location": s_loc,
                            "region": s_reg,
                            "detail": (
                                f"Bare 'symmetric' at {s_loc} while multiple symmetry types coexist in the manuscript — specify which symmetry."
                            ),
                        }
                    )

            # 6. ambiguous_spatial_backref (v5.6.0 visibility lens; capped at 20, pre-cap count in `counts`)
            for sp_span in _find_ambiguous_spatial_backrefs(sm):
                ambiguous_spatial_backref_total += 1
                narrative_total_precap += 1
                if ambiguous_spatial_backref_total <= AMBIGUOUS_SPATIAL_BACKREF_CAP:
                    narrative_and_lexical_clues.append(
                        {
                            "kind": "ambiguous_spatial_backref",
                            "span": sp_span,
                            "location": s_loc,
                            "region": s_reg,
                            "excerpt": _collapse_ws(unm_sent, limit=180),
                            "detail": (
                                f"Bare floating spatial back-reference '{sp_span}' at {s_loc} "
                                "without an explicit Eq./Fig./Sec./Table/Theorem reference in the immediate clause."
                            ),
                        }
                    )

        # 7. concessive_hedge_cluster (v5.6.0 paragraph-level visibility lens; capped at 15, pre-cap count in `counts`)
        conc_cnt, caus_cnt, matched_markers = _detect_concessive_hedge_cluster(
            mres_p.masked, mres_p.mapping
        )
        if conc_cnt >= 3 or caus_cnt >= 3:
            concessive_hedge_cluster_total += 1
            narrative_total_precap += 1
            if concessive_hedge_cluster_total <= CONCESSIVE_HEDGE_CLUSTER_CAP:
                para_loc = buf[0][1]
                para_reg = buf[0][2]
                narrative_and_lexical_clues.append(
                    {
                        "kind": "concessive_hedge_cluster",
                        "location": para_loc,
                        "region": para_reg,
                        "concessive_count": conc_cnt,
                        "causal_count": caus_cnt,
                        "matched_markers": matched_markers,
                        "excerpt": _collapse_ws(joined_para, limit=180),
                        "detail": (
                            f"Paragraph at {para_loc} contains {conc_cnt} concessive pivot(s) and "
                            f"{caus_cnt} causal connector(s) ({', '.join(matched_markers)})."
                        ),
                    }
                )

    for ann_idx, (ln, in_dm) in enumerate(annotated):
        if ln.file != float_file:
            in_float = False
            float_file = ln.file
        if ln.region != prev_region:
            _flush_narrative_para(para_sentence_buf)
            para_sentence_buf = []
            prev_region = ln.region
        if ln.region == "preamble":
            continue

        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text))
        loc = f"{ln.file}:{ln.line_no}"

        # Track section headings in `main`
        hm = _SECTION_HEAD_RE.search(cleaned)
        if hm and ln.region == "main":
            cmd = hm.group(1)
            extracted = _extract_braced_arg(cleaned, hm.end() - 1)
            if extracted:
                cur_sec_title = extracted[0].strip()
            cur_sec_idx_all += 1
            if cmd in ("section", "letterhead"):
                cur_top_sec_idx += 1

        # Track float boundaries
        if re.search(r"\\begin\{(?:figure|table)\*?\}", ln.text):
            in_float = True
            if re.search(r"\\end\{(?:figure|table)\*?\}", ln.text):
                in_float = False
        elif in_float and re.search(r"\\end\{(?:figure|table)\*?\}", ln.text):
            in_float = False

        # Subscript proliferation in display math & inline math
        if in_dm:
            _record_subscripts_in_span(cleaned, loc)
            if ln.region == "main":
                for sym in extract_local_symbol_tokens([cleaned], known_symbols=exempt_syms):
                    if _is_tracked_decay_sym(sym):
                        last_seen_main[sym] = (main_word_offset, cur_top_sec_idx, loc, cur_sec_title)
            continue

        if not cleaned.strip():
            continue

        # Check run-in heading on non-float main lines
        is_cap = (ln.file, ln.line_no) in eff_cap_keys
        if not hm and ln.region == "main" and not in_float and not is_cap:
            if ln.file != cur_file or ln.paragraph_id != cur_para_id:
                rm = _RUNIN_EMPH_HEAD_RE.match(cleaned.strip())
                if rm:
                    runin_t = rm.group(1).strip().rstrip(".: ")
                    if runin_t:
                        cur_sec_title = runin_t
                    cur_sec_idx_all += 1

        mres = _cached_mask_text(cleaned, mask_numbers=True, cache=mask_cache)
        prose_only = PLACEHOLDER_RE.sub(" ", mres.masked)
        line_wc = len(re.findall(r"[A-Za-z0-9]+", prose_only))

        # Record subscripts & handle display math inside single-line spans
        for ph, tex in mres.mapping.items():
            if ph.startswith(("<MATH_", "<DMATH_")):
                _record_subscripts_in_span(tex, loc)
            if ph.startswith("<DMATH_") and ln.region == "main":
                for sym in extract_local_symbol_tokens([tex], known_symbols=exempt_syms):
                    if _is_tracked_decay_sym(sym):
                        last_seen_main[sym] = (main_word_offset, cur_top_sec_idx, loc, cur_sec_title)

        # Theorem arrival & early concrete example in `main`
        if ln.region == "main" and not is_cap and not in_float:
            if thm_arrival_loc is None:
                if _THEOREM_START_RE.search(cleaned) or (
                    hm is not None and _THEOREM_HEADING_RE.search(cur_sec_title)
                ):
                    thm_arrival_loc = loc
                    thm_arrival_sec = cur_sec_title
                    words_before_first_thm = main_word_offset
                elif first_example_loc is None and _EARLY_EXAMPLE_RE.search(cleaned):
                    first_example_loc = loc

        # Main-text symbol decay tracking (strictly `main`, non-caption, non-float prose)
        if ln.region == "main" and not is_cap and not in_float:
            prev_ln = annotated[ann_idx - 1][0] if ann_idx > 0 else None
            next_ln = annotated[ann_idx + 1][0] if ann_idx + 1 < len(annotated) else None
            for ph, tex in mres.mapping.items():
                if not ph.startswith("<MATH_"):
                    continue
                for sym in extract_local_symbol_tokens([tex], known_symbols=exempt_syms):
                    if not _is_tracked_decay_sym(sym):
                        continue
                    prev_rec = last_seen_main.get(sym)
                    if prev_rec is not None:
                        prev_off, prev_sec_i, prev_loc, prev_sec_t = prev_rec
                        gap_w = main_word_offset - prev_off
                        gap_s = cur_top_sec_idx - prev_sec_i
                        hit_w = gap_w >= eff_main_words
                        hit_s = gap_s >= eff_main_sections
                        if hit_w or hit_s:
                            has_local_reanchor = _has_local_backref_or_reanchor(
                                mres.masked, mres.mapping, ph, ln, prev_ln, next_ln
                            )
                            if not has_local_reanchor:
                                dkey = (sym, cur_sec_title)
                                if dkey not in emitted_decay_keys:
                                    emitted_decay_keys.add(dkey)
                                    reason = (
                                        "both"
                                        if (hit_w and hit_s)
                                        else ("word_gap" if hit_w else "section_gap")
                                    )
                                    main_symbol_decay_clues.append(
                                        {
                                            "symbol": sym,
                                            "location": loc,
                                            "section": cur_sec_title,
                                            "prev_location": prev_loc,
                                            "prev_section": prev_sec_t,
                                            "gap_words": gap_w,
                                            "gap_sections": gap_s,
                                            "trigger_reason": reason,
                                            "detail": (
                                                f"Symbol '{sym}' reappears at {loc} ('{cur_sec_title}') after "
                                                f"{gap_w} main words / {gap_s} top-level section(s) since {prev_loc}."
                                            ),
                                        }
                                    )
                    last_seen_main[sym] = (main_word_offset, cur_top_sec_idx, loc, cur_sec_title)

            main_word_offset += line_wc

        # Tone & direct question clues (ignore URLs, TeX commands, and math spans)
        if is_cap:
            sub_region = "caption"
            q_allowed = eff_tone.allow_questions_in_captions
        elif ln.region == "abstract":
            sub_region = "abstract"
            q_allowed = eff_tone.allow_questions_in_abstract
        elif ln.region == "main":
            if has_explicit_intro:
                is_intro_line = cur_sec_idx_all in intro_sec_indices
            elif detected_main_secs:
                is_intro_line = cur_sec_idx_all == 0
            elif first_thm_ann_idx is not None:
                is_intro_line = ann_idx < first_thm_ann_idx
            else:
                is_intro_line = False
            sub_region = "intro" if is_intro_line else "body"
            q_allowed = eff_tone.allow_questions_in_intro if is_intro_line else eff_tone.allow_questions_in_body
        else:
            sub_region = ln.region  # "appendix" or "supplement"
            q_allowed = eff_tone.allow_questions_in_body

        if not q_allowed:
            # Check masked prose stripped of URLs & TeX commands (math already masked as <MATH_k>)
            q_probe = _URL_OR_CMD_STRIP_RE.sub(" ", mres.masked)
            q_probe = PLACEHOLDER_RE.sub(" PH ", q_probe)
            if "?" in q_probe:
                tone_and_question_clues.append(
                    {
                        "kind": f"question_in_{sub_region}",
                        "region": sub_region,
                        "section": cur_sec_title if ln.region == "main" else sub_region,
                        "location": loc,
                        "excerpt": _collapse_ws(cleaned, limit=180),
                    }
                )

        # Accumulate narrative paragraph buffer (skip pure heading/env lines)
        if is_cap or not in_float:
            eff_reg_narr = "caption" if is_cap else ln.region
            stripped_c = cleaned.strip()
            is_struct_only = bool(
                re.fullmatch(
                    r"\\(?:letterhead|section|subsection|subsubsection|paragraph)\*?\{[^{}]*\}(?:\{[^{}]*\})?",
                    stripped_c,
                )
                or re.fullmatch(r"\\(?:begin|end)\{[^}]+\}(?:\[[^\]]*\])?", stripped_c)
            )
            if not is_struct_only:
                if ln.file != cur_file or ln.paragraph_id != cur_para_id:
                    _flush_narrative_para(para_sentence_buf)
                    para_sentence_buf = []
                    cur_file = ln.file
                    cur_para_id = ln.paragraph_id
                para_sentence_buf.append((cleaned, loc, eff_reg_narr, cur_sec_title))

    _flush_narrative_para(para_sentence_buf)

    # -----------------------------------------------------------------------
    # 3. symbol_heavy_stretches (>= 2 consecutive high-math `main` paragraphs without fig ref or physical cue)
    # -----------------------------------------------------------------------
    # Collect main display-math line indices so adjacent display eqs count toward paragraph math spans
    dm_main_spans_by_idx: list[tuple[int, str]] = [
        (ann_idx, _strip_draft_annotations(_strip_tex_comment(ln.text)))
        for ann_idx, (ln, in_dm) in enumerate(annotated)
        if in_dm and ln.region == "main"
    ]

    symbol_heavy_stretches: list[dict[str, Any]] = []
    cur_stretch: list[dict[str, Any]] = []

    def _flush_stretch() -> None:
        if len(cur_stretch) >= 2:
            total_w = sum(int(x["word_count"]) for x in cur_stretch)
            max_syms = max(int(x["active_symbols"]) for x in cur_stretch)
            symbol_heavy_stretches.append(
                {
                    "start_location": cur_stretch[0]["location"],
                    "end_location": cur_stretch[-1]["location"],
                    "section": cur_stretch[0]["section"],
                    "paragraph_count": len(cur_stretch),
                    "total_words": total_w,
                    "max_active_symbols": max_syms,
                    "detail": (
                        f"{len(cur_stretch)} consecutive symbol-dense main paragraphs "
                        f"({cur_stretch[0]['location']} to {cur_stretch[-1]['location']}, "
                        f"max {max_syms} active symbols) lack figure references or plain-language physical-argument cues."
                    ),
                }
            )
        cur_stretch.clear()

    line_idx_map: dict[tuple[str, int], int] = {
        (ln.file, ln.line_no): idx for idx, (ln, _in_dm) in enumerate(annotated)
    }
    prev_blk_end_idx = -1
    for blk in main_blocks:
        raw_txt = blk["text"].replace("\r\n", "\n").replace("\r", "\n").strip()
        mres = _cached_mask_text(raw_txt, mask_numbers=True, cache=mask_cache)
        prose_only = PLACEHOLDER_RE.sub(" ", mres.masked)
        wc = len(re.findall(r"[A-Za-z0-9]+", prose_only))

        blk_start = int(blk.get("start_idx", 0))
        blk_lines = blk.get("lines") or []
        if blk_lines:
            last_ln = blk_lines[-1]
            blk_end = line_idx_map.get((last_ln.file, last_ln.line_no), blk_start)
        else:
            blk_end = blk_start

        inline_maths = [v for k, v in mres.mapping.items() if k.startswith(("<MATH_", "<DMATH_"))]
        adj_dm_texts = [
            dm_txt
            for dm_i, dm_txt in dm_main_spans_by_idx
            if prev_blk_end_idx < dm_i <= blk_end + 1
        ]
        prev_blk_end_idx = blk_end

        all_maths = inline_maths + adj_dm_texts
        math_span_count = len(inline_maths) + (1 if adj_dm_texts else 0)
        active_stems = extract_prose_symbol_stems(all_maths, known_symbols=exempt_syms)
        local_toks = extract_local_symbol_tokens(all_maths, known_symbols=exempt_syms)
        active_sym_count = max(len(set(active_stems)), len({_symbol_base_stem(t) for t in local_toks}))

        is_heavy = active_sym_count >= 4 or math_span_count >= 5
        has_fig = bool(_FIG_REF_RE.search(raw_txt))
        has_phys_cue = bool(_PHYSICAL_ARG_CUE_RE.search(prose_only))

        if is_heavy and not has_fig and not has_phys_cue:
            cur_stretch.append(
                {
                    "location": f"{blk['file']}:{blk['start_line']}",
                    "section": str(blk.get("section") or "(opening)"),
                    "word_count": wc,
                    "active_symbols": active_sym_count,
                }
            )
        else:
            _flush_stretch()

    _flush_stretch()

    # -----------------------------------------------------------------------
    # 4. subscript_proliferation_clues (>= 4 distinct non-trivial subscripts on same base)
    # -----------------------------------------------------------------------
    subscript_proliferation_clues: list[dict[str, Any]] = []
    for base_key, sub_map in sub_variants_by_base.items():
        if len(sub_map) < 4:
            continue
        variants = list(sub_map.values())[:10]
        locs = sub_locs_by_base[base_key][:6]
        subscript_proliferation_clues.append(
            {
                "base_symbol": base_key,
                "variant_count": len(sub_map),
                "variants": variants,
                "locations": locs,
                "detail": (
                    f"Base symbol '{base_key}' accumulates {len(sub_map)} distinct non-trivial subscripts "
                    f"({', '.join(variants[:6])})."
                ),
            }
        )
    subscript_proliferation_clues.sort(key=lambda x: (-int(x["variant_count"]), str(x["base_symbol"])))

    # -----------------------------------------------------------------------
    # 5. main_theorem_arrival summary
    # -----------------------------------------------------------------------
    est_page = (
        round(1.0 + words_before_first_thm / 750.0, 2)
        if words_before_first_thm is not None
        else None
    )
    early_ex_flag = first_example_loc is not None and thm_arrival_loc is not None
    if thm_arrival_loc is not None:
        thm_detail = (
            f"First main theorem/result arrives at {thm_arrival_loc} ('{thm_arrival_sec}') "
            f"after {words_before_first_thm} main words (~page {est_page}); "
            + (
                f"early concrete example found at {first_example_loc}."
                if early_ex_flag
                else "no concrete example cue detected before first theorem."
            )
        )
    else:
        thm_detail = "No explicit theorem/main-result environment or heading detected in main text."

    main_theorem_arrival: dict[str, Any] = {
        "location": thm_arrival_loc,
        "section": thm_arrival_sec,
        "words_before_first_theorem": words_before_first_thm,
        "estimated_page": est_page,
        "early_concrete_example_before_theorem": early_ex_flag,
        "first_example_location": first_example_loc,
        "detail": thm_detail,
    }

    counts = {
        "main_symbol_decay_clues": len(main_symbol_decay_clues),
        "symbol_heavy_stretches": len(symbol_heavy_stretches),
        "tone_and_question_clues": len(tone_and_question_clues),
        "narrative_and_lexical_clues": narrative_total_precap,
        "ambiguous_spatial_backref": ambiguous_spatial_backref_total,
        "concessive_hedge_cluster": concessive_hedge_cluster_total,
        "subscript_proliferation_clues": len(subscript_proliferation_clues),
    }

    return {
        "rule_id": "READER_PATH_CLUES",
        "decay_config": {
            "main_decay_words": eff_main_words,
            "main_decay_sections": eff_main_sections,
            "sm_decay_words": eff_sm_words,
        },
        "main_symbol_decay_clues": main_symbol_decay_clues[:MAIN_SYMBOL_DECAY_CAP],
        "symbol_heavy_stretches": symbol_heavy_stretches[:SYMBOL_HEAVY_STRETCHES_CAP],
        "tone_and_question_clues": tone_and_question_clues[:TONE_AND_QUESTION_CAP],
        "narrative_and_lexical_clues": narrative_and_lexical_clues[:NARRATIVE_AND_LEXICAL_CAP],
        "subscript_proliferation_clues": subscript_proliferation_clues[:SUBSCRIPT_PROLIFERATION_CAP],
        "main_theorem_arrival": main_theorem_arrival,
        "counts": counts,
    }
