"""Deterministic Hard Gate Validator + Semantic/Epistemic Advisory Signals.

Used in BOTH:
1. Inference Best-of-N filtering (`validate_candidate`: checks drafted prose paragraph against
   its masked PhysAnchor-aligned or plain-bullet skeleton before unmasking).
2. Phase 2 synthetic-data admission gate (`validate_skeleton`: screens extracted
   `(skeleton_masked, human_masked)` pairs to prevent lossy extraction / hallucination).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from asr.config import ValidationConfig
from asr.masker import (
    PLACEHOLDER_RE,
    diff_placeholder_bounds,
    expected_placeholder_bounds,
    extract_placeholders,
)

# Partial or mangled placeholder fragments like `<MATH_1`, `MATH_1>`, `<MATH_one>`, `[MATH_1]`
MALFORMED_PLACEHOLDER_RE = re.compile(
    r"(?:<(?:DMATH|MATH|CITE|REF|LABEL|MACRO|NUM|COMMENT)_[^>\s]*|"
    r"(?<!<)\b(?:DMATH|MATH|CITE|REF|LABEL|MACRO|NUM|COMMENT)_[1-9]\d*>?|"
    r"\[(?:DMATH|MATH|CITE|REF|LABEL|MACRO|NUM|COMMENT)_[1-9]\d*\])"
)

# Chatty preambles / thinking tags / refusal leakage
CHAT_PREAMBLE_RE = re.compile(
    r"^\s*(?:<think>|here\s+(?:is|are)\s+(?:the|a)\s+|sure[,!:]|certainly[,!:]|"
    r"of\s+course[,!:]|(?:rewritten|revised|drafted)\s+(?:paragraph|version|text)\s*:|"
    r"output\s*:|paragraph\s*:)",
    re.IGNORECASE,
)

# Markdown bullet / numbered list / heading injection in prose output
LIST_OR_HEADING_RE = re.compile(r"(?:^|\n)\s*(?:[-*+•]\s+|\d+[.)]\s+|#{1,6}\s+)")

# Paragraph Skeleton IR structural tags that must NEVER leak into drafted prose
IR_TAG_RE = re.compile(
    r"(?:\[(?:ROLE|TRANSITION|POINTS|CONDITIONS|CAVEATS)\]|\[(?:rigor|weight)\s*:\s*[a-z_]+\])",
    re.IGNORECASE,
)
ROLE_LINE_RE = re.compile(r"(?:^|\n)\s*\[ROLE\]\s*[A-Za-z_]+\b", re.IGNORECASE)

# Raw LaTeX constructs that should NEVER be freshly invented inside masked text
INVENTED_LATEX_RE = re.compile(
    r"(?<!\\)\$|"
    r"\\(?:cite|citep|citet|onlinecite|ref|eqref|extref|Extref|autoref|cref|Cref|"
    r"pageref|cpageref|nameref|vref|fref|Fref|label|begin|end)\b"
)

# Advisory (non-blocking) AI-ism clichés common in LLM academic drafts
AI_ISM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("delve", re.compile(r"\bdelv(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("tapestry", re.compile(r"\btapestry\b", re.IGNORECASE)),
    ("pivotal", re.compile(r"\bpivotal\b", re.IGNORECASE)),
    ("paramount", re.compile(r"\bparamount\b", re.IGNORECASE)),
    ("multifaceted", re.compile(r"\bmultifaceted\b", re.IGNORECASE)),
    ("underscore", re.compile(r"\bunderscor(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("not_only_but_also", re.compile(r"\bnot\s+only\b.{1,80}\bbut\s+also\b", re.IGNORECASE)),
    ("worth_noting", re.compile(r"\bit\s+is\s+(?:worth\s+noting|important\s+to\s+note)\s+that\b", re.IGNORECASE)),
    ("in_summary_filler", re.compile(r"\b(?:in\s+conclusion|in\s+summary|ultimately|overall),\s+this\s+(?:study|work)\b", re.IGNORECASE)),
    ("shed_light", re.compile(r"\bshed(?:s|ding)?\s+(?:new\s+)?light\s+on\b", re.IGNORECASE)),
    ("pave_the_way", re.compile(r"\bpav(?:e|es|ed|ing)\s+the\s+way\s+for\b", re.IGNORECASE)),
    ("realm_of", re.compile(r"\bin\s+the\s+realm\s+of\b", re.IGNORECASE)),
)

# Advisory (non-blocking) certainty-inflation vocabulary delta (surfaced for Brain Agent redline check)
STRONG_CERTAINTY_WORDS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bprov(?:e|es|ed|ing|en)\b", re.IGNORECASE),
    re.compile(r"\bconclusively\b", re.IGNORECASE),
    re.compile(r"\bdefinitively\b", re.IGNORECASE),
    re.compile(r"\brigorously\b", re.IGNORECASE),
    re.compile(r"\bguarante(?:e|es|ed|ing)\b", re.IGNORECASE),
    re.compile(r"\bunambiguously\b", re.IGNORECASE),
    re.compile(r"\bexact(?:ly)?\b", re.IGNORECASE),
    re.compile(r"\balways\b", re.IGNORECASE),
    re.compile(r"\bnever\b", re.IGNORECASE),
    re.compile(r"\bnecessarily\b", re.IGNORECASE),
)

# Clause-local negation detection for certainty/escalation verbs (eliminates negated-certainty FPs)
_CLAUSE_CONTRAST_RESET_RE = re.compile(
    r"(?:,\s*|(?:---|--|—|–)\s*)\b(?:and|but|yet|whereas|while)\b",
    re.IGNORECASE,
)
_NOT_ONLY_LOCAL_RE = re.compile(r"\bnot\s+only\b", re.IGNORECASE)
_CLAUSE_NEG_MARKER_RE = re.compile(
    r"\b(?:"
    r"(?:does|do|did|will|would|can|could|may|might|must|should|is|are|was|were)\s+not|"
    r"cannot|can\s+not|"
    r"doesn't|don't|didn't|won't|wouldn't|can't|couldn't|isn't|aren't|wasn't|weren't|"
    r"not|never|without|"
    r"fail(?:s|ed|ing)?\s+to|"
    r"(?:fall(?:s|ing)?|fell)\s+short\s+of|"
    r"neither|nor|hardly|scarcely|"
    r"rather\s+than|instead\s+of"
    r")\b|(?<!-)\bno(?!-)\b",
    re.IGNORECASE,
)


def is_negated_in_clause(text: str, pos: int) -> bool:
    """Return True if a match at offset `pos` is governed by a clause-local negation.

    Inspects the clause-local prefix before `pos` (stopping at `.!?;` or `\\n`, resetting
    across explicit `, but` / `---but` / `, and` clause contrasts while keeping `does not`
    inside `"suggests---but does not prove---that"`, neutralizing additive `"not only"`,
    and scanning up to the last 6 word tokens for negation markers).
    """
    if pos <= 0:
        return False
    pos = min(pos, len(text))

    # Immediate `non-` prefix right before the matched token (e.g. `non-exact`, `non-rigorous`)
    if text[:pos].lower().endswith("non-"):
        return True

    clause_start = 0
    for boundary in (".", "!", "?", ";", "\n"):
        idx = text.rfind(boundary, 0, pos)
        if idx != -1 and idx + 1 > clause_start:
            clause_start = idx + 1
    local = text[clause_start:pos]

    last_reset = None
    for m in _CLAUSE_CONTRAST_RESET_RE.finditer(local):
        last_reset = m
    if last_reset is not None:
        local = local[last_reset.end() :]

    local = _NOT_ONLY_LOCAL_RE.sub(" ", local)
    words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", local)
    if not words:
        return False
    window = " ".join(words[-6:])
    return bool(_CLAUSE_NEG_MARKER_RE.search(window))


# Qualifying/hedging markers whose loss may signal dropped physical assumptions
CONDITION_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:assuming|provided\s+that|provided|under\s+the\s+assumption|subject\s+to)\b", re.IGNORECASE),
    re.compile(r"\b(?:sufficiently\s+(?:large|small)|in\s+the\s+limit|asymptotically|perturbatively)\b", re.IGNORECASE),
    re.compile(r"\b(?:up\s+to|neglecting|ignoring|within\s+the\s+framework|to\s+leading\s+order)\b", re.IGNORECASE),
    re.compile(r"\b(?:suggest(?:s|ed|ing)?|indicat(?:e|es|ed|ing)|conjectur(?:e|ed|es))\b", re.IGNORECASE),
)

# PhysAnchor rigor tags inside skeleton
SKELETON_PROOF_TAG_RE = re.compile(r"\[rigor\s*:\s*proof\]", re.IGNORECASE)
SKELETON_TENTATIVE_TAG_RE = re.compile(r"\[rigor\s*:\s*(?:conjecture|numerical|derivation)\]|\[CAVEATS\]", re.IGNORECASE)

# APS prose-quality & rhythm diagnostics (used by Best-of-N reranker and Stage-2 DPO pair mining)
ABBR_DOT_RE = re.compile(
    r"\b(?:Fig|Figs|Eq|Eqs|Ref|Refs|Sec|Secs|App|Tab|cf|vs|i\.e|e\.g|et\s+al|Dr|Prof)\.",
    re.IGNORECASE,
)
SUBORDINATOR_RE = re.compile(
    r"\b(?:which|that|when|while|whereas|although|though|because|where|whereby)\b",
    re.IGNORECASE,
)
SEMICOLON_RE = re.compile(r";")
EMDASH_RE = re.compile(r"---|—")
CLUMSY_PROSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("done_by", re.compile(r"\b(?:is|are|was|were|be)\s+done\s+by\b", re.IGNORECASE)),
    ("in_a_manner", re.compile(r"\bin\s+a\s+[a-z-]+\s+manner\b", re.IGNORECASE)),
    ("redundant_in_space", re.compile(r"\bwith\s+each\s+other\s+in\s+space\b", re.IGNORECASE)),
    ("adverb_produced", re.compile(r"\b(?:is|are)\s+[a-z]+ly\s+(?:produced|determined|generated)\b", re.IGNORECASE)),
    ("det_deterministically", re.compile(r"\bdetermined\s+deterministically\b", re.IGNORECASE)),
    ("filler_defining_prop", re.compile(r"\bare\s+a\s+defining\s+property\s+of\b", re.IGNORECASE)),
    ("clunky_there_are_rel", re.compile(r"\bthere\s+(?:is|are)\s+[^.]{1,50}\b(?:that|which)\b", re.IGNORECASE)),
    ("on_the_other_hand", re.compile(r"\bon\s+the\s+other\s+hand\b", re.IGNORECASE)),
    ("subject_to_filler", re.compile(r"\bare\s+subject\s+to\b", re.IGNORECASE)),
    ("informal_make_sure", re.compile(r"\bmake\s+sure\b", re.IGNORECASE)),
)
ROLE_ABSTRACT_RE = re.compile(r"\[ROLE\]\s*abstract\b", re.IGNORECASE)


@dataclass
class ValidationReport:
    passed: bool
    hard_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source_word_count: int = 0
    candidate_word_count: int = 0
    word_ratio: float = 0.0
    ai_isms_found: list[str] = field(default_factory=list)
    certainty_inflation_flags: list[str] = field(default_factory=list)
    dropped_condition_markers: list[str] = field(default_factory=list)
    max_sentence_words: int = 0
    heavy_subord_sentences: int = 0
    clumsy_phrases_found: list[str] = field(default_factory=list)
    local_stem_repetitions: int = 0
    prose_penalty: float = 0.0


def prose_word_count(masked_text: str) -> int:
    """Count content words excluding placeholder tokens and Skeleton IR structural tags."""
    cleaned = PLACEHOLDER_RE.sub(" ", masked_text)
    cleaned = ROLE_LINE_RE.sub(" ", cleaned)
    cleaned = IR_TAG_RE.sub(" ", cleaned)
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", cleaned))


def split_prose_sentences(masked_text: str) -> list[str]:
    """Split a masked physics paragraph into approximate sentences without breaking Ref./Eq./Fig."""
    cleaned = PLACEHOLDER_RE.sub(" PH ", masked_text)
    cleaned = re.sub(r"\\(?:textbf|textit|emph)\{[^}]*\}", " ", cleaned)
    cleaned = ABBR_DOT_RE.sub(lambda m: m.group(0).replace(".", "_DOT_"), cleaned)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", cleaned) if s.strip()]


def score_prose_quality(
    candidate_masked: str,
    *,
    source_masked: str = "",
    word_ratio: float = 1.0,
    is_abstract: bool = False,
) -> tuple[int, int, list[str], int, float]:
    """Compute transparent APS prose-rhythm penalty for Best-of-N reranking and DPO mining.

    Penalizes:
    - Overly long tangled sentences (>28 words in abstracts / >32 words in body)
    - Stacked subordinate clauses (>=2 subordinators like `When..., and when...` or `that..., which...`)
    - Clumsy / non-idiomatic academic fillers (`is done by`, `in a ... manner`, `are ...ly produced`)
    - Same-sentence non-skeleton content stem echoes (`imposed ... impose`, `realize ... realizations`)
    - Bloated expansion ratio (>1.18x)
    """
    sents = split_prose_sentences(candidate_masked)
    if not sents:
        return 0, 0, [], 0, 0.0

    sent_lens = [len(re.findall(r"[A-Za-z0-9_]+", s)) for s in sents]
    max_sent_words = max(sent_lens)
    heavy_subord = sum(1 for s in sents if len(SUBORDINATOR_RE.findall(s)) >= 2)
    clumsy = [name for name, pat in CLUMSY_PROSE_PATTERNS if pat.search(candidate_masked)]

    # Count non-skeleton stem echoes within the same sentence (e.g., `imposed ... impose`)
    src_clean = IR_TAG_RE.sub(" ", PLACEHOLDER_RE.sub(" ", source_masked))
    src_stems = Counter(w[:5].lower() for w in re.findall(r"[A-Za-z]{6,}", src_clean))
    stem_reps = 0
    for s in sents:
        s_words = [w.lower() for w in re.findall(r"[A-Za-z]{6,}", s) if w.lower() != "ph"]
        counts = Counter(w[:5] for w in s_words)
        for st, cnt in counts.items():
            # Allow stems that legitimately repeat in the source skeleton (e.g. `symmetr`, `topolog`)
            allowed = max(1, src_stems.get(st, 0))
            if cnt > 1 and cnt > allowed:
                stem_reps += cnt - max(1, min(allowed, 2))
            elif cnt >= 2 and src_stems.get(st, 0) <= 1:
                stem_reps += cnt - 1

    soft_sent_cap = 26 if is_abstract else 32
    long_pen = sum(
        max(0, w - soft_sent_cap) * 0.25 + max(0, w - 40) * 0.25
        for w in sent_lens
    )
    # Penalize multi-clause cramming via semicolons or paired em-dashes in long sentences
    # (while leaving short idiomatic em-dash caveats like "suggests---but does not prove---that" at 0 penalty).
    cram_pen = 0.0
    for s, w in zip(sents, sent_lens):
        semi_cnt = len(SEMICOLON_RE.findall(s))
        dash_groups = (len(EMDASH_RE.findall(s)) + 1) // 2
        cram_breaks = semi_cnt + dash_groups
        if cram_breaks >= 2:
            cram_pen += 0.75 * (cram_breaks - 1)
        elif cram_breaks == 1 and w > 32:
            cram_pen += 0.50
    subord_pen = heavy_subord * 1.5
    clumsy_pen = len(clumsy) * 2.0
    rep_pen = stem_reps * 1.2
    bloat_pen = max(0.0, word_ratio - 1.18) * 4.0
    total_penalty = round(long_pen + cram_pen + subord_pen + clumsy_pen + rep_pen + bloat_pen, 3)
    return max_sent_words, heavy_subord, clumsy, stem_reps, total_penalty


def _has_malformed_placeholders(text: str) -> list[str]:
    """Find placeholder-like fragments that are NOT valid intact placeholders."""
    cleaned = PLACEHOLDER_RE.sub(" ", text)
    return [m.group(0) for m in MALFORMED_PLACEHOLDER_RE.finditer(cleaned)]


def validate_candidate(
    source_masked: str,
    candidate_masked: str,
    *,
    config: ValidationConfig | None = None,
    check_invented_latex: bool = True,
) -> ValidationReport:
    """Run deterministic hard-gate validation + advisory epistemic lints on a drafted prose paragraph."""
    cfg = config or ValidationConfig()
    hard_errors: list[str] = []
    warnings: list[str] = []

    cand = candidate_masked.strip()
    src = source_masked.strip()

    if not cand:
        hard_errors.append("empty_output")
        return ValidationReport(passed=False, hard_errors=hard_errors)

    # 1. Placeholder multiset integrity (respects [POINTS] + exclusive aux bounds on skeletons)
    src_min, src_max = expected_placeholder_bounds(src)
    cand_ph = Counter(extract_placeholders(cand))
    missing, extra = diff_placeholder_bounds(cand_ph, src_min, src_max)
    if missing:
        hard_errors.append(f"missing_placeholders:{','.join(missing)}")
    if extra:
        hard_errors.append(f"extra_or_duplicated_placeholders:{','.join(extra)}")

    # 2. Malformed / truncated placeholder fragments
    malformed = _has_malformed_placeholders(cand)
    if malformed:
        hard_errors.append(f"malformed_placeholders:{','.join(malformed[:5])}")

    # 3. Conversational / thinking leakage
    if CHAT_PREAMBLE_RE.search(cand) or "<think>" in cand or "</think>" in cand:
        hard_errors.append("chat_or_think_leakage")

    # 4. Skeleton IR structural tag echo (candidate must be pure prose, never echo [POINTS]/[rigor:...])
    if IR_TAG_RE.search(cand):
        hard_errors.append("ir_tag_leakage")

    # 5. Candidate must be prose, NEVER a bulleted/numbered list or heading (even when source IS a skeleton!)
    if LIST_OR_HEADING_RE.search(cand):
        hard_errors.append("markdown_list_or_heading_injection")

    # 6. Single-paragraph constraint on candidate output
    if not cfg.allow_multi_paragraph:
        cand_paras = [p for p in re.split(r"\n\s*\n", cand) if p.strip()]
        if len(cand_paras) > 1:
            hard_errors.append(f"unexpected_paragraph_split:{len(cand_paras)}")

    # 7. Freshly invented raw LaTeX inside masked space
    if check_invented_latex:
        src_no_ph = PLACEHOLDER_RE.sub(" ", src)
        cand_no_ph = PLACEHOLDER_RE.sub(" ", cand)
        src_raw = len(INVENTED_LATEX_RE.findall(src_no_ph))
        cand_raw = len(INVENTED_LATEX_RE.findall(cand_no_ph))
        if cand_raw > src_raw:
            hard_errors.append(f"invented_raw_latex:src={src_raw},cand={cand_raw}")

    # 8. Word count ratio guard (candidate prose / source content words)
    src_wc = prose_word_count(src)
    cand_wc = prose_word_count(cand)
    ratio = (cand_wc / src_wc) if src_wc > 0 else 0.0
    if src_wc >= 15:
        if ratio < cfg.min_word_ratio:
            hard_errors.append(f"too_short:ratio={ratio:.2f}<{cfg.min_word_ratio}")
        elif ratio > cfg.max_word_ratio:
            hard_errors.append(f"too_long:ratio={ratio:.2f}>{cfg.max_word_ratio}")

    # --- Advisory signals (surfaced to upstream Brain Agent, do not auto-reject) ---
    ai_isms = [name for name, pat in AI_ISM_PATTERNS if pat.search(cand)]
    if ai_isms:
        warnings.append(f"residual_ai_isms:{','.join(ai_isms)}")

    # Check lexical certainty inflation (and catch unnegated `prove`/`rigorously` when skeleton has tentative rigor & no proof tag)
    certainty_flags: list[str] = []
    src_content = IR_TAG_RE.sub(" ", src)
    has_proof_tag = bool(SKELETON_PROOF_TAG_RE.search(src))
    has_tentative_tag = bool(SKELETON_TENTATIVE_TAG_RE.search(src))
    for pat in STRONG_CERTAINTY_WORDS:
        cand_hits = [
            m.group(0).lower()
            for m in pat.finditer(cand)
            if not is_negated_in_clause(cand, m.start())
        ]
        if not cand_hits:
            continue
        src_has_unnegated = any(
            not is_negated_in_clause(src_content, m.start())
            for m in pat.finditer(src_content)
        )
        if not src_has_unnegated:
            certainty_flags.extend(cand_hits)
        elif has_tentative_tag and not has_proof_tag:
            for word in cand_hits:
                if word.startswith(("prov", "rigor")):
                    certainty_flags.append(word)
    if certainty_flags:
        warnings.append(f"certainty_inflation_check:{','.join(sorted(set(certainty_flags)))}")

    dropped_conditions: list[str] = []
    for pat in CONDITION_MARKERS:
        m_src = pat.search(src_content)
        if m_src and not pat.search(cand):
            dropped_conditions.append(m_src.group(0).lower())
    if dropped_conditions:
        warnings.append(f"possible_dropped_qualifier:{','.join(sorted(set(dropped_conditions)))}")

    max_sw, heavy_sub, clumsy, stem_reps, prose_pen = score_prose_quality(
        cand,
        source_masked=src,
        word_ratio=ratio,
        is_abstract=bool(ROLE_ABSTRACT_RE.search(src)),
    )

    return ValidationReport(
        passed=(len(hard_errors) == 0),
        hard_errors=hard_errors,
        warnings=warnings,
        source_word_count=src_wc,
        candidate_word_count=cand_wc,
        word_ratio=round(ratio, 3),
        ai_isms_found=ai_isms,
        certainty_inflation_flags=sorted(set(certainty_flags)),
        dropped_condition_markers=sorted(set(dropped_conditions)),
        max_sentence_words=max_sw,
        heavy_subord_sentences=heavy_sub,
        clumsy_phrases_found=clumsy,
        local_stem_repetitions=stem_reps,
        prose_penalty=prose_pen,
    )


def validate_skeleton(
    human_masked: str,
    skeleton_masked: str,
    *,
    prompt_variant: str = "physanchor_ir",
    min_word_ratio: float = 0.35,
    max_word_ratio: float = 1.45,
) -> ValidationReport:
    """Phase 2 admission validator for an extracted `(skeleton_masked, human_masked)` training pair.

    Enforces lossless information transfer from `human_masked` -> `skeleton_masked` so the small
    drafting model is never trained to hallucinate details absent from its input skeleton.
    """
    hard_errors: list[str] = []
    warnings: list[str] = []

    h = human_masked.strip()
    s = skeleton_masked.strip()

    if not s:
        hard_errors.append("empty_skeleton")
        return ValidationReport(passed=False, hard_errors=hard_errors)

    if s == h:
        hard_errors.append("unchanged_copy")

    # 1. Exact placeholder multiset integrity
    h_ph = Counter(extract_placeholders(h))
    s_ph = Counter(extract_placeholders(s))
    if h_ph != s_ph:
        missing = sorted((h_ph - s_ph).elements())
        extra = sorted((s_ph - h_ph).elements())
        if missing:
            hard_errors.append(f"missing_placeholders:{','.join(missing)}")
        if extra:
            hard_errors.append(f"extra_or_duplicated_placeholders:{','.join(extra)}")

    # 2. Malformed placeholder fragments
    malformed = _has_malformed_placeholders(s)
    if malformed:
        hard_errors.append(f"malformed_placeholders:{','.join(malformed[:5])}")

    # 3. Chatty preamble / thinking leakage
    if CHAT_PREAMBLE_RE.search(s) or "<think>" in s or "</think>" in s:
        hard_errors.append("chat_or_think_leakage")

    # 4. Freshly invented raw LaTeX
    h_no_ph = PLACEHOLDER_RE.sub(" ", h)
    s_no_ph = PLACEHOLDER_RE.sub(" ", s)
    h_raw = len(INVENTED_LATEX_RE.findall(h_no_ph))
    s_raw = len(INVENTED_LATEX_RE.findall(s_no_ph))
    if s_raw > h_raw:
        hard_errors.append(f"invented_raw_latex:src={h_raw},cand={s_raw}")

    # 5. Structural format checks for skeleton variants
    bullet_count = len(re.findall(r"(?:^|\n)\s*[-*•]\s+\S", s))
    if prompt_variant in ("physanchor_ir", "plain_bullets") and bullet_count < 2:
        hard_errors.append(f"insufficient_bullets:{bullet_count}")
    if prompt_variant == "physanchor_ir" and "[POINTS]" not in s:
        hard_errors.append("missing_points_section")

    # 6. Content word ratio: too short -> dropped physical facts (hallucination risk); too long -> prose bloat
    h_wc = prose_word_count(h)
    s_wc = prose_word_count(s)
    ratio = (s_wc / h_wc) if h_wc > 0 else 0.0
    if h_wc >= 15:
        if ratio < min_word_ratio:
            hard_errors.append(f"skeleton_too_lossy:ratio={ratio:.2f}<{min_word_ratio}")
        elif ratio > max_word_ratio:
            hard_errors.append(f"skeleton_too_verbose:ratio={ratio:.2f}>{max_word_ratio}")

    # Advisory semantic checks (human -> skeleton)
    s_content = IR_TAG_RE.sub(" ", s)
    dropped_conditions: list[str] = []
    for pat in CONDITION_MARKERS:
        m_h = pat.search(h)
        if m_h and not pat.search(s_content):
            dropped_conditions.append(m_h.group(0).lower())
    if dropped_conditions:
        warnings.append(f"possible_dropped_qualifier:{','.join(sorted(set(dropped_conditions)))}")

    certainty_flags: list[str] = []
    for pat in STRONG_CERTAINTY_WORDS:
        skel_hits = [
            m.group(0).lower()
            for m in pat.finditer(s_content)
            if not is_negated_in_clause(s_content, m.start())
        ]
        if not skel_hits:
            continue
        human_has_unnegated = any(
            not is_negated_in_clause(h, m.start())
            for m in pat.finditer(h)
        )
        if not human_has_unnegated:
            certainty_flags.extend(skel_hits)
    if certainty_flags:
        warnings.append(f"certainty_inflation_check:{','.join(sorted(set(certainty_flags)))}")

    return ValidationReport(
        passed=(len(hard_errors) == 0),
        hard_errors=hard_errors,
        warnings=warnings,
        source_word_count=h_wc,
        candidate_word_count=s_wc,
        word_ratio=round(ratio, 3),
        certainty_inflation_flags=sorted(set(certainty_flags)),
        dropped_condition_markers=sorted(set(dropped_conditions)),
    )

