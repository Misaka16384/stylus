"""End-to-end deterministic guardrail pipeline (v5.0):
Extract Locks -> Auto-Lock Premises -> Inert PREV_END -> Mask -> Adaptive Best-of-N ->
Safe Auto-Repair -> Drift / Prev-Bleed / Forbidden Audit -> Fidelity-Tiered Style-First Rank ->
Guided Auto-Redraft -> Unmask.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import asdict, dataclass, field

from asr.audit import (
    FIDELITY_BLOCKING_ALERT_CODES,
    HIGH_RISK_ALERT_CODES,
    evaluate_candidate_drift,
    extract_mandatory_premises,
    extract_term_glosses,
    has_prose_qualifier_equivalence_family,
    is_gloss_preserved_in_prose,
    is_prose_qualifier_present,
)
from asr.backend import (
    InferenceBackend,
    RawCandidate,
    call_generate_candidates,
    compute_dynamic_max_tokens,
    create_backend,
    generate_mixed_candidates,
    parse_mix_spec,
)
from asr.config import AppConfig, StyleProfile
from asr.diff import DiffSummary, compute_diff_summary
from asr.masker import MaskResult, mask_text, unmask_text
from asr.postprocess import (
    _premise_present_in_chunk,
    apply_safe_auto_repairs,
    check_and_restore_locked_terms,
    check_forbidden_terms,
    classify_candidate_repairability,
    compute_style_score,
    count_prev_5gram_overlap,
    detect_placeholder_syntax_issues,
    extract_locked_terms,
    extract_skeleton_weights,
    inline_missing_premises_into_skeleton,
    match_locked_predicates,
    select_active_project_locks,
)
from asr.prompting import INERT_PREV_TOKEN_RE, extract_prev_end, format_completion_prompt
from asr.rules import ProjectRules
from asr.validator import ValidationReport, prose_word_count, validate_candidate

_VALID_SELECTION_MODES: frozenset[str] = frozenset({"style_first", "clean_first"})

# Short bare function tokens from negation/quantifier alerts that should not be
# appended verbatim as standalone `[POINTS]` items unless they promote an existing bullet.
_BARE_FUNCTION_TOKENS: frozenset[str] = frozenset(
    {"not", "no", "nor", "neither", "all", "any", "some", "every", "only"}
)

_AGENT_PROTOCOL_REMINDER_V43 = (
    "FIDELITY-TIERED STYLE-FIRST / ZERO-PARENTHETICAL-PATCHING: Choose the strongest "
    "journal voice strictly from Tier-0 (`fidelity_tier == 0`, zero drift) candidates "
    "(inspect `tier0_count`, `best_style_index`, `best_clean_index`). Keep prose rhythm "
    "verbatim; minimal-span surgical repair is ONLY for trivial punctuation/ref syntax "
    "glitches (<=3 words, NEVER stuff dropped premises into `(...)` parentheses). "
    "Whenever `tier0_count == 0` or the top candidate has `needs_redraft == True`, call "
    "`redraft_latex_paragraph` / `stylus redraft` with `missing_premises` to natively "
    "re-flow through Comet, then verify via `asr audit`."
)


@dataclass
class PassedCandidate:
    candidate_index: int
    seed: int
    unmasked_text: str
    masked_text: str
    warnings: list[str]
    word_ratio: float
    diff: DiffSummary
    prose_penalty: float = 0.0
    max_sentence_words: int = 0
    style_penalty: float = 0.0
    adjacent_4gram_repeats: int = 0
    long_parenthetical_count: int = 0
    is_clean: bool = True
    needs_repair: bool = False
    repair_needed: list[str] = field(default_factory=list)
    auto_repairs_applied: list[str] = field(default_factory=list)
    canonical_restorations: list[str] = field(default_factory=list)
    adapter_label: str = ""
    drift_alerts: list[dict] = field(default_factory=list)
    high_drift_count: int = 0
    fidelity_tier: int = 0
    needs_redraft: bool = False
    round_index: int = 1


@dataclass
class RejectedCandidate:
    candidate_index: int
    seed: int
    hard_errors: list[str]
    masked_preview: str
    adapter_label: str = ""


@dataclass
class DraftResponse:
    style: str
    skeleton: str
    masked_skeleton: str
    placeholder_counts: dict[str, int]
    requested_n: int
    passed_count: int
    rejected_count: int
    candidates: list[PassedCandidate] = field(default_factory=list)
    rejected: list[RejectedCandidate] = field(default_factory=list)
    agent_protocol_reminder: str = _AGENT_PROTOCOL_REMINDER_V43
    selection_mode: str = "style_first"
    locked_terms: list[str] = field(default_factory=list)
    clean_count: int = 0
    repairable_count: int = 0
    best_style_index: int | None = None
    best_clean_index: int | None = None
    mix_plan: list[tuple[str, int]] = field(default_factory=list)
    tier0_count: int = 0
    early_stopped: bool = False
    redraft_rounds_run: int = 0
    redraft_reason: str = ""
    auto_locked_premises: list[str] = field(default_factory=list)
    missing_premises_summary: list[str] = field(default_factory=list)
    prev_end: str = ""

    # Backward-compatible attribute aliases
    @property
    def original(self) -> str:
        return self.skeleton

    @property
    def masked_original(self) -> str:
        return self.masked_skeleton

    @property
    def best_text(self) -> str:
        return self.candidates[0].unmasked_text if self.candidates else ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BatchDraftItem:
    item_id: str
    skeleton: str
    original: str | None = None
    style: str | None = None
    locked_terms: list[str] | None = None
    must_preserve: list[str] | None = None
    forbidden_terms: list[str] | None = None
    max_words: int | None = None
    prev_paragraph: str | None = None


@dataclass
class BatchDraftResult:
    item_id: str
    style: str
    response: DraftResponse | None = None
    error: str | None = None
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BatchDraftResponse:
    style: str
    results: list[BatchDraftResult] = field(default_factory=list)
    total_items: int = 0
    tier0_items: int = 0
    early_stopped_items: int = 0
    redrafted_items: int = 0
    failed_items: int = 0
    concurrency: int = 1
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# Backward-compatible type alias
RewriteResponse = DraftResponse


def _merge_locked_terms(inline_terms: list[str], extra_terms: list[str] | None) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for raw in [*inline_terms, *(extra_terms or [])]:
        term = raw.strip()
        if term and term not in seen:
            seen.add(term)
            merged.append(term)
    return merged


def _is_pure_prose_term(term: str) -> bool:
    """Return True if `term` contains no LaTeX math, commands, or maskable entities."""
    if not term or "$" in term or "\\" in term:
        return False
    m = mask_text(term, mask_numbers=True, preserve_comments=True)
    return len(m.mapping) == 0


def _split_prose_and_structured_terms(terms: list[str]) -> tuple[list[str], list[str]]:
    """Split terms into pure-prose strings vs math/LaTeX-containing structured items."""
    prose: list[str] = []
    structured: list[str] = []
    for raw in terms:
        t = raw.strip()
        if not t:
            continue
        if _is_pure_prose_term(t):
            prose.append(t)
        else:
            structured.append(t)
    return prose, structured


def _style_sort_key(cand: PassedCandidate) -> tuple[int, float, int, int, bool, int]:
    return (
        cand.fidelity_tier,
        cand.style_penalty,
        cand.adjacent_4gram_repeats,
        len(cand.warnings),
        not cand.is_clean,
        cand.candidate_index,
    )


def _clean_sort_key(cand: PassedCandidate) -> tuple[bool, int, float, int, int]:
    return (
        not cand.is_clean,
        cand.fidelity_tier,
        cand.style_penalty,
        len(cand.warnings),
        cand.candidate_index,
    )


def _check_auto_locked_prose(text: str, terms: list[str]) -> list[str]:
    """Return terms from `terms` missing from prose (equivalence-aware, without altering casing)."""
    if not terms:
        return []
    return [t for t in terms if not is_prose_qualifier_present(t, text, is_clean_prose=False)]


def _identify_gloss_premises(
    items: list[str],
    *,
    original: str | None = None,
    skeleton: str | None = None,
) -> set[str]:
    """Return lowercased premise strings in `items` known to be author term glosses."""
    if not items:
        return set()
    known_glosses: set[str] = set()
    for src in (original, skeleton):
        if src and src.strip():
            for gl in extract_term_glosses(src):
                known_glosses.add(re.sub(r"\s+", " ", gl.gloss.strip()).lower())
    matched: set[str] = set()
    for raw in items:
        norm = re.sub(r"\s+", " ", raw.strip()).lower()
        if not norm:
            continue
        if norm in known_glosses or bool(extract_term_glosses(raw)):
            matched.add(norm)
    return matched


def _check_structured_premises(
    text: str,
    items: list[str],
    *,
    gloss_items_lower: set[str] | None = None,
) -> list[str]:
    """Return structured/math must-preserve items absent from `text`.

    Short non-gloss prose qualifiers (<= 3 words) require exact matching, whereas known
    author term glosses (any length, including `normal (ultraweakly continuous)` or
    `ultraweakly continuous`) and multi-word explanatory clauses (>= 4 alphabetic words)
    also accept smooth appositive rephrasing that preserves their core defining stems
    (and any embedded math entities).
    """
    missing: list[str] = []
    gloss_set = gloss_items_lower or set()
    for item in items:
        item_norm = re.sub(r"\s+", " ", item.strip()).lower()
        is_known_gloss = item_norm in gloss_set
        if _is_pure_prose_term(item):
            if check_forbidden_terms(text, [item]) or is_prose_qualifier_present(
                item, text, is_clean_prose=False
            ):
                continue
            item_words = re.findall(r"[A-Za-z]{2,}", item)
            if (is_known_gloss or len(item_words) >= 4) and is_gloss_preserved_in_prose(item, text):
                continue
            missing.append(item)
        else:
            if _premise_present_in_chunk(item, text):
                continue
            # For glosses containing both math and prose explanation, allow natural
            # rephrasing once all embedded math entities are conserved.
            m_item = mask_text(item, mask_numbers=True, preserve_comments=True)
            item_prose = re.sub(r"<[A-Z]+_[1-9]\d*>", " ", m_item.masked)
            if is_known_gloss or len(re.findall(r"[A-Za-z]{2,}", item_prose)) >= 4:
                m_text = mask_text(text, mask_numbers=True, preserve_comments=True)
                item_math_vals = {
                    raw.strip()
                    for tok, raw in m_item.mapping.items()
                    if tok.startswith(("<MATH_", "<DMATH_"))
                }
                math_ok = all(
                    _premise_present_in_chunk(raw_m, text)
                    for raw_m in item_math_vals
                )
                cand_prose = re.sub(r"<[A-Z]+_[1-9]\d*>", " ", m_text.masked)
                if math_ok and is_gloss_preserved_in_prose(item_prose, cand_prose):
                    continue
            missing.append(item)
    return missing


def _extract_missing_premises_summary(
    candidates: list[PassedCandidate],
    rejected: list[RejectedCandidate],
    mapping: dict[str, str],
    skeleton_for_context: str = "",
) -> list[str]:
    """Extract a deduplicated, actionable list of missing premises for guided redraft."""
    if any(c.fidelity_tier == 0 for c in candidates):
        return []

    items: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        cleaned = val.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            items.append(cleaned)

    def _consume_repair_tags(tags: list[str]) -> None:
        for tag in tags:
            if tag.startswith("missing_placeholders:"):
                payload = tag.split(":", 1)[1]
                for tok in payload.split(","):
                    t = tok.strip()
                    if t:
                        _add(mapping.get(t, t))
            elif tag.startswith("missing_locked_term:"):
                _add(tag.split(":", 1)[1])

    if candidates:
        top = candidates[0]
        _consume_repair_tags(top.repair_needed)
        for alert in top.drift_alerts:
            code = str(alert.get("code", ""))
            severity = str(alert.get("severity", ""))
            if severity != "high" or code not in FIDELITY_BLOCKING_ALERT_CODES:
                continue
            orig_matches = alert.get("original_matches") or []
            if code in (
                "DROPPED_CONDITION",
                "DROPPED_TERM_GLOSS",
                "MISSING_MATH_QUALIFIER",
                "MISSING_LOCKED_TERM",
                "CONCEPT_SUBSTITUTION",
                "SIGN_OR_BOUND_SHIFT",
            ):
                for m in orig_matches:
                    if isinstance(m, str) and m.strip():
                        _add(m)
            elif code in ("QUANTIFIER_SHIFT", "NEGATION_SHIFT"):
                cond_caveat_text = ""
                if skeleton_for_context:
                    m_cc = re.findall(
                        r"(?im)^\s*\[(?:CONDITIONS|CAVEATS)\]\s*\n(.*?)(?=^\s*\[[A-Z][A-Z0-9 _-]*\]|\Z)",
                        skeleton_for_context,
                        flags=re.DOTALL,
                    )
                    cond_caveat_text = "\n".join(m_cc)
                for m in orig_matches:
                    if not isinstance(m, str) or not m.strip():
                        continue
                    ml = m.strip().lower()
                    if ml not in _BARE_FUNCTION_TOKENS or (
                        cond_caveat_text
                        and re.search(rf"\b{re.escape(ml)}\b", cond_caveat_text, re.IGNORECASE)
                    ):
                        _add(m)
    elif rejected:
        _consume_repair_tags(rejected[0].hard_errors)

    return items


def _evaluate_raw_candidates(
    raw_candidates: list[RawCandidate],
    *,
    mask_res: MaskResult,
    clean_skeleton: str,
    reference_text: str,
    style: str,
    profile: StyleProfile,
    explicit_prose_locked: list[str],
    structured_must_preserve: list[str],
    auto_locked_prose: list[str],
    forbidden_terms: list[str],
    max_words: int | None,
    selection_mode: str,
    mask_numbers: bool,
    prev_end: str = "",
    round_index: int = 1,
    index_offset: int = 0,
    rules: ProjectRules | None = None,
    active_locked_predicates: list[dict] | None = None,
) -> tuple[list[PassedCandidate], list[RejectedCandidate]]:
    """Run safe auto-repair, validation, drift & prev_bleed audit, forbidden-term check, and tiering."""
    passed: list[PassedCandidate] = []
    rejected: list[RejectedCandidate] = []
    gloss_must_preserve_lower = _identify_gloss_premises(
        structured_must_preserve,
        original=reference_text,
        skeleton=clean_skeleton,
    )

    for rc in raw_candidates:
        cand_idx = index_offset + rc.index
        adapter_label = rc.adapter_label or style
        repaired_masked, auto_repairs = apply_safe_auto_repairs(
            rc.cleaned_text, mask_res.masked, prev_end=prev_end or None
        )
        report: ValidationReport = validate_candidate(
            mask_res.masked,
            repaired_masked,
            config=profile.validation,
        )
        syntax_issues = detect_placeholder_syntax_issues(repaired_masked, mask_res.masked)
        unmasked = unmask_text(repaired_masked, mask_res.mapping, strict=False)
        restored_text, locked_missing, canon_restores = check_and_restore_locked_terms(
            unmasked, explicit_prose_locked
        )

        missing_proj_pred_terms: list[str] = []
        if active_locked_predicates:
            _, missing_preds = match_locked_predicates(restored_text, active_locked_predicates)
            missing_proj_pred_terms = [
                str(p.get("term", "")).strip()
                for p in missing_preds
                if str(p.get("term", "")).strip()
            ]

        # Combine missing locked terms from explicit prose locks, project predicates, auto-locked prose, & structured must_preserve
        all_locked_missing: list[str] = list(locked_missing)
        seen_missing = {t.lower() for t in all_locked_missing}
        for term in [
            *missing_proj_pred_terms,
            *_check_auto_locked_prose(restored_text, auto_locked_prose),
            *_check_structured_premises(
                restored_text,
                structured_must_preserve,
                gloss_items_lower=gloss_must_preserve_lower,
            ),
        ]:
            if term.lower() not in seen_missing:
                seen_missing.add(term.lower())
                all_locked_missing.append(term)

        forbidden_hits = check_forbidden_terms(restored_text, forbidden_terms)

        # Run lightweight deterministic drift evaluation against reference_text (original or clean_skeleton)
        if restored_text.strip() and "empty_output" not in report.hard_errors:
            drift_alert_objs = evaluate_candidate_drift(
                reference_text,
                restored_text,
                skeleton_text=clean_skeleton,
                locked_terms=explicit_prose_locked,
                rules=rules,
                locked_predicates=active_locked_predicates,
                mask_numbers=mask_numbers,
            )
        else:
            drift_alert_objs = []

        drift_alert_dicts = [asdict(a) for a in drift_alert_objs]
        high_drift_codes = [
            a.code
            for a in drift_alert_objs
            if a.severity == "high" and a.code in FIDELITY_BLOCKING_ALERT_CODES
        ]
        high_drift_count = len(high_drift_codes)
        repair_drift_codes = (
            [c for c in high_drift_codes if c != "MISSING_LOCKED_TERM"]
            if all_locked_missing
            else high_drift_codes
        )

        is_catastrophic, is_clean, repair_needed = classify_candidate_repairability(
            report,
            all_locked_missing,
            syntax_issues,
            high_drift_alerts=repair_drift_codes,
            forbidden_hits=forbidden_hits,
        )
        style_pen, adj_rep, long_par = compute_style_score(
            repaired_masked, restored_text, report, prev_end=prev_end or None
        )

        # Deterministic 5-gram verbatim `prev_bleed` guard (when `### PREV_END` is active)
        has_prev_bleed = False
        if prev_end:
            bleed_ov = count_prev_5gram_overlap(repaired_masked, prev_end, mask_res.masked)
            if bleed_ov >= 4:
                has_prev_bleed = True
                bleed_tag = f"prev_bleed_overlap:{bleed_ov}"
                if bleed_tag not in repair_needed:
                    repair_needed.append(bleed_tag)
                is_clean = False
                style_pen = round(style_pen + 2.0 + 0.15 * bleed_ov, 3)

        has_inert_leak = any(s.startswith("inert_prev_token_leak:") for s in syntax_issues)

        word_budget_exceeded = False
        if max_words is not None and max_words > 0 and report.candidate_word_count > max_words:
            word_budget_exceeded = True
            excess = report.candidate_word_count - max_words
            budget_tag = f"exceeds_max_words:{report.candidate_word_count}>{max_words}"
            if budget_tag not in repair_needed:
                repair_needed.append(budget_tag)
            is_clean = False
            style_pen = round(style_pen + excess * 0.15 + 1.0, 3)

        has_fidelity_defect = (
            bool(report.hard_errors)
            or bool(all_locked_missing)
            or high_drift_count > 0
            or bool(forbidden_hits)
            or has_prev_bleed
            or has_inert_leak
        )
        if has_fidelity_defect:
            fidelity_tier = 2
            needs_redraft = True
        elif syntax_issues or word_budget_exceeded or repair_needed:
            fidelity_tier = 1
            needs_redraft = False
        else:
            fidelity_tier = 0
            needs_redraft = False

        if is_catastrophic or (selection_mode == "clean_first" and not is_clean):
            reject_reasons: list[str] = []
            for err in [*report.hard_errors, *repair_needed]:
                if err not in reject_reasons:
                    reject_reasons.append(err)
            if not reject_reasons:
                reject_reasons.append(f"catastrophic_word_ratio:{report.word_ratio}")
            rejected.append(
                RejectedCandidate(
                    candidate_index=cand_idx,
                    seed=rc.seed,
                    hard_errors=reject_reasons,
                    masked_preview=repaired_masked[:240],
                    adapter_label=adapter_label,
                )
            )
            continue

        diff = compute_diff_summary(clean_skeleton.strip(), restored_text.strip())
        passed.append(
            PassedCandidate(
                candidate_index=cand_idx,
                seed=rc.seed,
                unmasked_text=restored_text,
                masked_text=repaired_masked,
                warnings=report.warnings,
                word_ratio=report.word_ratio,
                diff=diff,
                prose_penalty=report.prose_penalty,
                max_sentence_words=report.max_sentence_words,
                style_penalty=style_pen,
                adjacent_4gram_repeats=adj_rep,
                long_parenthetical_count=long_par,
                is_clean=is_clean,
                needs_repair=not is_clean,
                repair_needed=repair_needed,
                auto_repairs_applied=auto_repairs,
                canonical_restorations=canon_restores,
                adapter_label=adapter_label,
                drift_alerts=drift_alert_dicts,
                high_drift_count=high_drift_count,
                fidelity_tier=fidelity_tier,
                needs_redraft=needs_redraft,
                round_index=round_index,
            )
        )

    return passed, rejected


async def _sample_and_evaluate_round(
    *,
    client: InferenceBackend,
    style: str,
    profile: StyleProfile,
    config: AppConfig,
    clean_skeleton: str,
    reference_text: str,
    mask_res: MaskResult,
    mix_plan: list[tuple[str, int]],
    requested_n: int,
    base_seed: int,
    adaptive_waves: bool,
    wave_size: int,
    dynamic_max_tokens: bool,
    explicit_prose_locked: list[str],
    structured_must_preserve: list[str],
    auto_locked_prose: list[str],
    forbidden_terms: list[str],
    max_words: int | None,
    selection_mode: str,
    mask_numbers: bool,
    prev_end: str = "",
    round_index: int,
    index_offset: int = 0,
    max_concurrent_candidates: int | None = None,
    rules: ProjectRules | None = None,
    active_locked_predicates: list[dict] | None = None,
) -> tuple[list[PassedCandidate], list[RejectedCandidate], bool]:
    """Run one generation + evaluation round (supporting mix_plan, PREV_END, dynamic n_predict, and adaptive waves)."""
    if dynamic_max_tokens:
        if mix_plan:
            style_cap = min(config.get_style(sname).sampling.max_tokens for sname, _ in mix_plan)
        else:
            style_cap = profile.sampling.max_tokens
        max_tokens_override: int | None = compute_dynamic_max_tokens(mask_res.masked, style_cap)
    else:
        max_tokens_override = None

    if mix_plan:
        prompt_by_style = {
            sname: format_completion_prompt(sname, mask_res.masked, prev_end=prev_end or None)
            for sname, _ in mix_plan
        }
        raw_candidates = await generate_mixed_candidates(
            client,
            prompt_by_style,
            config,
            mix_plan,
            base_seed=base_seed,
            max_tokens_override=max_tokens_override,
        )
        passed, rejected = _evaluate_raw_candidates(
            raw_candidates,
            mask_res=mask_res,
            clean_skeleton=clean_skeleton,
            reference_text=reference_text,
            style=style,
            profile=profile,
            explicit_prose_locked=explicit_prose_locked,
            structured_must_preserve=structured_must_preserve,
            auto_locked_prose=auto_locked_prose,
            forbidden_terms=forbidden_terms,
            max_words=max_words,
            selection_mode=selection_mode,
            mask_numbers=mask_numbers,
            prev_end=prev_end,
            round_index=round_index,
            index_offset=index_offset,
            rules=rules,
            active_locked_predicates=active_locked_predicates,
        )
        return passed, rejected, False

    prompt = format_completion_prompt(style, mask_res.masked, prev_end=prev_end or None)
    eff_wave_size = max(1, wave_size)
    chunk_limit = (
        max(1, max_concurrent_candidates)
        if max_concurrent_candidates is not None and max_concurrent_candidates > 0
        else None
    )
    if chunk_limit is not None:
        eff_wave_size = min(eff_wave_size, chunk_limit)

    if adaptive_waves and requested_n > eff_wave_size:
        # Wave 1
        raw_w1 = await call_generate_candidates(
            client,
            prompt,
            profile,
            n=eff_wave_size,
            base_seed=base_seed,
            max_tokens_override=max_tokens_override,
        )
        passed_w1, rejected_w1 = _evaluate_raw_candidates(
            raw_w1,
            mask_res=mask_res,
            clean_skeleton=clean_skeleton,
            reference_text=reference_text,
            style=style,
            profile=profile,
            explicit_prose_locked=explicit_prose_locked,
            structured_must_preserve=structured_must_preserve,
            auto_locked_prose=auto_locked_prose,
            forbidden_terms=forbidden_terms,
            max_words=max_words,
            selection_mode=selection_mode,
            mask_numbers=mask_numbers,
            prev_end=prev_end,
            round_index=round_index,
            index_offset=index_offset,
            rules=rules,
            active_locked_predicates=active_locked_predicates,
        )
        has_fast_winner = any(
            c.fidelity_tier == 0
            and c.style_penalty <= 1.5
            and c.long_parenthetical_count == 0
            for c in passed_w1
        )
        if has_fast_winner:
            return passed_w1, rejected_w1, True

        # Wave 2+: sample remaining candidates in chunks bounded by eff_wave_size
        all_passed: list[PassedCandidate] = list(passed_w1)
        all_rejected: list[RejectedCandidate] = list(rejected_w1)
        sent = eff_wave_size
        while sent < requested_n:
            chunk_n = min(eff_wave_size, requested_n - sent)
            raw_chunk = await call_generate_candidates(
                client,
                prompt,
                profile,
                n=chunk_n,
                base_seed=base_seed + sent,
                max_tokens_override=max_tokens_override,
            )
            p_chunk, r_chunk = _evaluate_raw_candidates(
                raw_chunk,
                mask_res=mask_res,
                clean_skeleton=clean_skeleton,
                reference_text=reference_text,
                style=style,
                profile=profile,
                explicit_prose_locked=explicit_prose_locked,
                structured_must_preserve=structured_must_preserve,
                auto_locked_prose=auto_locked_prose,
                forbidden_terms=forbidden_terms,
                max_words=max_words,
                selection_mode=selection_mode,
                mask_numbers=mask_numbers,
                prev_end=prev_end,
                round_index=round_index,
                index_offset=index_offset + sent,
                rules=rules,
                active_locked_predicates=active_locked_predicates,
            )
            all_passed.extend(p_chunk)
            all_rejected.extend(r_chunk)
            sent += chunk_n
        return all_passed, all_rejected, False

    if chunk_limit is not None and requested_n > chunk_limit:
        all_passed = []
        all_rejected = []
        sent = 0
        while sent < requested_n:
            chunk_n = min(chunk_limit, requested_n - sent)
            raw_chunk = await call_generate_candidates(
                client,
                prompt,
                profile,
                n=chunk_n,
                base_seed=base_seed + sent,
                max_tokens_override=max_tokens_override,
            )
            p_chunk, r_chunk = _evaluate_raw_candidates(
                raw_chunk,
                mask_res=mask_res,
                clean_skeleton=clean_skeleton,
                reference_text=reference_text,
                style=style,
                profile=profile,
                explicit_prose_locked=explicit_prose_locked,
                structured_must_preserve=structured_must_preserve,
                auto_locked_prose=auto_locked_prose,
                forbidden_terms=forbidden_terms,
                max_words=max_words,
                selection_mode=selection_mode,
                mask_numbers=mask_numbers,
                prev_end=prev_end,
                round_index=round_index,
                index_offset=index_offset + sent,
                rules=rules,
                active_locked_predicates=active_locked_predicates,
            )
            all_passed.extend(p_chunk)
            all_rejected.extend(r_chunk)
            sent += chunk_n
        return all_passed, all_rejected, False

    raw_candidates = await call_generate_candidates(
        client,
        prompt,
        profile,
        n=requested_n,
        base_seed=base_seed,
        max_tokens_override=max_tokens_override,
    )
    passed, rejected = _evaluate_raw_candidates(
        raw_candidates,
        mask_res=mask_res,
        clean_skeleton=clean_skeleton,
        reference_text=reference_text,
        style=style,
        profile=profile,
        explicit_prose_locked=explicit_prose_locked,
        structured_must_preserve=structured_must_preserve,
        auto_locked_prose=auto_locked_prose,
        forbidden_terms=forbidden_terms,
        max_words=max_words,
        selection_mode=selection_mode,
        mask_numbers=mask_numbers,
        prev_end=prev_end,
        round_index=round_index,
        index_offset=index_offset,
        rules=rules,
        active_locked_predicates=active_locked_predicates,
    )
    return passed, rejected, False


async def draft_paragraph(
    skeleton: str,
    style: str,
    config: AppConfig,
    *,
    backend: InferenceBackend | None = None,
    n: int | None = None,
    base_seed: int = 42,
    mask_numbers: bool = True,
    locked_terms: list[str] | None = None,
    selection_mode: str = "style_first",
    mix: str | list[tuple[str, int]] | None = None,
    top_k: int | None = None,
    original: str | None = None,
    must_preserve: list[str] | None = None,
    auto_lock_premises: bool = True,
    forbidden_terms: list[str] | None = None,
    max_words: int | None = None,
    adaptive_waves: bool = False,
    wave_size: int = 2,
    auto_redraft: bool = False,
    max_redraft_rounds: int = 1,
    dynamic_max_tokens: bool = True,
    prev_paragraph: str | None = None,
    prune_cut_candidates: bool = False,
    max_concurrent_candidates: int | None = None,
    rules: ProjectRules | None = None,
) -> DraftResponse:
    """Run Extract Weights & Locks -> Auto-Lock Premises -> Inert PREV_END -> Mask -> Best-of-N -> Drift/Bleed Audit -> Fidelity-Tiered Rank -> Optional Guided Auto-Redraft."""
    if selection_mode not in _VALID_SELECTION_MODES:
        valid = ", ".join(sorted(_VALID_SELECTION_MODES))
        raise ValueError(
            f"Unsupported selection_mode '{selection_mode}'. Expected one of: {valid}."
        )

    profile = config.get_style(style)

    # 1. Transparently strip `[weight: ...]` and extract `[[...]]` / `[LOCKED_TERMS]` before masking so zero OOD tokens hit the LoRA
    skeleton_no_weights, _ = extract_skeleton_weights(
        skeleton, drop_cut_candidates=prune_cut_candidates
    )
    clean_skeleton, inline_terms = extract_locked_terms(skeleton_no_weights)
    proj_skel_terms, proj_skel_preds = select_active_project_locks(clean_skeleton, rules)
    all_locked_terms = _merge_locked_terms(inline_terms, [*(locked_terms or []), *proj_skel_terms])
    explicit_prose_locked, explicit_structured_locked = _split_prose_and_structured_terms(
        all_locked_terms
    )
    structured_must_preserve = _merge_locked_terms(explicit_structured_locked, must_preserve)

    reference_text = original.strip() if (original is not None and original.strip()) else clean_skeleton

    # 1a. Optional zero-pollution preceding-paragraph tail (`### PREV_END`, inert unnumbered tokens only)
    prev_end = extract_prev_end(prev_paragraph) if prev_paragraph and prev_paragraph.strip() else ""

    # 1b. Auto-extract mandatory premises from `original or clean_skeleton`; lock prose qualifiers
    # ONLY when they actually appear in `clean_skeleton`.
    auto_locked_prose: list[str] = []
    auto_locked_premises: list[str] = []
    if auto_lock_premises:
        extracted = extract_mandatory_premises(reference_text)
        if isinstance(extracted, dict):
            explicit_low = {t.lower() for t in all_locked_terms}
            raw_prose = [
                q.strip()
                for q in extracted.get("prose_qualifiers", [])
                if isinstance(q, str) and q.strip()
            ]
            # Only enforce prose qualifiers that actually appear in clean_skeleton (equivalence-aware)
            in_skel_prose = [
                q
                for q in raw_prose
                if is_prose_qualifier_present(q, clean_skeleton, is_clean_prose=False)
            ]
            for q in in_skel_prose:
                if q.lower() not in explicit_low:
                    auto_locked_prose.append(q)
                    auto_locked_premises.append(q)
            for key in ("math_conditions", "math_qualifiers"):
                for item in extracted.get(key, []):
                    if (
                        isinstance(item, str)
                        and item.strip()
                        and _premise_present_in_chunk(item, clean_skeleton)
                        and item.strip() not in auto_locked_premises
                    ):
                        auto_locked_premises.append(item.strip())

    clean_forbidden = _merge_locked_terms([], forbidden_terms)

    # 2. Mask LaTeX entities/numbers/comments
    mask_res = mask_text(clean_skeleton, mask_numbers=mask_numbers, preserve_comments=True)

    # 3. Resolve single-adapter vs multi-adapter mix plan
    client = backend or create_backend(config.serving)
    base_n = n if n is not None else profile.sampling.n

    mix_plan: list[tuple[str, int]] = []
    if mix is not None:
        if isinstance(mix, str):
            mix_plan = parse_mix_spec(mix, total_n=base_n)
        else:
            mix_plan = list(mix)
    elif profile.mix_styles:
        mix_plan = list(profile.mix_styles.items())

    requested_n = sum(count for _, count in mix_plan) if mix_plan else base_n

    # 4. Round 1 generation & evaluation
    passed, rejected, early_stopped = await _sample_and_evaluate_round(
        client=client,
        style=style,
        profile=profile,
        config=config,
        clean_skeleton=clean_skeleton,
        reference_text=reference_text,
        mask_res=mask_res,
        mix_plan=mix_plan,
        requested_n=requested_n,
        base_seed=base_seed,
        adaptive_waves=adaptive_waves,
        wave_size=wave_size,
        dynamic_max_tokens=dynamic_max_tokens,
        explicit_prose_locked=explicit_prose_locked,
        structured_must_preserve=structured_must_preserve,
        auto_locked_prose=auto_locked_prose,
        forbidden_terms=clean_forbidden,
        max_words=max_words,
        selection_mode=selection_mode,
        mask_numbers=mask_numbers,
        prev_end=prev_end,
        round_index=1,
        index_offset=0,
        max_concurrent_candidates=max_concurrent_candidates,
        rules=rules,
        active_locked_predicates=proj_skel_preds,
    )

    sort_key = _style_sort_key if selection_mode == "style_first" else _clean_sort_key
    passed.sort(key=sort_key)

    redraft_rounds_run = 0
    redraft_reason = ""
    current_skeleton = clean_skeleton
    round_mappings: dict[int, dict[str, str]] = {1: mask_res.mapping}
    round_skeletons: dict[int, str] = {1: clean_skeleton}
    next_index_offset = requested_n

    def _resolve_active_round_context() -> tuple[dict[str, str], str]:
        r_idx = passed[0].round_index if passed else 1
        return (
            round_mappings.get(r_idx, mask_res.mapping),
            round_skeletons.get(r_idx, clean_skeleton),
        )

    # 5. Optional built-in Guided Auto-Redraft when Round 1 yields 0 Tier-0 candidates
    if auto_redraft and max_redraft_rounds > 0 and not any(c.fidelity_tier == 0 for c in passed):
        if passed:
            reasons_preview = ", ".join(passed[0].repair_needed[:4])
            redraft_reason = f"tier0_count=0 ({reasons_preview})" if reasons_preview else "tier0_count=0"
        else:
            redraft_reason = "tier0_count=0 (all candidates rejected)"

        has_prev_bleed_or_leak = bool(prev_end) and (
            any(
                any(
                    tag.startswith(("inert_prev_token_leak:", "prev_bleed_overlap:"))
                    for tag in c.repair_needed
                )
                for c in passed
            )
            or any(
                INERT_PREV_TOKEN_RE.search(r.raw_text) is not None
                for r in rejected
            )
        )
        redraft_prev_end = "" if has_prev_bleed_or_leak else prev_end
        if has_prev_bleed_or_leak and "prev_end_dropped" not in redraft_reason:
            redraft_reason = f"{redraft_reason}; prev_end_dropped"

        for round_num in range(2, 2 + max_redraft_rounds):
            active_mapping, active_skeleton = _resolve_active_round_context()
            missing_for_round = _extract_missing_premises_summary(
                passed, rejected, active_mapping, active_skeleton
            )
            inlined_skeleton = (
                inline_missing_premises_into_skeleton(current_skeleton, missing_for_round)
                if missing_for_round
                else current_skeleton
            )
            redraft_mask_res = mask_text(
                inlined_skeleton, mask_numbers=mask_numbers, preserve_comments=True
            )
            round_mappings[round_num] = redraft_mask_res.mapping
            round_skeletons[round_num] = inlined_skeleton
            redraft_seed = base_seed + 1000 * (round_num - 1)
            r_passed, r_rejected, _r_early = await _sample_and_evaluate_round(
                client=client,
                style=style,
                profile=profile,
                config=config,
                clean_skeleton=inlined_skeleton,
                reference_text=reference_text,
                mask_res=redraft_mask_res,
                mix_plan=mix_plan,
                requested_n=requested_n,
                base_seed=redraft_seed,
                adaptive_waves=adaptive_waves,
                wave_size=wave_size,
                dynamic_max_tokens=dynamic_max_tokens,
                explicit_prose_locked=explicit_prose_locked,
                structured_must_preserve=structured_must_preserve,
                auto_locked_prose=auto_locked_prose,
                forbidden_terms=clean_forbidden,
                max_words=max_words,
                selection_mode=selection_mode,
                mask_numbers=mask_numbers,
                prev_end=redraft_prev_end,
                round_index=round_num,
                index_offset=next_index_offset,
                max_concurrent_candidates=max_concurrent_candidates,
                rules=rules,
                active_locked_predicates=proj_skel_preds,
            )
            redraft_rounds_run += 1
            next_index_offset += requested_n
            current_skeleton = inlined_skeleton

            passed.extend(r_passed)
            rejected.extend(r_rejected)
            passed.sort(key=sort_key)

            if any(c.fidelity_tier == 0 for c in passed):
                break

    total_passed = len(passed)

    # 6. Deduplicate near-identical candidates by whitespace-normalized unmasked_text,
    # keeping the higher-ranked (cleaner / lower fidelity_tier / lower style_penalty) copy
    dedup_map: dict[str, PassedCandidate] = {}
    for cand in passed:
        key = re.sub(r"\s+", " ", cand.unmasked_text.strip())
        existing = dedup_map.get(key)
        if existing is None or sort_key(cand) < sort_key(existing):
            dedup_map[key] = cand
    passed = list(dedup_map.values())

    # 7. Final rank according to selection_mode
    passed.sort(key=sort_key)

    # 8. Optional top_k truncation
    if top_k is not None and top_k > 0:
        passed = passed[:top_k]

    # 9. Compute summary indices, counts, and remaining missing premises
    clean_count = sum(1 for c in passed if c.is_clean)
    tier0_count = sum(1 for c in passed if c.fidelity_tier == 0)
    repairable_count = sum(1 for c in passed if c.needs_repair)
    if passed:
        best_style_index: int | None = min(
            range(len(passed)),
            key=lambda idx: _style_sort_key(passed[idx]),
        )
    else:
        best_style_index = None
    best_clean_index: int | None = next(
        (idx for idx, c in enumerate(passed) if c.is_clean),
        None,
    )
    final_mapping, final_skeleton = _resolve_active_round_context()
    missing_premises_summary = _extract_missing_premises_summary(
        passed, rejected, final_mapping, final_skeleton
    )

    return DraftResponse(
        style=style,
        skeleton=skeleton,
        masked_skeleton=mask_res.masked,
        placeholder_counts=mask_res.counts,
        requested_n=requested_n,
        passed_count=total_passed,
        rejected_count=len(rejected),
        candidates=passed,
        rejected=rejected,
        selection_mode=selection_mode,
        locked_terms=all_locked_terms,
        clean_count=clean_count,
        repairable_count=repairable_count,
        best_style_index=best_style_index,
        best_clean_index=best_clean_index,
        mix_plan=mix_plan,
        tier0_count=tier0_count,
        early_stopped=early_stopped,
        redraft_rounds_run=redraft_rounds_run,
        redraft_reason=redraft_reason,
        auto_locked_premises=auto_locked_premises,
        missing_premises_summary=missing_premises_summary,
        prev_end=prev_end,
    )


async def redraft_paragraph(
    skeleton: str,
    style: str,
    config: AppConfig,
    *,
    missing_premises: list[str],
    original: str | None = None,
    forbidden_terms: list[str] | None = None,
    locked_terms: list[str] | None = None,
    max_words: int | None = None,
    backend: InferenceBackend | None = None,
    n: int | None = None,
    base_seed: int = 1042,
    mask_numbers: bool = True,
    mix: str | list[tuple[str, int]] | None = None,
    top_k: int | None = None,
    prev_paragraph: str | None = None,
    rules: ProjectRules | None = None,
) -> DraftResponse:
    """Guided premise-preserving redraft ("带必保前提列表的回炉重排").

    Folds `missing_premises` directly into `[POINTS]` via `inline_missing_premises_into_skeleton`
    (zero OOD tags, zero duplicate placeholders), locks pure-prose missing items into
    `locked_terms`, checks all `missing_premises` (including math) via `must_preserve`, and
    runs `draft_paragraph` natively through Comet with an elevated seed so every premise is
    woven naturally into journal prose instead of parenthetical patches.
    """
    cleaned_missing = _merge_locked_terms([], missing_premises)
    skeleton_no_weights, _ = extract_skeleton_weights(skeleton, drop_cut_candidates=False)
    inlined_skeleton = inline_missing_premises_into_skeleton(skeleton_no_weights, cleaned_missing)
    prose_missing, _structured_missing = _split_prose_and_structured_terms(cleaned_missing)
    gloss_premises_lower = _identify_gloss_premises(
        cleaned_missing,
        original=original,
        skeleton=skeleton_no_weights,
    )
    # Lock short verbatim qualifiers (<= 3 words); known author term glosses (any length),
    # multi-word clauses, and equivalence-family qualifiers (`need not`, `trivial center`, etc.)
    # stay enforced via `must_preserve` (`is_prose_qualifier_present`) + drift checks so Comet
    # can weave equivalent phrasings smoothly into prose.
    short_prose_missing = [
        p
        for p in prose_missing
        if len(re.findall(r"[A-Za-z]{2,}", p)) <= 3
        and re.sub(r"\s+", " ", p.strip()).lower() not in gloss_premises_lower
        and not has_prose_qualifier_equivalence_family(p)
    ]
    merged_locked = _merge_locked_terms(list(locked_terms or []), short_prose_missing)

    resp = await draft_paragraph(
        inlined_skeleton,
        style,
        config,
        backend=backend,
        n=n,
        base_seed=base_seed,
        mask_numbers=mask_numbers,
        locked_terms=merged_locked or None,
        selection_mode="style_first",
        mix=mix,
        top_k=top_k,
        original=original,
        must_preserve=cleaned_missing or None,
        auto_lock_premises=True,
        forbidden_terms=forbidden_terms,
        max_words=max_words,
        adaptive_waves=False,
        auto_redraft=False,
        prev_paragraph=prev_paragraph,
        rules=rules,
    )
    resp.redraft_rounds_run = max(1, resp.redraft_rounds_run)
    resp.redraft_reason = (
        f"guided_redraft:{', '.join(cleaned_missing[:5])}"
        if cleaned_missing
        else "guided_redraft"
    )
    for cand in resp.candidates:
        cand.round_index = 2
    return resp


async def draft_batch(
    items: list[BatchDraftItem],
    style: str,
    config: AppConfig,
    *,
    backend: InferenceBackend | None = None,
    n: int | None = None,
    base_seed: int = 42,
    concurrency: int | None = None,
    adaptive_waves: bool = True,
    wave_size: int = 2,
    auto_redraft: bool = True,
    short_prose_threshold: int = 50,
    mask_numbers: bool = True,
    forbidden_terms: list[str] | None = None,
    rules: ProjectRules | None = None,
) -> BatchDraftResponse:
    """Bounded-concurrency batch drafting with slot-aware throttling and adaptive waves.

    Designed for 8 GB VRAM single-GPU setups: computes default concurrency as
    `max(1, config.serving.parallel_slots // wave_size)` so total in-flight candidate
    HTTP requests never exceed `config.serving.parallel_slots` (avoiding 2-slot self-queueing
    timeouts). When an explicit higher `concurrency` is requested, tightens `wave_size`
    automatically to `max(1, parallel_slots // eff_concurrency)` and caps per-item
    in-flight candidates so total in-flight requests stay `<= parallel_slots`. Routes short
    bridge paragraphs (`prose_word_count < short_prose_threshold`) to a single wave
    (`min(base_n, eff_wave_size)`), and isolates per-item exceptions so one failure never
    aborts the batch.
    """
    if concurrency is not None and (isinstance(concurrency, bool) or concurrency <= 0):
        raise ValueError(f"concurrency must be a positive integer, got {concurrency!r}.")

    t0 = time.monotonic()
    parallel_slots = max(1, int(config.serving.parallel_slots))
    eff_wave_size = max(1, wave_size)
    if concurrency is None:
        eff_concurrency = max(1, parallel_slots // eff_wave_size)
    else:
        eff_concurrency = min(concurrency, parallel_slots)
    if eff_concurrency * eff_wave_size > parallel_slots:
        eff_wave_size = max(1, parallel_slots // eff_concurrency)
    max_per_item_candidates = max(1, parallel_slots // eff_concurrency)

    sem = asyncio.Semaphore(eff_concurrency)
    shared_backend = backend or create_backend(config.serving)

    async def _run_one(idx: int, item: BatchDraftItem) -> BatchDraftResult:
        item_style = item.style or style
        item_t0 = time.monotonic()
        async with sem:
            try:
                profile = config.get_style(item_style)
                base_n = n if n is not None else profile.sampling.n
                skel_no_weights, _ = extract_skeleton_weights(
                    item.skeleton, drop_cut_candidates=False
                )
                clean_skel, _ = extract_locked_terms(skel_no_weights)
                masked_skel = mask_text(
                    clean_skel, mask_numbers=mask_numbers, preserve_comments=True
                ).masked
                wc = prose_word_count(masked_skel)
                is_short = wc < short_prose_threshold
                eff_n = min(base_n, eff_wave_size) if is_short else base_n
                item_adaptive = False if is_short else adaptive_waves
                merged_forbidden = _merge_locked_terms(
                    list(forbidden_terms or []), item.forbidden_terms
                )

                resp = await draft_paragraph(
                    item.skeleton,
                    item_style,
                    config,
                    backend=shared_backend,
                    n=eff_n,
                    base_seed=base_seed + idx * 100,
                    mask_numbers=mask_numbers,
                    locked_terms=item.locked_terms,
                    original=item.original,
                    must_preserve=item.must_preserve,
                    forbidden_terms=merged_forbidden or None,
                    max_words=item.max_words,
                    adaptive_waves=item_adaptive,
                    wave_size=eff_wave_size,
                    auto_redraft=auto_redraft,
                    dynamic_max_tokens=True,
                    prev_paragraph=item.prev_paragraph,
                    max_concurrent_candidates=max_per_item_candidates,
                    rules=rules,
                )
                return BatchDraftResult(
                    item_id=item.item_id,
                    style=item_style,
                    response=resp,
                    error=None,
                    elapsed_seconds=round(time.monotonic() - item_t0, 4),
                )
            except Exception as exc:  # noqa: BLE001
                return BatchDraftResult(
                    item_id=item.item_id,
                    style=item_style,
                    response=None,
                    error=f"{type(exc).__name__}: {exc}",
                    elapsed_seconds=round(time.monotonic() - item_t0, 4),
                )

    results = list(await asyncio.gather(*[_run_one(i, item) for i, item in enumerate(items)]))

    failed_items = sum(1 for r in results if r.error is not None or r.response is None)
    tier0_items = sum(
        1 for r in results if r.response is not None and r.response.tier0_count > 0
    )
    early_stopped_items = sum(
        1 for r in results if r.response is not None and r.response.early_stopped
    )
    redrafted_items = sum(
        1 for r in results if r.response is not None and r.response.redraft_rounds_run > 0
    )

    return BatchDraftResponse(
        style=style,
        results=results,
        total_items=len(results),
        tier0_items=tier0_items,
        early_stopped_items=early_stopped_items,
        redrafted_items=redrafted_items,
        failed_items=failed_items,
        concurrency=eff_concurrency,
        elapsed_seconds=round(time.monotonic() - t0, 4),
    )


# Backward-compatible alias
rewrite_paragraph = draft_paragraph



