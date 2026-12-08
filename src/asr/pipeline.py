"""End-to-end deterministic guardrail pipeline: Extract Locks -> Mask -> Best-of-N -> Auto-Repair -> Style-First Rank -> Unmask."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from asr.backend import (
    InferenceBackend,
    create_backend,
    generate_mixed_candidates,
    parse_mix_spec,
)
from asr.config import AppConfig
from asr.diff import DiffSummary, compute_diff_summary
from asr.masker import mask_text, unmask_text
from asr.postprocess import (
    apply_safe_auto_repairs,
    check_and_restore_locked_terms,
    classify_candidate_repairability,
    compute_style_score,
    detect_placeholder_syntax_issues,
    extract_locked_terms,
)
from asr.prompting import format_completion_prompt
from asr.validator import ValidationReport, validate_candidate

_VALID_SELECTION_MODES: frozenset[str] = frozenset({"style_first", "clean_first"})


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
    agent_protocol_reminder: str = (
        "STYLE-FIRST / MINIMAL-SPAN REPAIR: Choose the best journal voice among `candidates` "
        "(ranked by `style_penalty`; inspect `best_style_index` vs `best_clean_index`), keep its "
        "prose rhythm verbatim, apply ONLY surgical minimal-span repairs for any `repair_needed` "
        "items (never rewrite full sentences), then verify fidelity via `asr audit`."
    )
    selection_mode: str = "style_first"
    locked_terms: list[str] = field(default_factory=list)
    clean_count: int = 0
    repairable_count: int = 0
    best_style_index: int | None = None
    best_clean_index: int | None = None
    mix_plan: list[tuple[str, int]] = field(default_factory=list)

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


def _style_sort_key(cand: PassedCandidate) -> tuple[float, int, int, bool, int]:
    return (
        cand.style_penalty,
        cand.adjacent_4gram_repeats,
        len(cand.warnings),
        not cand.is_clean,
        cand.candidate_index,
    )


def _clean_sort_key(cand: PassedCandidate) -> tuple[bool, float, int, int]:
    return (
        not cand.is_clean,
        cand.style_penalty,
        len(cand.warnings),
        cand.candidate_index,
    )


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
) -> DraftResponse:
    """Run Extract Locks -> Mask -> Best-of-N (Single or Mixed) -> Safe Auto-Repair -> Style-First Rank -> Unmask."""
    if selection_mode not in _VALID_SELECTION_MODES:
        valid = ", ".join(sorted(_VALID_SELECTION_MODES))
        raise ValueError(
            f"Unsupported selection_mode '{selection_mode}'. Expected one of: {valid}."
        )

    profile = config.get_style(style)

    # 1. Transparently extract inline `[[...]]` / `[LOCKED_TERMS]` before masking so zero OOD tokens hit the LoRA
    clean_skeleton, inline_terms = extract_locked_terms(skeleton)
    all_locked_terms = _merge_locked_terms(inline_terms, locked_terms)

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

    if mix_plan:
        requested_n = sum(count for _, count in mix_plan)
        prompt_by_style = {
            sname: format_completion_prompt(sname, mask_res.masked)
            for sname, _ in mix_plan
        }
        raw_candidates = await generate_mixed_candidates(
            client,
            prompt_by_style,
            config,
            mix_plan,
            base_seed=base_seed,
        )
    else:
        requested_n = base_n
        prompt = format_completion_prompt(style, mask_res.masked)
        raw_candidates = await client.generate_candidates(
            prompt, profile, n=requested_n, base_seed=base_seed
        )

    passed: list[PassedCandidate] = []
    rejected: list[RejectedCandidate] = []

    # 4. Deterministic safe auto-repair, validation, unmasking, locked-term restoration, and classification
    for rc in raw_candidates:
        adapter_label = rc.adapter_label or style
        repaired_masked, auto_repairs = apply_safe_auto_repairs(
            rc.cleaned_text, mask_res.masked
        )
        report: ValidationReport = validate_candidate(
            mask_res.masked,
            repaired_masked,
            config=profile.validation,
        )
        syntax_issues = detect_placeholder_syntax_issues(repaired_masked, mask_res.masked)
        unmasked = unmask_text(repaired_masked, mask_res.mapping, strict=False)
        restored_text, locked_missing, canon_restores = check_and_restore_locked_terms(
            unmasked, all_locked_terms
        )
        is_catastrophic, is_clean, repair_needed = classify_candidate_repairability(
            report, locked_missing, syntax_issues
        )
        style_pen, adj_rep, long_par = compute_style_score(
            repaired_masked, restored_text, report
        )

        if is_catastrophic or (selection_mode == "clean_first" and not is_clean):
            reject_reasons: list[str] = []
            for err in [*report.hard_errors, *repair_needed]:
                if err not in reject_reasons:
                    reject_reasons.append(err)
            if not reject_reasons:
                reject_reasons.append(f"catastrophic_word_ratio:{report.word_ratio}")
            rejected.append(
                RejectedCandidate(
                    candidate_index=rc.index,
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
                candidate_index=rc.index,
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
            )
        )

    total_passed = len(passed)

    # 5. Deduplicate near-identical candidates by whitespace-normalized unmasked_text,
    # keeping the cleaner / lower style_penalty copy
    dedup_map: dict[str, PassedCandidate] = {}
    for cand in passed:
        key = re.sub(r"\s+", " ", cand.unmasked_text.strip())
        existing = dedup_map.get(key)
        if existing is None or _clean_sort_key(cand) < _clean_sort_key(existing):
            dedup_map[key] = cand
    passed = list(dedup_map.values())

    # 6. Rank candidates according to selection_mode
    if selection_mode == "style_first":
        passed.sort(key=_style_sort_key)
    else:
        passed.sort(key=_clean_sort_key)

    # 7. Optional top_k truncation
    if top_k is not None and top_k > 0:
        passed = passed[:top_k]

    # 8. Compute summary indices and counts
    clean_count = sum(1 for c in passed if c.is_clean)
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
    )


# Backward-compatible alias
rewrite_paragraph = draft_paragraph


