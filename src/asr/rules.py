"""Optional project/group rulebook (`.asr-rules.yaml`) and cross-paragraph `PaperContext`.

Design contract (ASR v4 — Two-Layer Readability Rules):
- Built-in defaults cover strictly universal scientific readability & clarity (no anti-AI
  paranoia, no color-palette policing, no hardcoded single-group notation habits).
- Group-specific or per-paper conventions (e.g. banned phrases like "first"/"new mechanism",
  canonical terminology substitutions, optional uppercase `$n+1$D` or chained-equality caps,
  and whitelisted symbols/acronyms) live in an optional `.asr-rules.yaml` discovered upward
  from the manuscript directory, or passed explicitly via `--rules`.
- `PaperContext` (`paper_context.json` exported by `asr scan-paper --export-context`) carries
  whole-manuscript `known_acronyms`, `defined_symbols`, `approved_rephrases` (from resolved
  vague AI metaphors / unpacked coined compounds), and loaded `ProjectRules` into single-paragraph
  `asr draft`, `asr audit`, and `asr lint` calls.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from asr.masker import PLACEHOLDER_RE, MaskResult, _scan_balanced, mask_text

RULES_FILENAME = ".asr-rules.yaml"

JARGON_CATEGORIES: tuple[str, ...] = (
    "vague_metaphor",
    "unpackable_compound",
    "non_academic_jargon",
    "internal_shorthand",
    "coined_physics_term",
)


DEFAULT_MAIN_SYMBOL_DECAY_WORDS = 250
DEFAULT_MAIN_SYMBOL_DECAY_SECTIONS = 2
DEFAULT_SM_SYMBOL_DECAY_WORDS = 500


@dataclass
class NotationRules:
    """Optional group/project notation toggles (all OFF by default for universal compatibility)."""

    uppercase_dimension_d: bool = False  # Flag lowercase `2d`, `$n+1$d` -> `2D`, `$n+1$D`
    max_chained_equalities: int | None = None  # e.g. 3 -> flag math blocks with >= 4 '=' signs


@dataclass
class ToneRules:
    """Optional reader-tone toggles (defaults allow direct questions in Abstract/Intro only)."""

    allow_questions_in_abstract: bool = True
    allow_questions_in_intro: bool = True
    allow_questions_in_body: bool = False
    allow_questions_in_captions: bool = False


def _parse_positive_int(val: Any, field_name: str) -> int:
    if isinstance(val, (bool, float)):
        raise ValueError(f"`{field_name}` must be an integer >= 1 (got {val!r}).")
    try:
        iv = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`{field_name}` must be an integer >= 1 (got {val!r}).") from exc
    if iv < 1:
        raise ValueError(f"`{field_name}` must be >= 1 (got {iv}).")
    return iv


@dataclass
class SymbolDecayRules:
    """Working-memory symbol decay thresholds for Main Text and SM/Appendix."""

    main_words: int = DEFAULT_MAIN_SYMBOL_DECAY_WORDS
    main_sections: int = DEFAULT_MAIN_SYMBOL_DECAY_SECTIONS
    sm_words: int = DEFAULT_SM_SYMBOL_DECAY_WORDS

    def __post_init__(self) -> None:
        self.main_words = _parse_positive_int(self.main_words, "symbol_decay.main_words")
        self.main_sections = _parse_positive_int(self.main_sections, "symbol_decay.main_sections")
        self.sm_words = _parse_positive_int(self.sm_words, "symbol_decay.sm_words")


def _parse_tone_rules(raw: dict[str, Any]) -> ToneRules:
    rr_raw = raw.get("reader_rules")
    if rr_raw is not None and not isinstance(rr_raw, dict):
        raise ValueError("`reader_rules` must be a mapping.")
    rr_dict = rr_raw if isinstance(rr_raw, dict) else {}

    tr_nested = rr_dict.get("tone_rules")
    if tr_nested is not None and not isinstance(tr_nested, dict):
        raise ValueError("`reader_rules.tone_rules` must be a mapping.")

    tr_top = raw.get("tone_rules")
    if tr_top is not None and not isinstance(tr_top, dict):
        raise ValueError("`tone_rules` must be a mapping.")

    merged_tr: dict[str, Any] = {}
    if isinstance(tr_nested, dict):
        merged_tr.update(tr_nested)
    if isinstance(tr_top, dict):
        merged_tr.update(tr_top)

    defaults = ToneRules()
    return ToneRules(
        allow_questions_in_abstract=bool(
            merged_tr.get("allow_questions_in_abstract", defaults.allow_questions_in_abstract)
        ),
        allow_questions_in_intro=bool(
            merged_tr.get("allow_questions_in_intro", defaults.allow_questions_in_intro)
        ),
        allow_questions_in_body=bool(
            merged_tr.get("allow_questions_in_body", defaults.allow_questions_in_body)
        ),
        allow_questions_in_captions=bool(
            merged_tr.get("allow_questions_in_captions", defaults.allow_questions_in_captions)
        ),
    )


def _parse_symbol_decay(raw: dict[str, Any]) -> SymbolDecayRules:
    rr_raw = raw.get("reader_rules")
    if rr_raw is not None and not isinstance(rr_raw, dict):
        raise ValueError("`reader_rules` must be a mapping.")
    rr_dict = rr_raw if isinstance(rr_raw, dict) else {}

    main_words = DEFAULT_MAIN_SYMBOL_DECAY_WORDS
    main_sections = DEFAULT_MAIN_SYMBOL_DECAY_SECTIONS
    sm_words = DEFAULT_SM_SYMBOL_DECAY_WORDS

    def _apply_decay_mapping(mapping: Any, *, prefix: str) -> None:
        nonlocal main_words, main_sections, sm_words
        if mapping is None:
            return
        if not isinstance(mapping, dict):
            raise ValueError(f"`{prefix}` must be a mapping.")
        if mapping.get("main_words") is not None:
            main_words = _parse_positive_int(mapping["main_words"], f"{prefix}.main_words")
        elif mapping.get("main_symbol_decay_words") is not None:
            main_words = _parse_positive_int(
                mapping["main_symbol_decay_words"], f"{prefix}.main_symbol_decay_words"
            )
        if mapping.get("main_sections") is not None:
            main_sections = _parse_positive_int(mapping["main_sections"], f"{prefix}.main_sections")
        elif mapping.get("main_symbol_decay_sections") is not None:
            main_sections = _parse_positive_int(
                mapping["main_symbol_decay_sections"], f"{prefix}.main_symbol_decay_sections"
            )
        if mapping.get("sm_words") is not None:
            sm_words = _parse_positive_int(mapping["sm_words"], f"{prefix}.sm_words")
        elif mapping.get("sm_symbol_decay_words") is not None:
            sm_words = _parse_positive_int(
                mapping["sm_symbol_decay_words"], f"{prefix}.sm_symbol_decay_words"
            )

    _apply_decay_mapping(rr_dict.get("symbol_decay"), prefix="reader_rules.symbol_decay")
    if rr_dict.get("main_symbol_decay_words") is not None:
        main_words = _parse_positive_int(
            rr_dict["main_symbol_decay_words"], "reader_rules.main_symbol_decay_words"
        )
    if rr_dict.get("main_symbol_decay_sections") is not None:
        main_sections = _parse_positive_int(
            rr_dict["main_symbol_decay_sections"], "reader_rules.main_symbol_decay_sections"
        )
    if rr_dict.get("sm_symbol_decay_words") is not None:
        sm_words = _parse_positive_int(
            rr_dict["sm_symbol_decay_words"], "reader_rules.sm_symbol_decay_words"
        )

    _apply_decay_mapping(raw.get("symbol_decay"), prefix="symbol_decay")
    if raw.get("main_symbol_decay_words") is not None:
        main_words = _parse_positive_int(
            raw["main_symbol_decay_words"], "main_symbol_decay_words"
        )
    if raw.get("main_symbol_decay_sections") is not None:
        main_sections = _parse_positive_int(
            raw["main_symbol_decay_sections"], "main_symbol_decay_sections"
        )
    if raw.get("sm_symbol_decay_words") is not None:
        sm_words = _parse_positive_int(
            raw["sm_symbol_decay_words"], "sm_symbol_decay_words"
        )

    return SymbolDecayRules(
        main_words=main_words,
        main_sections=main_sections,
        sm_words=sm_words,
    )


def _parse_canonical_glossary(raw_cg: Any) -> dict[str, dict[str, Any]]:
    if raw_cg is None:
        return {}
    if not isinstance(raw_cg, dict):
        raise ValueError("`canonical_glossary` must be a mapping (canonical_term: {symbol, aliases}).")

    glossary: dict[str, dict[str, Any]] = {}
    for raw_canon, raw_spec in raw_cg.items():
        canon = str(raw_canon).strip()
        if not canon:
            continue
        symbol: str | None = None
        raw_aliases: list[Any] = []
        if isinstance(raw_spec, dict):
            sym_val = raw_spec.get("symbol")
            if sym_val is not None and str(sym_val).strip():
                symbol = str(sym_val).strip()
            al_val = raw_spec.get("aliases")
            if al_val is None:
                raw_aliases = []
            elif isinstance(al_val, str):
                raw_aliases = [al_val]
            elif isinstance(al_val, list):
                raw_aliases = al_val
            else:
                raise ValueError(
                    f"`canonical_glossary[{canon!r}].aliases` must be a list of strings or a string."
                )
        elif isinstance(raw_spec, list):
            raw_aliases = raw_spec
        elif isinstance(raw_spec, str):
            raw_aliases = [raw_spec]
        elif raw_spec is None:
            raw_aliases = []
        else:
            raise ValueError(
                f"`canonical_glossary[{canon!r}]` must be a mapping, list of aliases, or string."
            )

        aliases: list[str] = []
        seen_aliases: set[str] = set()
        for item in raw_aliases:
            al = str(item).strip()
            if al and al != canon and al not in seen_aliases:
                seen_aliases.add(al)
                aliases.append(al)

        glossary[canon] = {
            "symbol": symbol,
            "aliases": aliases,
        }
    return glossary


def _merge_canonical_glossaries(
    *glossaries: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for cg in glossaries:
        if not cg:
            continue
        for raw_canon, raw_entry in cg.items():
            canon = str(raw_canon).strip()
            if not canon or not isinstance(raw_entry, dict):
                continue
            sym_raw = raw_entry.get("symbol")
            sym = str(sym_raw).strip() if sym_raw is not None and str(sym_raw).strip() else None
            raw_aliases = raw_entry.get("aliases") or []
            if isinstance(raw_aliases, str):
                raw_aliases = [raw_aliases]

            existing = merged.get(canon)
            if existing is None:
                aliases: list[str] = []
                seen: set[str] = set()
                for item in raw_aliases:
                    al = str(item).strip()
                    if al and al != canon and al not in seen:
                        seen.add(al)
                        aliases.append(al)
                merged[canon] = {"symbol": sym, "aliases": aliases}
            else:
                if sym is not None:
                    existing["symbol"] = sym
                seen = set(existing["aliases"])
                for item in raw_aliases:
                    al = str(item).strip()
                    if al and al != canon and al not in seen:
                        seen.add(al)
                        existing["aliases"].append(al)
    return merged


def _populate_aliases_into_preferred(
    target: dict[str, str],
    canonical_glossary: dict[str, dict[str, Any]],
) -> None:
    for canon, entry in canonical_glossary.items():
        if not isinstance(entry, dict):
            continue
        for alias in entry.get("aliases") or ():
            al = str(alias).strip()
            if al and al != canon:
                target.setdefault(al, canon)


def _parse_locked_predicates(raw_lp: Any) -> list[dict[str, Any]]:
    """Parse optional `.asr-rules.yaml` `locked_predicates` into normalized dicts.

    Accepts:
    - A YAML list whose entries are either bare strings (`"factors through"`) or mappings
      (`{"term": "extends uniquely to", "forms": [...], "forbid_substitutes": [...]}`).
    - Or a YAML mapping (`"factors through": ["depends on", "involves"]` or
      `"factors through": {"forms": [...], "forbid_substitutes": [...]}`).
    """
    if raw_lp is None:
        return []

    raw_items: list[dict[str, Any]] = []
    if isinstance(raw_lp, list):
        for idx, item in enumerate(raw_lp):
            if isinstance(item, str):
                term = item.strip()
                if term:
                    raw_items.append({"term": term, "forms": [], "forbid_substitutes": []})
            elif isinstance(item, dict):
                term = str(item.get("term") or "").strip()
                if not term:
                    raise ValueError(
                        f"`locked_predicates[{idx}]` mapping must specify a non-empty `term` string."
                    )
                forms_raw = item.get("forms")
                if forms_raw is None:
                    forms_list: list[Any] = []
                elif isinstance(forms_raw, str):
                    forms_list = [forms_raw]
                elif isinstance(forms_raw, list):
                    forms_list = forms_raw
                else:
                    raise ValueError(
                        f"`locked_predicates[{idx}].forms` must be a list of strings or a string."
                    )
                subs_raw = item.get("forbid_substitutes")
                if subs_raw is None:
                    subs_list: list[Any] = []
                elif isinstance(subs_raw, str):
                    subs_list = [subs_raw]
                elif isinstance(subs_raw, list):
                    subs_list = subs_raw
                else:
                    raise ValueError(
                        f"`locked_predicates[{idx}].forbid_substitutes` must be a list of strings or a string."
                    )
                raw_items.append(
                    {
                        "term": term,
                        "forms": [str(x).strip() for x in forms_list if str(x).strip()],
                        "forbid_substitutes": [str(x).strip() for x in subs_list if str(x).strip()],
                    }
                )
            else:
                raise ValueError(
                    f"`locked_predicates[{idx}]` must be a string or a mapping with `term`."
                )
    elif isinstance(raw_lp, dict):
        for raw_term, raw_spec in raw_lp.items():
            term = str(raw_term).strip()
            if not term:
                continue
            if raw_spec is None:
                raw_items.append({"term": term, "forms": [], "forbid_substitutes": []})
            elif isinstance(raw_spec, str):
                s = raw_spec.strip()
                raw_items.append({"term": term, "forms": [], "forbid_substitutes": [s] if s else []})
            elif isinstance(raw_spec, list):
                raw_items.append(
                    {
                        "term": term,
                        "forms": [],
                        "forbid_substitutes": [str(x).strip() for x in raw_spec if str(x).strip()],
                    }
                )
            elif isinstance(raw_spec, dict):
                forms_raw = raw_spec.get("forms")
                if forms_raw is None:
                    forms_list = []
                elif isinstance(forms_raw, str):
                    forms_list = [forms_raw]
                elif isinstance(forms_raw, list):
                    forms_list = forms_raw
                else:
                    raise ValueError(
                        f"`locked_predicates[{term!r}].forms` must be a list of strings or a string."
                    )
                subs_raw = raw_spec.get("forbid_substitutes")
                if subs_raw is None:
                    subs_list = []
                elif isinstance(subs_raw, str):
                    subs_list = [subs_raw]
                elif isinstance(subs_raw, list):
                    subs_list = subs_raw
                else:
                    raise ValueError(
                        f"`locked_predicates[{term!r}].forbid_substitutes` must be a list of strings or a string."
                    )
                raw_items.append(
                    {
                        "term": term,
                        "forms": [str(x).strip() for x in forms_list if str(x).strip()],
                        "forbid_substitutes": [str(x).strip() for x in subs_list if str(x).strip()],
                    }
                )
            else:
                raise ValueError(
                    f"`locked_predicates[{term!r}]` must be a list, mapping, string, or null."
                )
    else:
        raise ValueError("`locked_predicates` in `.asr-rules.yaml` must be a list or mapping.")

    return _merge_locked_predicates(raw_items)


def _merge_locked_predicates(
    *sources: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge locked_predicates entries deduplicated by lowercase `term`, preserving order."""
    by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for src in sources:
        if not src:
            continue
        for entry in src:
            if isinstance(entry, str):
                term = entry.strip()
                forms_in: list[Any] = []
                subs_in: list[Any] = []
            elif isinstance(entry, dict):
                term = str(entry.get("term") or "").strip()
                forms_in = list(entry.get("forms") or [])
                subs_in = list(entry.get("forbid_substitutes") or [])
            else:
                continue
            if not term:
                continue
            key = term.lower()
            if key not in by_key:
                by_key[key] = {"term": term, "forms": [], "forbid_substitutes": []}
                order.append(key)
            target = by_key[key]
            seen_forms = {f.lower() for f in target["forms"]}
            for raw_f in forms_in:
                f = str(raw_f).strip()
                if f and f.lower() not in seen_forms:
                    seen_forms.add(f.lower())
                    target["forms"].append(f)
            seen_subs = {s.lower() for s in target["forbid_substitutes"]}
            for raw_s in subs_in:
                s = str(raw_s).strip()
                if s and s.lower() not in seen_subs:
                    seen_subs.add(s.lower())
                    target["forbid_substitutes"].append(s)

    return [by_key[k] for k in order]


@dataclass
class ProjectRules:
    """Optional project/group writing rules loaded from `.asr-rules.yaml`."""

    source_path: str | None = None
    banned_phrases: list[str] = field(default_factory=list)
    preferred_terms: dict[str, str] = field(default_factory=dict)  # deprecated/vague -> canonical
    known_acronyms: list[str] = field(default_factory=list)
    known_symbols: list[str] = field(default_factory=list)
    abstract_core_symbols: list[str] = field(default_factory=list)  # compact core symbols explicitly whitelisted in Abstract
    allowed_compounds: list[str] = field(default_factory=list)  # exempt from coined-jargon warnings
    allowed_jargon: list[str] = field(default_factory=list)  # exempt from R12/R13 non-academic jargon & shorthand warnings
    locked_terms: list[str] = field(default_factory=list)  # source-scoped project-wide locked terms
    locked_predicates: list[dict[str, Any]] = field(default_factory=list)  # source-scoped inflection-safe academic predicates
    notation_rules: NotationRules = field(default_factory=NotationRules)
    tone_rules: ToneRules = field(default_factory=ToneRules)
    symbol_decay: SymbolDecayRules = field(default_factory=SymbolDecayRules)
    canonical_glossary: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, source_path: str | None = None) -> ProjectRules:
        if not isinstance(raw, dict):
            raise ValueError("`.asr-rules.yaml` must contain a YAML mapping at top level.")

        nr_raw = raw.get("notation_rules") or {}
        if not isinstance(nr_raw, dict):
            raise ValueError("`notation_rules` in `.asr-rules.yaml` must be a mapping.")
        max_eq = nr_raw.get("max_chained_equalities")
        if max_eq is not None:
            max_eq = int(max_eq)
            if max_eq < 1:
                raise ValueError("`max_chained_equalities` must be >= 1 or null.")
        notation = NotationRules(
            uppercase_dimension_d=bool(
                nr_raw.get("uppercase_dimension_d", nr_raw.get("uppercase_dimension_D", False))
            ),
            max_chained_equalities=max_eq,
        )

        def _str_list(key: str) -> list[str]:
            val = raw.get(key) or []
            if not isinstance(val, list):
                raise ValueError(f"`{key}` in `.asr-rules.yaml` must be a list of strings.")
            return [str(x).strip() for x in val if str(x).strip()]

        pref_raw = raw.get("preferred_terms") or {}
        if not isinstance(pref_raw, dict):
            raise ValueError("`preferred_terms` in `.asr-rules.yaml` must be a mapping (old: new).")
        preferred = {
            str(k).strip(): str(v).strip()
            for k, v in pref_raw.items()
            if str(k).strip() and str(v).strip()
        }

        tone_rules = _parse_tone_rules(raw)
        symbol_decay = _parse_symbol_decay(raw)
        canonical_glossary = _parse_canonical_glossary(raw.get("canonical_glossary"))
        _populate_aliases_into_preferred(preferred, canonical_glossary)
        locked_predicates = _parse_locked_predicates(raw.get("locked_predicates"))

        return cls(
            source_path=source_path,
            banned_phrases=_str_list("banned_phrases"),
            preferred_terms=preferred,
            known_acronyms=_str_list("known_acronyms"),
            known_symbols=_str_list("known_symbols"),
            abstract_core_symbols=list(dict.fromkeys(_str_list("abstract_core_symbols"))),
            allowed_compounds=_str_list("allowed_compounds"),
            allowed_jargon=_str_list("allowed_jargon"),
            locked_terms=list(dict.fromkeys(_str_list("locked_terms"))),
            locked_predicates=locked_predicates,
            notation_rules=notation,
            tone_rules=tone_rules,
            symbol_decay=symbol_decay,
            canonical_glossary=canonical_glossary,
        )


@dataclass
class PaperContext:
    """Lightweight cross-paragraph context exported by `asr scan-paper --export-context`."""

    source_main_tex: str = ""
    known_acronyms: list[str] = field(default_factory=list)
    defined_symbols: list[str] = field(default_factory=list)
    abstract_core_symbols: list[str] = field(default_factory=list)
    approved_rephrases: dict[str, str] = field(default_factory=dict)  # old vague/coined -> concrete
    banned_phrases: list[str] = field(default_factory=list)
    preferred_terms: dict[str, str] = field(default_factory=dict)
    allowed_compounds: list[str] = field(default_factory=list)
    allowed_jargon: list[str] = field(default_factory=list)
    locked_terms: list[str] = field(default_factory=list)
    locked_predicates: list[dict[str, Any]] = field(default_factory=list)
    sm_divergent_symbols: list[str] = field(default_factory=list)
    detected_non_academic_terms: list[str] = field(default_factory=list)
    notation_rules: NotationRules = field(default_factory=NotationRules)
    tone_rules: ToneRules = field(default_factory=ToneRules)
    symbol_decay: SymbolDecayRules = field(default_factory=SymbolDecayRules)
    canonical_glossary: dict[str, dict[str, Any]] = field(default_factory=dict)
    rules_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_project_rules(self) -> ProjectRules:
        merged_pref = dict(self.preferred_terms)
        merged_pref.update(self.approved_rephrases)
        merged_cg = _merge_canonical_glossaries(self.canonical_glossary)
        _populate_aliases_into_preferred(merged_pref, merged_cg)
        return ProjectRules(
            source_path=self.rules_path,
            banned_phrases=list(self.banned_phrases),
            preferred_terms=merged_pref,
            known_acronyms=list(self.known_acronyms),
            known_symbols=list(self.defined_symbols),
            abstract_core_symbols=list(self.abstract_core_symbols),
            allowed_compounds=list(self.allowed_compounds),
            allowed_jargon=list(self.allowed_jargon),
            locked_terms=list(self.locked_terms),
            locked_predicates=_merge_locked_predicates(self.locked_predicates),
            notation_rules=self.notation_rules,
            tone_rules=ToneRules(
                allow_questions_in_abstract=self.tone_rules.allow_questions_in_abstract,
                allow_questions_in_intro=self.tone_rules.allow_questions_in_intro,
                allow_questions_in_body=self.tone_rules.allow_questions_in_body,
                allow_questions_in_captions=self.tone_rules.allow_questions_in_captions,
            ),
            symbol_decay=SymbolDecayRules(
                main_words=self.symbol_decay.main_words,
                main_sections=self.symbol_decay.main_sections,
                sm_words=self.symbol_decay.sm_words,
            ),
            canonical_glossary=merged_cg,
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PaperContext:
        if not isinstance(raw, dict):
            raise ValueError("Paper context JSON must be a JSON object.")
        nr_raw = raw.get("notation_rules") or {}
        max_eq = nr_raw.get("max_chained_equalities") if isinstance(nr_raw, dict) else None
        notation = NotationRules(
            uppercase_dimension_d=bool(
                nr_raw.get("uppercase_dimension_d", nr_raw.get("uppercase_dimension_D", False))
            )
            if isinstance(nr_raw, dict)
            else False,
            max_chained_equalities=int(max_eq) if max_eq is not None else None,
        )
        tone_rules = _parse_tone_rules(raw)
        symbol_decay = _parse_symbol_decay(raw)
        canonical_glossary = _parse_canonical_glossary(raw.get("canonical_glossary"))
        locked_predicates = _parse_locked_predicates(raw.get("locked_predicates"))
        return cls(
            source_main_tex=str(raw.get("source_main_tex") or ""),
            known_acronyms=[str(x).strip() for x in (raw.get("known_acronyms") or []) if str(x).strip()],
            defined_symbols=[str(x).strip() for x in (raw.get("defined_symbols") or []) if str(x).strip()],
            abstract_core_symbols=list(
                dict.fromkeys(
                    str(x).strip() for x in (raw.get("abstract_core_symbols") or []) if str(x).strip()
                )
            ),
            approved_rephrases={
                str(k).strip(): str(v).strip()
                for k, v in (raw.get("approved_rephrases") or {}).items()
                if str(k).strip() and str(v).strip()
            },
            banned_phrases=[str(x).strip() for x in (raw.get("banned_phrases") or []) if str(x).strip()],
            preferred_terms={
                str(k).strip(): str(v).strip()
                for k, v in (raw.get("preferred_terms") or {}).items()
                if str(k).strip() and str(v).strip()
            },
            allowed_compounds=[str(x).strip() for x in (raw.get("allowed_compounds") or []) if str(x).strip()],
            allowed_jargon=[str(x).strip() for x in (raw.get("allowed_jargon") or []) if str(x).strip()],
            locked_terms=list(
                dict.fromkeys(
                    str(x).strip() for x in (raw.get("locked_terms") or []) if str(x).strip()
                )
            ),
            locked_predicates=locked_predicates,
            sm_divergent_symbols=[
                str(x).strip() for x in (raw.get("sm_divergent_symbols") or []) if str(x).strip()
            ],
            detected_non_academic_terms=[
                str(x).strip() for x in (raw.get("detected_non_academic_terms") or []) if str(x).strip()
            ],
            notation_rules=notation,
            tone_rules=tone_rules,
            symbol_decay=symbol_decay,
            canonical_glossary=canonical_glossary,
            rules_path=str(raw["rules_path"]) if raw.get("rules_path") else None,
        )


def find_project_rules(start_dir: Path | str) -> Path | None:
    """Walk upward from `start_dir` to filesystem root looking for `.asr-rules.yaml`."""
    p = Path(start_dir).resolve()
    cur = p.parent if p.is_file() else p
    while True:
        cand = cur / RULES_FILENAME
        if cand.is_file():
            return cand
        parent = cur.parent
        if parent == cur:
            return None
        cur = parent


def load_project_rules(path: Path | str) -> ProjectRules:
    """Load and validate an `.asr-rules.yaml` file."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8-sig")) or {}
    return ProjectRules.from_dict(raw, source_path=str(p.resolve()))


def load_paper_context(path: Path | str) -> PaperContext:
    """Load a `paper_context.json` file exported by `asr scan-paper --export-context`."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    return PaperContext.from_dict(raw)


def save_paper_context(ctx: PaperContext, path: Path | str) -> Path:
    """Persist `PaperContext` as UTF-8 JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ctx.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def merge_rules_and_context(
    *,
    rules: ProjectRules | None = None,
    context: PaperContext | None = None,
    extra_known_acronyms: set[str] | None = None,
) -> tuple[ProjectRules | None, set[str], dict[str, str]]:
    """Combine optional `ProjectRules`, `PaperContext`, and CLI acronym overrides cleanly.

    Returns `(effective_rules, known_acronyms_set, approved_rephrases_map)`.
    """
    if rules is None and context is None:
        return None, set(extra_known_acronyms or ()), {}

    banned: list[str] = []
    pref: dict[str, str] = {}
    acronyms: set[str] = set(extra_known_acronyms or ())
    symbols: list[str] = []
    abstract_core_symbols: list[str] = []
    compounds: list[str] = []
    allowed_jargon: list[str] = []
    locked_terms: list[str] = []
    lp_sources: list[list[dict[str, Any]] | None] = []
    approved: dict[str, str] = {}
    upper_d = False
    max_eq: int | None = None
    src_path: str | None = None

    default_tone = ToneRules()
    tone_kwargs = asdict(default_tone)
    default_decay = SymbolDecayRules()
    decay_kwargs = asdict(default_decay)
    cg_sources: list[dict[str, dict[str, Any]] | None] = []

    if context is not None:
        banned.extend(context.banned_phrases)
        pref.update(context.preferred_terms)
        approved.update(context.preferred_terms)
        approved.update(context.approved_rephrases)
        acronyms.update(context.known_acronyms)
        symbols.extend(context.defined_symbols)
        abstract_core_symbols.extend(context.abstract_core_symbols)
        compounds.extend(context.allowed_compounds)
        allowed_jargon.extend(context.allowed_jargon)
        locked_terms.extend(context.locked_terms)
        lp_sources.append(context.locked_predicates)
        upper_d = upper_d or context.notation_rules.uppercase_dimension_d
        max_eq = context.notation_rules.max_chained_equalities
        src_path = context.rules_path
        for k, v in asdict(context.tone_rules).items():
            if v != getattr(default_tone, k):
                tone_kwargs[k] = v
        for k, v in asdict(context.symbol_decay).items():
            if v != getattr(default_decay, k):
                decay_kwargs[k] = v
        cg_sources.append(context.canonical_glossary)

    if rules is not None:
        banned.extend(rules.banned_phrases)
        pref.update(rules.preferred_terms)
        approved.update(rules.preferred_terms)
        acronyms.update(rules.known_acronyms)
        symbols.extend(rules.known_symbols)
        abstract_core_symbols.extend(rules.abstract_core_symbols)
        compounds.extend(rules.allowed_compounds)
        allowed_jargon.extend(rules.allowed_jargon)
        locked_terms.extend(rules.locked_terms)
        lp_sources.append(rules.locked_predicates)
        upper_d = upper_d or rules.notation_rules.uppercase_dimension_d
        if rules.notation_rules.max_chained_equalities is not None:
            max_eq = rules.notation_rules.max_chained_equalities
        if rules.source_path:
            src_path = rules.source_path
        for k, v in asdict(rules.tone_rules).items():
            if v != getattr(default_tone, k):
                tone_kwargs[k] = v
        for k, v in asdict(rules.symbol_decay).items():
            if v != getattr(default_decay, k):
                decay_kwargs[k] = v
        cg_sources.append(rules.canonical_glossary)

    merged_cg = _merge_canonical_glossaries(*cg_sources)
    merged_lp = _merge_locked_predicates(*lp_sources)
    _populate_aliases_into_preferred(pref, merged_cg)
    _populate_aliases_into_preferred(approved, merged_cg)

    effective = ProjectRules(
        source_path=src_path,
        banned_phrases=list(dict.fromkeys(banned)),
        preferred_terms=pref,
        known_acronyms=sorted(acronyms),
        known_symbols=list(dict.fromkeys(symbols)),
        abstract_core_symbols=list(dict.fromkeys(abstract_core_symbols)),
        allowed_compounds=list(dict.fromkeys(compounds)),
        allowed_jargon=list(dict.fromkeys(allowed_jargon)),
        locked_terms=list(dict.fromkeys(locked_terms)),
        locked_predicates=merged_lp,
        notation_rules=NotationRules(
            uppercase_dimension_d=upper_d,
            max_chained_equalities=max_eq,
        ),
        tone_rules=ToneRules(**tone_kwargs),
        symbol_decay=SymbolDecayRules(**decay_kwargs),
        canonical_glossary=merged_cg,
    )
    return effective, acronyms, approved


# ---------------------------------------------------------------------------
# Shared Coined Compound, Coined Physics Term & Symbol Extraction Helpers
# ---------------------------------------------------------------------------

# Standard physics hyphenated terms exempt from R4 coined-compound & coined-term counting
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
        "infinite-chain",
        "finite-depth",
        "anomaly-free",
    }
)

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


# Curated standard physics phrases exempt from `COINED_PHYSICS_TERM`
STANDARD_PHYSICS_PHRASES: frozenset[str] = frozenset(
    {
        "trivially gapped",
        "non-invertible",
        "non-invertible symmetry",
        "non-invertible symmetries",
        "bond algebra",
        "bond algebras",
        "self-dual",
        "self-duality",
        "modulated symmetry",
        "modulated symmetries",
        "kramers-wannier",
        "kramers-wannier duality",
        "lieb-schultz-mattis",
        "injective mps",
        "'t hooft anomaly",
        "t hooft anomaly",
        "hooft anomaly",
        "string order",
        "string order parameter",
        "split property",
        "parent hamiltonian",
        "parent hamiltonians",
        "unit cell",
        "unit cells",
        "first-order",
        "second-order",
        "short-range",
        "long-range",
        "short-range entangled",
        "long-range entangled",
        "ground state",
        "ground states",
        "excited state",
        "excited states",
        "product state",
        "product states",
        "matrix product",
        "matrix product state",
        "matrix product states",
        "tensor network",
        "tensor networks",
        "topological phase",
        "topological phases",
        "topological order",
        "topological charge",
        "topological charges",
        "anyon fusion",
        "charge fusion",
        "fusion rule",
        "fusion rules",
        "quasiparticle mobility",
        "spin chain",
        "spin chains",
        "spin liquid",
        "spin liquids",
        "quantum phase",
        "quantum phases",
        "phase transition",
        "phase transitions",
        "phase diagram",
        "order parameter",
        "order parameters",
        "correlation length",
        "correlation function",
        "entanglement entropy",
        "energy gap",
        "lowest energy",
        "excitation gap",
        "spectral gap",
        "spin gap",
        "lattice site",
        "lattice sites",
        "lattice model",
        "lattice models",
        "hilbert space",
        "hilbert spaces",
        "fock space",
        "pauli operator",
        "pauli operators",
        "pauli matrix",
        "pauli matrices",
        "local operator",
        "local operators",
        "local hamiltonian",
        "local hamiltonians",
        "local unitary",
        "unitary circuit",
        "unitary circuits",
        "shallow circuit",
        "shallow circuits",
        "finite depth",
        "area law",
        "volume law",
        "power law",
        "algebraic decay",
        "exponential decay",
        "symmetry breaking",
        "symmetry-protected topological",
        "global symmetry",
        "global symmetries",
        "local symmetry",
        "gauge symmetry",
        "gauge theory",
        "gauge theories",
        "gauge field",
        "translation symmetry",
        "reflection symmetry",
        "spatial reflection",
        "time reversal",
        "critical point",
        "critical points",
        "fixed point",
        "fixed points",
        "bond dimension",
        "bond dimensions",
        "finite size",
        "thermodynamic limit",
        "continuum limit",
        "low energy",
        "high energy",
        "zero mode",
        "zero modes",
        "edge mode",
        "edge modes",
        "domain wall",
        "domain walls",
        "quantum hall",
        "fractional quantum hall",
        "chern number",
        "winding number",
        "berry phase",
        "partition function",
        "wave function",
        "wave functions",
        "density matrix",
        "reduced density matrix",
        "expectation value",
        "eigenstate thermalization",
        "free fermion",
        "free fermions",
        "exact diagonalization",
        "renormalization group",
        "conformal field theory",
        "field theory",
        "mean field",
        "perturbation theory",
        "leading order",
        "higher order",
        "boundary condition",
        "boundary conditions",
        "periodic boundary",
        "open boundary",
        "system size",
        "odd prime",
        "even integer",
        "odd integer",
        "abelian group",
        "non-abelian group",
        "dual hamiltonian",
        "dual theory",
        "duality transformation",
        "symplectic form",
        "commutation relation",
        "commutation relations",
        "stabilizer code",
        "stabilizer state",
        "surface code",
        "toric code",
        "cluster state",
        "graph state",
        "quantum circuit",
        "quantum circuits",
        "strange correlator",
        "strange correlators",
        "central charge",
        "scaling dimension",
        "critical exponent",
        "critical exponents",
        "universality class",
        "gapless phase",
        "gapped phase",
        "gapped phases",
        "symmetry defect",
        "symmetry defects",
        "twist defect",
        "twist defects",
        "anomaly inflow",
        "mixed anomaly",
        "projective representation",
        "tensor product",
        "direct sum",
        "inner product",
        "basis state",
        "basis states",
        "local term",
        "local terms",
        "interaction term",
        "interaction terms",
        "coupling constant",
        "coupling strength",
        "magnetic field",
        "transverse field",
        "ising model",
        "heisenberg model",
        "hubbard model",
        "kitaev model",
        "bare hamiltonian",
        "bare coupling",
        "bare mass",
        "bare operator",
        "bare parameter",
        "spatial support",
        "half chain",
        "infinite chain",
        "finite chain",
        "infinite volume",
        "quantum state",
        "quantum states",
        "pure state",
        "mixed state",
        "steady state",
        "thermal state",
        "else-nayak index",
        "ising chain",
        "ising chains",
        "qubit chain",
        "qubit chains",
        "qudit chain",
        "qudit chains",
        "pauli stabilizer",
        "pauli stabilizers",
        "pauli string",
        "pauli strings",
        "pauli product",
        "pauli products",
        "arf invariant",
        "arf invariants",
        "unit translation",
        "lattice translation",
        "cellular automaton",
        "cellular automata",
        "clifford circuit",
        "clifford circuits",
        "clifford gate",
        "clifford gates",
        "spin flip",
        "spin flips",
        "finite ring",
        "finite rings",
        "unique gapped",
        "unique ground",
        "gapped ground",
        "gapped symmetric",
        "symmetric ground",
        "spatially modulated",
        "stabilizer states",
        "stabilizer codes",
        "symmetry group",
        "symmetry groups",
        "symmetry operator",
        "symmetry operators",
        "symmetry sector",
        "symmetry sectors",
        "symmetric operator",
        "symmetric operators",
        "translation invariant",
        "inversion symmetry",
        "charge conservation",
        "dipole conservation",
        "subsystem symmetry",
        "subsystem symmetries",
        "multipole symmetry",
        "multipole symmetries",
        "dual lattice",
        "dual chain",
        "bond operator",
        "bond operators",
        "bond subalgebra",
        "fermion parity",
        "bosonic system",
        "bosonic systems",
        "fermionic system",
        "fermionic systems",
        "spin model",
        "spin models",
        "ising symmetry",
        "dual symmetry",
        "bulk gap",
        "flux insertion",
        "twist operator",
        "twist operators",
        "boundary anomaly",
        "self-dual hamiltonian",
        "self-dual hamiltonians",
        "laurent polynomial",
        "laurent polynomials",
        "quotient ring",
        "quotient rings",
        "gauss sum",
        "gauss sums",
        "quadratic refinement",
        "quadratic refinements",
        "symplectic pairing",
        "irreducible factor",
        "irreducible factors",
        "repeated factor",
        "repeated factors",
        "type-i",
        "self-reciprocal",
    }
)

_HEADING_STRIP_RE = re.compile(
    r"\\(?:letterhead|section|subsection|subsubsection|paragraph|title)\*?\s*\{[^{}]*\}(?:\s*\{[^{}]*\})?"
)
_EMPH_OR_QUOTE_RE = re.compile(
    r"\\emph\{([^{}]{2,80})\}|``([^'']{2,80})''"
)
_EMPH_STRUCTURAL_PREFIX_RE = re.compile(
    r"^(?:step|stage|case|part|claim|fact|proof|note|remark|example|property|condition|item|check)\b",
    re.IGNORECASE,
)
_COINED_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "nor", "for", "of", "in", "on", "at", "to",
        "from", "by", "with", "as", "into", "onto", "upon", "over", "under", "between",
        "among", "through", "across", "around", "about", "against", "without", "within",
        "during", "before", "after", "above", "below", "near", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did", "can", "could",
        "may", "might", "will", "would", "shall", "should", "must", "this", "that", "these",
        "those", "such", "each", "every", "all", "any", "some", "many", "few", "more",
        "most", "less", "least", "several", "various", "certain", "other", "another",
        "same", "different", "similar", "new", "old", "large", "small", "high", "low",
        "first", "second", "third", "last", "next", "previous", "following", "main",
        "only", "also", "even", "still", "just", "very", "well", "not", "no", "none",
        "here", "there", "then", "thus", "hence", "therefore", "however", "moreover",
        "where", "when", "while", "whereas", "although", "though", "because", "since",
        "if", "unless", "until", "whether", "which", "who", "whom", "whose", "what",
        "its", "their", "our", "your", "his", "her", "it", "they", "we", "you", "one",
        "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "ph", "fig", "eq", "ref", "sec", "app", "tab", "table", "figure", "section",
        "equation", "appendix", "theorem", "lemma", "proposition", "corollary", "remark",
        "show", "shows", "shown", "find", "finds", "found", "use", "uses", "used", "using",
        "consider", "considers", "considered", "define", "defines", "defined", "obtain",
        "obtains", "obtained", "give", "gives", "given", "take", "takes", "taken", "make",
        "makes", "made", "study", "studies", "studied", "analyze", "analyzes", "analyzed",
        "observe", "observes", "observed", "yield", "yields", "preserve", "preserves",
        "change", "changes", "describe", "describes", "combine", "combines", "apply",
        "applies", "applied", "follow", "follows", "remain", "remains", "hold", "holds",
        "appear", "appears", "exist", "exists", "contain", "contains", "require", "requires",
        "depend", "depends", "arise", "arises", "lead", "leads", "prove", "proves",
        "proved", "proven", "note", "notes", "noted", "see", "called", "termed", "known",
        "particular", "example", "instance", "general", "contrast", "fact", "principle",
        "addition", "turn", "case", "cases", "way", "ways", "part", "parts", "hand",
        "both", "either", "neither", "respectively", "specifically", "explicitly",
        "directly", "previously", "similarly", "accordingly", "consequently", "furthermore",
        "more", "work", "paper", "result", "results", "model", "models", "system",
        "systems", "data", "set", "sets", "form", "forms", "type", "types", "kind",
        "level", "number", "numbers", "value", "values",
        "rather", "than", "via", "out", "off", "back", "away",
        "rules", "rule", "omits", "omit", "omitted",
        "reduce", "reduces", "reduced", "reducing",
        "satisfy", "satisfies", "satisfied",
        "acquire", "acquires", "acquired",
        "contribute", "contributes", "contributing",
        "including", "include", "includes", "included",
        "cancel", "cancels", "canceled", "cancelled",
        "mod", "singling", "single",
        "drop", "drops", "dropped", "dropping",
        "pairs", "pair", "clusters", "cluster", "sites", "site", "terms", "term",
        "maps", "map", "mapped", "mapping",
        "acts", "act", "acting",
        "fixes", "fix", "fixed",
        "breaks", "break", "broken",
        "shifts", "shift",
        "splits", "split",
        "commute", "commutes", "commuting",
        "vanish", "vanishes", "vanishing",
        "allow", "allows", "allowed",
        "forbid", "forbids", "forbidden",
        "ensure", "ensures", "enforce", "enforces",
        "imply", "implies", "implied",
        "correspond", "corresponds",
        "restrict", "restricts", "restricted",
        "extend", "extends", "extended",
        "replace", "replaces", "replaced",
        "generalize", "generalizes", "generalized",
        "produce", "produces", "produced",
        "generate", "generates", "generated",
        "induce", "induces", "induced",
        "exhibit", "exhibits", "exhibited",
        "admit", "admits", "admitted",
        "respect", "respects", "respected",
        "violate", "violates", "violated",
        "realize", "realizes", "realized",
        "denote", "denotes", "denoted",
        "represent", "represents", "represented",
        "construct", "constructs", "constructed",
        "select", "selects", "selected",
        "choose", "chooses", "chosen",
        "compute", "computes", "computed",
        "evaluate", "evaluates", "evaluated",
        "measure", "measures", "measured",
        "test", "tests", "tested",
    }
)
_GENERIC_EMPH_PHRASES: frozenset[str] = frozenset(
    {
        "in particular",
        "for example",
        "for instance",
        "at least",
        "at most",
        "if and only if",
        "as well as",
        "on the other hand",
        "in general",
        "in fact",
        "in contrast",
        "in principle",
        "a priori",
        "et al",
        "any single",
        "every single",
        "not only",
        "even if",
        "only if",
        "such that",
        "so that",
        "more generally",
        "strictly speaking",
        "up to",
    }
)


def _normalize_physics_phrase(raw: str) -> str:
    s = raw.strip().lower()
    s = s.replace("--", "-").replace("—", "-").replace("–", "-")
    s = re.sub(r"\s+", " ", s)
    return s


def _is_exempt_physics_term(
    norm: str,
    *,
    allowed_compounds: set[str] | None = None,
    allowed_jargon: set[str] | None = None,
) -> bool:
    if not norm:
        return True
    extra_cmp = {_normalize_physics_phrase(x) for x in (allowed_compounds or set()) if x.strip()}
    extra_jarg = {_normalize_physics_phrase(x) for x in (allowed_jargon or set()) if x.strip()}
    candidates = {norm}
    if norm.endswith("ies") and len(norm) > 4:
        candidates.add(norm[:-3] + "y")
    elif norm.endswith("s") and not norm.endswith("ss") and len(norm) > 3:
        candidates.add(norm[:-1])

    for cand in candidates:
        if (
            cand in STANDARD_PHYSICS_PHRASES
            or cand in STANDARD_HYPHEN_TERMS
            or cand in _EXTRA_STANDARD_MATH_HYPHENS
            or cand in extra_cmp
            or cand in extra_jarg
            or _STANDARD_COUNT_COMPOUND_RE.match(cand)
        ):
            return True
    return False


def detect_coined_physics_terms(
    text: str,
    *,
    is_raw_latex: bool = True,
    allowed_compounds: set[str] | None = None,
    allowed_jargon: set[str] | None = None,
    min_repeats: int = 2,
    mask_res: MaskResult | None = None,
) -> list[dict[str, Any]]:
    """Detect candidate non-standard coined physics terms (`COINED_PHYSICS_TERM`).

    Extracts:
    1. `\\emph{...}` and `` ``...'' `` 2--4 word phrases (plus coined hyphenated
       compounds inside emphasis/quotes), ignoring section headings (`\\letterhead`,
       `\\section`, etc.) and pure math spans.
    2. Repeated (`>= min_repeats`) non-standard hyphenated compounds (`find_coined_compounds`)
       and repeated (`>= min_repeats`) adjacent two-word physics modifiers (`edge twist`,
       `raw duality`, `boundary choice`, etc.).

    Exempts `STANDARD_PHYSICS_PHRASES`, `STANDARD_HYPHEN_TERMS`, `_EXTRA_STANDARD_MATH_HYPHENS`,
    `allowed_compounds`, and `allowed_jargon`.
    """
    if mask_res is not None:
        masked_no_cmt = re.sub(r"<COMMENT_[1-9]\d*>", "", mask_res.masked)
        masked = _HEADING_STRIP_RE.sub(" ", masked_no_cmt)
    else:
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = _HEADING_STRIP_RE.sub(" ", cleaned)
        if is_raw_latex:
            mres = mask_text(cleaned, mask_numbers=True, preserve_comments=False)
            masked = mres.masked
        else:
            masked = cleaned

    findings_by_norm: dict[str, dict[str, Any]] = {}

    # 1. Explicit \emph{...} and ``...'' phrases
    for m in _EMPH_OR_QUOTE_RE.finditer(masked):
        raw_inner = (m.group(1) or m.group(2) or "").strip()
        if not raw_inner:
            continue
        inner_no_ph = PLACEHOLDER_RE.sub(" ", raw_inner)
        inner_no_ph = re.sub(r"\\[A-Za-z]+\*?", " ", inner_no_ph)
        tokens = re.findall(r"[A-Za-z][A-Za-z'-]*", inner_no_ph)
        if not tokens:
            continue
        # Allow 1-token coined hyphenated compounds inside \emph{}, or 2-4 word phrases
        is_hyphen = len(tokens) == 1 and "-" in tokens[0] and len(tokens[0]) > 4
        if not is_hyphen and not (2 <= len(tokens) <= 4):
            continue
        surface = " ".join(tokens)
        norm = _normalize_physics_phrase(surface)
        if norm in _GENERIC_EMPH_PHRASES or _EMPH_STRUCTURAL_PREFIX_RE.match(norm):
            continue
        if all(t.lower() in _COINED_STOPWORDS for t in tokens):
            continue
        if _is_exempt_physics_term(
            norm, allowed_compounds=allowed_compounds, allowed_jargon=allowed_jargon
        ):
            continue
        rec = findings_by_norm.get(norm)
        if rec is None:
            findings_by_norm[norm] = {
                "term": surface,
                "normalized": norm,
                "kind": "emphasized",
                "count": 1,
            }
        else:
            rec["count"] += 1

    # Strip remaining formatting macros and residual LaTeX control sequences for plain prose scan
    prose_plain = re.sub(r"\\(?:emph|textbf|textit|textrm|textsl|textsc)\{([^{}]*)\}", r"\1", masked)
    prose_plain = re.sub(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?", " ", prose_plain)
    prose_plain = re.sub(r"\\[A-Za-z]+\*?", " ", prose_plain)
    prose_plain = prose_plain.replace("``", " ").replace("''", " ")
    prose_no_ph = PLACEHOLDER_RE.sub(" PH ", prose_plain)

    # 2. Repeated non-standard hyphenated compounds
    cmp_hits = find_coined_compounds(prose_no_ph, allowed_compounds=allowed_compounds)
    cmp_counts: Counter[str] = Counter()
    cmp_surface: dict[str, str] = {}
    for tok in cmp_hits:
        norm = _normalize_physics_phrase(tok)
        if _is_exempt_physics_term(
            norm, allowed_compounds=allowed_compounds, allowed_jargon=allowed_jargon
        ):
            continue
        cmp_counts[norm] += 1
        cmp_surface.setdefault(norm, tok)

    for norm, cnt in cmp_counts.items():
        if cnt >= min_repeats:
            if norm in findings_by_norm:
                findings_by_norm[norm]["count"] = max(findings_by_norm[norm]["count"], cnt)
            else:
                findings_by_norm[norm] = {
                    "term": cmp_surface[norm],
                    "normalized": norm,
                    "kind": "repeated_compound",
                    "count": cnt,
                }

    # 3. Repeated adjacent two-word physics modifiers (within same clause, whitespace-only separator)
    # Scan word tokens sequentially so overlapping pairs (e.g. "preserve boundary choice") are never skipped.
    bigram_counts: Counter[str] = Counter()
    bigram_surface: dict[str, str] = {}
    word_spans = list(re.finditer(r"(?<![A-Za-z-])[A-Za-z]{3,}(?![A-Za-z-])", prose_no_ph))
    for idx in range(len(word_spans) - 1):
        m1, m2 = word_spans[idx], word_spans[idx + 1]
        gap = prose_no_ph[m1.end() : m2.start()]
        if not gap or not gap.isspace():
            continue
        w1, w2 = m1.group(0), m2.group(0)
        l1, l2 = w1.lower(), w2.lower()
        if l1 in _COINED_STOPWORDS or l2 in _COINED_STOPWORDS:
            continue
        # Skip all-uppercase acronyms or TitleCase proper nouns (author names / section headers)
        if w1.isupper() or w2.isupper():
            continue
        if w1[0].isupper() and w2[0].isupper():
            continue
        # Skip common -ly adverbs modifying another word (e.g. "physically realized")
        if l1.endswith("ly") and l1 not in {"only"}:
            continue
        norm = f"{l1} {l2}"
        if _is_exempt_physics_term(
            norm, allowed_compounds=allowed_compounds, allowed_jargon=allowed_jargon
        ):
            continue
        bigram_counts[norm] += 1
        bigram_surface.setdefault(norm, f"{w1} {w2}")

    for norm, cnt in bigram_counts.items():
        if cnt >= min_repeats:
            if norm in findings_by_norm:
                findings_by_norm[norm]["count"] = max(findings_by_norm[norm]["count"], cnt)
            else:
                findings_by_norm[norm] = {
                    "term": bigram_surface[norm],
                    "normalized": norm,
                    "kind": "repeated_bigram",
                    "count": cnt,
                }

    return list(findings_by_norm.values())


# ---------------------------------------------------------------------------
# Shared Greek / Local Symbol Extraction & Abstract Symbol Budget Helpers
# ---------------------------------------------------------------------------

TRACKED_GREEK_MACROS: frozenset[str] = frozenset(
    {
        "\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\varepsilon", "\\zeta",
        "\\eta", "\\theta", "\\vartheta", "\\kappa", "\\lambda", "\\mu", "\\nu", "\\xi",
        "\\rho", "\\sigma", "\\tau", "\\upsilon", "\\phi", "\\varphi", "\\chi", "\\psi",
        "\\omega", "\\Gamma", "\\Delta", "\\Theta", "\\Lambda", "\\Xi", "\\Pi", "\\Sigma",
        "\\Phi", "\\Psi", "\\Omega",
    }
)

_STD_MATH_IGNORE: frozenset[str] = frozenset(
    {
        "\\sum", "\\prod", "\\int", "\\oint", "\\lim", "\\max", "\\min", "\\sup", "\\inf",
        "\\sin", "\\cos", "\\tan", "\\exp", "\\log", "\\ln", "\\det", "\\dim", "\\ker",
        "\\gcd", "\\deg", "\\arg", "\\bmod", "\\pmod", "\\mod", "\\hom", "\\rank", "\\tr",
        "\\Tr", "\\Re", "\\Im", "\\operatorname", "\\mathrm", "\\mathbf", "\\mathit",
        "\\mathsf", "\\mathtt", "\\mathbb", "\\mathcal", "\\mathfrak", "\\mathscr",
        "\\text", "\\textrm", "\\textbf", "\\textit", "\\mbox", "\\hbox", "\\emph",
        "\\frac", "\\dfrac", "\\tfrac", "\\sqrt", "\\left", "\\right", "\\big", "\\Big",
        "\\bigg", "\\Bigg", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\cdot", "\\cdots",
        "\\ldots", "\\dots", "\\times", "\\otimes", "\\oplus", "\\bigoplus", "\\bigotimes",
        "\\circ", "\\star", "\\ast", "\\pm", "\\mp", "\\le", "\\leq", "\\ge", "\\geq",
        "\\ll", "\\gg", "\\neq", "\\ne", "\\approx", "\\sim", "\\simeq", "\\cong",
        "\\equiv", "\\propto", "\\subset", "\\subseteq", "\\supset", "\\in", "\\notin",
        "\\to", "\\mapsto", "\\rightarrow", "\\leftarrow", "\\leftrightarrow", "\\Rightarrow",
        "\\Leftarrow", "\\Leftrightarrow", "\\implies", "\\iff", "\\forall", "\\exists",
        "\\partial", "\\nabla", "\\infty", "\\emptyset", "\\varnothing", "\\dagger",
        "\\mid", "\\parallel", "\\perp", "\\angle", "\\bar", "\\overline", "\\hat",
        "\\widehat", "\\tilde", "\\widetilde", "\\vec", "\\dot", "\\ddot", "\\check",
        "\\acute", "\\grave", "\\breve", "\\quad", "\\qquad", "\\,", "\\;", "\\:", "\\!",
        "\\begin", "\\end", "\\label", "\\eqref", "\\ref", "\\cite", "\\nonumber", "\\notag",
        "\\tag", "\\phantom", "\\underbrace", "\\overbrace", "\\overset", "\\underset",
        "\\stackrel", "\\binom", "\\choose", "\\pi", "\\ell", "\\mathrm{i}", "\\mathrm{d}",
        "\\mathrm{e}", "\\mathrm{id}",
        "\\colon", "\\coloneqq", "\\eqqcolon", "\\triangleq",
        "\\langle", "\\rangle", "\\lvert", "\\rvert", "\\lVert", "\\rVert",
        "\\lfloor", "\\rfloor", "\\lceil", "\\rceil", "\\bra", "\\ket", "\\braket",
        "\\lesssim", "\\gtrsim", "\\lessapprox", "\\gtrapprox", "\\nless", "\\ngtr",
        "\\asymp", "\\doteq", "\\nmid", "\\setminus", "\\cup", "\\cap", "\\sqcup",
        "\\wedge", "\\vee", "\\neg", "\\lnot", "\\hookrightarrow", "\\twoheadrightarrow",
        "\\xrightarrow", "\\xleftarrow", "\\impliedby", "\\longmapsto", "\\longrightarrow",
        "\\longleftarrow", "\\longleftrightarrow", "\\Longrightarrow", "\\Longleftarrow",
        "\\Longleftrightarrow", "\\bigm", "\\Bigm", "\\biggm", "\\Biggm", "\\middle",
        "\\vdots", "\\ddots", "\\prime", "\\limits", "\\nolimits", "\\displaystyle",
        "\\textstyle", "\\scriptstyle", "\\scriptscriptstyle", "\\enspace", "\\thinspace",
        "\\hspace", "\\vspace", "\\textnormal", "\\textup", "\\textsf", "\\texttt",
        "\\boldsymbol", "\\bm", "\\mathbbm",
    }
)

_ACCENT_WRAP_RE = re.compile(
    r"\\(?:tilde|widetilde|hat|widehat|bar|overline|vec|dot|ddot|check)\s*\{([^{}]+)\}"
)
_LOCAL_GREEK_SUB_RE = re.compile(
    r"((?:\\(?:tilde|widetilde|hat|widehat|bar|overline)\s*\{)?\\(?:"
    + "|".join(g.lstrip("\\") for g in sorted(TRACKED_GREEK_MACROS))
    + r")\}?(?:_\{[^{}]+\}|_[A-Za-z0-9*]|'\*|\^\*|\^\{[^{}]*\})*)"
)
_LOCAL_LATIN_SUB_RE = re.compile(
    r"(?<![A-Za-z\\])([A-Za-z](?:_\{[^{}]+\}|_[A-Za-z0-9*])(?:\^\*|\^\{[^{}]*\})*)"
)
_DUMMY_INDEX_RE = re.compile(
    r"\\(?:sum|prod|bigoplus|bigotimes|bigcup|bigcap)_\{?\s*([a-zA-Z])(?:\b|[=\\,\s])"
)


def _strip_math_delimiters(raw: str) -> str:
    s = raw.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        return s[2:-2]
    if s.startswith("\\[") and s.endswith("\\]") and len(s) >= 4:
        return s[2:-2]
    if s.startswith("\\(") and s.endswith("\\)") and len(s) >= 4:
        return s[2:-2]
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        return s[1:-1]
    return s


def _symbol_base_stem(tok: str) -> str:
    """Collapse indexed/decorated symbol variants to a canonical base stem (`H_0` -> `H`, `\\tilde{\\alpha}_R` -> `\\alpha`)."""
    s = tok.strip()
    # Unwrap accents like \tilde{\alpha}_R -> \alpha_R
    for _ in range(2):
        s = _ACCENT_WRAP_RE.sub(r"\1", s)
    # Strip trailing subscripts / superscripts / primes / call args
    s = re.sub(r"(?:_\{[^{}]*\}|_[A-Za-z0-9*]+|\^\{[^{}]*\}|\^[A-Za-z0-9*]+|'+)+$", "", s)
    # Handle decorated font commands like \mathcal{Q}_0 -> \mathcal{Q}
    fm = re.match(r"^(\\(?:mathbb|mathcal|mathfrak)\{[^{}]+\})", s)
    if fm:
        return fm.group(1)
    # Handle Greek macro with trailing artifacts
    gm = re.match(r"^(\\[A-Za-z]+)", s)
    if gm:
        return gm.group(1)
    return s.strip()


symbol_base_stem = _symbol_base_stem


def extract_local_symbol_tokens(
    raw_math_items: list[str],
    *,
    known_symbols: set[str] | None = None,
) -> list[str]:
    """Extract tracked Greek, decorated, custom-macro, and subscripted/uppercase local symbols."""
    known_exact = {k.strip() for k in (known_symbols or set()) if k.strip()}
    tokens: list[str] = []

    for raw in raw_math_items:
        inner = _strip_math_delimiters(raw)
        inner = re.sub(r"\\label\{[^}]*\}", " ", inner)
        inner = re.sub(r"\\(?:text|textrm|textbf|textit|mbox)\{[^{}]*\}", " ", inner)
        dummies = set(_DUMMY_INDEX_RE.findall(inner))

        # 1. Decorated font symbols (\mathcal{Q}, \mathbb{Z}, \mathfrak{g})
        font_re = re.compile(r"(\\(?:mathbb|mathcal|mathfrak)\s*(?:\{[^{}]{1,12}\}|[A-Za-z])(?:_\{[^{}]+\}|_[A-Za-z0-9*])?)")
        for fm in font_re.finditer(inner):
            tok = re.sub(r"\s+", "", fm.group(1))
            if tok not in known_exact:
                tokens.append(tok)

        # 2. Greek letters with optional accent/subscript/superscript (\rho_*, \tilde{\alpha}_R)
        for gm in _LOCAL_GREEK_SUB_RE.finditer(inner):
            tok = re.sub(r"\s+", "", gm.group(1))
            # Skip bare difference-operator `\Delta` directly prefixing another symbol (e.g. `\Delta E_{10}`, `\Delta S`)
            if tok == "\\Delta":
                after_delta = inner[gm.end() :].lstrip()
                if re.match(
                    r"^(?:[A-Za-z](?:_|\^|\b)|\\(?:mathcal|mathfrak|tilde|widetilde|hat|widehat|bar|overline)\b)",
                    after_delta,
                ):
                    continue
            if tok not in known_exact:
                tokens.append(tok)

        # 3. Subscripted Latin symbols (q_T, V_R, H_0, Z_j) after removing font/Greek spans
        rem = font_re.sub(" ", inner)
        rem = _LOCAL_GREEK_SUB_RE.sub(" ", rem)
        # Unwrap \mathrm{...} inside subscripts (e.g., N_{\mathrm{odd}} -> N_{odd})
        rem = re.sub(r"\\(?:mathrm|mathsf|mathtt|mathit|text)\{([^{}]*)\}", r"\1", rem)
        no_cmds = re.sub(r"\\[A-Za-z@]+", " ", rem)
        for sm in _LOCAL_LATIN_SUB_RE.finditer(no_cmds):
            tok = sm.group(1)
            base = tok[0]
            if base in dummies or tok in known_exact:
                continue
            tokens.append(tok)

        # 4. Bare uppercase physics symbols (excluding D for 1D/2D/3D, subscripts/superscripts, and dummy vars)
        no_sub = _LOCAL_LATIN_SUB_RE.sub(" ", no_cmds)
        no_sub = re.sub(r"[_^](?:\{[^{}]*\}|[A-Za-z0-9*])", " ", no_sub)
        for lm in re.finditer(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", no_sub):
            ch = lm.group(1)
            if ch in dummies or ch == "D" or ch in known_exact:
                continue
            tokens.append(ch)

        # 5. Non-standard single-token custom macros (not in _STD_MATH_IGNORE or TRACKED_GREEK_MACROS)
        for cm in re.findall(r"\\[A-Za-z@]+", inner):
            if cm in _STD_MATH_IGNORE or cm in TRACKED_GREEK_MACROS or cm in known_exact:
                continue
            tokens.append(cm)

    return list(dict.fromkeys(tokens))


def extract_prose_symbol_stems(
    raw_math_items: list[str],
    *,
    known_symbols: set[str] | None = None,
) -> list[str]:
    """Extract distinct canonical math symbol base stems from inline math spans.

    Anti-overcount guarantee: indexed variants sharing a base stem inside an inline
    definition span (e.g., `$H = H_0 + H_1$`) collapse to a single stem `H`, and
    symbols present in `known_symbols` (either exact token or base stem) are excluded.
    """
    norm_known = {k.strip() for k in (known_symbols or set()) if k.strip()}
    known_stems = {_symbol_base_stem(k) for k in norm_known}
    stems: list[str] = []

    for raw in raw_math_items:
        local_toks = extract_local_symbol_tokens([raw], known_symbols=norm_known)
        span_stems: list[str] = []
        for tok in local_toks:
            stem = _symbol_base_stem(tok)
            if not stem or tok in norm_known or stem in norm_known or stem in known_stems:
                continue
            if stem not in span_stems:
                span_stems.append(stem)
        for stem in span_stems:
            if stem not in stems:
                stems.append(stem)

    return stems


_ABSTRACT_ALLOWED_SPAN_RE = re.compile(
    r"^(?:"
    r"\\mathbb\{Z\}_(?:\{[A-Za-z0-9]+\}|[A-Za-z0-9])(?:\s*\\times\s*\\mathbb\{Z\}_(?:\{[A-Za-z0-9]+\}|[A-Za-z0-9]))*|"
    r"\\?(?:mathrm\{)?U\}?\(1\)|"
    r"[1-4]\s*(?:\\mathrm\{D\}|D)|"
    r"\([1-3]\+1\)\s*(?:\\mathrm\{D\}|D)|"
    r"[+-]?\d+(?:\.\d+)?"
    r")$"
)


_SIMPLE_REL_NUM_RE = re.compile(
    r"^(.+?)(?:=|\\neq|\\ne|<|>|\\le|\\leq|\\leqslant|\\ge|\\geq|\\geqslant)[+-]?\d+(?:\.\d+)?(?:/\d+)?$"
)


def _normalize_abstract_symbol_token(raw: str) -> str:
    s = re.sub(r"\s+", "", _strip_math_delimiters(raw).strip())
    s = re.sub(r"([_^])\{([A-Za-z0-9])\}", r"\1\2", s)
    return s


def check_abstract_symbol_budget(
    text: str,
    *,
    is_raw_latex: bool = True,
    mask_res: MaskResult | None = None,
    abstract_core_symbols: list[str] | set[str] | tuple[str, ...] | None = None,
    known_symbols: list[str] | set[str] | tuple[str, ...] | None = None,
    rules: ProjectRules | None = None,
) -> list[str]:
    """Return disallowed math spans in a PRL Abstract (`ABSTRACT_SYMBOL_BUDGET`).

    Exempts only a minimal domain-conventional allowlist (`Pauli-$[XYZ]$`,
    `$\\mathbb{Z}_2$`, `$\\mathbb{Z}_N$`, `$\\mathrm{U}(1)$`, and `$1\\mathrm{D}$`/`$2\\mathrm{D}$`/`$3\\mathrm{D}$`),
    plus any compact core symbols explicitly whitelisted via `abstract_core_symbols`,
    `known_symbols`, or `rules`.
    """
    if not is_raw_latex and mask_res is None:
        return []
    mres = (
        mask_res
        if mask_res is not None
        else mask_text(text.replace("\r\n", "\n"), mask_numbers=False, preserve_comments=False)
    )

    allowed_exact: set[str] = set()
    for src in (
        abstract_core_symbols,
        known_symbols,
        rules.abstract_core_symbols if rules is not None else None,
        rules.known_symbols if rules is not None else None,
    ):
        if not src:
            continue
        for item in src:
            norm = _normalize_abstract_symbol_token(str(item))
            if norm:
                allowed_exact.add(norm)

    disallowed: list[str] = []
    for tok, raw_math in mres.mapping.items():
        if not tok.startswith(("<MATH_", "<DMATH_")):
            continue
        inner = re.sub(r"\s+", " ", _strip_math_delimiters(raw_math).strip())
        # Check Pauli-$X$/$Y$/$Z$ context immediately preceding this placeholder
        pos = mres.masked.find(tok)
        before = mres.masked[max(0, pos - 12) : pos] if pos >= 0 else ""
        if re.search(r"\bPauli[-\s~]*$", before, re.IGNORECASE) and re.fullmatch(
            r"(?:[XYZ]|\\sigma_[xyz]|\\tau_[xyz])", inner
        ):
            continue
        compact = _normalize_abstract_symbol_token(inner)
        if _ABSTRACT_ALLOWED_SPAN_RE.fullmatch(re.sub(r"\s+", "", inner)):
            continue
        if allowed_exact:
            if compact in allowed_exact:
                continue
            m_rel = _SIMPLE_REL_NUM_RE.fullmatch(compact)
            if m_rel and m_rel.group(1) in allowed_exact:
                continue
        disallowed.append(raw_math)
    return disallowed

