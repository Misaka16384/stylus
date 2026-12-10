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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

RULES_FILENAME = ".asr-rules.yaml"


@dataclass
class NotationRules:
    """Optional group/project notation toggles (all OFF by default for universal compatibility)."""

    uppercase_dimension_d: bool = False  # Flag lowercase `2d`, `$n+1$d` -> `2D`, `$n+1$D`
    max_chained_equalities: int | None = None  # e.g. 3 -> flag math blocks with >= 4 '=' signs


@dataclass
class ProjectRules:
    """Optional project/group writing rules loaded from `.asr-rules.yaml`."""

    source_path: str | None = None
    banned_phrases: list[str] = field(default_factory=list)
    preferred_terms: dict[str, str] = field(default_factory=dict)  # deprecated/vague -> canonical
    known_acronyms: list[str] = field(default_factory=list)
    known_symbols: list[str] = field(default_factory=list)
    allowed_compounds: list[str] = field(default_factory=list)  # exempt from coined-jargon warnings
    allowed_jargon: list[str] = field(default_factory=list)  # exempt from R12/R13 non-academic jargon & shorthand warnings
    notation_rules: NotationRules = field(default_factory=NotationRules)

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

        return cls(
            source_path=source_path,
            banned_phrases=_str_list("banned_phrases"),
            preferred_terms=preferred,
            known_acronyms=_str_list("known_acronyms"),
            known_symbols=_str_list("known_symbols"),
            allowed_compounds=_str_list("allowed_compounds"),
            allowed_jargon=_str_list("allowed_jargon"),
            notation_rules=notation,
        )


@dataclass
class PaperContext:
    """Lightweight cross-paragraph context exported by `asr scan-paper --export-context`."""

    source_main_tex: str = ""
    known_acronyms: list[str] = field(default_factory=list)
    defined_symbols: list[str] = field(default_factory=list)
    approved_rephrases: dict[str, str] = field(default_factory=dict)  # old vague/coined -> concrete
    banned_phrases: list[str] = field(default_factory=list)
    preferred_terms: dict[str, str] = field(default_factory=dict)
    allowed_compounds: list[str] = field(default_factory=list)
    allowed_jargon: list[str] = field(default_factory=list)
    sm_divergent_symbols: list[str] = field(default_factory=list)
    detected_non_academic_terms: list[str] = field(default_factory=list)
    notation_rules: NotationRules = field(default_factory=NotationRules)
    rules_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_project_rules(self) -> ProjectRules:
        merged_pref = dict(self.preferred_terms)
        merged_pref.update(self.approved_rephrases)
        return ProjectRules(
            source_path=self.rules_path,
            banned_phrases=list(self.banned_phrases),
            preferred_terms=merged_pref,
            known_acronyms=list(self.known_acronyms),
            known_symbols=list(self.defined_symbols),
            allowed_compounds=list(self.allowed_compounds),
            allowed_jargon=list(self.allowed_jargon),
            notation_rules=self.notation_rules,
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
        return cls(
            source_main_tex=str(raw.get("source_main_tex") or ""),
            known_acronyms=[str(x).strip() for x in (raw.get("known_acronyms") or []) if str(x).strip()],
            defined_symbols=[str(x).strip() for x in (raw.get("defined_symbols") or []) if str(x).strip()],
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
            sm_divergent_symbols=[
                str(x).strip() for x in (raw.get("sm_divergent_symbols") or []) if str(x).strip()
            ],
            detected_non_academic_terms=[
                str(x).strip() for x in (raw.get("detected_non_academic_terms") or []) if str(x).strip()
            ],
            notation_rules=notation,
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
    compounds: list[str] = []
    allowed_jargon: list[str] = []
    approved: dict[str, str] = {}
    upper_d = False
    max_eq: int | None = None
    src_path: str | None = None

    if context is not None:
        banned.extend(context.banned_phrases)
        pref.update(context.preferred_terms)
        approved.update(context.preferred_terms)
        approved.update(context.approved_rephrases)
        acronyms.update(context.known_acronyms)
        symbols.extend(context.defined_symbols)
        compounds.extend(context.allowed_compounds)
        allowed_jargon.extend(context.allowed_jargon)
        upper_d = upper_d or context.notation_rules.uppercase_dimension_d
        max_eq = context.notation_rules.max_chained_equalities
        src_path = context.rules_path

    if rules is not None:
        banned.extend(rules.banned_phrases)
        pref.update(rules.preferred_terms)
        approved.update(rules.preferred_terms)
        acronyms.update(rules.known_acronyms)
        symbols.extend(rules.known_symbols)
        compounds.extend(rules.allowed_compounds)
        allowed_jargon.extend(rules.allowed_jargon)
        upper_d = upper_d or rules.notation_rules.uppercase_dimension_d
        if rules.notation_rules.max_chained_equalities is not None:
            max_eq = rules.notation_rules.max_chained_equalities
        if rules.source_path:
            src_path = rules.source_path

    effective = ProjectRules(
        source_path=src_path,
        banned_phrases=list(dict.fromkeys(banned)),
        preferred_terms=pref,
        known_acronyms=sorted(acronyms),
        known_symbols=list(dict.fromkeys(symbols)),
        allowed_compounds=list(dict.fromkeys(compounds)),
        allowed_jargon=list(dict.fromkeys(allowed_jargon)),
        notation_rules=NotationRules(
            uppercase_dimension_d=upper_d,
            max_chained_equalities=max_eq,
        ),
    )
    return effective, acronyms, approved
