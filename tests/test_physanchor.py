"""Unit tests for deterministic PhysAnchor (`physanchor.toml`) -> Paragraph Skeleton IR exporter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from asr.masker import mask_text, unmask_text
from asr.physanchor import RefutedNodeError, export_physanchor_skeleton, list_physanchor_nodes


SAMPLE_PHYSANCHOR_TOML = """
project = "toric-ising-demo"
root = "."

[[claims]]
id = "C-toric"
kind = "theorem"
statement = "On an $L \\\\times L$ torus ($L \\\\ge 2$), Kitaev's toric code has ground-state degeneracy 4."
regime = "finite_uniform"
importance = "core"
supported_by = ["S-A4"]
assumes = ["H-pbc"]
[claims.scope]
L = ">= 2"
surface = "torus"
[claims.support_review]
kind = "human_signed"

[[claims]]
id = "C-ising"
kind = "theorem"
statement = "The transverse-field Ising chain $H = -J \\\\sum Z_i Z_{i+1} - h \\\\sum X_i$ is critical at $h = J$."
regime = "sampled_L"
importance = "core"
supported_by = ["S-C2"]
assumes = ["H-even"]

[[hypotheses]]
id = "H-pbc"
text = "Periodic boundary conditions in both directions (genus 1)."
origin = "stated"

[[hypotheses]]
id = "H-even"
text = "Even chain length $L$ with open gap away from criticality."
origin = "unstated"

[[definitions]]
id = "D-stab"
text = "Star operators $A_v$ and plaquette operators $B_p$ generate the stabilizer group."

[[prose_steps]]
id = "S-A2"
conclusion = "Stars and plaquettes commute; the ground space is their joint $+1$ eigenspace."
assumptions = ["D-stab"]
discharges = ["CIT-kitaev.torus"]
rigor = "proof"

[[prose_steps]]
id = "S-A4"
conclusion = "Counting independent stabilizers leaves $k = 2$ logical qubits and degeneracy $2^k = 4$."
assumptions = ["S-A2", "CIT-kitaev"]
rigor = "proof"

[[prose_steps]]
id = "S-C2"
conclusion = "Kramers-Wannier duality maps $h/J$ to $J/h$, placing a unique transition at $h = J$."
assumptions = ["CIT-kw"]
rigor = "derivation"

[[citations]]
id = "CIT-kitaev"
ref = "A. Kitaev, Ann. Phys. 303, 2 (2003)"
statement = "The toric code on a torus has a 4-fold degenerate ground space."
[[citations.obligations]]
id = "torus"
text = "periodic boundary conditions in both directions"
status = "discharged"
discharged_by = "S-A2"

[[citations]]
id = "CIT-kw"
ref = "H. A. Kramers and G. H. Wannier, Phys. Rev. 60, 252 (1941)"
statement = "Kramers-Wannier duality maps $h/J$ to $J/h$."
[[citations.obligations]]
id = "unique"
text = "duality locates the critical point only if the transition is unique"
status = "open"

[[review_findings]]
id = "F-gap1"
target = "S-C2"
kind = "gap"
evidence = "Uniqueness of the critical point is not proved in the text."
"""


def test_export_physanchor_clean_proof_subgraph_and_mask_roundtrip(tmp_path: Path) -> None:
    toml_path = tmp_path / "physanchor.toml"
    toml_path.write_text(SAMPLE_PHYSANCHOR_TOML, encoding="utf-8")

    nodes = list_physanchor_nodes(toml_path)
    assert any(n["id"] == "C-toric" and n["type"] == "claim" for n in nodes)

    res = export_physanchor_skeleton(
        toml_path,
        node_ids=["C-toric"],
        role="result",
        transition="Having set up the lattice Hamiltonian, we count the ground-state degeneracy.",
    )
    assert res.open_caveat_count == 0
    assert "[ROLE] result" in res.skeleton_text
    assert "[TRANSITION] Having set up" in res.skeleton_text
    assert "[POINTS]" in res.skeleton_text
    assert "[rigor: definition]" in res.skeleton_text
    assert "[rigor: literature]" in res.skeleton_text
    assert "[rigor: proof]" in res.skeleton_text
    assert "[CONDITIONS]" in res.skeleton_text
    assert "[CAVEATS]" not in res.skeleton_text
    assert r"\cite{kitaev}" in res.skeleton_text

    # Masking & unmasking the exported skeleton must be byte-exact
    m = mask_text(res.skeleton_text)
    assert "<MATH_1>" in m.masked
    assert "<CITE_1>" in m.masked
    assert unmask_text(m.masked, m.mapping) == res.skeleton_text


def test_export_physanchor_surfaces_open_obligations_unstated_hypotheses_and_sampled_regime(tmp_path: Path) -> None:
    toml_path = tmp_path / "physanchor.toml"
    toml_path.write_text(SAMPLE_PHYSANCHOR_TOML, encoding="utf-8")

    res = export_physanchor_skeleton(toml_path, node_ids=["C-ising"], role="derivation")
    # Unstated H-even + open CIT-kw.unique + sampled_L regime + F-gap1 finding -> all surfaced in [CAVEATS]!
    assert res.open_caveat_count >= 4
    assert "[CAVEATS]" in res.skeleton_text
    assert "CIT-kw.unique" in res.skeleton_text
    assert "Unstated assumption (H-even)" in res.skeleton_text
    assert "regime=sampled_L" in res.skeleton_text
    assert "Open gap on S-C2" in res.skeleton_text
    # Because supporting step S-C2 is derivation and open caveats exist, C-ising must NOT be tagged proof
    assert "- [rigor: derivation] The transverse-field Ising chain" in res.skeleton_text


def test_export_physanchor_abstract_mode_keeps_only_core_claims_and_all_caveats(tmp_path: Path) -> None:
    toml_path = tmp_path / "physanchor.toml"
    toml_path.write_text(SAMPLE_PHYSANCHOR_TOML, encoding="utf-8")

    res = export_physanchor_skeleton(toml_path, node_ids=["C-ising"], role="abstract")
    assert "[ROLE] abstract" in res.skeleton_text
    # Intermediate prose step and literature bullet omitted in abstract mode, headline claim kept
    assert "The transverse-field Ising chain" in res.skeleton_text
    assert "[rigor: literature]" not in res.skeleton_text
    # Yet open obligations and sampled_L caveats from closure are STILL surfaced so abstract cannot overclaim
    assert "[CAVEATS]" in res.skeleton_text
    assert "CIT-kw.unique" in res.skeleton_text
    assert "regime=sampled_L" in res.skeleton_text


def test_export_physanchor_dynamic_eval_refuted_guard_and_bibtex_alias(tmp_path: Path) -> None:
    toml_with_alias = SAMPLE_PHYSANCHOR_TOML.replace(
        'id = "CIT-kitaev"\nref = "A. Kitaev, Ann. Phys. 303, 2 (2003)"',
        'id = "CIT-kitaev"\nref = "A. Kitaev, Ann. Phys. 303, 2 (2003)"\naliases = ["kitaev2003_toric"]',
    )
    toml_path = tmp_path / "physanchor.toml"
    toml_path.write_text(toml_with_alias, encoding="utf-8")

    # Frontier JSON where C-toric has formal floor F + K4, while C-ising is REFUTED_IN_SCOPE
    frontier_payload = {
        "schema": "physanchor.frontier.v0",
        "project": "toric-ising-demo",
        "claims": [
            {
                "id": "C-toric",
                "floor": "F",
                "corroboration": "K4",
                "empirical": "CONSISTENT",
                "blockers": {},
                "undischarged": [],
            },
            {
                "id": "C-ising",
                "floor": "NONE",
                "corroboration": "K2",
                "empirical": "REFUTED_IN_SCOPE",
                "blockers": {"S-C2": ["check.failed"]},
                "undischarged": ["CIT-kw.unique"],
            },
        ],
        "next": [{"node_id": "S-C2", "A": "NONE", "refuted": True}],
        "refuted": ["C-ising", "S-C2"],
        "refutation_records": [],
    }
    eval_path = tmp_path / "frontier.json"
    eval_path.write_text(json.dumps(frontier_payload), encoding="utf-8")

    # Clean formal claim resolves BibTeX alias and records floor F + K4
    clean = export_physanchor_skeleton(toml_path, node_ids=["C-toric"], role="result", eval_json=eval_path)
    assert clean.used_dynamic_grades is True
    assert r"\cite{kitaev2003_toric}" in clean.skeleton_text
    assert "Corroboration (C-toric): K4" in clean.skeleton_text
    assert "Lean-checked floor F" in clean.skeleton_text
    assert "- [rigor: proof] On an" in clean.skeleton_text

    # Refuted claim MUST raise RefutedNodeError by default
    with pytest.raises(RefutedNodeError) as exc_info:
        export_physanchor_skeleton(toml_path, node_ids=["C-ising"], role="result", eval_json=eval_path)
    assert "C-ising" in exc_info.value.refuted_ids

    # Explicit allow_refuted surfaces DO NOT DRAFT banner and keeps rigor conservative
    allowed = export_physanchor_skeleton(
        toml_path,
        node_ids=["C-ising"],
        role="discussion",
        eval_json=eval_path,
        allow_refuted=True,
    )
    assert "[REFUTED — DO NOT DRAFT AS RESULT]" in allowed.skeleton_text
    assert "- [rigor: conjecture] The transverse-field Ising chain" in allowed.skeleton_text
    assert "C-ising" in allowed.refuted_nodes


