"""Unit tests for .tex body paragraph extraction and Phase 1/2 reverse-AI-ization handoff & gate."""

from __future__ import annotations

import json
from pathlib import Path

from asr.config import load_config
from asr.corpus.aiize_io import export_aiize_pack, gate_aiized_jsonl
from asr.corpus.tex_parser import extract_abstract_from_tex, extract_paragraphs_from_tex


SYNTHETIC_PAPER_TEX = r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\usepackage{amsmath}
\begin{document}
\title{Sample Paper}
\maketitle

\begin{abstract}
We construct an exactly solvable lattice Hamiltonian $H$ realizing a non-invertible symmetry in
two spatial dimensions and determine its topological ground-state degeneracy on higher-genus
manifolds. Assuming a finite bulk gap $\Delta$ above the ground-state manifold, we show how
competing valence-bond perturbations destabilize the phase near 0.15\,meV, clarifying earlier
finite-size exact diagonalization studies and establishing a controlled benchmark for tensor-network
simulations of exotic spin liquids.
\end{abstract}

\section{Introduction}
% This comment must be stripped cleanly
In two-dimensional quantum spin liquids, fractionalized excitations emerge without breaking any
local symmetry of the underlying lattice Hamiltonian $H = \sum_{\langle i,j\rangle} J_{ij} \mathbf{S}_i \cdot \mathbf{S}_j$.
Under the assumption of a finite bulk gap $\Delta$ above the ground-state manifold, the low-energy
physics is governed by a topological quantum field theory that predicts ground-state degeneracy on
higher-genus manifolds~\cite{wen1990}. Earlier numerical studies on small clusters suggested that
competing valence-bond orders can destabilize this phase when next-nearest-neighbor exchange exceeds
a critical threshold near 0.15\,meV~\cite{balents2010}. However, finite-size effects in exact
diagonalization leave the thermodynamic phase boundary uncertain, motivating tensor-network
simulations at larger bond dimensions as summarized in Eq.~\eqref{eq:main}.

\begin{figure}[t]
  \includegraphics{fig1.pdf}
  \caption{Figure caption must be excluded.}
\end{figure}

Short line.

\section{Acknowledgments}
We thank collaborators for helpful discussions and funding agency grants over many decades of work
which should never appear in the extracted training corpus even if written in a very long paragraph.

\end{document}
"""


def test_extract_paragraphs_from_tex_filters_abstract_figures_ack_and_short() -> None:
    abs_p = extract_abstract_from_tex(
        SYNTHETIC_PAPER_TEX,
        paper_id="arXiv:2001.01234",
        style="prl",
        source_type="arxiv",
        year=2020,
        min_words=45,
    )
    assert abs_p is not None
    assert abs_p.section_role == "abstract"
    assert "<MATH_1>" in abs_p.masked_text
    assert "<NUM_1>" in abs_p.masked_text

    paras = extract_paragraphs_from_tex(
        SYNTHETIC_PAPER_TEX,
        paper_id="arXiv:2001.01234",
        style="prl",
        source_type="arxiv",
        year=2020,
        min_words=60,
    )
    assert len(paras) == 1
    p = paras[0]
    assert p.paper_id == "arXiv:2001.01234"
    assert p.style == "prl"
    assert p.section_role == "intro"
    assert "<MATH_1>" in p.masked_text
    assert "<CITE_1>" in p.masked_text
    assert "<NUM_1>" in p.masked_text
    assert "<REF_1>" in p.masked_text
    assert "exactly solvable" not in p.masked_text.lower()
    assert "funding agency" not in p.masked_text.lower()


def test_export_aiize_and_phase2_admission_gate(tmp_path: Path) -> None:
    cfg = load_config()
    paras = extract_paragraphs_from_tex(
        SYNTHETIC_PAPER_TEX,
        paper_id="arXiv:2001.01234",
        style="prl",
        year=2020,
        min_words=60,
    )
    human_jsonl = tmp_path / "human.jsonl"
    human_jsonl.write_text(
        json.dumps(
            {
                "paragraph_id": paras[0].paragraph_id,
                "paper_id": paras[0].paper_id,
                "style": paras[0].style,
                "section_role": paras[0].section_role,
                "source_type": paras[0].source_type,
                "split": "train",
                "masked_text": paras[0].masked_text,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    handoff_dir = tmp_path / "01_to_aiize"
    exp = export_aiize_pack(human_jsonl, handoff_dir)
    assert exp["total_exported"] == 1
    assert exp["template_version"] == "3.1"
    assert (handoff_dir / "to_aiize_prl.jsonl").exists()
    tpl = json.loads((handoff_dir / "prompt_templates.json").read_text(encoding="utf-8"))
    assert tpl["template_version"] == "3.1"
    assert tpl["architecture"] == "native_skeleton_to_paragraph"
    assert "{section_role}" in tpl["physanchor_ir"]["prompt"]
    assert "{human_masked}" in tpl["physanchor_ir"]["prompt"]
    assert "{human_masked}" in tpl["plain_bullets"]["prompt"]

    hm = paras[0].masked_text
    skel_good = (
        "[ROLE] intro\n"
        "[POINTS]\n"
        "- [rigor: context] In 2D quantum spin liquids, fractionalized excitations emerge without "
        "breaking any local symmetry of lattice Hamiltonian <MATH_1>.\n"
        "- [rigor: literature] Low-energy physics is governed by a TQFT predicting ground-state "
        "degeneracy on higher-genus manifolds (Ref. <CITE_1>).\n"
        "- [rigor: numerical] Earlier small-cluster numerical studies suggested competing valence-bond "
        "orders can destabilize the phase above next-nearest-neighbor threshold near <NUM_1> (Ref. <CITE_2>).\n"
        "- [rigor: context] Motivates larger bond-dimension tensor-network simulations summarized in Eq. <REF_1>.\n"
        "[CONDITIONS]\n"
        "- Under the assumption of a finite bulk gap <MATH_2> above the ground-state manifold.\n"
        "[CAVEATS]\n"
        "- Finite-size effects in exact diagonalization leave the thermodynamic phase boundary uncertain.\n"
    )
    skel_missing_ph = skel_good.replace("<NUM_1>", "0.15 meV")
    skel_lossy = (
        "[ROLE] intro\n"
        "[POINTS]\n"
        "- [rigor: context] Spin liquid <MATH_1> gap <MATH_2> <CITE_1> <NUM_1> <CITE_2> <REF_1>.\n"
        "- [rigor: context] Uncertain boundary.\n"
    )
    skel_dropped_cond = skel_good.replace(
        "Under the assumption of a finite bulk gap", "With bulk gap"
    ).replace("suggested", "conclusively proved")

    raw_extracted = tmp_path / "02_aiized_raw.jsonl"
    rows = [
        {
            "paragraph_id": "prl_clean_1",
            "paper_id": "arXiv:2001.01234",
            "style": "prl",
            "extractor_model": "gemini-2.5-flash",
            "prompt_variant": "physanchor_ir",
            "human_masked": hm,
            "skeleton_masked": skel_good,
        },
        {
            "paragraph_id": "prl_unchanged",
            "paper_id": "arXiv:2001.01237",
            "style": "prl",
            "extractor_model": "gemini-2.5-flash",
            "prompt_variant": "plain_bullets",
            "human_masked": hm,
            "skeleton_masked": hm,
        },
        {
            "paragraph_id": "prl_bad_ph",
            "paper_id": "arXiv:2001.01235",
            "style": "prl",
            "extractor_model": "gemini-2.5-flash",
            "prompt_variant": "physanchor_ir",
            "human_masked": hm,
            "skeleton_masked": skel_missing_ph,
        },
        {
            "paragraph_id": "prl_lossy",
            "paper_id": "arXiv:2001.01238",
            "style": "prl",
            "extractor_model": "gemini-2.5-flash",
            "prompt_variant": "physanchor_ir",
            "human_masked": hm,
            "skeleton_masked": skel_lossy,
        },
        {
            "paragraph_id": "prl_bad_cond",
            "paper_id": "arXiv:2001.01236",
            "style": "prl",
            "extractor_model": "gemini-2.5-flash",
            "prompt_variant": "physanchor_ir",
            "human_masked": hm,
            "skeleton_masked": skel_dropped_cond,
        },
    ]
    raw_extracted.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    sft_dir = tmp_path / "03_sft_ready"
    summary = gate_aiized_jsonl(raw_extracted, sft_dir, cfg)
    assert summary["accepted_total"] == 1
    assert summary["rejected_total"] == 4
    assert summary["rejection_breakdown"]["unchanged_copy"] == 1
    assert summary["rejection_breakdown"]["skeleton_too_lossy"] == 1
    assert summary["by_variant"] == {"physanchor_ir": 1}
    assert (sft_dir / "rejected_audit.jsonl").exists()


def test_export_aiize_v3_stratified_70_30_and_train_only_pilot(tmp_path: Path) -> None:
    human_jsonl = tmp_path / "human_multi.jsonl"
    rows = []
    for style in ("prl", "prb_prx"):
        for split, n in (("train", 40), ("val", 10), ("blind_eval", 10)):
            for i in range(n):
                rows.append(
                    {
                        "paragraph_id": f"{style}_{split}_{i}",
                        "paper_id": f"arXiv:2001.{i:05d}_{style}_{split}",
                        "style": style,
                        "source_type": "curated",
                        "split": split,
                        "masked_text": f"Sample paragraph {i} with <MATH_1> and <CITE_1>.",
                    }
                )
    human_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    handoff_dir = tmp_path / "01_to_aiize"
    exp = export_aiize_pack(human_jsonl, handoff_dir, physanchor_ir_ratio=0.70, pilot_per_style=20)
    assert exp["total_exported"] == 120
    assert exp["by_variant"] == {"physanchor_ir": 84, "plain_bullets": 36}
    assert exp["pilot_count"] == 40
    assert (handoff_dir / "to_aiize_prl.jsonl").exists()
    assert (handoff_dir / "to_aiize_prb_prx.jsonl").exists()
    pilot_path = handoff_dir / "to_aiize_pilot_40.jsonl"
    assert pilot_path.exists()

    pilot_rows = [json.loads(line) for line in pilot_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(pilot_rows) == 40
    assert all(r["split"] == "train" for r in pilot_rows)
    assert sum(1 for r in pilot_rows if r["prompt_variant"] == "physanchor_ir") == 28
    assert sum(1 for r in pilot_rows if r["prompt_variant"] == "plain_bullets") == 12
    assert len({r["paper_id"] for r in pilot_rows}) == 40


