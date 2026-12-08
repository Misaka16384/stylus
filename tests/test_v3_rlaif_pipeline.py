"""Unit tests for the ASR v3 RLAIF sharding & on-policy pair builder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import v3_rlaif_pipeline as rlaif  # noqa: E402


def _make_pool_row(pid: str, role: str, cands: list[dict]) -> dict:
    return {
        "paragraph_id": pid,
        "paper_id": f"paper_{pid}",
        "style": "prb_prx",
        "section_role": role,
        "source_type": "group",
        "prompt": f"<|style:prb_prx|>\n### SKELETON\n- Point for {pid}\n### PARAGRAPH\n",
        "skeleton_masked": f"- Point for {pid}",
        "human_target_masked": f"Human prose for {pid}.",
        "candidates": cands,
    }


def test_prepare_shards_blinds_heuristic_scores(tmp_path: Path) -> None:
    pool_path = tmp_path / "pool.jsonl"
    rows = [
        _make_pool_row(
            "p1",
            "intro",
            [
                {"idx": 0, "passed": True, "is_duplicate": False, "prose_penalty": 9.9, "clumsy_phrases": ["foo"], "hard_errors": [], "text": "Candidate A text."},
                {"idx": 1, "passed": True, "is_duplicate": False, "prose_penalty": 0.0, "clumsy_phrases": [], "hard_errors": [], "text": "Candidate B text."},
                {"idx": 2, "passed": True, "is_duplicate": True, "prose_penalty": 0.0, "clumsy_phrases": [], "hard_errors": [], "text": "Candidate B text."},
                {"idx": 3, "passed": False, "is_duplicate": False, "prose_penalty": 0.0, "clumsy_phrases": [], "hard_errors": ["missing_placeholder"], "text": "Bad cand."},
            ],
        ),
        _make_pool_row(
            "p2",
            "body",
            [
                {"idx": 0, "passed": True, "is_duplicate": False, "prose_penalty": 0.0, "clumsy_phrases": [], "hard_errors": [], "text": "Only one passing candidate."},
                {"idx": 1, "passed": False, "is_duplicate": False, "prose_penalty": 0.0, "clumsy_phrases": [], "hard_errors": ["malformed_placeholder"], "text": "Failed candidate with enough length to be kept for hard contrast."},
            ],
        ),
    ]
    pool_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    shards_dir = tmp_path / "shards"
    rlaif.prepare_shards(pool_path, shards_dir, num_shards=2, seed=2026)

    manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["judgeable_prompts"] == 1
    assert manifest["skipped_lt2_unique_pass"] == 1

    shard0 = json.loads((shards_dir / "shard_00.json").read_text(encoding="utf-8"))
    assert len(shard0) == 1
    assert shard0[0]["paragraph_id"] == "p1"
    # Strictly only idx and text exposed; no prose_penalty or clumsy_phrases leak to judge
    assert len(shard0[0]["candidates"]) == 2
    for c in shard0[0]["candidates"]:
        assert set(c.keys()) == {"idx", "text"}


def test_build_pairs_caps_hard_gate_and_prevents_duplicate_prompts(tmp_path: Path) -> None:
    pool_path = tmp_path / "pool.jsonl"
    rows = []
    verdicts = []
    # 4 prompts with clear/strong fluency pairs (2 also have failed cands -> must NOT duplicate paragraph_id!)
    for i in range(4):
        cands = [
            {"idx": 0, "passed": True, "is_duplicate": False, "hard_errors": [], "text": f"Smooth candidate {i} with clear phrasing and solid flow."},
            {"idx": 1, "passed": True, "is_duplicate": False, "hard_errors": [], "text": f"Stiff bureaucratic candidate {i} with heavy nominalization."},
        ]
        if i < 2:
            cands.append({"idx": 2, "passed": False, "is_duplicate": False, "hard_errors": ["missing_placeholder"], "text": f"Broken candidate {i} that dropped a required equation token."})
        rows.append(_make_pool_row(f"fl_{i}", "intro", cands))
        verdicts.append({"paragraph_id": f"fl_{i}", "best_idx": 0, "worst_idx": 1, "gap": "strong" if i % 2 == 0 else "clear", "reason": "smoother"})

    # 1 tie prompt (skipped for fluency, eligible for hard-gate contrast if it has a failure)
    rows.append(
        _make_pool_row(
            "tie_0",
            "body",
            [
                {"idx": 0, "passed": True, "is_duplicate": False, "hard_errors": [], "text": "Good candidate A of adequate length for testing."},
                {"idx": 1, "passed": True, "is_duplicate": False, "hard_errors": [], "text": "Good candidate B of adequate length for testing."},
                {"idx": 2, "passed": False, "is_duplicate": False, "hard_errors": ["ir_echo"], "text": "Failed candidate echoing raw [POINTS] header of sufficient length."},
            ],
        )
    )
    verdicts.append({"paragraph_id": "tie_0", "best_idx": 0, "worst_idx": 1, "gap": "tie", "reason": "equivalent"})

    # 3 hard-only prompts (1 pass, 1 fail) -> cap at 28% should keep round(4 * 0.28 / 0.72) = 2
    for j in range(3):
        rows.append(
            _make_pool_row(
                f"hg_{j}",
                "body",
                [
                    {"idx": 0, "passed": True, "is_duplicate": False, "hard_errors": [], "text": f"Only passing candidate {j} with full physical fidelity."},
                    {"idx": 1, "passed": False, "is_duplicate": False, "hard_errors": ["missing_placeholder"], "text": f"Failed candidate {j} missing an important placeholder token."},
                ],
            )
        )

    pool_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    verdicts_dir = tmp_path / "verdicts"
    verdicts_dir.mkdir()
    (verdicts_dir / "verdict_00.json").write_text(json.dumps(verdicts), encoding="utf-8")

    out_jsonl = tmp_path / "pairs.jsonl"
    rlaif.build_pairs(pool_path, verdicts_dir, out_jsonl, max_hard_gate_frac=0.28, seed=2026)

    pairs = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    stats = json.loads(out_jsonl.with_suffix(".stats.json").read_text(encoding="utf-8"))

    assert stats["fluency_pairs"] == 4
    assert stats["hard_gate_pairs_available"] == 4  # tie_0 + hg_0..2 (fl_0, fl_1 not duplicated!)
    assert stats["hard_gate_pairs_kept"] == 2  # round(4 * 0.28 / 0.72) = 2
    assert len(pairs) == 6
    # Strictly unique paragraph_id across all pairs -> zero train/val leakage
    assert len({p["paragraph_id"] for p in pairs}) == len(pairs)
