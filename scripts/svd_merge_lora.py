#!/usr/bin/env python3
"""Exact Zero-Cross-Term SVD LoRA Merger for compatible PEFT adapters.

Given two compatible PEFT LoRA adapters (A_1, B_1) and (A_2, B_2) with weights (w1, w2),
computes the exact linear combination in effective weight-update space:

    DeltaW = w1 * s1 * (B1 @ A1) + w2 * s2 * (B2 @ A2)

with ZERO (B1 @ A2) or (B2 @ A1) cross-terms (unlike naive parameter averaging of A and B),
then computes the exact rank-r truncated SVD via thin-QR core reduction (or optional full
dense SVD) and balanced factor split:

    B_new = U[:, :r] @ diag(sqrt(S[:r]))
    A_new = diag(sqrt(S[:r])) @ Vh[:r, :]

such that s_out * (B_new @ A_new) is the Eckart-Young optimal rank-r approximation to DeltaW.

Supports PyTorch (CUDA/CPU via `torch.linalg.svd`) with automatic NumPy fallback
(`numpy.linalg.svd`) when PyTorch is not installed locally.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

TOKENIZER_AND_AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "added_tokens.json",
    "chat_template.jinja",
    "README.md",
)


def _resolve_adapter_dir(path: Path, tmp_root: Path, label: str) -> Path:
    """Resolve an adapter directory or extract a .tar.gz/.tar archive containing one."""
    if path.is_dir():
        if (path / "adapter_model.safetensors").is_file():
            return path
        if (path / "adapter" / "adapter_model.safetensors").is_file():
            return path / "adapter"
        raise FileNotFoundError(f"{label}: adapter_model.safetensors not found under {path}")

    if not path.is_file():
        raise FileNotFoundError(f"{label}: path does not exist: {path}")

    extract_dir = tmp_root / label
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:*") as tf:
        try:
            tf.extractall(extract_dir, filter="data")
        except TypeError:
            tf.extractall(extract_dir)

    candidates = list(extract_dir.rglob("adapter_model.safetensors"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"{label}: expected exactly 1 adapter_model.safetensors in {path}, found {len(candidates)}"
        )
    return candidates[0].parent


def _lora_scale(cfg: dict[str, Any]) -> float:
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if cfg.get("use_rslora"):
        return alpha / math.sqrt(r)
    return alpha / r


def _validate_configs(cfg1: dict[str, Any], cfg2: dict[str, Any]) -> None:
    for idx, cfg in ((1, cfg1), (2, cfg2)):
        if cfg.get("peft_type") != "LORA":
            raise ValueError(f"adapter_{idx}: unsupported peft_type={cfg.get('peft_type')!r}")
        if cfg.get("use_dora"):
            raise ValueError(f"adapter_{idx}: DoRA adapters are not supported")
        if cfg.get("bias", "none") != "none" or cfg.get("lora_bias"):
            raise ValueError(f"adapter_{idx}: LoRA bias merging is not supported")
        if cfg.get("modules_to_save"):
            raise ValueError(f"adapter_{idx}: modules_to_save is non-empty ({cfg['modules_to_save']})")
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            raise ValueError(f"adapter_{idx}: per-module rank_pattern/alpha_pattern not supported")

    if cfg1.get("base_model_name_or_path") != cfg2.get("base_model_name_or_path"):
        raise ValueError(
            "Base model mismatch: "
            f"{cfg1.get('base_model_name_or_path')!r} vs {cfg2.get('base_model_name_or_path')!r}"
        )


def _pair_lora_keys(keys1: set[str], keys2: set[str]) -> list[tuple[str, str, str]]:
    """Validate key parity and return sorted (module_prefix, a_key, b_key) tuples."""
    if keys1 != keys2:
        only1 = sorted(keys1 - keys2)[:5]
        only2 = sorted(keys2 - keys1)[:5]
        raise ValueError(f"Adapter tensor key mismatch: only_in_1={only1}, only_in_2={only2}")

    a_suffix = ".lora_A.weight"
    b_suffix = ".lora_B.weight"
    a_prefixes: dict[str, str] = {}
    b_prefixes: dict[str, str] = {}
    other_keys: list[str] = []

    for k in sorted(keys1):
        if k.endswith(a_suffix):
            a_prefixes[k[: -len(a_suffix)]] = k
        elif k.endswith(b_suffix):
            b_prefixes[k[: -len(b_suffix)]] = k
        else:
            other_keys.append(k)

    if other_keys:
        raise ValueError(f"Unexpected non-LoRA tensor keys: {other_keys[:5]}")
    if set(a_prefixes.keys()) != set(b_prefixes.keys()):
        raise ValueError("Unpaired lora_A / lora_B keys found in adapter")

    return [(p, a_prefixes[p], b_prefixes[p]) for p in sorted(a_prefixes.keys())]


def _merge_with_torch(
    adapter1_dir: Path,
    adapter2_dir: Path,
    *,
    c1: float,
    c2: float,
    w1: float,
    w2: float,
    target_rank: int,
    device_arg: str,
    method: str,
    verify_dense_modules: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    import torch
    from safetensors.torch import load_file as st_load_file

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    sd1 = st_load_file(str(adapter1_dir / "adapter_model.safetensors"), device="cpu")
    sd2 = st_load_file(str(adapter2_dir / "adapter_model.safetensors"), device="cpu")
    pairs = _pair_lora_keys(set(sd1.keys()), set(sd2.keys()))

    merged_sd: dict[str, torch.Tensor] = {}
    module_stats: list[dict[str, Any]] = []

    for idx, (prefix, a_key, b_key) in enumerate(pairs):
        a1 = sd1[a_key].to(device=device, dtype=torch.float32)
        b1 = sd1[b_key].to(device=device, dtype=torch.float32)
        a2 = sd2[a_key].to(device=device, dtype=torch.float32)
        b2 = sd2[b_key].to(device=device, dtype=torch.float32)

        if b1.shape[0] != b2.shape[0] or a1.shape[1] != a2.shape[1]:
            raise ValueError(
                f"Shape mismatch for {prefix}: "
                f"adapter1=({tuple(b1.shape)}, {tuple(a1.shape)}) vs "
                f"adapter2=({tuple(b2.shape)}, {tuple(a2.shape)})"
            )
        d_out, d_in = b1.shape[0], a1.shape[1]
        out_dtype = sd1[a_key].dtype

        # Exact matrix-space norms and cosine similarity between (B1 A1) and (B2 A2):
        # <B1 A1, B2 A2>_F = tr((B1^T B2) @ (A2 A1^T))
        b1_64, a1_64 = b1.to(torch.float64), a1.to(torch.float64)
        b2_64, a2_64 = b2.to(torch.float64), a2.to(torch.float64)
        g_b11 = b1_64.T @ b1_64
        g_a11 = a1_64 @ a1_64.T
        g_b22 = b2_64.T @ b2_64
        g_a22 = a2_64 @ a2_64.T
        g_b12 = b1_64.T @ b2_64
        g_a21 = a2_64 @ a1_64.T
        norm1_sq = float(torch.sum(g_b11 * g_a11).item())
        norm2_sq = float(torch.sum(g_b22 * g_a22).item())
        inner12 = float(torch.sum(g_b12 * g_a21.T).item())
        norm1 = math.sqrt(max(norm1_sq, 0.0))
        norm2 = math.sqrt(max(norm2_sq, 0.0))
        cos_dw = inner12 / (norm1 * norm2) if (norm1 > 0.0 and norm2 > 0.0) else 0.0

        if method == "dense":
            delta_w = c1 * (b1 @ a1) + c2 * (b2 @ a2)
            u, s, vh = torch.linalg.svd(delta_w, full_matrices=False)
            r_eff = min(target_rank, s.shape[0])
            s_r = torch.clamp(s[:r_eff], min=0.0)
            sqrt_s = torch.sqrt(s_r)
            b_new = u[:, :r_eff] * sqrt_s.unsqueeze(0)
            a_new = sqrt_s.unsqueeze(1) * vh[:r_eff, :]
            if r_eff < target_rank:
                pad = target_rank - r_eff
                b_new = torch.cat([b_new, torch.zeros((d_out, pad), device=device, dtype=b_new.dtype)], dim=1)
                a_new = torch.cat([a_new, torch.zeros((pad, d_in), device=device, dtype=a_new.dtype)], dim=0)
            total_sq = float(torch.sum(s * s).item())
            tail_sq = float(torch.sum(s[r_eff:] * s[r_eff:]).item()) if r_eff < s.shape[0] else 0.0
            rel_err_svd = math.sqrt(tail_sq / total_sq) if total_sq > 0.0 else 0.0
            dw_frob = math.sqrt(total_sq)
            sv_top = float(s[0].item()) if s.numel() > 0 else 0.0
            sv_r = float(s[r_eff - 1].item()) if r_eff > 0 else 0.0
            sv_r1 = float(s[r_eff].item()) if r_eff < s.shape[0] else 0.0
        else:
            # Exact thin-QR core reduction:
            # DeltaW = [c1*B1, c2*B2] @ [A1; A2] = Q_B @ (R_B @ R_A^T) @ Q_A^T
            # Computed in float64 (only d_max x 2r ~ 4 MB) for near-zero numerical error.
            b_cat = torch.cat([c1 * b1_64, c2 * b2_64], dim=1)
            a_cat_t = torch.cat([a1_64.T, a2_64.T], dim=1)
            q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
            q_a, r_a = torch.linalg.qr(a_cat_t, mode="reduced")
            core = r_b @ r_a.T
            u_m, s, vh_m = torch.linalg.svd(core, full_matrices=False)
            r_eff = min(target_rank, s.shape[0])
            s_r = torch.clamp(s[:r_eff], min=0.0)
            sqrt_s = torch.sqrt(s_r)
            b_new = (q_b @ (u_m[:, :r_eff] * sqrt_s.unsqueeze(0))).to(torch.float32)
            a_new = ((sqrt_s.unsqueeze(1) * vh_m[:r_eff, :]) @ q_a.T).to(torch.float32)
            if r_eff < target_rank:
                pad = target_rank - r_eff
                b_new = torch.cat([b_new, torch.zeros((d_out, pad), device=device, dtype=torch.float32)], dim=1)
                a_new = torch.cat([a_new, torch.zeros((pad, d_in), device=device, dtype=torch.float32)], dim=0)
            total_sq = float(torch.sum(s * s).item())
            tail_sq = float(torch.sum(s[r_eff:] * s[r_eff:]).item()) if r_eff < s.shape[0] else 0.0
            rel_err_svd = math.sqrt(tail_sq / total_sq) if total_sq > 0.0 else 0.0
            dw_frob = math.sqrt(total_sq)
            sv_top = float(s[0].item()) if s.numel() > 0 else 0.0
            sv_r = float(s[r_eff - 1].item()) if r_eff > 0 else 0.0
            sv_r1 = float(s[r_eff].item()) if r_eff < s.shape[0] else 0.0

        do_verify = (verify_dense_modules < 0) or (idx < verify_dense_modules)
        rel_err_dense: float | None = None
        naive_rel_err: float | None = None
        if do_verify:
            delta_w_ref = c1 * (b1 @ a1) + c2 * (b2 @ a2)
            dw_norm_ref = float(torch.linalg.norm(delta_w_ref, ord="fro").item())
            recon = b_new @ a_new
            diff_norm = float(torch.linalg.norm(delta_w_ref - recon, ord="fro").item())
            rel_err_dense = diff_norm / dw_norm_ref if dw_norm_ref > 0.0 else 0.0
            if b1.shape == b2.shape and a1.shape == a2.shape:
                b_naive = w1 * b1 + w2 * b2
                a_naive = w1 * a1 + w2 * a2
                naive_diff = float(torch.linalg.norm(delta_w_ref - (b_naive @ a_naive), ord="fro").item())
                naive_rel_err = naive_diff / dw_norm_ref if dw_norm_ref > 0.0 else 0.0
            del delta_w_ref, recon

        merged_sd[a_key] = a_new.to(device="cpu", dtype=out_dtype).contiguous()
        merged_sd[b_key] = b_new.to(device="cpu", dtype=out_dtype).contiguous()

        module_stats.append(
            {
                "module": prefix,
                "shape": [d_out, d_in],
                "rel_frob_error": rel_err_svd,
                "rel_frob_error_dense": rel_err_dense,
                "naive_param_avg_rel_frob_error": naive_rel_err,
                "energy_retained": 1.0 - rel_err_svd * rel_err_svd,
                "delta_w_frob": dw_frob,
                "delta1_frob": norm1,
                "delta2_frob": norm2,
                "cosine_delta1_delta2": cos_dw,
                "sv_1": sv_top,
                "sv_r": sv_r,
                "sv_r_plus_1": sv_r1,
            }
        )

    return merged_sd, module_stats, f"torch:{device}"


def _merge_with_numpy(
    adapter1_dir: Path,
    adapter2_dir: Path,
    *,
    c1: float,
    c2: float,
    w1: float,
    w2: float,
    target_rank: int,
    method: str,
    verify_dense_modules: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    import numpy as np
    from safetensors.numpy import load_file as st_load_file

    sd1 = st_load_file(str(adapter1_dir / "adapter_model.safetensors"))
    sd2 = st_load_file(str(adapter2_dir / "adapter_model.safetensors"))
    pairs = _pair_lora_keys(set(sd1.keys()), set(sd2.keys()))

    merged_sd: dict[str, Any] = {}
    module_stats: list[dict[str, Any]] = []

    for idx, (prefix, a_key, b_key) in enumerate(pairs):
        a1 = sd1[a_key].astype(np.float32)
        b1 = sd1[b_key].astype(np.float32)
        a2 = sd2[a_key].astype(np.float32)
        b2 = sd2[b_key].astype(np.float32)

        if b1.shape[0] != b2.shape[0] or a1.shape[1] != a2.shape[1]:
            raise ValueError(f"Shape mismatch for {prefix}")
        d_out, d_in = b1.shape[0], a1.shape[1]
        out_dtype = sd1[a_key].dtype

        b1_64, a1_64 = b1.astype(np.float64), a1.astype(np.float64)
        b2_64, a2_64 = b2.astype(np.float64), a2.astype(np.float64)
        norm1_sq = float(np.sum((b1_64.T @ b1_64) * (a1_64 @ a1_64.T)))
        norm2_sq = float(np.sum((b2_64.T @ b2_64) * (a2_64 @ a2_64.T)))
        inner12 = float(np.sum((b1_64.T @ b2_64) * (a2_64 @ a1_64.T).T))
        norm1 = math.sqrt(max(norm1_sq, 0.0))
        norm2 = math.sqrt(max(norm2_sq, 0.0))
        cos_dw = inner12 / (norm1 * norm2) if (norm1 > 0.0 and norm2 > 0.0) else 0.0

        if method == "dense":
            delta_w = c1 * (b1 @ a1) + c2 * (b2 @ a2)
            u, s, vh = np.linalg.svd(delta_w, full_matrices=False)
            r_eff = min(target_rank, s.shape[0])
            s_r = np.maximum(s[:r_eff], 0.0)
            sqrt_s = np.sqrt(s_r)
            b_new = u[:, :r_eff] * sqrt_s[None, :]
            a_new = sqrt_s[:, None] * vh[:r_eff, :]
        else:
            b_cat = np.concatenate([c1 * b1_64, c2 * b2_64], axis=1)
            a_cat_t = np.concatenate([a1_64.T, a2_64.T], axis=1)
            q_b, r_b = np.linalg.qr(b_cat, mode="reduced")
            q_a, r_a = np.linalg.qr(a_cat_t, mode="reduced")
            u_m, s, vh_m = np.linalg.svd(r_b @ r_a.T, full_matrices=False)
            r_eff = min(target_rank, s.shape[0])
            s_r = np.maximum(s[:r_eff], 0.0)
            sqrt_s = np.sqrt(s_r)
            b_new = (q_b @ (u_m[:, :r_eff] * sqrt_s[None, :])).astype(np.float32)
            a_new = ((sqrt_s[:, None] * vh_m[:r_eff, :]) @ q_a.T).astype(np.float32)

        if r_eff < target_rank:
            pad = target_rank - r_eff
            b_new = np.concatenate([b_new, np.zeros((d_out, pad), dtype=np.float32)], axis=1)
            a_new = np.concatenate([a_new, np.zeros((pad, d_in), dtype=np.float32)], axis=0)

        total_sq = float(np.sum(s * s))
        tail_sq = float(np.sum(s[r_eff:] * s[r_eff:])) if r_eff < s.shape[0] else 0.0
        rel_err_svd = math.sqrt(tail_sq / total_sq) if total_sq > 0.0 else 0.0
        dw_frob = math.sqrt(total_sq)
        sv_top = float(s[0]) if s.size > 0 else 0.0
        sv_r = float(s[r_eff - 1]) if r_eff > 0 else 0.0
        sv_r1 = float(s[r_eff]) if r_eff < s.shape[0] else 0.0

        do_verify = (verify_dense_modules < 0) or (idx < verify_dense_modules)
        rel_err_dense: float | None = None
        naive_rel_err: float | None = None
        if do_verify:
            delta_w_ref = c1 * (b1 @ a1) + c2 * (b2 @ a2)
            dw_norm_ref = float(np.linalg.norm(delta_w_ref, ord="fro"))
            diff_norm = float(np.linalg.norm(delta_w_ref - (b_new @ a_new), ord="fro"))
            rel_err_dense = diff_norm / dw_norm_ref if dw_norm_ref > 0.0 else 0.0
            if b1.shape == b2.shape and a1.shape == a2.shape:
                b_naive = w1 * b1 + w2 * b2
                a_naive = w1 * a1 + w2 * a2
                naive_diff = float(np.linalg.norm(delta_w_ref - (b_naive @ a_naive), ord="fro"))
                naive_rel_err = naive_diff / dw_norm_ref if dw_norm_ref > 0.0 else 0.0

        merged_sd[a_key] = np.ascontiguousarray(a_new.astype(out_dtype))
        merged_sd[b_key] = np.ascontiguousarray(b_new.astype(out_dtype))

        module_stats.append(
            {
                "module": prefix,
                "shape": [d_out, d_in],
                "rel_frob_error": rel_err_svd,
                "rel_frob_error_dense": rel_err_dense,
                "naive_param_avg_rel_frob_error": naive_rel_err,
                "energy_retained": 1.0 - rel_err_svd * rel_err_svd,
                "delta_w_frob": dw_frob,
                "delta1_frob": norm1,
                "delta2_frob": norm2,
                "cosine_delta1_delta2": cos_dw,
                "sv_1": sv_top,
                "sv_r": sv_r,
                "sv_r_plus_1": sv_r1,
            }
        )

    return merged_sd, module_stats, "numpy:cpu"


def _summarize_stats(module_stats: list[dict[str, Any]]) -> dict[str, Any]:
    errs = [m["rel_frob_error"] for m in module_stats]
    energies = [m["energy_retained"] for m in module_stats]
    cosines = [m["cosine_delta1_delta2"] for m in module_stats]
    dense_pairs = [
        (m["rel_frob_error"], m["rel_frob_error_dense"])
        for m in module_stats
        if m["rel_frob_error_dense"] is not None
    ]
    naive_errs = [
        m["naive_param_avg_rel_frob_error"]
        for m in module_stats
        if m["naive_param_avg_rel_frob_error"] is not None
    ]

    # Global Frobenius error across all merged modules combined:
    # sqrt(sum ||DeltaW_i - B_i A_i||_F^2) / sqrt(sum ||DeltaW_i||_F^2)
    num_sq = sum((m["rel_frob_error"] * m["delta_w_frob"]) ** 2 for m in module_stats)
    den_sq = sum(m["delta_w_frob"] ** 2 for m in module_stats)
    global_rel_frob = math.sqrt(num_sq / den_sq) if den_sq > 0.0 else 0.0

    by_proj: dict[str, list[float]] = {}
    for m in module_stats:
        proj = m["module"].split(".")[-1]
        by_proj.setdefault(proj, []).append(m["rel_frob_error"])

    worst_mod = max(module_stats, key=lambda m: m["rel_frob_error"])
    summary: dict[str, Any] = {
        "num_modules": len(module_stats),
        "max_rel_frob_error": round(max(errs), 6),
        "median_rel_frob_error": round(statistics.median(errs), 6),
        "mean_rel_frob_error": round(statistics.mean(errs), 6),
        "min_rel_frob_error": round(min(errs), 6),
        "p95_rel_frob_error": round(sorted(errs)[int(0.95 * (len(errs) - 1))], 6),
        "global_rel_frob_error": round(global_rel_frob, 6),
        "min_energy_retained": round(min(energies), 6),
        "median_energy_retained": round(statistics.median(energies), 6),
        "global_energy_retained": round(1.0 - global_rel_frob * global_rel_frob, 6),
        "median_cosine_delta1_delta2": round(statistics.median(cosines), 6),
        "mean_cosine_delta1_delta2": round(statistics.mean(cosines), 6),
        "worst_module": {
            "module": worst_mod["module"],
            "shape": worst_mod["shape"],
            "rel_frob_error": round(worst_mod["rel_frob_error"], 6),
            "cosine_delta1_delta2": round(worst_mod["cosine_delta1_delta2"], 6),
        },
        "by_projection_median_rel_frob_error": {
            k: round(statistics.median(v), 6) for k, v in sorted(by_proj.items())
        },
    }
    if dense_pairs:
        summary["dense_verified_modules"] = len(dense_pairs)
        summary["dense_max_rel_frob_error"] = round(max(d for _, d in dense_pairs), 6)
        summary["dense_median_rel_frob_error"] = round(statistics.median(d for _, d in dense_pairs), 6)
        summary["max_abs_svd_vs_dense_discrepancy"] = round(max(abs(a - d) for a, d in dense_pairs), 8)
    if naive_errs:
        summary["naive_param_avg_median_rel_frob_error"] = round(statistics.median(naive_errs), 6)
        summary["naive_param_avg_max_rel_frob_error"] = round(max(naive_errs), 6)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact Zero-Cross-Term SVD LoRA Adapter Merger")
    parser.add_argument("--adapter-1", type=Path, required=True, help="Adapter 1 dir or .tar.gz")
    parser.add_argument("--adapter-2", type=Path, required=True, help="Adapter 2 dir or .tar.gz")
    parser.add_argument("--w1", type=float, default=0.65, help="Weight on adapter 1 DeltaW (default: 0.65)")
    parser.add_argument("--w2", type=float, default=0.35, help="Weight on adapter 2 DeltaW (default: 0.35)")
    parser.add_argument("--rank", "-r", type=int, default=None, help="Output LoRA rank (default: adapter_1 r)")
    parser.add_argument("--lora-alpha", type=float, default=None, help="Output lora_alpha (default: adapter_1)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output run directory (writes adapter/ inside)")
    parser.add_argument("--tar-out", type=Path, default=None, help="Optional output .tar.gz path for adapter/")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--method", default="qr", choices=["qr", "dense"], help="qr (exact thin-QR SVD) or dense")
    parser.add_argument(
        "--verify-dense-modules",
        type=int,
        default=None,
        help="Verify exact dense DeltaW error on N modules (-1 = all; default: -1 on CUDA, 8 on CPU)",
    )
    args = parser.parse_args()

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="svd_merge_lora_") as tmp_str:
        tmp_root = Path(tmp_str)
        a1_dir = _resolve_adapter_dir(args.adapter_1, tmp_root, "adapter_1")
        a2_dir = _resolve_adapter_dir(args.adapter_2, tmp_root, "adapter_2")

        cfg1 = json.loads((a1_dir / "adapter_config.json").read_text(encoding="utf-8"))
        cfg2 = json.loads((a2_dir / "adapter_config.json").read_text(encoding="utf-8"))
        _validate_configs(cfg1, cfg2)

        target_rank = int(args.rank if args.rank is not None else cfg1["r"])
        target_alpha = args.lora_alpha if args.lora_alpha is not None else cfg1["lora_alpha"]
        if isinstance(target_alpha, float) and target_alpha.is_integer():
            target_alpha = int(target_alpha)

        merged_cfg = dict(cfg1)
        merged_cfg["r"] = target_rank
        merged_cfg["lora_alpha"] = target_alpha
        merged_cfg["inference_mode"] = True

        s1 = _lora_scale(cfg1)
        s2 = _lora_scale(cfg2)
        s_out = _lora_scale(merged_cfg)
        c1 = args.w1 * (s1 / s_out)
        c2 = args.w2 * (s2 / s_out)

        use_torch = False
        try:
            import torch  # noqa: F401
            from safetensors.torch import save_file as st_save_torch  # noqa: F401

            use_torch = True
        except ImportError:
            use_torch = False

        verify_n = args.verify_dense_modules
        if verify_n is None:
            if use_torch:
                import torch

                cuda_active = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
                verify_n = -1 if cuda_active else 8
            else:
                verify_n = 8

        print(
            f"[svd_merge] Merging w1={args.w1} ({args.adapter_1.name}) + w2={args.w2} ({args.adapter_2.name}) "
            f"-> r={target_rank}, alpha={target_alpha} (c1={c1:.4f}, c2={c2:.4f}, method={args.method}, "
            f"verify_dense={verify_n})",
            flush=True,
        )

        if use_torch:
            from safetensors.torch import save_file as st_save_file

            merged_sd, module_stats, backend = _merge_with_torch(
                a1_dir,
                a2_dir,
                c1=c1,
                c2=c2,
                w1=args.w1,
                w2=args.w2,
                target_rank=target_rank,
                device_arg=args.device,
                method=args.method,
                verify_dense_modules=verify_n,
            )
        else:
            from safetensors.numpy import save_file as st_save_file

            merged_sd, module_stats, backend = _merge_with_numpy(
                a1_dir,
                a2_dir,
                c1=c1,
                c2=c2,
                w1=args.w1,
                w2=args.w2,
                target_rank=target_rank,
                method=args.method,
                verify_dense_modules=verify_n,
            )

        out_adapter_dir = args.out_dir / "adapter"
        out_adapter_dir.mkdir(parents=True, exist_ok=True)

        st_save_file(merged_sd, str(out_adapter_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
        (out_adapter_dir / "adapter_config.json").write_text(
            json.dumps(merged_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        copied_files: list[str] = []
        for fname in TOKENIZER_AND_AUX_FILES:
            src_f = a1_dir / fname
            if src_f.is_file():
                shutil.copy2(src_f, out_adapter_dir / fname)
                copied_files.append(fname)

        summary = _summarize_stats(module_stats)
        elapsed = round(time.time() - t0, 2)
        merge_meta = {
            "merge_type": "exact_zero_cross_term_svd_lora",
            "adapter_1": str(args.adapter_1),
            "adapter_2": str(args.adapter_2),
            "w1": args.w1,
            "w2": args.w2,
            "effective_c1": c1,
            "effective_c2": c2,
            "input_r_1": cfg1["r"],
            "input_alpha_1": cfg1["lora_alpha"],
            "input_r_2": cfg2["r"],
            "input_alpha_2": cfg2["lora_alpha"],
            "output_r": target_rank,
            "output_alpha": target_alpha,
            "base_model_name_or_path": merged_cfg["base_model_name_or_path"],
            "method": args.method,
            "backend": backend,
            "copied_aux_files": copied_files,
            "elapsed_seconds": elapsed,
            "summary": summary,
            "per_module": module_stats,
        }
        meta_json = json.dumps(merge_meta, indent=2, ensure_ascii=False) + "\n"
        (out_adapter_dir / "merge_meta.json").write_text(meta_json, encoding="utf-8")
        (args.out_dir / "merge_meta.json").write_text(meta_json, encoding="utf-8")

        if args.tar_out is not None:
            args.tar_out.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(args.tar_out, "w:gz") as tf:
                tf.add(out_adapter_dir, arcname="adapter")
            print(f"[svd_merge] Wrote tarball: {args.tar_out} ({args.tar_out.stat().st_size / 1e6:.2f} MB)", flush=True)

        print(f"[svd_merge] Completed in {elapsed:.2f}s on {backend}", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
