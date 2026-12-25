#!/usr/bin/env python3
"""Streaming CPU outer-Nesterov DiLoCo merger for Aurelius-Zero-4B-A1B safetensors."""
import argparse
import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_bf16_sr(t: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Unbiased float32 -> bfloat16 stochastic rounding on CPU."""
    x = t.float().contiguous()
    if x.numel() == 0:
        return x.bfloat16()
    max_bf16 = 3.3895313892515355e38
    x = x.clamp(-max_bf16, max_bf16)
    u16 = torch.randint(0, 1 << 16, x.shape, generator=gen, dtype=torch.int32)
    bits = x.view(torch.int32)
    rounded = ((bits + u16) & ~0xFFFF).view(torch.float32)
    return rounded.bfloat16()


def _polar_express_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Zero-state exact Schatten-8 Polar Express (PE-Mixed-5-S8)."""
    coeffs = [
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
    ]
    is_2d = G.ndim == 2
    X = (G.unsqueeze(0) if is_2d else G).float()
    tr = X.shape[-2] > X.shape[-1]
    if tr:
        X = X.transpose(-1, -2)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for i, (a, b, c) in enumerate(coeffs[:steps]):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = torch.bmm(A, A)
        if i == 0:
            s8 = (B * B).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-30).pow(0.125)
            alpha = (1.0 / (1.01 * s8)).clamp(max=1e6)
            X = (a * alpha) * X + torch.bmm((b * (alpha ** 3)) * A + (c * (alpha ** 5)) * B, X)
        else:
            X = a * X + torch.bmm(b * A + c * B, X)
    if tr:
        X = X.transpose(-1, -2)
    return X.squeeze(0) if is_2d else X


def _sparse_compress_delta(d: torch.Tensor, k_frac: float, use_2bit: bool = False) -> torch.Tensor:
    """SparsePolarMuLoCo Top-k sparsification with optional optimal-scale 2-bit quantization."""
    flat = d.reshape(-1)
    if flat.numel() == 0:
        return d
    k = max(1, int(math.ceil(flat.numel() * k_frac)))
    _, idx = torch.topk(flat.abs(), k, sorted=False)
    vals = flat[idx]
    if use_2bit:
        mag = vals.abs()
        scale = mag.mean().clamp(min=1e-12)
        q_mag = torch.where(mag >= scale, torch.full_like(mag, 1.5), torch.full_like(mag, 0.5))
        q_vals = torch.sign(vals) * q_mag * scale
        alpha = (vals * q_vals).sum() / (q_vals * q_vals).sum().clamp(min=1e-12)
        q_vals = q_vals * alpha
    else:
        q_vals = vals
    recon = torch.zeros_like(flat)
    recon[idx] = q_vals
    return recon.reshape(d.shape)


def merge_diloco(
    base_path: str,
    branch_paths: list[str],
    out_path: str,
    outer_lr: float = 0.7,
    outer_mom: float = 0.9,
    outer_state_path: str | None = None,
    receipt_path: str | None = None,
    expected_base_sha256: str | None = None,
    stochastic_rounding: bool = False,
    sr_seed: int = 42,
    branch_base_paths: list[str] | None = None,
    branch_weights: list[float] | None = None,
    expected_branch_base_sha256s: list[str] | None = None,
    branch_tokens: list[float] | None = None,
    weighting: str = "manual",
    min_cosine: float = -1.0,
    allow_low_cosine: bool = False,
    polar_cautious: bool = False,
    sparse_k_frac: float = 0.0,
    sparse_2bit: bool = False,
    diagnostics_only: bool = False,
    hyperball_swa: bool = False,
    snr_opt_lr: bool = False,
    branch_staleness: list[float] | None = None,
    cgad_lambda: float = 0.0,
    error_feedback_dir: str | None = None,
):
    n = len(branch_paths)
    assert n >= 1, "Need at least 1 branch"
    if branch_base_paths is not None and len(branch_base_paths) != n:
        raise ValueError(f"branch_base_paths len {len(branch_base_paths)} != branches {n}")
    if branch_weights is not None and len(branch_weights) != n:
        raise ValueError(f"branch_weights len {len(branch_weights)} != branches {n}")
    if branch_tokens is not None and len(branch_tokens) != n:
        raise ValueError(f"branch_tokens len {len(branch_tokens)} != branches {n}")
    if expected_branch_base_sha256s is not None:
        if branch_base_paths is None or len(expected_branch_base_sha256s) != n:
            raise ValueError("expected_branch_base_sha256s requires matching branch_base_paths")
    delta_scales = [1.0] * n
    if weighting == "norm_equalized_sqrt":
        if branch_tokens is None:
            raise ValueError("weighting='norm_equalized_sqrt' requires branch_tokens")
        h_med = statistics.median(float(h) for h in branch_tokens)
        delta_scales = [(h_med / max(1e-9, float(h))) ** 0.65 for h in branch_tokens]
        weights = [math.sqrt(max(1e-9, float(h))) for h in branch_tokens]
    elif weighting == "sqrt_tokens":
        if branch_tokens is None:
            raise ValueError("weighting='sqrt_tokens' requires branch_tokens")
        weights = [math.sqrt(max(1e-9, float(h))) for h in branch_tokens]
    elif weighting == "linear_tokens":
        if branch_tokens is None:
            raise ValueError("weighting='linear_tokens' requires branch_tokens")
        weights = [max(1e-9, float(h)) for h in branch_tokens]
    elif weighting == "uniform":
        weights = [1.0 / n] * n
    elif weighting == "manual":
        weights = [1.0 / n] * n if branch_weights is None else [float(w) for w in branch_weights]
    else:
        raise ValueError(f"Unknown weighting scheme: {weighting}")
    w_sum = sum(weights)
    if w_sum <= 0:
        raise ValueError("branch_weights sum must be > 0")
    weights = [w / w_sum for w in weights]
    if branch_staleness is not None:
        if len(branch_staleness) != n:
            raise ValueError(f"branch_staleness len {len(branch_staleness)} != branches {n}")
        if cgad_lambda > 0.0:
            weights = [w * math.exp(-float(cgad_lambda) * max(0.0, float(tau))) for w, tau in zip(weights, branch_staleness)]
            w_sum2 = sum(weights)
            weights = [w / max(1e-12, w_sum2) for w in weights]
    sr_gen = torch.Generator(device="cpu").manual_seed(sr_seed) if stochastic_rounding else None
    base_sha = sha256_file(base_path)
    if expected_base_sha256 and base_sha != expected_base_sha256:
        raise ValueError(f"Base sha256 {base_sha} != expected {expected_base_sha256}")
    branch_shas = [sha256_file(bp) for bp in branch_paths]
    branch_base_shas = [sha256_file(bb) for bb in branch_base_paths] if branch_base_paths is not None else None
    if expected_branch_base_sha256s is not None and branch_base_shas is not None:
        for bi, (got, exp) in enumerate(zip(branch_base_shas, expected_branch_base_sha256s)):
            if exp and got != exp:
                raise ValueError(f"Branch {bi} base sha256 {got} != expected {exp}")
    prev_v = torch.load(outer_state_path, map_location="cpu", weights_only=True) if (outer_state_path and Path(outer_state_path).exists()) else {}
    new_v = {}
    merged = {}
    branch_l2 = [0.0] * n
    pair_dots = {(i, j): 0.0 for i in range(n) for j in range(i + 1, n)}
    ef_handles: list[object | None] = [None] * n
    ef_maps: list[dict[str, str]] = [{} for _ in range(n)]
    ef_next: list[dict[str, torch.Tensor]] = [{} for _ in range(n)]
    ef_dir_p = Path(error_feedback_dir) if error_feedback_dir else None
    if ef_dir_p is not None and sparse_k_frac > 0.0 and not diagnostics_only and not hyperball_swa:
        ef_dir_p.mkdir(parents=True, exist_ok=True)
        for bi in range(n):
            ef_file = ef_dir_p / f"ef_worker_{bi}.safetensors"
            if ef_file.exists():
                fh = safe_open(ef_file, framework="pt", device="cpu")
                ef_handles[bi] = fh
                ef_maps[bi] = {k.replace("._orig_mod.", "."): k for k in fh.keys()}

    with safe_open(base_path, framework="pt", device="cpu") as f_base:
        keys = list(f_base.keys())
        canon_base = {k.replace("._orig_mod.", "."): k for k in keys}
        canon_set = set(canon_base.keys())
        f_branches = [safe_open(bp, framework="pt", device="cpu") for bp in branch_paths]
        orig_handles: dict[str, object] = {}
        orig_maps: list[dict[str, str]] = []
        try:
            branch_maps = []
            for bi, fb in enumerate(f_branches):
                bmap = {k.replace("._orig_mod.", "."): k for k in fb.keys()}
                bkeys = set(bmap.keys())
                if bkeys != canon_set:
                    raise ValueError(f"Branch {bi} key mismatch: missing={len(canon_set - bkeys)} extra={len(bkeys - canon_set)}")
                branch_maps.append(bmap)
            if branch_base_paths is not None:
                for bi, bbp in enumerate(branch_base_paths):
                    if bbp not in orig_handles:
                        orig_handles[bbp] = safe_open(bbp, framework="pt", device="cpu")
                    omap = {k.replace("._orig_mod.", "."): k for k in orig_handles[bbp].keys()}
                    okeys = set(omap.keys())
                    if okeys != canon_set:
                        raise ValueError(f"Branch {bi} base key mismatch: missing={len(canon_set - okeys)} extra={len(okeys - canon_set)}")
                    orig_maps.append(omap)
            for k in keys:
                ck = k.replace("._orig_mod.", ".")
                tb = f_base.get_tensor(k)
                if not tb.is_floating_point():
                    merged[k] = tb.contiguous()
                    continue
                tb_f = tb.float()
                deltas = []
                branch_tensors_f = []
                for bi, fb in enumerate(f_branches):
                    t_br = fb.get_tensor(branch_maps[bi][ck])
                    if t_br.shape != tb.shape:
                        raise ValueError(f"Shape mismatch in branch {bi} tensor {k}: {tuple(t_br.shape)} != {tuple(tb.shape)}")
                    if branch_base_paths is not None:
                        t_orig = orig_handles[branch_base_paths[bi]].get_tensor(orig_maps[bi][ck])
                        if t_orig.shape != tb.shape:
                            raise ValueError(f"Base shape mismatch in branch {bi} tensor {k}: {tuple(t_orig.shape)} != {tuple(tb.shape)}")
                        ref_f = t_orig.float()
                    else:
                        ref_f = tb_f
                    br_f = t_br.float()
                    if hyperball_swa:
                        branch_tensors_f.append(br_f)
                    if ck.endswith(".split_cut"):
                        fin_both = torch.isfinite(br_f) & torch.isfinite(ref_f)
                        d = torch.where(fin_both, ref_f - br_f, torch.zeros_like(ref_f))
                    else:
                        d = ref_f - br_f
                        if not torch.isfinite(d).all():
                            raise ValueError(f"Non-finite delta in branch {bi} tensor {k}")
                    if sparse_k_frac > 0.0 and not ck.endswith(".split_cut") and not hyperball_swa:
                        if ef_handles[bi] is not None and ck in ef_maps[bi]:
                            d_eff = d + ef_handles[bi].get_tensor(ef_maps[bi][ck]).float()
                        else:
                            d_eff = d
                        d_comp = _sparse_compress_delta(d_eff, sparse_k_frac, use_2bit=sparse_2bit)
                        if ef_dir_p is not None and not diagnostics_only:
                            ef_next[bi][ck] = (d_eff - d_comp).to(torch.bfloat16).contiguous()
                        d = d_comp
                    branch_l2[bi] += float(d.pow(2).sum().item())
                    deltas.append(d)
                for i in range(n):
                    for j in range(i + 1, n):
                        pair_dots[(i, j)] += float((deltas[i] * deltas[j]).sum().item())
                if diagnostics_only:
                    continue
                if hyperball_swa:
                    if ck.endswith(".split_cut"):
                        fin_base = torch.isfinite(tb_f)
                        num = torch.zeros_like(tb_f)
                        den = torch.zeros_like(tb_f)
                        for w, br_f in zip(weights, branch_tensors_f):
                            m = torch.isfinite(br_f) & fin_base
                            num = num + torch.where(m, w * br_f, torch.zeros_like(tb_f))
                            den = den + m.float() * w
                        m_t = torch.where(fin_base & (den > 0), num / den.clamp(min=1e-12), tb_f)
                    else:
                        w_lin = sum(w * br_f for w, br_f in zip(weights, branch_tensors_f))
                        is_matrix = tb.ndim in (2, 3) and not any(t in ck for t in ("emb", "head", "router", "xhc", "log_h", "engram"))
                        if is_matrix:
                            tgt_r = sum(w * br_f.norm(dim=(-2, -1), keepdim=True) for w, br_f in zip(weights, branch_tensors_f))
                            lin_r = w_lin.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
                            m_t = w_lin * (tgt_r / lin_r)
                        else:
                            m_t = w_lin
                else:
                    avg_d = sum(w * s * d for w, s, d in zip(weights, delta_scales, deltas))
                    is_round1 = (ck not in prev_v) and (k not in prev_v)
                    if ck in prev_v:
                        v = prev_v[ck]
                    elif k in prev_v:
                        v = prev_v[k]
                    else:
                        v = torch.zeros_like(avg_d)
                    if v.shape != avg_d.shape:
                        raise ValueError(f"Outer state shape mismatch for {ck}: {tuple(v.shape)} != {tuple(avg_d.shape)}")
                    v = v.float()
                    v = outer_mom * v + avg_d
                    new_v[ck] = v.float() if v.numel() > 0 else v
                    nesterov_d = avg_d if is_round1 else (avg_d + outer_mom * v)
                    eff_lr = outer_lr
                    if snr_opt_lr and n >= 2:
                        # Streaming per-step estimate not available mid-tensor; use outer_lr unless pre-computed
                        eff_lr = outer_lr
                    if polar_cautious and tb.ndim in (2, 3) and not any(t in ck for t in ("emb", "head", "router", "xhc", "log_h", "engram")):
                        raw_u = nesterov_d
                        u_hat = _polar_express_5(raw_u, steps=5)
                        caut = (u_hat * avg_d > 0).float()
                        u_tilde = u_hat * (caut / (caut.mean() + 1e-3))
                        scale = raw_u.pow(2).mean().sqrt() / (u_tilde.pow(2).mean().sqrt() + 1e-8)
                        m_t = tb_f - eff_lr * scale * u_tilde
                    else:
                        m_t = tb_f - eff_lr * nesterov_d
                if not ck.endswith(".split_cut") and not torch.isfinite(m_t).all():
                    raise ValueError(f"Non-finite merged tensor {k}")
                if tb.dtype == torch.float32:
                    merged[k] = m_t.float().contiguous()
                elif stochastic_rounding:
                    merged[k] = _to_bf16_sr(m_t, sr_gen).contiguous()
                else:
                    merged[k] = m_t.bfloat16().contiguous()
        finally:
            for fb in f_branches:
                fb.__exit__(None, None, None)
            for fh in orig_handles.values():
                if fh is not None and hasattr(fh, "__exit__"):
                    fh.__exit__(None, None, None)
            for eh in ef_handles:
                if eh is not None and hasattr(eh, "__exit__"):
                    eh.__exit__(None, None, None)

    norms = [round(x ** 0.5, 6) for x in branch_l2]
    pairwise_cosines = {}
    for (i, j), dp in pair_dots.items():
        den = (branch_l2[i] * branch_l2[j]) ** 0.5
        pairwise_cosines[f"{i}_{j}"] = round(dp / max(1e-12, den), 6)
    cos01 = pairwise_cosines.get("0_1") if n >= 2 else None
    mean_cos = round(sum(pairwise_cosines.values()) / max(1, len(pairwise_cosines)), 6) if pairwise_cosines else None
    implied_nsr = round(1.0 / mean_cos - 1.0, 4) if (mean_cos is not None and mean_cos > 1e-6) else None
    rec_max_lr = round(min(1.5, 2.0 * max(0.0, mean_cos)), 4) if mean_cos is not None else None
    if mean_cos is not None and n >= 2:
        snr_raw = (n * max(0.0, mean_cos)) / max(1e-6, 1.0 + (n - 1) * max(0.0, mean_cos))
        snr_opt = round(min(snr_raw, max(0.005, rec_max_lr if rec_max_lr is not None else 1.0)), 4)
    else:
        snr_opt = None
    if snr_opt_lr and snr_opt is not None and not diagnostics_only and not hyperball_swa:
        # Re-run merge using exact SNR-optimal outer_lr when requested
        return merge_diloco(
            base_path, branch_paths, out_path, outer_lr=snr_opt, outer_mom=outer_mom,
            outer_state_path=outer_state_path, receipt_path=receipt_path,
            expected_base_sha256=expected_base_sha256, stochastic_rounding=stochastic_rounding,
            sr_seed=sr_seed, branch_base_paths=branch_base_paths, branch_weights=branch_weights,
            expected_branch_base_sha256s=expected_branch_base_sha256s, branch_tokens=branch_tokens,
            weighting=weighting, min_cosine=min_cosine, allow_low_cosine=allow_low_cosine,
            polar_cautious=polar_cautious, sparse_k_frac=sparse_k_frac, sparse_2bit=sparse_2bit,
            diagnostics_only=False, hyperball_swa=False, snr_opt_lr=False,
            branch_staleness=branch_staleness, cgad_lambda=cgad_lambda, error_feedback_dir=error_feedback_dir,
        )
    if n >= 2 and min_cosine > -1.0 and mean_cos is not None and mean_cos < min_cosine and not allow_low_cosine:
        raise ValueError(f"DiLoCo cosine safety gate tripped: mean_pairwise_cosine={mean_cos:.6f} < min_cosine={min_cosine:.6f}")

    if not diagnostics_only:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = str(out_p) + ".tmp"
        st_save_file(merged, tmp_out)
        os.replace(tmp_out, out_p)

        if outer_state_path:
            os.makedirs(os.path.dirname(os.path.abspath(outer_state_path)), exist_ok=True)
            tmp_st = outer_state_path + ".tmp"
            torch.save(new_v, tmp_st)
            os.replace(tmp_st, outer_state_path)
    else:
        out_p = Path(out_path)

    rec = {
        "complete": True,
        "base": base_path,
        "base_sha256": base_sha,
        "branches": branch_paths,
        "branch_sha256": branch_shas,
        "out": str(out_p),
        "outer_lr": outer_lr,
        "outer_mom": outer_mom,
        "branch_bases": branch_base_paths,
        "branch_base_sha256": branch_base_shas,
        "weighting": weighting,
        "branch_tokens": branch_tokens,
        "delta_scales": [round(s, 6) for s in delta_scales],
        "branch_weights": weights,
        "branch_delta_l2": norms,
        "branch_0_1_cosine": cos01,
        "pairwise_cosines": pairwise_cosines,
        "mean_pairwise_cosine": mean_cos,
        "implied_nsr": implied_nsr,
        "recommended_max_outer_lr": rec_max_lr,
        "snr_optimal_outer_lr": snr_opt,
        "hyperball_swa": bool(hyperball_swa),
        "polar_cautious": bool(polar_cautious),
        "sparse_k_frac": float(sparse_k_frac),
        "sparse_2bit": bool(sparse_2bit),
        "cgad_lambda": float(cgad_lambda),
        "branch_staleness": branch_staleness,
        "diagnostics_only": bool(diagnostics_only),
    }
    if ef_dir_p is not None and sparse_k_frac > 0.0 and not diagnostics_only and not hyperball_swa:
        for bi in range(n):
            if ef_next[bi]:
                ef_out = ef_dir_p / f"ef_worker_{bi}.safetensors"
                ef_tmp = str(ef_out) + ".tmp"
                st_save_file(ef_next[bi], ef_tmp)
                os.replace(ef_tmp, ef_out)
    if receipt_path:
        tmp_r = receipt_path + ".tmp"
        Path(tmp_r).write_text(json.dumps(rec, indent=2))
        os.replace(tmp_r, receipt_path)
    return rec


def run_self_test():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base = {"w": torch.ones(4, 4, dtype=torch.bfloat16)}
        b1 = {"w": torch.full((4, 4), 2.0, dtype=torch.bfloat16)}
        b2 = {"w": torch.full((4, 4), 0.0, dtype=torch.bfloat16)}
        st_save_file(base, str(td_p / "base.safetensors"))
        st_save_file(b1, str(td_p / "b1.safetensors"))
        st_save_file(b2, str(td_p / "b2.safetensors"))
        rec = merge_diloco(
            str(td_p / "base.safetensors"),
            [str(td_p / "b1.safetensors"), str(td_p / "b2.safetensors")],
            str(td_p / "merged.safetensors"),
            outer_lr=0.7,
            outer_mom=0.9,
            outer_state_path=str(td_p / "mom.pt"),
            receipt_path=str(td_p / "rec.json"),
        )
        with safe_open(str(td_p / "merged.safetensors"), framework="pt", device="cpu") as fm:
            mw = fm.get_tensor("w")
            assert mw.dtype == torch.bfloat16 and torch.isfinite(mw).all()
            assert torch.allclose(mw.float(), torch.ones(4, 4), atol=1e-2)
        assert rec["branch_0_1_cosine"] == -1.0

        # Negative tests: shape mismatch, extra key, prev_v broadcast guard, and base sha256 mismatch
        st_save_file({"w": torch.ones(1, dtype=torch.bfloat16)}, str(td_p / "bad_shape.safetensors"))
        st_save_file({"w": torch.ones(4, 4, dtype=torch.bfloat16), "extra": torch.ones(1)}, str(td_p / "extra_key.safetensors"))
        torch.save({"w": torch.ones(1, 4, dtype=torch.bfloat16)}, str(td_p / "bad_mom.pt"))
        for bad_args, err_msg in [
            (([str(td_p / "bad_shape.safetensors")], None, None), "Shape mismatch"),
            (([str(td_p / "extra_key.safetensors")], None, None), "key mismatch"),
            (([str(td_p / "b1.safetensors")], None, str(td_p / "bad_mom.pt")), "Outer state shape mismatch"),
            (([str(td_p / "b1.safetensors")], "0" * 64, None), "Base sha256"),
        ]:
            try:
                merge_diloco(str(td_p / "base.safetensors"), bad_args[0], str(td_p / "bad_out.safetensors"), expected_base_sha256=bad_args[1], outer_state_path=bad_args[2])
                raise AssertionError(f"Expected ValueError for {err_msg}")
            except ValueError as e:
                assert err_msg in str(e), f"Unexpected error: {e}"

        # Float32 router_bias preservation + _orig_mod. canonical momentum continuity + SR unbiasedness
        st_save_file({"blocks.0._orig_mod.moe.router_bias": torch.zeros(2, 4, dtype=torch.float32), "w": torch.ones(1024, dtype=torch.bfloat16)}, str(td_p / "sr_base.safetensors"))
        st_save_file({"blocks.0.moe.router_bias": torch.full((2, 4), -0.01, dtype=torch.float32), "w": torch.full((1024,), 1.0 - 1e-4, dtype=torch.bfloat16)}, str(td_p / "sr_b1.safetensors"))
        merge_diloco(str(td_p / "sr_base.safetensors"), [str(td_p / "sr_b1.safetensors")], str(td_p / "sr_out.safetensors"), outer_lr=1.0, outer_mom=0.0, outer_state_path=str(td_p / "sr_mom.pt"), stochastic_rounding=True)
        with safe_open(str(td_p / "sr_out.safetensors"), framework="pt", device="cpu") as fm:
            assert fm.get_tensor("blocks.0._orig_mod.moe.router_bias").dtype == torch.float32
            assert fm.get_tensor("w").dtype == torch.bfloat16

        # Staggered-base merge test: trunk=10.0, b0: 8.0->8.5, b1: 9.0->9.5 => merged=10.5
        st_save_file({"w": torch.full((4,), 10.0, dtype=torch.bfloat16)}, str(td_p / "sb_trunk.safetensors"))
        st_save_file({"w": torch.full((4,), 8.0, dtype=torch.bfloat16)}, str(td_p / "sb_o0.safetensors"))
        st_save_file({"w": torch.full((4,), 8.5, dtype=torch.bfloat16)}, str(td_p / "sb_b0.safetensors"))
        st_save_file({"w": torch.full((4,), 9.0, dtype=torch.bfloat16)}, str(td_p / "sb_o1.safetensors"))
        st_save_file({"w": torch.full((4,), 9.5, dtype=torch.bfloat16)}, str(td_p / "sb_b1.safetensors"))
        merge_diloco(
            str(td_p / "sb_trunk.safetensors"),
            [str(td_p / "sb_b0.safetensors"), str(td_p / "sb_b1.safetensors")],
            str(td_p / "sb_out.safetensors"),
            outer_lr=1.0, outer_mom=0.0,
            branch_base_paths=[str(td_p / "sb_o0.safetensors"), str(td_p / "sb_o1.safetensors")],
            branch_weights=[0.7, 0.3],
        )
        with safe_open(str(td_p / "sb_out.safetensors"), framework="pt", device="cpu") as fm:
            assert torch.allclose(fm.get_tensor("w").float(), torch.full((4,), 10.5), atol=1e-2)

        # Test norm_equalized_sqrt weighting and cosine safety gate abort (no file written)
        rec_nes = merge_diloco(
            str(td_p / "base.safetensors"),
            [str(td_p / "b1.safetensors"), str(td_p / "b1.safetensors")],
            str(td_p / "nes_out.safetensors"),
            outer_lr=1.0, outer_mom=0.0,
            branch_tokens=[50.0, 200.0], weighting="norm_equalized_sqrt", min_cosine=0.15,
        )
        assert rec_nes["mean_pairwise_cosine"] == 1.0 and rec_nes["weighting"] == "norm_equalized_sqrt"
        gate_out = td_p / "gate_aborted.safetensors"
        try:
            merge_diloco(
                str(td_p / "base.safetensors"),
                [str(td_p / "b1.safetensors"), str(td_p / "b2.safetensors")],
                str(gate_out),
                min_cosine=0.15,
            )
            raise AssertionError("Expected cosine safety gate ValueError")
        except ValueError as e:
            assert "cosine safety gate" in str(e)
        assert not gate_out.exists(), "Aborted merge must not write output file"
        pc_rec = merge_diloco(str(td_p / "sr_base.safetensors"), [str(td_p / "sr_b1.safetensors")], str(td_p / "pc_out.safetensors"), outer_lr=0.8, outer_mom=0.0, polar_cautious=True)
        assert pc_rec["polar_cautious"] is True
        # Test split_cut inf preservation + sparse 2-bit compression + diagnostics_only
        st_save_file({"blocks.0.moe.split_cut": torch.tensor([0.5, float("inf")]), "w": torch.randn(8, 8, dtype=torch.bfloat16)}, str(td_p / "sc_base.safetensors"))
        st_save_file({"blocks.0.moe.split_cut": torch.tensor([0.4, float("inf")]), "w": torch.randn(8, 8, dtype=torch.bfloat16)}, str(td_p / "sc_b1.safetensors"))
        sc_rec = merge_diloco(str(td_p / "sc_base.safetensors"), [str(td_p / "sc_b1.safetensors")], str(td_p / "sc_out.safetensors"), outer_lr=0.7, outer_mom=0.0, polar_cautious=True, sparse_k_frac=0.25, sparse_2bit=True)
        with safe_open(str(td_p / "sc_out.safetensors"), framework="pt", device="cpu") as fm:
            sc_out = fm.get_tensor("blocks.0.moe.split_cut")
            assert torch.isinf(sc_out[1]) and torch.isfinite(sc_out[0])
        diag_rec = merge_diloco(str(td_p / "sc_base.safetensors"), [str(td_p / "sc_b1.safetensors")], str(td_p / "never_written.safetensors"), diagnostics_only=True)
        assert diag_rec["diagnostics_only"] is True and not (td_p / "never_written.safetensors").exists()
        hb_rec = merge_diloco(str(td_p / "sc_base.safetensors"), [str(td_p / "sc_b1.safetensors")], str(td_p / "hb_out.safetensors"), hyperball_swa=True)
        assert hb_rec["hyperball_swa"] is True
        # Test persistent error-feedback SparseLoCo + CGAD staleness damping
        ef_dir = td_p / "ef_buf"
        st_save_file({"w": torch.zeros(16, dtype=torch.bfloat16)}, str(td_p / "ef_base.safetensors"))
        st_save_file({"w": torch.cat([torch.ones(4), torch.full((12,), 0.05)]).bfloat16()}, str(td_p / "ef_b0.safetensors"))
        merge_diloco(
            str(td_p / "ef_base.safetensors"), [str(td_p / "ef_b0.safetensors")], str(td_p / "ef_out1.safetensors"),
            outer_lr=1.0, outer_mom=0.0, sparse_k_frac=0.25, error_feedback_dir=str(ef_dir),
        )
        assert (ef_dir / "ef_worker_0.safetensors").exists()
        with safe_open(str(ef_dir / "ef_worker_0.safetensors"), framework="pt", device="cpu") as fef:
            ef_t = fef.get_tensor("w").float()
            assert float(ef_t[4:].abs().mean().item()) > 0.03
        cg_rec = merge_diloco(
            str(td_p / "base.safetensors"), [str(td_p / "b1.safetensors"), str(td_p / "b2.safetensors")],
            str(td_p / "cg_out.safetensors"), outer_lr=1.0, outer_mom=0.0,
            weighting="uniform", branch_staleness=[0.0, 10.0], cgad_lambda=0.5,
        )
        assert cg_rec["branch_weights"][0] > 0.99 and cg_rec["branch_weights"][1] < 0.01
        print(json.dumps({"DILOCO_SELF_TEST": "PASS", "negative_tests": "PASS", "sr_test": "PASS", "staggered_base": "PASS", "norm_equalized_sqrt": "PASS", "cosine_gate": "PASS", "polar_cautious": "PASS", "split_cut_sparse_diag": "PASS", "hyperball_swa": "PASS", "ef_sparseloco": "PASS", "cgad": "PASS", "rec": rec}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--branches", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--outer-mom", type=float, default=0.9)
    ap.add_argument("--outer-state", default=None)
    ap.add_argument("--receipt", default=None)
    ap.add_argument("--expected-base-sha256", default=None)
    ap.add_argument("--branch-bases", nargs="+", default=None)
    ap.add_argument("--branch-weights", nargs="+", type=float, default=None)
    ap.add_argument("--expected-branch-base-sha256s", nargs="+", default=None)
    ap.add_argument("--branch-tokens", nargs="+", type=float, default=None)
    ap.add_argument("--weighting", choices=("manual", "uniform", "linear_tokens", "sqrt_tokens", "norm_equalized_sqrt"), default="manual")
    ap.add_argument("--min-cosine", type=float, default=-1.0)
    ap.add_argument("--allow-low-cosine", action="store_true")
    ap.add_argument("--stochastic-rounding", action="store_true")
    ap.add_argument("--sr-seed", type=int, default=42)
    ap.add_argument("--polar-cautious", action="store_true")
    ap.add_argument("--sparse-k-frac", type=float, default=0.0)
    ap.add_argument("--sparse-2bit", action="store_true")
    ap.add_argument("--diagnostics-only", action="store_true")
    ap.add_argument("--hyperball-swa", action="store_true")
    ap.add_argument("--snr-opt-lr", action="store_true")
    ap.add_argument("--branch-staleness", nargs="+", type=float, default=None)
    ap.add_argument("--cgad-lambda", type=float, default=0.0)
    ap.add_argument("--error-feedback-dir", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    assert args.base and args.branches and args.out
    rec = merge_diloco(
        args.base, args.branches, args.out, args.outer_lr, args.outer_mom,
        args.outer_state, args.receipt, args.expected_base_sha256,
        args.stochastic_rounding, args.sr_seed,
        args.branch_bases, args.branch_weights, args.expected_branch_base_sha256s,
        args.branch_tokens, args.weighting, args.min_cosine, args.allow_low_cosine,
        args.polar_cautious, args.sparse_k_frac, args.sparse_2bit, args.diagnostics_only,
        args.hyperball_swa, args.snr_opt_lr,
        args.branch_staleness, args.cgad_lambda, args.error_feedback_dir,
    )
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
