"""Kaggle GPU v2 Suite 1 (2026-12-22): PE-Mixed-5-S8 + NorMuon-v2 + Rank-1 Core Cap & Deadzone SSBR.

Self-contained: downloads train_4b_a1b.py from origin/main, loads /kaggle/input shards
(with HF Hub fallback), and compares 3 arms (150s each) on seed 42:
  1. leg1_baseline
  2. pe_s8_normuon_v2 (exact zero-state Schatten-8 Polar Express from Step-1 B=A@A + r_cap=2.0)
  3. pe_s8_normuon_v2_core_cap (+ Rank-1 Core Cap [5.0, 12.0] + Deadzone Frob SSBR 0.55 + core_wd*0.25)
"""
import gc, json, math, os, sys, time, urllib.request
from pathlib import Path
import numpy as np
import torch

os.environ["AURELIUS_DISABLE_FLA"] = "1"
urllib.request.urlretrieve(
    "https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero/train_4b_a1b.py",
    "train_4b_a1b.py",
)
sys.path.insert(0, os.getcwd())
import train_4b_a1b as t4b
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig


def save_progress(out: dict):
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)


def load_data():
    bins = sorted(Path("/kaggle/input").rglob("*.bin")) if Path("/kaggle/input").exists() else []
    tr_bins = [b for b in bins if "val" not in b.name.lower()]
    if tr_bins:
        src = tr_bins[0]
    else:
        from huggingface_hub import hf_hub_download
        src = Path(hf_hub_download(
            "Aurelien33/aurelius-k4pool-private",
            "aurelius_zero/stage2_v3_stable/train_0000.bin",
            repo_type="dataset",
            token=os.environ.get("HF_TOKEN") or None,
            local_dir="/content/data",
        ))
    tr_arr = np.memmap(src, dtype=np.uint16, mode="r")
    n_tr = min(len(tr_arr) // 257, 12000)
    all_t = torch.from_numpy(np.array(tr_arr[: n_tr * 257], dtype=np.int64).reshape(n_tr, 257))
    return all_t[:-64], all_t[-64:]


# Exact Polar Express 5-step coefficients (safe, state-free, Schatten-8 normalized)
_PE_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def pe_mixed5_s8(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Zero-state exact Schatten-8 Polar Express (0 extra GEMMs, 0 NaNs)."""
    Xf = G.float()
    transposed = Xf.size(-2) > Xf.size(-1)
    if transposed:
        Xf = Xf.transpose(-2, -1)
    nrm = Xf.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    X = Xf / nrm
    for i in range(steps):
        a, b, c = _PE_COEFFS[min(i, len(_PE_COEFFS) - 1)]
        A = X @ X.transpose(-2, -1)
        B = A @ A
        if i == 0:
            # Extract exact Schatten-8 spectral proxy from Step-1 intermediate B=A@A
            s8 = B.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1).pow(0.25).clamp(min=0.8, max=1.02)
            X = X / s8
            A = A / (s8 * s8)
            B = B / (s8 * s8 * s8 * s8)
        X = a * X + (b * A + c * B) @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


@torch.no_grad()
def core_sigma_stats(m: AureliusZeroLM) -> tuple[float, float]:
    smaxs = []
    for bi in range(m.cfg.loop_prelude, m.cfg.loop_prelude + m.cfg.loop_core):
        for _, p in m.blocks[bi].mix.named_parameters():
            if p.ndim == 2 and min(p.shape) >= 64:
                smaxs.append(float(torch.linalg.svdvals(p.float())[0].item()))
    return (round(max(smaxs), 3), round(min(smaxs), 3)) if smaxs else (0.0, 0.0)


@torch.no_grad()
def apply_core_cap_and_deadzone_ssbr(m: AureliusZeroLM, s_lo: float = 5.0, s_hi: float = 12.0, dz: float = 0.55):
    for bi in range(m.cfg.loop_prelude, m.cfg.loop_prelude + m.cfg.loop_core):
        for _, p in m.blocks[bi].mix.named_parameters():
            if p.ndim == 2 and min(p.shape) >= 64:
                wf = p.float()
                u, s, vh = torch.linalg.svd(wf, full_matrices=False)
                smax = float(s[0].item())
                if smax > s_hi:
                    p.copy_((wf * (s_hi / smax)).to(p.dtype))
                elif smax < s_lo:
                    frob0 = wf.norm().clamp_min(1e-8)
                    sc = s.clamp(min=s.mean() * dz)
                    wn = (u * sc.unsqueeze(-2)) @ vh
                    wn = wn * (frob0 / wn.norm().clamp_min(1e-8))
                    p.copy_(wn.to(p.dtype))


def main():
    tr, val = load_data()
    t_budget = 150.0
    out = {"suite": "kaggle_v2_pe_s8_normuon_20261222", "arms": []}
    for name, use_pe_s8, use_core_cap in [
        ("leg1_baseline", False, False),
        ("pe_s8_normuon_v2", True, False),
        ("pe_s8_normuon_v2_core_cap", True, True),
    ]:
        torch.manual_seed(42)
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=28, top_k=1, h_exp=96,
            vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        opt = HybridMuonAdamW(
            m, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
            polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10,
            adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
        )
        orig_ns = getattr(t4b, "_polar_express", None)
        if use_pe_s8 and orig_ns is not None:
            t4b._polar_express = lambda G, steps=5: pe_mixed5_s8(G, steps=steps)
        nan_count = 0
        m.train(); t0 = time.time(); step = 0
        try:
            while (time.time() - t0) < t_budget:
                i = (step * 16) % max(1, len(tr) - 16)
                b = tr[i : i + 16].cuda()
                opt.zero_grad()
                loss = m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2)
                if not torch.isfinite(loss):
                    nan_count += 1
                    continue
                loss.backward()
                if use_pe_s8:
                    # NorMuon-v2 row-ratio cap r_cap=2.0 on core 2D grads
                    with torch.no_grad():
                        for bi in range(cfg.loop_prelude, cfg.loop_prelude + cfg.loop_core):
                            for _, p in m.blocks[bi].mix.named_parameters():
                                if p.ndim == 2 and p.grad is not None and min(p.shape) >= 64:
                                    rn = p.grad.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
                                    med = rn.median().clamp_min(1e-8)
                                    cap = (2.0 * med / rn).clamp(max=1.0)
                                    p.grad.mul_(cap.to(p.grad.dtype))
                opt.step(lr_scale=1.0)
                if use_core_cap and step > 0 and step % 25 == 0:
                    apply_core_cap_and_deadzone_ssbr(m, s_lo=5.0, s_hi=12.0, dz=0.55)
                step += 1
        finally:
            if orig_ns is not None:
                t4b._polar_express = orig_ns

        m.eval()
        s_max, s_min = core_sigma_stats(m)
        row = {
            "name": name,
            "steps_done": step,
            "nan_count": nan_count,
            "core_max_sigma_max": s_max,
            "core_min_sigma_max": s_min,
        }
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
        print("V2_PE_S8_ARM:", json.dumps(row), flush=True)
        out["arms"].append(row)
        save_progress(out)
        del m, opt; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
