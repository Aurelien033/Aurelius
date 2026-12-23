"""Kaggle GPU v2 Suite 3 (2026-12-22): Joint-Frob TBPTD (35% K=1 + 65% TBPTD-K2) + RelPH-SympLoop.

Compares 3 arms (150s each) on seed 42:
  1. k1_baseline
  2. full_k2_bptt
  3. joint_frob_tbptd_relph (35% K=1 + 65% TBPTD-K2 detached Pass-0->Pass-1 + linear alpha ramp + RelPH)
"""
import gc, json, math, os, sys, time, urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

os.environ["AURELIUS_DISABLE_FLA"] = "1"
urllib.request.urlretrieve(
    "https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero/train_4b_a1b.py",
    "train_4b_a1b.py",
)
sys.path.insert(0, os.getcwd())
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig, _relph_apply_step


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


def tbptd_k2_loss(m: AureliusZeroLM, x: torch.Tensor, y: torch.Tensor, alpha_k2: float = 1.0) -> torch.Tensor:
    """Joint-Frob TBPTD: Pass 0 gradient stays local; Pass 1 receives detached Pass-0 state + RelPH."""
    h = m.emb(x)
    B, T, D = h.shape
    s = h.new_zeros((B, T, 4, D)); s[:, :, 0, :] = h; h = s
    p_end, c_end = m.cfg.loop_prelude, m.cfg.loop_prelude + m.cfg.loop_core
    for bi in range(c_end):
        h, _ = m.blocks[bi](h, pass_idx=0)
    h_p0 = h
    # Pass 0 -> Pass 1 truncation boundary (TBPTD)
    h_p1_in = h_p0.detach()
    h1 = h_p1_in
    relph_p = torch.zeros_like(h1[:, :, 0, :])
    for bi in range(p_end, c_end):
        h1, _ = m.blocks[bi](h1, pass_idx=1)
    if getattr(m.cfg, "relph_symploop", False):
        hc = h1[:, :, 0, :]
        hn, _ = _relph_apply_step(hc, h_p1_in[:, :, 0, :], relph_p, m.relph_gamma, m.relph_eta)
        d_rp = torch.tanh(m.relph_blend).to(h1.dtype) * (hn - hc)
        h1 = h1.clone(); h1[:, :, 0, :] = h1[:, :, 0, :] + d_rp
    # Linear alpha ramp blends K=1 exit & TBPTD K=2 exit
    h_mix = (1.0 - alpha_k2) * h_p0 + alpha_k2 * h1
    for bi in range(c_end, m.cfg.n_layers):
        h_mix, _ = m.blocks[bi](h_mix, pass_idx=0)
    lg = m.head(m.norm(h_mix[:, :, 0, :]))
    l_k2 = F.cross_entropy(lg.reshape(-1, m.cfg.vocab_size).float(), y.reshape(-1))
    l_k1 = F.cross_entropy(m.head(m.norm(h_p0[:, :, 0, :])).reshape(-1, m.cfg.vocab_size).float(), y.reshape(-1))
    return 0.35 * l_k1 + 0.65 * l_k2


def main():
    tr, val = load_data()
    t_budget = 150.0
    out = {"suite": "kaggle_v2_tbptd_relph_20261222", "arms": []}
    for name, mode in [("k1_baseline", "k1"), ("full_k2_bptt", "k2"), ("joint_frob_tbptd_relph", "tbptd")]:
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=28, top_k=1, h_exp=96,
            vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
            relph_symploop=(mode == "tbptd"),
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        if mode == "tbptd":
            with torch.no_grad():
                m.relph_blend.data.fill_(0.2)
        opt = HybridMuonAdamW(
            m, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
            polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10,
            adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
        )
        m.train(); t0 = time.time(); step = 0
        while (time.time() - t0) < t_budget:
            i = (step * 16) % max(1, len(tr) - 16)
            b = tr[i : i + 16].cuda()
            opt.zero_grad()
            if mode == "k1":
                loss = m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=1)
            elif mode == "k2":
                loss = m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2)
            else:
                frac = min(1.0, (time.time() - t0) / max(1.0, t_budget))
                alpha_k2 = 0.2 + 0.8 * frac
                loss = tbptd_k2_loss(m, b[:, :-1], b[:, 1:], alpha_k2=alpha_k2)
            loss.backward()
            opt.step(lr_scale=1.0)
            step += 1
        dt = max(1e-6, time.time() - t0)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        m.eval()
        row = {
            "name": name,
            "steps_done": step,
            "tok_per_s": round(step * 16 * 256 / dt, 1),
            "peak_mb": round(peak_mb, 1),
        }
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3, 4):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
            row["k2_minus_k1"] = round(row["val_loss_p2"] - row["val_loss_p1"], 4)
        print("V2_TBPTD_ARM:", json.dumps(row), flush=True)
        out["arms"].append(row)
        save_progress(out)
        del m, opt; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
