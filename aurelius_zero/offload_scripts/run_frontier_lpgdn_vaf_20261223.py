"""Kaggle Frontier GPU Suite 1 (2026-12-23): LP-GDN v3 + VAF-Loop Proximal (Mandates #1 & #2)."""
import gc, json, math, os, sys, time, urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["AURELIUS_DISABLE_FLA"] = "1"
BASE = "https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero"
for fn in ("train_4b_a1b.py", "frontier_concepts_v3.py"):
    urllib.request.urlretrieve(f"{BASE}/{fn}", fn)
sys.path.insert(0, os.getcwd())
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig
from frontier_concepts_v3 import LoopProductSurpriseGDN, VAFLoopProximal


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


def run_stage_a_mod5(out: dict):
    """Compare ChunkGDN K=2 (independent) vs LP-GDN v3 K=2 + Surp on Mod-5 state tracking."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, nh, n_states = 128, 4, 5
    res = []
    for name, coupled in [("chunk_gdn_k2_fresh", False), ("lp_gdn_v3_k2_surp", True)]:
        torch.manual_seed(42)
        emb = nn.Embedding(n_states, d).to(device)
        gdn = LoopProductSurpriseGDN(d=d, n_heads=nh, max_passes=2 if coupled else 1, chunk_size=16, pass_lora_rank=4).to(device)
        head = nn.Linear(d, n_states).to(device)
        opt = torch.optim.AdamW(list(emb.parameters()) + list(gdn.parameters()) + list(head.parameters()), lr=2e-3)
        t0 = time.time()
        for step in range(350):
            x_tok = torch.randint(0, n_states, (32, 16), device=device)
            y_tok = torch.cumsum(x_tok, dim=1) % n_states
            opt.zero_grad()
            h = emb(x_tok)
            o0, c0 = gdn(h, pass_idx=0)
            o1, _ = gdn(h + o0, pass_idx=(1 if coupled else 0), lp_cache=(c0 if coupled else None))
            loss = F.cross_entropy(head(h + o0 + o1).reshape(-1, n_states), y_tok.reshape(-1))
            loss.backward()
            opt.step()
        accs = {}
        with torch.no_grad():
            for T in (16, 32, 64):
                x_t = torch.randint(0, n_states, (64, T), device=device)
                y_t = torch.cumsum(x_t, dim=1) % n_states
                h = emb(x_t)
                o0, c0 = gdn(h, pass_idx=0)
                o1, _ = gdn(h + o0, pass_idx=(1 if coupled else 0), lp_cache=(c0 if coupled else None))
                pred = head(h + o0 + o1).argmax(dim=-1)
                accs[f"mod5_t{T}"] = round(float((pred == y_t).float().mean().item()), 4)
        row = {"name": name, "elapsed_s": round(time.time() - t0, 1), **accs}
        print("STAGE_A_LPGDN:", json.dumps(row), flush=True)
        res.append(row)
    out["stage_a_lpgdn_mod5"] = res
    save_progress(out)


def run_stage_b_vaf_lm(tr, val, out: dict):
    t_budget = 150.0
    rows = []
    for name, use_vaf in [("unconstrained_k2", False), ("vaf_loop_prox_m8", True)]:
        torch.manual_seed(42)
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=28, top_k=1, h_exp=96,
            vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        vaf = VAFLoopProximal(d=cfg.d, top_m=8, zero_shock_graft=False).cuda().bfloat16() if use_vaf else None
        opt = HybridMuonAdamW(
            m, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
            polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10,
            adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
        )
        vaf_opt = torch.optim.AdamW(vaf.parameters(), lr=3e-4) if vaf is not None else None

        def _fwd_ce(x, y, n_passes=2):
            h = m.emb(x)
            s = h.new_zeros((h.shape[0], h.shape[1], 4, h.shape[2])); s[:, :, 0, :] = h; h = s
            p_end, c_end = cfg.loop_prelude, cfg.loop_prelude + cfg.loop_core
            for bi in range(p_end):
                h, _ = m.blocks[bi](h, pass_idx=0)
            for p_i in range(n_passes):
                if vaf is not None and p_i >= 1:
                    hs0, _ = vaf(h[:, :, 0, :], m.norm, m.emb.weight)
                    h = h.clone(); h[:, :, 0, :] = hs0
                for bi in range(p_end, c_end):
                    h, _ = m.blocks[bi](h, pass_idx=p_i)
            for bi in range(c_end, cfg.n_layers):
                h, _ = m.blocks[bi](h, pass_idx=0)
            return F.cross_entropy(m.head(m.norm(h[:, :, 0, :])).reshape(-1, cfg.vocab_size).float(), y.reshape(-1))

        m.train(); t0 = time.time(); step = 0
        while (time.time() - t0) < t_budget:
            i = (step * 16) % max(1, len(tr) - 16)
            b = tr[i : i + 16].cuda()
            opt.zero_grad()
            if vaf_opt is not None:
                vaf_opt.zero_grad()
            loss = _fwd_ce(b[:, :-1], b[:, 1:], n_passes=2)
            loss.backward()
            opt.step(lr_scale=1.0)
            if vaf_opt is not None:
                vaf_opt.step()
            step += 1

        m.eval()
        row = {"name": name, "steps_done": step}
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3):
                row[f"val_loss_p{p}"] = round(float(_fwd_ce(vb[:, :-1], vb[:, 1:], n_passes=p).item()), 4)
            row["k2_minus_k1"] = round(row["val_loss_p2"] - row["val_loss_p1"], 4)
        print("STAGE_B_VAF:", json.dumps(row), flush=True)
        rows.append(row)
        del m, opt, vaf, vaf_opt; gc.collect(); torch.cuda.empty_cache()
    out["stage_b_vaf_lm"] = rows
    save_progress(out)


def main():
    out = {"suite": "kaggle_frontier_lpgdn_vaf_20261223"}
    run_stage_a_mod5(out)
    tr, val = load_data()
    run_stage_b_vaf_lm(tr, val, out)


if __name__ == "__main__":
    main()
