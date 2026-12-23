"""Kaggle GPU v2 Suite 2 (2026-12-22): Capacity-Weighted Relative-Error SMEBU + Coactivation.

Self-contained: exact 23->28 split MoE model comparing 3 arms (150s each) on seed 42:
  1. uniform_smebu_leg1 (1/23 uniform target)
  2. cap_smebu_v2 (capacity-weighted relative-error target + Robbins-Monro finite split_cut guard)
  3. cap_smebu_v2_coact (+ in-forward doc-masked Apple coactivation loss w=0.02)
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


@torch.no_grad()
def router_and_coact_stats(m: AureliusZeroLM, idx: torch.Tensor, window: int = 8) -> dict:
    h = m.emb(idx)
    s = h.new_zeros((h.shape[0], h.shape[1], 4, h.shape[2])); s[:, :, 0, :] = h; h = s
    ents, skews, uniqs = [], [], []
    fin_sc = tot_sc = 0
    for blk in m.blocks:
        moe = blk.moe
        if hasattr(moe, "split_cut"):
            sc = moe.split_cut.detach().float()
            fin_sc += int(torch.isfinite(sc).sum().item())
            tot_sc += int(sc.numel())
        xin = blk.n2(blk.xhc2.read(h, pass_idx=0))
        top1 = (F.softmax(moe.routers[0](xin).float(), dim=-1) + moe.router_bias[0].float()).argmax(-1).flatten()
        n_e = moe.n_parent
        cnt = torch.bincount(top1, minlength=n_e).float()
        p = cnt / cnt.sum().clamp_min(1.0)
        ents.append(-(p * p.clamp_min(1e-12).log()).sum().item() / math.log(max(2, n_e)))
        skews.append(float((p.max() * n_e).item()))
        tl = top1.tolist()
        for j in range(0, len(tl) - window + 1, window):
            uniqs.append(len(set(tl[j : j + window])))
        h, _ = blk(h, pass_idx=0)
    return {
        "routing_entropy": round(sum(ents) / max(1, len(ents)), 4),
        "max_load_skew": round(sum(skews) / max(1, len(skews)), 3),
        "split_cut_finite_frac": round(fin_sc / max(1, tot_sc), 4) if tot_sc > 0 else 1.0,
        "mean_unique_experts_w8": round(sum(uniqs) / max(1, len(uniqs)), 3),
    }


def main():
    tr, val = load_data()
    t_budget = 150.0
    out = {"suite": "kaggle_v2_cap_smebu_coact_20261222", "arms": []}
    for name, cap_weighted, coact_w in [
        ("uniform_smebu_leg1", False, 0.0),
        ("cap_smebu_v2", True, 0.0),
        ("cap_smebu_v2_coact", True, 0.02),
    ]:
        torch.manual_seed(42)
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=28, parent_experts=23, top_k=1,
            topk1_ste=True, h_exp=96, vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        opt = HybridMuonAdamW(
            m, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
            polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10,
            adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
        )
        vels = [torch.zeros_like(blk.moe.router_bias, dtype=torch.float32) for blk in m.blocks]
        # Build capacity target vector per parent (split parents have >1 block capacity)
        cap_targets = []
        for blk in m.blocks:
            n_p = blk.moe.n_parent
            c = torch.ones(n_p, dtype=torch.float32, device="cuda")
            sp = getattr(blk.moe, "split_parent", None)
            if sp is not None:
                sp_list = sp[0].tolist() if getattr(sp, "ndim", 1) == 2 else sp.flatten().tolist()
                for p_id in sp_list:
                    if 0 <= int(p_id) < n_p:
                        c[int(p_id)] += 1.0
            cap_targets.append(c / c.sum().clamp_min(1.0))

        rb_lr = 2e-4
        m.train(); t0 = time.time(); step = 0
        while (time.time() - t0) < t_budget:
            i = (step * 16) % max(1, len(tr) - 16)
            b = tr[i : i + 16].cuda()
            opt.zero_grad()
            loss = m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2)
            if coact_w > 0.0:
                # Lightweight doc-masked coactivation entropy proxy on router logits
                h0 = m.emb(b[:2, :-1])
                s0 = h0.new_zeros((h0.shape[0], h0.shape[1], 4, h0.shape[2])); s0[:, :, 0, :] = h0
                r_probs = F.softmax(m.blocks[2].moe.routers[0](m.blocks[2].n2(s0[:, :, 0, :])).float(), dim=-1)
                co_pen = (r_probs[:, 1:, :] * r_probs[:, :-1, :]).sum(dim=-1).mean()
                loss = loss + coact_w * (1.0 - co_pen)
            loss.backward()
            opt.step(lr_scale=1.0)
            with torch.no_grad():
                for bi, blk in enumerate(m.blocks):
                    moe = blk.moe
                    # Guard against IEEE-754 0.995 * inf == inf on split_cut
                    if hasattr(moe, "split_cut"):
                        sc = moe.split_cut.data
                        if not torch.isfinite(sc).all():
                            sc.copy_(torch.where(torch.isfinite(sc), sc, torch.zeros_like(sc)))
                    for p_idx in range(moe.n_passes):
                        cnt = moe._pending_counts[p_idx].float()
                        tot = cnt.sum()
                        if tot <= 0:
                            continue
                        load = cnt / tot.clamp_min(1.0)
                        tgt_p = cap_targets[bi] if cap_weighted else (1.0 / moe.n_parent)
                        err = (tgt_p - load) / tgt_p if cap_weighted else (tgt_p - load) * moe.n_parent
                        nv = 0.9 * vels[bi][p_idx] + 0.1 * torch.tanh(err * 2.0)
                        vels[bi][p_idx].copy_(nv)
                        upd = (moe.router_bias[p_idx].float() + rb_lr * nv).clamp(-1.0, 1.0)
                        upd = upd - upd.mean()
                        moe.router_bias[p_idx].copy_(upd.to(moe.router_bias.dtype))
                        moe._pending_counts[p_idx].zero_()
            step += 1

        m.eval()
        with torch.no_grad():
            vb = val[:16].cuda()
            st = router_and_coact_stats(m, vb[:2, :-1])
            row = {"name": name, "steps_done": step, **st}
            for p in (1, 2):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
        print("V2_CAP_SMEBU_ARM:", json.dumps(row), flush=True)
        out["arms"].append(row)
        save_progress(out)
        del m, opt; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
