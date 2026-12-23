"""Kaggle GPU v2 Suite 4 (2026-12-22): Multi-Scale ChunkGDN + Per-Head GQA Log-Scaling.

Trains at seq_len=256 (150s/arm, seed 42), evaluates zero-shot length extrapolation
at 256 -> 512 -> 1024 and associative recall at distances 32, 128, 256.
  1. leg1_gdn_gqa (gqa_log_scaling_alpha=0.0)
  2. gqa_log_alpha012 (gqa_log_scaling_alpha=0.12, n_floor=256)
  3. multiscale_gdn_gqa_v2 (+ damping-aware multi-scale GDN a_proj.bias 0.70..0.999)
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
    tr = torch.from_numpy(np.array(tr_arr[: n_tr * 257], dtype=np.int64).reshape(n_tr, 257))
    # Build contiguous long-context eval slices (1025 tokens each)
    n_long = min(len(tr_arr) // 1025, 16)
    val_long = torch.from_numpy(np.array(tr_arr[-n_long * 1025 :], dtype=np.int64).reshape(n_long, 1025))
    return tr[:-64], val_long


@torch.no_grad()
def eval_recall(m: AureliusZeroLM, distances=(32, 128, 256), n_trials: int = 8) -> dict:
    res = {}
    for dist in distances:
        hits = 0
        for ti in range(n_trials):
            torch.manual_seed(2000 + dist + ti)
            k = int(torch.randint(10, m.cfg.vocab_size, (1,)).item())
            v = int(torch.randint(10, m.cfg.vocab_size, (1,)).item())
            noise = torch.randint(10, m.cfg.vocab_size, (1, dist), device="cuda")
            seq = torch.cat([torch.tensor([[2, k, v]], device="cuda"), noise, torch.tensor([[k]], device="cuda")], dim=1)
            h = m.emb(seq)
            s = h.new_zeros((1, seq.shape[1], 4, h.shape[2])); s[:, :, 0, :] = h; h = s
            for bi in range(m.cfg.loop_prelude):
                h, _ = m.blocks[bi](h, pass_idx=0)
            for p_i in range(2):
                for bi in range(m.cfg.loop_prelude, m.cfg.loop_prelude + m.cfg.loop_core):
                    h, _ = m.blocks[bi](h, pass_idx=p_i)
            for bi in range(m.cfg.loop_prelude + m.cfg.loop_core, m.cfg.n_layers):
                h, _ = m.blocks[bi](h, pass_idx=0)
            pred = int(m.head(m.norm(h[:, -1, 0, :])).argmax(dim=-1).item())
            if pred == v:
                hits += 1
        res[f"recall_d{dist}"] = round(hits / n_trials, 4)
    return res


def main():
    tr, val_long = load_data()
    t_budget = 150.0
    out = {"suite": "kaggle_v2_multiscale_gdn_gqa_20261222", "arms": []}
    for name, gqa_alpha, multiscale in [
        ("leg1_gdn_gqa", 0.0, False),
        ("gqa_log_alpha012", 0.12, False),
        ("multiscale_gdn_gqa_v2", 0.12, True),
    ]:
        torch.manual_seed(42)
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=28, top_k=1, h_exp=96,
            vocab_size=32768, seq_len=1024, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
            gqa_log_scaling_alpha=gqa_alpha, gqa_log_scaling_n_floor=256,
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        if multiscale:
            with torch.no_grad():
                for blk in m.blocks:
                    if not blk.is_attn and hasattr(blk.mix, "a_proj"):
                        nh = blk.mix.nh
                        alphas = torch.exp(torch.linspace(math.log(0.70), math.log(0.999), nh, device="cuda"))
                        blk.mix.a_proj.bias.copy_(torch.log(torch.expm1(-torch.log(alphas)).clamp(min=1e-6)))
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
            m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2).backward()
            opt.step(lr_scale=1.0)
            step += 1

        m.eval()
        row = {"name": name, "steps_done": step}
        with torch.no_grad():
            for L in (256, 512, 1024):
                vl = val_long[:4, : L + 1].cuda()
                row[f"val_loss_{L}"] = round(float(m.forward_loss(vl[:, :-1], vl[:, 1:], eval_passes=2).item()), 4)
            row.update(eval_recall(m))
        print("V2_MULTISCALE_ARM:", json.dumps(row), flush=True)
        out["arms"].append(row)
        save_progress(out)
        del m, opt; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
