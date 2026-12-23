"""Kaggle Frontier GPU Suite 3 (2026-12-23): LI-NVFP4 + PA-QAD v2 + DG-Memory (Mandates #4 & #7)."""
import gc, json, math, os, sys, time, urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

os.environ["AURELIUS_DISABLE_FLA"] = "1"
BASE = "https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero"
for fn in ("train_4b_a1b.py", "nvfp4_sim.py", "frontier_concepts_v3.py", "serve_zero_spec.py"):
    urllib.request.urlretrieve(f"{BASE}/{fn}", fn)
sys.path.insert(0, os.getcwd())
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig
from nvfp4_sim import fwht_block, nvfp4_ste_quant, pa_qad_v2_loss
from frontier_concepts_v3 import DGMemoryCache
from serve_zero_spec import forward_logits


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
    n_tr = min(len(tr_arr) // 129, 8000)
    all_t = torch.from_numpy(np.array(tr_arr[: n_tr * 129], dtype=np.int64).reshape(n_tr, 129))
    return all_t[:-64], all_t[-64:]


def run_stage_a_nvfp4(tr, val, out: dict):
    torch.manual_seed(42)
    cfg = ModelConfig(
        d=256, n_layers=6, n_heads=4, n_kv=2, n_experts=8, top_k=1, h_exp=128,
        vocab_size=32768, seq_len=128, chunk_size=32, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
    )
    m = AureliusZeroLM(cfg).cuda().float()
    opt = HybridMuonAdamW(m, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, core_block_range=(1, 5))
    m.train(); t0 = time.time(); step = 0
    while (time.time() - t0) < 120.0:
        i = (step * 8) % max(1, len(tr) - 8)
        b = tr[i : i + 8].cuda()
        opt.zero_grad()
        m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2).backward()
        opt.step(lr_scale=1.0)
        step += 1

    m.eval()
    vb = val[:16].cuda()
    with torch.no_grad():
        fp32_l1 = float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=1).item())
        fp32_l2 = float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=2).item())
        t_lg2, t_lg1 = forward_logits(m, vb[:, :-1], n_passes=2, return_p1_logits=True)

    # Measure weight-only NVFP4 PTQ vs H16 PTQ on MoE + GDN projections
    def _eval_ptq(use_h16: bool):
        bak = {}
        with torch.no_grad():
            for n, p in m.named_parameters():
                if p.ndim >= 2 and p.shape[-1] % 16 == 0 and any(k in n for k in ("experts.w", "q_proj", "k_proj", "v_proj", "o_proj")):
                    bak[n] = p.data.clone()
                    wf = fwht_block(p.data, 16) if use_h16 else p.data
                    wq, _, _ = nvfp4_ste_quant(wf)
                    p.data.copy_(fwht_block(wq, 16) if use_h16 else wq)
            l1 = float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=1).item())
            l2 = float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=2).item())
            for n, orig in bak.items():
                dict(m.named_parameters())[n].data.copy_(orig)
        return round(l1, 4), round(l2, 4), round(l2 - l1, 4)

    rtn_l1, rtn_l2, rtn_d = _eval_ptq(False)
    h16_l1, h16_l2, h16_d = _eval_ptq(True)

    # Short PA-QAD v2 recovery check (30 steps)
    q_opt = torch.optim.AdamW(m.parameters(), lr=5e-5)
    m.train()
    for step in range(30):
        i = (step * 4) % max(1, len(tr) - 4)
        b = tr[i : i + 4].cuda()
        q_opt.zero_grad()
        with torch.no_grad():
            tl2, tl1 = forward_logits(m, b[:, :-1], n_passes=2, return_p1_logits=True)
        ql2, ql1 = forward_logits(m, b[:, :-1], n_passes=2, return_p1_logits=True)
        loss = pa_qad_v2_loss(ql1, ql2, tl1, tl2)
        loss.backward(); q_opt.step()
    m.eval()
    with torch.no_grad():
        qad_l1 = float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=1).item())
        qad_l2 = float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=2).item())

    out["stage_a_nvfp4"] = {
        "steps_pretrained": step,
        "fp32": {"p1": round(fp32_l1, 4), "p2": round(fp32_l2, 4), "k2_minus_k1": round(fp32_l2 - fp32_l1, 4)},
        "nvfp4_rtn": {"p1": rtn_l1, "p2": rtn_l2, "k2_minus_k1": rtn_d},
        "nvfp4_h16": {"p1": h16_l1, "p2": h16_l2, "k2_minus_k1": h16_d},
        "pa_qad_v2_30s": {"p1": round(qad_l1, 4), "p2": round(qad_l2, 4), "k2_minus_k1": round(qad_l2 - qad_l1, 4)},
    }
    print("STAGE_A_NVFP4:", json.dumps(out["stage_a_nvfp4"]), flush=True)
    save_progress(out)


def run_stage_c_dg_memory(out: dict):
    torch.manual_seed(0)
    dgm = DGMemoryCache(max_slots=64, overwrite_cos=0.92, alpha_surp=2.0)
    n_keys = 40
    keys = [torch.randn(64) for _ in range(n_keys)]
    v_old = [torch.randn(32) for _ in range(n_keys)]
    v_new = [v + 5.0 for v in v_old]
    for k, v in zip(keys, v_old):
        dgm.write(k, v, gdn_surprise=5.0)
    for _ in range(280):
        dgm.write(torch.randn(64), torch.randn(32), gdn_surprise=0.2)
    overwrites = sum(1 for k, v in zip(keys, v_new) if dgm.write(k, v, gdn_surprise=5.0) == "overwrite")
    fresh = sum(1 for k, vn in zip(keys, v_new) if float((dgm.query(k) - vn).abs().max().item()) < 1e-5)
    out["stage_c_dg_memory"] = {"n_keys": n_keys, "overload_writes": 280, "overwrites": overwrites, "fresh_recall_frac": round(fresh / n_keys, 4)}
    print("STAGE_C_DG_MEM:", json.dumps(out["stage_c_dg_memory"]), flush=True)
    save_progress(out)


def main():
    out = {"suite": "kaggle_frontier_nvfp4_bridge_20261223"}
    tr, val = load_data()
    run_stage_a_nvfp4(tr, val, out)
    run_stage_c_dg_memory(out)


if __name__ == "__main__":
    main()
