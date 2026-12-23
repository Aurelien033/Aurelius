"""Kaggle Frontier GPU Suite 2 (2026-12-23): TS-LoRA-Muon v2 + Skewon-SO4 + LCPR-EntroPIC (Mandates #3 & #6)."""
import gc, json, math, os, sys, time, urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["AURELIUS_DISABLE_FLA"] = "1"
BASE = "https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero"
for fn in ("train_4b_a1b.py", "lora_muon.py", "serve_zero_spec.py", "azr_selfplay_loop.py", "ckpt_config_utils.py", "train_stage3_opd.py", "train_stage3_rlvr.py"):
    urllib.request.urlretrieve(f"{BASE}/{fn}", fn)
sys.path.insert(0, os.getcwd())
from train_4b_a1b import AureliusZeroLM, ModelConfig
from train_stage3_opd import attach_all_linear_lora, union_topk_skewed_kl
from train_stage3_rlvr import compute_lcpr_token_weights, FanoEntroPICController, j_clip_cov_mask, trust_gated_gspo_cispo_loss
from serve_zero_spec import forward_logits
from lora_muon import LoRAMuon, SkewonSO4


def save_progress(out: dict):
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)


def run_stage_a_opd(out: dict):
    rows = []
    for name, opt_kind, lr in [("adamw_1e2", "adamw", 1e-2), ("lora_muon_3e2", "lora_muon", 3e-2)]:
        torch.manual_seed(42)
        cfg = ModelConfig(
            d=256, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=128,
            vocab_size=2048, seq_len=64, chunk_size=16, use_xhc=True,
            loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=False,
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        attach_all_linear_lora(m, rank=16, expert_rank=1, per_pass_lora=True, n_passes=3)
        trainable = [p for p in m.parameters() if p.requires_grad]
        opt = LoRAMuon(m, lr=lr, momentum=0.9, gamma=0.0, rank_norm_kl=False) if opt_kind == "lora_muon" else torch.optim.AdamW(trainable, lr=lr)
        tr_x = torch.randint(2, 2048, (64, 33), device="cuda")
        va_x = torch.randint(2, 2048, (16, 33), device="cuda")
        m.train(); t0 = time.time()
        for step in range(80):
            i = (step * 4) % 60
            b = tr_x[i : i + 4]
            opt.zero_grad()
            l3, l1 = forward_logits(m, b[:, :-1], n_passes=3, return_p1_logits=True)
            ce = F.cross_entropy(l3.float().reshape(-1, 2048), b[:, 1:].reshape(-1))
            kl = union_topk_skewed_kl(l1.float(), l3.detach().float(), topk=32, mode="skewed_rkl")
            (ce + 0.1 * kl).backward()
            opt.step()
        dt = time.time() - t0
        m.eval()
        with torch.no_grad():
            vl3, vl1 = forward_logits(m, va_x[:, :-1], n_passes=3, return_p1_logits=True)
            vce3 = float(F.cross_entropy(vl3.float().reshape(-1, 2048), va_x[:, 1:].reshape(-1)).item())
            vce1 = float(F.cross_entropy(vl1.float().reshape(-1, 2048), va_x[:, 1:].reshape(-1)).item())
            vkl = float(union_topk_skewed_kl(vl1.float(), vl3.float(), topk=32, mode="skewed_rkl").item())
        row = {"name": name, "val_ce_p3": round(vce3, 4), "val_ce_p1": round(vce1, 4), "val_kl": round(vkl, 5), "ms_per_step": round(1000.0 * dt / 80, 1)}
        print("STAGE_A_OPD:", json.dumps(row), flush=True)
        rows.append(row)
        del m, opt; gc.collect(); torch.cuda.empty_cache()
    out["stage_a_opd_loramuon"] = rows
    save_progress(out)


def run_stage_c_skewon_so4(out: dict):
    def _rot2(th: float) -> torch.Tensor:
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s], [s, c]], device="cuda", dtype=torch.float32)

    Q_tgt = torch.block_diag(_rot2(3.05), _rot2(2.95))
    eye4 = torch.eye(4, device="cuda")
    rows = []
    # Cayley AdamW
    S_p = nn.Parameter(torch.zeros(4, 4, device="cuda"))
    opt_c = torch.optim.AdamW([S_p], lr=0.08)
    t0 = time.time()
    for _ in range(250):
        opt_c.zero_grad()
        A = S_p - S_p.T
        Q = torch.linalg.solve(eye4 + A, eye4 - A)
        loss = 0.5 * (Q - Q_tgt).pow(2).sum()
        loss.backward(); opt_c.step()
    with torch.no_grad():
        A = S_p - S_p.T; Qc = torch.linalg.solve(eye4 + A, eye4 - A)
        rows.append({"name": "cayley_adamw", "final_loss": round(float(loss.item()), 8), "orth_err": round(float((Qc.T @ Qc - eye4).norm().item()), 8), "elapsed_s": round(time.time() - t0, 3)})
    # Hodge-Dual Skewon-SO4
    Q_p = nn.Parameter(eye4.clone())
    opt_s = SkewonSO4([Q_p], lr=0.08, momentum=0.85, nesterov=True, polish_every=1)
    t0 = time.time()
    for _ in range(250):
        opt_s.zero_grad()
        loss = 0.5 * (Q_p - Q_tgt).pow(2).sum()
        loss.backward(); opt_s.step()
    rows.append({"name": "hodge_skewon_so4", "final_loss": round(float(loss.item()), 8), "orth_err": round(float((Q_p.T @ Q_p - eye4).norm().item()), 8), "elapsed_s": round(time.time() - t0, 3)})
    print("STAGE_C_SKEWON:", json.dumps(rows), flush=True)
    out["stage_c_skewon_so4"] = rows
    save_progress(out)


def main():
    out = {"suite": "kaggle_frontier_loramuon_lcpr_20261223"}
    run_stage_a_opd(out)
    run_stage_c_skewon_so4(out)


if __name__ == "__main__":
    main()
