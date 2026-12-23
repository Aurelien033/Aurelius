"""Kaggle Wave-2 GPU Suite (2026-12-23): TTT-Loop, LatentFlowLoop, & SparsePolarMuLoCo."""
import json, math, os, sys, time, urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["AURELIUS_DISABLE_FLA"] = "1"
BASE = "https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero"
urllib.request.urlretrieve(f"{BASE}/frontier_concepts_v4.py", "frontier_concepts_v4.py")
sys.path.insert(0, os.getcwd())
from frontier_concepts_v4 import LatentFlowLoop, SparsePolarMuLoCo, TTTLoopFastWeight


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"suite": "kaggle_wave2_ttt_flow_muloco_20261223"}

    # Stage A: TTTLoopFastWeight non-stationary associative recall
    torch.manual_seed(42)
    d, T, C = 128, 128, 16
    keys = F.normalize(torch.randn(16, d, device=dev), dim=-1)
    vals_a = F.normalize(torch.randn(16, d, device=dev), dim=-1)
    vals_b = F.normalize(torch.randn(16, d, device=dev), dim=-1)
    seq_a = torch.cat([keys.repeat(4, 1)], dim=0).unsqueeze(0)
    tgt_a = torch.cat([vals_a.repeat(4, 1)], dim=0).unsqueeze(0)
    seq_b = torch.cat([keys.repeat(4, 1)], dim=0).unsqueeze(0)
    tgt_b = torch.cat([vals_b.repeat(4, 1)], dim=0).unsqueeze(0)
    x_seq = torch.cat([seq_a, seq_b], dim=1)
    t_seq = torch.cat([tgt_a, tgt_b], dim=1)
    ttt_res = []
    for mode, lr in [("frozen", 0.0), ("sgd", 10.0), ("muon", 1.0)]:
        m = TTTLoopFastWeight(d, d, chunk_size=C, lr=lr, weight_decay=0.05, update_mode=mode).to(dev)
        with torch.no_grad():
            m.q_proj.weight.copy_(torch.eye(d, device=dev))
            m.k_proj.weight.copy_(torch.eye(d, device=dev))
            m.v_proj.weight.copy_(torch.eye(d, device=dev))
            m.o_proj.weight.copy_(torch.eye(d, device=dev))
            y0, s0 = m(x_seq, n_passes=1)
            y1, _ = m(x_seq, state=s0, n_passes=1)
            cos0 = float(F.cosine_similarity(y0[:, -32:], t_seq[:, -32:], dim=-1).mean().item())
            cos1 = float(F.cosine_similarity(y1[:, -32:], t_seq[:, -32:], dim=-1).mean().item())
            mse1 = float(F.mse_loss(y1[:, -32:], t_seq[:, -32:]).item())
        ttt_res.append({"mode": mode, "lr": lr, "p0_cos": round(cos0, 4), "p1_cos": round(cos1, 4), "p1_mse": round(mse1, 4)})
    out["stage_a_ttt_loop"] = ttt_res

    # Stage B: LatentFlowLoop K=2 -> K=2,4,8,16 extrapolation
    torch.manual_seed(42)
    W1 = torch.randn(d, d, device=dev) * 0.15
    W2 = torch.randn(d, d, device=dev) * 0.15
    def _ode_gt(h0):
        h = h0
        for _ in range(16):
            h = h + (1.0 / 16.0) * (-0.5 * h + torch.tanh(h @ W1) @ W2)
        return h
    h_tr = torch.randn(512, d, device=dev)
    y_tr = _ode_gt(h_tr)
    h_te = torch.randn(256, d, device=dev)
    y_te = _ode_gt(h_te)
    lf_res = []
    for name, solver, use_vm in [("euler_noreg", "euler", False), ("heun_vm_str", "heun", True)]:
        lf = LatentFlowLoop(d, solver=solver).to(dev)
        opt = torch.optim.AdamW(lf.parameters(), lr=3e-3)
        for _ in range(250):
            opt.zero_grad()
            hp, aux = lf(h_tr, num_steps=2, return_aux=True)
            loss = F.mse_loss(hp, y_tr)
            if use_vm:
                loss = loss + 0.5 * lf.vm_loss(h_tr, y_tr) + 0.1 * aux["straightness_loss"]
            loss.backward(); opt.step()
        mses = {}
        with torch.no_grad():
            for K in (2, 4, 8, 16):
                mses[f"k{K}_mse"] = round(float(F.mse_loss(lf(h_te, num_steps=K), y_te).item()), 5)
        lf_res.append({"name": name, **mses})
    out["stage_b_latent_flow"] = lf_res

    # Stage C: SparsePolarMuLoCo sanity
    sp = SparsePolarMuLoCo(k_frac=0.01, use_error_feedback=True, use_2bit_quant=True, use_polar=True)
    b0 = {"w": torch.randn(d, d, device=dev)}
    ws = {f"w{i}": {"w": b0["w"] - 0.05 * torch.randn(d, d, device=dev)} for i in (1, 2)}
    mg = sp.outer_step(b0, ws)
    out["stage_c_sparse_polar_muloco"] = {"finite": bool(torch.isfinite(mg["w"]).all().item())}
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
