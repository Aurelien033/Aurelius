#!/usr/bin/env python3
"""Kaggle Failure-Rescue Pretraining 4: Ortho-H16-Memory (breaks Welch bound) + Prox-MuLoCo."""
from __future__ import annotations

import copy
import glob
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_real_tokens(seq_len: int = 128, max_toks: int = 1_500_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(42)
        return torch.randint(0, 8192, (2048, seq_len + 1), generator=g), torch.randint(0, 8192, (256, seq_len + 1), generator=g), "synthetic"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 131072)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def hadamard_16(device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device)
    while H.shape[0] < 16:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / 4.0


def stage_a_ortho_h16(device: torch.device) -> dict:
    torch.manual_seed(7)
    d_in, d_v, G = 128, 16, 256
    H16 = hadamard_16(device)
    W_dg = F.normalize(torch.randn(d_in, G * 16, device=device), dim=0)
    out = {}
    for N in (256, 1024, 4096):
        ks = F.normalize(torch.randn(N, d_in, device=device), dim=-1)
        vs = F.normalize(torch.randn(N, d_v, device=device), dim=-1)
        M_welch = (ks.t() @ vs) / math.sqrt(N)
        cos_w = float((F.normalize(ks @ M_welch, dim=-1) * vs).sum(dim=-1).mean().item())

        z = (ks @ W_dg).view(N, G, 16)
        top_g = z.pow(2).sum(dim=-1).argmax(dim=-1)
        S = torch.zeros(G, d_v, 16, device=device)
        k_hats = []
        for i in range(N):
            g = int(top_g[i].item())
            kh = F.normalize(z[i, g], dim=-1) @ H16
            k_hats.append(kh)
            err = vs[i] - (S[g] @ kh)
            S[g] = S[g] + torch.outer(err, kh)
        recs = torch.stack([S[int(top_g[i].item())] @ k_hats[i] for i in range(N)])
        cos_h16 = float((F.normalize(recs, dim=-1) * vs).sum(dim=-1).mean().item())
        out[f"N_{N}"] = {"cos_welch": round(cos_w, 4), "cos_ortho_h16": round(cos_h16, 4), "mult": round(cos_h16 / max(cos_w, 1e-6), 2)}
    return out


class SmallLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.l1 = nn.Linear(d, d, bias=False)
        self.l2 = nn.Linear(d, d, bias=False)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        h = h + F.silu(self.l1(h))
        h = h + F.silu(self.l2(h))
        return self.head(self.norm(h))


def stage_b_prox_muloco(H: int, mu_prox: float, tr: torch.Tensor, va: torch.Tensor, device: torch.device) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    base = SmallLM(vocab=vocab, d=256).to(device)
    # Warm-start 100 steps so we do NOT start from random init (avoids AAIG confounder)
    opt_pre = torch.optim.AdamW(base.parameters(), lr=1.5e-3)
    bs = 16
    for s in range(100 if torch.cuda.is_available() else 2):
        b = tr[(s * bs) % max(1, len(tr) - bs) : ((s * bs) % max(1, len(tr) - bs)) + bs].to(device)
        opt_pre.zero_grad(set_to_none=True)
        F.cross_entropy(base(b[:, :-1]).reshape(-1, vocab), b[:, 1:].reshape(-1)).backward()
        opt_pre.step()

    w0 = copy.deepcopy(base).to(device)
    w1 = copy.deepcopy(base).to(device)
    opt0 = torch.optim.AdamW(w0.parameters(), lr=1.5e-3)
    opt1 = torch.optim.AdamW(w1.parameters(), lr=1.0e-3)  # heterogeneous worker LR
    half = max(1, len(tr) // 2)
    tr0, tr1 = tr[:half], tr[half:]
    for step in range(H):
        for w, opt, d_tr in ((w0, opt0, tr0), (w1, opt1, tr1)):
            b = d_tr[(step * bs) % max(1, len(d_tr) - bs) : ((step * bs) % max(1, len(d_tr) - bs)) + bs].to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(w(b[:, :-1]).reshape(-1, vocab), b[:, 1:].reshape(-1))
            if mu_prox > 0.0:
                loss = loss + 0.5 * mu_prox * sum((p - pb.detach()).pow(2).sum() for p, pb in zip(w.parameters(), base.parameters()))
            loss.backward()
            opt.step()

    d0 = torch.cat([(p0 - pb).float().reshape(-1) for pb, p0 in zip(base.parameters(), w0.parameters())])
    d1 = torch.cat([(p1 - pb).float().reshape(-1) for pb, p1 in zip(base.parameters(), w1.parameters())])
    cos = float(F.cosine_similarity(d0.unsqueeze(0), d1.unsqueeze(0)).item())
    opt_lr = max(0.05, min(1.0, (2.0 * cos) / max(1e-6, 1.0 + cos)))
    merged = copy.deepcopy(base).to(device)
    with torch.no_grad():
        for pm, pb, p0, p1 in zip(merged.parameters(), base.parameters(), w0.parameters(), w1.parameters()):
            pm.copy_(pb + opt_lr * 0.5 * ((p0 - pb) + (p1 - pb)))
    with torch.no_grad():
        vb = va[: min(64, len(va))].to(device)
        vl_base = float(F.cross_entropy(base(vb[:, :-1]).reshape(-1, vocab), vb[:, 1:].reshape(-1)).item())
        vl_merged = float(F.cross_entropy(merged(vb[:, :-1]).reshape(-1, vocab), vb[:, 1:].reshape(-1)).item())
    return {"H": H, "mu_prox": mu_prox, "branch_0_1_cos": round(cos, 4), "snr_opt_outer_lr": round(opt_lr, 4), "val_loss_base": round(vl_base, 4), "val_loss_merged": round(vl_merged, 4)}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens()
    hs = [100, 400] if torch.cuda.is_available() else [2]
    stage_b = []
    for H in hs:
        stage_b.append(stage_b_prox_muloco(H, 0.0, tr, va, device))
        stage_b.append(stage_b_prox_muloco(H, 0.05, tr, va, device))
    out = {"experiment": "kaggle_rescue_orthoh16_proxmuloco_20261224", "device": str(device), "data_source": src, "stage_a_ortho_h16": stage_a_ortho_h16(device), "stage_b_prox_muloco": stage_b}
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
