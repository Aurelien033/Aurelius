#!/usr/bin/env python3
"""Kaggle Wave-3: DiLoCo sync horizon H=50/100/400 + SparsePolarMuLoCo + Hyperball merge."""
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
        tr = torch.randint(0, 8192, (2048, seq_len + 1), generator=g)
        va = torch.randint(0, 8192, (256, seq_len + 1), generator=g)
        return tr, va, "synthetic_fallback"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 131072)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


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


def eval_loss(model: nn.Module, va: torch.Tensor, device: torch.device) -> float:
    model.eval()
    with torch.no_grad():
        vb = va[: min(64, len(va))].to(device)
        lg = model(vb[:, :-1])
        return float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), vb[:, 1:].reshape(-1)).item())


def run_horizon(H: int, tr: torch.Tensor, va: torch.Tensor, device: torch.device) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    base = SmallLM(vocab=vocab, d=256).to(device)
    w0 = copy.deepcopy(base).to(device)
    w1 = copy.deepcopy(base).to(device)
    opt0 = torch.optim.AdamW(w0.parameters(), lr=1.5e-3)
    opt1 = torch.optim.AdamW(w1.parameters(), lr=1.5e-3)
    bs = 16
    half = max(1, len(tr) // 2)
    tr0, tr1 = tr[:half], tr[half:]
    for step in range(H):
        b0 = tr0[(step * bs) % max(1, len(tr0) - bs) : ((step * bs) % max(1, len(tr0) - bs)) + bs].to(device)
        b1 = tr1[(step * bs) % max(1, len(tr1) - bs) : ((step * bs) % max(1, len(tr1) - bs)) + bs].to(device)
        opt0.zero_grad(set_to_none=True)
        lg0 = w0(b0[:, :-1])
        F.cross_entropy(lg0.reshape(-1, vocab), b0[:, 1:].reshape(-1)).backward()
        opt0.step()
        opt1.zero_grad(set_to_none=True)
        lg1 = w1(b1[:, :-1])
        F.cross_entropy(lg1.reshape(-1, vocab), b1[:, 1:].reshape(-1)).backward()
        opt1.step()

    d0_list, d1_list = [], []
    with torch.no_grad():
        for pb, p0, p1 in zip(base.parameters(), w0.parameters(), w1.parameters()):
            d0_list.append((p0 - pb).float().reshape(-1))
            d1_list.append((p1 - pb).float().reshape(-1))
    d0 = torch.cat(d0_list)
    d1 = torch.cat(d1_list)
    cos = float(F.cosine_similarity(d0.unsqueeze(0), d1.unsqueeze(0)).item())
    nsr = (1.0 - cos) / max(cos, 1e-4)

    # Compare linear merge vs Hyperball norm-rescaled merge at outer_lr=0.7
    m_lin = copy.deepcopy(base).to(device)
    m_hyp = copy.deepcopy(base).to(device)
    with torch.no_grad():
        for pl, ph, pb, p0, p1 in zip(
            m_lin.parameters(), m_hyp.parameters(), base.parameters(), w0.parameters(), w1.parameters()
        ):
            avg_delta = 0.5 * ((p0 - pb) + (p1 - pb))
            pl.copy_(pb + 0.7 * avg_delta)
            r0 = pb.float().norm().clamp(min=1e-6)
            cand = pb.float() + 0.7 * avg_delta.float()
            ph.copy_((cand * (r0 / cand.norm().clamp(min=1e-6))).to(pb.dtype))

    return {
        "H": H,
        "branch_0_1_cosine": round(cos, 4),
        "implied_nsr": round(nsr, 4),
        "val_loss_base": round(eval_loss(base, va, device), 4),
        "val_loss_linear_07": round(eval_loss(m_lin, va, device), 4),
        "val_loss_hyperball_07": round(eval_loss(m_hyp, va, device), 4),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens()
    horizons = [50, 100, 400] if torch.cuda.is_available() else [2, 4]
    out = {
        "experiment": "kaggle_wave3_diloco_h100_muloco_20261223",
        "device": str(device),
        "data_source": src,
        "horizons": [run_horizon(H, tr, va, device) for H in horizons],
    }
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
