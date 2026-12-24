#!/usr/bin/env python3
"""Kaggle Wave-3: GPU HyperMoE basis compression + Spectral10M sparse write-gating."""
from __future__ import annotations

import glob
import json
import time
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


class IndepMoE(nn.Module):
    def __init__(self, d: int = 256, h: int = 256, n_exp: int = 16):
        super().__init__()
        self.n_exp = n_exp
        self.router = nn.Linear(d, n_exp, bias=False)
        self.w1 = nn.Parameter(torch.randn(n_exp, h, d) * 0.02)
        self.w2 = nn.Parameter(torch.randn(n_exp, d, h) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.router(x), dim=-1)
        idx = probs.argmax(dim=-1)
        out = torch.zeros_like(x)
        for e in range(self.n_exp):
            m = (idx == e)
            if m.any():
                xe = x[m]
                ye = F.silu(xe @ self.w1[e].t()) @ self.w2[e].t()
                out[m] = ye * probs[m, e].unsqueeze(-1)
        return out


class HyperMoE(nn.Module):
    def __init__(self, d: int = 256, h: int = 256, n_exp: int = 16, n_basis: int = 4, r_adapt: int = 0):
        super().__init__()
        self.n_exp = n_exp
        self.r_adapt = r_adapt
        self.router = nn.Linear(d, n_exp, bias=False)
        self.coef = nn.Parameter(torch.randn(n_exp, n_basis) * 0.25)
        self.b1 = nn.Parameter(torch.randn(n_basis, h, d) * 0.02)
        self.b2 = nn.Parameter(torch.randn(n_basis, d, h) * 0.02)
        if r_adapt > 0:
            self.u1 = nn.Parameter(torch.randn(n_exp, h, r_adapt) * 0.01)
            self.v1 = nn.Parameter(torch.randn(n_exp, r_adapt, d) * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.router(x), dim=-1)
        idx = probs.argmax(dim=-1)
        out = torch.zeros_like(x)
        for e in range(self.n_exp):
            m = (idx == e)
            if m.any():
                xe = x[m]
                c = F.softmax(self.coef[e], dim=0)
                w1e = torch.einsum("b,bhd->hd", c, self.b1)
                if self.r_adapt > 0:
                    w1e = w1e + self.u1[e] @ self.v1[e]
                w2e = torch.einsum("b,bdh->dh", c, self.b2)
                ye = F.silu(xe @ w1e.t()) @ w2e.t()
                out[m] = ye * probs[m, e].unsqueeze(-1)
        return out


def stage_a_hypermoe(tr: torch.Tensor, va: torch.Tensor, device: torch.device) -> list[dict]:
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    steps = 250 if torch.cuda.is_available() else 3
    bs = 16
    cfgs = [
        ("indep_moe_base", lambda: IndepMoE(256, 256, 16)),
        ("hypermoe_B4_r0", lambda: HyperMoE(256, 256, 16, n_basis=4, r_adapt=0)),
        ("hypermoe_B4_r16", lambda: HyperMoE(256, 256, 16, n_basis=4, r_adapt=16)),
        ("hypermoe_B8_r16", lambda: HyperMoE(256, 256, 16, n_basis=8, r_adapt=16)),
    ]
    results = []
    for name, fn in cfgs:
        torch.manual_seed(42)
        emb = nn.Embedding(vocab, 256).to(device)
        moe = fn().to(device)
        head = nn.Linear(256, vocab, bias=False).to(device)
        params = list(emb.parameters()) + list(moe.parameters()) + list(head.parameters())
        moe_bytes = sum(p.numel() * p.element_size() for p in moe.parameters())
        opt = torch.optim.AdamW(params, lr=1.5e-3)
        t0 = time.time()
        for step in range(steps):
            idx = (step * bs) % max(1, len(tr) - bs)
            b = tr[idx : idx + bs].to(device)
            opt.zero_grad(set_to_none=True)
            h = emb(b[:, :-1])
            lg = head(h + moe(h))
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1))
            loss.backward()
            opt.step()
        el = time.time() - t0
        with torch.no_grad():
            vb = va[: min(64, len(va))].to(device)
            hv = emb(vb[:, :-1])
            vl = float(F.cross_entropy(head(hv + moe(hv)).reshape(-1, vocab), vb[:, 1:].reshape(-1)).item())
        results.append({
            "arm": name,
            "val_loss": round(vl, 4),
            "moe_param_mb": round(moe_bytes / (1024 * 1024), 3),
            "elapsed_s": round(el, 2),
        })
    return results


def stage_b_spectral_mem(device: torch.device) -> dict:
    """Compare ungated vs sparse top-k write-gated Spectral10M associative memory."""
    torch.manual_seed(7)
    d = 128
    out = {}
    for n_facts in (256, 1024, 4096):
        k = F.normalize(torch.randn(n_facts, d, device=device), dim=-1)
        v = F.normalize(torch.randn(n_facts, d, device=device), dim=-1)
        # Ungated outer-product superposition
        M_dense = (k.t() @ v) / (n_facts ** 0.5)
        rec_dense = F.normalize(k @ M_dense, dim=-1)
        cos_dense = float((rec_dense * v).sum(dim=-1).mean().item())
        # Sparse top-k write-gated (top-16 dims per key)
        vals, idx = k.abs().topk(16, dim=-1)
        mask = torch.zeros_like(k).scatter_(1, idx, 1.0)
        ks = F.normalize(k * mask, dim=-1)
        M_sparse = (ks.t() @ v) / (n_facts ** 0.5)
        rec_sparse = F.normalize(ks @ M_sparse, dim=-1)
        cos_sparse = float((rec_sparse * v).sum(dim=-1).mean().item())
        out[f"N_{n_facts}"] = {
            "cos_ungated": round(cos_dense, 4),
            "cos_sparse_topk16": round(cos_sparse, 4),
            "gain": round(cos_sparse - cos_dense, 4),
        }
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens()
    out = {
        "experiment": "kaggle_wave3_hypermoe_spectral_20261223",
        "device": str(device),
        "data_source": src,
        "stage_a_hypermoe": stage_a_hypermoe(tr, va, device),
        "stage_b_spectral_mem": stage_b_spectral_mem(device),
    }
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
