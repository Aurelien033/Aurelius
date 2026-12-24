#!/usr/bin/env python3
"""Kaggle Failure-Rescue Pretraining 1: Phantom-Neumann (PN-1) & Continuous Chebyshev Pass-LoRA (CF-PCS)."""
from __future__ import annotations

import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_real_tokens(seq_len: int = 256, max_toks: int = 2_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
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
    va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


class CFBlock(nn.Module):
    def __init__(self, d: int = 256, nh: int = 4, use_cf_lora: bool = False):
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w1, self.w2, self.w3 = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)
        self.use_cf = use_cf_lora
        if use_cf_lora:
            self.A = nn.Parameter(torch.randn(8, d) * (1.0 / math.sqrt(d)))
            self.B = nn.Parameter(torch.zeros(d, 8))
            self.Wc = nn.Parameter(torch.zeros(8, 6))
            with torch.no_grad():
                self.Wc[:, 0] = 1.0

    def forward(self, x: torch.Tensor, p_idx: int = 0, K: int = 2) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        k = F.rms_norm(k.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        att = att.masked_fill(torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1), float("-inf"))
        y = (F.softmax(att.float(), dim=-1).to(v.dtype) @ v).transpose(1, 2).reshape(B, T, D)
        dx = self.o(y)
        if self.use_cf:
            u = 2.0 * ((p_idx + 0.5) / max(1, K)) - 1.0
            Ts = [1.0, u]
            for _ in range(4):
                Ts.append(2.0 * u * Ts[-1] - Ts[-2])
            phi = torch.tensor(Ts, device=x.device, dtype=x.dtype)
            alpha = self.Wc @ phi
            dx = dx + F.linear(F.linear(y, self.A) * alpha, self.B) / (8.0 * max(1, K))
        x = x + dx
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class RescueLoopLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, use_cf_lora: bool = False):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pre = CFBlock(d, use_cf_lora=False)
        self.core = nn.ModuleList([CFBlock(d, use_cf_lora=use_cf_lora), CFBlock(d, use_cf_lora=use_cf_lora)])
        self.post = CFBlock(d, use_cf_lora=False)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def run_core(self, h: torch.Tensor, p_idx: int, K: int) -> torch.Tensor:
        for blk in self.core:
            h = blk(h, p_idx=p_idx, K=K)
        return h

    def forward(self, x: torch.Tensor, K: int = 2) -> torch.Tensor:
        h = self.pre(self.emb(x), 0, 1)
        for p in range(K):
            h = self.run_core(h, p, K)
        return self.head(self.norm(self.post(h, 0, 1)))


def run_arm(name: str, mode: str, tr: torch.Tensor, va: torch.Tensor, device: torch.device) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    model = RescueLoopLM(vocab=vocab, d=256, use_cf_lora=(mode == "rescue_fourier_pass_lora")).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
    steps = 600 if torch.cuda.is_available() else 3
    bs = 12
    t0 = time.time()
    for step in range(steps):
        idx = (step * bs) % max(1, len(tr) - bs)
        b = tr[idx : idx + bs].to(device)
        x, y = b[:, :-1], b[:, 1:]
        opt.zero_grad(set_to_none=True)
        if mode == "failed_tbptd_raw":
            with torch.no_grad():
                h0 = model.run_core(model.pre(model.emb(x), 0, 1), 0, 2)
            h1 = model.run_core(h0.detach(), 1, 2)
            lg = model.head(model.norm(model.post(h1, 0, 1)))
            F.cross_entropy(lg.reshape(-1, vocab), y.reshape(-1)).backward()
        elif mode == "rescue_phantom_neumann_k2":
            with torch.no_grad():
                h_pre = model.pre(model.emb(x), 0, 1)
                h_p0 = model.run_core(h_pre, 0, 2)
            h_in = h_p0.detach().requires_grad_(True)
            h_p1 = model.run_core(h_in, 1, 2)
            h_p1.retain_grad()
            lg = model.head(model.norm(model.post(h_p1, 0, 1)))
            F.cross_entropy(lg.reshape(-1, vocab), y.reshape(-1)).backward()
            gk = h_p1.grad.detach()
            gkm1 = h_in.grad.detach()
            lam = min(0.90, float(gk.norm().item() / (gkm1.norm().item() + 1e-8)))
            tg = (lam * gkm1).detach()
            h1_live = model.run_core(model.pre(model.emb(x), 0, 1), 0, 2)
            (tg * h1_live).sum().backward()
        else:
            lg = model(x, K=2)
            F.cross_entropy(lg.reshape(-1, vocab), y.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    el = time.time() - t0
    res = {"arm": name, "elapsed_s": round(el, 2)}
    model.eval()
    with torch.no_grad():
        vb = va[: min(32, len(va))].to(device)
        for kp in (1, 2, 3, 4, 6):
            lg = model(vb[:, :-1], K=kp)
            res[f"val_loss_p{kp}"] = round(float(F.cross_entropy(lg.reshape(-1, vocab), vb[:, 1:].reshape(-1)).item()), 4)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens(seq_len=256 if torch.cuda.is_available() else 128)
    arms = [
        run_arm("full_k2_base", "full_k2_base", tr, va, device),
        run_arm("failed_tbptd_raw", "failed_tbptd_raw", tr, va, device),
        run_arm("rescue_phantom_neumann_k2", "rescue_phantom_neumann_k2", tr, va, device),
        run_arm("rescue_fourier_pass_lora", "rescue_fourier_pass_lora", tr, va, device),
    ]
    assert abs(arms[0]["val_loss_p2"] - arms[2]["val_loss_p2"]) >= 1e-6, "AAIG no-op guard"
    out = {"experiment": "kaggle_rescue_tbptd_phantom_fourier_20261224", "device": str(device), "data_source": src, "arms": arms}
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
