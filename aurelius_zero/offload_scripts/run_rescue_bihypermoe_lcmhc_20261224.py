#!/usr/bin/env python3
"""Kaggle Failure-Rescue Pretraining 2: Bi-HyperMoE (4-layer) + Lyapunov-Certified Bounded mHC."""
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


class IndepMoE(nn.Module):
    def __init__(self, d: int = 256, n_exp: int = 16):
        super().__init__()
        self.n_exp = n_exp
        self.router = nn.Linear(d, n_exp, bias=False)
        self.w1 = nn.Parameter(torch.randn(n_exp, d, d) * 0.02)
        self.w2 = nn.Parameter(torch.randn(n_exp, d, d) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.router(x), dim=-1)
        idx = probs.argmax(dim=-1)
        out = torch.zeros_like(x)
        for e in range(self.n_exp):
            m = (idx == e)
            if m.any():
                out[m] = (F.silu(x[m] @ self.w1[e].t()) @ self.w2[e].t()) * probs[m, e].unsqueeze(-1)
        return out


class BiHyperMoE(nn.Module):
    def __init__(self, d: int = 256, n_exp: int = 16, n_basis: int = 8, r_adapt: int = 16, signed: bool = True):
        super().__init__()
        self.n_exp, self.signed = n_exp, signed
        self.router = nn.Linear(d, n_exp, bias=False)
        self.coef1 = nn.Parameter(torch.randn(n_exp, n_basis) * 0.25)
        self.coef2 = nn.Parameter(torch.randn(n_exp, n_basis) * 0.25)
        self.b1 = nn.Parameter(torch.randn(n_basis, d, d) * 0.02)
        self.b2 = nn.Parameter(torch.randn(n_basis, d, d) * 0.02)
        self.u1 = nn.Parameter(torch.randn(n_exp, d, r_adapt) * 0.02)
        self.v1 = nn.Parameter(torch.randn(n_exp, r_adapt, d) * 0.02)
        self.s1 = nn.Parameter(torch.zeros(n_exp, r_adapt))
        self.u2 = nn.Parameter(torch.randn(n_exp, d, r_adapt) * 0.02)
        self.v2 = nn.Parameter(torch.randn(n_exp, r_adapt, d) * 0.02)
        self.s2 = nn.Parameter(torch.zeros(n_exp, r_adapt))

    def div_loss(self) -> torch.Tensor:
        tot = torch.zeros((), device=self.b1.device)
        for B in (self.b1, self.b2):
            fl = F.normalize(B.flatten(1).float(), dim=-1)
            gr = fl @ fl.t()
            tot = tot + (gr - torch.eye(gr.shape[0], device=gr.device)).pow(2).sum()
        return tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.router(x), dim=-1)
        idx = probs.argmax(dim=-1)
        out = torch.zeros_like(x)
        for e in range(self.n_exp):
            m = (idx == e)
            if m.any():
                c1 = self.coef1[e] if self.signed else F.softmax(self.coef1[e], dim=0)
                c2 = self.coef2[e] if self.signed else F.softmax(self.coef2[e], dim=0)
                w1e = torch.einsum("b,bhd->hd", c1, self.b1) + (self.u1[e] * self.s1[e]) @ self.v1[e]
                w2e = torch.einsum("b,bdh->dh", c2, self.b2) + (self.u2[e] * self.s2[e]) @ self.v2[e]
                out[m] = (F.silu(x[m] @ w1e.t()) @ w2e.t()) * probs[m, e].unsqueeze(-1)
        return out


class LCMHC(nn.Module):
    def __init__(self, n: int = 4):
        super().__init__()
        self.n = n
        self.raw_pre = nn.Parameter(torch.tensor([2.0, -4.0, -4.0, -4.0]))
        self.raw_post = nn.Parameter(torch.tensor([0.0, -4.0, -4.0, -4.0]))
        lh = torch.full((n, n), -1.0)
        lh.fill_diagonal_(2.0)
        self.log_h = nn.Parameter(lh)
        self.theta_par = nn.Parameter(torch.tensor(0.0))
        self.theta_perp = nn.Parameter(torch.tensor(1.0))

    def read(self, X: torch.Tensor) -> torch.Tensor:
        return torch.einsum("i,btid->btd", torch.sigmoid(self.raw_pre.float()), X.float()).to(X.dtype)

    def write(self, X: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        M = self.log_h.float()
        for _ in range(10):
            M = M - torch.logsumexp(M, dim=-1, keepdim=True)
            M = M - torch.logsumexp(M, dim=-2, keepdim=True)
        T = torch.exp(M)
        ones = torch.ones(self.n, 1, device=M.device)
        Pp = (ones @ ones.t()) / float(self.n)
        Pperp = torch.eye(self.n, device=M.device) - Pp
        gp = 0.5 + 0.4 * torch.sigmoid(self.theta_par)
        gq = 0.7 + 0.28 * torch.sigmoid(self.theta_perp)
        M_lc = gp * Pp + gq * (Pperp @ T)
        B_d = 0.25 * X[:, :, 0, :].float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        r_d = delta.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        d_sat = delta.float() * (B_d / torch.sqrt(r_d.pow(2) + B_d.pow(2)))
        return (torch.einsum("ij,btjd->btid", M_lc, X.float()) + torch.einsum("i,btd->btid", 2.0 * torch.sigmoid(self.raw_post.float()), d_sat)).to(X.dtype)


class RescueBlock(nn.Module):
    def __init__(self, d: int = 256, nh: int = 4, moe_mode: str = "bi_orth", use_mhc: bool = False):
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.moe = IndepMoE(d, 16) if moe_mode == "indep" else BiHyperMoE(d, 16, 8, 16, signed=(moe_mode != "failed_hm"))
        self.mhc = LCMHC(4) if use_mhc else None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.mhc.read(h) if self.mhc is not None else h
        B, T, D = x.shape
        hn = self.n1(x)
        q, k, v = self.qkv(hn).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        k = F.rms_norm(k.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        att = att.masked_fill(torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1), float("-inf"))
        y = (F.softmax(att.float(), dim=-1).to(v.dtype) @ v).transpose(1, 2).reshape(B, T, D)
        dx = self.o(y)
        xm = self.n2(x + dx)
        delta = dx + self.moe(xm)
        if self.mhc is not None:
            return self.mhc.write(h, delta)
        return h + delta


class LoopedMoELM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, moe_mode: str = "bi_orth", use_mhc: bool = False):
        super().__init__()
        self.use_mhc = use_mhc
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([RescueBlock(d, 4, moe_mode, use_mhc) for _ in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x: torch.Tensor, K: int = 2) -> torch.Tensor:
        h = self.emb(x)
        if self.use_mhc:
            X = torch.zeros(h.shape[0], h.shape[1], 4, h.shape[2], device=h.device, dtype=h.dtype)
            X[:, :, 0, :] = h
            h = X
        h = self.blocks[0](h)
        for _ in range(K):
            h = self.blocks[1](h)
            h = self.blocks[2](h)
        h = self.blocks[3](h)
        out = h[:, :, 0, :] if self.use_mhc else h
        return self.head(self.norm(out))


def run_arm(name: str, moe_mode: str, use_mhc: bool, use_div: bool, tr: torch.Tensor, va: torch.Tensor, device: torch.device) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    model = LoopedMoELM(vocab=vocab, d=256, moe_mode=moe_mode, use_mhc=use_mhc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
    steps = 500 if torch.cuda.is_available() else 3
    bs = 12
    t0 = time.time()
    for step in range(steps):
        idx = (step * bs) % max(1, len(tr) - bs)
        b = tr[idx : idx + bs].to(device)
        opt.zero_grad(set_to_none=True)
        lg = model(b[:, :-1], K=2)
        loss = F.cross_entropy(lg.reshape(-1, vocab), b[:, 1:].reshape(-1))
        if use_div:
            for blk in model.blocks:
                if isinstance(blk.moe, BiHyperMoE):
                    loss = loss + 0.01 * blk.moe.div_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    el = time.time() - t0
    res = {"arm": name, "elapsed_s": round(el, 2)}
    model.eval()
    with torch.no_grad():
        vb = va[: min(32, len(va))].to(device)
        for kp in (1, 2, 3):
            lg = model(vb[:, :-1], K=kp)
            res[f"val_loss_p{kp}"] = round(float(F.cross_entropy(lg.reshape(-1, vocab), vb[:, 1:].reshape(-1)).item()), 4)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens(seq_len=256 if torch.cuda.is_available() else 128)
    arms = [
        run_arm("indep_moe_base", "indep", False, False, tr, va, device),
        run_arm("failed_hypermoe_4layer", "failed_hm", False, False, tr, va, device),
        run_arm("rescue_bihypermoe_orth", "bi_orth", False, True, tr, va, device),
        run_arm("rescue_bihypermoe_lcmhc", "bi_orth", True, True, tr, va, device),
    ]
    out = {"experiment": "kaggle_rescue_bihypermoe_lcmhc_20261224", "device": str(device), "data_source": src, "arms": arms}
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
