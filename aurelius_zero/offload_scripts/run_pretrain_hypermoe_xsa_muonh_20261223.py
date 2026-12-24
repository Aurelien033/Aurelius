#!/usr/bin/env python3
"""Kaggle Pretraining: Full Looped MoE pretraining combining HyperMoE B=8 r=16 + XSA + 1.66 QK + MuonH."""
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


def load_real_tokens(seq_len: int = 256, max_toks: int = 3_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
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


def pe_mixed5_s8(g: torch.Tensor) -> torch.Tensor:
    trans = g.shape[-2] > g.shape[-1]
    xf = g.float().transpose(-1, -2) if trans else g.float()
    x0 = xf / xf.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
    A = x0 @ x0.transpose(-1, -2)
    B = A @ A
    s8 = (B * B).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-30).pow(0.125)
    al = (1.0 / (1.01 * s8)).clamp(max=1e6)
    cs = [(8.2051, -22.9019, 16.4607), (4.0664, -2.8612, 0.5184), (3.9096, -2.8234, 0.5250), (3.2856, -2.4153, 0.4853), (2.2779, -1.6198, 0.3985)]
    x = ((cs[0][0] * al) * x0 + ((cs[0][1] * al.pow(3)) * A + (cs[0][2] * al.pow(5)) * B) @ x0).to(torch.bfloat16)
    for a, b, c in cs[1:]:
        Ab = x @ x.transpose(-1, -2)
        x = a * x + (b * Ab + c * (Ab @ Ab)) @ x
    return (x.transpose(-1, -2) if trans else x).to(g.dtype)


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
                out[m] = (F.silu(x[m] @ self.w1[e].t()) @ self.w2[e].t()) * probs[m, e].unsqueeze(-1)
        return out


class HyperMoE(nn.Module):
    def __init__(self, d: int = 256, h: int = 256, n_exp: int = 16, n_basis: int = 8, r_adapt: int = 16):
        super().__init__()
        self.n_exp = n_exp
        self.router = nn.Linear(d, n_exp, bias=False)
        self.coef = nn.Parameter(torch.randn(n_exp, n_basis) * 0.25)
        self.b1 = nn.Parameter(torch.randn(n_basis, h, d) * 0.02)
        self.b2 = nn.Parameter(torch.randn(n_basis, d, h) * 0.02)
        self.u1 = nn.Parameter(torch.randn(n_exp, h, r_adapt) * 0.01)
        self.v1 = nn.Parameter(torch.randn(n_exp, r_adapt, d) * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.router(x), dim=-1)
        idx = probs.argmax(dim=-1)
        out = torch.zeros_like(x)
        for e in range(self.n_exp):
            m = (idx == e)
            if m.any():
                c = F.softmax(self.coef[e], dim=0)
                w1e = torch.einsum("b,bhd->hd", c, self.b1) + self.u1[e] @ self.v1[e]
                w2e = torch.einsum("b,bdh->dh", c, self.b2)
                out[m] = (F.silu(x[m] @ w1e.t()) @ w2e.t()) * probs[m, e].unsqueeze(-1)
        return out


class MoELMBlock(nn.Module):
    def __init__(self, d: int = 256, nh: int = 4, use_hypermoe: bool = True, use_xsa: bool = False, qk_mult: float = 1.0):
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.use_xsa, self.qk_mult = use_xsa, qk_mult
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.o_gate = nn.Linear(d, nh, bias=False)
        self.moe = HyperMoE(d, d, 16, 8, 16) if use_hypermoe else IndepMoE(d, d, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        k = F.rms_norm(k.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) * (self.qk_mult / math.sqrt(self.hd))
        att = att.masked_fill(torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1), float("-inf"))
        y = F.softmax(att.float(), dim=-1).to(v.dtype) @ v
        if self.use_xsa:
            vu = (v.float() / (v.float().norm(dim=-1, keepdim=True) + 1e-6)).to(v.dtype)
            y = y - (y * vu).sum(dim=-1, keepdim=True) * vu
        y = (y.transpose(1, 2) * (2.0 * torch.sigmoid(self.o_gate(h)).unsqueeze(-1))).reshape(B, T, D)
        x = x + self.o(y)
        return x + self.moe(self.n2(x))


class LoopedMoELM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, use_hypermoe: bool = True, use_xsa: bool = False, qk_mult: float = 1.0):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pre = MoELMBlock(d, 4, use_hypermoe, use_xsa, qk_mult)
        self.core = nn.ModuleList([MoELMBlock(d, 4, use_hypermoe, use_xsa, qk_mult) for _ in range(2)])
        self.post = MoELMBlock(d, 4, use_hypermoe, use_xsa, qk_mult)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x: torch.Tensor, passes: int = 2) -> torch.Tensor:
        h = self.pre(self.emb(x))
        for _ in range(passes):
            for b in self.core:
                h = b(h)
        return self.head(self.norm(self.post(h)))


def run_arm(name: str, tr: torch.Tensor, va: torch.Tensor, device: torch.device, *, use_hypermoe: bool, use_xsa: bool, qk_mult: float, muonh: bool, stochk: bool) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    model = LoopedMoELM(vocab=vocab, d=256, use_hypermoe=use_hypermoe, use_xsa=use_xsa, qk_mult=qk_mult).to(device)
    init_n = {n: p.detach().float().norm().clamp(min=1e-6) for n, p in model.named_parameters() if p.ndim == 2}
    m_params = [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and "emb" not in n and "head" not in n and "o_gate" not in n and "router" not in n]
    m_ids = {id(p) for _, p in m_params}
    adam = torch.optim.AdamW([p for p in model.parameters() if id(p) not in m_ids], lr=1e-3, weight_decay=0.01)
    mom = {n: torch.zeros_like(p) for n, p in m_params}
    moe_bytes = sum(p.numel() * p.element_size() for n, p in model.named_parameters() if ".moe." in n)
    steps = 600 if torch.cuda.is_available() else 3
    bs = 12
    t0 = time.time()
    for step in range(steps):
        idx = (step * bs) % max(1, len(tr) - bs)
        b = tr[idx : idx + bs].to(device)
        kp = ((step % 3) + 1) if stochk else 2
        adam.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        lg = model(b[:, :-1], passes=kp)
        F.cross_entropy(lg.reshape(-1, vocab), b[:, 1:].reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam.step()
        lr_s = min(1.0, (step + 1.0) / 25.0)
        with torch.no_grad():
            for n, p in m_params:
                if p.grad is None:
                    continue
                g = p.grad
                mom[n].mul_(0.95).add_(g)
                u = pe_mixed5_s8(g + 0.95 * mom[n])
                u = u * (u.float() * g.float() > 0).to(u.dtype)
                if muonh:
                    r0 = init_n[n]
                    pf = p.float() - (0.015 * lr_s * r0) * (u.float() / (u.float().norm() + 1e-7))
                    p.copy_((pf * (r0 / pf.norm().clamp(min=1e-6))).to(p.dtype))
                else:
                    p.mul_(1.0 - 0.015 * lr_s * 0.005).add_(u, alpha=-0.015 * lr_s)
    el = time.time() - t0
    drifts = [abs(float(p.detach().float().norm().item()) - float(init_n[n].item())) / float(init_n[n].item()) for n, p in m_params]
    res = {"arm": name, "moe_param_mb": round(moe_bytes / (1024 * 1024), 3), "elapsed_s": round(el, 2), "max_weight_norm_drift": round(max(drifts), 6)}
    model.eval()
    with torch.no_grad():
        vb = va[: min(32, len(va))].to(device)
        for kp in (1, 2, 3):
            lg = model(vb[:, :-1], passes=kp)
            res[f"val_loss_p{kp}"] = round(float(F.cross_entropy(lg.reshape(-1, vocab), vb[:, 1:].reshape(-1)).item()), 4)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens(seq_len=256 if torch.cuda.is_available() else 128)
    arms = [
        run_arm("indep_moe_s8_base", tr, va, device, use_hypermoe=False, use_xsa=False, qk_mult=1.0, muonh=False, stochk=False),
        run_arm("hypermoe_b8_r16", tr, va, device, use_hypermoe=True, use_xsa=False, qk_mult=1.0, muonh=False, stochk=False),
        run_arm("hypermoe_b8_r16_xsa_qk166", tr, va, device, use_hypermoe=True, use_xsa=True, qk_mult=1.66, muonh=False, stochk=False),
        run_arm("hypermoe_b8_r16_xsa_muonh_stochk", tr, va, device, use_hypermoe=True, use_xsa=True, qk_mult=1.66, muonh=True, stochk=True),
    ]
    out = {"experiment": "kaggle_pretrain_hypermoe_xsa_muonh_20261223", "device": str(device), "data_source": src, "arms": arms}
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
