#!/usr/bin/env python3
"""Kaggle Failure-Rescue Pretraining 3: Pre-Orth CSG-PE5 + Delayed Hyperball + Pass-Gated XSA."""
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


def csg_pe5(G: torch.Tensor, polish_steps: int = 2) -> torch.Tensor:
    trans = G.shape[-2] > G.shape[-1]
    X = G.float().t() if trans else G.float()
    X = X / X.norm().clamp(min=1e-7)
    A = X @ X.t()
    B = A @ A
    s8 = (B * B).sum().clamp(min=1e-30).pow(0.125)
    gA = A.abs().sum(dim=-1).amax().sqrt()
    gB = B.abs().sum(dim=-1).amax().pow(0.25)
    al = (1.0 / (1.001 * torch.minimum(s8, torch.minimum(gA, gB)).clamp(min=1e-7))).clamp(max=1e6)
    cs = [(8.2051, -22.9019, 16.4607), (4.0664, -2.8612, 0.5184), (3.9096, -2.8234, 0.5250), (3.2856, -2.4153, 0.4853), (2.2779, -1.6198, 0.3985)]
    X = (cs[0][0] * al) * X + ((cs[0][1] * al.pow(3)) * A + (cs[0][2] * al.pow(5)) * B) @ X
    for a, b, c in cs[1:]:
        Ai = X @ X.t()
        X = a * X + (b * Ai + c * (Ai @ Ai)) @ X
    for _ in range(polish_steps):
        Ai = X @ X.t()
        X = 1.875 * X + (-1.25 * Ai + 0.375 * (Ai @ Ai)) @ X
    return (X.t() if trans else X).to(G.dtype)


class XSABlock(nn.Module):
    def __init__(self, d: int = 256, nh: int = 4, xsa_mode: str = "none"):
        super().__init__()
        self.nh, self.hd, self.xsa_mode = nh, d // nh, xsa_mode
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w1, self.w2, self.w3 = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)
        if xsa_mode == "pass_gated":
            self.c0 = nn.Parameter(torch.full((nh,), 2.0))
            self.c1 = nn.Parameter(torch.full((nh,), 0.5))

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        k = F.rms_norm(k.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        att = att.masked_fill(torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1), float("-inf"))
        y = F.softmax(att.float(), dim=-1).to(v.dtype) @ v
        if self.xsa_mode != "none":
            vu = (v.float() / (v.float().norm(dim=-1, keepdim=True) + 1e-6)).to(v.dtype)
            proj = (y * vu).sum(dim=-1, keepdim=True) * vu
            al = 1.0 if self.xsa_mode == "uncond" else torch.sigmoid(self.c0 - F.softplus(self.c1) * float(pass_idx)).view(1, -1, 1, 1)
            y = y - al * proj
        x = x + self.o(y.transpose(1, 2).reshape(B, T, D))
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class LoopedLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, xsa_mode: str = "none"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pre = XSABlock(d, 4, "none")
        self.core = nn.ModuleList([XSABlock(d, 4, xsa_mode), XSABlock(d, 4, xsa_mode)])
        self.post = XSABlock(d, 4, "none")
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x: torch.Tensor, K: int = 2) -> torch.Tensor:
        h = self.pre(self.emb(x), 0)
        for p in range(K):
            for blk in self.core:
                h = blk(h, p)
        return self.head(self.norm(self.post(h, 0)))


def run_arm(name: str, pre_orth: bool, polish: int, hb_lock: int, xsa_mode: str, tr: torch.Tensor, va: torch.Tensor, device: torch.device) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    model = LoopedLM(vocab=vocab, d=256, xsa_mode=xsa_mode).to(device)
    m_params = [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and "emb" not in n and "head" not in n]
    m_ids = {id(p) for _, p in m_params}
    adam = torch.optim.AdamW([p for p in model.parameters() if id(p) not in m_ids], lr=1e-3, weight_decay=0.01)
    mom = {n: torch.zeros_like(p) for n, p in m_params}
    radii: dict[str, torch.Tensor] = {}
    steps = 500 if torch.cuda.is_available() else 3
    bs = 12
    orth_errs = []
    t0 = time.time()
    for step in range(steps):
        idx = (step * bs) % max(1, len(tr) - bs)
        b = tr[idx : idx + bs].to(device)
        adam.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        lg = model(b[:, :-1], K=2)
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
                nes = g.float() + 0.95 * mom[n].float()
                if pre_orth:
                    mask = (nes * g.float() > 0).float()
                    pre = nes * mask / mask.mean().clamp(min=1e-3)
                    u = csg_pe5(pre, polish_steps=polish)
                else:
                    u = csg_pe5(nes, polish_steps=polish)
                    u = u * (u * g.float() > 0).float()
                if step == steps - 1 and len(orth_errs) < 4:
                    orth_errs.append(float((u @ u.t() - torch.eye(u.shape[0], device=device)).norm().item()))
                if hb_lock >= 0 and step >= hb_lock:
                    if n not in radii:
                        radii[n] = p.detach().float().norm().clamp(min=1e-6)
                    r0 = radii[n]
                    wh = p.float() / p.float().norm().clamp(min=1e-6)
                    ut = u - (u * wh).sum() * wh
                    pf = p.float() - (0.015 * lr_s * r0) * (ut / (ut.norm() + 1e-7))
                    p.copy_((pf * (r0 / pf.norm().clamp(min=1e-6))).to(p.dtype))
                else:
                    p.mul_(1.0 - 0.015 * lr_s * 0.005).add_(u.to(p.dtype), alpha=-0.015 * lr_s)
    el = time.time() - t0
    res = {"arm": name, "elapsed_s": round(el, 2), "mean_orth_err": round(sum(orth_errs) / max(1, len(orth_errs)), 5)}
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
        run_arm("pe_s8_post_cautious", False, 0, -1, "none", tr, va, device),
        run_arm("rescue_pre_orth_csg_pe5", True, 2, -1, "none", tr, va, device),
        run_arm("failed_hyperball_r0", False, 0, 0, "uncond", tr, va, device),
        run_arm("rescue_delayed_hb_pass_xsa", True, 2, 100, "pass_gated", tr, va, device),
    ]
    out = {"experiment": "kaggle_rescue_csg_polar_delayed_hb_20261224", "device": str(device), "data_source": src, "arms": arms}
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
