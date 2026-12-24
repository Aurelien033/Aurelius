#!/usr/bin/env python3
"""Kaggle Wave-3: Fixed TTT-Loop associative recall + GPU Hyperball MuonH + XSA + 1.66 QK mult."""
from __future__ import annotations

import glob
import json
import math
import os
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
        tr = torch.randint(0, 8192, (4096, seq_len + 1), generator=g)
        va = torch.randint(0, 8192, (512, seq_len + 1), generator=g)
        return tr, va, "synthetic_fallback"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    n = min(len(arr), max_toks)
    tr_np = np.array(arr[:n], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    if vcands:
        varr = np.memmap(vcands[0], dtype=np.uint16, mode="r")
        va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64)
    else:
        va_np = tr_np[-min(len(tr_np), 262144) :]
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, f"{Path(cands[0]).name} ({len(tr):,} seqs)"


def pe_mixed5_s8(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    if g.ndim < 2:
        return g
    trans = g.shape[-2] > g.shape[-1]
    xf = g.float()
    if trans:
        xf = xf.transpose(-1, -2)
    frob = xf.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
    x0 = xf / frob
    A = x0 @ x0.transpose(-1, -2)
    B = A @ A
    s8 = (B * B).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-30).pow(0.125)
    alpha = (1.0 / (1.01 * s8)).clamp(max=1e6)
    coeffs = [
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
    ]
    a0, b0, c0 = coeffs[0]
    x = ((a0 * alpha) * x0 + ((b0 * alpha.pow(3)) * A + (c0 * alpha.pow(5)) * B) @ x0).to(torch.bfloat16)
    for a, b, c in coeffs[1:steps]:
        A_b = x @ x.transpose(-1, -2)
        x = a * x + (b * A_b + c * (A_b @ A_b)) @ x
    if trans:
        x = x.transpose(-1, -2)
    return x.to(g.dtype)


def stage_a_ttt_fixed(device: torch.device) -> dict:
    """Fixed TTTLoopFastWeight associative recall: bind (k_t -> v_target_t) properly."""
    torch.manual_seed(123)
    d = 64
    out = {}
    for L in (64, 256, 512):
        # Distinct random keys and target values (fixes Wave-2 k==v bug)
        k_seq = F.normalize(torch.randn(8, L, d, device=device), dim=-1)
        v_target = F.normalize(torch.randn(8, L, d, device=device), dim=-1)
        # Baseline: untrained linear readout (no fast-weight state)
        W0 = torch.eye(d, device=device)
        pred_base = F.normalize(k_seq @ W0, dim=-1)
        cos_base = float((pred_base * v_target).sum(dim=-1).mean().item())
        mse_base = float(F.mse_loss(pred_base, v_target).item())

        # Fixed delta-rule TTT fast weight: W <- (1-decay)*W + lr * (v_t - W k_t) k_t^T
        W = torch.zeros(8, d, d, device=device)
        lr = 0.5
        decay = 0.002
        cos_list, mse_list = [], []
        for t in range(L):
            kt = k_seq[:, t]          # (B, d)
            vt = v_target[:, t]       # (B, d)
            err = vt - torch.bmm(W, kt.unsqueeze(-1)).squeeze(-1)
            W = (1.0 - decay) * W + lr * torch.bmm(err.unsqueeze(-1), kt.unsqueeze(1))
        # Recall pass over all stored keys
        preds = torch.bmm(k_seq, W.transpose(-1, -2))
        preds_n = F.normalize(preds, dim=-1)
        cos_ttt = float((preds_n * v_target).sum(dim=-1).mean().item())
        mse_ttt = float(F.mse_loss(preds, v_target).item())
        out[f"L_{L}"] = {
            "cos_base": round(cos_base, 4),
            "mse_base": round(mse_base, 4),
            "cos_ttt_delta": round(cos_ttt, 4),
            "mse_ttt_delta": round(mse_ttt, 4),
            "cos_gain": round(cos_ttt - cos_base, 4),
        }
    return out


class MiniBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, use_xsa: bool = False, qk_mult: float = 1.0):
        super().__init__()
        self.d = d
        self.nh = n_heads
        self.hd = d // n_heads
        self.use_xsa = use_xsa
        self.qk_mult = qk_mult
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.o_gate = nn.Linear(d, n_heads, bias=False)
        self.w1 = nn.Linear(d, 2 * d, bias=False)
        self.w2 = nn.Linear(d, 2 * d, bias=False)
        self.w3 = nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        q = F.rms_norm(q, (self.hd,))
        k = F.rms_norm(k, (self.hd,))
        scale = self.qk_mult / math.sqrt(self.hd)
        att = (q @ k.transpose(-1, -2)) * scale
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        y = F.softmax(att.float(), dim=-1).to(v.dtype) @ v
        if self.use_xsa:
            vn = v.float()
            vu = (vn / (vn.norm(dim=-1, keepdim=True) + 1e-6)).to(v.dtype)
            y = y - (y * vu).sum(dim=-1, keepdim=True) * vu
        y = y.transpose(1, 2)
        og = 2.0 * torch.sigmoid(self.o_gate(h)).unsqueeze(-1)
        y = (y * og).reshape(B, T, D)
        x = x + self.o(y)
        xm = self.n2(x)
        x = x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))
        return x


class MiniLoopedLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, n_heads: int = 4, use_xsa: bool = False, qk_mult: float = 1.0):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pre = MiniBlock(d, n_heads, use_xsa=use_xsa, qk_mult=qk_mult)
        self.core = nn.ModuleList([MiniBlock(d, n_heads, use_xsa=use_xsa, qk_mult=qk_mult) for _ in range(2)])
        self.post = MiniBlock(d, n_heads, use_xsa=use_xsa, qk_mult=qk_mult)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx: torch.Tensor, passes: int = 2) -> torch.Tensor:
        x = self.pre(self.emb(idx))
        for _ in range(passes):
            for blk in self.core:
                x = blk(x)
        return self.head(self.norm(self.post(x)))


def run_stage_b_arm(
    name: str,
    tr: torch.Tensor,
    va: torch.Tensor,
    device: torch.device,
    *,
    use_xsa: bool = False,
    qk_mult: float = 1.0,
    hyperball_muon: bool = False,
    steps: int = 300,
    bs: int = 16,
) -> dict:
    torch.manual_seed(42)
    vocab = int(max(tr.max().item(), va.max().item())) + 1
    vocab = max(vocab, 32768)
    model = MiniLoopedLM(vocab=vocab, d=256, n_heads=4, use_xsa=use_xsa, qk_mult=qk_mult).to(device)
    init_norms = {n: p.detach().float().norm().clamp(min=1e-6) for n, p in model.named_parameters() if p.ndim >= 2}
    muon_params = [
        (n, p) for n, p in model.named_parameters()
        if p.ndim >= 2 and "emb" not in n and "head" not in n and "o_gate" not in n
    ]
    muon_ids = {id(p) for _, p in muon_params}
    adam_params = [p for p in model.parameters() if id(p) not in muon_ids]
    adam = torch.optim.AdamW(adam_params, lr=1e-3, weight_decay=0.01)
    mom = {n: torch.zeros_like(p) for n, p in muon_params}
    t0 = time.time()
    lr_m = 0.015
    for step in range(steps):
        idx = (step * bs) % max(1, len(tr) - bs)
        batch = tr[idx : idx + bs].to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        adam.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        logits = model(x, passes=2)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam.step()
        lr_s = min(1.0, (step + 1.0) / 25.0)
        with torch.no_grad():
            for n, p in muon_params:
                if p.grad is None:
                    continue
                g = p.grad
                m = mom[n]
                m.mul_(0.95).add_(g)
                u = pe_mixed5_s8(g + 0.95 * m, steps=5)
                u = u * (u.float() * g.float() > 0).to(u.dtype)
                if hyperball_muon:
                    r0 = init_norms[n]
                    u_dir = u.float() / (u.float().norm() + 1e-7)
                    pf = p.float() - (lr_m * lr_s * r0) * u_dir
                    p.copy_((pf * (r0 / pf.norm().clamp(min=1e-6))).to(p.dtype))
                else:
                    p.mul_(1.0 - lr_m * lr_s * 0.005).add_(u, alpha=-lr_m * lr_s)
    elapsed = time.time() - t0
    norm_drifts = []
    for n, p in muon_params:
        r0 = float(init_norms[n].item())
        rf = float(p.detach().float().norm().item())
        norm_drifts.append(abs(rf - r0) / r0)
    res = {
        "arm": name,
        "elapsed_s": round(elapsed, 2),
        "tok_per_s": round((steps * bs * (tr.shape[1] - 1)) / max(elapsed, 1e-6), 1),
        "max_weight_norm_drift": round(max(norm_drifts), 6),
    }
    model.eval()
    with torch.no_grad():
        vb = va[: min(64, len(va))].to(device)
        vx, vy = vb[:, :-1], vb[:, 1:]
        for kp in (1, 2, 3):
            lg = model(vx, passes=kp)
            res[f"val_loss_p{kp}"] = round(float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), vy.reshape(-1)).item()), 4)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens(seq_len=256)
    stage_a = stage_a_ttt_fixed(device)
    steps = 300 if torch.cuda.is_available() else 3
    stage_b = [
        run_stage_b_arm("s8_base", tr, va, device, steps=steps),
        run_stage_b_arm("s8_hyperball_muonh", tr, va, device, hyperball_muon=True, steps=steps),
        run_stage_b_arm("s8_xsa", tr, va, device, use_xsa=True, steps=steps),
        run_stage_b_arm("s8_muonh_xsa_qk166", tr, va, device, hyperball_muon=True, use_xsa=True, qk_mult=1.66, steps=steps),
    ]
    out = {
        "experiment": "kaggle_wave3_ttt_fixed_hyperball_20261223",
        "device": str(device),
        "data_source": src,
        "stage_a_ttt_fixed": stage_a,
        "stage_b_hyperball_xsa": stage_b,
    }
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
