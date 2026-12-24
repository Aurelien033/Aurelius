#!/usr/bin/env python3
"""Kaggle Pretraining: Value-Residual v0 + NoPE every 4th + Engram + cap_smebu_v2."""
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


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    T, hd = x.shape[2], x.shape[3]
    inv = 1.0 / (500000.0 ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    fr = torch.outer(pos, inv)
    c, s = torch.cos(fr)[None, None, :, :], torch.sin(fr)[None, None, :, :]
    x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
    return torch.cat([x1 * c.to(x.dtype) - x2 * s.to(x.dtype), x2 * c.to(x.dtype) + x1 * s.to(x.dtype)], dim=-1)


class HybridMemBlock(nn.Module):
    def __init__(self, d: int = 256, nh: int = 4, use_rope: bool = True, use_v0: bool = False):
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.use_rope, self.use_v0 = use_rope, use_v0
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if use_v0:
            self.v0_alpha = nn.Parameter(torch.tensor(0.2))
        self.router = nn.Linear(d, 8, bias=False)
        self.register_buffer("router_bias", torch.zeros(8))
        self.register_buffer("smebu_vel", torch.zeros(8))
        self.ew1 = nn.Parameter(torch.randn(8, d, d) * 0.02)
        self.ew2 = nn.Parameter(torch.randn(8, d, d) * 0.02)

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        k = F.rms_norm(k.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        if self.use_rope:
            q, k = apply_rope(q), apply_rope(k)
        if v0 is None:
            v0_out = v
        else:
            v0_out = v0
            if self.use_v0:
                a = torch.sigmoid(self.v0_alpha)
                v = (1.0 - a) * v + a * v0
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        att = att.masked_fill(torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1), float("-inf"))
        y = (F.softmax(att.float(), dim=-1).to(v.dtype) @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(y)
        xm = self.n2(x)
        probs = F.softmax(self.router(xm).float(), dim=-1)
        idx = (probs + self.router_bias).argmax(dim=-1)
        loads = F.one_hot(idx, 8).float().mean(dim=(0, 1))
        out = torch.zeros_like(xm)
        for e in range(8):
            m = (idx == e)
            if m.any():
                out[m] = (F.silu(xm[m] @ self.ew1[e].t()) @ self.ew2[e].t()) * probs[m, e].to(xm.dtype).unsqueeze(-1)
        return x + out, v0_out, loads


class HybridMemLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, use_v0: bool = False, nope_4th: bool = False, use_engram: bool = False):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.engram = nn.Embedding(8192, 64) if use_engram else None
        self.eng_proj = nn.Linear(64, d, bias=False) if use_engram else None
        if self.eng_proj is not None:
            nn.init.zeros_(self.eng_proj.weight)
        self.blocks = nn.ModuleList([
            HybridMemBlock(d, 4, use_rope=not (nope_4th and i == 3), use_v0=(use_v0 and i > 0))
            for i in range(4)
        ])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.emb(x)
        if self.engram is not None:
            x_prev = torch.roll(x, 1, dims=1)
            x_prev[:, 0] = 0
            h_idx = ((x * 1315423911) ^ (x_prev * 2654435761)) % 8192
            h = h + self.eng_proj(self.engram(h_idx))
        v0 = None
        loads_all = []
        for blk in self.blocks:
            h, v0, ld = blk(h, v0)
            loads_all.append(ld)
        return self.head(self.norm(h)), loads_all


def run_arm(name: str, tr: torch.Tensor, va: torch.Tensor, device: torch.device, *, use_v0: bool, nope_4th: bool, use_engram: bool, smebu: bool) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    model = HybridMemLM(vocab=vocab, d=256, use_v0=use_v0, nope_4th=nope_4th, use_engram=use_engram).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
    steps = 800 if torch.cuda.is_available() else 3
    bs = 12
    t0 = time.time()
    last_loads = None
    for step in range(steps):
        idx = (step * bs) % max(1, len(tr) - bs)
        b = tr[idx : idx + bs].to(device)
        opt.zero_grad(set_to_none=True)
        lg, last_loads = model(b[:, :-1])
        F.cross_entropy(lg.reshape(-1, vocab), b[:, 1:].reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if smebu:
            with torch.no_grad():
                for blk in model.blocks:
                    err = (1.0 / 8.0) - last_loads[0] if False else None
                for blk, ld in zip(model.blocks, last_loads):
                    err = (1.0 / 8.0) - ld.detach()
                    blk.smebu_vel.mul_(0.9).add_(torch.tanh(err * 16.0), alpha=0.1)
                    blk.router_bias.add_(blk.smebu_vel, alpha=1e-4).clamp_(-1.0, 1.0)
    el = time.time() - t0
    ld_np = torch.stack(last_loads).detach().cpu().numpy()
    p_s = np.clip(ld_np, 1e-8, 1.0)
    ent = float(np.mean(-np.sum(p_s * np.log(p_s), axis=-1) / math.log(8.0)))
    skew = float(np.mean(np.max(ld_np, axis=-1) * 8.0))
    res = {"arm": name, "elapsed_s": round(el, 2), "router_ent": round(ent, 4), "router_max_skew": round(skew, 4)}
    model.eval()
    with torch.no_grad():
        vb = va[: min(32, len(va))].to(device)
        for L in (128, 256, 512):
            if L + 1 <= vb.shape[1]:
                lg, _ = model(vb[:, :L])
                res[f"val_loss_L{L}"] = round(float(F.cross_entropy(lg.reshape(-1, vocab), vb[:, 1 : L + 1].reshape(-1)).item()), 4)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens(seq_len=512 if torch.cuda.is_available() else 128)
    arms = [
        run_arm("base_gqa_rope_moe", tr, va, device, use_v0=False, nope_4th=False, use_engram=False, smebu=False),
        run_arm("plus_value_residual_v0", tr, va, device, use_v0=True, nope_4th=False, use_engram=False, smebu=False),
        run_arm("plus_nope_every_4th", tr, va, device, use_v0=False, nope_4th=True, use_engram=False, smebu=False),
        run_arm("plus_engram_smebu_v0_nope", tr, va, device, use_v0=True, nope_4th=True, use_engram=True, smebu=True),
    ]
    out = {"experiment": "kaggle_pretrain_aux_router_engram_20261223", "device": str(device), "data_source": src, "arms": arms}
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
