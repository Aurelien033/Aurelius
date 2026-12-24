#!/usr/bin/env python3
"""Marin-Mochi 3:1 Local Partial-RoPE SWA : Global NoPE + LogScale + qk_mult=1.66 + XSA (L=256->512->1024->2048)."""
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

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True


def load_real_tokens(seq_len: int = 256, max_toks: int = 4_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(102)
        nr = max(128, 1024 * 256 // seq_len)
        return torch.randint(0, 8192, (nr, seq_len + 1), generator=g), torch.randint(0, 8192, (max(32, nr // 8), seq_len + 1), generator=g), "synthetic"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    for i in range(0, t_flat.numel(), chunk):
        total_loss = total_loss + F.cross_entropy(head(h_flat[i : i + chunk]).float(), t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, t_flat.numel())


def apply_partial_rope(x: torch.Tensor, partial_frac: float = 1.0) -> torch.Tensor:
    _, _, T, hd = x.shape
    r_dim = int(hd * partial_frac)
    half = r_dim // 2
    if half == 0:
        return x
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = pos[:, None] * inv_freq[None, :]
    cos, sin = ang.cos()[None, None, :, :].to(x.dtype), ang.sin()[None, None, :, :].to(x.dtype)
    xr, x_pass = x[..., :r_dim], x[..., r_dim:]
    x1, x2 = xr[..., :half], xr[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x_pass], dim=-1)


class MochiHybridAttnBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, use_rope: bool = True, partial_frac: float = 1.0, swa_win: int = 0, logscale: bool = False, qk_mult: float = 1.0, use_xsa: bool = False):
        super().__init__()
        self.nh, self.hd = n_heads, d // n_heads
        self.use_rope, self.partial_frac, self.swa_win = use_rope, partial_frac, swa_win
        self.logscale, self.qk_mult, self.use_xsa = logscale, qk_mult, use_xsa
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w1, self.w2, self.w3 = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        if self.use_rope:
            q = apply_partial_rope(q, self.partial_frac)
            k = apply_partial_rope(k, self.partial_frac)
        if self.logscale:
            pos = torch.arange(1, T + 1, device=x.device, dtype=q.dtype)
            q = q * (torch.log(pos.clamp(min=2.0)) / math.log(256.0)).view(1, 1, T, 1)
        if self.qk_mult != 1.0:
            q = q * self.qk_mult
        if self.swa_win > 0 and T > self.swa_win:
            idx_t = torch.arange(T, device=x.device)
            mask = (idx_t[:, None] >= idx_t[None, :]) & ((idx_t[:, None] - idx_t[None, :]) < self.swa_win)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.use_xsa:
            vn = F.normalize(v.float(), dim=-1)
            y = (y.float() - (y.float() * vn).sum(dim=-1, keepdim=True) * vn).to(y.dtype)
        x = x + self.o(y.transpose(1, 2).reshape(B, T, D))
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class MochiHybridNoPELM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "rope_base"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        blocks = []
        for i in range(4):
            is_global = (i == 3)
            if mode == "rope_base":
                blocks.append(MochiHybridAttnBlock(d, 4, True, 1.0, 0, False, 1.0, False))
            elif mode == "mochi_partial_rope_swa":
                blocks.append(MochiHybridAttnBlock(d, 4, True, 0.5, 0 if is_global else 256, False, 1.0, False))
            elif mode == "mochi_3to1_nope_logscale":
                blocks.append(MochiHybridAttnBlock(d, 4, not is_global, 0.5, 0 if is_global else 256, is_global, 1.66, False))
            else:
                blocks.append(MochiHybridAttnBlock(d, 4, not is_global, 0.5, 0 if is_global else 256, is_global, 1.66, True))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(3002)
    model = MochiHybridNoPELM(mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    metrics, total_toks, t0 = {}, 0, time.time()
    for seq_len, steps, bs, ga in ((256, 80, 8, 2), (512, 50, 4, 4), (1024, 30, 2, 4), (2048, 20, 1, 4)):
        tr, va, ds_name = load_real_tokens(seq_len=seq_len)
        tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                batch = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = chunked_ce_loss(model.head, model.forward_hidden(batch[:, :-1]), batch[:, 1:]) / ga
                scaler.scale(loss).backward()
                total_toks += bs * seq_len
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        model.eval()
        vl, ev_bs = [], max(1, min(4, bs))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, min(len(va_dev), 16), ev_bs):
                vb = va_dev[i : i + ev_bs].long()
                vl.append(float(chunked_ce_loss(model.head, model.forward_hidden(vb[:, :-1]), vb[:, 1:]).item()))
        model.train()
        metrics[f"val_L{seq_len}"] = round(sum(vl) / max(1, len(vl)), 5)
        metrics["dataset"] = ds_name
    metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["rope_base", "mochi_partial_rope_swa", "mochi_3to1_nope_logscale", "mochi_full_attn_xsa_qk166"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["rope_base"]["val_L2048"] - res["mochi_full_attn_xsa_qk166"]["val_L2048"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_mochi_hybrid_nope_partialrope_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
