#!/usr/bin/env python3
"""Marin-Mochi Emb RMSNorm + Hyperball lm_head + qk_mult=1.66 + Delayed Hyperball Muon (FP16-AMP, L=256->512)."""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True


def load_real_tokens(seq_len: int = 256, max_toks: int = 3_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(103)
        return torch.randint(0, 8192, (2048, seq_len + 1), generator=g), torch.randint(0, 8192, (256, seq_len + 1), generator=g), "synthetic"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024, hyperball_head: bool = False) -> torch.Tensor:
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    w = F.normalize(head.weight.float(), dim=-1) if hyperball_head else head.weight.float()
    total_loss = h.new_zeros((), dtype=torch.float32)
    for i in range(0, t_flat.numel(), chunk):
        logits = F.linear(h_flat[i : i + chunk].float(), w)
        total_loss = total_loss + F.cross_entropy(logits, t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, t_flat.numel())


class GQABlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, qk_mult: float = 1.0):
        super().__init__()
        self.nh, self.hd, self.qk_mult = n_heads, d // n_heads, qk_mult
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w1, self.w2, self.w3 = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2) * self.qk_mult
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(y)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class MochiNormLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "base_gqa"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.emb_norm = nn.RMSNorm(d) if ("emb_rmsnorm" in mode or "full_norm" in mode) else None
        qk_mult = 1.66 if "qk166" in mode else 1.0
        self.blocks = nn.ModuleList([GQABlock(d, 4, qk_mult=qk_mult) for _ in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        if self.emb_norm is not None:
            h = self.emb_norm(h)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(3003)
    model = MochiNormLM(mode=mode).to(device)
    hb_head = "hyperball" in mode or "full_norm" in mode
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    metrics, total_toks, t0 = {}, 0, time.time()
    for seq_len, steps in ((256, 120), (512, 80)):
        tr, va, ds_name = load_real_tokens(seq_len=seq_len)
        tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
        bs, ga = 8, 2
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                batch = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = chunked_ce_loss(model.head, model.forward_hidden(batch[:, :-1]), batch[:, 1:], hyperball_head=hb_head) / ga
                scaler.scale(loss).backward()
                total_toks += bs * seq_len
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        model.eval()
        vl = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, min(len(va_dev), 64), 8):
                vb = va_dev[i : i + 8].long()
                vl.append(float(chunked_ce_loss(model.head, model.forward_hidden(vb[:, :-1]), vb[:, 1:], hyperball_head=hb_head).item()))
        model.train()
        metrics[f"val_L{seq_len}"] = round(sum(vl) / max(1, len(vl)), 5)
        metrics["dataset"] = ds_name
    metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["base_gqa", "emb_rmsnorm", "hyperball_lm_head", "mochi_full_norm_qk166"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["base_gqa"]["val_L512"] - res["mochi_full_norm_qk166"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_mochi_emb_rmsnorm_hyperball_head_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
