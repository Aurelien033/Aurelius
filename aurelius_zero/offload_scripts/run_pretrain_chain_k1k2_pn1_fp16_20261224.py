#!/usr/bin/env python3
"""Chained FP16-AMP Kaggle Pretraining: k1_only -> full_k2 -> pn1_phantom -> stochk_mono_beta085 (L=256->512)."""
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


def load_real_tokens(seq_len: int = 256, max_toks: int = 3_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(42)
        return (
            torch.randint(0, 8192, (2048, seq_len + 1), generator=g),
            torch.randint(0, 8192, (256, seq_len + 1), generator=g),
            "synthetic",
        )
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    n_tok = t_flat.numel()
    for i in range(0, n_tok, chunk):
        logits = head(h_flat[i : i + chunk]).float()
        total_loss = total_loss + F.cross_entropy(logits, t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, n_tok)


class LoopBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, 2 * d, bias=False)
        self.w2 = nn.Linear(d, 2 * d, bias=False)
        self.w3 = nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(y)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class LoopK1K2LM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "k1_only"):
        super().__init__()
        self.mode = mode
        self.emb = nn.Embedding(vocab, d)
        self.prelude = LoopBlock(d)
        self.core = nn.ModuleList([LoopBlock(d), LoopBlock(d)])
        self.coda = LoopBlock(d)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        h = self.prelude(self.emb(x))
        if self.mode == "k1_only":
            for blk in self.core:
                h = blk(h)
        elif self.mode == "full_k2":
            for _ in range(2):
                for blk in self.core:
                    h = blk(h)
        elif self.mode == "pn1_phantom":
            with torch.no_grad():
                for blk in self.core:
                    h = blk(h)
            for blk in self.core:
                h = blk(h)
        elif self.mode == "stochk_mono_beta085":
            # Monotonic stochastic K in {1, 2} with beta=0.85 curriculum
            use_k2 = ((step_idx * 17 + 3) % 20) < 17
            if use_k2:
                with torch.no_grad():
                    for blk in self.core:
                        h = blk(h)
            for blk in self.core:
                h = blk(h)
        return self.norm(self.coda(h))


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(1337)
    model = LoopK1K2LM(mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    stage_metrics = {}
    total_toks = 0
    t0 = time.time()
    for seq_len, steps in ((256, 120), (512, 80)):
        tr, va, ds_name = load_real_tokens(seq_len=seq_len)
        tr_dev = tr.to(device, dtype=torch.int32)
        va_dev = va.to(device, dtype=torch.int32)
        bs, ga = 8, 2
        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                idx = torch.randint(0, len(tr_dev), (bs,), device=device)
                batch = tr_dev[idx].long()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    h = model.forward_hidden(batch[:, :-1], step_idx=s)
                    loss = chunked_ce_loss(model.head, h, batch[:, 1:]) / ga
                scaler.scale(loss).backward()
                total_toks += bs * seq_len
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        model.eval()
        val_losses = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, min(len(va_dev), 64), 8):
                vb = va_dev[i : i + 8].long()
                vh = model.forward_hidden(vb[:, :-1], step_idx=0)
                val_losses.append(float(chunked_ce_loss(model.head, vh, vb[:, 1:]).item()))
        model.train()
        stage_metrics[f"val_L{seq_len}"] = round(sum(val_losses) / max(1, len(val_losses)), 5)
        stage_metrics["dataset"] = ds_name
    elapsed = max(1e-6, time.time() - t0)
    stage_metrics["tok_per_s"] = round(total_toks / elapsed, 1)
    return stage_metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["k1_only", "full_k2", "pn1_phantom", "stochk_mono_beta085"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["k1_only"]["val_L512"] - res["pn1_phantom"]["val_L512"]) >= 1e-6, "AAIG failed: identical arms"
    out = {
        "job_id": "kaggle_pretrain_chain_k1k2_pn1_fp16_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
