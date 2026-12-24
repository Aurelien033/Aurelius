#!/usr/bin/env python3
"""Chained FP16-AMP Kaggle Pretraining: base_gqa -> value_residual_v0 -> v0_pass_xsa_wavelet -> v0_pass_xsa_wavelet_engram."""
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
        g = torch.Generator().manual_seed(43)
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


class XSAWaveletBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, use_v0: bool = False, use_xsa: bool = False, use_wavelet: bool = False):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.use_v0 = use_v0
        self.use_xsa = use_xsa
        self.use_wavelet = use_wavelet
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if use_v0:
            self.v0_gate = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        if use_xsa:
            self.xsa_alpha = nn.Parameter(torch.zeros(1, 1, 1))
        if use_wavelet:
            self.wav_w = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.w1 = nn.Linear(d, 2 * d, bias=False)
        self.w2 = nn.Linear(d, 2 * d, bias=False)
        self.w3 = nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None = None, pass_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        if v0 is None:
            v0_out = v
        else:
            v0_out = v0
            if self.use_v0:
                g = torch.sigmoid(self.v0_gate)
                v = (1.0 - g) * v + g * v0
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.use_xsa and pass_idx > 0:
            vn = F.normalize(v.float(), dim=-1)
            proj = (y.float() * vn).sum(dim=-1, keepdim=True) * vn
            y = (y.float() - torch.sigmoid(self.xsa_alpha) * proj).to(y.dtype)
        y = y.transpose(1, 2).reshape(B, T, D)
        if self.use_wavelet and T >= 2:
            # Causal Haar wavelet detail injection on token pairs
            y_pad = F.pad(y, (0, 0, 1, 0))
            low = 0.5 * (y_pad[:, :-1] + y)
            high = 0.5 * (y - y_pad[:, :-1])
            w = torch.softmax(self.wav_w, dim=0)
            y = w[0] * low + w[1] * (y + high)
        x = x + self.o(y)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm)), v0_out


class V0XSAWaveletLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "base_gqa"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        use_v0 = "v0" in mode or "value_residual" in mode
        use_xsa = "xsa" in mode
        use_wav = "wavelet" in mode
        self.use_engram = "engram" in mode
        self.blocks = nn.ModuleList([XSAWaveletBlock(d, 4, use_v0, use_xsa, use_wav) for _ in range(4)])
        if self.use_engram:
            self.engram = nn.Embedding(4096, d)
            nn.init.normal_(self.engram.weight, std=0.02)
            self.eng_gate = nn.Parameter(torch.zeros(1))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        if self.use_engram:
            x_prev = F.pad(x[:, :-1], (1, 0))
            bi = ((x * 131 + x_prev) % 4096)
            h = h + torch.tanh(self.eng_gate) * self.engram(bi)
        v0 = None
        for pass_idx in range(2):
            for blk in self.blocks:
                h, v0 = blk(h, v0=v0, pass_idx=pass_idx)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(2026)
    model = V0XSAWaveletLM(mode=mode).to(device)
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
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                idx = torch.randint(0, len(tr_dev), (bs,), device=device)
                batch = tr_dev[idx].long()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    h = model.forward_hidden(batch[:, :-1])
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
                vh = model.forward_hidden(vb[:, :-1])
                val_losses.append(float(chunked_ce_loss(model.head, vh, vb[:, 1:]).item()))
        model.train()
        stage_metrics[f"val_L{seq_len}"] = round(sum(val_losses) / max(1, len(val_losses)), 5)
        stage_metrics["dataset"] = ds_name
    stage_metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return stage_metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["base_gqa", "value_residual_v0", "v0_pass_xsa_wavelet", "v0_pass_xsa_wavelet_engram"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["base_gqa"]["val_L512"] - res["v0_pass_xsa_wavelet"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_pretrain_chain_v0_xsa_wavelet_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
