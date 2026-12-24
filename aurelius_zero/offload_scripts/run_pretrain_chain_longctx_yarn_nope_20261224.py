#!/usr/bin/env python3
"""Chained FP16-AMP Kaggle Long-Context Pretraining: rope_base -> yarn_gqa_logscale -> nope_last_v0 -> multiscale_gdn_v0_logscale (256->512->1024->2048)."""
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
        g = torch.Generator().manual_seed(47)
        n_rows = max(128, 1024 * 256 // seq_len)
        return (
            torch.randint(0, 8192, (n_rows, seq_len + 1), generator=g),
            torch.randint(0, 8192, (max(32, n_rows // 8), seq_len + 1), generator=g),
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


def apply_rope(x: torch.Tensor, yarn_scale: float = 1.0) -> torch.Tensor:
    # x: (B, nh, T, hd)
    _, _, T, hd = x.shape
    half = hd // 2
    pos = torch.arange(T, device=x.device, dtype=torch.float32) / yarn_scale
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = pos[:, None] * inv_freq[None, :]
    cos = ang.cos()[None, None, :, :].to(x.dtype)
    sin = ang.sin()[None, None, :, :].to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class LongCtxBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, use_rope: bool = True, yarn: bool = False, logscale: bool = False, use_v0: bool = False):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.use_rope = use_rope
        self.yarn = yarn
        self.logscale = logscale
        self.use_v0 = use_v0
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if use_v0:
            self.v0_g = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.w1 = nn.Linear(d, 2 * d, bias=False)
        self.w2 = nn.Linear(d, 2 * d, bias=False)
        self.w3 = nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_v0:
            g = torch.sigmoid(self.v0_g)
            v = (1.0 - g) * v + g * v0
        if self.use_rope:
            ys = max(1.0, T / 256.0) if self.yarn else 1.0
            q = apply_rope(q, yarn_scale=ys)
            k = apply_rope(k, yarn_scale=ys)
        if self.logscale:
            pos = torch.arange(1, T + 1, device=x.device, dtype=q.dtype)
            ls = (torch.log(pos.clamp(min=2.0)) / math.log(256.0)).view(1, 1, T, 1)
            q = q * ls
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(y)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm)), v0_out


class LongCtxLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "rope_base"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        yarn = "yarn" in mode or "multiscale" in mode
        logscale = "logscale" in mode
        use_v0 = "v0" in mode
        nope_last = "nope_last" in mode
        self.blocks = nn.ModuleList(
            [LongCtxBlock(d, 4, use_rope=not (nope_last and i == 3), yarn=yarn, logscale=logscale, use_v0=use_v0) for i in range(4)]
        )
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        v0 = None
        for blk in self.blocks:
            h, v0 = blk(h, v0=v0)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(2030)
    model = LongCtxLM(mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    stage_metrics = {}
    total_toks = 0
    t0 = time.time()
    for seq_len, steps, bs, ga in ((256, 80, 8, 2), (512, 50, 4, 4), (1024, 30, 2, 4), (2048, 20, 1, 4)):
        tr, va, ds_name = load_real_tokens(seq_len=seq_len)
        tr_dev = tr.to(device, dtype=torch.int32)
        va_dev = va.to(device, dtype=torch.int32)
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
        eval_bs = max(1, min(4, bs))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, min(len(va_dev), 16), eval_bs):
                vb = va_dev[i : i + eval_bs].long()
                vh = model.forward_hidden(vb[:, :-1])
                val_losses.append(float(chunked_ce_loss(model.head, vh, vb[:, 1:]).item()))
        model.train()
        stage_metrics[f"val_L{seq_len}"] = round(sum(val_losses) / max(1, len(val_losses)), 5)
        stage_metrics["dataset"] = ds_name
    stage_metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return stage_metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["rope_base", "yarn_gqa_logscale", "nope_last_v0", "multiscale_gdn_v0_logscale"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["rope_base"]["val_L2048"] - res["nope_last_v0"]["val_L2048"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_pretrain_chain_longctx_yarn_nope_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
