#!/usr/bin/env python3
"""Chained FP16-AMP Kaggle Pretraining: indep_moe_base -> bihypermoe_orth -> bihypermoe_dsfcbr_lcmhc (L=256->512)."""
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
        g = torch.Generator().manual_seed(46)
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


class BiHyperMoEFFN(nn.Module):
    def __init__(self, d: int = 256, n_exp: int = 8, rank: int = 32, use_hyper: bool = False, use_dsfcbr: bool = False):
        super().__init__()
        self.d = d
        self.n_exp = n_exp
        self.use_hyper = use_hyper
        self.use_dsfcbr = use_dsfcbr
        self.router = nn.Linear(d, n_exp, bias=False)
        if use_hyper:
            # Shared orthogonal basis + rank-32 expert adapters
            self.u_up = nn.Linear(d, 2 * d, bias=False)
            self.u_down = nn.Linear(2 * d, d, bias=False)
            self.lora_a = nn.Parameter(torch.randn(n_exp, d, rank) * 0.02)
            self.lora_b = nn.Parameter(torch.zeros(n_exp, rank, d))
        else:
            self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d, d, bias=False), nn.SiLU(), nn.Linear(d, d, bias=False)) for _ in range(n_exp)])
        if use_dsfcbr:
            self.register_buffer("ema_load", torch.full((n_exp,), 1.0 / n_exp))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        logits = self.router(xf).float()
        if self.use_dsfcbr:
            bias = (1.0 / self.n_exp - self.ema_load).clamp(-0.5, 0.5)
            probs = F.softmax(logits + 2.0 * bias, dim=-1)
        else:
            probs = F.softmax(logits, dim=-1)
        top_w, top_i = torch.topk(probs, k=2, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        if self.use_dsfcbr and self.training:
            counts = torch.bincount(top_i.reshape(-1), minlength=self.n_exp).float()
            self.ema_load.mul_(0.95).add_(0.05 * counts / counts.sum().clamp(min=1.0))
        if self.use_hyper:
            base = self.u_down(F.silu(self.u_up(xf)))
            out = base.clone()
            for slot in range(2):
                idx = top_i[:, slot]
                w = top_w[:, slot : slot + 1].to(xf.dtype)
                a = self.lora_a[idx]  # (N, D, R)
                b = self.lora_b[idx]  # (N, R, D)
                delta = torch.bmm(torch.bmm(xf.unsqueeze(1), a), b).squeeze(1)
                out = out + w * delta
        else:
            out = torch.zeros_like(xf)
            for e in range(self.n_exp):
                m0 = (top_i[:, 0] == e)
                m1 = (top_i[:, 1] == e)
                if m0.any():
                    out[m0] += top_w[m0, 0:1].to(xf.dtype) * self.experts[e](xf[m0])
                if m1.any():
                    out[m1] += top_w[m1, 1:2].to(xf.dtype) * self.experts[e](xf[m1])
        orth_pen = torch.tensor(0.0, device=x.device)
        if self.use_hyper:
            a_flat = self.lora_a.reshape(self.n_exp, -1)
            a_norm = F.normalize(a_flat, dim=-1)
            gram = a_norm @ a_norm.t()
            orth_pen = ((gram - torch.eye(self.n_exp, device=x.device)) ** 2).mean() * 1e-3
        return out.reshape(B, T, D), orth_pen


class BiHyperBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, use_hyper: bool = False, use_dsfcbr: bool = False, use_lcmhc: bool = False):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.use_lcmhc = use_lcmhc
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.moe = BiHyperMoEFFN(d, 8, 32, use_hyper=use_hyper, use_dsfcbr=use_dsfcbr)
        if use_lcmhc:
            self.hc_logits = nn.Parameter(torch.zeros(2, 2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        att_out = self.o(y)
        if self.use_lcmhc:
            # 2-stream doubly-stochastic Sinkhorn mixing approximation
            w = torch.sigmoid(self.hc_logits[0, 0])
            x = w * x + (1.0 - w) * (x + att_out)
        else:
            x = x + att_out
        moe_out, orth = self.moe(self.n2(x))
        return x + moe_out, orth


class BiHyperMoELM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "indep_moe_base"):
        super().__init__()
        use_hyper = "bihyper" in mode
        use_dsfcbr = "dsfcbr" in mode
        use_lcmhc = "lcmhc" in mode
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([BiHyperBlock(d, 4, use_hyper, use_dsfcbr, use_lcmhc) for _ in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(x)
        orth_tot = h.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            h, orth = blk(h)
            orth_tot = orth_tot + orth
        return self.norm(h), orth_tot


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(2029)
    model = BiHyperMoELM(mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    stage_metrics = {}
    total_toks = 0
    t0 = time.time()
    for seq_len, steps in ((256, 100), (512, 60)):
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
                    h, orth = model.forward_hidden(batch[:, :-1])
                    loss = (chunked_ce_loss(model.head, h, batch[:, 1:]) + orth) / ga
                scaler.scale(loss).backward()
                total_toks += bs * seq_len
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        model.eval()
        val_losses = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, min(len(va_dev), 48), 8):
                vb = va_dev[i : i + 8].long()
                vh, _ = model.forward_hidden(vb[:, :-1])
                val_losses.append(float(chunked_ce_loss(model.head, vh, vb[:, 1:]).item()))
        model.train()
        stage_metrics[f"val_L{seq_len}"] = round(sum(val_losses) / max(1, len(val_losses)), 5)
        stage_metrics["dataset"] = ds_name
    stage_metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return stage_metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["indep_moe_base", "bihypermoe_orth", "bihypermoe_dsfcbr_lcmhc"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["indep_moe_base"]["val_L512"] - res["bihypermoe_dsfcbr_lcmhc"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_pretrain_chain_bihypermoe_dsfcbr_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
