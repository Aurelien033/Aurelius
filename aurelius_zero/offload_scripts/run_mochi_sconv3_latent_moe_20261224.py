#!/usr/bin/env python3
"""Marin-Mochi sconv3 (k=4 at k,attn,mlp) + Latent Quantile MoE + BiHyperMoE+LC-mHC (FP16-AMP, L=256->512)."""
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
        g = torch.Generator().manual_seed(101)
        return torch.randint(0, 8192, (2048, seq_len + 1), generator=g), torch.randint(0, 8192, (256, seq_len + 1), generator=g), "synthetic"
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


def causal_sconv4(x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
    return conv(F.pad(x.transpose(1, 2), (3, 0))).transpose(1, 2)


class MochiLatentMoEBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, n_exp: int = 8, use_sconv: bool = False, use_latent_q: bool = False, use_bihyper_lcmhc: bool = False):
        super().__init__()
        self.nh, self.hd = n_heads, d // n_heads
        self.n_exp = n_exp
        self.use_sconv = use_sconv
        self.use_latent_q = use_latent_q
        self.use_bihyper_lcmhc = use_bihyper_lcmhc
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if use_sconv:
            self.sc_k = nn.Conv1d(d, d, 4, groups=d, bias=False)
            self.sc_a = nn.Conv1d(d, d, 4, groups=d, bias=False)
            self.sc_m = nn.Conv1d(d, d, 4, groups=d, bias=False)
        self.router = nn.Linear(d, n_exp, bias=False)
        if use_latent_q:
            self.register_buffer("ema_q", torch.zeros(n_exp))
        if use_bihyper_lcmhc:
            self.u_up = nn.Linear(d, 2 * d, bias=False)
            self.u_down = nn.Linear(2 * d, d, bias=False)
            self.la = nn.Parameter(torch.randn(n_exp, d, 32) * 0.02)
            self.lb = nn.Parameter(torch.zeros(n_exp, 32, d))
            self.hc_w = nn.Parameter(torch.zeros(1))
        else:
            lat = d // 2 if use_latent_q else d
            self.exps = nn.ModuleList([nn.Sequential(nn.Linear(d, lat, bias=False), nn.SiLU(), nn.Linear(lat, d, bias=False)) for _ in range(n_exp)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        if self.use_sconv:
            k = k + causal_sconv4(k, self.sc_k)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        att_out = self.o(y)
        if self.use_sconv:
            att_out = att_out + causal_sconv4(att_out, self.sc_a)
        if self.use_bihyper_lcmhc:
            w = torch.sigmoid(self.hc_w)
            x = w * x + (1.0 - w) * (x + att_out)
        else:
            x = x + att_out
        xm = self.n2(x).reshape(-1, D)
        logits = self.router(xm).float()
        if self.use_latent_q:
            # Top-k quantile balancing on raw logits
            _, top_i = torch.topk(logits - self.ema_q.unsqueeze(0), k=2, dim=-1)
            probs = F.softmax(logits, dim=-1)
            top_w = torch.gather(probs, -1, top_i)
            if self.training:
                cnt = torch.bincount(top_i.reshape(-1), minlength=self.n_exp).float()
                load = cnt / cnt.sum().clamp(min=1.0)
                self.ema_q.add_(0.05 * (load - 1.0 / self.n_exp)).clamp_(-1.0, 1.0)
        else:
            probs = F.softmax(logits, dim=-1)
            top_w, top_i = torch.topk(probs, k=2, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        if self.use_bihyper_lcmhc:
            out = self.u_down(F.silu(self.u_up(xm)))
            for s in range(2):
                idx = top_i[:, s]
                delta = torch.bmm(torch.bmm(xm.unsqueeze(1), self.la[idx]), self.lb[idx]).squeeze(1)
                out = out + top_w[:, s : s + 1].to(xm.dtype) * delta
        else:
            out = torch.zeros_like(xm)
            for e in range(self.n_exp):
                m0, m1 = (top_i[:, 0] == e), (top_i[:, 1] == e)
                if m0.any():
                    out[m0] += top_w[m0, 0:1].to(xm.dtype) * self.exps[e](xm[m0])
                if m1.any():
                    out[m1] += top_w[m1, 1:2].to(xm.dtype) * self.exps[e](xm[m1])
        moe_out = out.reshape(B, T, D)
        if self.use_sconv:
            moe_out = moe_out + causal_sconv4(moe_out, self.sc_m)
        return x + moe_out


class MochiMoELM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "base_moe"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        use_sc = "sconv3" in mode
        use_lq = "latent" in mode
        use_bh = "bihyper" in mode
        self.blocks = nn.ModuleList([MochiLatentMoEBlock(d, 4, 8, use_sc, use_lq, use_bh) for _ in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(3001)
    model = MochiMoELM(mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    metrics, total_toks, t0 = {}, 0, time.time()
    for seq_len, steps in ((256, 100), (512, 60)):
        tr, va, ds_name = load_real_tokens(seq_len=seq_len)
        tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
        bs, ga = 8, 2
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
        vl = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, min(len(va_dev), 48), 8):
                vb = va_dev[i : i + 8].long()
                vl.append(float(chunked_ce_loss(model.head, model.forward_hidden(vb[:, :-1]), vb[:, 1:]).item()))
        model.train()
        metrics[f"val_L{seq_len}"] = round(sum(vl) / max(1, len(vl)), 5)
        metrics["dataset"] = ds_name
    metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["base_moe", "mochi_sconv3_k4", "mochi_latent_quantile_moe", "mochi_sconv3_latent_bihyper_lcmhc"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["base_moe"]["val_L512"] - res["mochi_sconv3_latent_bihyper_lcmhc"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_mochi_sconv3_latent_moe_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
