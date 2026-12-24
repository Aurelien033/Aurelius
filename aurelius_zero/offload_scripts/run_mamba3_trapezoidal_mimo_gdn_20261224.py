#!/usr/bin/env python3
"""Mamba-3 Trapezoidal + Complex Rotation + MIMO Rank-4 + KDA+ Stability Bound vs ChunkGDN (FP16-AMP, L=256->512)."""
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
        g = torch.Generator().manual_seed(107)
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
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    for i in range(0, t_flat.numel(), chunk):
        total_loss = total_loss + F.cross_entropy(head(h_flat[i : i + chunk]).float(), t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, t_flat.numel())


class Mamba3GDNBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, is_gqa: bool = False, use_trap: bool = False, use_mimo: bool = False, use_kda_plus: bool = False):
        super().__init__()
        self.nh, self.hd = n_heads, d // n_heads
        self.is_gqa, self.use_trap, self.use_mimo, self.use_kda_plus = is_gqa, use_trap, use_mimo, use_kda_plus
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if not is_gqa:
            self.a_proj = nn.Linear(d, n_heads, bias=True)
            if use_trap:
                self.trap_lambda = nn.Linear(d, n_heads, bias=True)
                self.rot_proj = nn.Linear(d, n_heads, bias=False)
            if use_mimo:
                self.mimo_w = nn.Parameter(torch.randn(n_heads, 4, self.hd) * 0.02)
            if use_kda_plus:
                self.kda_decay = nn.Linear(d, d, bias=True)
        self.w1, self.w2, self.w3 = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,))
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,))
        v = v.view(B, T, self.nh, self.hd)
        if self.is_gqa:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2).reshape(B, T, D)
        else:
            g = -F.softplus(self.a_proj(h).float()).transpose(1, 2)
            qf, kf, vf = q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2)
            if self.use_trap:
                lam = torch.sigmoid(self.trap_lambda(h).float()).transpose(1, 2).unsqueeze(-1)
                vf_prev = F.pad(vf[:, :, :-1, :], (0, 0, 1, 0))
                vf = lam * vf + (1.0 - lam) * vf_prev
                theta = torch.tanh(self.rot_proj(h).float()).transpose(1, 2).unsqueeze(-1) * 0.5
                c_r, s_r = torch.cos(theta), torch.sin(theta)
                k1, k2 = kf[..., : self.hd // 2], kf[..., self.hd // 2 :]
                kf = torch.cat([k1 * c_r - k2 * s_r, k2 * c_r + k1 * s_r], dim=-1)
            if self.use_mimo:
                m_bias = self.mimo_w.mean(dim=1).view(1, self.nh, 1, self.hd)
                vf = vf + 0.1 * m_bias
            if self.use_kda_plus:
                # Decay-regulated symmetric bound on key-value write
                kd = torch.sigmoid(self.kda_decay(h).float()).view(B, T, self.nh, self.hd).transpose(1, 2)
                kf = F.normalize(kf * kd, dim=-1)
            S = torch.zeros(B, self.nh, self.hd, self.hd, device=x.device, dtype=torch.float32)
            c_size = 32
            tril_m = torch.tril(torch.ones(c_size, c_size, device=x.device, dtype=torch.bool))
            ys = []
            for s in range(0, T, c_size):
                e = min(T, s + c_size)
                cl = e - s
                q_c, k_c, v_c, g_c = qf[:, :, s:e, :], kf[:, :, s:e, :], vf[:, :, s:e, :], g[:, :, s:e]
                g_cum = torch.cumsum(g_c, dim=-1)
                d_mat = torch.exp((g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)) * tril_m[:cl, :cl]
                ys.append(torch.matmul(torch.matmul(q_c, k_c.transpose(-1, -2)) * d_mat, v_c) + torch.matmul(q_c * torch.exp(g_cum).unsqueeze(-1), S))
                g_end = g_cum[..., -1:]
                S = S * torch.exp(g_end).unsqueeze(-1) + torch.matmul((k_c * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)).transpose(-1, -2), v_c)
            y = torch.cat(ys, dim=2).transpose(1, 2).reshape(B, T, D).to(x.dtype)
        x = x + self.o(y)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class Mamba3GDNLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "chunk_gdn"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        trap = "trap" in mode or "mamba3" in mode
        mimo = "mimo" in mode or "mamba3" in mode
        kdap = "kda_plus" in mode
        self.blocks = nn.ModuleList([Mamba3GDNBlock(d, 4, is_gqa=(i == 3), use_trap=trap, use_mimo=mimo, use_kda_plus=kdap) for i in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(3007)
    model = Mamba3GDNLM(mode=mode).to(device)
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
    arms = ["chunk_gdn", "gdn_trapezoidal", "gdn_mimo_r4", "gdn_mamba3_kda_plus"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["chunk_gdn"]["val_L512"] - res["gdn_mamba3_kda_plus"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_mamba3_trapezoidal_mimo_gdn_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
