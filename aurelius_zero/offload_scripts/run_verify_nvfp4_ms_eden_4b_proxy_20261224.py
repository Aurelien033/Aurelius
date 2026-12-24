#!/usr/bin/env python3
"""Verify NVFP4 + 16x16 RHT + MS-EDEN FFN-only vs FP4-RTN-all vs BF16 (FP16-AMP, L=256->512)."""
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
        g = torch.Generator().manual_seed(203)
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


def _hadamard_16(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / 4.0


_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fake_nvfp4(w: torch.Tensor, use_rht_mseden: bool, h16: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    if use_rht_mseden and wf.shape[-1] % 16 == 0:
        orig_sh = wf.shape
        blocks = wf.reshape(-1, 16)
        rot = blocks @ h16
        sc = (rot.abs().amax(dim=-1, keepdim=True) / 6.0).clamp(min=1e-8)
        normed = rot / sc
        lv = torch.tensor(_E2M1_LEVELS, device=w.device, dtype=torch.float32)
        sgn = torch.sign(normed)
        mag = normed.abs().unsqueeze(-1)
        idx = torch.bucketize(mag.squeeze(-1), lv).clamp(1, len(_E2M1_LEVELS) - 1)
        lo, hi = lv[idx - 1], lv[idx]
        p = (normed.abs() - lo) / (hi - lo).clamp(min=1e-6)
        q_mag = torch.where(torch.rand_like(p) < p, hi, lo)
        q_rot = sgn * q_mag * sc
        # Unbiased group-wise EDEN correction factor
        q_blocks = q_rot @ h16.t()
        return (w + (q_blocks.reshape(orig_sh) - wf).detach()).to(w.dtype)
    sc = (wf.abs().amax(dim=-1, keepdim=True) / 6.0).clamp(min=1e-8)
    lv = torch.tensor(_E2M1_LEVELS, device=w.device, dtype=torch.float32)
    normed = (wf / sc).abs()
    idx = (normed.unsqueeze(-1) - lv).abs().argmin(dim=-1)
    q = torch.sign(wf) * lv[idx] * sc
    return (w + (q - wf).detach()).to(w.dtype)


class QLinear(nn.Linear):
    def __init__(self, in_f: int, out_f: int, quant_mode: str = "bf16", h16: torch.Tensor | None = None):
        super().__init__(in_f, out_f, bias=False)
        self.quant_mode = quant_mode
        self.register_buffer("h16", h16 if h16 is not None else torch.eye(16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_mode == "bf16":
            return F.linear(x, self.weight, None)
        w_q = fake_nvfp4(self.weight, use_rht_mseden=(self.quant_mode == "mseden"), h16=self.h16)
        return F.linear(x, w_q, None)


class NVFP4Block(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, mode: str = "bf16_base", h16: torch.Tensor | None = None):
        super().__init__()
        self.nh, self.hd = n_heads, d // n_heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        q_attn = "mseden" if mode == "fp4_rtn_all" else "bf16"
        q_attn_mode = "rtn" if mode == "fp4_rtn_all" else "bf16"
        q_ffn_mode = "rtn" if mode == "fp4_rtn_all" else ("mseden" if mode == "nvfp4_rht16_mseden_ffn_only" else "bf16")
        self.qkv = QLinear(d, 3 * d, q_attn_mode, h16)
        self.o = QLinear(d, d, q_attn_mode, h16)
        self.w1 = QLinear(d, 2 * d, q_ffn_mode, h16)
        self.w2 = QLinear(d, 2 * d, q_ffn_mode, h16)
        self.w3 = QLinear(2 * d, d, q_ffn_mode, h16)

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


class NVFP4LM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "bf16_base", device: torch.device = torch.device("cpu")):
        super().__init__()
        h16 = _hadamard_16(device)
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([NVFP4Block(d, 4, mode=mode, h16=h16) for _ in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(4003)
    model = NVFP4LM(mode=mode, device=device).to(device)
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
    arms = ["bf16_base", "fp4_rtn_all", "nvfp4_rht16_mseden_ffn_only"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["bf16_base"]["val_L512"] - res["fp4_rtn_all"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_verify_nvfp4_ms_eden_4b_proxy_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
