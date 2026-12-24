#!/usr/bin/env python3
"""Winner Stack: Phantom-Neumann K=2 + XSA + Mochi qk_mult=1.66 + V0 Residual (Pass 1..6 extrap, L=256->512)."""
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
        g = torch.Generator().manual_seed(105)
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


class PhantomBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, use_xsa: bool = False, qk_mult: float = 1.0, use_v0: bool = False):
        super().__init__()
        self.nh, self.hd, self.use_xsa, self.qk_mult, self.use_v0 = n_heads, d // n_heads, use_xsa, qk_mult, use_v0
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if use_v0:
            self.v0_g = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.w1, self.w2, self.w3 = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2) * self.qk_mult
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_v0:
            g = torch.sigmoid(self.v0_g)
            v = (1.0 - g) * v + g * v0
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.use_xsa:
            vn = F.normalize(v.float(), dim=-1)
            y = (y.float() - (y.float() * vn).sum(dim=-1, keepdim=True) * vn).to(y.dtype)
        x = x + self.o(y.transpose(1, 2).reshape(B, T, D))
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm)), v0_out


class PhantomMochiLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "full_k2"):
        super().__init__()
        self.mode = mode
        self.emb = nn.Embedding(vocab, d)
        self.prelude = PhantomBlock(d, 4, "xsa" in mode, 1.66 if "qk166" in mode else 1.0, "v0" in mode)
        self.core = nn.ModuleList([PhantomBlock(d, 4, "xsa" in mode, 1.66 if "qk166" in mode else 1.0, "v0" in mode) for _ in range(2)])
        self.coda = PhantomBlock(d, 4, "xsa" in mode, 1.66 if "qk166" in mode else 1.0, "v0" in mode)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor, eval_passes: int = 2) -> torch.Tensor:
        h, v0 = self.prelude(self.emb(x), None)
        if self.training and "phantom" in self.mode:
            with torch.no_grad():
                for blk in self.core:
                    h, _ = blk(h, v0)
            for blk in self.core:
                h, _ = blk(h, v0)
        else:
            for _ in range(eval_passes):
                for blk in self.core:
                    h, _ = blk(h, v0)
        h, _ = self.coda(h, v0)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(3005)
    model = PhantomMochiLM(mode=mode).to(device)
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
        for kp in (1, 2, 4, 6) if seq_len == 512 else (2,):
            vl = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                for i in range(0, min(len(va_dev), 48), 8):
                    vb = va_dev[i : i + 8].long()
                    vl.append(float(chunked_ce_loss(model.head, model.forward_hidden(vb[:, :-1], eval_passes=kp), vb[:, 1:]).item()))
            key = f"val_L{seq_len}" if kp == 2 else f"val_L{seq_len}_p{kp}"
            metrics[key] = round(sum(vl) / max(1, len(vl)), 5)
        model.train()
        metrics["dataset"] = ds_name
    metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["full_k2", "phantom_k2", "phantom_k2_xsa_qk166", "phantom_k2_xsa_qk166_v0"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["full_k2"]["val_L512"] - res["phantom_k2_xsa_qk166_v0"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_winner_phantom_k2_xsa_mochi_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
