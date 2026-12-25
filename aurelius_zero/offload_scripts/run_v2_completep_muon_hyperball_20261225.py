#!/usr/bin/env python3
"""CompleteP + Muon PolarExpress + Hyperball lm_head width-transfer verification (d=128 -> d=256)."""
from __future__ import annotations

import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True

SMOKE = os.environ.get("AURELIUS_SMOKE") == "1"
OUT_PATH = Path(os.environ.get("AURELIUS_OUT_JSON", "/kaggle/working/results.json"))


def load_real_tokens(seq_len: int, vocab: int, max_toks: int = 2_500_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(506)
        n_tr, n_va = (64, 16) if SMOKE else (2048, 256)
        return (
            torch.randint(0, vocab, (n_tr, seq_len + 1), generator=g),
            torch.randint(0, vocab, (n_va, seq_len + 1), generator=g),
            "synthetic",
        )
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64) % vocab
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64) % vocab
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    for i in range(0, t_flat.numel(), chunk):
        total_loss = total_loss + F.cross_entropy(head(h_flat[i : i + chunk]).float(), t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, t_flat.numel())


def polar_express_orth(g: torch.Tensor, steps: int = 4) -> torch.Tensor:
    trans = g.shape[-2] > g.shape[-1]
    x = g.float().transpose(-1, -2) if trans else g.float()
    x = x / (x.norm() * 1.01 + 1e-7)
    coeffs = [
        (8.2872, -23.5958, 17.3003),
        (4.1070, -2.9478, 0.5448),
        (3.9486, -2.9089, 0.5518),
        (3.3184, -2.4884, 0.5100),
    ]
    for a, b, c in coeffs[:steps]:
        A = x @ x.transpose(-1, -2)
        x = a * x + (b * A + c * (A @ A)) @ x
    return x.transpose(-1, -2) if trans else x


class ScaledBlock(nn.Module):
    def __init__(self, d: int, depth_scale: float):
        super().__init__()
        self.nh, self.hd = 4, d // 4
        self.depth_scale = depth_scale
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w1, self.w2, self.w3 = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.reshape(B, T, self.nh, self.hd), (self.hd,))
        k = F.rms_norm(k.reshape(B, T, self.nh, self.hd), (self.hd,))
        v = v.reshape(B, T, self.nh, self.hd)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.depth_scale * self.o(y)
        xm = self.n2(x)
        return x + self.depth_scale * self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class CompletePLM(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, completep: bool):
        super().__init__()
        ds = (1.0 / math.sqrt(n_layers)) if completep else 1.0
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([ScaledBlock(d, ds) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.hb_r = float(self.head.weight.float().norm().item())

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def run_width(mode: str, d: int, device: torch.device) -> float:
    use_cuda = device.type == "cuda"
    vocab = 512 if SMOKE else 32768
    seq_len = 32 if SMOKE else 256
    steps = 3 if SMOKE else 90
    bs, ga = (2, 1) if SMOKE else (8, 2)
    n_layers = 4
    completep = "completep" in mode
    use_muon = "muon" in mode
    use_hb = "hyperball" in mode

    torch.manual_seed(5601)
    model = CompletePLM(vocab, d, n_layers, completep=completep).to(device)
    muon_params, adam_params = [], []
    for n, p in model.named_parameters():
        if use_muon and p.ndim >= 2 and "emb" not in n and "head" not in n:
            muon_params.append(p)
        else:
            adam_params.append(p)
    opt_a = torch.optim.AdamW(adam_params, lr=6e-4, weight_decay=0.05, fused=use_cuda)
    muon_mom = [torch.zeros_like(p, dtype=torch.float32) for p in muon_params]
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    tr, va, _ = load_real_tokens(seq_len=seq_len, vocab=vocab)
    tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)

    for _ in range(steps):
        opt_a.zero_grad(set_to_none=True)
        for p in muon_params:
            p.grad = None
        for _ in range(ga):
            b = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                loss = chunked_ce_loss(model.head, model.forward_hidden(b[:, :-1]), b[:, 1:]) / ga
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
        scaler.unscale_(opt_a)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt_a)
        scaler.update()
        if use_muon:
            with torch.no_grad():
                for p, m in zip(muon_params, muon_mom):
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    m.mul_(0.85).add_(g)
                    u = polar_express_orth(g + 0.85 * m, steps=4)
                    # CompleteP width scaling: sqrt(d_out / d_in)
                    w_scale = math.sqrt(p.shape[0] / p.shape[1]) if completep else 1.0
                    # Cautious weight decay mask
                    mask = (u * g > 0).float()
                    u = u * mask
                    p.data.copy_((p.data.float() * (1.0 - 0.015 * 0.005) - (0.015 * w_scale) * u).to(p.dtype))
        if use_hb:
            with torch.no_grad():
                w = model.head.weight.float()
                model.head.weight.copy_((w * (model.hb_r / w.norm().clamp_min(1e-6))).to(model.head.weight.dtype))

    model.eval()
    vl = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        for i in range(0, min(len(va_dev), 48), bs):
            vb = va_dev[i : i + bs].long()
            v = float(chunked_ce_loss(model.head, model.forward_hidden(vb[:, :-1]), vb[:, 1:]).item())
            assert math.isfinite(v)
            vl.append(v)
    return round(sum(vl) / max(1, len(vl)), 5)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    d1, d2 = (32, 64) if SMOKE else (128, 256)
    arms = ["std_adamw", "muon_polar_cautious", "completep_muon_cautious", "completep_muon_hyperball_head"]
    res = {}
    for a in arms:
        v1 = run_width(a, d1, device)
        v2 = run_width(a, d2, device)
        res[a] = {f"val_d{d1}": v1, f"val_d{d2}": v2, "width_gain": round(v1 - v2, 5)}
    assert abs(res["std_adamw"][f"val_d{d2}"] - res["completep_muon_hyperball_head"][f"val_d{d2}"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_v2_completep_muon_hyperball_20261225",
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
