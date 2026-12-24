#!/usr/bin/env python3
"""Marin-Mochi Hyperball SWA + DiLoCo H=400 (SNR-optimal outer LR) + SparseLoCo Top-20% Delta (FP16-AMP)."""
from __future__ import annotations

import copy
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
        g = torch.Generator().manual_seed(106)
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


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 2 * d, batch_first=True, norm_first=True) for _ in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        T = x.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        for blk in self.blocks:
            h = blk(h, src_mask=mask, is_causal=True)
        return self.norm(h)


def train_branch(base_sd: dict, tr_dev: torch.Tensor, seed: int, steps: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    m = TinyLM().to(device)
    m.load_state_dict(base_sd)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    bs, ga = 8, 2
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(ga):
            b = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = chunked_ce_loss(m.head, m.forward_hidden(b[:, :-1]), b[:, 1:]) / ga
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def eval_sd(sd: dict, va_dev: torch.Tensor, device: torch.device) -> float:
    m = TinyLM().to(device)
    m.load_state_dict(sd)
    m.eval()
    vl = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, min(len(va_dev), 48), 8):
            vb = va_dev[i : i + 8].long()
            vl.append(float(chunked_ce_loss(m.head, m.forward_hidden(vb[:, :-1]), vb[:, 1:]).item()))
    return round(sum(vl) / max(1, len(vl)), 5)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    tr, va, ds_name = load_real_tokens(seq_len=256)
    tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
    torch.manual_seed(3006)
    base_m = TinyLM().to(device)
    base_sd = {k: v.detach().clone() for k, v in base_m.state_dict().items()}
    # Warmup 40 steps, then 2 branches x 160 steps (total H=160/400 proxy)
    warm_sd = train_branch(base_sd, tr_dev, 11, 40, device)
    b1 = train_branch(warm_sd, tr_dev, 21, 160, device)
    b2 = train_branch(warm_sd, tr_dev, 22, 160, device)
    lin_sd = {k: 0.5 * (b1[k].float() + b2[k].float()).to(b1[k].dtype) for k in warm_sd}
    hb_sd = {}
    for k in warm_sd:
        w1, w2 = b1[k].float(), b2[k].float()
        if w1.ndim >= 2:
            r_mean = 0.5 * (w1.norm() + w2.norm())
            wm = 0.5 * (w1 + w2)
            hb_sd[k] = (wm * (r_mean / wm.norm().clamp(min=1e-6))).to(b1[k].dtype)
        else:
            hb_sd[k] = (0.5 * (w1 + w2)).to(b1[k].dtype)
    # SNR-optimal + SparseLoCo top-20% delta merge
    d1 = torch.cat([(b1[k].float() - warm_sd[k].float()).reshape(-1) for k in warm_sd if b1[k].ndim >= 2])
    d2 = torch.cat([(b2[k].float() - warm_sd[k].float()).reshape(-1) for k in warm_sd if b2[k].ndim >= 2])
    cos = float(F.cosine_similarity(d1, d2, dim=0).item())
    eta_snr = max(0.05, min(1.0, (2.0 * cos) / (1.0 + cos)))
    sp_sd = {}
    for k in warm_sd:
        w0 = warm_sd[k].float()
        dm = 0.5 * ((b1[k].float() - w0) + (b2[k].float() - w0))
        if dm.numel() >= 64:
            k_top = max(1, int(0.20 * dm.numel()))
            thresh = torch.topk(dm.abs().reshape(-1), k_top).values[-1]
            dm = torch.where(dm.abs() >= thresh, dm, torch.zeros_like(dm))
        sp_sd[k] = (w0 + eta_snr * dm).to(b1[k].dtype)
    res = {
        "single_branch": {"val_L256": eval_sd(b1, va_dev, device), "dataset": ds_name},
        "linear_swa": {"val_L256": eval_sd(lin_sd, va_dev, device), "dataset": ds_name},
        "mochi_hyperball_swa": {"val_L256": eval_sd(hb_sd, va_dev, device), "dataset": ds_name},
        "diloco_h400_snr_sparseloco20": {"val_L256": eval_sd(sp_sd, va_dev, device), "cos": round(cos, 4), "eta_snr": round(eta_snr, 4), "dataset": ds_name},
    }
    assert abs(res["single_branch"]["val_L256"] - res["diloco_h400_snr_sparseloco20"]["val_L256"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_winner_diloco_h400_hyperball_swa_20261224",
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
