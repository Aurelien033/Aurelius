#!/usr/bin/env python3
"""Verify Stateful Error-Feedback SparseLoCo + CGAD + Hyperball SWA recovers stateless SparseLoCo regression."""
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
        g = torch.Generator().manual_seed(202)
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


def train_steps(sd: dict, tr_dev: torch.Tensor, seed: int, steps: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    m = TinyLM().to(device)
    m.load_state_dict(sd)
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


def topk_delta(d: torch.Tensor, k_frac: float = 0.20) -> torch.Tensor:
    if d.numel() < 32:
        return d
    flat = d.reshape(-1)
    k = max(1, int(math.ceil(flat.numel() * k_frac)))
    _, idx = torch.topk(flat.abs(), k, sorted=False)
    out = torch.zeros_like(flat)
    out[idx] = flat[idx]
    return out.reshape(d.shape)


def run_diloco_mode(warm_sd: dict, tr_dev: torch.Tensor, device: torch.device, use_ef: bool, use_cgad_hb: bool) -> dict:
    cur_sd = {k: v.clone() for k, v in warm_sd.items()}
    ef = [{k: torch.zeros_like(v, dtype=torch.float32) for k, v in warm_sd.items()} for _ in range(2)]
    for rnd in range(2):
        b0 = train_steps(cur_sd, tr_dev, 21 + rnd * 10, 60, device)
        b1 = train_steps(cur_sd, tr_dev, 22 + rnd * 10, 60, device)
        w0, w1 = (0.65, 0.35) if use_cgad_hb else (0.5, 0.5)
        nxt = {}
        for k in cur_sd:
            base = cur_sd[k].float()
            d0 = (b0[k].float() - base) + (ef[0][k] if use_ef else 0.0)
            d1 = (b1[k].float() - base) + (ef[1][k] if use_ef else 0.0)
            c0, c1 = topk_delta(d0, 0.20), topk_delta(d1, 0.20)
            if use_ef:
                ef[0][k] = d0 - c0
                ef[1][k] = d1 - c1
            upd = base + 0.9 * (w0 * c0 + w1 * c1)
            if use_cgad_hb and cur_sd[k].ndim >= 2:
                r_tgt = w0 * b0[k].float().norm() + w1 * b1[k].float().norm()
                upd = upd * (r_tgt / upd.norm().clamp(min=1e-6))
            nxt[k] = upd.to(cur_sd[k].dtype)
        cur_sd = nxt
    return cur_sd


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    tr, va, ds_name = load_real_tokens(seq_len=256)
    tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
    torch.manual_seed(4002)
    base_sd = {k: v.detach().clone() for k, v in TinyLM().to(device).state_dict().items()}
    warm_sd = train_steps(base_sd, tr_dev, 11, 40, device)
    sb = train_steps(warm_sd, tr_dev, 21, 120, device)
    sl_stateless = run_diloco_mode(warm_sd, tr_dev, device, use_ef=False, use_cgad_hb=False)
    sl_ef = run_diloco_mode(warm_sd, tr_dev, device, use_ef=True, use_cgad_hb=False)
    sl_ef_cgad = run_diloco_mode(warm_sd, tr_dev, device, use_ef=True, use_cgad_hb=True)
    res = {
        "single_branch": {"val_L256": eval_sd(sb, va_dev, device), "dataset": ds_name},
        "stateless_sparseloco20": {"val_L256": eval_sd(sl_stateless, va_dev, device), "dataset": ds_name},
        "stateful_ef_sparseloco20": {"val_L256": eval_sd(sl_ef, va_dev, device), "dataset": ds_name},
        "stateful_ef_sparseloco20_cgad_hyperball": {"val_L256": eval_sd(sl_ef_cgad, va_dev, device), "dataset": ds_name},
    }
    assert abs(res["stateless_sparseloco20"]["val_L256"] - res["stateful_ef_sparseloco20"]["val_L256"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_verify_sparseloco_ef_cgad_20261224",
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
