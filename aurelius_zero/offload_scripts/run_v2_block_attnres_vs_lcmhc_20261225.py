#!/usr/bin/env python3
"""Compare Block AttnRes (Kimi) vs LC-mHC (2.5x RMS guard) vs Unconstrained xHC vs Standard Residual on 8L looped proxy."""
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


def load_real_tokens(seq_len: int, vocab: int, max_toks: int = 2_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(504)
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
    va_np = np.array(varr[: min(len(varr), 131072)], dtype=np.int64) % vocab
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    for i in range(0, t_flat.numel(), chunk):
        total_loss = total_loss + F.cross_entropy(head(h_flat[i : i + chunk]).float(), t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, t_flat.numel())


class CoreBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.nh, self.hd = 4, d // 4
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
        a_out = self.o(y)
        xm = self.n2(x + a_out)
        return a_out + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class ResidualDepthLM(nn.Module):
    def __init__(self, vocab: int, d: int, mode: str, n_blocks: int = 8):
        super().__init__()
        self.mode = mode
        self.n_blocks = n_blocks
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([CoreBlock(d) for _ in range(n_blocks)])
        if mode in ("unconstrained_xhc", "lc_mhc_25x"):
            init = torch.full((4, 4), -4.0)
            init.fill_diagonal_(4.0)
            self.log_h = nn.ParameterList([nn.Parameter(init.clone()) for _ in range(n_blocks)])
        elif mode == "block_attnres":
            self.res_q = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(n_blocks)])
            self.res_k_norm = nn.RMSNorm(d)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def _sinkhorn(self, log_h: torch.Tensor) -> torch.Tensor:
        M = log_h.float()
        for _ in range(3):
            M = M - torch.logsumexp(M, dim=-1, keepdim=True)
            M = M - torch.logsumexp(M, dim=-2, keepdim=True)
        return torch.exp(M)

    def forward_hidden(self, x: torch.Tensor, n_passes: int = 2) -> tuple[torch.Tensor, float]:
        h0 = self.emb(x)
        B, T, D = h0.shape
        rms_0 = h0.float().pow(2).mean().sqrt().clamp_min(1e-6)
        if self.mode in ("unconstrained_xhc", "lc_mhc_25x"):
            hs = torch.zeros(B, T, 4, D, device=h0.device, dtype=h0.dtype)
            hs[:, :, 0, :] = h0
            for p_idx in range(n_passes):
                l_range = range(self.n_blocks) if p_idx == 0 else range(2, 6)
                for i in l_range:
                    u = self.blocks[i](hs[:, :, 0, :])
                    if self.mode == "lc_mhc_25x":
                        T_mat = self._sinkhorn(self.log_h[i]).to(hs.dtype)
                        hs = torch.einsum("ij,btjd->btid", T_mat, hs)
                        hs[:, :, 0, :] = hs[:, :, 0, :] + u
                        rms_cur = hs.float().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
                        cap = (2.5 * rms_0 / rms_cur).clamp(max=1.0).to(hs.dtype)
                        hs = hs * cap
                    else:
                        M = torch.tanh(self.log_h[i]).to(hs.dtype) * 1.5
                        hs = torch.einsum("ij,btjd->btid", M, hs)
                        hs[:, :, 0, :] = hs[:, :, 0, :] + u
            out = hs[:, :, 0, :]
            cm_ratio = float((out.float().pow(2).mean().sqrt() / rms_0).item())
            return self.norm(out), cm_ratio

        if self.mode == "block_attnres":
            h = h0
            summaries = [h0]
            for p_idx in range(n_passes):
                l_range = range(self.n_blocks) if p_idx == 0 else range(2, 6)
                for i in l_range:
                    # Attend over up to last 4 block summaries (block-level AttnRes)
                    hist = torch.stack(summaries[-4:], dim=2)  # (B, T, K, D)
                    k_mat = self.res_k_norm(hist).float()
                    logits = torch.einsum("d,btkd->btk", self.res_q[i].float(), k_mat) / math.sqrt(D)
                    w = F.softmax(logits, dim=-1).to(h.dtype)
                    h_in = torch.einsum("btk,btkd->btd", w, hist)
                    h = h_in + self.blocks[i](h_in)
                    summaries.append(h)
            cm_ratio = float((h.float().pow(2).mean().sqrt() / rms_0).item())
            return self.norm(h), cm_ratio

        h = h0
        for p_idx in range(n_passes):
            l_range = range(self.n_blocks) if p_idx == 0 else range(2, 6)
            for i in l_range:
                h = h + self.blocks[i](h)
        cm_ratio = float((h.float().pow(2).mean().sqrt() / rms_0).item())
        return self.norm(h), cm_ratio


def train_arm(mode: str, device: torch.device) -> dict:
    use_cuda = device.type == "cuda"
    vocab = 512 if SMOKE else 32768
    d = 64 if SMOKE else 192
    seq_len = 32 if SMOKE else 256
    steps = 3 if SMOKE else 120
    bs, ga = (2, 1) if SMOKE else (8, 2)

    torch.manual_seed(5401)
    model = ResidualDepthLM(vocab, d, mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=use_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    tr, va, ds_name = load_real_tokens(seq_len=seq_len, vocab=vocab)
    tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(ga):
            b = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                h, _ = model.forward_hidden(b[:, :-1], n_passes=2)
                loss = chunked_ce_loss(model.head, h, b[:, 1:]) / ga
            assert torch.isfinite(loss), f"Non-finite loss in {mode}"
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    model.eval()
    metrics = {"dataset": ds_name, "elapsed_s": round(time.time() - t0, 1)}
    passes_eval = (1, 2, 4) if SMOKE else (1, 2, 3, 4, 6)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        for p in passes_eval:
            vl, cm = [], []
            for i in range(0, min(len(va_dev), 32), bs):
                vb = va_dev[i : i + bs].long()
                hp, cr = model.forward_hidden(vb[:, :-1], n_passes=p)
                vl.append(float(chunked_ce_loss(model.head, hp, vb[:, 1:]).item()))
                cm.append(cr)
            metrics[f"val_p{p}"] = round(sum(vl) / max(1, len(vl)), 5)
            if p == 2:
                metrics["cm_ratio_p2"] = round(sum(cm) / max(1, len(cm)), 3)
            if p == passes_eval[-1]:
                metrics[f"cm_ratio_p{p}"] = round(sum(cm) / max(1, len(cm)), 3)
    return metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["std_residual", "unconstrained_xhc", "lc_mhc_25x", "block_attnres"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["std_residual"]["val_p2"] - res["block_attnres"]["val_p2"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_v2_block_attnres_vs_lcmhc_20261225",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
