#!/usr/bin/env python3
"""Clean 3-seed OFAT verification on strictly disjoint validation data with per-arm isolation."""
from __future__ import annotations

import glob
import json
import math
import os
import statistics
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


def load_disjoint_tokens(seq_len: int, vocab: int, max_tr_toks: int = 12_000_000, max_va_toks: int = 2_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        if not SMOKE:
            raise FileNotFoundError("No /kaggle/input/**/train_*.bin shards found; synthetic fallback disabled in production")
        g = torch.Generator().manual_seed(601)
        return (
            torch.randint(0, vocab, (64, seq_len + 1), generator=g),
            torch.randint(0, vocab, (16, seq_len + 1), generator=g),
            "synthetic_smoke",
        )
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    stride = seq_len + 1
    if vcands:
        varr = np.memmap(vcands[0], dtype=np.uint16, mode="r")
        tr_end = min(len(arr), max_tr_toks)
        va_end = min(len(varr), max_va_toks)
        tr_np = np.array(arr[:tr_end], dtype=np.int64) % vocab
        va_np = np.array(varr[:va_end], dtype=np.int64) % vocab
        split_mode = f"{Path(cands[0]).name}__vs__{Path(vcands[0]).name}"
    else:
        # Strict zero-overlap split: tail reserved exclusively for validation
        n_va = min(max_va_toks, max(262_144, len(arr) // 10))
        tr_end = len(arr) - n_va
        assert tr_end > n_va, f"Shard too small for disjoint split: {len(arr)}"
        tr_start = max(0, tr_end - max_tr_toks)
        assert tr_end <= len(arr) - n_va, "Train/val byte spans overlap!"
        tr_np = np.array(arr[tr_start:tr_end], dtype=np.int64) % vocab
        va_np = np.array(arr[len(arr) - n_va :], dtype=np.int64) % vocab
        split_mode = f"{Path(cands[0]).name}[{tr_start}:{tr_end}]__disjoint_tail[{len(arr)-n_va}:{len(arr)}]"
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, split_mode


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    for i in range(0, t_flat.numel(), chunk):
        total_loss = total_loss + F.cross_entropy(head(h_flat[i : i + chunk]).float(), t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, t_flat.numel())


class CleanOFATBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, is_gqa: bool, mode: str):
        super().__init__()
        self.nh, self.hd = n_heads, d // n_heads
        self.is_gqa = is_gqa
        self.mode = mode
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if not is_gqa:
            self.a_proj = nn.Linear(d, n_heads, bias=True)
            if mode == "spinor_kdaplus_only":
                self.trap_lam = nn.Linear(d, n_heads, bias=True)
                self.rot_proj = nn.Linear(d, n_heads, bias=False)
                self.kda_decay = nn.Linear(d, d, bias=True)
            elif mode == "static_engram_only":
                self.engram = nn.Embedding(4096, d)
                self.engram_gate = nn.Parameter(torch.tensor(0.1))
        self.w1 = nn.Linear(d, 2 * d, bias=False)
        self.w2 = nn.Linear(d, 2 * d, bias=False)
        self.w3 = nn.Linear(2 * d, d, bias=False)
        if mode == "orthoh16_only":
            with torch.no_grad():
                nn.init.orthogonal_(self.o.weight)
                nn.init.orthogonal_(self.w3.weight)

    def forward(self, x: torch.Tensor, tok_ids: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.reshape(B, T, self.nh, self.hd), (self.hd,))
        k = F.rms_norm(k.reshape(B, T, self.nh, self.hd), (self.hd,))
        v = v.reshape(B, T, self.nh, self.hd)
        if self.is_gqa:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2).reshape(B, T, D)
        else:
            g = -F.softplus(self.a_proj(h).float()).transpose(1, 2)
            qf, kf, vf = q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2)
            if self.mode == "spinor_kdaplus_only":
                lam = torch.sigmoid(self.trap_lam(h).float()).transpose(1, 2).unsqueeze(-1)
                vf = lam * vf + (1.0 - lam) * F.pad(vf[:, :, :-1, :], (0, 0, 1, 0))
                theta = torch.tanh(self.rot_proj(h).float()).transpose(1, 2).unsqueeze(-1) * 0.5
                c_r, s_r = torch.cos(theta), torch.sin(theta)
                k1, k2 = kf[..., : self.hd // 2], kf[..., self.hd // 2 :]
                kf = torch.cat([k1 * c_r - k2 * s_r, k2 * c_r + k1 * s_r], dim=-1)
                kd = torch.sigmoid(self.kda_decay(h).float()).reshape(B, T, self.nh, self.hd).transpose(1, 2)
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
        if not self.is_gqa and self.mode == "static_engram_only":
            prev = F.pad(tok_ids[:, :-1], (1, 0), value=0)
            x = x + self.engram_gate * self.engram((tok_ids * 131 + prev) % 4096)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class CleanOFATLM(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, mode: str):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([CleanOFATBlock(d, 4, is_gqa=(i == n_layers - 1), mode=mode) for i in range(n_layers)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h, x)
        return self.norm(h)


def run_seed(mode: str, seed: int, tr_dev: torch.Tensor, va_dev: torch.Tensor, device: torch.device) -> dict:
    use_cuda = device.type == "cuda"
    vocab = 512 if SMOKE else 32768
    d = 64 if SMOKE else 256
    n_layers = 4 if SMOKE else 6
    steps = 2 if SMOKE else 600
    bs, ga = (2, 1) if SMOKE else (8, 2)

    torch.manual_seed(seed)
    model = CleanOFATLM(vocab, d, n_layers, mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=use_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    t0 = time.time()
    toks = 0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(ga):
            b = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                loss = chunked_ce_loss(model.head, model.forward_hidden(b[:, :-1]), b[:, 1:]) / ga
            assert torch.isfinite(loss), f"Non-finite loss in {mode} seed={seed}"
            scaler.scale(loss).backward()
            toks += bs * (b.shape[1] - 1)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    model.eval()
    vl = []
    n_eval = min(len(va_dev), 16 if SMOKE else 512)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        for i in range(0, n_eval, bs):
            vb = va_dev[i : i + bs].long()
            v = float(chunked_ce_loss(model.head, model.forward_hidden(vb[:, :-1]), vb[:, 1:]).item())
            assert math.isfinite(v)
            vl.append(v)
    return {
        "val_loss": sum(vl) / max(1, len(vl)),
        "tokens": toks,
        "tok_per_s": round(toks / max(1e-6, time.time() - t0), 1),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    vocab = 512 if SMOKE else 32768
    seq_len = 32 if SMOKE else 512
    seeds = [101, 202] if SMOKE else [101, 202, 303]
    tr, va, split_mode = load_disjoint_tokens(seq_len=seq_len, vocab=vocab)
    tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)

    arms = ["base_gdn", "spinor_kdaplus_only", "orthoh16_only", "static_engram_only"]
    out = {
        "job_id": "kaggle_v3_clean_ofat_spinor_ortho_engram_20261225",
        "status": "ok",
        "split_mode": split_mode,
        "val_seqs": int(min(len(va_dev), 16 if SMOKE else 512)),
        "seeds": seeds,
        "arms": {},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        try:
            seed_res = [run_seed(arm, sd, tr_dev, va_dev, device) for sd in seeds]
            vals = [r["val_loss"] for r in seed_res]
            mean_v = statistics.mean(vals)
            se_v = (statistics.stdev(vals) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
            out["arms"][arm] = {
                "status": "ok",
                "val_mean": round(mean_v, 5),
                "val_se": round(se_v, 5),
                "val_ci95": round(1.96 * se_v, 5),
                "per_seed": [round(v, 5) for v in vals],
                "tok_per_s": round(statistics.mean([r["tok_per_s"] for r in seed_res]), 1),
                "tokens_per_seed": seed_res[0]["tokens"],
            }
        except Exception as exc:
            out["arms"][arm] = {"status": "error", "error": repr(exc)}
        OUT_PATH.write_text(json.dumps(out, indent=2))
    out["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3) if use_cuda else 0.0
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
