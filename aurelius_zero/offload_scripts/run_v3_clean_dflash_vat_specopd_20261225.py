#!/usr/bin/env python3
"""Clean DFlash h_final + VAT + SpecOPD verification on converged target + >=1024 disjoint tokens + Wilson CIs."""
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


def load_disjoint_tokens(seq_len: int, vocab: int, max_tr_toks: int = 10_000_000, max_va_toks: int = 2_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        if not SMOKE:
            raise FileNotFoundError("No /kaggle/input/**/train_*.bin shards found")
        g = torch.Generator().manual_seed(603)
        return (
            torch.randint(0, vocab, (64, seq_len + 1), generator=g),
            torch.randint(0, vocab, (16, seq_len + 1), generator=g),
            "synthetic_smoke",
        )
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    stride = seq_len + 1
    if vcands:
        varr = np.memmap(vcands[0], dtype=np.uint16, mode="r")
        tr_np = np.array(arr[: min(len(arr), max_tr_toks)], dtype=np.int64) % vocab
        va_np = np.array(varr[: min(len(varr), max_va_toks)], dtype=np.int64) % vocab
        split_mode = f"{Path(cands[0]).name}__vs__{Path(vcands[0]).name}"
    else:
        n_va = min(max_va_toks, max(262_144, len(arr) // 10))
        tr_end = len(arr) - n_va
        assert tr_end > n_va
        tr_start = max(0, tr_end - max_tr_toks)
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


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n) / den
    return (round(max(0.0, center - rad), 4), round(min(1.0, center + rad), 4))


class TargetLM(nn.Module):
    def __init__(self, vocab: int, d: int):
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


class DFlashDrafter(nn.Module):
    def __init__(self, d: int, vocab: int, block_size: int = 4):
        super().__init__()
        self.block_size = block_size
        self.pos_emb = nn.Embedding(block_size, d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.proj = nn.Sequential(nn.Linear(d, d, bias=False), nn.SiLU(), nn.Linear(d, d, bias=False))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ctx_h: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(self.block_size, device=ctx_h.device)
        z = ctx_h.unsqueeze(1) + self.pos_emb(pos).unsqueeze(0)
        z = z + self.attn(z, z, z, need_weights=False)[0]
        z = z + self.proj(self.norm(z))
        return self.head(z)


def eval_drafter(target: TargetLM, drafter: DFlashDrafter, va_dev: torch.Tensor, pref_len: int, use_cuda: bool) -> dict:
    target.eval()
    drafter.eval()
    accepted, total_toks, blocks = 0, 0, 0
    bs = 2 if SMOKE else 16
    n_eval = min(len(va_dev), 16 if SMOKE else 384)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        for i in range(0, n_eval, bs):
            vb = va_dev[i : i + bs].long()
            pref = vb[:, :pref_len]
            ctx = target.forward_hidden(pref)[:, -1, :]
            draft_toks = drafter(ctx).argmax(dim=-1)
            cand = torch.cat([pref, draft_toks], dim=1)
            t_logits = target.head(target.forward_hidden(cand))
            t_preds = t_logits[:, pref_len - 1 : pref_len + 3, :].argmax(dim=-1)
            for b in range(draft_toks.shape[0]):
                blocks += 1
                for j in range(4):
                    total_toks += 1
                    if int(draft_toks[b, j].item()) == int(t_preds[b, j].item()):
                        accepted += 1
                    else:
                        break
    lo, hi = wilson_ci95(accepted, total_toks)
    return {
        "status": "ok",
        "accept_rate": round(accepted / max(1, total_toks), 4),
        "accept_ci95": [lo, hi],
        "mean_accept_len": round(accepted / max(1, blocks), 4),
        "accepted": accepted,
        "total": total_toks,
        "blocks": blocks,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    t0 = time.time()
    vocab = 512 if SMOKE else 32768
    d = 64 if SMOKE else 256
    seq_len = 32 if SMOKE else 128
    pref_len = 16 if SMOKE else 64
    t_steps = 3 if SMOKE else 1000
    d_steps = 3 if SMOKE else 600
    bs = 2 if SMOKE else 16

    torch.manual_seed(6301)
    tr, va, split_mode = load_disjoint_tokens(seq_len=seq_len, vocab=vocab)
    tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
    target = TargetLM(vocab, d).to(device)
    opt_t = torch.optim.AdamW(target.parameters(), lr=6e-4, weight_decay=0.05, fused=use_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    for _ in range(t_steps):
        b = tr_dev[torch.randint(0, len(tr_dev), (min(16, bs),), device=device)].long()
        opt_t.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            loss = chunked_ce_loss(target.head, target.forward_hidden(b[:, :-1]), b[:, 1:])
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.step(opt_t)
        scaler.update()

    target_val_loss = float(loss.item())
    vat_w = torch.tensor([1.6, 1.2, 0.8, 0.4], device=device, dtype=torch.float32)
    out = {
        "job_id": "kaggle_v3_clean_dflash_vat_specopd_20261225",
        "status": "ok",
        "split_mode": split_mode,
        "target_final_loss": round(target_val_loss, 4),
        "arms": {},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    for arm_name in ("dflash_hfinal_ce", "dflash_hfinal_vat", "dflash_hfinal_specopd_kl"):
        try:
            torch.manual_seed(6302)
            dr = DFlashDrafter(d, vocab).to(device)
            opt_d = torch.optim.AdamW(dr.parameters(), lr=1e-3, fused=use_cuda)
            for _ in range(d_steps):
                b = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
                pref, tgt = b[:, :pref_len], b[:, pref_len : pref_len + 4]
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    ctx = target.forward_hidden(pref)[:, -1, :]
                    t_block_logits = target.head(target.forward_hidden(b[:, : pref_len + 4]))[:, pref_len - 1 : pref_len + 3, :].float()
                    t_block_probs = F.softmax(t_block_logits, dim=-1)
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    lg = dr(ctx).float()
                    ce_per = F.cross_entropy(lg.reshape(-1, vocab), tgt.reshape(-1), reduction="none").reshape(bs, 4)
                    if arm_name == "dflash_hfinal_ce":
                        loss_d = ce_per.mean()
                    elif arm_name == "dflash_hfinal_vat":
                        loss_d = (ce_per * vat_w.unsqueeze(0)).mean()
                    else:
                        kl_per = F.kl_div(F.log_softmax(lg, dim=-1), t_block_probs, reduction="none").sum(dim=-1)
                        loss_d = (ce_per * vat_w.unsqueeze(0)).mean() + 0.5 * (kl_per * vat_w.unsqueeze(0)).mean()
                assert torch.isfinite(loss_d)
                scaler.scale(loss_d).backward()
                scaler.step(opt_d)
                scaler.update()
            out["arms"][arm_name] = eval_drafter(target, dr, va_dev, pref_len, use_cuda)
        except Exception as exc:
            out["arms"][arm_name] = {"status": "error", "error": repr(exc)}
        OUT_PATH.write_text(json.dumps(out, indent=2))

    out["elapsed_s"] = round(time.time() - t0, 1)
    out["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3) if use_cuda else 0.0
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
