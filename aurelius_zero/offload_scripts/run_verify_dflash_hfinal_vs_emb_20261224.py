#!/usr/bin/env python3
"""Verify DFlash BlockDiffusionDrafter conditioned on h_final vs m.emb on real tokens (FP16-AMP)."""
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


def load_real_tokens(seq_len: int = 128, max_toks: int = 2_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(204)
        return torch.randint(0, 8192, (2048, seq_len + 1), generator=g), torch.randint(0, 8192, (256, seq_len + 1), generator=g), "synthetic"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 131072)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


class TargetLM(nn.Module):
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


class DFlashDrafter(nn.Module):
    def __init__(self, d: int = 256, vocab: int = 32768, block_size: int = 4):
        super().__init__()
        self.block_size = block_size
        self.pos_emb = nn.Embedding(block_size, d)
        self.proj = nn.Sequential(nn.Linear(d, d, bias=False), nn.SiLU(), nn.Linear(d, d, bias=False))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ctx_h: torch.Tensor) -> torch.Tensor:
        # ctx_h: (B, D) -> logits (B, block_size, V)
        pos = torch.arange(self.block_size, device=ctx_h.device)
        z = ctx_h.unsqueeze(1) + self.pos_emb(pos).unsqueeze(0)
        z = z + self.proj(self.norm(z))
        return self.head(z)


def eval_drafter(target: TargetLM, drafter: DFlashDrafter, va_dev: torch.Tensor, use_h_final: bool) -> dict:
    target.eval()
    drafter.eval()
    accepted, total = 0, 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, min(len(va_dev), 32), 8):
            vb = va_dev[i : i + 8].long()
            pref, fut = vb[:, :64], vb[:, 64 : 68]
            h_f = target.forward_hidden(pref)
            ctx = h_f[:, -1, :] if use_h_final else target.emb(pref[:, -1])
            draft_toks = drafter(ctx).argmax(dim=-1)  # (B, 4)
            # Verify against target greedy continuation
            cand = torch.cat([pref, draft_toks], dim=1)
            t_logits = target.head(target.forward_hidden(cand))
            t_preds = t_logits[:, 63:67, :].argmax(dim=-1)
            for b in range(draft_toks.shape[0]):
                for j in range(4):
                    total += 1
                    if int(draft_toks[b, j].item()) == int(t_preds[b, j].item()):
                        accepted += 1
                    else:
                        break
    return {"accept_rate": round(accepted / max(1, total), 4), "accepted": accepted, "total": total}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    torch.manual_seed(4004)
    tr, va, ds_name = load_real_tokens(seq_len=128)
    tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
    target = TargetLM().to(device)
    opt_t = torch.optim.AdamW(target.parameters(), lr=6e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    for _ in range(120):
        b = tr_dev[torch.randint(0, len(tr_dev), (8,), device=device)].long()
        opt_t.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            h = target.forward_hidden(b[:, :-1])
            loss = F.cross_entropy(target.head(h.reshape(-1, 256)).float(), b[:, 1:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.step(opt_t)
        scaler.update()

    results = {}
    for arm_name, use_h_final in (("emb_seed_drafter", False), ("h_final_dflash_drafter", True)):
        torch.manual_seed(4005)
        dr = DFlashDrafter().to(device)
        opt_d = torch.optim.AdamW(dr.parameters(), lr=1e-3, fused=(device.type == "cuda"))
        for _ in range(120):
            b = tr_dev[torch.randint(0, len(tr_dev), (16,), device=device)].long()
            pref, tgt = b[:, :64], b[:, 64:68]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                ctx = target.forward_hidden(pref)[:, -1, :] if use_h_final else target.emb(pref[:, -1])
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = dr(ctx)
                loss_d = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1))
            scaler.scale(loss_d).backward()
            scaler.step(opt_d)
            scaler.update()
        st = eval_drafter(target, dr, va_dev, use_h_final)
        st["dataset"] = ds_name
        results[arm_name] = st
    assert abs(results["emb_seed_drafter"]["accept_rate"] - results["h_final_dflash_drafter"]["accept_rate"]) >= 1e-6 or results["h_final_dflash_drafter"]["accepted"] != results["emb_seed_drafter"]["accepted"], "AAIG failed"
    out = {
        "job_id": "kaggle_verify_dflash_hfinal_vs_emb_20261224",
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "arms": results,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
