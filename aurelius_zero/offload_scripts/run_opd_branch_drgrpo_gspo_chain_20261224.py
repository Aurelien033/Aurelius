#!/usr/bin/env python3
"""Sequential OPD-then-RL (arXiv:2609.04108) + OPDVR ReLU-gate + Dr.GRPO + GSPO (FP16-AMP, L=256)."""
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


def load_real_tokens(seq_len: int = 256, max_toks: int = 2_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(108)
        return torch.randint(0, 8192, (1024, seq_len + 1), generator=g), torch.randint(0, 8192, (128, seq_len + 1), generator=g), "synthetic"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 131072)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


class TinyLoopedPolicy(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 2 * d, batch_first=True, norm_first=True) for _ in range(3)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor, passes: int = 1) -> torch.Tensor:
        h = self.emb(x)
        T = x.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        for _ in range(passes):
            for blk in self.blocks:
                h = blk(h, src_mask=mask, is_causal=True)
        return self.norm(h)


def chunk_logp(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    out = []
    for i in range(0, t_flat.numel(), chunk):
        l = head(h_flat[i : i + chunk]).float()
        out.append(-F.cross_entropy(l, t_flat[i : i + chunk], reduction="none"))
    return torch.cat(out, dim=0).view(targets.shape)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(3008)
    tr, va, ds_name = load_real_tokens(seq_len=256)
    tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
    model = TinyLoopedPolicy().to(device)
    teacher = TinyLoopedPolicy().to(device)
    teacher.load_state_dict(model.state_dict())
    teacher.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    t0, bs = time.time(), 8
    for s in range(120):
        b = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
        x, y = b[:, :-1], b[:, 1:]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            hs = model.forward_hidden(x, passes=1)
            lp_s = chunk_logp(model.head, hs, y)
            with torch.no_grad():
                lp_t = chunk_logp(teacher.head, teacher.forward_hidden(x, passes=2), y)
            ce = -lp_s.mean()
            if mode == "sft_base":
                loss = ce
            elif mode == "joint_opd_rl":
                adv = (lp_s.detach().mean(dim=-1, keepdim=True) - lp_s.detach().mean()).clamp(-1.0, 1.0)
                loss = 0.5 * ce + 0.5 * (lp_s - lp_t).abs().mean() - 0.05 * (adv * lp_s).mean()
            elif mode == "seq_opd_then_drgrpo":
                if s < 60:
                    loss = ce + 0.25 * F.relu(lp_t - lp_s).mean()
                else:
                    seq_r = lp_s.detach().mean(dim=-1, keepdim=True)
                    dr_adv = seq_r - seq_r.mean()
                    loss = ce - 0.1 * (dr_adv * lp_s).mean()
            else:  # seq_opdvr_then_gspo
                if s < 60:
                    r_opdvr = F.relu(lp_t - lp_s)
                    loss = ce + 0.25 * r_opdvr.mean()
                else:
                    ratio_seq = torch.exp((lp_s - lp_t).mean(dim=-1).clamp(-2.0, 2.0))
                    adv = (lp_s.detach().mean(dim=-1) - lp_s.detach().mean()).clamp(-1.0, 1.0)
                    loss = ce - 0.1 * torch.minimum(ratio_seq * adv, ratio_seq.clamp(0.8, 1.28) * adv).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if s % 20 == 19:
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(0.9).add_(ps, alpha=0.1)
    model.eval()
    vl = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, min(len(va_dev), 48), 8):
            vb = va_dev[i : i + 8].long()
            vl.append(float((-chunk_logp(model.head, model.forward_hidden(vb[:, :-1], passes=1), vb[:, 1:]).mean()).item()))
    return {"val_L256": round(sum(vl) / max(1, len(vl)), 5), "elapsed_s": round(time.time() - t0, 1), "dataset": ds_name}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["sft_base", "joint_opd_rl", "seq_opd_then_drgrpo", "seq_opdvr_then_gspo"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["sft_base"]["val_L256"] - res["seq_opdvr_then_gspo"]["val_L256"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_opd_branch_drgrpo_gspo_chain_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
