#!/usr/bin/env python3
"""Sequential post-training comparison: SFT vs Seq OPD->Dr.GRPO vs Seq OPD->GSPO vs Seq OPD+CEPO->GSPO."""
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
        g = torch.Generator().manual_seed(505)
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


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 2 * d, batch_first=True, norm_first=True) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        T = x.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        for blk in self.blocks:
            h = blk(h, src_mask=mask, is_causal=True)
        return self.norm(h)


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    for i in range(0, t_flat.numel(), chunk):
        total_loss = total_loss + F.cross_entropy(head(h_flat[i : i + chunk]).float(), t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, t_flat.numel())


def eval_student(student: TinyCausalLM, teacher: TinyCausalLM, va_dev: torch.Tensor, use_cuda: bool) -> dict:
    student.eval()
    teacher.eval()
    nlls, kls = [], []
    bs = 2 if SMOKE else 8
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        for i in range(0, min(len(va_dev), 32), bs):
            vb = va_dev[i : i + bs].long()
            hs = student.forward_hidden(vb[:, :-1])
            nll = float(chunked_ce_loss(student.head, hs, vb[:, 1:]).item())
            # Compute KL on prefix window to stay well within T4 VRAM
            w = min(64, hs.shape[1])
            ls = F.log_softmax(student.head(hs[:, :w, :]).float(), dim=-1)
            pt = F.softmax(teacher.head(teacher.forward_hidden(vb[:, :-1])[:, :w, :]).float(), dim=-1)
            kl = float(F.kl_div(ls, pt, reduction="batchmean").item())
            nlls.append(nll)
            kls.append(kl)
    student.train()
    return {
        "val_nll": round(sum(nlls) / max(1, len(nlls)), 5),
        "teacher_kl": round(sum(kls) / max(1, len(kls)), 5),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    t0 = time.time()
    vocab = 512 if SMOKE else 32768
    d = 64 if SMOKE else 256
    seq_len = 32 if SMOKE else 128
    t_steps = 3 if SMOKE else 100
    p1_steps = 2 if SMOKE else 60
    p2_steps = 2 if SMOKE else 60
    bs = 2 if SMOKE else 8

    tr, va, ds_name = load_real_tokens(seq_len=seq_len, vocab=vocab)
    tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)

    torch.manual_seed(5501)
    teacher = TinyCausalLM(vocab, d, n_layers=4).to(device)
    opt_t = torch.optim.AdamW(teacher.parameters(), lr=6e-4, weight_decay=0.05, fused=use_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    for _ in range(t_steps):
        b = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
        opt_t.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            loss = chunked_ce_loss(teacher.head, teacher.forward_hidden(b[:, :-1]), b[:, 1:])
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.step(opt_t)
        scaler.update()
    teacher.eval()

    results = {}
    for arm in ("sft_only", "seq_opd_then_drgrpo", "seq_opd_then_gspo", "seq_opd_cepo_then_gspo"):
        torch.manual_seed(5502)
        st = TinyCausalLM(vocab, d, n_layers=2).to(device)
        opt = torch.optim.AdamW(st.parameters(), lr=6e-4, weight_decay=0.05, fused=use_cuda)

        # Phase 1: SFT or OPD (with optional CEPO entropy floor)
        for _ in range(p1_steps):
            b = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                hs = st.forward_hidden(b[:, :-1])
                ce = chunked_ce_loss(st.head, hs, b[:, 1:])
                if arm == "sft_only":
                    loss = ce
                else:
                    w = min(64, hs.shape[1])
                    sl = st.head(hs[:, :w, :]).float()
                    with torch.no_grad():
                        tl = teacher.head(teacher.forward_hidden(b[:, :-1])[:, :w, :]).float()
                    lps = F.log_softmax(sl, dim=-1)
                    pt = F.softmax(tl, dim=-1)
                    opd = F.kl_div(lps, pt, reduction="batchmean")
                    loss = 0.5 * ce + 0.5 * opd
                    if arm == "seq_opd_cepo_then_gspo":
                        ps = F.softmax(sl, dim=-1)
                        ent = -(ps * lps).sum(dim=-1).mean()
                        t_ent = -(pt * F.log_softmax(tl, dim=-1)).sum(dim=-1).mean()
                        loss = loss + 0.1 * F.relu(t_ent - ent)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        # Phase 2: Verifiable RL (Dr.GRPO vs GSPO sequence-level geometric clipping)
        ref = TinyCausalLM(vocab, d, n_layers=2).to(device)
        ref.load_state_dict(st.state_dict())
        ref.eval()
        for _ in range(p2_steps):
            b = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                hs = st.forward_hidden(b[:, :-1])
                if arm == "sft_only":
                    loss = chunked_ce_loss(st.head, hs, b[:, 1:])
                else:
                    w = min(48, hs.shape[1])
                    sl = st.head(hs[:, :w, :]).float()
                    tgt = b[:, 1 : 1 + w]
                    logp = torch.gather(F.log_softmax(sl, dim=-1), -1, tgt.unsqueeze(-1)).squeeze(-1)
                    with torch.no_grad():
                        rl = ref.head(ref.forward_hidden(b[:, :-1])[:, :w, :]).float()
                        logp_ref = torch.gather(F.log_softmax(rl, dim=-1), -1, tgt.unsqueeze(-1)).squeeze(-1)
                        # Verifiable reward: token match + negative teacher surprise
                        tl = teacher.head(teacher.forward_hidden(b[:, :-1])[:, :w, :]).float()
                        rew = -F.cross_entropy(tl.reshape(-1, vocab), tgt.reshape(-1), reduction="none").reshape(bs, w)
                        seq_rew = rew.mean(dim=-1)
                        adv = (seq_rew - seq_rew.mean()).clamp(-2.0, 2.0)
                    if arm == "seq_opd_then_drgrpo":
                        # Unbiased length-normalized Dr.GRPO surrogate
                        ratio = torch.exp((logp - logp_ref).clamp(-2.0, 2.0))
                        pg = -(torch.minimum(ratio * adv.unsqueeze(-1), ratio.clamp(0.8, 1.2) * adv.unsqueeze(-1))).mean()
                    else:
                        # GSPO: sequence-level geometric mean importance ratio
                        seq_log_ratio = (logp - logp_ref).mean(dim=-1).clamp(-2.0, 2.0)
                        s_ratio = torch.exp(seq_log_ratio)
                        pg = -(torch.minimum(s_ratio * adv, s_ratio.clamp(0.8, 1.2) * adv)).mean()
                    loss = pg + 0.25 * chunked_ce_loss(st.head, hs, b[:, 1:])
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        ev = eval_student(st, teacher, va_dev, use_cuda)
        ev["dataset"] = ds_name
        results[arm] = ev

    assert abs(results["sft_only"]["val_nll"] - results["seq_opd_cepo_then_gspo"]["val_nll"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_v2_seq_opdvr_cepo_gspo_20261225",
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "arms": results,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
