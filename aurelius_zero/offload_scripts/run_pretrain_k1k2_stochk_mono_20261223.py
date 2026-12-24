#!/usr/bin/env python3
"""Kaggle Pretraining: Looped Transformer solving P0 val_loss_k3 divergence via stochk + mono + self-KD."""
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


def load_real_tokens(seq_len: int = 256, max_toks: int = 3_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(42)
        return torch.randint(0, 8192, (2048, seq_len + 1), generator=g), torch.randint(0, 8192, (256, seq_len + 1), generator=g), "synthetic"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


class AttnBlock(nn.Module):
    def __init__(self, d: int = 256, nh: int = 4):
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.o_gate = nn.Linear(d, nh, bias=False)
        self.w1, self.w2, self.w3 = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        k = F.rms_norm(k.view(B, T, self.nh, self.hd).transpose(1, 2), (self.hd,))
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        att = att.masked_fill(torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1), float("-inf"))
        y = (F.softmax(att.float(), dim=-1).to(v.dtype) @ v).transpose(1, 2)
        y = (y * (2.0 * torch.sigmoid(self.o_gate(h)).unsqueeze(-1))).reshape(B, T, D)
        x = x + self.o(y)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class LoopedLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, loop_beta: float = 1.0):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pre = AttnBlock(d)
        self.core = nn.ModuleList([AttnBlock(d), AttnBlock(d)])
        self.post = AttnBlock(d)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.loop_beta = loop_beta

    def forward_passes(self, x: torch.Tensor, k: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.pre(self.emb(x))
        outs = []
        for p in range(k):
            hp = h
            for blk in self.core:
                h = blk(h)
            if self.loop_beta < 1.0 and p >= 1:
                h = (1.0 - self.loop_beta) * hp + self.loop_beta * h
            outs.append(self.head(self.norm(self.post(h))))
        return outs[-1], outs


def run_arm(name: str, mode: str, tr: torch.Tensor, va: torch.Tensor, device: torch.device) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    beta = 0.85 if mode == "stochk_mono_beta085" else 1.0
    model = LoopedLM(vocab=vocab, d=256, loop_beta=beta).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
    steps = 1200 if torch.cuda.is_available() else 3
    bs = 16
    t0 = time.time()
    for step in range(steps):
        idx = (step * bs) % max(1, len(tr) - bs)
        b = tr[idx : idx + bs].to(device)
        x, y = b[:, :-1], b[:, 1:]
        if mode == "k1_only_leg1_base":
            k = 1
        else:
            r = (step * 37) % 20
            k = 1 if r < 3 else (2 if r < 17 else 3)
        opt.zero_grad(set_to_none=True)
        lg, outs = model.forward_passes(x, k)
        loss = F.cross_entropy(lg.reshape(-1, vocab), y.reshape(-1))
        if mode == "stochk_mono_beta085" and k >= 2:
            l1 = F.cross_entropy(outs[0].reshape(-1, vocab), y.reshape(-1))
            loss = loss + 0.05 * F.relu(loss - l1.detach())
        elif mode == "stochk_selfkd_p2_to_p1" and k >= 2:
            s = outs[0][:, :64].float()
            t = outs[-1][:, :64].detach().float()
            tv, ti = t.topk(64, dim=-1)
            sl = s.gather(-1, ti)
            loss = loss + 0.1 * (F.softmax(tv, dim=-1) * (F.log_softmax(tv, dim=-1) - F.log_softmax(sl, dim=-1))).sum(dim=-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    el = time.time() - t0
    res = {"arm": name, "elapsed_s": round(el, 2)}
    model.eval()
    with torch.no_grad():
        vb = va[: min(64, len(va))].to(device)
        vx, vy = vb[:, :-1], vb[:, 1:]
        preds = {}
        for kp in (1, 2, 3, 4):
            lg, _ = model.forward_passes(vx, kp)
            res[f"val_loss_p{kp}"] = round(float(F.cross_entropy(lg.reshape(-1, vocab), vy.reshape(-1)).item()), 4)
            preds[kp] = lg.argmax(dim=-1)
        res["agree_p1_p2"] = round(float((preds[1] == preds[2]).float().mean().item()), 4)
        res["agree_p1_p3"] = round(float((preds[1] == preds[3]).float().mean().item()), 4)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens(seq_len=256 if torch.cuda.is_available() else 128)
    arms = [
        run_arm("k1_only_leg1_base", "k1_only_leg1_base", tr, va, device),
        run_arm("stochk_15_70_15", "stochk_15_70_15", tr, va, device),
        run_arm("stochk_mono_beta085", "stochk_mono_beta085", tr, va, device),
        run_arm("stochk_selfkd_p2_to_p1", "stochk_selfkd_p2_to_p1", tr, va, device),
    ]
    out = {"experiment": "kaggle_pretrain_k1k2_stochk_mono_20261223", "device": str(device), "data_source": src, "arms": arms}
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
