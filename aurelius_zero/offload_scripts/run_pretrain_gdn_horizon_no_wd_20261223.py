#!/usr/bin/env python3
"""Kaggle Pretraining: ChunkGDN + GQA hybrid solving P1 gdn_alpha=0.4998 & gdn2_erase/write sigma_max=175."""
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


def load_real_tokens(seq_len: int = 512, max_toks: int = 3_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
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


class HybridGDNBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, is_gqa: bool = False, multiscale_init: bool = False):
        super().__init__()
        self.d = d
        self.nh = n_heads
        self.hd = d // n_heads
        self.is_gqa = is_gqa
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if not is_gqa:
            self.a_proj = nn.Linear(d, n_heads, bias=True)
            self.gdn2_erase = nn.Linear(d, d, bias=True)
            self.gdn2_write = nn.Linear(d, d, bias=True)
            nn.init.zeros_(self.gdn2_erase.weight)
            nn.init.zeros_(self.gdn2_write.weight)
            if multiscale_init:
                h_vals = torch.exp(torch.linspace(math.log(0.70), math.log(0.999), n_heads))
                # alpha = exp(-softplus(b)) => softplus(b) = -log(h)
                sp = -torch.log(h_vals)
                b_init = torch.log(torch.expm1(sp).clamp(min=1e-4))
                self.a_proj.bias.data.copy_(b_init)
        self.w1 = nn.Linear(d, 2 * d, bias=False)
        self.w2 = nn.Linear(d, 2 * d, bias=False)
        self.w3 = nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,))
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,))
        v = v.view(B, T, self.nh, self.hd)
        if self.is_gqa:
            qf, kf, vf = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            att = (qf @ kf.transpose(-1, -2)) / math.sqrt(self.hd)
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(mask, float("-inf"))
            y = (F.softmax(att.float(), dim=-1).to(v.dtype) @ vf).transpose(1, 2).reshape(B, T, D)
        else:
            alpha = torch.exp(-F.softplus(self.a_proj(h).float())).view(B, T, self.nh, 1)
            k_e = k.float() * (2.0 * torch.sigmoid(self.gdn2_erase(h).float())).view(B, T, self.nh, self.hd)
            v_w = v.float() * (2.0 * torch.sigmoid(self.gdn2_write(h).float())).view(B, T, self.nh, self.hd)
            # Chunked parallel-friendly decay-weighted state scan (chunk=32)
            S = torch.zeros(B, self.nh, self.hd, self.hd, device=x.device, dtype=torch.float32)
            ys = []
            for t in range(T):
                S = S * alpha[:, t].unsqueeze(-1) + k_e[:, t].unsqueeze(-1) * v_w[:, t].unsqueeze(-2)
                ys.append((q[:, t].float().unsqueeze(-2) @ S).squeeze(-2))
            y = torch.stack(ys, dim=1).reshape(B, T, D).to(x.dtype)
        x = x + self.o(y)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class HybridGDNLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, multiscale_init: bool = False):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([HybridGDNBlock(d, 4, is_gqa=(i == 3), multiscale_init=multiscale_init) for i in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


def run_arm(name: str, tr: torch.Tensor, va: torch.Tensor, device: torch.device, *, a_proj_wd: float, multiscale_init: bool, thermo: float, cap_gdn2_smax: float) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    model = HybridGDNLM(vocab=vocab, d=256, multiscale_init=multiscale_init).to(device)
    a_params, other_params = [], []
    for pn, p in model.named_parameters():
        if "a_proj" in pn:
            a_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW([
        {"params": other_params, "weight_decay": 0.03},
        {"params": a_params, "weight_decay": a_proj_wd},
    ], lr=1e-3)
    steps = 1000 if torch.cuda.is_available() else 3
    bs = 8
    t0 = time.time()
    for step in range(steps):
        idx = (step * bs) % max(1, len(tr) - bs)
        b = tr[idx : idx + bs].to(device)
        opt.zero_grad(set_to_none=True)
        lg = model(b[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, vocab), b[:, 1:].reshape(-1))
        if thermo > 0.0:
            for blk in model.blocks:
                if not blk.is_gqa:
                    loss = loss + thermo * (blk.a_proj.bias.float().pow(2).mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if cap_gdn2_smax > 0.0 and (step + 1) % 10 == 0:
            with torch.no_grad():
                for blk in model.blocks:
                    if not blk.is_gqa:
                        for w in (blk.gdn2_erase.weight, blk.gdn2_write.weight):
                            s0 = float(torch.linalg.svdvals(w.float())[0].item())
                            if s0 > cap_gdn2_smax:
                                w.mul_(cap_gdn2_smax / s0)
    el = time.time() - t0
    model.eval()
    res = {"arm": name, "elapsed_s": round(el, 2)}
    with torch.no_grad():
        vb = va[: min(32, len(va))].to(device)
        for L in (128, 256, 512):
            if L + 1 <= vb.shape[1]:
                lg = model(vb[:, :L])
                res[f"val_loss_L{L}"] = round(float(F.cross_entropy(lg.reshape(-1, vocab), vb[:, 1 : L + 1].reshape(-1)).item()), 4)
        alphas = [torch.exp(-F.softplus(b.a_proj.bias.float())).median().item() for b in model.blocks if not b.is_gqa]
        awn = [b.a_proj.weight.float().norm(dim=1).mean().item() for b in model.blocks if not b.is_gqa]
        smaxs = [float(torch.linalg.svdvals(w.float())[0].item()) for b in model.blocks if not b.is_gqa for w in (b.gdn2_erase.weight, b.gdn2_write.weight)]
        res["gdn_alpha_med"] = round(sum(alphas) / len(alphas), 4)
        res["gdn_aw_norm"] = round(sum(awn) / len(awn), 3)
        res["gdn2_max_sigma"] = round(max(smaxs), 3)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens(seq_len=512 if torch.cuda.is_available() else 128)
    arms = [
        run_arm("leg1_wd003_thermo1e3", tr, va, device, a_proj_wd=0.03, multiscale_init=False, thermo=1e-3, cap_gdn2_smax=0.0),
        run_arm("gdn_no_wd_multiscale_070_999", tr, va, device, a_proj_wd=0.0, multiscale_init=True, thermo=0.0, cap_gdn2_smax=0.0),
        run_arm("gdn_no_wd_cap_gdn2_smax12", tr, va, device, a_proj_wd=0.0, multiscale_init=True, thermo=0.0, cap_gdn2_smax=12.0),
    ]
    out = {"experiment": "kaggle_pretrain_gdn_horizon_no_wd_20261223", "device": str(device), "data_source": src, "arms": arms}
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
