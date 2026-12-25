#!/usr/bin/env python3
"""Mega-stack pretraining: Spinor-KDA+-Trapezoidal-MIMO + Marin-Mochi sconv3/qk166/Hyperball + OrthoH16."""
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


def load_real_tokens(seq_len: int, vocab: int, max_toks: int = 3_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = [] if SMOKE else sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(501)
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
    va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64) % vocab
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    for i in range(0, t_flat.numel(), chunk):
        total_loss = total_loss + F.cross_entropy(head(h_flat[i : i + chunk]).float(), t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, t_flat.numel())


class MegaBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, is_gqa: bool, use_spinor: bool, use_mochi: bool):
        super().__init__()
        self.nh, self.hd = n_heads, d // n_heads
        self.is_gqa = is_gqa
        self.use_spinor = use_spinor
        self.use_mochi = use_mochi
        self.qk_mult = 1.66 if use_mochi else 1.0
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if use_mochi:
            self.sconv = nn.Conv1d(d, d, kernel_size=3, padding=2, groups=d, bias=False)
            with torch.no_grad():
                self.sconv.weight.zero_()
                self.sconv.weight[:, 0, -1] = 1.0
        if not is_gqa:
            self.a_proj = nn.Linear(d, n_heads, bias=True)
            if use_spinor:
                self.trap_lam = nn.Linear(d, n_heads, bias=True)
                self.rot_proj = nn.Linear(d, n_heads, bias=False)
                self.kda_decay = nn.Linear(d, d, bias=True)
                self.mimo_w = nn.Parameter(torch.randn(n_heads, 4, self.hd) * 0.02)
        self.w1 = nn.Linear(d, 2 * d, bias=False)
        self.w2 = nn.Linear(d, 2 * d, bias=False)
        self.w3 = nn.Linear(2 * d, d, bias=False)
        if use_spinor and use_mochi:
            # OrthoH16-style orthogonal init on attention & FFN output projections
            with torch.no_grad():
                nn.init.orthogonal_(self.o.weight)
                nn.init.orthogonal_(self.w3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        if self.use_mochi:
            hc = self.sconv(h.transpose(1, 2))[..., :T].transpose(1, 2)
            h = h + 0.25 * hc
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.rms_norm(q.reshape(B, T, self.nh, self.hd), (self.hd,))
        k = F.rms_norm(k.reshape(B, T, self.nh, self.hd), (self.hd,))
        v = v.reshape(B, T, self.nh, self.hd)
        if self.is_gqa:
            scale = self.qk_mult / math.sqrt(self.hd)
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, scale=scale
            ).transpose(1, 2).reshape(B, T, D)
        else:
            g = -F.softplus(self.a_proj(h).float()).transpose(1, 2)
            qf = (q.float() * self.qk_mult).transpose(1, 2)
            kf = k.float().transpose(1, 2)
            vf = v.float().transpose(1, 2)
            if self.use_spinor:
                lam = torch.sigmoid(self.trap_lam(h).float()).transpose(1, 2).unsqueeze(-1)
                vf = lam * vf + (1.0 - lam) * F.pad(vf[:, :, :-1, :], (0, 0, 1, 0))
                theta = torch.tanh(self.rot_proj(h).float()).transpose(1, 2).unsqueeze(-1) * 0.5
                c_r, s_r = torch.cos(theta), torch.sin(theta)
                k1, k2 = kf[..., : self.hd // 2], kf[..., self.hd // 2 :]
                kf = torch.cat([k1 * c_r - k2 * s_r, k2 * c_r + k1 * s_r], dim=-1)
                kd = torch.sigmoid(self.kda_decay(h).float()).reshape(B, T, self.nh, self.hd).transpose(1, 2)
                kf = F.normalize(kf * kd, dim=-1)
                vf = vf + 0.1 * self.mimo_w.mean(dim=1).reshape(1, self.nh, 1, self.hd)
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
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class MegaLM(nn.Module):
    def __init__(self, vocab: int, d: int, use_spinor: bool, use_mochi: bool):
        super().__init__()
        self.use_mochi = use_mochi
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([MegaBlock(d, 4, is_gqa=(i == 3), use_spinor=use_spinor, use_mochi=use_mochi) for i in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.hb_r = float(self.head.weight.float().norm().item())

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)

    @torch.no_grad()
    def project_hyperball_head(self) -> None:
        if not self.use_mochi:
            return
        w = self.head.weight.float()
        n = w.norm().clamp_min(1e-6)
        self.head.weight.copy_((w * (self.hb_r / n)).to(self.head.weight.dtype))


def train_arm(name: str, use_spinor: bool, use_mochi: bool, device: torch.device) -> dict:
    use_cuda = device.type == "cuda"
    vocab = 512 if SMOKE else 32768
    d = 64 if SMOKE else 256
    schedule = ((32, 2), (48, 2)) if SMOKE else ((256, 90), (512, 55))
    bs, ga = (2, 1) if SMOKE else (8, 2)

    torch.manual_seed(5101)
    model = MegaLM(vocab, d, use_spinor, use_mochi).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=use_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    metrics, total_toks, t0 = {}, 0, time.time()
    for seq_len, steps in schedule:
        tr, va, ds_name = load_real_tokens(seq_len=seq_len, vocab=vocab)
        tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                batch = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    loss = chunked_ce_loss(model.head, model.forward_hidden(batch[:, :-1]), batch[:, 1:]) / ga
                assert torch.isfinite(loss), f"Non-finite loss in {name}"
                scaler.scale(loss).backward()
                total_toks += bs * seq_len
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            model.project_hyperball_head()
        model.eval()
        vl = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            for i in range(0, min(len(va_dev), 48), bs):
                vb = va_dev[i : i + bs].long()
                v = float(chunked_ce_loss(model.head, model.forward_hidden(vb[:, :-1]), vb[:, 1:]).item())
                assert math.isfinite(v), f"Non-finite val loss in {name}"
                vl.append(v)
        model.train()
        metrics[f"val_L{seq_len}"] = round(sum(vl) / max(1, len(vl)), 5)
        metrics["dataset"] = ds_name
    metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = {
        "base_gdn": (False, False),
        "spinor_kdaplus_trap_mimo": (True, False),
        "mochi_sconv3_qk166_hbhead": (False, True),
        "mega_stack_all": (True, True),
    }
    res = {k: train_arm(k, sp, mc, device) for k, (sp, mc) in arms.items()}
    key_last = "val_L48" if SMOKE else "val_L512"
    assert abs(res["base_gdn"][key_last] - res["mega_stack_all"][key_last]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_v2_mega_stack_spinor_kdaplus_mochi_20261225",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
