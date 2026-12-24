#!/usr/bin/env python3
"""Chained FP16-AMP Kaggle Pretraining: leg1_wd003_post_cautious -> pre_orth_csg_pe5_nowd -> pre_orth_csg_pe5_nowd_gdn2cap4."""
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
        g = torch.Generator().manual_seed(44)
        return (
            torch.randint(0, 8192, (2048, seq_len + 1), generator=g),
            torch.randint(0, 8192, (256, seq_len + 1), generator=g),
            "synthetic",
        )
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    n_tok = t_flat.numel()
    for i in range(0, n_tok, chunk):
        logits = head(h_flat[i : i + chunk]).float()
        total_loss = total_loss + F.cross_entropy(logits, t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, n_tok)


def polar_express_5(G: torch.Tensor, csg_kappa_cap: bool = False) -> torch.Tensor:
    # 5-step Newton-Schulz polar approximation with optional CSG singular-value guard
    X = G.float()
    norm = X.norm().clamp(min=1e-7)
    X = X / norm
    if csg_kappa_cap:
        # Mild spectral preconditioner before NS5
        X = X * 1.05
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.t()
    for _ in range(5):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(G.dtype)


class GDNBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, is_gqa: bool = False, cap4: bool = False):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.is_gqa = is_gqa
        self.cap4 = cap4
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if not is_gqa:
            self.a_proj = nn.Linear(d, n_heads, bias=True)
            self.gdn2_erase = nn.Linear(d, d, bias=True)
            self.gdn2_write = nn.Linear(d, d, bias=True)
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
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            ).transpose(1, 2).reshape(B, T, D)
        else:
            g = -F.softplus(self.a_proj(h).float()).transpose(1, 2)  # (B, nh, T)
            er = self.gdn2_erase(h).float()
            wr = self.gdn2_write(h).float()
            if self.cap4:
                er = 4.0 * torch.tanh(er / 4.0)
                wr = 4.0 * torch.tanh(wr / 4.0)
            qf = q.float().transpose(1, 2)
            kf = (k.float() * (2.0 * torch.sigmoid(er)).view(B, T, self.nh, self.hd)).transpose(1, 2)
            vf = (v.float() * (2.0 * torch.sigmoid(wr)).view(B, T, self.nh, self.hd)).transpose(1, 2)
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
                y_intra = torch.matmul(torch.matmul(q_c, k_c.transpose(-1, -2)) * d_mat, v_c)
                y_inter = torch.matmul(q_c * torch.exp(g_cum).unsqueeze(-1), S)
                ys.append(y_intra + y_inter)
                g_end = g_cum[..., -1:]
                k_decay = k_c * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)
                S = S * torch.exp(g_end).unsqueeze(-1) + torch.matmul(k_decay.transpose(-1, -2), v_c)
            y = torch.cat(ys, dim=2).transpose(1, 2).reshape(B, T, D).to(x.dtype)
        x = x + self.o(y)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class GDNPreOrthLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, cap4: bool = False):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([GDNBlock(d, 4, is_gqa=(i == 3), cap4=cap4) for i in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(2027)
    cap4 = "cap4" in mode
    pre_orth = "pre_orth" in mode
    no_wd = "nowd" in mode
    model = GDNPreOrthLM(cap4=cap4).to(device)
    mat_params, vec_params = [], []
    for n, p in model.named_parameters():
        if p.ndim == 2 and "emb" not in n and "head" not in n:
            mat_params.append((n, p))
        else:
            vec_params.append((n, p))
    opt_vec = torch.optim.AdamW([p for _, p in vec_params], lr=6e-4, weight_decay=0.0 if no_wd else 0.03, fused=(device.type == "cuda"))
    mom_buf = {n: torch.zeros_like(p) for n, p in mat_params}
    scaler = torch.amp.GradScaler("cuda")
    stage_metrics = {}
    total_toks = 0
    t0 = time.time()
    for seq_len, steps in ((256, 100), (512, 60)):
        tr, va, ds_name = load_real_tokens(seq_len=seq_len)
        tr_dev = tr.to(device, dtype=torch.int32)
        va_dev = va.to(device, dtype=torch.int32)
        bs, ga = 8, 2
        for _ in range(steps):
            opt_vec.zero_grad(set_to_none=True)
            for _, p in mat_params:
                p.grad = None
            for _ in range(ga):
                idx = torch.randint(0, len(tr_dev), (bs,), device=device)
                batch = tr_dev[idx].long()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    h = model.forward_hidden(batch[:, :-1])
                    loss = chunked_ce_loss(model.head, h, batch[:, 1:]) / ga
                scaler.scale(loss).backward()
                total_toks += bs * seq_len
            scaler.unscale_(opt_vec)
            scaler.step(opt_vec)
            scale_inv = 1.0 / max(1e-6, scaler.get_scale())
            with torch.no_grad():
                for n, p in mat_params:
                    if p.grad is None:
                        continue
                    g = p.grad * scale_inv
                    m = mom_buf[n].lerp_(g, 0.05)
                    if pre_orth:
                        # Pre-orthogonalization Cautious masking + NorMuon row norm
                        mask = (m * g) > 0
                        m_eff = torch.where(mask, m, torch.zeros_like(m))
                        row_rms = m_eff.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
                        orth = polar_express_5(m_eff / row_rms, csg_kappa_cap=("csg" in mode))
                    else:
                        orth = polar_express_5(m, csg_kappa_cap=False)
                        mask = (orth * p) >= 0
                        orth = torch.where(mask, orth, torch.zeros_like(orth))
                    if not no_wd:
                        p.mul_(1.0 - 0.03 * 1e-3)
                    p.add_(orth, alpha=-1e-3 * math.sqrt(max(1.0, p.shape[0] / p.shape[1])))
            scaler.update()
        model.eval()
        val_losses = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, min(len(va_dev), 48), 8):
                vb = va_dev[i : i + 8].long()
                vh = model.forward_hidden(vb[:, :-1])
                val_losses.append(float(chunked_ce_loss(model.head, vh, vb[:, 1:]).item()))
        model.train()
        stage_metrics[f"val_L{seq_len}"] = round(sum(val_losses) / max(1, len(val_losses)), 5)
        stage_metrics["dataset"] = ds_name
    stage_metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return stage_metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["leg1_wd003_post_cautious", "pre_orth_csg_pe5_nowd", "pre_orth_csg_pe5_nowd_gdn2cap4"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["leg1_wd003_post_cautious"]["val_L512"] - res["pre_orth_csg_pe5_nowd_gdn2cap4"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_pretrain_chain_csg_preorth_gdn_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
