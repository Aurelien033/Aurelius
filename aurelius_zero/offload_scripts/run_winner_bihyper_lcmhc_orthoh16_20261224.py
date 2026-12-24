#!/usr/bin/env python3
"""Rescue Winner Stack: BiHyperMoE+LC-mHC + OrthoH16 (3.40x recall) + Mochi sconv3 (FP16-AMP, L=256->512)."""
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


def load_real_tokens(seq_len: int = 256, max_toks: int = 3_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(104)
        return torch.randint(0, 8192, (2048, seq_len + 1), generator=g), torch.randint(0, 8192, (256, seq_len + 1), generator=g), "synthetic"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 262144)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    h_flat, t_flat = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    for i in range(0, t_flat.numel(), chunk):
        total_loss = total_loss + F.cross_entropy(head(h_flat[i : i + chunk]).float(), t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, t_flat.numel())


class WinnerGDNMoEBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, n_exp: int = 8, is_gqa: bool = False, use_orthoh16: bool = False, use_bihyper_lcmhc: bool = False, use_sconv3: bool = False):
        super().__init__()
        self.nh, self.hd, self.n_exp = n_heads, d // n_heads, n_exp
        self.is_gqa, self.use_orthoh16, self.use_bihyper_lcmhc, self.use_sconv3 = is_gqa, use_orthoh16, use_bihyper_lcmhc, use_sconv3
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if not is_gqa:
            self.a_proj = nn.Linear(d, n_heads, bias=True)
            self.b_proj = nn.Linear(d, n_heads, bias=True)
            if use_orthoh16:
                Q, _ = torch.linalg.qr(torch.randn(self.hd, 16))
                self.register_buffer("k_bank", Q.t())
                self.slot_gate = nn.Linear(d, 16, bias=True)
        if use_sconv3:
            self.sc_k = nn.Conv1d(d, d, 4, groups=d, bias=False)
            self.sc_m = nn.Conv1d(d, d, 4, groups=d, bias=False)
        self.router = nn.Linear(d, n_exp, bias=False)
        if use_bihyper_lcmhc:
            self.u_up = nn.Linear(d, 2 * d, bias=False)
            self.u_down = nn.Linear(2 * d, d, bias=False)
            self.la = nn.Parameter(torch.randn(n_exp, d, 32) * 0.02)
            self.lb = nn.Parameter(torch.zeros(n_exp, 32, d))
            self.hc_w = nn.Parameter(torch.zeros(1))
        else:
            self.exps = nn.ModuleList([nn.Sequential(nn.Linear(d, d, bias=False), nn.SiLU(), nn.Linear(d, d, bias=False)) for _ in range(n_exp)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        if self.use_sconv3:
            k = k + self.sc_k(F.pad(k.transpose(1, 2), (3, 0))).transpose(1, 2)
        q = F.rms_norm(q.view(B, T, self.nh, self.hd), (self.hd,))
        k = F.rms_norm(k.view(B, T, self.nh, self.hd), (self.hd,))
        v = v.view(B, T, self.nh, self.hd)
        if self.is_gqa:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2).reshape(B, T, D)
        else:
            g = -F.softplus(self.a_proj(h).float()).transpose(1, 2)
            beta = torch.sigmoid(self.b_proj(h).float()).transpose(1, 2)
            if self.use_orthoh16:
                sg = F.softmax(self.slot_gate(h).float(), dim=-1)
                kf = F.normalize(k.float() + 0.5 * (sg @ self.k_bank).unsqueeze(2), dim=-1).transpose(1, 2)
            else:
                kf = k.float().transpose(1, 2)
            qf, vf = q.float().transpose(1, 2), v.float().transpose(1, 2)
            S = torch.zeros(B, self.nh, self.hd, self.hd, device=x.device, dtype=torch.float32)
            c_size = 32
            tril_m = torch.tril(torch.ones(c_size, c_size, device=x.device, dtype=torch.bool))
            ys = []
            for s in range(0, T, c_size):
                e = min(T, s + c_size)
                cl = e - s
                q_c, k_c, v_c, g_c, b_c = qf[:, :, s:e, :], kf[:, :, s:e, :], vf[:, :, s:e, :], g[:, :, s:e], beta[:, :, s:e]
                g_cum = torch.cumsum(g_c, dim=-1)
                d_mat = torch.exp((g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)) * tril_m[:cl, :cl]
                pred_c = torch.matmul(k_c * torch.exp(g_cum).unsqueeze(-1), S)
                err_c = b_c.unsqueeze(-1) * (v_c - pred_c)
                ys.append(torch.matmul(torch.matmul(q_c, k_c.transpose(-1, -2)) * d_mat, err_c) + torch.matmul(q_c * torch.exp(g_cum).unsqueeze(-1), S))
                g_end = g_cum[..., -1:]
                S = S * torch.exp(g_end).unsqueeze(-1) + torch.matmul((k_c * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)).transpose(-1, -2), err_c)
            y = torch.cat(ys, dim=2).transpose(1, 2).reshape(B, T, D).to(x.dtype)
        att_out = self.o(y)
        if self.use_bihyper_lcmhc:
            w = torch.sigmoid(self.hc_w)
            x = w * x + (1.0 - w) * (x + att_out)
        else:
            x = x + att_out
        xm = self.n2(x).reshape(-1, D)
        probs = F.softmax(self.router(xm).float(), dim=-1)
        top_w, top_i = torch.topk(probs, k=2, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        if self.use_bihyper_lcmhc:
            out = self.u_down(F.silu(self.u_up(xm)))
            for s in range(2):
                idx = top_i[:, s]
                delta = torch.bmm(torch.bmm(xm.unsqueeze(1), self.la[idx]), self.lb[idx]).squeeze(1)
                out = out + top_w[:, s : s + 1].to(xm.dtype) * delta
        else:
            out = torch.zeros_like(xm)
            for e in range(self.n_exp):
                m0, m1 = (top_i[:, 0] == e), (top_i[:, 1] == e)
                if m0.any():
                    out[m0] += top_w[m0, 0:1].to(xm.dtype) * self.exps[e](xm[m0])
                if m1.any():
                    out[m1] += top_w[m1, 1:2].to(xm.dtype) * self.exps[e](xm[m1])
        moe_out = out.reshape(B, T, D)
        if self.use_sconv3:
            moe_out = moe_out + self.sc_m(F.pad(moe_out.transpose(1, 2), (3, 0))).transpose(1, 2)
        return x + moe_out


class WinnerStackLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "base_gdn_moe"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        use_o16 = "orthoh16" in mode
        use_bh = "bihyper" in mode
        use_sc = "sconv3" in mode
        self.blocks = nn.ModuleList([WinnerGDNMoEBlock(d, 4, 8, is_gqa=(i == 3), use_orthoh16=use_o16, use_bihyper_lcmhc=use_bh, use_sconv3=use_sc) for i in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(3004)
    model = WinnerStackLM(mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda")
    metrics, total_toks, t0 = {}, 0, time.time()
    for seq_len, steps in ((256, 100), (512, 60)):
        tr, va, ds_name = load_real_tokens(seq_len=seq_len)
        tr_dev, va_dev = tr.to(device, dtype=torch.int32), va.to(device, dtype=torch.int32)
        bs, ga = 8, 2
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                batch = tr_dev[torch.randint(0, len(tr_dev), (bs,), device=device)].long()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = chunked_ce_loss(model.head, model.forward_hidden(batch[:, :-1]), batch[:, 1:]) / ga
                scaler.scale(loss).backward()
                total_toks += bs * seq_len
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        model.eval()
        vl = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, min(len(va_dev), 48), 8):
                vb = va_dev[i : i + 8].long()
                vl.append(float(chunked_ce_loss(model.head, model.forward_hidden(vb[:, :-1]), vb[:, 1:]).item()))
        model.train()
        metrics[f"val_L{seq_len}"] = round(sum(vl) / max(1, len(vl)), 5)
        metrics["dataset"] = ds_name
    metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["base_gdn_moe", "bihyper_lcmhc", "orthoh16_gdn", "bihyper_lcmhc_orthoh16_sconv3"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["base_gdn_moe"]["val_L512"] - res["bihyper_lcmhc_orthoh16_sconv3"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_winner_bihyper_lcmhc_orthoh16_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
