#!/usr/bin/env python3
"""Chained FP16-AMP Kaggle Pretraining: chunk_gdn_base -> ortho_h16_mem -> cls_engram_orthoh16_ttt (L=256->512)."""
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


def load_real_tokens(seq_len: int = 256, max_toks: int = 3_000_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(45)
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


def chunked_ce_loss(head: nn.Linear, h: torch.Tensor, targets: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = targets.reshape(-1)
    total_loss = h.new_zeros((), dtype=torch.float32)
    n_tok = t_flat.numel()
    for i in range(0, n_tok, chunk):
        logits = head(h_flat[i : i + chunk]).float()
        total_loss = total_loss + F.cross_entropy(logits, t_flat[i : i + chunk], reduction="sum")
    return total_loss / max(1, n_tok)


class OrthoH16DeltaBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, is_gqa: bool = False, use_orthoh16: bool = False, use_ttt: bool = False):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.is_gqa = is_gqa
        self.use_orthoh16 = use_orthoh16
        self.use_ttt = use_ttt
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if not is_gqa:
            self.a_proj = nn.Linear(d, n_heads, bias=True)
            self.b_proj = nn.Linear(d, n_heads, bias=True)
            if use_orthoh16:
                # 16-slot orthogonal key bank per head
                Q, _ = torch.linalg.qr(torch.randn(self.hd, 16))
                self.register_buffer("k_bank", Q.t())  # (16, hd)
                self.slot_gate = nn.Linear(d, 16, bias=True)
            if use_ttt:
                self.ttt_lr = nn.Parameter(torch.full((1, n_heads, 1, 1), -2.5))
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
            alpha = torch.exp(-F.softplus(self.a_proj(h).float())).view(B, T, self.nh, 1)
            beta = torch.sigmoid(self.b_proj(h).float()).view(B, T, self.nh, 1)
            if self.use_orthoh16:
                # Project keys into 16 orthogonal basis slots
                sg = F.softmax(self.slot_gate(h).float(), dim=-1)  # (B, T, 16)
                k_ortho = sg @ self.k_bank  # (B, T, hd)
                k = F.normalize(k.float() + 0.5 * k_ortho.unsqueeze(2), dim=-1)
            else:
                k = k.float()
            vf = v.float()
            S = torch.zeros(B, self.nh, self.hd, self.hd, device=x.device, dtype=torch.float32)
            ys = []
            ttt_eta = torch.sigmoid(self.ttt_lr) if self.use_ttt else None
            for t in range(T):
                kt = k[:, t]
                vt = vf[:, t]
                pred = (kt.unsqueeze(-2) @ S).squeeze(-2)
                err = vt - pred
                step_scale = beta[:, t] + (ttt_eta.squeeze(-1) if ttt_eta is not None else 0.0)
                S = S * alpha[:, t].unsqueeze(-1) + step_scale.unsqueeze(-1) * (kt.unsqueeze(-1) * err.unsqueeze(-2))
                ys.append((q[:, t].float().unsqueeze(-2) @ S).squeeze(-2))
            y = torch.stack(ys, dim=1).reshape(B, T, D).to(x.dtype)
        x = x + self.o(y)
        xm = self.n2(x)
        return x + self.w3(F.silu(self.w1(xm)) * self.w2(xm))


class OrthoH16CLSLM(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 256, mode: str = "chunk_gdn_base"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        use_o16 = "ortho" in mode
        use_cls = "cls" in mode
        use_ttt = "ttt" in mode
        self.use_cls = use_cls
        if use_cls:
            self.engram = nn.Embedding(4096, d)
            self.cls_gate = nn.Parameter(torch.zeros(1))
        self.blocks = nn.ModuleList([OrthoH16DeltaBlock(d, 4, is_gqa=(i == 3), use_orthoh16=use_o16, use_ttt=use_ttt) for i in range(4)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        if self.use_cls:
            xp = F.pad(x[:, :-1], (1, 0))
            h = h + torch.tanh(self.cls_gate) * self.engram((x * 131 + xp) % 4096)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def train_arm(mode: str, device: torch.device) -> dict:
    torch.manual_seed(2028)
    model = OrthoH16CLSLM(mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    stage_metrics = {}
    total_toks = 0
    t0 = time.time()
    for seq_len, steps in ((256, 100), (512, 60)):
        tr, va, ds_name = load_real_tokens(seq_len=seq_len)
        bs, ga = 8, 2
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                idx = torch.randint(0, len(tr), (bs,))
                batch = tr[idx].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    h = model.forward_hidden(batch[:, :-1])
                    loss = chunked_ce_loss(model.head, h, batch[:, 1:]) / ga
                scaler.scale(loss).backward()
                total_toks += bs * seq_len
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        model.eval()
        val_losses = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, min(len(va), 48), 8):
                vb = va[i : i + 8].to(device)
                vh = model.forward_hidden(vb[:, :-1])
                val_losses.append(float(chunked_ce_loss(model.head, vh, vb[:, 1:]).item()))
        model.train()
        stage_metrics[f"val_L{seq_len}"] = round(sum(val_losses) / max(1, len(val_losses)), 5)
        stage_metrics["dataset"] = ds_name
    stage_metrics["tok_per_s"] = round(total_toks / max(1e-6, time.time() - t0), 1)
    return stage_metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["chunk_gdn_base", "ortho_h16_mem", "cls_engram_orthoh16_ttt"]
    res = {a: train_arm(a, device) for a in arms}
    assert abs(res["chunk_gdn_base"]["val_L512"] - res["cls_engram_orthoh16_ttt"]["val_L512"]) >= 1e-6, "AAIG failed"
    out = {
        "job_id": "kaggle_pretrain_chain_ortho_h16_cls_20261224",
        "status": "ok",
        "arms": res,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    Path("/kaggle/working/result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
