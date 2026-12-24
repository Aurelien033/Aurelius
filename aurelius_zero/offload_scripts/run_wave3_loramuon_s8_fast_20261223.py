#!/usr/bin/env python3
"""Kaggle Wave-3: Fast GPU TS-LoRA-Muon replacing cuSOLVER SVD with PE-Mixed-5-S8."""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_real_tokens(seq_len: int = 128, max_toks: int = 1_500_000) -> tuple[torch.Tensor, torch.Tensor, str]:
    cands = sorted(glob.glob("/kaggle/input/**/train_*.bin", recursive=True))
    vcands = sorted(glob.glob("/kaggle/input/**/val_*.bin", recursive=True))
    if not cands:
        g = torch.Generator().manual_seed(42)
        tr = torch.randint(0, 8192, (2048, seq_len + 1), generator=g)
        va = torch.randint(0, 8192, (256, seq_len + 1), generator=g)
        return tr, va, "synthetic_fallback"
    arr = np.memmap(cands[0], dtype=np.uint16, mode="r")
    tr_np = np.array(arr[: min(len(arr), max_toks)], dtype=np.int64)
    stride = seq_len + 1
    tr = torch.from_numpy(tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride))
    varr = np.memmap(vcands[0], dtype=np.uint16, mode="r") if vcands else arr
    va_np = np.array(varr[: min(len(varr), 131072)], dtype=np.int64)
    va = torch.from_numpy(va_np[: (len(va_np) // stride) * stride].reshape(-1, stride))
    return tr, va, Path(cands[0]).name


def pe_s8_core(M: torch.Tensor, steps: int = 5) -> torch.Tensor:
    xf = M.float()
    frob = xf.norm().clamp(min=1e-7)
    x0 = xf / frob
    A = x0 @ x0.t()
    B = A @ A
    s8 = (B * B).sum().clamp(min=1e-30).pow(0.125)
    alpha = (1.0 / (1.01 * s8)).clamp(max=1e6)
    coeffs = [
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
    ]
    a0, b0, c0 = coeffs[0]
    x = (a0 * alpha) * x0 + ((b0 * alpha.pow(3)) * A + (c0 * alpha.pow(5)) * B) @ x0
    for a, b, c in coeffs[1:steps]:
        Ai = x @ x.t()
        x = a * x + (b * Ai + c * (Ai @ Ai)) @ x
    return x.to(M.dtype)


class LoRALinear(nn.Module):
    def __init__(self, d: int = 512, r: int = 16):
        super().__init__()
        self.W = nn.Parameter(torch.randn(d, d) * 0.02, requires_grad=False)
        self.A = nn.Parameter(torch.randn(r, d) * 0.01)
        self.B = nn.Parameter(torch.zeros(d, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.W) + F.linear(F.linear(x, self.A), self.B)


class LoRAModel(nn.Module):
    def __init__(self, vocab: int = 32768, d: int = 512, r: int = 16, n_layers: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([LoRALinear(d, r) for _ in range(n_layers)])
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for lyr in self.layers:
            h = h + F.silu(lyr(h))
        return self.head(h)


def run_arm(name: str, mode: str, tr: torch.Tensor, va: torch.Tensor, device: torch.device) -> dict:
    torch.manual_seed(42)
    vocab = max(32768, int(max(tr.max().item(), va.max().item())) + 1)
    model = LoRAModel(vocab=vocab, d=512, r=16, n_layers=4).to(device)
    base_params = list(model.emb.parameters()) + list(model.head.parameters())
    opt_base = torch.optim.AdamW(base_params, lr=1e-3)
    lora_params = [p for lyr in model.layers for p in (lyr.A, lyr.B)]
    opt_lora = torch.optim.AdamW(lora_params, lr=1e-3) if mode == "adamw" else None
    steps = 120 if torch.cuda.is_available() else 3
    bs = 8
    orth_errs = []
    t0 = time.time()
    for step in range(steps):
        idx = (step * bs) % max(1, len(tr) - bs)
        b = tr[idx : idx + bs].to(device)
        opt_base.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        lg = model(b[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1))
        loss.backward()
        opt_base.step()
        if mode == "adamw":
            opt_lora.step()
        else:
            with torch.no_grad():
                for lyr in model.layers:
                    if lyr.A.grad is None or lyr.B.grad is None:
                        continue
                    # 2r x 2r tangent-space core matrix orthogonalization
                    gA, gB = lyr.A.grad.float(), lyr.B.grad.float()
                    K = torch.cat([
                        torch.cat([gA @ gA.t(), torch.zeros(16, 16, device=device)], dim=1),
                        torch.cat([torch.zeros(16, 16, device=device), gB.t() @ gB], dim=1),
                    ], dim=0) + 1e-5 * torch.eye(32, device=device)
                    if mode == "cusolver_svd":
                        U, _, Vt = torch.linalg.svd(K, full_matrices=False)
                        P = U @ Vt
                    else:
                        P = pe_s8_core(K, steps=5)
                    if step == steps - 1:
                        orth_errs.append(float((P @ P.t() - torch.eye(32, device=device)).norm().item()))
                    lyr.A.add_((P[:16, :16] @ gA).to(lyr.A.dtype), alpha=-0.02)
                    lyr.B.add_((gB @ P[16:, 16:]).to(lyr.B.dtype), alpha=-0.02)
    el = time.time() - t0
    with torch.no_grad():
        vb = va[: min(32, len(va))].to(device)
        vl = float(F.cross_entropy(model(vb[:, :-1]).reshape(-1, vocab), vb[:, 1:].reshape(-1)).item())
    return {
        "arm": name,
        "val_loss": round(vl, 4),
        "ms_per_step": round((el * 1000.0) / max(1, steps), 2),
        "orth_err": round(max(orth_errs), 6) if orth_errs else 0.0,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, src = load_real_tokens()
    arms = [
        run_arm("adamw_base", "adamw", tr, va, device),
        run_arm("ts_loramuon_cusolver", "cusolver_svd", tr, va, device),
        run_arm("ts_loramuon_pe_s8", "pe_s8", tr, va, device),
    ]
    out = {
        "experiment": "kaggle_wave3_loramuon_s8_fast_20261223",
        "device": str(device),
        "data_source": src,
        "arms": arms,
        "speedup_s8_vs_cusolver": round(arms[1]["ms_per_step"] / max(arms[2]["ms_per_step"], 1e-6), 3),
    }
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("RESULT_JSON:" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
