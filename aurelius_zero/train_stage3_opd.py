#!/usr/bin/env python3
"""Stage-3A: Pass-3 Anchored Self-OPD + LoRA Without Regret (all-linear + MoE)."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_4b_a1b import AureliusZeroLM, ModelConfig, PRESETS, _remap_state_dict
from serve_zero_spec import forward_logits


class LoRALinear(nn.Module):
    """Zero-shock low-rank adapter (B=0 at init)."""
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        self.scale = 1.0 / max(1, rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


class BatchedLoRAExperts(nn.Module):
    """Zero-shock batched LoRA adapter over BatchedExperts (w1, w2, w3)."""
    def __init__(self, base: nn.Module, rank: int):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = 1.0 / max(1, rank)
        for name in ("w1", "w2", "w3"):
            w = getattr(base, name)
            E, d_in, d_out = w.shape
            setattr(self, f"{name}_A", nn.Parameter(torch.randn(E, d_in, rank, device=w.device, dtype=w.dtype) * 0.01))
            setattr(self, f"{name}_B", nn.Parameter(torch.zeros(E, rank, d_out, device=w.device, dtype=w.dtype)))

    @property
    def w1(self) -> torch.Tensor:
        return self.base.w1 + torch.bmm(self.w1_A, self.w1_B) * self.scale

    @property
    def w2(self) -> torch.Tensor:
        return self.base.w2 + torch.bmm(self.w2_A, self.w2_B) * self.scale

    @property
    def w3(self) -> torch.Tensor:
        return self.base.w3 + torch.bmm(self.w3_A, self.w3_B) * self.scale


def attach_all_linear_lora(m: AureliusZeroLM, rank: int, expert_rank: int | None = None) -> int:
    for p in m.parameters():
        p.requires_grad_(False)
    n_wrapped = 0
    exp_r = min(rank, 1) if expert_rank is None else int(expert_rank)
    for blk in m.blocks:
        for name, mod in list(blk.mix.named_modules()):
            if isinstance(mod, nn.Linear) and name and "." not in name:
                setattr(blk.mix, name, LoRALinear(mod, rank))
                n_wrapped += 1
        for r_i, r in enumerate(blk.moe.routers):
            blk.moe.routers[r_i] = LoRALinear(r, min(rank, r.out_features))
            n_wrapped += 1
        for sw_name in ("sw1", "sw2", "sw3"):
            if hasattr(blk.moe, sw_name):
                setattr(blk.moe, sw_name, LoRALinear(getattr(blk.moe, sw_name), rank))
                n_wrapped += 1
        if exp_r > 0 and hasattr(blk.moe, "experts") and not isinstance(blk.moe.experts, BatchedLoRAExperts):
            blk.moe.experts = BatchedLoRAExperts(blk.moe.experts, exp_r)
            n_wrapped += 3
    return n_wrapped


def save_lora_adapter(m: AureliusZeroLM, out_path: Path) -> int:
    sd = {k: v.detach().cpu() for k, v in m.state_dict().items() if k.endswith((".A", ".B", "_A", "_B"))}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out_path))
    return len(sd)


def run_smoke() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=3, shared_expert=True, doc_mask=True,
    )
    m = AureliusZeroLM(cfg)
    idx = torch.randint(2, 256, (2, 32))
    tgt = torch.randint(2, 256, (2, 32))
    m.eval()
    with torch.no_grad():
        l0 = float(m.forward_loss(idx, tgt, eval_passes=3).item())
    n_wrapped = attach_all_linear_lora(m, rank=16)
    with torch.no_grad():
        l1 = float(m.forward_loss(idx, tgt, eval_passes=3).item())
    assert abs(l1 - l0) < 1e-6, f"LoRA attach not zero-shock: {l1} vs {l0}"

    base_w = m.blocks[0].mix.k_proj.base.weight.clone()
    base_e_w1 = m.blocks[0].moe.experts.base.w1.clone()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    m.train()
    for _ in range(3):
        opt.zero_grad()
        l_p1 = forward_logits(m, idx, n_passes=1).float()
        l_p3 = forward_logits(m, idx, n_passes=3).float()
        ce_p3 = F.cross_entropy(l_p3.reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        ce_p1 = F.cross_entropy(l_p1.reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        kl_p1_p3 = F.kl_div(F.log_softmax(l_p1, dim=-1), F.softmax(l_p3.detach(), dim=-1), reduction="batchmean")
        loss = ce_p3 + 0.5 * ce_p1 + 0.1 * kl_p1_p3
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    assert torch.equal(base_w, m.blocks[0].mix.k_proj.base.weight), "Frozen base weight changed!"
    assert torch.equal(base_e_w1, m.blocks[0].moe.experts.base.w1), "Frozen BatchedExperts w1 changed!"
    assert m.blocks[0].mix.k_proj.B.abs().max().item() > 0.0, "LoRA B did not update!"
    assert m.blocks[0].moe.experts.w1_B.abs().max().item() > 0.0, "BatchedLoRAExperts w1_B did not update!"

    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / "opd_lora.safetensors"
        n_keys = save_lora_adapter(m, ap)
        loaded = load_file(str(ap))
        assert len(loaded) == n_keys and n_keys > 0
        assert any(k.endswith("w1_B") for k in loaded), "Missing BatchedLoRAExperts w1_B in saved adapter!"

    print(json.dumps({
        "STAGE3_OPD_SMOKE": "PASS",
        "wrapped_layers": n_wrapped,
        "zero_shock_diff": round(abs(l1 - l0), 9),
        "final_loss": round(float(loss.item()), 4),
    }))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--train-bin", type=Path)
    ap.add_argument("--out-adapter", type=Path, default=Path("runs/stage3_opd/adapter.safetensors"))
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--expert-rank", type=int, default=1)
    ap.add_argument("--lora-lr", type=float, default=3e-3)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--p1-weight", type=float, default=0.5)
    ap.add_argument("--opd-weight", type=float, default=0.1)
    ap.add_argument("--ext-teacher-weight", type=float, default=0.0)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    assert args.ckpt and args.train_bin, "--ckpt and --train-bin required"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PRESETS["zero-4b-a1b-loop2"]
    cfg.n_experts = 28
    cfg.top_k = 1
    cfg.shared_expert = True
    m = AureliusZeroLM(cfg).to(device)
    m.load_state_dict(_remap_state_dict(load_file(str(args.ckpt)), m, allow_missing_optin=True), strict=False)
    attach_all_linear_lora(m, args.lora_rank, expert_rank=args.expert_rank)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=args.lora_lr)
    arr = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    stride = cfg.seq_len + 1
    n = len(arr) // stride
    m.train()
    for step in range(args.steps):
        i = (step * args.bs) % max(1, n - args.bs)
        b = torch.from_numpy(np.array(arr[i * stride : (i + args.bs) * stride], dtype=np.int64).reshape(args.bs, stride)).to(device)
        opt.zero_grad()
        l_p1 = forward_logits(m, b[:, :-1], n_passes=1).float()
        l_p3 = forward_logits(m, b[:, :-1], n_passes=3).float()
        ce_p3 = F.cross_entropy(l_p3.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1), ignore_index=-100)
        ce_p1 = F.cross_entropy(l_p1.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1), ignore_index=-100)
        kl_p1_p3 = F.kl_div(F.log_softmax(l_p1, dim=-1), F.softmax(l_p3.detach(), dim=-1), reduction="batchmean")
        loss = ce_p3 + args.p1_weight * ce_p1 + args.opd_weight * kl_p1_p3
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
        opt.step()
        if (step + 1) % 50 == 0:
            print(json.dumps({"step": step + 1, "loss": round(float(loss.item()), 4)}), flush=True)
    n_keys = save_lora_adapter(m, args.out_adapter)
    print(json.dumps({"STAGE3_OPD_DONE": True, "adapter": str(args.out_adapter), "keys": n_keys}))


if __name__ == "__main__":
    main()
