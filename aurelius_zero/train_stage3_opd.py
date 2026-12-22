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
from ckpt_config_utils import load_aurelius_checkpoint
from serve_zero_spec import forward_logits


class PassAwareLoRALinear(nn.Module):
    """Zamba2-style zero-shock per-pass LoRA adapter (B_p=0 at init)."""
    def __init__(self, base: nn.Linear, rank: int, n_passes: int = 3):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.n_passes = max(1, int(n_passes))
        self.cur_pass = 0
        self.A = nn.Parameter(torch.randn(self.n_passes, rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype) * 0.01)
        self.B = nn.Parameter(torch.zeros(self.n_passes, base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        self.scale = 1.0 / max(1, rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = min(self.cur_pass, self.n_passes - 1)
        return self.base(x) + F.linear(F.linear(x, self.A[p]), self.B[p]) * self.scale


def decoupled_topk_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    topk: int = 64,
    temp: float = 1.0,
    reverse: bool = False,
) -> torch.Tensor:
    """Proper per-token mean KL (fixes batchmean T*x bug) with Tempered Decoupled Top-K (LFM2 arXiv:2511.23404)."""
    t = max(1e-3, float(temp))
    sl = student_logits.float() / t
    tl = teacher_logits.detach().float() / t
    V = sl.shape[-1]
    if topk <= 0 or topk >= V:
        log_ps = F.log_softmax(sl, dim=-1)
        log_pt = F.log_softmax(tl, dim=-1)
        if reverse:
            kl_tok = (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)
        else:
            kl_tok = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)
        return (kl_tok.mean() * (t * t))

    top_tl, top_idx = tl.topk(topk, dim=-1)
    top_sl = sl.gather(-1, top_idx)
    pt_k = F.softmax(top_tl, dim=-1)
    ps_k = F.softmax(top_sl, dim=-1)
    log_pt_k = F.log_softmax(top_tl, dim=-1)
    log_ps_k = F.log_softmax(top_sl, dim=-1)
    if reverse:
        kl_support = (ps_k * (log_ps_k - log_pt_k)).sum(dim=-1)
    else:
        kl_support = (pt_k * (log_pt_k - log_ps_k)).sum(dim=-1)

    t_mass = F.softmax(tl, dim=-1).gather(-1, top_idx).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
    s_mass = F.softmax(sl, dim=-1).gather(-1, top_idx).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
    if reverse:
        kl_mass = s_mass * (s_mass.log() - t_mass.log()) + (1.0 - s_mass) * ((1.0 - s_mass).log() - (1.0 - t_mass).log())
    else:
        kl_mass = t_mass * (t_mass.log() - s_mass.log()) + (1.0 - t_mass) * ((1.0 - t_mass).log() - (1.0 - s_mass).log())
    return (kl_support + kl_mass).mean() * (t * t)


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


def attach_all_linear_lora(
    m: AureliusZeroLM,
    rank: int,
    expert_rank: int | None = None,
    per_pass_lora: bool = False,
    n_passes: int = 3,
) -> int:
    for p in m.parameters():
        p.requires_grad_(False)
    n_wrapped = 0
    exp_r = min(rank, 1) if expert_rank is None else int(expert_rank)
    p_end = m.cfg.loop_prelude
    c_end = p_end + m.cfg.loop_core
    for bi, blk in enumerate(m.blocks):
        use_pp = bool(per_pass_lora and m.cfg.loop_core > 0 and p_end <= bi < c_end)
        for name, mod in list(blk.mix.named_modules()):
            if isinstance(mod, nn.Linear) and name and "." not in name:
                if use_pp:
                    setattr(blk.mix, name, PassAwareLoRALinear(mod, max(1, rank // max(1, n_passes)) if rank >= n_passes else rank, n_passes=n_passes))
                else:
                    setattr(blk.mix, name, LoRALinear(mod, rank))
                n_wrapped += 1
        for r_i, r in enumerate(blk.moe.routers):
            blk.moe.routers[r_i] = LoRALinear(r, min(rank, r.out_features))
            n_wrapped += 1
        for sw_name in ("sw1", "sw2", "sw3"):
            if hasattr(blk.moe, sw_name):
                sw_mod = getattr(blk.moe, sw_name)
                if use_pp:
                    setattr(blk.moe, sw_name, PassAwareLoRALinear(sw_mod, max(1, rank // max(1, n_passes)) if rank >= n_passes else rank, n_passes=n_passes))
                else:
                    setattr(blk.moe, sw_name, LoRALinear(sw_mod, rank))
                n_wrapped += 1
        if exp_r > 0 and hasattr(blk.moe, "experts") and not isinstance(blk.moe.experts, BatchedLoRAExperts):
            blk.moe.experts = BatchedLoRAExperts(blk.moe.experts, exp_r)
            n_wrapped += 3
    return n_wrapped


def load_lora_adapter(m: AureliusZeroLM, adapter_path: Path | str) -> int:
    """Load matching LoRA tensors (.A/.B/_A/_B) into a wrapped model (skips shape mismatches)."""
    sd = load_file(str(adapter_path), device="cpu")
    own = m.state_dict()
    loaded = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))
                loaded += 1
    return loaded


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
    n_wrapped = attach_all_linear_lora(m, rank=16, per_pass_lora=True, n_passes=3)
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
        kl_p1_p3 = decoupled_topk_kl(l_p1, l_p3, topk=64, temp=1.0, reverse=False)
        loss = ce_p3 + 0.5 * ce_p1 + 0.1 * kl_p1_p3
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    assert torch.equal(base_w, m.blocks[0].mix.k_proj.base.weight), "Frozen base weight changed!"
    assert torch.equal(base_e_w1, m.blocks[0].moe.experts.base.w1), "Frozen BatchedExperts w1 changed!"
    assert m.blocks[0].mix.k_proj.B.abs().max().item() > 0.0, "LoRA B did not update!"
    assert m.blocks[0].moe.experts.w1_B.abs().max().item() > 0.0, "BatchedLoRAExperts w1_B did not update!"
    assert isinstance(m.blocks[1].mix.k_proj, PassAwareLoRALinear), "Expected PassAwareLoRALinear in core block!"
    assert m.blocks[1].mix.k_proj.B.abs().max().item() > 0.0, "PassAwareLoRALinear B did not update!"

    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / "opd_lora.safetensors"
        n_keys = save_lora_adapter(m, ap)
        loaded = load_file(str(ap))
        assert len(loaded) == n_keys and n_keys > 0
        assert any(k.endswith("w1_B") for k in loaded), "Missing BatchedLoRAExperts w1_B in saved adapter!"
        assert load_lora_adapter(m, ap) == n_keys

    print(json.dumps({
        "STAGE3_OPD_SMOKE": "PASS",
        "wrapped_layers": n_wrapped,
        "per_pass_lora": True,
        "decoupled_topk_kl": round(float(kl_p1_p3.item()), 5),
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
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--act-ckpt", action="store_true")
    ap.add_argument("--p1-weight", type=float, default=0.5)
    ap.add_argument("--opd-weight", type=float, default=0.1)
    ap.add_argument("--opd-topk", type=int, default=64)
    ap.add_argument("--opd-temp", type=float, default=1.0)
    ap.add_argument("--opd-reverse", action="store_true")
    ap.add_argument("--per-pass-lora", action="store_true")
    ap.add_argument("--ext-teacher-weight", type=float, default=0.0)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    assert args.ckpt and args.train_bin, "--ckpt and --train-bin required"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m, cfg, load_report = load_aurelius_checkpoint(
        args.ckpt,
        device=device,
        dtype=(torch.bfloat16 if device == "cuda" else torch.float32),
    )
    print(json.dumps({"load_keys": load_report["loaded_keys"], "n_experts": cfg.n_experts, "parent_experts": cfg.parent_experts}), flush=True)
    attach_all_linear_lora(m, args.lora_rank, expert_rank=args.expert_rank, per_pass_lora=args.per_pass_lora, n_passes=3)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=args.lora_lr)
    arr = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    eff_seq = min(int(cfg.seq_len), max(16, int(args.seq_len)))
    stride = eff_seq + 1
    n = len(arr) // stride
    gacc = max(1, int(args.grad_accum))
    m.train()
    for step in range(args.steps):
        opt.zero_grad()
        step_loss = 0.0
        step_kl = 0.0
        for ga in range(gacc):
            i = ((step * gacc + ga) * args.bs) % max(1, n - args.bs)
            b = torch.from_numpy(np.array(arr[i * stride : (i + args.bs) * stride], dtype=np.int64).reshape(args.bs, stride)).to(device)
            l_p1 = forward_logits(m, b[:, :-1], n_passes=1, act_ckpt=args.act_ckpt).float()
            l_p3 = forward_logits(m, b[:, :-1], n_passes=3, act_ckpt=args.act_ckpt).float()
            ce_p3 = F.cross_entropy(l_p3.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1), ignore_index=-100)
            ce_p1 = F.cross_entropy(l_p1.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1), ignore_index=-100)
            kl_p1_p3 = decoupled_topk_kl(l_p1, l_p3, topk=args.opd_topk, temp=args.opd_temp, reverse=args.opd_reverse)
            loss = (ce_p3 + args.p1_weight * ce_p1 + args.opd_weight * kl_p1_p3) / float(gacc)
            loss.backward()
            step_loss += float(loss.item())
            step_kl += float(kl_p1_p3.item()) / float(gacc)
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
        opt.step()
        if (step + 1) % 50 == 0:
            print(json.dumps({"step": step + 1, "loss": round(step_loss, 4), "kl": round(step_kl, 4)}), flush=True)
    n_keys = save_lora_adapter(m, args.out_adapter)
    print(json.dumps({"STAGE3_OPD_DONE": True, "adapter": str(args.out_adapter), "keys": n_keys}))


if __name__ == "__main__":
    main()
