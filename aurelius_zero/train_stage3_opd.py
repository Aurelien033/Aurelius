#!/usr/bin/env python3
"""Stage-3A: Pass-3 Anchored Self-OPD + LoRA Without Regret (all-linear + MoE)."""
from __future__ import annotations

import argparse
import json
import math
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


def _log1mexp(log_p: torch.Tensor) -> torch.Tensor:
    """Numerically exact log(1 - exp(log_p)) for log_p <= 0."""
    log_p = log_p.clamp(max=-1e-7)
    return torch.where(
        log_p < -math.log(2.0),
        torch.log1p(-torch.exp(log_p)),
        torch.log(-torch.expm1(log_p)),
    )


def compute_opd_gate(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor | None = None,
    tau_h: float = 0.5,
    use_adv_mask: bool = True,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Entropy-reduction + teacher-advantage token gate in [0, 1]."""
    with torch.no_grad():
        log_ps = F.log_softmax(student_logits.float(), dim=-1)
        log_pt = F.log_softmax(teacher_logits.float(), dim=-1)
        h_s = -(log_ps.exp() * log_ps).sum(dim=-1)
        h_t = -(log_pt.exp() * log_pt).sum(dim=-1)
        w = ((h_s - h_t) / max(1e-3, float(tau_h))).clamp(0.0, 1.0)
        if targets is not None:
            valid = targets != ignore_index
            w = w * valid.float()
            if use_adv_mask:
                safe_t = targets.clamp_min(0).unsqueeze(-1)
                lp_s_y = log_ps.gather(-1, safe_t).squeeze(-1)
                lp_t_y = log_pt.gather(-1, safe_t).squeeze(-1)
                w = w * (lp_t_y > lp_s_y).float()
        return w


def union_topk_skewed_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    topk: int = 64,
    temp: float = 1.0,
    mode: str = "skewed_rkl",  # skewed_rkl | jsd | rkl | fkl
    skew_alpha: float = 0.1,
    token_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact-partition Union Top-K Skewed-RKL / JSD in log-space."""
    t = max(1e-3, float(temp))
    sl = student_logits.float() / t
    tl = teacher_logits.detach().float() / t
    V = sl.shape[-1]
    lse_s = torch.logsumexp(sl, dim=-1, keepdim=True)
    lse_t = torch.logsumexp(tl, dim=-1, keepdim=True)
    if topk <= 0 or topk >= V:
        log_ps_all = sl - lse_s
        log_pt_all = tl - lse_t
    else:
        k_t = max(1, (topk * 3) // 4)
        k_s = max(1, topk - k_t)
        _, idx_t = tl.topk(min(k_t, V), dim=-1)
        sl_masked = sl.detach().scatter(-1, idx_t, float("-inf"))
        _, idx_s = sl_masked.topk(min(k_s, V - idx_t.shape[-1]), dim=-1)
        union_idx = torch.cat([idx_t, idx_s], dim=-1)
        log_ps_u = sl.gather(-1, union_idx) - lse_s
        log_pt_u = tl.gather(-1, union_idx) - lse_t
        log_ps_tail = _log1mexp(torch.logsumexp(log_ps_u, dim=-1, keepdim=True))
        log_pt_tail = _log1mexp(torch.logsumexp(log_pt_u, dim=-1, keepdim=True))
        log_ps_all = torch.cat([log_ps_u, log_ps_tail], dim=-1)
        log_pt_all = torch.cat([log_pt_u, log_pt_tail], dim=-1)
    ps_all = log_ps_all.exp()
    pt_all = log_pt_all.exp()
    a = min(0.99, max(1e-4, float(skew_alpha)))
    if mode == "skewed_rkl":
        log_m = torch.logaddexp(math.log(1.0 - a) + log_pt_all, math.log(a) + log_ps_all.detach())
        kl_tok = (ps_all * (log_ps_all - log_m)).sum(dim=-1)
    elif mode == "jsd":
        log_m = torch.logaddexp(math.log(a) + log_pt_all, math.log(1.0 - a) + log_ps_all)
        kl_tok = (1.0 - a) * (ps_all * (log_ps_all - log_m)).sum(dim=-1) + a * (pt_all * (log_pt_all - log_m)).sum(dim=-1)
    elif mode == "rkl":
        kl_tok = (ps_all * (log_ps_all - log_pt_all)).sum(dim=-1)
    else:
        kl_tok = (pt_all * (log_pt_all - log_ps_all)).sum(dim=-1)
    kl_tok = kl_tok.clamp(min=0.0)
    if token_weights is not None:
        w = token_weights.float().detach()
        denom = w.sum().clamp_min(0.1 * float(w.numel()))
        return ((kl_tok * w).sum() / denom) * (t * t)
    return kl_tok.mean() * (t * t)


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


def infer_lora_config_from_adapter(adapter_path: Path | str) -> dict:
    """Read metadata or infer exact (lora_rank, expert_rank, per_pass_lora, n_passes) from safetensors."""
    from safetensors import safe_open
    with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if "lora_rank" in meta:
            return {
                "lora_rank": int(meta["lora_rank"]),
                "expert_rank": int(meta.get("expert_rank", 1)),
                "per_pass_lora": meta.get("per_pass_lora", "false").lower() == "true",
                "n_passes": int(meta.get("n_passes", 3)),
            }
        per_pass, n_passes, lora_rank, expert_rank = False, 3, None, 0
        for k in f.keys():
            sh = tuple(f.get_slice(k).get_shape())
            if k.endswith(".A") and ".moe.routers." not in k:
                if len(sh) == 3:
                    per_pass, n_passes = True, int(sh[0])
                    if lora_rank is None:
                        lora_rank = int(sh[1]) * n_passes
                elif len(sh) == 2:
                    lora_rank = int(sh[0])
            elif k.endswith("_A"):
                expert_rank = int(sh[2])
        return {"lora_rank": lora_rank or 1, "expert_rank": expert_rank, "per_pass_lora": per_pass, "n_passes": n_passes}


def save_lora_adapter(m: AureliusZeroLM, out_path: Path, meta: dict | None = None) -> int:
    sd = {k: v.detach().cpu() for k, v in m.state_dict().items() if k.endswith((".A", ".B", "_A", "_B"))}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    str_meta = {str(k): str(v) for k, v in (meta or {}).items()}
    save_file(sd, str(out_path), metadata=str_meta if str_meta else None)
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

    # Verify union_topk_skewed_kl boundedness + split-backward identity + metadata roundtrip
    sl_t = torch.randn(2, 16, cfg.vocab_size, requires_grad=True)
    tl_t = torch.randn(2, 16, cfg.vocab_size)
    tl_t[:, :, 0] = -40.0
    w_g = compute_opd_gate(sl_t, tl_t, targets=tgt[:, :16], tau_h=0.5, use_adv_mask=True)
    sk_kl = union_topk_skewed_kl(sl_t, tl_t, topk=64, mode="skewed_rkl", skew_alpha=0.1, token_weights=w_g)
    assert torch.isfinite(sk_kl) and float(sk_kl.item()) <= math.log(10.0) + 1e-4

    # Split Pass-3 -> Pass-1 backward identity check
    m_j = AureliusZeroLM(cfg).train()
    m_sp = AureliusZeroLM(cfg).train()
    attach_all_linear_lora(m_j, rank=16, expert_rank=1, per_pass_lora=True, n_passes=3)
    attach_all_linear_lora(m_sp, rank=16, expert_rank=1, per_pass_lora=True, n_passes=3)
    m_sp.load_state_dict(m_j.state_dict())
    with torch.no_grad():
        for mm in (m_j, m_sp):
            for n_p, p_p in mm.named_parameters():
                if p_p.requires_grad and (n_p.endswith(".B") or n_p.endswith("_B")):
                    p_p.fill_(0.02)
    lj3 = forward_logits(m_j, idx, n_passes=3).float()
    lj1 = forward_logits(m_j, idx, n_passes=1).float()
    lj_tot = F.cross_entropy(lj3.reshape(-1, cfg.vocab_size), tgt.reshape(-1)) + 0.5 * F.cross_entropy(lj1.reshape(-1, cfg.vocab_size), tgt.reshape(-1)) + 0.1 * union_topk_skewed_kl(lj1, lj3, topk=64, mode="skewed_rkl")
    lj_tot.backward()
    ls3 = forward_logits(m_sp, idx, n_passes=3).float()
    F.cross_entropy(ls3.reshape(-1, cfg.vocab_size), tgt.reshape(-1)).backward()
    ls3_d = ls3.detach()
    ls1 = forward_logits(m_sp, idx, n_passes=1).float()
    (0.5 * F.cross_entropy(ls1.reshape(-1, cfg.vocab_size), tgt.reshape(-1)) + 0.1 * union_topk_skewed_kl(ls1, ls3_d, topk=64, mode="skewed_rkl")).backward()
    max_split_gdiff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for (_, p1), (_, p2) in zip(m_j.named_parameters(), m_sp.named_parameters())
        if p1.requires_grad and p1.grad is not None and p2.grad is not None
    )
    assert max_split_gdiff < 1e-5, f"Split backward mismatch: {max_split_gdiff}"

    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / "opd_lora.safetensors"
        n_keys = save_lora_adapter(m, ap, meta={"lora_rank": 16, "expert_rank": 1, "per_pass_lora": True, "n_passes": 3})
        loaded = load_file(str(ap))
        assert len(loaded) == n_keys and n_keys > 0
        assert any(k.endswith("w1_B") for k in loaded), "Missing BatchedLoRAExperts w1_B in saved adapter!"
        assert load_lora_adapter(m, ap) == n_keys
        inf_cfg = infer_lora_config_from_adapter(ap)
        assert inf_cfg == {"lora_rank": 16, "expert_rank": 1, "per_pass_lora": True, "n_passes": 3}, inf_cfg

    # Verify Mandate #3: LoRAMuon 2-step OPD update
    from lora_muon import LoRAMuon
    opt_lm = LoRAMuon(m_sp, lr=2e-2, momentum=0.9, gamma=0.0, max_spectral_norm=0.0, rank_norm_kl=False)
    for _ in range(2):
        opt_lm.zero_grad(set_to_none=True)
        lg_lm = forward_logits(m_sp, idx, n_passes=3).float()
        l_lm = F.cross_entropy(lg_lm.reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        assert torch.isfinite(l_lm)
        l_lm.backward()
        opt_lm.step()

    print(json.dumps({
        "STAGE3_OPD_SMOKE": "PASS",
        "wrapped_layers": n_wrapped,
        "per_pass_lora": True,
        "decoupled_topk_kl": round(float(kl_p1_p3.item()), 5),
        "skewed_rkl_bounded": round(float(sk_kl.item()), 5),
        "split_backward_max_gdiff": round(max_split_gdiff, 8),
        "lora_muon_final_loss": round(float(l_lm.item()), 4),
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
    ap.add_argument("--cepo-entropy-floor", type=float, default=0.0)
    ap.add_argument("--n-passes", type=int, default=2)
    ap.add_argument("--opd-mode", choices=("skewed_rkl", "jsd", "rkl", "fkl"), default="skewed_rkl")
    ap.add_argument("--opd-skew-alpha", type=float, default=0.1)
    ap.add_argument("--opd-gated", action="store_true", default=True)
    ap.add_argument("--no-opd-gated", dest="opd_gated", action="store_false")
    ap.add_argument("--opd-gate-tau", type=float, default=0.5)
    ap.add_argument("--opd-adv-mask", action="store_true", default=True)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--per-pass-lora", action="store_true")
    ap.add_argument("--ext-teacher-weight", type=float, default=0.0)
    ap.add_argument("--opt", choices=("adamw", "lora_muon"), default="adamw")
    ap.add_argument("--lora-muon-cap", type=float, default=0.0)
    ap.add_argument("--lora-muon-gamma", type=float, default=0.0)
    ap.add_argument("--lora-muon-momentum", type=float, default=0.9)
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
    attach_all_linear_lora(m, args.lora_rank, expert_rank=args.expert_rank, per_pass_lora=args.per_pass_lora, n_passes=args.n_passes)
    trainable = [p for p in m.parameters() if p.requires_grad]
    if args.opt == "lora_muon":
        from lora_muon import LoRAMuon
        opt = LoRAMuon(
            m,
            lr=args.lora_lr,
            momentum=args.lora_muon_momentum,
            max_spectral_norm=args.lora_muon_cap,
            gamma=args.lora_muon_gamma,
            rank_norm_kl=False,
        )
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lora_lr)
    arr = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    eff_seq = min(int(cfg.seq_len), max(16, int(args.seq_len)))
    stride = eff_seq + 1
    n = len(arr) // stride
    gacc = max(1, int(args.grad_accum))
    opd_mode = "rkl" if args.opd_reverse else args.opd_mode
    m.train()
    for step in range(args.steps):
        if step < args.warmup_steps:
            lr_mult = (step + 1) / max(1, args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_mult = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = args.lora_lr * lr_mult
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_kl = 0.0
        for ga in range(gacc):
            i = ((step * gacc + ga) * args.bs) % max(1, n - args.bs)
            b = torch.from_numpy(np.array(arr[i * stride : (i + args.bs) * stride], dtype=np.int64).reshape(args.bs, stride)).to(device)
            l_p3 = forward_logits(m, b[:, :-1], n_passes=args.n_passes, act_ckpt=args.act_ckpt).float()
            ce_p3 = F.cross_entropy(l_p3.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1), ignore_index=-100)
            (ce_p3 / float(gacc)).backward()
            l_p3_det = l_p3.detach()
            ce_p3_val = float(ce_p3.item())
            del l_p3, ce_p3

            l_p1 = forward_logits(m, b[:, :-1], n_passes=1, act_ckpt=args.act_ckpt).float()
            ce_p1 = F.cross_entropy(l_p1.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1), ignore_index=-100)
            w_gate = compute_opd_gate(l_p1, l_p3_det, targets=b[:, 1:], tau_h=args.opd_gate_tau, use_adv_mask=args.opd_adv_mask) if args.opd_gated else None
            kl_p1_p3 = union_topk_skewed_kl(
                l_p1, l_p3_det, topk=args.opd_topk, temp=args.opd_temp,
                mode=opd_mode, skew_alpha=args.opd_skew_alpha, token_weights=w_gate,
            )
            loss_p1 = (args.p1_weight * ce_p1 + args.opd_weight * kl_p1_p3) / float(gacc)
            if args.cepo_entropy_floor > 0.0:
                p_s1 = F.softmax(l_p1[:, :, : min(256, cfg.vocab_size)], dim=-1)
                ent_s1 = -(p_s1 * p_s1.clamp_min(1e-12).log()).sum(dim=-1).mean()
                loss_p1 = loss_p1 + (args.cepo_entropy_floor * F.relu(1.0 - ent_s1)) / float(gacc)
            loss_p1.backward()
            step_loss += (ce_p3_val / float(gacc)) + float(loss_p1.item())
            step_kl += float(kl_p1_p3.item()) / float(gacc)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if (step + 1) % 50 == 0:
            print(json.dumps({"step": step + 1, "loss": round(step_loss, 4), "kl": round(step_kl, 4), "lr_mult": round(lr_mult, 4)}), flush=True)
    n_keys = save_lora_adapter(
        m, args.out_adapter,
        meta={"lora_rank": args.lora_rank, "expert_rank": args.expert_rank, "per_pass_lora": args.per_pass_lora, "n_passes": 3},
    )
    print(json.dumps({"STAGE3_OPD_DONE": True, "adapter": str(args.out_adapter), "keys": n_keys, "opd_mode": opd_mode}))


if __name__ == "__main__":
    main()
