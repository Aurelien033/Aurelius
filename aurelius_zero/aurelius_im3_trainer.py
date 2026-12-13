#!/usr/bin/env python3
"""Aurelius-IM^3 post-training trainer utilities:
Pass-Embedding Expansion, D-Loop OPD, MOPD, GSPO+DAPO+Dr.GRPO, CISPO, R3, and strict Math/Format Verifiers."""
from __future__ import annotations

import argparse
import json
import math
import re
from fractions import Fraction
import torch
import torch.nn.functional as F


def expand_pass_embeddings(state_dict: dict[str, torch.Tensor], old_n_passes: int = 2, new_n_passes: int = 4) -> dict[str, torch.Tensor]:
    """Expand pass_emb, moe.routers.{k}, moe.router_bias, and split buffers from old_n_passes to new_n_passes."""
    out = dict(state_dict)
    for k, v in list(out.items()):
        if k.endswith("pass_emb.weight") and v.ndim == 2 and v.shape[0] == old_n_passes:
            pad = v.new_zeros((new_n_passes - old_n_passes, v.shape[1]))
            out[k] = torch.cat([v, pad], dim=0)
        elif (k.endswith("moe.router_bias") or ".moe.split_" in k) and v.ndim == 2 and v.shape[0] == old_n_passes:
            extra = v[-1:].expand(new_n_passes - old_n_passes, -1).clone()
            out[k] = torch.cat([v, extra], dim=0)
        elif f".moe.routers.{old_n_passes - 1}.weight" in k:
            for p_idx in range(old_n_passes, new_n_passes):
                nk = k.replace(f".moe.routers.{old_n_passes - 1}.weight", f".moe.routers.{p_idx}.weight")
                out[nk] = v.clone()
    return out


def d_loop_opd_loss(
    student_logits_p2: torch.Tensor,
    teacher_logits_p4: torch.Tensor,
    temp: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Distill Loop-4 teacher distribution into Loop-2 student via length-invariant per-token KL(teacher || student)."""
    p_t = F.softmax(teacher_logits_p4.detach() / temp, dim=-1)
    log_p_s = F.log_softmax(student_logits_p2 / temp, dim=-1)
    kl_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
    if mask is not None:
        m = mask.to(kl_tok.dtype)
        return ((kl_tok * m).sum() / m.sum().clamp_min(1.0)) * (temp ** 2)
    return kl_tok.mean() * (temp ** 2)


def mopd_loss(
    student_logits: torch.Tensor,
    teacher_logits_list: list[torch.Tensor],
    teacher_weights: list[float] | None = None,
    temp: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-teacher On-Policy Distillation (arXiv:2601.02780) with per-token normalization."""
    assert len(teacher_logits_list) >= 1, "Need at least 1 teacher"
    w = [1.0 / len(teacher_logits_list)] * len(teacher_logits_list) if teacher_weights is None else list(teacher_weights)
    w_sum = sum(w)
    w = [x / w_sum for x in w]
    p_mix = sum(wi * F.softmax(tl.detach() / temp, dim=-1) for wi, tl in zip(w, teacher_logits_list))
    log_p_s = F.log_softmax(student_logits / temp, dim=-1)
    kl_tok = F.kl_div(log_p_s, p_mix, reduction="none").sum(dim=-1)
    if mask is not None:
        m = mask.to(kl_tok.dtype)
        return ((kl_tok * m).sum() / m.sum().clamp_min(1.0)) * (temp ** 2)
    return kl_tok.mean() * (temp ** 2)


def gspo_dapo_drgrpo_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    eps_low: float = 3e-4,
    eps_high: float = 4e-4,
) -> torch.Tensor:
    """GSPO sequence-level ratio (arXiv:2507.18071) + Dr.GRPO unbiased advantages (detached ref/adv)."""
    logp_old_d = logp_old.detach()
    adv_d = advantages.detach()
    tok_counts = mask.sum(dim=-1).clamp_min(1.0)
    seq_log_ratio = ((logp_new - logp_old_d) * mask).sum(dim=-1) / tok_counts
    ratio = torch.exp(seq_log_ratio.clamp(-10.0, 10.0))
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    obj = torch.minimum(ratio * adv_d, clipped * adv_d)
    return -obj.mean()


def cispo_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    icepop_low: float = 0.5,
    icepop_high: float = 2.0,
) -> torch.Tensor:
    """CISPO (arXiv:2506.13585) + IcePop ratio-band filter: preserves gradients on clipped tokens."""
    logp_old_d = logp_old.detach()
    adv_d = advantages.detach()
    r = torch.exp((logp_new - logp_old_d).clamp(-10.0, 10.0))
    in_band = ((r >= icepop_low) & (r <= icepop_high)).to(mask.dtype)
    eff_mask = mask * in_band
    w = torch.clamp(r, 1.0 - eps_low, 1.0 + eps_high).detach()
    adv_exp = adv_d.unsqueeze(-1) if adv_d.ndim < logp_new.ndim else adv_d
    return -(w * logp_new * adv_exp * eff_mask).sum() / eff_mask.sum().clamp_min(1.0)


def r3_routing_replay_kl(
    router_logits_new: torch.Tensor,
    router_logits_old: torch.Tensor,
    pinned_expert_idx: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """R3 Rollout Routing Replay KL & top-1 agreement rate for MoE RLVR stability."""
    p_old = F.softmax(router_logits_old.detach().float(), dim=-1)
    log_p_new = F.log_softmax(router_logits_new.float(), dim=-1)
    kl = F.kl_div(log_p_new, p_old, reduction="batchmean")
    top1_new = router_logits_new.detach().argmax(dim=-1)
    agree = float((top1_new == pinned_expert_idx).float().mean().item())
    return kl, agree


def reverse_kl_opd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temp: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Thinking Machines OPD: mode-seeking token-level reverse-KL D_KL(P_student || P_teacher)."""
    p_s = F.softmax(student_logits.float() / temp, dim=-1)
    log_p_s = F.log_softmax(student_logits.float() / temp, dim=-1)
    log_p_t = F.log_softmax(teacher_logits.detach().float() / temp, dim=-1)
    kl_tok = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
    if mask is not None:
        m = mask.to(kl_tok.dtype)
        return ((kl_tok * m).sum() / m.sum().clamp_min(1.0)) * (temp ** 2)
    return kl_tok.mean() * (temp ** 2)


def opd_token_advantages(student_logp: torch.Tensor, teacher_logp: torch.Tensor) -> torch.Tensor:
    """Tinker-cookbook OPD token advantages: -(logp_student - logp_teacher)."""
    return -(student_logp.detach() - teacher_logp.detach())


def dh_loop_mopd_loss(
    student_logits_k2: torch.Tensor,
    teacher_logits_k4: torch.Tensor,
    teacher_logits_9b_aligned: torch.Tensor | None = None,
    w_k4: float = 0.6,
    w_9b: float = 0.4,
    use_reverse_kl: bool = True,
    temp: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dual-Horizon Loop-MOPD: Aurelius-Zero (K=4) + optional Aurelius-9B teacher -> K=2 student."""
    loss_fn = reverse_kl_opd_loss if use_reverse_kl else d_loop_opd_loss
    l_k4 = loss_fn(student_logits_k2, teacher_logits_k4, temp=temp, mask=mask)
    if teacher_logits_9b_aligned is None:
        return l_k4
    w_sum = max(1e-8, w_k4 + w_9b)
    l_9b = loss_fn(student_logits_k2, teacher_logits_9b_aligned, temp=temp, mask=mask)
    return (w_k4 / w_sum) * l_k4 + (w_9b / w_sum) * l_9b


def hybrid_opd_rlvr_loss(
    opd_loss: torch.Tensor,
    rlvr_loss: torch.Tensor,
    opd_weight: float = 0.85,
    rlvr_weight: float = 0.15,
) -> torch.Tensor:
    """Combine dense OPD supervision with sparse outcome RLVR."""
    return float(opd_weight) * opd_loss + float(rlvr_weight) * rlvr_loss


def bis_r3_routing_replay_loss(
    router_logits_new: torch.Tensor,
    router_logits_old: torch.Tensor,
    pinned_expert_idx: torch.Tensor,
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    mask: torch.Tensor,
    gspo_tol: float = 3e-4,
) -> tuple[torch.Tensor, float, float, bool]:
    """BIS-R3: R3 routing replay KL + GSPO-tolerance IS-ratio drift check."""
    r3_kl, agree = r3_routing_replay_kl(router_logits_new, router_logits_old, pinned_expert_idx)
    is_err = (torch.exp((logp_new.detach() - logp_old.detach()).clamp(-10.0, 10.0)) - 1.0).abs()
    max_is_err = float((is_err * mask.to(is_err.dtype)).max().item())
    return r3_kl, agree, max_is_err, (max_is_err <= float(gspo_tol))


class LoRALinear(torch.nn.Module):
    """All-linear LoRA adapter with optional effort-conditioned gating (EC-LoRA-Loop)."""
    def __init__(self, base: torch.nn.Linear, rank: int = 16, alpha: float | None = None, effort_conditioned: bool = False):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha if alpha is not None else rank) / float(rank)
        self.lora_A = torch.nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype) * (1.0 / math.sqrt(rank)))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        self.effort_gate = torch.nn.Parameter(torch.ones(1, device=base.weight.device, dtype=torch.float32)) if effort_conditioned else None

    def forward(self, x: torch.Tensor, effort_scale: float = 1.0) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        if self.effort_gate is not None:
            delta = delta * (self.effort_gate.to(delta.dtype) * float(effort_scale))
        return out + delta


def apply_all_linear_lora(
    model: torch.nn.Module,
    rank: int = 16,
    alpha: float | None = None,
    lr_base: float = 3e-4,
    lora_lr_mult: float = 10.0,
    effort_conditioned: bool = False,
) -> tuple[torch.nn.Module, list[dict]]:
    """Replace all nn.Linear modules with LoRALinear and return 10x-LR optimizer param groups."""
    for name, mod in list(model.named_children()):
        if isinstance(mod, torch.nn.Linear):
            setattr(model, name, LoRALinear(mod, rank=rank, alpha=alpha, effort_conditioned=effort_conditioned))
        else:
            apply_all_linear_lora(mod, rank=rank, alpha=alpha, lr_base=lr_base, lora_lr_mult=lora_lr_mult, effort_conditioned=effort_conditioned)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    return model, [{"params": lora_params, "lr": float(lr_base) * float(lora_lr_mult)}]


def lora_bit_capacity_report(n_trainable_params: int, dataset_bits: float) -> dict:
    """Thinking Machines LoRA Without Regret ~2 bits/param capacity check."""
    cap_bits = 2.0 * float(n_trainable_params)
    return {
        "trainable_params": int(n_trainable_params),
        "capacity_bits": cap_bits,
        "dataset_bits": float(dataset_bits),
        "headroom_x": round(cap_bits / max(1.0, float(dataset_bits)), 2),
        "lossless": cap_bits >= float(dataset_bits),
    }


class DFlareLoopDrafter(torch.nn.Module):
    """Inkling-2-Mini-style 3-layer DFlare block-parallel drafter + Rank-256 RNN Markov Head."""
    def __init__(self, d_model: int = 2048, vocab_size: int = 32768, block_size: int = 8, n_taps: int = 4, markov_rank: int = 256):
        super().__init__()
        self.block_size = int(block_size)
        self.fuse_weight = torch.nn.Parameter(torch.eye(n_taps))
        self.dflare_norm = torch.nn.RMSNorm(d_model)
        self.mask_embed = torch.nn.Parameter(torch.randn(d_model) * 0.02)
        self.ctx_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.rnn_proj = torch.nn.Linear(d_model * 2, markov_rank)
        self.hidden_out = torch.nn.Linear(markov_rank, d_model)
        self.markov_w1 = torch.nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, depth_states_4: torch.Tensor, prev_hidden: torch.Tensor | None = None) -> torch.Tensor:
        """depth_states_4: [B, 4, T, D] -> draft logits [B, block_size, V]."""
        B, _, T, D = depth_states_4.shape
        fused = torch.einsum("ij,bjtd->bitd", self.fuse_weight, depth_states_4).mean(dim=1)
        ctx = self.ctx_proj(self.dflare_norm(fused[:, -1:, :])).expand(B, self.block_size, D)
        draft_h = ctx + self.mask_embed.view(1, 1, D)
        h_prev = torch.zeros_like(draft_h) if prev_hidden is None else prev_hidden
        rnn_h = torch.tanh(self.rnn_proj(torch.cat([draft_h, h_prev], dim=-1)))
        out_h = draft_h + self.hidden_out(rnn_h)
        return self.markov_w1(out_h)


def _extract_all_boxed(text: str) -> list[str]:
    out: list[str] = []
    i = 0
    pat = "\\boxed{"
    while True:
        idx = text.find(pat, i)
        if idx == -1:
            break
        j = idx + len(pat)
        depth = 1
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            out.append(text[idx + len(pat) : j - 1].strip())
        i = j
    return out


def extract_boxed_answer(text: str) -> str:
    """Extract final answer strictly after </think> if think tags are present; reject multiple distinct boxed."""
    if "<|think|>" in text or "</think>" in text:
        if "</think>" not in text:
            return ""
        text = text.split("</think>")[-1].strip()
    boxed = _extract_all_boxed(text)
    if boxed:
        uniq = {b.strip() for b in boxed if b.strip()}
        return boxed[-1].strip() if len(uniq) == 1 else ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _parse_num(s: str) -> tuple[Fraction | float | None, bool]:
    """Parse strict integer, TeX \\frac{a}{b}, or float. Returns (value, is_exact_int)."""
    s = s.strip()
    if not s or "$" in s or " " in s:
        return None, False
    m_frac = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m_frac:
        neg, num, den = m_frac.group(1), int(m_frac.group(2)), int(m_frac.group(3))
        if den == 0:
            return None, False
        val = Fraction(-num if neg else num, den)
        return val, (val.denominator == 1)
    if "," in s:
        if not re.fullmatch(r"-?\d{1,3}(,\d{3})*", s):
            return None, False
        s = s.replace(",", "")
    if re.fullmatch(r"-?\d+", s):
        return Fraction(int(s), 1), True
    if re.fullmatch(r"-?\d+/-?\d+", s):
        a, b = s.split("/")
        if int(b) == 0:
            return None, False
        val = Fraction(int(a), int(b))
        return val, (val.denominator == 1)
    if re.fullmatch(r"-?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", s):
        return Fraction(s), False
    return None, False


def verify_math_answer(pred_text: str, gold_answer: str) -> float:
    """Strict math verifier: 1.0 on exact match, 0.0 otherwise."""
    pred = extract_boxed_answer(pred_text)
    gold = gold_answer.strip()
    if not pred or not gold:
        return 0.0
    if pred == gold:
        return 1.0
    pv, p_int = _parse_num(pred)
    gv, g_int = _parse_num(gold)
    if pv is None or gv is None:
        return 0.0
    if p_int and g_int:
        return 1.0 if pv == gv else 0.0
    return 1.0 if abs(float(pv) - float(gv)) <= 1e-9 * max(1.0, abs(float(gv))) else 0.0


def compute_format_reward(text: str, min_think_chars: int = 20) -> float:
    """Reward well-formed <|think|> ... </think> followed by a non-empty final answer."""
    m = re.search(r"<\|think\|>(.*?)</think>(.+)$", text, flags=re.DOTALL)
    if not m:
        return 0.0
    think_body, final_ans = m.group(1).strip(), m.group(2).strip()
    return 1.0 if len(think_body) >= min_think_chars and len(final_ans) > 0 else 0.0


def compute_drgrpo_advantages(rewards: torch.Tensor, drop_zero_var: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Dr.GRPO unbiased group-centered advantages (no std division) + DAPO dynamic-sampling keep_mask."""
    adv = rewards.float() - rewards.float().mean(dim=-1, keepdim=True)
    if drop_zero_var:
        keep_mask = rewards.float().var(dim=-1, unbiased=False) > 1e-8
    else:
        keep_mask = torch.ones(rewards.shape[:-1], dtype=torch.bool, device=rewards.device)
    return adv, keep_mask


def w2s_binary_logconf_loss(
    student_logits: torch.Tensor,
    weak_probs: torch.Tensor,
    step_frac: float,
    aux_coef: float = 0.5,
    warmup_frac: float = 0.2,
) -> torch.Tensor:
    """OpenAI weak-to-strong quantile-calibrated logconf_loss_fn (arXiv:2312.09390)."""
    z = student_logits.float().reshape(-1)
    p1 = torch.sigmoid(z)
    p0 = 1.0 - p1
    w1 = weak_probs.float().reshape(-1).clamp(1e-6, 1.0 - 1e-6)
    c = float(aux_coef) * min(1.0, max(0.0, float(step_frac)) / max(1e-6, float(warmup_frac)))
    t_thresh = torch.quantile(p0.detach(), w1.mean().clamp(0.0, 1.0))
    hard_1 = (p0.detach() < t_thresh).float()
    target_1 = (1.0 - c) * w1 + c * hard_1
    return F.binary_cross_entropy_with_logits(z, target_1)


def w2s_token_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    step_frac: float,
    aux_coef: float = 0.5,
    warmup_frac: float = 0.2,
    conf_thresh: float = 0.5,
    temp: float = 1.0,
) -> torch.Tensor:
    """Confidence-gated token-level distillation for Aurelius-9B -> Zero & Loop-4 -> Loop-2."""
    t = max(1e-4, float(temp))
    s_lp = F.log_softmax(student_logits.float() / t, dim=-1)
    s_p = s_lp.exp()
    t_p = F.softmax(teacher_logits.detach().float() / t, dim=-1)
    kl = F.kl_div(s_lp, t_p, reduction="none").sum(dim=-1) * (t * t)
    y_hat = s_p.detach().argmax(dim=-1)
    ce_hard = F.nll_loss(s_lp.reshape(-1, s_lp.shape[-1]), y_hat.reshape(-1), reduction="none").reshape(y_hat.shape)
    c = float(aux_coef) * min(1.0, max(0.0, float(step_frac)) / max(1e-6, float(warmup_frac)))
    gate = (s_p.detach().max(dim=-1).values > float(conf_thresh)).float()
    w = c * gate
    return ((1.0 - w) * kl + w * ce_hard).mean()


class PSRReLUSteer(torch.nn.Module):
    """Anthropic constitutional-adapters all-layer zero-init ReLU Steer (arXiv:2605.03907)."""

    def __init__(self, n_layers: int, d_model: int, scale: float = 1.0):
        super().__init__()
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.scale = float(scale)
        self.w = torch.nn.Parameter(torch.zeros(self.n_layers, self.d_model))
        self.b = torch.nn.Parameter(torch.ones(self.n_layers))
        self.d = torch.nn.Parameter(torch.zeros(self.n_layers, self.d_model))

    def forward(self, h: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        gate = F.relu((h.float() * self.w[layer_idx]).sum(dim=-1, keepdim=True) + self.b[layer_idx])
        delta = self.scale * gate * self.d[layer_idx]
        return (h.float() + delta).to(h.dtype), gate.squeeze(-1)

    @staticmethod
    def anti_dead_gate_loss(gates: list[torch.Tensor], coef: float = 0.1) -> torch.Tensor:
        if not gates:
            return torch.tensor(0.0)
        tot = sum(F.relu(1.0 - g.float().sum(dim=-1)).mean() for g in gates)
        return float(coef) * tot


def alpha_kl_steering_ridge(
    H_target: torch.Tensor,
    H_benign: torch.Tensor,
    s_benign: torch.Tensor,
    kl_budget: float = 0.01,
    alpha: float = 1e-2,
) -> tuple[torch.Tensor, float, float]:
    """Closed-form AlphaKL Fisher-KL constrained ridge steering vector."""
    Hm = H_target.float()
    Hb = H_benign.float()
    sb = s_benign.float().reshape(-1, 1)
    n_b, d = Hb.shape
    M_b = (Hb * sb).T @ Hb
    HmT_Hm = Hm.T @ Hm
    rhs = Hm.sum(dim=0)
    eye = torch.eye(d, dtype=torch.float32, device=Hm.device)
    lo, hi = 1e-4, 1e6
    w_best = None
    kl_best = float("inf")
    beta_best = hi
    for _ in range(36):
        mid = math.sqrt(lo * hi)
        A = HmT_Hm + mid * M_b + float(alpha) * eye
        w = torch.linalg.solve(A, rhs)
        kl = float((0.5 * (w @ (M_b @ w)) / max(1, n_b)).item())
        if kl > kl_budget:
            lo = mid
        else:
            hi = mid
            w_best = w
            kl_best = kl
            beta_best = mid
    if w_best is None:
        w_best = torch.linalg.solve(HmT_Hm + hi * M_b + float(alpha) * eye, rhs)
        kl_best = float((0.5 * (w_best @ (M_b @ w_best)) / max(1, n_b)).item())
        beta_best = hi
    return w_best, float(beta_best), float(kl_best)


def run_self_test() -> None:
    sd = {
        "blocks.2.pass_emb.weight": torch.randn(2, 64),
        "blocks.2.moe.routers.0.weight": torch.randn(4, 64),
        "blocks.2.moe.routers.1.weight": torch.randn(4, 64),
        "blocks.2.moe.router_bias": torch.randn(2, 4),
        "emb.weight": torch.randn(128, 64),
    }
    sd4 = expand_pass_embeddings(sd, 2, 4)
    assert sd4["blocks.2.pass_emb.weight"].shape == (4, 64)
    assert sd4["blocks.2.moe.routers.3.weight"].shape == (4, 64)
    assert sd4["blocks.2.moe.router_bias"].shape == (4, 4)
    assert torch.all(sd4["blocks.2.pass_emb.weight"][2:] == 0.0)

    # Length-invariant OPD loss
    s4 = torch.randn(2, 4, 32, requires_grad=True)
    t4 = torch.randn(2, 4, 32)
    s64 = s4.detach().repeat(1, 16, 1).requires_grad_(True)
    t64 = t4.repeat(1, 16, 1)
    opd4 = d_loop_opd_loss(s4, t4)
    opd64 = d_loop_opd_loss(s64, t64)
    assert abs(float(opd4.item()) - float(opd64.item())) < 1e-5, f"OPD scaled with seq len: {opd4.item()} vs {opd64.item()}"
    opd4.backward()
    assert s4.grad is not None

    # MOPD + CISPO + GSPO + R3
    mopd = mopd_loss(s4, [t4, t4])
    assert torch.isfinite(mopd)
    lp_new = torch.randn(4, 12, requires_grad=True)
    lp_old = torch.randn(4, 12, requires_grad=True)
    adv = torch.tensor([1.0, -0.5, 0.25, -0.75], requires_grad=True)
    msk = torch.ones(4, 12)
    rl = gspo_dapo_drgrpo_loss(lp_new, lp_old, adv, msk)
    rl.backward()
    assert torch.isfinite(rl) and lp_new.grad is not None and lp_old.grad is None and adv.grad is None
    cl = cispo_loss(lp_new, lp_old, adv, msk)
    cl.backward()
    assert torch.isfinite(cl)
    r_kl, r_ag = r3_routing_replay_kl(torch.randn(8, 4, requires_grad=True), torch.randn(8, 4), torch.zeros(8, dtype=torch.long))
    assert torch.isfinite(r_kl) and 0.0 <= r_ag <= 1.0

    # Strict math verifier edge cases (Codex 18/36 FP audit)
    assert verify_math_answer("Therefore \\boxed{1/2}", "0.5") == 1.0
    assert verify_math_answer("Answer: \\boxed{\\frac{3}{4}}", "0.75") == 1.0
    assert verify_math_answer("Answer: \\boxed{-\\frac{3}{4}}", "-0.75") == 1.0
    assert verify_math_answer("Answer: \\boxed{17 and 42}", "42") == 0.0
    assert verify_math_answer("Answer: \\boxed{42 42}", "42") == 0.0
    assert verify_math_answer("Answer: \\boxed{4,2}", "42") == 0.0
    assert verify_math_answer("Answer: \\boxed{1000000001}", "1000000000") == 0.0
    assert verify_math_answer("<|think|>\\boxed{42}", "42") == 0.0
    assert verify_math_answer("\\boxed{41} or \\boxed{42}", "42") == 0.0

    # W2S logconf + token distill + PSRReLUSteer + AlphaKL ridge
    s_bin = torch.randn(32, requires_grad=True)
    w_bin = torch.sigmoid(torch.randn(32))
    l_w2s = w2s_binary_logconf_loss(s_bin, w_bin, step_frac=0.1)
    l_w2s.backward()
    assert torch.isfinite(l_w2s) and s_bin.grad is not None

    s_tok = torch.randn(2, 6, 32, requires_grad=True)
    t_tok = torch.randn(2, 6, 32)
    l_tok = w2s_token_distill_loss(s_tok, t_tok, step_frac=0.2)
    l_tok.backward()
    assert torch.isfinite(l_tok) and s_tok.grad is not None

    psr = PSRReLUSteer(n_layers=4, d_model=16)
    h_in = torch.randn(2, 5, 16)
    h_out, g_out = psr(h_in, layer_idx=0)
    assert torch.allclose(h_out, h_in, atol=1e-7), "PSRReLUSteer must be exact zero-init at step 0"
    assert torch.isfinite(PSRReLUSteer.anti_dead_gate_loss([g_out]))

    w_kl, beta_kl, ach_kl = alpha_kl_steering_ridge(torch.randn(16, 12), torch.randn(24, 12), torch.rand(24) + 0.1, kl_budget=0.01)
    assert torch.isfinite(w_kl).all() and ach_kl <= 0.01 + 1e-6, f"AlphaKL exceeded budget: {ach_kl}"

    # Phase B: reverse-KL OPD, DH-Loop-MOPD, BIS-R3, All-Linear LoRA (10x LR), DFlareLoopDrafter
    s_rev = torch.randn(2, 8, 32, requires_grad=True)
    t_k4 = torch.randn(2, 8, 32)
    t_9b = torch.randn(2, 8, 32)
    l_rev = dh_loop_mopd_loss(s_rev, t_k4, t_9b)
    l_hyb = hybrid_opd_rlvr_loss(l_rev, rl.detach())
    l_hyb.backward()
    assert torch.isfinite(l_hyb) and s_rev.grad is not None

    bis_kl, bis_ag, bis_is, bis_ok = bis_r3_routing_replay_loss(
        torch.randn(8, 4, requires_grad=True), torch.randn(8, 4), torch.zeros(8, dtype=torch.long),
        lp_old, lp_old, torch.ones_like(lp_old)
    )
    assert bis_ok and bis_is == 0.0

    tiny_mlp = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Linear(32, 16))
    tiny_mlp, lora_pg = apply_all_linear_lora(tiny_mlp, rank=4, lr_base=3e-4, lora_lr_mult=10.0, effort_conditioned=True)
    assert abs(lora_pg[0]["lr"] - 3e-3) < 1e-9 and lora_bit_capacity_report(sum(p.numel() for p in lora_pg[0]["params"]), 500.0)["lossless"]
    tiny_mlp(torch.randn(2, 16)).sum().backward()

    drafter = DFlareLoopDrafter(d_model=32, vocab_size=64, block_size=8, n_taps=4, markov_rank=16)
    d_logits = drafter(torch.randn(2, 4, 5, 32))
    assert d_logits.shape == (2, 8, 64)
    d_logits.sum().backward()

    print(json.dumps({"IM3_SELF_TEST": "PASS", "opd4": round(opd4.item(), 4), "opd64": round(opd64.item(), 4), "cispo": round(cl.item(), 4), "alpha_kl": round(ach_kl, 6), "dh_mopd": round(l_rev.item(), 4)}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
