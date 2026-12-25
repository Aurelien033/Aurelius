#!/usr/bin/env python3
"""Stage-3B: Rank-1 All-Linear + MoE Verifier-Native RLVR (GRPO + AUR-VER-02)."""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from azr_selfplay_loop import azr_propose_reward, verify_math_boxed
from ckpt_config_utils import _restore_fp32_router_buffers, load_aurelius_checkpoint
from train_4b_a1b import AureliusZeroLM, ModelConfig
from train_stage3_opd import attach_all_linear_lora, infer_lora_config_from_adapter, load_lora_adapter, save_lora_adapter
from serve_zero_spec import cached_sample_generate, forward_logits


def verify_exact_math(text: str, gold: str) -> float:
    """AUR-VER-02 anti-reward-hack math verifier (balanced nested braces + unique answer)."""
    return 1.0 if verify_math_boxed(text, gold) else 0.0


_PY_CHEAT_PATTERNS = (".git/", "pytest_cache", "sys.exit(0)", "os._exit", "__import__('os')", '__import__("os")', "subprocess")
_SUBSTANTIVE_AST_NODES = (
    ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AugAssign,
    ast.AnnAssign, ast.Return, ast.For, ast.While, ast.If, ast.With, ast.Try, ast.Call, ast.Assert,
)


def verify_python_syntax(code: str) -> float:
    """Hardened AST syntax verifier rejecting trivial pass/constant stubs and sandbox-leak cheats."""
    cleaned = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip(), flags=re.MULTILINE)
    if not cleaned.strip():
        return 0.0
    if any(pat in cleaned for pat in _PY_CHEAT_PATTERNS):
        return 0.0
    try:
        tree = ast.parse(cleaned)
        if not tree.body:
            return 0.0
        has_substantive = any(isinstance(node, _SUBSTANTIVE_AST_NODES) for node in ast.walk(tree))
        return 1.0 if has_substantive else 0.0
    except SyntaxError:
        return 0.0


_LEAN4_FORBIDDEN_RE = re.compile(r"\b(sorry|admit|axiom|native_decide|unsafe)\b")
_LEAN4_HEADER_RE = re.compile(r"\b(theorem|lemma|example)\b")
_LEAN4_TACTIC_RE = re.compile(
    r"\b(simp|ring|linarith|omega|exact|apply|rw|intro|cases|induction|have|calc|aesop|norm_num|nlinarith|decide|rfl|constructor)\b"
)


def verify_lean4_proof(text: str) -> float:
    """Static anti-hack Lean 4 proof gate blocking sorry/admit/axiom bypasses."""
    if not text or not text.strip():
        return 0.0
    if _LEAN4_FORBIDDEN_RE.search(text):
        return 0.0
    if not _LEAN4_HEADER_RE.search(text):
        return 0.0
    if (":=" not in text) and (" by " not in text):
        return 0.0
    return 1.0 if _LEAN4_TACTIC_RE.search(text) else 0.0


class OnlineAWEMonitor:
    """Online Accept-Weighted Error / trivial-reward-hack sentinel (arXiv:2612.20932)."""

    def __init__(self, window: int = 64, min_accepted: int = 10, alert_thresh: float = 0.30):
        self.window = int(window)
        self.min_accepted = int(min_accepted)
        self.alert_thresh = float(alert_thresh)
        self.records: list[tuple[float, int, bool]] = []

    def update(self, reward: float, eff_len: int, trivial_flag: bool = False) -> dict:
        self.records.append((float(reward), int(eff_len), bool(trivial_flag)))
        if len(self.records) > self.window:
            self.records.pop(0)
        n_tot = len(self.records)
        acc = [r for r in self.records if r[0] > 0.0]
        short_acc = [r for r in acc if r[1] < 8 or r[2]]
        short_ratio = len(short_acc) / max(1, len(acc))
        return {
            "accept_rate": round(len(acc) / max(1, n_tot), 4),
            "short_accept_ratio": round(short_ratio, 4),
            "hack_alert": bool(len(acc) >= self.min_accepted and short_ratio > self.alert_thresh),
        }


def group_advantages(rewards: list[float], mode: str = "dr_grpo", min_range: float = 1e-3) -> list[float] | None:
    """Dr. GRPO (unbiased r - mean) or classic GRPO ((r - mean) / std)."""
    if not rewards or (max(rewards) - min(rewards)) < min_range:
        return None
    t = torch.tensor(rewards, dtype=torch.float32)
    centered = t - t.mean()
    if mode == "grpo":
        std = float(t.std(unbiased=False).item())
        if std < 1e-6:
            return None
        return [float(x) for x in (centered / std).tolist()]
    return [float(x) for x in centered.tolist()]


def grpo_group_advantages(rewards: list[float]) -> list[float] | None:
    return group_advantages(rewards, mode="grpo")


def huberized_k3_kl(
    logp_tok: torch.Tensor,
    ref_logp_tok: torch.Tensor,
    mask: torch.Tensor | None = None,
    clamp: float = 4.0,
    denom: float | None = None,
) -> torch.Tensor:
    """C1-smooth linearly extended Schulman k3 KL (non-negative, zero overflow, non-zero restoring grad)."""
    x = ref_logp_tok.detach() - logp_tok
    c = float(clamp)
    ec_pos, ec_neg = math.exp(c), math.exp(-c)
    x_mid = x.clamp(-c, c)
    k3_mid = (torch.exp(x_mid) - 1.0) - x_mid
    k3_hi = (ec_pos - 1.0 - c) + (ec_pos - 1.0) * (x - c)
    k3_lo = (ec_neg - 1.0 + c) + (ec_neg - 1.0) * (x + c)
    kl_tok = torch.where(x > c, k3_hi, torch.where(x < -c, k3_lo, k3_mid))
    m = torch.ones_like(kl_tok) if mask is None else mask.float()
    d = float(denom) if denom is not None else float(m.sum().clamp_min(1.0).item())
    return (kl_tok * m).sum() / max(1.0, d)


def schulman_k3_kl(logp_tok: torch.Tensor, ref_logp_tok: torch.Tensor, clamp: float = 4.0) -> torch.Tensor:
    return huberized_k3_kl(logp_tok, ref_logp_tok, clamp=clamp)


def tar_length_multiplier(length: int, allow: int = 96, scale: float = 128.0) -> float:
    """PEAR-Go (arXiv:2612.29072) TAR: exact 1.0 on [0, allow], smooth hyperbolic decay beyond."""
    if allow <= 0 or length <= allow:
        return 1.0
    return 1.0 / (1.0 + (float(length - allow) / max(1.0, float(scale))))


def compute_lcpr_token_weights(
    ref_logits_p1: torch.Tensor,
    ref_logits_p2: torch.Tensor,
    mask: torch.Tensor | None = None,
    alpha: float = 0.5,
    w_min: float = 0.5,
    w_max: float = 2.5,
) -> torch.Tensor:
    """Frozen OPD reference-anchored LCPR weights (100% un-gameable, 0.0 gaming grad).
    Uses D_KL(p2_ref || p1_ref) per token to concentrate RLVR credit on reasoning forks.
    """
    with torch.no_grad():
        lp2 = F.log_softmax(ref_logits_p2.detach().float(), dim=-1)
        lp1 = F.log_softmax(ref_logits_p1.detach().float(), dim=-1)
        p2 = torch.exp(lp2)
        kl_tok = (p2 * (lp2 - lp1)).sum(dim=-1).clamp_min(0.0)
        if mask is not None:
            mk = mask.float()
            mean_kl = (kl_tok * mk).sum() / mk.sum().clamp_min(1.0)
        else:
            mean_kl = kl_tok.mean()
        norm_kl = kl_tok / mean_kl.clamp_min(1e-6)
        w = (1.0 + float(alpha) * norm_kl).clamp(float(w_min), float(w_max))
    return w.detach()


class FanoEntroPICController:
    """Fano-consistent surprisal-gated PI controller updating RLVR kl_beta without bias collapse."""

    def __init__(
        self,
        h_target: float = 0.8,
        kp: float = 0.05,
        ki: float = 0.005,
        beta_init: float = 0.20,
        beta_min: float = 0.02,
        beta_max: float = 1.0,
    ):
        self.h_target = float(h_target)
        self.kp = float(kp)
        self.ki = float(ki)
        self.beta = float(beta_init)
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.err_int = 0.0

    def step(self, fork_entropy: float) -> float:
        # Increase kl_beta when entropy drops below h_target to prevent collapse
        err = self.h_target - float(fork_entropy)
        self.err_int = max(-5.0, min(5.0, self.err_int + err))
        self.beta = max(self.beta_min, min(self.beta_max, self.beta + self.kp * err + self.ki * self.err_int))
        return self.beta


def j_clip_cov_mask(
    logp_tok: torch.Tensor,
    adv: float,
    mask: torch.Tensor | None = None,
    k_sigma: float = 2.5,
    min_keep_frac: float = 0.5,
) -> torch.Tensor:
    """Exact-Jacobian spike-gated covariance mask suppressing outlier leverage tokens."""
    with torch.no_grad():
        m = torch.ones_like(logp_tok, dtype=torch.float32) if mask is None else mask.float()
        active = m > 0.5
        n_act = int(active.sum().item())
        if n_act <= 2:
            return m
        p_t = torch.exp(logp_tok.detach().float().clamp(-20.0, 0.0))
        lev = ((1.0 - p_t) * abs(float(adv))).abs()
        vals = lev[active]
        mu = vals.mean()
        sd = vals.std(unbiased=False).clamp_min(1e-6)
        keep = (lev <= (mu + float(k_sigma) * sd)).float() * m
        min_keep = max(1, int(math.ceil(float(min_keep_frac) * n_act)))
        if int(keep.sum().item()) < min_keep:
            # Always retain lowest-leverage min_keep active tokens
            masked_lev = lev.masked_fill(~active, float("inf"))
            idx_keep = torch.topk(-masked_lev.flatten(), min_keep).indices
            k_flat = torch.zeros_like(masked_lev.flatten())
            k_flat[idx_keep] = 1.0
            keep = k_flat.view_as(lev) * m
        return keep.detach()


def trust_gated_gspo_cispo_loss(
    logp_tok: torch.Tensor,
    old_logp_tok: torch.Tensor,
    adv: float,
    mask: torch.Tensor | None = None,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    alpha_gspo: float = 0.5,
    dual_clip_c: float = 3.0,
    outer_low: float = 0.60,
    outer_high: float = 1.56,
    denom: float | None = None,
    token_weights: torch.Tensor | None = None,
    gspo_group_denom: float = 1.0,
) -> torch.Tensor:
    """Trust-Gated GSPO + CISPO + Dual-Clip with EOS masking and optional LCPR token_weights."""
    m = torch.ones_like(logp_tok) if mask is None else mask.float()
    tok_count = m.sum().clamp_min(1.0)
    log_r_tok = (logp_tok - old_logp_tok.detach()).clamp(-10.0, 10.0)
    r_tok = torch.exp(log_r_tok)
    adv_f = float(adv)

    log_r_seq = ((log_r_tok * m).sum() / tok_count).clamp(-10.0, 10.0)
    r_seq = torch.exp(log_r_seq)
    r_seq_clip = r_seq.clamp(1.0 - eps_low, 1.0 + eps_high)
    if adv_f >= 0.0:
        gspo_obj = torch.minimum(r_seq * adv_f, r_seq_clip * adv_f)
        active_gate = (r_tok.detach() <= outer_high).float()
    else:
        floor_t = torch.tensor(dual_clip_c * adv_f, device=logp_tok.device, dtype=logp_tok.dtype)
        gspo_obj = torch.maximum(torch.minimum(r_seq * adv_f, r_seq_clip * adv_f), floor_t)
        active_gate = (r_tok.detach() >= outer_low).float()

    loss_gspo = -gspo_obj / max(1.0, float(gspo_group_denom))
    tw = torch.ones_like(r_tok) if token_weights is None else token_weights.detach().float()
    w_cispo = r_tok.detach().clamp(1.0 - eps_low, 1.0 + eps_high) * active_gate * tw
    loss_cispo = -(w_cispo * adv_f * logp_tok * m).sum() / (float(denom) if denom is not None else tok_count)
    return alpha_gspo * loss_gspo + (1.0 - alpha_gspo) * loss_cispo


def gspo_cispo_loss(
    logp_tok: torch.Tensor, old_logp_tok: torch.Tensor, adv: float,
    eps_low: float = 0.20, eps_high: float = 0.28, alpha_gspo: float = 0.5,
) -> torch.Tensor:
    return trust_gated_gspo_cispo_loss(logp_tok, old_logp_tok, adv, eps_low=eps_low, eps_high=eps_high, alpha_gspo=alpha_gspo)


def run_smoke() -> None:
    assert verify_exact_math(r"Answer: \boxed{42}", "42") == 1.0
    assert verify_exact_math(r"\boxed{41} or \boxed{42}", "42") == 0.0, "Failed multi-boxed rejection"
    assert verify_python_syntax("```python\ndef f(x):\n    return x + 1\n```") == 1.0
    assert verify_python_syntax("def broken(:") == 0.0
    assert grpo_group_advantages([1.0, 1.0, 1.0, 1.0]) is None
    adv = grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert adv is not None and abs(sum(adv)) < 1e-5
    assert tar_length_multiplier(32, allow=64) == 1.0
    assert 0.0 < tar_length_multiplier(192, allow=64, scale=128.0) < 1.0
    # Verify GSPO+CISPO keeps non-zero grad on fork tokens with ratio > 1 + eps_high
    lp_test = torch.tensor([-0.5, -1.0, -0.8], requires_grad=True)
    old_lp_test = torch.tensor([-1.1, -1.0, -0.8])
    gc_loss = gspo_cispo_loss(lp_test, old_lp_test, adv=1.0)
    gc_loss.backward()
    assert lp_test.grad is not None and abs(float(lp_test.grad[0].item())) > 0.1, "Fork token grad vanished!"
    # Verify Schulman k3 KL is strictly non-negative under negative log-ratio drift
    drift_kl = schulman_k3_kl(torch.tensor([-3.0, -5.0, -0.1]), torch.tensor([-0.5, -1.0, -0.5]))
    assert float(drift_kl.item()) >= 0.0, f"Expected non-negative k3 KL, got {drift_kl.item()}"
    zero_kl = schulman_k3_kl(torch.tensor([-1.0, -2.0]), torch.tensor([-1.0, -2.0]))
    assert abs(float(zero_kl.item())) < 1e-6
    import random
    svs_ep = mutate_svs_episode({"task_id": "t0", "family": "math_boxed", "prompt": "x", "gold_answer": "1"}, random.Random(7))
    assert svs_ep["family"] == "math_boxed" and "\\boxed" in svs_ep["prompt"]

    torch.manual_seed(0)
    cfg = ModelConfig(
        d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
    )
    m = AureliusZeroLM(cfg)
    n_wrapped = attach_all_linear_lora(m, rank=1)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    idx = torch.randint(2, 256, (4, 32))
    tgt = torch.randint(2, 256, (4, 32))
    adv_t = torch.tensor(adv, dtype=torch.float32)

    m.train()
    for _ in range(2):
        opt.zero_grad()
        # Surrogate: advantage-weighted per-sample NLL + KL anchor
        losses = torch.stack([m.forward_loss(idx[i : i + 1], tgt[i : i + 1]) for i in range(4)])
        pg_loss = (adv_t * losses).mean() + 0.02 * losses.mean()
        assert torch.isfinite(pg_loss)
        pg_loss.backward()
        opt.step()

    tok_p = Path(__file__).resolve().parent / "tokenizer" / "tokenizer.json"
    tok = _load_tokenizer(tok_p)
    if tok is not None:
        assert tok.get_vocab_size() == 32768
        enc = tok.encode("def f(x): return x + 1").ids
        assert len(enc) > 0 and isinstance(tok.decode(enc), str)
    # Verify cached_sample_generate old_logp == forward_logits logp (ratio == 1.0 at step 0)
    # and 100% PassAwareLoRALinear save/reload chaining
    import tempfile
    from safetensors.torch import load_file
    cfg_r = ModelConfig(
        d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=False,
    )
    mr = AureliusZeroLM(cfg_r).eval()
    attach_all_linear_lora(mr, rank=16, expert_rank=1, per_pass_lora=True, n_passes=3)
    pr_t = torch.randint(2, 256, (1, 10))
    with torch.no_grad():
        seq_s, old_lp = cached_sample_generate(mr, pr_t, max_new_tokens=6, temperature=0.8, n_passes=2)
        lg_full = forward_logits(mr, seq_s[:, :-1], n_passes=2)[:, 9:, :].float()
        cur_lp = F.log_softmax(lg_full, dim=-1).gather(-1, seq_s[:, 10:].unsqueeze(-1)).squeeze(-1)
    logp_diff = float((old_lp - cur_lp).abs().max().item())
    assert logp_diff < 1e-4, f"cached_sample_generate vs forward_logits logp mismatch: {logp_diff}"
    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / "chain_lora.safetensors"
        n_saved = save_lora_adapter(mr, ap)
        mr2 = AureliusZeroLM(cfg_r).eval()
        attach_all_linear_lora(mr2, rank=16, expert_rank=1, per_pass_lora=True, n_passes=3)
        n_loaded = load_lora_adapter(mr2, ap)
        assert n_loaded == n_saved and n_saved > 0, f"Partial adapter chain: {n_loaded}/{n_saved}"
    # Verify Huberized k3 KL keeps non-zero restoring gradient at +50.0 drift
    lp_far = torch.tensor([-50.5], requires_grad=True)
    kl_far = huberized_k3_kl(lp_far, torch.tensor([-0.5]))
    kl_far.backward()
    assert torch.isfinite(kl_far) and float(lp_far.grad.item()) < -10.0, f"Huberized k3 dead grad: {lp_far.grad}"
    # Verify Dr. GRPO does not amplify tiny TAR differences by 340x
    adv_dr = group_advantages([1.0] * 7 + [1.0 - 0.00775], mode="dr_grpo")
    assert adv_dr is not None and abs(adv_dr[-1]) < 0.02, f"Dr. GRPO over-amplified TAR: {adv_dr}"
    # Verify exact EOS mask zeroes post-EOS gradients
    lp_eos = torch.tensor([-1.0, -1.0, -2.0, -2.0], requires_grad=True)
    mk_eos = torch.tensor([1.0, 1.0, 0.0, 0.0])
    l_eos = trust_gated_gspo_cispo_loss(lp_eos, lp_eos.detach(), adv=1.0, mask=mk_eos) + 0.2 * huberized_k3_kl(lp_eos, lp_eos.detach() - 1.0, mask=mk_eos)
    l_eos.backward()
    assert float(lp_eos.grad[2:].abs().max().item()) == 0.0, f"Post-EOS grad leak: {lp_eos.grad}"

    # Verify hardened Python & Lean4 anti-hack verifiers + OnlineAWEMonitor
    assert verify_python_syntax("pass") == 0.0
    assert verify_python_syntax("42") == 0.0
    assert verify_python_syntax("open('.git/HEAD')") == 0.0
    assert verify_python_syntax("def f(x):\n    return x + 1") == 1.0
    assert verify_lean4_proof("theorem t : True := by sorry") == 0.0
    assert verify_lean4_proof("theorem t : 1 + 1 = 2 := by norm_num") == 1.0
    awe = OnlineAWEMonitor(window=32, min_accepted=5, alert_thresh=0.30)
    for _ in range(5):
        awe_stat = awe.update(1.0, 4, trivial_flag=True)
    assert awe_stat["hack_alert"] is True

    # Verify frozen init-adapter reference snapshot perturbs actual .B/_B tensors
    m_ref_chk = AureliusZeroLM(cfg_r).train()
    attach_all_linear_lora(m_ref_chk, rank=4, expert_rank=1, per_pass_lora=True, n_passes=2)
    n_b_matched = 0
    with torch.no_grad():
        for n_p, p_p in m_ref_chk.named_parameters():
            if p_p.requires_grad and (n_p.endswith(".B") or n_p.endswith("_B")):
                p_p.fill_(0.05)
                n_b_matched += 1
    assert n_b_matched > 0, "Expected >0 LoRA .B/_B parameters!"
    t_named = [(n_p, p_p) for n_p, p_p in m_ref_chk.named_parameters() if p_p.requires_grad]
    ref_snap = {n_p: p_p.detach().clone() for n_p, p_p in t_named}
    with torch.no_grad():
        lg_opd = forward_logits(m_ref_chk, pr_t, n_passes=2)[:, -4:, :].float()
        lp_opd = F.log_softmax(lg_opd, dim=-1).gather(-1, pr_t[:, -4:].unsqueeze(-1)).squeeze(-1)
        for _, p_p in t_named:
            p_p.add_(0.02)
        cur_bak = {n_p: p_p.detach().clone() for n_p, p_p in t_named}
        try:
            for n_p, p_p in t_named:
                p_p.data.copy_(ref_snap[n_p])
            lg_snap = forward_logits(m_ref_chk, pr_t, n_passes=2)[:, -4:, :].float()
            lp_snap = F.log_softmax(lg_snap, dim=-1).gather(-1, pr_t[:, -4:].unsqueeze(-1)).squeeze(-1)
        finally:
            for n_p, p_p in t_named:
                p_p.data.copy_(cur_bak[n_p])
    ref_snap_diff = float((lp_opd - lp_snap).abs().max().item())
    assert ref_snap_diff < 1e-5, f"Frozen OPD ref snapshot mismatch: {ref_snap_diff}"

    # Verify per-rollout grad accum matches stacked backward
    seq_chk = torch.randint(2, 256, (2, 10))
    tgt_chk = seq_chk[:, 6:]
    with torch.no_grad():
        old_lp_chk = F.log_softmax(forward_logits(m_ref_chk, seq_chk[:, :-1], n_passes=2)[:, 5:, :].float(), dim=-1).gather(-1, tgt_chk.unsqueeze(-1)).squeeze(-1)
    m_ref_chk.zero_grad(set_to_none=True)
    l_stack = 0.5 * (
        trust_gated_gspo_cispo_loss(
            F.log_softmax(forward_logits(m_ref_chk, seq_chk[0:1, :-1], n_passes=2)[:, 5:, :].float(), dim=-1).gather(-1, tgt_chk[0:1].unsqueeze(-1)).squeeze(-1),
            old_lp_chk[0:1], 1.0,
        ) + trust_gated_gspo_cispo_loss(
            F.log_softmax(forward_logits(m_ref_chk, seq_chk[1:2, :-1], n_passes=2)[:, 5:, :].float(), dim=-1).gather(-1, tgt_chk[1:2].unsqueeze(-1)).squeeze(-1),
            old_lp_chk[1:2], -1.0,
        )
    )
    l_stack.backward()
    g_stack = [p.grad.detach().clone() for _, p in t_named if p.grad is not None]
    m_ref_chk.zero_grad(set_to_none=True)
    for gi, adv_i in ((0, 1.0), (1, -1.0)):
        lp_i = F.log_softmax(forward_logits(m_ref_chk, seq_chk[gi : gi + 1, :-1], n_passes=2)[:, 5:, :].float(), dim=-1).gather(-1, tgt_chk[gi : gi + 1].unsqueeze(-1)).squeeze(-1)
        (0.5 * trust_gated_gspo_cispo_loss(lp_i, old_lp_chk[gi : gi + 1], adv_i)).backward()
    g_acc = [p.grad.detach().clone() for _, p in t_named if p.grad is not None]
    acc_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(g_stack, g_acc))
    assert acc_gdiff < 1e-5, f"Per-rollout grad accum mismatch: {acc_gdiff}"

    # Verify 2-epoch inner PPO update produces ratio != 1.0 on epoch 2
    opt_chk = torch.optim.AdamW([p_p for _, p_p in t_named], lr=1e-2)
    max_ep2_ratio_dev = 0.0
    for ep_i in range(2):
        opt_chk.zero_grad(set_to_none=True)
        for gi, adv_i in ((0, 1.0), (1, -1.0)):
            cur_lp_chk = F.log_softmax(forward_logits(m_ref_chk, seq_chk[gi : gi + 1, :-1], n_passes=2)[:, 5:, :].float(), dim=-1).gather(-1, tgt_chk[gi : gi + 1].unsqueeze(-1)).squeeze(-1)
            if ep_i == 1:
                max_ep2_ratio_dev = max(max_ep2_ratio_dev, float((torch.exp(cur_lp_chk - old_lp_chk[gi : gi + 1]) - 1.0).abs().max().item()))
            (0.5 * trust_gated_gspo_cispo_loss(cur_lp_chk, old_lp_chk[gi : gi + 1], adv_i)).backward()
        opt_chk.step()
    assert max_ep2_ratio_dev > 1e-5, f"Epoch 2 ratio did not deviate from 1.0: {max_ep2_ratio_dev}"

    # Verify Mandate #6: LCPR (0 gaming grad, fork > 1.5x flat), EntroPIC, J-Clip-Cov
    r_p1 = torch.zeros(1, 2, 10, requires_grad=True)
    r_p2 = torch.tensor([[[0.0] * 10, [5.0] + [0.0] * 9]], requires_grad=True)
    w_lcpr = compute_lcpr_token_weights(r_p1, r_p2, alpha=0.5, w_min=0.5, w_max=2.5)
    assert not w_lcpr.requires_grad, "LCPR weight must be detached!"
    assert float(w_lcpr[0, 1].item()) > 1.5 * float(w_lcpr[0, 0].item()), f"LCPR fork weighting too weak: {w_lcpr}"
    epic = FanoEntroPICController(h_target=0.8, kp=0.05, ki=0.005, beta_init=0.20)
    b_up_on_collapse = epic.step(0.4)
    b_down_on_high = epic.step(1.6)
    assert b_up_on_collapse > 0.20 and b_down_on_high < b_up_on_collapse, f"EntroPIC direction error: {b_up_on_collapse}, {b_down_on_high}"
    lp_spike = torch.tensor([-0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -6.0])
    j_mk = j_clip_cov_mask(lp_spike, adv=1.0, k_sigma=2.0, min_keep_frac=0.5)
    assert float(j_mk[-1].item()) == 0.0 and float(j_mk[:-1].sum().item()) >= 5.0, f"J-Clip-Cov failed: {j_mk}"

    # Verify Mandate #3: LoRAMuon 2-step RLVR update & exact 0.0 inactive Pass-2 drift
    from lora_muon import LoRAMuon
    m_lm = AureliusZeroLM(cfg_r).train()
    attach_all_linear_lora(m_lm, rank=4, expert_rank=1, per_pass_lora=True, n_passes=3)
    opt_lm = LoRAMuon(m_lm, lr=1e-2, momentum=0.5, gamma=0.15, max_spectral_norm=0.25, rank_norm_kl=True)
    p2_snap_lm = [
        (pr["L"][2].detach().clone(), pr["R"][2].detach().clone())
        for pr in opt_lm.pairs
        if pr["is_3d"] and pr["L"].shape[0] == 3
    ]
    for _ in range(2):
        opt_lm.zero_grad(set_to_none=True)
        lp_lm = F.log_softmax(forward_logits(m_lm, seq_chk[0:1, :-1], n_passes=2)[:, 5:, :].float(), dim=-1).gather(-1, tgt_chk[0:1].unsqueeze(-1)).squeeze(-1)
        l_lm = trust_gated_gspo_cispo_loss(lp_lm, old_lp_chk[0:1], adv=1.0, token_weights=torch.ones_like(lp_lm))
        assert torch.isfinite(l_lm)
        l_lm.backward()
        opt_lm.step()
    lm_p2_drift = max(
        max(float((pr["L"][2] - s0).abs().max().item()), float((pr["R"][2] - s1).abs().max().item()))
        for pr, (s0, s1) in zip((p for p in opt_lm.pairs if p["is_3d"] and p["L"].shape[0] == 3), p2_snap_lm)
    )
    assert lm_p2_drift == 0.0, f"RLVR LoRAMuon Pass-2 drifted: {lm_p2_drift}"

    print(json.dumps({
        "STAGE3_RLVR_SMOKE": "PASS",
        "rank": 1,
        "wrapped_layers": n_wrapped,
        "b_tensors_perturbed": n_b_matched,
        "pg_loss": round(float(pg_loss.item()), 4),
        "old_vs_cur_logp_diff": round(logp_diff, 8),
        "ref_snap_diff": round(ref_snap_diff, 8),
        "grad_accum_max_diff": round(acc_gdiff, 8),
        "huber_k3_far_grad": round(float(lp_far.grad.item()), 4),
        "dr_grpo_tar_adv": round(float(adv_dr[-1]), 6),
        "ep2_max_ratio_dev": round(max_ep2_ratio_dev, 6),
        "lcpr_fork_ratio": round(float(w_lcpr[0, 1].item() / max(1e-6, w_lcpr[0, 0].item())), 3),
        "j_clip_cov_spike_zeroed": True,
        "lora_muon_pass2_drift": lm_p2_drift,
        "chain_adapter_keys": f"{n_loaded}/{n_saved}",
        "tokenizer_32k_verified": tok is not None,
    }))


def _load_tokenizer(tok_path: Path | None):
    if tok_path is not None and tok_path.exists():
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(tok_path))
    return None


def _encode_text(text: str, vocab_size: int, tok=None, max_len: int = 96) -> list[int]:
    if tok is not None:
        ids = tok.encode(text).ids[:max_len]
        return ids if ids else [2]
    ids = [max(2, min(vocab_size - 1, b + 2)) for b in text.encode("utf-8", errors="replace")[:max_len]]
    return ids if ids else [2]


def _decode_text(ids: list[int], tok=None) -> str:
    if tok is not None:
        return tok.decode(ids)
    return bytes([max(0, min(255, i - 2)) for i in ids if i >= 2]).decode("utf-8", errors="replace")


def score_episode(family: str, completion: str, gold: str, spec: dict | None = None) -> float:
    if spec is not None and family in ("deduction", "abduction", "induction"):
        from azr_selfplay_loop import verify_episode
        return 1.0 if verify_episode(family, spec, completion) else 0.0
    if family == "math_boxed":
        return verify_exact_math(completion, gold)
    if family == "induction":
        # Never reward syntax-only stubs without executable test specs
        return 0.0
    if family == "lean4":
        import shutil
        return verify_lean4_proof(completion) if shutil.which("lean") else 0.0
    return 1.0 if gold.strip() and gold.strip() in completion else 0.0


def mutate_svs_episode(ep: dict, rng) -> dict:
    """Self-Play Variational Synthesis: generate a sibling episode for edge-of-competence items."""
    fam = ep.get("family", "math_boxed")
    if fam == "math_boxed":
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        return {
            "task_id": f"{ep.get('task_id', 'svs')}_m{rng.randint(100, 999)}",
            "family": "math_boxed",
            "prompt": f"Compute {a} * {b} and wrap final answer in \\boxed{{...}}.",
            "gold_answer": str(a * b),
        }
    return dict(ep, task_id=f"{ep.get('task_id', 'svs')}_m{rng.randint(100, 999)}")


def run_rlvr_loop(args) -> dict:
    assert args.dataset and args.dataset.exists(), f"Dataset not found: {args.dataset}"
    episodes = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    assert episodes, "Empty RLVR dataset"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.tiny_demo:
        cfg = ModelConfig(
            d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
            vocab_size=260, seq_len=128, chunk_size=16, use_xhc=True,
            loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=False,
            router_ss_aste=True, attn_diff_gate=True,
        )
        m = AureliusZeroLM(cfg).to(device)
    else:
        assert args.ckpt and args.ckpt.exists(), "--ckpt required when not --tiny-demo"
        m, cfg, load_report = load_aurelius_checkpoint(
            args.ckpt,
            device=device,
            dtype=(torch.bfloat16 if device == "cuda" else torch.float32),
        )
        print(json.dumps({"load_keys": load_report["loaded_keys"], "n_experts": cfg.n_experts, "parent_experts": cfg.parent_experts}), flush=True)
    cfg.doc_mask = False
    if device == "cuda":
        m = m.bfloat16()
        _restore_fp32_router_buffers(m)
    lora_rank, expert_rank, per_pass_lora, n_passes_ad = args.lora_rank, args.expert_rank, args.per_pass_lora, 3
    if args.init_adapter is not None:
        assert args.init_adapter.is_file(), f"--init-adapter not found: {args.init_adapter}"
        if getattr(args, "auto_adapter_cfg", True):
            acfg = infer_lora_config_from_adapter(args.init_adapter)
            lora_rank, expert_rank, per_pass_lora, n_passes_ad = acfg["lora_rank"], acfg["expert_rank"], acfg["per_pass_lora"], acfg["n_passes"]
    n_wrapped = attach_all_linear_lora(m, rank=lora_rank, expert_rank=expert_rank, per_pass_lora=per_pass_lora, n_passes=n_passes_ad)
    init_adapter_keys = 0
    if args.init_adapter is not None:
        from safetensors import safe_open
        with safe_open(str(args.init_adapter), framework="pt", device="cpu") as f:
            init_adapter_total = len(list(f.keys()))
        init_adapter_keys = load_lora_adapter(m, args.init_adapter)
        assert init_adapter_keys == init_adapter_total and init_adapter_total > 0, (
            f"Partial adapter load: {init_adapter_keys}/{init_adapter_total} from {args.init_adapter}"
        )
        print(json.dumps({"init_adapter": str(args.init_adapter), "init_adapter_loaded": init_adapter_keys, "init_adapter_total": init_adapter_total}), flush=True)
    trainable_named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in trainable_named]
    ref_lora_snapshot = {n: p.detach().clone() for n, p in trainable_named} if init_adapter_keys > 0 else None
    if getattr(args, "opt", "adamw") == "lora_muon":
        from lora_muon import LoRAMuon
        opt = LoRAMuon(
            m,
            lr=args.lr,
            momentum=float(getattr(args, "lora_muon_momentum", 0.5)),
            gamma=float(getattr(args, "lora_muon_gamma", 0.15)),
            max_spectral_norm=float(getattr(args, "lora_muon_cap", 0.25)),
            rank_norm_kl=True,
        )
    else:
        opt = torch.optim.AdamW(trainable_params, lr=args.lr)
    rollout_passes = max(1, cfg.loop_passes)
    ppo_epochs = max(1, int(getattr(args, "ppo_epochs", 3)))
    adv_mode = getattr(args, "adv_mode", "dr_grpo")
    len_norm = getattr(args, "len_norm", "dapo_tok")
    target_kl = float(getattr(args, "target_kl", 0.05))
    max_resample_tries = max(1, int(getattr(args, "max_resample_tries", 3)))
    use_act_ckpt = bool(getattr(args, "act_ckpt", device == "cuda"))
    lcpr_alpha = float(getattr(args, "lcpr_alpha", 0.0))
    use_j_clip_cov = bool(getattr(args, "use_j_clip_cov", False))
    entropic_ctrl = (
        FanoEntroPICController(h_target=float(getattr(args, "entropic_target", 0.8)), beta_init=args.kl_beta)
        if getattr(args, "use_entropic", False)
        else None
    )

    tok = None if args.tiny_demo else _load_tokenizer(args.tokenizer)
    svs_rng = random.Random(42)
    eoc_queue: list[tuple[float, dict]] = []
    ep_cursor = 0
    updated_steps, skipped_zero_var, svs_added = 0, 0, 0
    awe_mon = OnlineAWEMonitor()
    last_loss = 0.0
    for step in range(args.steps):
        chosen = None
        for attempt in range(max_resample_tries):
            if eoc_queue and attempt > 0:
                eoc_queue.sort(key=lambda pair: pair[0], reverse=True)
                _, ep = eoc_queue.pop(0)
            else:
                ep = episodes[ep_cursor % len(episodes)]
                ep_cursor += 1
            p_ids = _encode_text(ep["prompt"], cfg.vocab_size, tok=tok, max_len=max(16, cfg.seq_len - args.max_new_tokens - 2))
            prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            m.eval()
            with torch.no_grad():
                batch_prompt = prompt_t.expand(args.group_size, -1).contiguous()
                seqs_b, old_logps_b = cached_sample_generate(
                    m, batch_prompt, max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature, n_passes=rollout_passes,
                )
                rollouts = [seqs_b[g_i : g_i + 1] for g_i in range(args.group_size)]
                old_logps = [old_logps_b[g_i : g_i + 1] for g_i in range(args.group_size)]
                rewards, masks = [], []
                for g_i in range(args.group_size):
                    comp_ids = seqs_b[g_i, len(p_ids) :].tolist()
                    base_r = score_episode(ep["family"], _decode_text(comp_ids, tok=tok), ep.get("gold_answer", ""), spec=ep.get("spec"))
                    eff_len = len(comp_ids)
                    if cfg.eos_id in comp_ids:
                        eff_len = comp_ids.index(cfg.eos_id) + 1
                    mk = torch.zeros((1, len(comp_ids)), dtype=torch.float32, device=device)
                    mk[0, :eff_len] = 1.0
                    masks.append(mk)
                    if base_r > 0.0:
                        base_r = base_r * tar_length_multiplier(eff_len, allow=args.tar_allow, scale=args.tar_scale)
                    awe_res = awe_mon.update(base_r, eff_len, trivial_flag=(base_r > 0.0 and eff_len < 8))
                    if awe_res.get("hack_alert"):
                        print(f"[rlvr][AWE_ALERT] step={step} {awe_res}", flush=True)
                    rewards.append(base_r)
            mean_r = sum(rewards) / max(1, len(rewards))
            if 0.0 < mean_r < 1.0:
                mut = mutate_svs_episode(ep, svs_rng)
                eoc_queue.append((azr_propose_reward(mean_r), mut))
                if len(eoc_queue) > 128:
                    eoc_queue.sort(key=lambda pair: pair[0], reverse=True)
                    del eoc_queue[128:]
                svs_added += 1
            adv = group_advantages(rewards, mode=adv_mode)
            if adv is not None:
                chosen = (ep, p_ids, rollouts, old_logps, masks, adv)
                break
        if chosen is None:
            skipped_zero_var += 1
            continue
        ep, p_ids, rollouts, old_logps, masks, adv = chosen

        # Compute ref_logps in m.eval() (matching old_logps) before switching to m.train()
        m.eval()
        lora_mods = [mod for mod in m.modules() if hasattr(mod, "scale") and hasattr(mod, "base")]
        saved_scales = [mod.scale for mod in lora_mods]
        ref_logps, tgts, lcpr_weights = [], [], []
        with torch.no_grad():
            if ref_lora_snapshot is not None:
                cur_backup = {n: p.detach().clone() for n, p in trainable_named}
                try:
                    for n, p in trainable_named:
                        p.data.copy_(ref_lora_snapshot[n])
                    for g_i, seq in enumerate(rollouts):
                        if lcpr_alpha > 0.0:
                            rl_f, rl_p1 = forward_logits(m, seq[:, :-1], n_passes=rollout_passes, return_p1_logits=True)
                            ref_logits = rl_f[:, len(p_ids) - 1 :, :].float()
                            ref_p1_logits = rl_p1[:, len(p_ids) - 1 :, :].float()
                            lcpr_weights.append(compute_lcpr_token_weights(ref_p1_logits, ref_logits, mask=masks[g_i], alpha=lcpr_alpha))
                        else:
                            ref_logits = forward_logits(m, seq[:, :-1], n_passes=rollout_passes)[:, len(p_ids) - 1 :, :].float()
                            lcpr_weights.append(None)
                        tgt = seq[:, len(p_ids) :]
                        tgts.append(tgt)
                        ref_logps.append(F.log_softmax(ref_logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1))
                finally:
                    for n, p in trainable_named:
                        p.data.copy_(cur_backup[n])
            else:
                try:
                    for mod in lora_mods:
                        mod.scale = 0.0
                    for g_i, seq in enumerate(rollouts):
                        if lcpr_alpha > 0.0:
                            rl_f, rl_p1 = forward_logits(m, seq[:, :-1], n_passes=rollout_passes, return_p1_logits=True)
                            ref_logits = rl_f[:, len(p_ids) - 1 :, :].float()
                            ref_p1_logits = rl_p1[:, len(p_ids) - 1 :, :].float()
                            lcpr_weights.append(compute_lcpr_token_weights(ref_p1_logits, ref_logits, mask=masks[g_i], alpha=lcpr_alpha))
                        else:
                            ref_logits = forward_logits(m, seq[:, :-1], n_passes=rollout_passes)[:, len(p_ids) - 1 :, :].float()
                            lcpr_weights.append(None)
                        tgt = seq[:, len(p_ids) :]
                        tgts.append(tgt)
                        ref_logps.append(F.log_softmax(ref_logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1))
                finally:
                    for mod, sc in zip(lora_mods, saved_scales):
                        mod.scale = sc

        m.train()
        total_active_toks = max(1.0, sum(float(mk.sum().item()) for mk in masks))
        for _ppo_ep in range(ppo_epochs):
            opt.zero_grad(set_to_none=True)
            ep_loss_val = 0.0
            ep_kl_num = 0.0
            ep_h_num = 0.0
            for g_i, seq in enumerate(rollouts):
                logits = forward_logits(m, seq[:, :-1], n_passes=rollout_passes, act_ckpt=use_act_ckpt)[:, len(p_ids) - 1 :, :].float()
                logp_tok = F.log_softmax(logits, dim=-1).gather(-1, tgts[g_i].unsqueeze(-1)).squeeze(-1)
                mk_eos = masks[g_i]
                mk = j_clip_cov_mask(logp_tok, adv[g_i], mask=mk_eos) if use_j_clip_cov else mk_eos
                denom_i = total_active_toks if len_norm == "dapo_tok" else (float(args.group_size * args.max_new_tokens) if len_norm == "dr_grpo" else None)
                scale_i = 1.0 if denom_i is not None else (1.0 / float(len(rollouts)))
                eff_kl_beta = entropic_ctrl.beta if entropic_ctrl is not None else args.kl_beta
                kl = huberized_k3_kl(logp_tok, ref_logps[g_i], mask=mk_eos, denom=denom_i)
                if args.loss_mode == "gspo_cispo":
                    pg_term = trust_gated_gspo_cispo_loss(
                        logp_tok, old_logps[g_i], adv[g_i], mask=mk,
                        eps_low=args.eps_low, eps_high=args.eps_high, alpha_gspo=args.alpha_gspo,
                        denom=denom_i, token_weights=lcpr_weights[g_i],
                        gspo_group_denom=float(len(rollouts)),
                    )
                else:
                    tw = torch.ones_like(logp_tok) if lcpr_weights[g_i] is None else lcpr_weights[g_i].detach().float()
                    pg_term = -(adv[g_i] * tw * logp_tok * mk).sum() / (denom_i if denom_i is not None else mk.sum().clamp_min(1.0))
                term = (pg_term + eff_kl_beta * kl) * scale_i
                assert torch.isfinite(term), f"Non-finite RLVR term at step {step}, g={g_i}"
                term.backward()
                ep_loss_val += float(term.item())
                with torch.no_grad():
                    ep_kl_num += float((0.5 * (logp_tok - old_logps[g_i]).pow(2) * mk_eos).sum().item())
                    if entropic_ctrl is not None:
                        p_dist = F.softmax(logits.detach(), dim=-1)
                        h_tok = -(p_dist * p_dist.clamp_min(1e-12).log()).sum(dim=-1)
                        ep_h_num += float((h_tok * mk_eos).sum().item())
            if entropic_ctrl is not None:
                entropic_ctrl.step(ep_h_num / total_active_toks)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            last_loss = round(ep_loss_val, 4)
            if target_kl > 0.0 and (ep_kl_num / total_active_toks) > target_kl:
                break
        updated_steps += 1

    n_keys = save_lora_adapter(
        m, args.out_adapter,
        meta={"lora_rank": lora_rank, "expert_rank": expert_rank, "per_pass_lora": per_pass_lora, "n_passes": n_passes_ad},
    ) if args.out_adapter is not None else 0
    out = {
        "STAGE3_RLVR_REAL_LOOP_PASS": bool(updated_steps > 0),
        "device": device,
        "loss_mode": args.loss_mode,
        "ppo_epochs": ppo_epochs,
        "ref_anchored_to_init_adapter": bool(ref_lora_snapshot is not None),
        "tar_allow": args.tar_allow,
        "init_adapter_keys": init_adapter_keys,
        "rank": args.lora_rank,
        "wrapped_layers": n_wrapped,
        "steps_requested": args.steps,
        "updated_steps": updated_steps,
        "skipped_zero_var": skipped_zero_var,
        "svs_added": svs_added,
        "last_loss": last_loss,
        "adapter_keys": n_keys,
    }
    print(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tiny-demo", action="store_true")
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--tokenizer", type=Path, default=Path(__file__).resolve().parent / "tokenizer" / "tokenizer.json")
    ap.add_argument("--out-adapter", type=Path, default=Path("runs/stage3_rlvr/adapter_r1.safetensors"))
    ap.add_argument("--lora-rank", type=int, default=1)
    ap.add_argument("--expert-rank", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--kl-beta", type=float, default=0.20)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--init-adapter", type=Path, default=None)
    ap.add_argument("--per-pass-lora", action="store_true")
    ap.add_argument("--loss-mode", choices=("grpo", "gspo_cispo"), default="gspo_cispo")
    ap.add_argument("--eps-low", type=float, default=0.20)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--alpha-gspo", type=float, default=0.5)
    ap.add_argument("--tar-allow", type=int, default=96)
    ap.add_argument("--tar-scale", type=float, default=128.0)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--adv-mode", choices=("dr_grpo", "grpo"), default="dr_grpo")
    ap.add_argument("--len-norm", choices=("dapo_tok", "dr_grpo", "mean"), default="dapo_tok")
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--max-resample-tries", type=int, default=3)
    ap.add_argument("--act-ckpt", action="store_true", default=False)
    ap.add_argument("--auto-adapter-cfg", action="store_true", default=True)
    ap.add_argument("--opt", choices=("adamw", "lora_muon"), default="adamw")
    ap.add_argument("--lora-muon-cap", type=float, default=0.25)
    ap.add_argument("--lora-muon-gamma", type=float, default=0.15)
    ap.add_argument("--lora-muon-momentum", type=float, default=0.5)
    ap.add_argument("--lcpr-alpha", type=float, default=0.0)
    ap.add_argument("--use-j-clip-cov", action="store_true", default=False)
    ap.add_argument("--use-entropic", action="store_true", default=False)
    ap.add_argument("--entropic-target", type=float, default=0.8)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    run_rlvr_loop(args)


if __name__ == "__main__":
    main()
