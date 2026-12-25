#!/usr/bin/env python3
"""Production Aurelius-Zero-4B-A1B trainer:
3:1 ChunkGDN (FP32 state/decay, uncompressed z-gate, optional KDA-M/L_int) : GQA Full-Attn,
Aux-Free Sparse MoE (untied or g=2 tied), optional xHC, Hybrid Muon + AdamW,
activation checkpointing, chunked CE, deterministic uint16 shard resume, safetensors export."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file
from torch.utils.checkpoint import checkpoint

if os.environ.get("AURELIUS_DISABLE_FLA", "0") != "1":
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn
    except Exception:
        _fla_chunk_gdn = None
    try:
        from fla.ops.kda import chunk_kda as _fla_chunk_kda
    except Exception:
        _fla_chunk_kda = None
    try:
        from fla.ops.forgetting_attn import parallel_forgetting_attn as _fla_forgetting_attn
    except Exception:
        _fla_forgetting_attn = None
    try:
        from fla.ops.attnres import fused_attnres as _fla_fused_attnres
    except Exception:
        _fla_fused_attnres = None
else:
    _fla_chunk_gdn = None
    _fla_chunk_kda = None
    _fla_forgetting_attn = None
    _fla_fused_attnres = None


@dataclass
class ModelConfig:
    d: int = 2048
    n_layers: int = 32
    n_heads: int = 16
    n_kv: int = 4
    n_experts: int = 16
    top_k: int = 2
    h_exp: int = 1024
    vocab_size: int = 65536
    seq_len: int = 2048
    chunk_size: int = 32
    tied_g2: bool = False
    use_kdam: bool = False
    lint_weight: float = 0.0
    orth_weight: float = 0.0
    use_xhc: bool = False
    shared_expert: bool = False
    loop_prelude: int = 0
    loop_core: int = 0
    loop_passes: int = 1
    train_loop_passes: int = 0
    topk1_ste: bool = False
    attn_head_gate: bool = False
    shared_token_gate: bool = False
    parent_experts: int = 0
    freeze_parent_router: bool = False
    doc_mask: bool = False
    eos_id: int = 1
    grouped_moe: bool = False
    qk_clip_tau: float = 0.0
    act_ckpt_every: int = 1
    cp_dves: bool = False
    sage_clr: bool = False
    mtp_weight: float = 0.0
    aux_ce_weight: float = 0.0
    self_kd_weight: float = 0.0
    self_kd_stride: int = 1
    loop_passes_min: int = 0
    rms_vis_scale: bool = False
    xhc_break_sym: bool = False
    gdn2_decoupled: bool = False
    kda_channel_decay: bool = False
    xhc_dynamic_mhc: bool = False
    moe_dynamic_top_p: float = 0.0
    loop_stochastic_k: bool = False
    loop_mmla_rho2: float = 0.0
    loop_damping_beta: float = 1.0
    loop_max_passes: int = 2
    gdn_horizon_reg: float = 0.0
    gdn_multi_horizon_reg: float = 0.0
    loop_h0_anchor: bool = False
    workspace_slots: int = 0
    workspace_dim: int = 256
    moe_thought_router: bool = False
    gdn_swa_window: int = 0
    mlp_pass_adapter: bool = False
    loop_token_recycle_gate: bool = False
    gdn_conv: bool = False
    loop_norm_anchor: bool = False
    engram_slots: int = 0
    engram_dim: int = 128
    attn_sink: bool = False
    swiglu_clamp: float = 0.0
    stream_attnres_only: bool = False
    skip_expert_tau: float = 0.0
    unfreeze_parent_router_step: int = 0
    gdn_long_memory_init: bool = False
    gqa_log_scaling_alpha: float = 0.0
    gqa_log_scaling_n_floor: int = 8192
    use_value_norm_no_gamma: bool = False
    qk_l2_clip_threshold: float = 0.0
    liger_ce: bool = False
    rho1_keep_frac: float = 1.0
    kda_neg_eigval: bool = False
    moe_target_avg_k: float = 0.0
    attn_logit_softcap: float = 0.0
    gdn_horizon_max: float = 0.995
    ouro_halt_weight: float = 0.0
    loop_mono_weight: float = 0.0
    ws_surprisal_gate: bool = False
    xhc_orth_weight: float = 0.0
    router_z_loss: float = 0.0
    co_cpar: bool = False
    co_cpar_rank: int = 64
    router_ss_aste: bool = False
    gdn_data_phase: bool = False
    loop_snrl: bool = False
    gdn_gate_thermostat: float = 0.0
    attn_diff_gate: bool = False
    res_norm_thermostat: float = 0.0
    loop_sparse_moe_frac: float = 1.0
    attn_value_residual: bool = False
    canon_a: bool = False
    act_ckpt_frac: float = -1.0
    act_ckpt_policy: str = "uniform"
    act_ckpt_gdn_ms: float = 95.93
    act_ckpt_gdn_mem: float = 6.468
    act_ckpt_gqa_ms: float = 57.28
    act_ckpt_gqa_mem: float = 4.169
    scal_loop: bool = False
    scal_contract_w: float = 0.0
    pc_cbxhc: bool = False
    dsp_gdn: bool = False
    lg_rho_alpha: float = 0.0
    post_coda_aux: bool = False
    relph_symploop: bool = False
    spinor_gdn: bool = False


PRESETS = {
    "tiny-smoke": ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=2, h_exp=32, vocab_size=256, seq_len=64, chunk_size=16),
    "zero-4b-a1b-untied": ModelConfig(d=2048, n_layers=32, n_heads=16, n_kv=4, n_experts=16, top_k=2, h_exp=1024, vocab_size=65536, seq_len=2048, chunk_size=32, tied_g2=False),
    "zero-4b-a1b-tied-g2": ModelConfig(d=2048, n_layers=32, n_heads=16, n_kv=4, n_experts=16, top_k=2, h_exp=1024, vocab_size=65536, seq_len=2048, chunk_size=32, tied_g2=True),
    "zero-4b-a1b-loop2": ModelConfig(d=2048, n_layers=20, n_heads=16, n_kv=4, n_experts=24, top_k=2, h_exp=1024, vocab_size=32768, seq_len=2048, chunk_size=32, use_xhc=True, loop_prelude=4, loop_core=12, loop_passes=2),
}


def _fp8_quantize(x: torch.Tensor):
    amax = x.abs().max().float().clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32).reshape(1)
    x_fp8 = (x.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return x_fp8, scale


def _can_fp8(x: torch.Tensor, w: torch.Tensor) -> bool:
    if not x.is_cuda or x.shape[0] == 0:
        return False
    if torch.cuda.get_device_capability(x.device) < (8, 9):
        return False
    return (x.shape[0] % 16 == 0) and (x.shape[1] % 16 == 0) and (w.shape[0] % 16 == 0) and (w.shape[1] % 16 == 0)


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias=None):
        ctx.save_for_backward(x, weight, bias)
        x_2d = x.reshape(-1, x.shape[-1])
        if _can_fp8(x_2d, weight):
            x_fp8, sx = _fp8_quantize(x_2d)
            w_fp8, sw = _fp8_quantize(weight)
            out = torch._scaled_mm(x_fp8, w_fp8.contiguous().t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
            out = out.reshape(*x.shape[:-1], weight.shape[0]).to(x.dtype)
            if bias is not None:
                out = out + bias.to(out.dtype)
            return out
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, bias = ctx.saved_tensors
        g_2d = grad_out.reshape(-1, grad_out.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            if _can_fp8(g_2d, weight.t()):
                g_fp8, sg = _fp8_quantize(g_2d)
                wt_fp8, swt = _fp8_quantize(weight.t().contiguous())
                gx = torch._scaled_mm(g_fp8, wt_fp8.contiguous().t(), scale_a=sg, scale_b=swt, out_dtype=torch.bfloat16)
                grad_x = gx.reshape_as(x).to(x.dtype)
            else:
                grad_x = (g_2d @ weight).reshape_as(x)
        if ctx.needs_input_grad[1]:
            if _can_fp8(g_2d.t().contiguous(), x_2d.t()):
                gt_fp8, sgt = _fp8_quantize(g_2d.t().contiguous())
                xt_fp8, sxt = _fp8_quantize(x_2d.t().contiguous())
                grad_w = torch._scaled_mm(gt_fp8, xt_fp8.contiguous().t(), scale_a=sgt, scale_b=sxt, out_dtype=torch.bfloat16).to(weight.dtype)
            else:
                grad_w = g_2d.t() @ x_2d
        if bias is not None and ctx.needs_input_grad[2]:
            grad_b = g_2d.sum(dim=0).to(bias.dtype)
        return grad_x, grad_w, grad_b


class FP8Linear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, use_fp8: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.use_fp8 = use_fp8

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.use_fp8:
            return _FP8LinearFn.apply(input, self.weight, self.bias)
        return F.linear(input, self.weight, self.bias)


def enable_fp8_linears(model: nn.Module):
    """Swap eligible dense Linear layers inside blocks to FP8Linear while preserving state_dict keys."""
    skip_names = {"routers", "a_proj", "b_proj", "w_down", "w_up", "q_down", "q_up", "emb", "head", "gdn2_erase", "gdn2_write", "engram_gate", "engram_out", "conv_q", "conv_k", "conv_v"}
    for blk in getattr(model, "blocks", []):
        for mod in blk.modules():
            for child_name, child in list(mod.named_children()):
                if child_name in skip_names or not isinstance(child, nn.Linear):
                    continue
                if isinstance(child, FP8Linear):
                    child.use_fp8 = True
                    continue
                fp8_l = FP8Linear(child.in_features, child.out_features, bias=(child.bias is not None), use_fp8=True)
                fp8_l.weight = child.weight
                fp8_l.bias = child.bias
                setattr(mod, child_name, fp8_l)
        if hasattr(blk, "moe"):
            blk.moe.use_fp8 = True


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.w.to(x.dtype), self.eps)
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


_CUDA_CAP_CACHE: dict[tuple[int, int, int], bool] = {}


def _cuda_cap_ge(dev: torch.device, major: int, minor: int) -> bool:
    if dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else 0
    key = (idx, major, minor)
    res = _CUDA_CAP_CACHE.get(key)
    if res is None:
        res = torch.cuda.get_device_capability(dev) >= (major, minor)
        _CUDA_CAP_CACHE[key] = res
    return res


def apply_rotary_emb(x, cos, sin):
    # x: [B, H, T, D], cos/sin: [1, 1, T, D//2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)


def _build_doc_metadata(idx: torch.Tensor, eos_id: int = 1, skip_attn_mask: bool = False):
    B, T = idx.shape
    is_eos = idx == eos_id
    # Collapse consecutive EOS runs so a new document starts only on EOS -> non-EOS transitions.
    doc_starts = F.pad((is_eos[:, :-1] & (~is_eos[:, 1:])).long(), (1, 0))
    doc_ids = torch.cumsum(doc_starts, dim=1)
    t_idx = torch.arange(T, device=idx.device, dtype=torch.long).unsqueeze(0).expand(B, T)
    start_pos = torch.where(doc_starts.bool(), t_idx, torch.zeros_like(t_idx))
    pos_ids = t_idx - start_pos.cummax(dim=1).values
    if skip_attn_mask:
        attn_mask = None
    else:
        causal = torch.tril(torch.ones((T, T), device=idx.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        same_doc = doc_ids[:, None, :, None] == doc_ids[:, None, None, :]
        attn_mask = same_doc & causal
    doc_boundaries = torch.nonzero(doc_starts.reshape(-1), as_tuple=False).squeeze(-1)
    row_ends = torch.arange(T, (B + 1) * T, T, device=idx.device, dtype=torch.long)
    all_ends = torch.cat([torch.zeros(1, device=idx.device, dtype=torch.long), doc_boundaries, row_ends])
    cu_seqlens = torch.unique(all_ends, sorted=True).to(torch.int32)
    # Hard CUDA gridY safety guard: keep N * HV <= 32,768 < 65,535 for HV = 16.
    if cu_seqlens.numel() - 1 > 2048:
        cu_seqlens = torch.arange(0, (B + 1) * T, T, device=idx.device, dtype=torch.int32)
    return pos_ids, attn_mask, cu_seqlens, doc_ids


class CausalSelfAttn(nn.Module):
    def __init__(self, cfg: ModelConfig, max_seq_len: int = 8192):
        max_seq_len = max(int(max_seq_len), int(cfg.seq_len))
        super().__init__()
        self.nh, self.nkv, self.hd = cfg.n_heads, cfg.n_kv, cfg.d // cfg.n_heads
        self.qk_clip_tau = float(cfg.qk_clip_tau)
        self.gqa_log_scaling_alpha = float(cfg.gqa_log_scaling_alpha)
        self.gqa_log_scaling_n_floor = int(cfg.gqa_log_scaling_n_floor)
        self.use_value_norm_no_gamma = bool(cfg.use_value_norm_no_gamma)
        self.qk_l2_clip_threshold = float(cfg.qk_l2_clip_threshold)
        self.attn_logit_softcap = float(cfg.attn_logit_softcap)
        self._last_smax = None
        self.q = nn.Linear(cfg.d, cfg.d, bias=False)
        self.k = nn.Linear(cfg.d, cfg.n_kv * self.hd, bias=False)
        self.v = nn.Linear(cfg.d, cfg.n_kv * self.hd, bias=False)
        self.o = nn.Linear(cfg.d, cfg.d, bias=False)
        if cfg.attn_head_gate:
            self.o_gate = nn.Linear(cfg.d, self.nh, bias=True)
            nn.init.zeros_(self.o_gate.weight)
            nn.init.zeros_(self.o_gate.bias)
        else:
            self.o_gate = None
        self.attn_diff_gate = bool(cfg.attn_diff_gate and (self.nh // self.nkv) > 1)
        if self.attn_diff_gate:
            self.diff_alpha = nn.Parameter(torch.zeros(self.nh))
            self.diff_gate_proj = nn.Linear(cfg.d, self.nh, bias=True)
            nn.init.zeros_(self.diff_gate_proj.weight)
            nn.init.zeros_(self.diff_gate_proj.bias)
        self.attn_value_residual = bool(cfg.attn_value_residual)
        if self.attn_value_residual:
            self.val_res_alpha = nn.Parameter(torch.zeros(self.nkv))
        self.sinks = nn.Parameter(torch.full((self.nh,), -20.0)) if cfg.attn_sink else None
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        inv_freq = 1.0 / (500000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
        self.register_buffer("_rope_cos", freqs.cos().unsqueeze(0).unsqueeze(0), persistent=False)
        self.register_buffer("_rope_sin", freqs.sin().unsqueeze(0).unsqueeze(0), persistent=False)

    def _apply_diff_gate(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g = self.nh // self.nkv
        B, _, T, hd = y.shape
        y_g = y.reshape(B, self.nkv, g, T, hd)
        y_sib = ((y_g.sum(dim=2, keepdim=True) - y_g) / float(g - 1)).reshape(B, self.nh, T, hd)
        lam = torch.tanh(self.diff_alpha).view(1, self.nh, 1, 1) * torch.sigmoid(self.diff_gate_proj(x)).transpose(1, 2).unsqueeze(-1)
        return y - lam.to(y.dtype) * y_sib

    def forward(self, x, pos_ids=None, attn_mask=None, cu_seqlens=None, v0=None, return_v=False):
        B, T, _ = x.shape
        q = self.qn(self.q(x).view(B, T, self.nh, self.hd)).transpose(1, 2)
        k = self.kn(self.k(x).view(B, T, self.nkv, self.hd)).transpose(1, 2)
        v_raw = self.v(x).view(B, T, self.nkv, self.hd)
        if self.attn_value_residual and v0 is not None:
            g = torch.tanh(self.val_res_alpha).view(1, 1, self.nkv, 1).to(v_raw.dtype)
            v_mix = (1.0 - g) * v_raw + g * v0.to(v_raw.dtype)
        else:
            v_mix = v_raw
        if pos_ids is not None:
            cos = self._rope_cos[0, 0, pos_ids].unsqueeze(1).to(q.dtype)
            sin = self._rope_sin[0, 0, pos_ids].unsqueeze(1).to(q.dtype)
        else:
            cos, sin = self._rope_cos[:, :, :T, :].to(q.dtype), self._rope_sin[:, :, :T, :].to(q.dtype)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        if self.qk_l2_clip_threshold > 0.0:
            tau = self.qk_l2_clip_threshold
            q = q * (tau / q.float().norm(dim=-1, keepdim=True).clamp(min=tau)).to(q.dtype)
            k = k * (tau / k.float().norm(dim=-1, keepdim=True).clamp(min=tau)).to(k.dtype)
        if self.gqa_log_scaling_alpha > 0.0:
            pos = (pos_ids.float() + 1.0) if pos_ids is not None else torch.arange(1, T + 1, device=q.device, dtype=torch.float32).unsqueeze(0)
            scale = (1.0 + self.gqa_log_scaling_alpha * torch.log(pos.clamp(min=1.0) / float(self.gqa_log_scaling_n_floor))).clamp(min=1.0)
            q = q * scale[:, None, :, None].to(q.dtype)
        if self.qk_clip_tau > 0.0 and self.training:
            with torch.no_grad():
                qn = q.detach().float().norm(dim=-1).amax(dim=(0, 2))
                kn = k.detach().float().norm(dim=-1).amax(dim=(0, 2)).repeat_interleave(self.nh // self.nkv)
                self._last_smax = (qn * kn) / math.sqrt(self.hd)
        if self.sinks is None and self.attn_logit_softcap == 0.0 and cu_seqlens is not None and x.is_cuda and _fla_forgetting_attn is not None:
            q_bth = q.transpose(1, 2).contiguous()
            k_bth = k.transpose(1, 2).contiguous()
            v_bth = v_mix
            if self.use_value_norm_no_gamma:
                vf = v_bth.float()
                v_bth = (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(v_bth.dtype)
            g_zero = q_bth.new_zeros((1, B * T, self.nh), dtype=torch.float32)
            y_bth = _fla_forgetting_attn(
                q_bth.view(1, B * T, self.nh, self.hd),
                k_bth.contiguous().view(1, B * T, self.nkv, self.hd),
                v_bth.contiguous().view(1, B * T, self.nkv, self.hd),
                g_zero,
                cu_seqlens=cu_seqlens.long(),
            )
            y = y_bth.view(B, T, self.nh, self.hd).transpose(1, 2)
            if self.attn_diff_gate:
                y = self._apply_diff_gate(y, x)
            if self.o_gate is not None:
                y = y * (2.0 * torch.sigmoid(self.o_gate(x)).transpose(1, 2).unsqueeze(-1))
            out = self.o(y.transpose(1, 2).contiguous().view(B, T, -1))
            return (out, v_raw) if return_v else out
        k = k.repeat_interleave(self.nh // self.nkv, dim=1)
        v = v_mix.transpose(1, 2).repeat_interleave(self.nh // self.nkv, dim=1)
        if self.use_value_norm_no_gamma:
            vf = v.float()
            v = (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(v.dtype)
        if self.attn_logit_softcap > 0.0 and self.sinks is None:
            C = self.attn_logit_softcap
            scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(self.hd)
            scores = C * torch.tanh(scores / C)
            allowed = attn_mask if attn_mask is not None else torch.tril(torch.ones((1, 1, T, T), device=q.device, dtype=torch.bool))
            scores = scores.masked_fill(~allowed, float("-inf"))
            probs = F.softmax(scores, dim=-1).to(v.dtype)
            y = probs @ v
        elif self.sinks is not None:
            z_kv = q.new_zeros((B, self.nh, 1, self.hd))
            k_ext = torch.cat([z_kv, k], dim=2)
            v_ext = torch.cat([z_kv, v], dim=2)
            b_dim = B if attn_mask is not None else 1
            bias = q.new_zeros((b_dim, self.nh, T, T + 1))
            bias[..., 0:1] = self.sinks.to(q.dtype).view(1, self.nh, 1, 1)
            allowed = attn_mask if attn_mask is not None else torch.tril(torch.ones((1, 1, T, T), device=q.device, dtype=torch.bool))
            bias[..., 1:] = bias[..., 1:].masked_fill(~allowed, float("-inf"))
            y = F.scaled_dot_product_attention(q, k_ext, v_ext, attn_mask=bias, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None))
        if self.attn_diff_gate:
            y = self._apply_diff_gate(y, x)
        if self.o_gate is not None:
            y = y * (2.0 * torch.sigmoid(self.o_gate(x)).transpose(1, 2).unsqueeze(-1))
        out = self.o(y.transpose(1, 2).contiguous().view(B, T, -1))
        return (out, v_raw) if return_v else out


class ChunkGDN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.nh, self.hd, self.c_size = cfg.n_heads, cfg.d // cfg.n_heads, cfg.chunk_size
        self.use_kdam = cfg.use_kdam
        self.lint_weight = cfg.lint_weight
        self.orth_weight = cfg.orth_weight
        self.gdn2_decoupled = bool(cfg.gdn2_decoupled)
        self.kda_channel_decay = bool(cfg.kda_channel_decay)
        self.kda_neg_eigval = bool(cfg.kda_neg_eigval)
        self.gdn_horizon_reg = float(cfg.gdn_horizon_reg)
        self.gdn_multi_horizon_reg = float(cfg.gdn_multi_horizon_reg)
        self.gdn_horizon_max = float(cfg.gdn_horizon_max)
        self.gdn_data_phase = bool(cfg.gdn_data_phase)
        self.gdn_gate_thermostat = float(cfg.gdn_gate_thermostat)
        if self.kda_neg_eigval:
            self.kda_neg_gate = nn.Parameter(torch.zeros(cfg.n_heads))
        self.gdn_swa_window = int(cfg.gdn_swa_window)
        if self.gdn_swa_window > 0:
            swa_hd = min(128, cfg.d // 4)
            self.swa_nh, self.swa_nkv, self.swa_hd = 4, 2, swa_hd
            self.swa_q = nn.Linear(cfg.d, 4 * swa_hd, bias=False)
            self.swa_k = nn.Linear(cfg.d, 2 * swa_hd, bias=False)
            self.swa_v = nn.Linear(cfg.d, 2 * swa_hd, bias=False)
            self.swa_o = nn.Linear(4 * swa_hd, cfg.d, bias=False)
            self.swa_gate = nn.Parameter(torch.zeros(1))
        self.gdn_conv = bool(cfg.gdn_conv)
        self.q_proj = nn.Linear(cfg.d, cfg.d, bias=False)
        self.k_proj = nn.Linear(cfg.d, cfg.d, bias=False)
        self.v_proj = nn.Linear(cfg.d, cfg.d, bias=False)
        self.z_proj = nn.Linear(cfg.d, cfg.d, bias=False)
        self.a_proj = nn.Linear(cfg.d, cfg.n_heads, bias=True)
        if cfg.gdn_long_memory_init:
            with torch.no_grad():
                alphas = torch.exp(torch.linspace(math.log(0.70), math.log(0.999), cfg.n_heads))
                softplus_target = -torch.log(alphas)
                self.a_proj.bias.copy_(torch.log(torch.expm1(softplus_target).clamp(min=1e-6)))
        self.b_proj = nn.Linear(cfg.d, cfg.n_heads, bias=True)
        self.o_proj = nn.Linear(cfg.d, cfg.d, bias=False)
        self.gn = RMSNorm(self.hd)
        if self.gdn_data_phase:
            self.phase_down = nn.Linear(cfg.d, 32, bias=False)
            self.phase_up = nn.Linear(32, self.nh * (self.hd // 2), bias=False)
            nn.init.zeros_(self.phase_up.weight)
        if self.gdn_conv:
            self.conv_q = nn.Conv1d(cfg.d, cfg.d, kernel_size=4, groups=cfg.d, bias=False)
            self.conv_k = nn.Conv1d(cfg.d, cfg.d, kernel_size=4, groups=cfg.d, bias=False)
            self.conv_v = nn.Conv1d(cfg.d, cfg.d, kernel_size=4, groups=cfg.d, bias=False)
            with torch.no_grad():
                for cv in (self.conv_q, self.conv_k, self.conv_v):
                    cv.weight.zero_()
                    cv.weight[:, 0, -1] = 1.0
        if cfg.use_kdam:
            self.w_down, self.w_up = nn.Linear(cfg.d, 16, bias=False), nn.Linear(16, cfg.d, bias=True)
            self.q_down, self.q_up = nn.Linear(cfg.d, 16, bias=False), nn.Linear(16, cfg.d, bias=True)
            nn.init.zeros_(self.w_up.weight); nn.init.zeros_(self.w_up.bias)
            nn.init.zeros_(self.q_up.weight); nn.init.zeros_(self.q_up.bias)
        if self.gdn2_decoupled:
            self.gdn2_erase = nn.Linear(cfg.d, cfg.d, bias=True)
            self.gdn2_write = nn.Linear(cfg.d, cfg.d, bias=True)
            nn.init.zeros_(self.gdn2_erase.weight); nn.init.zeros_(self.gdn2_erase.bias)
            nn.init.zeros_(self.gdn2_write.weight); nn.init.zeros_(self.gdn2_write.bias)
        if self.kda_channel_decay:
            self.g_kda_down = nn.Linear(cfg.d, 64, bias=False)
            self.g_kda_up = nn.Linear(64, cfg.d, bias=True)
            nn.init.zeros_(self.g_kda_up.weight); nn.init.zeros_(self.g_kda_up.bias)
        self.dsp_gdn = bool(cfg.dsp_gdn)
        if self.dsp_gdn:
            self.dsp_gamma_b = nn.Parameter(torch.zeros(self.nh))
            self.dsp_gamma_a = nn.Parameter(torch.zeros(self.nh))
            self.dsp_w_nu = nn.Parameter(torch.ones(self.nh))
        self.spinor_gdn = bool(cfg.spinor_gdn)
        if self.spinor_gdn:
            self.spinor_down = nn.Linear(cfg.d, 32, bias=False)
            self.spinor_theta_up = nn.Linear(32, self.nh * (self.hd // 2), bias=False)
            self.spinor_psi_up = nn.Linear(32, self.nh * (self.hd // 2), bias=False)
            nn.init.zeros_(self.spinor_theta_up.weight)
            nn.init.zeros_(self.spinor_psi_up.weight)
            self.spinor_gamma_t = nn.Parameter(torch.zeros(1))
            self.spinor_gamma_p = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _rot2d_spinor(angle: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(angle), torch.sin(angle)
        xf = x.float()
        e, o = xf[..., 0::2], xf[..., 1::2]
        out = torch.empty_like(xf)
        out[..., 0::2] = e * c - o * s
        out[..., 1::2] = e * s + o * c
        return out.to(x.dtype)

    def _compute_spinor_frames(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None):
        """Return FP32 (phi, omega, omega_prev) in [B, T, nh, hd//2] with doc resets."""
        B, T, _ = x.shape
        feat = F.silu(self.spinor_down(x))
        theta = math.pi * torch.tanh(self.spinor_gamma_t).float() * torch.tanh(self.spinor_theta_up(feat).float())
        psi = math.pi * torch.tanh(self.spinor_gamma_p).float() * torch.tanh(self.spinor_psi_up(feat).float())
        theta = theta.view(B, T, self.nh, self.hd // 2).double()
        psi = psi.view(B, T, self.nh, self.hd // 2).double()
        two_pi = 2.0 * math.pi
        phi_raw = torch.cumsum(theta, dim=1)
        omega_raw = torch.cumsum(psi, dim=1)
        if doc_ids is not None and T > 1:
            seg_start = F.pad((doc_ids[:, 1:] != doc_ids[:, :-1]), (1, 0), value=True)
            idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            last_start = torch.cummax(torch.where(seg_start, idx, 0), dim=1).values
            gather_idx = last_start.unsqueeze(-1).unsqueeze(-1).expand(B, T, self.nh, self.hd // 2)
            phi_raw = phi_raw - torch.gather(phi_raw, 1, gather_idx)
            omega_raw = omega_raw - torch.gather(omega_raw, 1, gather_idx)
        phi = torch.remainder(phi_raw, two_pi).float()
        omega = torch.remainder(omega_raw, two_pi).float()
        omega_prev = F.pad(omega[:, :-1, :, :], (0, 0, 0, 0, 1, 0), value=0.0)
        if doc_ids is not None and T > 1:
            seg_start = F.pad((doc_ids[:, 1:] != doc_ids[:, :-1]), (1, 0), value=True).unsqueeze(-1).unsqueeze(-1)
            omega_prev = torch.where(seg_start, torch.zeros_like(omega_prev), omega_prev)
        return phi, omega, omega_prev

    def _apply_dsp_gdn(self, k: torch.Tensor, a_raw: torch.Tensor, b_raw: torch.Tensor, doc_ids=None, k_bht: bool = False):
        if not self.dsp_gdn:
            return a_raw, b_raw
        # k is [B, T, nh, hd] if not k_bht else [B, nh, T, hd]
        kf = k.transpose(1, 2).float() if k_bht else k.float()
        kn = F.normalize(kf, dim=-1, eps=1e-6)
        k_prev = F.pad(kn[:, :-1], (0, 0, 0, 0, 1, 0))
        if doc_ids is not None and kn.shape[1] > 1:
            same = F.pad((doc_ids[:, 1:] == doc_ids[:, :-1]), (1, 0), value=False).unsqueeze(-1).unsqueeze(-1)
            k_prev = torch.where(same, k_prev, kn)
        nu = (1.0 - (kn * k_prev.detach()).sum(dim=-1)).clamp(0.0, 2.0)
        zeta = torch.tanh(self.dsp_w_nu.view(1, 1, self.nh) * (nu - 1.0))
        b_out = b_raw + torch.tanh(self.dsp_gamma_b).view(1, 1, self.nh) * zeta
        a_out = a_raw - torch.tanh(self.dsp_gamma_a).view(1, 1, self.nh) * F.relu(-zeta)
        return a_out, b_out

    @staticmethod
    def _causal_conv(conv: nn.Conv1d, x_btd: torch.Tensor, pos_ids=None) -> torch.Tensor:
        if pos_ids is not None:
            # Depthwise, stride one, no bias. Retain only taps within this record.
            y = x_btd * conv.weight[:, 0, -1]
            for lag in range(1, min(conv.kernel_size[0], x_btd.shape[1])):
                prev = F.pad(x_btd[:, :-lag], (0, 0, lag, 0))
                y = y + prev.masked_fill((pos_ids < lag).unsqueeze(-1), 0) * conv.weight[:, 0, -1-lag]
            return y
        return conv(F.pad(x_btd.transpose(1, 2), (3, 0))).transpose(1, 2)

    def _apply_data_phase(self, q: torch.Tensor, k: torch.Tensor, x: torch.Tensor, doc_ids: torch.Tensor | None = None):
        B, T, _ = x.shape
        theta = math.pi * torch.tanh(self.phase_up(F.silu(self.phase_down(x))).float()).view(B, T, self.nh, self.hd // 2)
        phi = torch.cumsum(theta, dim=1)
        if doc_ids is not None and T > 1:
            seg_start = F.pad((doc_ids[:, 1:] != doc_ids[:, :-1]), (1, 0), value=True)
            idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            last_start = torch.cummax(torch.where(seg_start, idx, 0), dim=1).values
            base_phi = torch.gather(phi, 1, last_start.unsqueeze(-1).unsqueeze(-1).expand(B, T, self.nh, self.hd // 2))
            phi = phi - base_phi
        c, s = torch.cos(phi), torch.sin(phi)
        def _rot(t: torch.Tensor) -> torch.Tensor:
            tf = t.float()
            e, o = tf[..., 0::2], tf[..., 1::2]
            out = torch.empty_like(tf)
            out[..., 0::2] = e * c - o * s
            out[..., 1::2] = e * s + o * c
            return out.to(t.dtype)
        return _rot(q), _rot(k)

    def forward(self, x, cu_seqlens=None, doc_ids=None, pos_ids=None):
        B, T, D = x.shape
        q_lin, k_lin, v_lin = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if self.gdn_conv:
            q_lin = self._causal_conv(self.conv_q, q_lin, pos_ids)
            k_lin = self._causal_conv(self.conv_k, k_lin, pos_ids)
            v_lin = self._causal_conv(self.conv_v, v_lin, pos_ids)
        if _fla_chunk_gdn is not None and x.is_cuda and not (self.training and (self.lint_weight > 0 or self.orth_weight > 0)):
            q = q_lin.view(B, T, self.nh, self.hd).contiguous()
            k = k_lin.view(B, T, self.nh, self.hd).contiguous()
            v = v_lin.view(B, T, self.nh, self.hd).contiguous()
            z = self.z_proj(x).view(B, T, self.nh, self.hd).contiguous()
            if self.use_kdam or self.gdn2_decoupled:
                q = F.normalize(q.float(), dim=-1, eps=1e-6).to(x.dtype)
                k = F.normalize(k.float(), dim=-1, eps=1e-6).to(x.dtype)
            if self.gdn_data_phase:
                q, k = self._apply_data_phase(q, k, x, doc_ids=doc_ids)
            spinor_phi = None
            if self.spinor_gdn:
                spinor_phi, sp_omega, sp_omega_prev = self._compute_spinor_frames(x, doc_ids=doc_ids)
                k = self._rot2d_spinor(-sp_omega_prev, k).contiguous()
                v = self._rot2d_spinor(-spinor_phi, v).contiguous()
                q = self._rot2d_spinor(-sp_omega, q).contiguous()
            if self.use_kdam:
                q = (q * (2.0 * torch.sigmoid(self.q_up(F.silu(self.q_down(x))))).view(B, T, self.nh, self.hd)).contiguous()
                v = (v * (2.0 * torch.sigmoid(self.w_up(F.silu(self.w_down(x))))).view(B, T, self.nh, self.hd)).contiguous()
            a_raw = self.a_proj(x).float()
            b_raw = self.b_proj(x).float()
            a_raw, b_raw = self._apply_dsp_gdn(k, a_raw, b_raw, doc_ids=doc_ids, k_bht=False)
            g = (-F.softplus(a_raw)).contiguous()
            beta = torch.sigmoid(b_raw).contiguous()
            if self.kda_neg_eigval:
                beta = (beta * (1.0 + torch.tanh(self.kda_neg_gate).float()).view(1, 1, self.nh)).contiguous()
            if self.gdn2_decoupled:
                k_sc = k.float() * (2.0 * torch.sigmoid(self.gdn2_erase(x).float())).view(B, T, self.nh, self.hd)
                k_n2 = k_sc.pow(2).sum(dim=-1, keepdim=True)
                c_sc = (1.95 / (beta.unsqueeze(-1) * k_n2).clamp_min(1e-6)).clamp(max=1.0).sqrt()
                k = (k_sc * c_sc).to(x.dtype).contiguous()
                v = (v * (2.0 * torch.sigmoid(self.gdn2_write(x))).view(B, T, self.nh, self.hd)).contiguous()
            if self.kda_channel_decay and _fla_chunk_kda is not None:
                g_kda_delta = self.g_kda_up(F.silu(self.g_kda_down(x))).float().view(B, T, self.nh, self.hd)
                g_kda = -F.softplus(a_raw.unsqueeze(-1) + g_kda_delta)
                if cu_seqlens is not None:
                    y, _ = _fla_chunk_kda(q.view(1, B * T, self.nh, self.hd), k.view(1, B * T, self.nh, self.hd), v.view(1, B * T, self.nh, self.hd), g_kda.view(1, B * T, self.nh, self.hd), beta.view(1, B * T, self.nh), scale=1.0, use_qk_l2norm_in_kernel=(not (self.use_kdam or self.gdn2_decoupled)), cu_seqlens=cu_seqlens)
                    y = y.view(B, T, self.nh, self.hd)
                else:
                    y, _ = _fla_chunk_kda(q, k, v, g_kda, beta, scale=1.0, use_qk_l2norm_in_kernel=(not (self.use_kdam or self.gdn2_decoupled)))
            elif cu_seqlens is not None:
                y, _ = _fla_chunk_gdn(q.view(1, B * T, self.nh, self.hd), k.view(1, B * T, self.nh, self.hd), v.view(1, B * T, self.nh, self.hd), g.view(1, B * T, self.nh), beta.view(1, B * T, self.nh), scale=1.0, use_qk_l2norm_in_kernel=(not (self.use_kdam or self.gdn2_decoupled)), cu_seqlens=cu_seqlens)
                y = y.view(B, T, self.nh, self.hd)
            else:
                y, _ = _fla_chunk_gdn(q, k, v, g, beta, scale=1.0, use_qk_l2norm_in_kernel=(not (self.use_kdam or self.gdn2_decoupled)))
            if spinor_phi is not None:
                y = self._rot2d_spinor(spinor_phi, y)
            y = self.gn(y.to(x.dtype)) * F.silu(z)
            out_y = self.o_proj(y.reshape(B, T, D))
            if self.gdn_swa_window > 0:
                if _fla_forgetting_attn is not None and x.is_cuda and cu_seqlens is not None:
                    sq_bth = self.swa_q(x).view(B, T, self.swa_nh, self.swa_hd).contiguous()
                    sk_bth = self.swa_k(x).view(B, T, self.swa_nkv, self.swa_hd).contiguous()
                    sv_bth = self.swa_v(x).view(B, T, self.swa_nkv, self.swa_hd).contiguous()
                    g_zero = sq_bth.new_zeros((1, B * T, self.swa_nh), dtype=torch.float32)
                    sy_bth = _fla_forgetting_attn(
                        sq_bth.view(1, B * T, self.swa_nh, self.swa_hd),
                        sk_bth.view(1, B * T, self.swa_nkv, self.swa_hd),
                        sv_bth.view(1, B * T, self.swa_nkv, self.swa_hd),
                        g_zero,
                        window_size=self.gdn_swa_window,
                        cu_seqlens=cu_seqlens.long(),
                    )
                    out_y = out_y + torch.tanh(self.swa_gate).to(out_y.dtype) * self.swa_o(sy_bth.view(B, T, -1))
                else:
                    sq = self.swa_q(x).view(B, T, self.swa_nh, self.swa_hd).transpose(1, 2)
                    sk = self.swa_k(x).view(B, T, self.swa_nkv, self.swa_hd).transpose(1, 2).repeat_interleave(2, dim=1)
                    sv = self.swa_v(x).view(B, T, self.swa_nkv, self.swa_hd).transpose(1, 2).repeat_interleave(2, dim=1)
                    idx_t = torch.arange(T, device=x.device)
                    swa_m = (idx_t[:, None] >= idx_t[None, :]) & ((idx_t[:, None] - idx_t[None, :]) < self.gdn_swa_window)
                    if doc_ids is not None:
                        swa_m = swa_m.unsqueeze(0).unsqueeze(0) & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])
                    else:
                        swa_m = swa_m.unsqueeze(0).unsqueeze(0)
                    sy = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=swa_m)
                    out_y = out_y + torch.tanh(self.swa_gate).to(out_y.dtype) * self.swa_o(sy.transpose(1, 2).reshape(B, T, -1))
            hor_aux = x.new_zeros((), dtype=torch.float32)
            if self.gdn_horizon_reg > 0.0 or self.gdn_multi_horizon_reg > 0.0:
                g_head_mean = g.mean(dim=(0, 1))
                if self.gdn_horizon_reg > 0.0:
                    hor_aux = hor_aux + self.gdn_horizon_reg * (g_head_mean.clamp(max=-0.005) + 0.005).pow(2).mean()
                if self.gdn_multi_horizon_reg > 0.0:
                    target_g = torch.linspace(math.log(0.50), math.log(self.gdn_horizon_max), self.nh, device=g.device, dtype=torch.float32)
                    hor_aux = hor_aux + self.gdn_multi_horizon_reg * (g_head_mean - target_g).pow(2).mean()
            if self.training and self.gdn_gate_thermostat > 0.0:
                hor_aux = hor_aux + self.gdn_gate_thermostat * (
                    F.smooth_l1_loss(F.relu(a_raw.abs() - 6.0), torch.zeros_like(a_raw), beta=2.0)
                    + F.smooth_l1_loss(F.relu(b_raw.abs() - 6.0), torch.zeros_like(b_raw), beta=2.0)
                )
            return out_y, hor_aux

        q = F.normalize(q_lin.view(B, T, self.nh, self.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
        k = F.normalize(k_lin.view(B, T, self.nh, self.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
        v = v_lin.view(B, T, self.nh, self.hd).transpose(1, 2).float()
        z = self.z_proj(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        if self.use_kdam:
            v = v * (2.0 * torch.sigmoid(self.w_up(F.silu(self.w_down(x))).float())).view(B, T, self.nh, self.hd).transpose(1, 2)
            q = q * (2.0 * torch.sigmoid(self.q_up(F.silu(self.q_down(x))).float())).view(B, T, self.nh, self.hd).transpose(1, 2)
        a_raw = self.a_proj(x).float()
        b_raw = self.b_proj(x).float()
        a_raw, b_raw = self._apply_dsp_gdn(k, a_raw, b_raw, doc_ids=doc_ids, k_bht=True)
        g = -F.softplus(a_raw).transpose(1, 2)
        beta = torch.sigmoid(b_raw).transpose(1, 2)
        if self.kda_neg_eigval:
            beta = beta * (1.0 + torch.tanh(self.kda_neg_gate).float()).view(1, self.nh, 1)
        if self.gdn2_decoupled:
            k = k * (2.0 * torch.sigmoid(self.gdn2_erase(x).float())).view(B, T, self.nh, self.hd).transpose(1, 2)
            k_n2 = k.pow(2).sum(dim=-1, keepdim=True)
            k = k * (1.95 / (beta.unsqueeze(-1) * k_n2).clamp_min(1e-6)).clamp(max=1.0).sqrt()
            v = v * (2.0 * torch.sigmoid(self.gdn2_write(x).float())).view(B, T, self.nh, self.hd).transpose(1, 2)

        if self.kda_channel_decay:
            g_kda_delta = self.g_kda_up(F.silu(self.g_kda_down(x))).float().view(B, T, self.nh, self.hd).transpose(1, 2)
            k = k * torch.exp(-F.softplus(g_kda_delta) + math.log(2.0))
        spinor_phi_t = None
        if self.spinor_gdn:
            sp_phi, sp_omega, sp_omega_prev = self._compute_spinor_frames(x, doc_ids=doc_ids)
            spinor_phi_t = sp_phi.transpose(1, 2)
            k = self._rot2d_spinor(-sp_omega_prev.transpose(1, 2), k)
            v = self._rot2d_spinor(-spinor_phi_t, v)
            q = self._rot2d_spinor(-sp_omega.transpose(1, 2), q)
        S = q.new_zeros((B, self.nh, self.hd, self.hd), dtype=torch.float32)
        outs, lint_acc = [], q.new_zeros((), dtype=torch.float32)
        hor_aux = q.new_zeros((), dtype=torch.float32)
        if self.gdn_horizon_reg > 0.0 or self.gdn_multi_horizon_reg > 0.0:
            g_head_mean = g.mean(dim=(0, 2))
            if self.gdn_horizon_reg > 0.0:
                hor_aux = hor_aux + self.gdn_horizon_reg * (g_head_mean.clamp(max=-0.005) + 0.005).pow(2).mean()
            if self.gdn_multi_horizon_reg > 0.0:
                target_g = torch.linspace(math.log(0.50), math.log(self.gdn_horizon_max), self.nh, device=g.device, dtype=torch.float32)
                hor_aux = hor_aux + self.gdn_multi_horizon_reg * (g_head_mean - target_g).pow(2).mean()
        if self.training and self.gdn_gate_thermostat > 0.0:
            hor_aux = hor_aux + self.gdn_gate_thermostat * (
                F.smooth_l1_loss(F.relu(a_raw.abs() - 6.0), torch.zeros_like(a_raw), beta=2.0)
                + F.smooth_l1_loss(F.relu(b_raw.abs() - 6.0), torch.zeros_like(b_raw), beta=2.0)
            )
        eye = torch.eye(self.c_size, device=q.device, dtype=torch.float32)
        tril_m = torch.tril(torch.ones(self.c_size, self.c_size, device=q.device, dtype=torch.bool))
        s_tril = torch.tril(torch.ones(self.c_size, self.c_size, device=q.device, dtype=torch.bool), diagonal=-1)
        n_chunks = (T + self.c_size - 1) // self.c_size
        prev_doc_end = None
        for ci in range(n_chunks):
            s, e = ci * self.c_size, min(T, (ci + 1) * self.c_size)
            c_len = e - s
            eye_c = eye[:c_len, :c_len]
            tril_c = tril_m[:c_len, :c_len]
            s_tril_c = s_tril[:c_len, :c_len]
            Q_c, K_c, V_c, g_c, b_c = q[:, :, s:e, :], k[:, :, s:e, :], v[:, :, s:e, :], g[:, :, s:e], beta[:, :, s:e]
            g_cum = torch.cumsum(g_c, dim=-1)
            d_mat = torch.exp((g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)) * tril_c
            keep_s = None
            if doc_ids is not None:
                dc = doc_ids[:, s:e]
                same_c = (dc.unsqueeze(-1) == dc.unsqueeze(-2)).unsqueeze(1)
                d_mat = d_mat * same_c
                if prev_doc_end is not None:
                    keep_s = (dc == prev_doc_end.unsqueeze(-1)).to(S.dtype).unsqueeze(1).unsqueeze(-1)
            M = (torch.matmul(K_c, K_c.transpose(-1, -2)) * d_mat * b_c.unsqueeze(-1)).masked_fill(~s_tril_c, 0.0)
            rhs = torch.cat([b_c.unsqueeze(-1) * V_c, b_c.unsqueeze(-1) * torch.exp(g_cum).unsqueeze(-1) * K_c], dim=-1)
            sol = torch.linalg.solve_triangular(eye_c + M, rhs, upper=False, unitriangular=True)
            if keep_s is not None:
                V_new = sol[..., : self.hd] - torch.matmul(sol[..., self.hd :], S) * keep_s
                q_s = torch.matmul(Q_c * torch.exp(g_cum).unsqueeze(-1), S) * keep_s
            else:
                V_new = sol[..., : self.hd] - torch.matmul(sol[..., self.hd :], S)
                q_s = torch.matmul(Q_c * torch.exp(g_cum).unsqueeze(-1), S)
            outs.append(q_s + torch.matmul(torch.matmul(Q_c, K_c.transpose(-1, -2)) * d_mat, V_new))
            if self.lint_weight > 0 and self.training:
                Sk_c = torch.matmul(K_c * torch.exp(g_cum).unsqueeze(-1), S)
                lint_acc = lint_acc + (b_c * (V_c - Sk_c).norm(dim=-1) * Sk_c.norm(dim=-1) / (S.flatten(-2).norm(dim=-1, keepdim=True) + 1e-6)).mean()
            g_end = g_cum[..., -1:]
            if doc_ids is not None:
                dc = doc_ids[:, s:e]
                end_doc = dc[:, -1:]
                same_end = (dc == end_doc).to(S.dtype).unsqueeze(1).unsqueeze(-1)
                carry_s = ((prev_doc_end == end_doc[:, 0]).to(S.dtype).view(B, 1, 1, 1) if prev_doc_end is not None else 1.0)
                S = (S * carry_s) * torch.exp(g_end).unsqueeze(-1) + torch.matmul((K_c * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1) * same_end).transpose(-1, -2), V_new)
                prev_doc_end = end_doc[:, 0]
            else:
                S = S * torch.exp(g_end).unsqueeze(-1) + torch.matmul((K_c * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)).transpose(-1, -2), V_new)

        aux = hor_aux
        if self.lint_weight > 0 and self.training:
            aux = aux + self.lint_weight * (lint_acc / max(1, n_chunks))
        if self.orth_weight > 0 and self.training:
            km = k.reshape(B * self.nh, T, self.hd)
            gram = torch.matmul(km.transpose(-1, -2), km) / max(1, T)
            aux = aux + self.orth_weight * ((gram - torch.eye(self.hd, device=q.device).unsqueeze(0)) ** 2).mean()
        y_cat = torch.cat(outs, dim=2)
        if spinor_phi_t is not None:
            y_cat = self._rot2d_spinor(spinor_phi_t, y_cat)
        y = self.gn(y_cat.to(x.dtype)) * F.silu(z)
        out_y = self.o_proj(y.transpose(1, 2).contiguous().view(B, T, D))
        if self.gdn_swa_window > 0:
            sq = self.swa_q(x).view(B, T, self.swa_nh, self.swa_hd).transpose(1, 2)
            sk = self.swa_k(x).view(B, T, self.swa_nkv, self.swa_hd).transpose(1, 2).repeat_interleave(2, dim=1)
            sv = self.swa_v(x).view(B, T, self.swa_nkv, self.swa_hd).transpose(1, 2).repeat_interleave(2, dim=1)
            idx_t = torch.arange(T, device=x.device)
            swa_m = (idx_t[:, None] >= idx_t[None, :]) & ((idx_t[:, None] - idx_t[None, :]) < self.gdn_swa_window)
            if doc_ids is not None:
                swa_m = swa_m.unsqueeze(0).unsqueeze(0) & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])
            else:
                swa_m = swa_m.unsqueeze(0).unsqueeze(0)
            sy = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=swa_m)
            out_y = out_y + torch.tanh(self.swa_gate).to(out_y.dtype) * self.swa_o(sy.transpose(1, 2).reshape(B, T, -1))
        return out_y, aux


class BatchedExperts(nn.Module):
    def __init__(self, n_experts: int, d: int, h: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(n_experts, d, h))
        self.w3 = nn.Parameter(torch.empty(n_experts, d, h))
        self.w2 = nn.Parameter(torch.empty(n_experts, h, d))


class AuxFreeSparseMoE(nn.Module):
    def __init__(self, cfg: ModelConfig, shared_experts=None, n_passes: int = 1):
        super().__init__()
        self.n_experts, self.top_k, self.n_passes, self.shared_expert = cfg.n_experts, cfg.top_k, n_passes, cfg.shared_expert
        self.n_parent = cfg.parent_experts if cfg.parent_experts > 0 else cfg.n_experts
        self.n_extra = cfg.n_experts - self.n_parent
        assert self.n_extra >= 0, f"n_experts ({cfg.n_experts}) < parent_experts ({self.n_parent})"
        if self.n_extra > 0:
            assert cfg.top_k == 1, f"Hierarchical split requires top_k=1, got {cfg.top_k}"
        self.topk1_ste = cfg.topk1_ste
        self.router_ss_aste = bool(cfg.router_ss_aste)
        self.freeze_parent_router = cfg.freeze_parent_router
        self.skip_expert_tau = float(cfg.skip_expert_tau)
        self.moe_dynamic_top_p = float(cfg.moe_dynamic_top_p)
        self.moe_target_avg_k = float(cfg.moe_target_avg_k)
        self.router_z_loss = float(cfg.router_z_loss)
        self._last_z_loss = None
        self.moe_thought_router = bool(cfg.moe_thought_router)
        self.loop_sparse_moe_frac = float(cfg.loop_sparse_moe_frac)
        self.mlp_pass_adapter = bool(cfg.mlp_pass_adapter)
        if self.mlp_pass_adapter:
            self.pass_mlp_gain = nn.Parameter(torch.zeros(max(1, n_passes), 1))
        if self.moe_thought_router:
            self.thought_proj = nn.Linear(cfg.d, self.n_parent, bias=False)
            nn.init.zeros_(self.thought_proj.weight)
        if self.moe_dynamic_top_p > 0.0 and self.top_k == 1:
            self.dyn_k2_gate = nn.Parameter(torch.zeros(1))
            self.register_buffer("dyn_p_thresh", torch.full((max(1, n_passes),), self.moe_dynamic_top_p, dtype=torch.float32))
            self.register_buffer("_pending_k2_sum", torch.zeros(max(1, n_passes), dtype=torch.float32), persistent=False)
            self.register_buffer("_pending_k2_n", torch.zeros(max(1, n_passes), dtype=torch.float32), persistent=False)
            self._last_k2_frac = 0.0
        self.grouped_moe = bool(cfg.grouped_moe)
        self.swiglu_clamp = float(cfg.swiglu_clamp)
        self.use_fp8 = False
        self.routers = nn.ModuleList([nn.Linear(cfg.d, self.n_parent, bias=False) for _ in range(n_passes)])
        if self.freeze_parent_router:
            self.routers.requires_grad_(False)
        self.register_buffer("router_bias", torch.zeros(n_passes, self.n_parent, dtype=torch.float32))
        self.register_buffer("_pending_counts", torch.zeros(n_passes, self.n_parent, dtype=torch.float32), persistent=False)
        if self.n_extra > 0:
            self.register_buffer("split_parent", torch.full((n_passes, self.n_extra), -1, dtype=torch.int64))
            self.register_buffer("split_axis", torch.zeros((n_passes, self.n_extra), dtype=torch.int64))
            self.register_buffer("split_cut", torch.full((n_passes, self.n_extra), float("inf"), dtype=torch.float32))
            self.register_buffer("split_child", torch.arange(self.n_parent, cfg.n_experts, dtype=torch.int64).unsqueeze(0).expand(n_passes, -1).clone())
        self.experts = shared_experts if shared_experts is not None else BatchedExperts(cfg.n_experts, cfg.d, cfg.h_exp)
        if cfg.shared_expert:
            self.sw1 = nn.Linear(cfg.d, cfg.h_exp, bias=False)
            self.sw3 = nn.Linear(cfg.d, cfg.h_exp, bias=False)
            self.sw2 = nn.Linear(cfg.h_exp, cfg.d, bias=False)
            if cfg.shared_token_gate:
                self.sh_gate = nn.Linear(cfg.d, 1, bias=True)
                nn.init.zeros_(self.sh_gate.weight)
                nn.init.zeros_(self.sh_gate.bias)
            else:
                self.sh_gate = None
        else:
            self.sh_gate = None

    def forward(self, x, pass_idx: int = 0, delta_z: torch.Tensor | None = None):
        B, T, D = x.shape
        p_idx = min(pass_idx, self.n_passes - 1)
        flat = x.reshape(-1, D)
        logits = self.routers[p_idx](flat).float()
        if self.moe_thought_router and delta_z is not None:
            logits = logits + self.thought_proj(delta_z.reshape(-1, D)).float()
        if self.training and self.router_z_loss > 0.0 and not self.freeze_parent_router:
            self._last_z_loss = self.router_z_loss * logits.logsumexp(dim=-1).pow(2).mean()
        else:
            self._last_z_loss = None
        if self.router_ss_aste:
            logits_c = 10.0 * torch.tanh(logits / 10.0)
            probs = torch.sigmoid(logits_c)
        else:
            probs = F.softmax(logits, dim=-1)
        _, parent_idx = torch.topk(probs + self.router_bias[p_idx].unsqueeze(0), self.top_k, dim=-1)
        topk_w = torch.gather(probs, -1, parent_idx)
        raw_prob = topk_w
        if self.router_ss_aste:
            if self.top_k == 1:
                topk_w = (1.0 + (topk_w - topk_w.detach())).to(x.dtype)
            else:
                topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)
        elif self.top_k == 1 and self.topk1_ste:
            topk_w = (topk_w / topk_w.detach().clamp(min=1e-6)).to(x.dtype)
        else:
            topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
        keep_mask = (raw_prob >= self.skip_expert_tau) if self.skip_expert_tau > 0.0 else None
        if keep_mask is not None:
            topk_w = topk_w * keep_mask.to(topk_w.dtype)
        if self.training and not self.freeze_parent_router:
            with torch.no_grad():
                counts = F.one_hot(parent_idx.reshape(-1), num_classes=self.n_parent).sum(dim=0).float()
                self._pending_counts[p_idx].add_(counts)
        if self.n_extra > 0:
            with torch.no_grad():
                centered = logits.detach() - logits.detach().mean(dim=-1, keepdim=True)
                ids = parent_idx.squeeze(-1)
                sp = self.split_parent[p_idx]
                sa = self.split_axis[p_idx]
                sc = self.split_cut[p_idx]
                sch = self.split_child[p_idx]
                vals = centered.index_select(1, sa)
                for r in range(self.n_extra):
                    ids = torch.where((ids == sp[r]) & (vals[:, r] > sc[r]), sch[r], ids)
                topk_idx = ids.unsqueeze(-1)
        else:
            topk_idx = parent_idx
        out = torch.zeros_like(flat)
        act_idx = None
        if pass_idx >= 1 and 0.0 < self.loop_sparse_moe_frac < 1.0 and flat.shape[0] > 1:
            score = (delta_z.reshape(-1, D) if delta_z is not None else flat).detach().float().norm(dim=-1)
            k_act = max(1, int(flat.shape[0] * self.loop_sparse_moe_frac))
            act_idx = torch.topk(score, k_act, sorted=False).indices
            flat_r = flat[act_idx]
            topk_idx_r = topk_idx[act_idx]
            topk_w_r = topk_w[act_idx]
            keep_mask_r = keep_mask[act_idx] if keep_mask is not None else None
        else:
            flat_r, topk_idx_r, topk_w_r, keep_mask_r = flat, topk_idx, topk_w, keep_mask
        out_r = torch.zeros_like(flat_r)
        if self.grouped_moe and flat_r.is_cuda and hasattr(F, "grouped_mm") and _cuda_cap_ge(flat_r.device, 9, 0):
            if self.top_k == 1:
                ids = topk_idx_r.squeeze(-1)
                order = torch.argsort(ids)
                inv_order = torch.empty_like(order)
                inv_order.scatter_(0, order, torch.arange(order.numel(), device=order.device))
                x_sorted = flat_r[order].bfloat16()
                counts = ids.new_zeros(self.n_experts)
                counts.scatter_add_(0, ids, torch.ones_like(ids))
                offs = counts.cumsum(0).to(torch.int32)
                h1 = F.grouped_mm(x_sorted, self.experts.w1.bfloat16(), offs=offs)
                h3 = F.grouped_mm(x_sorted, self.experts.w3.bfloat16(), offs=offs)
                h_e = self._swiglu(h1, h3)
                o_sorted = F.grouped_mm(h_e, self.experts.w2.bfloat16(), offs=offs)
                out_r = (o_sorted[inv_order] * topk_w_r.squeeze(-1).unsqueeze(-1)).to(flat_r.dtype)
            else:
                ids = topk_idx_r.reshape(-1)
                w_flat = topk_w_r.reshape(-1, 1)
                flat_rep = flat_r.repeat_interleave(self.top_k, dim=0)
                order = torch.argsort(ids)
                inv_order = torch.empty_like(order)
                inv_order.scatter_(0, order, torch.arange(order.numel(), device=order.device))
                x_sorted = flat_rep[order].bfloat16()
                counts = ids.new_zeros(self.n_experts)
                counts.scatter_add_(0, ids, torch.ones_like(ids))
                offs = counts.cumsum(0).to(torch.int32)
                h1 = F.grouped_mm(x_sorted, self.experts.w1.bfloat16(), offs=offs)
                h3 = F.grouped_mm(x_sorted, self.experts.w3.bfloat16(), offs=offs)
                h_e = self._swiglu(h1, h3)
                o_sorted = F.grouped_mm(h_e, self.experts.w2.bfloat16(), offs=offs)
                out_r = (o_sorted[inv_order] * w_flat).view(flat_r.shape[0], self.top_k, D).sum(dim=1).to(flat_r.dtype)
        else:
            for ei in range(self.n_experts):
                mask = (topk_idx_r == ei) & keep_mask_r if keep_mask_r is not None else (topk_idx_r == ei)
                if not mask.any():
                    continue
                tok_idx, k_pos = torch.where(mask)
                xi = flat_r[tok_idx]
                if self.use_fp8 and xi.is_cuda and xi.shape[0] >= 16 and torch.cuda.get_device_capability(xi.device) >= (8, 9):
                    m_orig = xi.shape[0]
                    m_pad = ((m_orig + 15) // 16) * 16
                    xi_p = F.pad(xi, (0, 0, 0, m_pad - m_orig)) if m_pad != m_orig else xi
                    h1 = _FP8LinearFn.apply(xi_p, self.experts.w1[ei].t(), None)
                    h3 = _FP8LinearFn.apply(xi_p, self.experts.w3[ei].t(), None)
                    h_e = self._swiglu(h1, h3)
                    o_e = _FP8LinearFn.apply(h_e, self.experts.w2[ei].t(), None)[:m_orig]
                    out_r.index_add_(0, tok_idx, o_e * topk_w_r[tok_idx, k_pos].unsqueeze(-1))
                else:
                    h_e = self._swiglu(xi @ self.experts.w1[ei], xi @ self.experts.w3[ei])
                    out_r.index_add_(0, tok_idx, (h_e @ self.experts.w2[ei]) * topk_w_r[tok_idx, k_pos].unsqueeze(-1))
        if act_idx is not None:
            out.index_copy_(0, act_idx, out_r)
        else:
            out = out_r
        if self.shared_expert:
            sh = self.sw2(self._swiglu(self.sw1(flat), self.sw3(flat)))
            if self.sh_gate is not None:
                sh = sh * (2.0 * torch.sigmoid(self.sh_gate(flat)))
            out = out + sh
        if self.top_k == 1 and self.moe_dynamic_top_p > 0.0:
            _, top2_idx = torch.topk(probs + self.router_bias[p_idx].unsqueeze(0), min(2, self.n_parent), dim=-1)
            if top2_idx.shape[-1] == 2:
                k2_parent = top2_idx[:, 1]
                k2_w = torch.gather(probs, -1, k2_parent.unsqueeze(-1)).to(out.dtype)
                if self.n_extra > 0:
                    with torch.no_grad():
                        k2_centered = logits.detach() - logits.detach().mean(dim=-1, keepdim=True)
                        k2_ids = k2_parent
                        sp = self.split_parent[p_idx]
                        sa = self.split_axis[p_idx]
                        sc = self.split_cut[p_idx]
                        sch = self.split_child[p_idx]
                        k2_vals = k2_centered.index_select(1, sa)
                        for r in range(self.n_extra):
                            k2_ids = torch.where((k2_ids == sp[r]) & (k2_vals[:, r] > sc[r]), sch[r], k2_ids)
                else:
                    k2_ids = k2_parent
                p_thresh = self.dyn_p_thresh[p_idx]
                uncertain_bool = raw_prob.squeeze(-1) < p_thresh
                if self.training:
                    with torch.no_grad():
                        k2_frac_t = uncertain_bool.float().mean()
                        self._pending_k2_sum[p_idx].add_(k2_frac_t)
                        self._pending_k2_n[p_idx].add_(1.0)
                        self._last_k2_t = k2_frac_t.detach()
                uncertain = uncertain_bool.unsqueeze(-1).to(out.dtype)
                if self.grouped_moe and flat.is_cuda and hasattr(F, "grouped_mm") and _cuda_cap_ge(flat.device, 9, 0):
                    u_idx = torch.nonzero(uncertain_bool, as_tuple=False).squeeze(-1)
                    k2_out = torch.zeros_like(out)
                    if u_idx.numel() > 0:
                        k2_ids_u = k2_ids[u_idx]
                        k2_order = torch.argsort(k2_ids_u)
                        k2_inv = torch.empty_like(k2_order)
                        k2_inv.scatter_(0, k2_order, torch.arange(k2_order.numel(), device=k2_order.device))
                        k2_sorted = flat[u_idx][k2_order].bfloat16()
                        k2_counts = k2_ids_u.new_zeros(self.n_experts)
                        k2_counts.scatter_add_(0, k2_ids_u, torch.ones_like(k2_ids_u))
                        k2_offs = k2_counts.cumsum(0).to(torch.int32)
                        k2_h1 = F.grouped_mm(k2_sorted, self.experts.w1.bfloat16(), offs=k2_offs)
                        k2_h3 = F.grouped_mm(k2_sorted, self.experts.w3.bfloat16(), offs=k2_offs)
                        k2_o = F.grouped_mm(self._swiglu(k2_h1, k2_h3), self.experts.w2.bfloat16(), offs=k2_offs)
                        k2_out[u_idx] = k2_o[k2_inv].to(out.dtype)
                else:
                    k2_out = torch.zeros_like(out)
                    for e_id in range(self.n_experts):
                        m_e = (k2_ids == e_id) & (uncertain.squeeze(-1) > 0)
                        if m_e.any():
                            xm = flat[m_e]
                            k2_out[m_e] = (self._swiglu(xm @ self.experts.w1[e_id], xm @ self.experts.w3[e_id]) @ self.experts.w2[e_id]).to(out.dtype)
                out = out + torch.tanh(self.dyn_k2_gate).to(out.dtype) * k2_w * uncertain * k2_out
        if self.mlp_pass_adapter:
            out = out * (1.0 + torch.tanh(self.pass_mlp_gain[p_idx]).to(out.dtype))
        return out.view(B, T, D)

    def _swiglu(self, h1: torch.Tensor, h3: torch.Tensor) -> torch.Tensor:
        if self.swiglu_clamp > 0.0:
            return F.silu(h1.clamp(max=self.swiglu_clamp)) * h3.clamp(-self.swiglu_clamp, self.swiglu_clamp)
        return F.silu(h1) * h3

    def update_router_bias(self, lr: float = 1e-3):
        with torch.no_grad():
            if self.moe_target_avg_k > 1.0 and hasattr(self, "dyn_p_thresh"):
                target_k2 = max(0.0, min(1.0, self.moe_target_avg_k - 1.0))
                for p_idx in range(self.n_passes):
                    n_s = self._pending_k2_n[p_idx]
                    has_s = n_s > 0
                    actual_k2 = self._pending_k2_sum[p_idx] / n_s.clamp(min=1.0)
                    new_thresh = (self.dyn_p_thresh[p_idx] + 0.02 * (target_k2 - actual_k2)).clamp(0.01, 0.95)
                    self.dyn_p_thresh[p_idx].copy_(torch.where(has_s, new_thresh, self.dyn_p_thresh[p_idx]))
                    self._pending_k2_sum[p_idx].zero_()
                    self._pending_k2_n[p_idx].zero_()
            if getattr(self, "freeze_parent_router", False) or lr <= 0.0:
                self._pending_counts.zero_()
                return
            # Wave-B winner: Capacity-Weighted Relative-Error Arcee SMEBU + finite split_cut guard
            if hasattr(self, "split_cut"):
                sc = self.split_cut.data
                if not torch.isfinite(sc).all():
                    sc.copy_(torch.where(torch.isfinite(sc), sc, torch.zeros_like(sc)))
            if not hasattr(self, "_smebu_vel"):
                self._smebu_vel = torch.zeros_like(self.router_bias, dtype=torch.float32)
            for p_idx in range(self.n_passes):
                tot = self._pending_counts[p_idx].sum()
                has_tot = tot > 0
                load = self._pending_counts[p_idx] / tot.clamp(min=1.0)
                cap = torch.ones(self.n_parent, dtype=torch.float32, device=load.device)
                if hasattr(self, "split_parent"):
                    sp_row = self.split_parent[p_idx]
                    for p_id in sp_row.tolist():
                        if 0 <= int(p_id) < self.n_parent:
                            cap[int(p_id)] += 1.0
                tgt_p = cap / cap.sum().clamp(min=1.0)
                rel_err = (tgt_p - load) / tgt_p.clamp(min=1e-6)
                nv = 0.9 * self._smebu_vel[p_idx].to(load.device) + 0.1 * torch.tanh(rel_err * 2.0)
                self._smebu_vel[p_idx].copy_(torch.where(has_tot, nv, self._smebu_vel[p_idx].to(load.device)))
                upd = (self.router_bias[p_idx] + lr * nv).clamp(-1.0, 1.0)
                upd = upd - upd.mean()
                self.router_bias[p_idx].copy_(torch.where(has_tot, upd, self.router_bias[p_idx]))
                self._pending_counts[p_idx].zero_()


class xHCSinkhorn(nn.Module):
    def __init__(self, n_streams: int = 4, break_sym: bool = False, dynamic_mhc: bool = False, d: int = 0, pc_cbxhc: bool = False, n_passes: int = 1, role_plane: tuple[int, int] = (0, 1)):
        super().__init__()
        self.h_pre = nn.Parameter(torch.tensor([1.0] + [0.0] * (n_streams - 1)))
        self.h_post = nn.Parameter(torch.tensor([1.0] + [0.0] * (n_streams - 1)))
        init_log = torch.full((n_streams, n_streams), -6.0)
        init_log.fill_diagonal_(5.0)
        if break_sym and n_streams >= 4:
            with torch.no_grad():
                self.h_pre[2] = 1e-3
                self.h_pre[3] = -1e-3
                self.h_post[2] = 1e-3
                self.h_post[3] = -1e-3
            init_log[2, 3] = -5.5
            init_log[3, 2] = -6.5
        self.log_h = nn.Parameter(init_log)
        self.dynamic_mhc = bool(dynamic_mhc and d > 0)
        if self.dynamic_mhc:
            self.mhc_down = nn.Linear(d, 16, bias=False)
            self.mhc_pre = nn.Linear(16, n_streams, bias=False)
            self.mhc_post = nn.Linear(16, n_streams, bias=False)
            self.mhc_log_h = nn.Linear(16, n_streams * n_streams, bias=False)
            nn.init.zeros_(self.mhc_pre.weight); nn.init.zeros_(self.mhc_post.weight); nn.init.zeros_(self.mhc_log_h.weight)
        self.pc_cbxhc = bool(pc_cbxhc and n_streams >= 4)
        self._n_streams = n_streams
        if self.pc_cbxhc:
            max_p = max(1, int(n_passes))
            self.cbxhc_alpha_rot = nn.Parameter(torch.zeros(1))
            self.cbxhc_beta_rw = nn.Parameter(torch.zeros(1))
            s_init = torch.zeros(max_p, n_streams, n_streams)
            i_p, j_p = role_plane
            s_init[:, i_p, j_p] = 0.5
            self.cbxhc_S = nn.Parameter(s_init)
            self.cbxhc_u = nn.Parameter(torch.zeros(max_p, n_streams))
            self.cbxhc_v = nn.Parameter(torch.zeros(max_p, n_streams))
            self.register_buffer("_eye_n", torch.eye(n_streams, dtype=torch.float32), persistent=False)

    def read(self, streams, pass_idx: int = 0):
        hp_base = self.h_pre
        if self.pc_cbxhc and pass_idx < 2:
            p = min(pass_idx, self.cbxhc_S.shape[0] - 1)
            hp_base = hp_base + torch.tanh(self.cbxhc_beta_rw) * self.cbxhc_u[p]
        if not self.dynamic_mhc:
            return torch.einsum("n,btnd->btd", hp_base.to(streams.dtype), streams)
        h_feat = F.silu(self.mhc_down(streams[:, :, 0, :]))
        hp = hp_base.to(streams.dtype) + self.mhc_pre(h_feat).to(streams.dtype)
        return torch.einsum("btn,btnd->btd", hp, streams)

    def write(self, streams, delta, pass_idx: int = 0):
        hp_post_base = self.h_post
        Q = None
        if self.pc_cbxhc and pass_idx < 2:
            p = min(pass_idx, self.cbxhc_S.shape[0] - 1)
            hp_post_base = hp_post_base + torch.tanh(self.cbxhc_beta_rw) * self.cbxhc_v[p]
            S_p = self.cbxhc_S[p].float()
            A = torch.tanh(self.cbxhc_alpha_rot).float() * (S_p - S_p.t())
            eye = self._eye_n
            Q = torch.linalg.solve(eye + A, eye - A)
        if not self.dynamic_mhc:
            M = self.log_h.float()
            for _ in range(3):
                M = M - torch.logsumexp(M, dim=-1, keepdim=True)
                M = M - torch.logsumexp(M, dim=-2, keepdim=True)
            T_mat = torch.exp(M)
            if Q is not None:
                T_mat = Q @ T_mat
            return torch.einsum("ij,btjd->btid", T_mat.to(streams.dtype), streams) + torch.einsum("n,btd->btnd", hp_post_base.to(streams.dtype), delta)
        B, T, n, _ = streams.shape
        h_feat = F.silu(self.mhc_down(streams[:, :, 0, :]))
        M = self.log_h.float().view(1, 1, n, n) + self.mhc_log_h(h_feat).float().view(B, T, n, n)
        for _ in range(3):
            M = M - torch.logsumexp(M, dim=-1, keepdim=True)
            M = M - torch.logsumexp(M, dim=-2, keepdim=True)
        T_mat = torch.exp(M)
        if Q is not None:
            T_mat = torch.einsum("ij,btjk->btik", Q, T_mat)
        hpost = hp_post_base.to(streams.dtype) + self.mhc_post(h_feat).to(streams.dtype)
        return torch.einsum("btij,btjd->btid", T_mat.to(streams.dtype), streams) + torch.einsum("btn,btd->btnd", hpost, delta)


def _rms_scale(h: torch.Tensor) -> torch.Tensor:
    return h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6).detach().to(h.dtype)


class AureliusZeroBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, is_attn: bool, shared_experts=None, n_passes: int = 1):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d), RMSNorm(cfg.d)
        self.mix = CausalSelfAttn(cfg) if is_attn else ChunkGDN(cfg)
        self.moe = AuxFreeSparseMoE(cfg, shared_experts=shared_experts, n_passes=n_passes)
        self.is_attn = is_attn
        self.n_passes = n_passes
        self.use_xhc = cfg.use_xhc
        self.cp_dves = bool(cfg.cp_dves and n_passes > 1)
        self.sage_clr = bool(cfg.sage_clr and n_passes > 1)
        self.rms_vis_scale = cfg.rms_vis_scale
        if cfg.use_xhc:
            rp_mix = (0, 2) if is_attn else (0, 1)
            self.xhc1 = xHCSinkhorn(4, break_sym=cfg.xhc_break_sym, dynamic_mhc=cfg.xhc_dynamic_mhc, d=cfg.d, pc_cbxhc=cfg.pc_cbxhc, n_passes=n_passes, role_plane=rp_mix)
            self.xhc2 = xHCSinkhorn(4, break_sym=cfg.xhc_break_sym, dynamic_mhc=cfg.xhc_dynamic_mhc, d=cfg.d, pc_cbxhc=cfg.pc_cbxhc, n_passes=n_passes, role_plane=(0, 3))
        if n_passes > 1:
            self.pass_emb = nn.Embedding(n_passes, cfg.d)
            self.pass_gate = nn.Parameter(torch.zeros(1))
        if self.cp_dves:
            if is_attn:
                self.beta_v = nn.Parameter(torch.zeros(1))
                self.alpha_diff = nn.Parameter(torch.zeros(1))
                self.u_proj = nn.Linear(cfg.d, cfg.d, bias=False)
            else:
                self.kappa_surp = nn.Parameter(torch.zeros(1))
        if self.sage_clr:
            self.psi_esc = nn.Parameter(torch.zeros(1))
        self.canon_a = bool(cfg.canon_a)
        if self.canon_a:
            self.canon_conv = nn.Conv1d(cfg.d, cfg.d, kernel_size=4, groups=cfg.d, bias=False)
            self.canon_gate = nn.Parameter(torch.zeros(1))

    def _apply_canon(self, z: torch.Tensor) -> torch.Tensor:
        if not self.canon_a:
            return z
        # Causal depthwise conv1d over sequence dimension [B, T, D]
        zc = F.pad(z.transpose(1, 2), (3, 0))
        conv_out = self.canon_conv(zc).transpose(1, 2)
        return z + torch.tanh(self.canon_gate).to(z.dtype) * conv_out

    def forward(self, x, pass_idx: int = 0, pos_ids=None, attn_mask=None, cu_seqlens=None, doc_ids=None, delta_z=None, v0=None, return_v=False):
        if self.use_xhc:
            # x is [B, T, 4, D]
            if self.n_passes > 1:
                p_idx = min(pass_idx, self.n_passes - 1)
                pe = (self.pass_gate.to(x.dtype) * self.pass_emb.weight[p_idx].to(x.dtype)).view(1, 1, 1, -1)
                x = x + F.pad(pe.transpose(-2, -1), (0, 3)).transpose(-2, -1)
            xin = self.xhc1.read(x, pass_idx=pass_idx)
            xin_n1 = self._apply_canon(self.n1(xin))
            v_out = None
            if self.is_attn:
                mix_out = self.mix(xin_n1, pos_ids=pos_ids, attn_mask=attn_mask, cu_seqlens=cu_seqlens, v0=v0, return_v=return_v)
                if return_v:
                    my, v_out = mix_out
                else:
                    my = mix_out
                aux = x.new_zeros((), dtype=torch.float32)
            else:
                my, aux = self.mix(xin_n1, cu_seqlens=cu_seqlens, doc_ids=doc_ids, pos_ids=pos_ids)
            if self.cp_dves and pass_idx > 0:
                if self.is_attn:
                    u_dir = self.u_proj(my)
                    d_dir = my - xin
                    if self.rms_vis_scale:
                        u_dir = u_dir / _rms_scale(u_dir) * _rms_scale(xin)
                        d_dir = d_dir / _rms_scale(d_dir) * _rms_scale(xin)
                    delta_mix = self.beta_v.to(my.dtype) * u_dir - self.alpha_diff.to(my.dtype) * d_dir
                else:
                    s_dir = (my - xin).detach()
                    if self.rms_vis_scale:
                        s_dir = s_dir / _rms_scale(s_dir) * _rms_scale(xin)
                    delta_mix = self.kappa_surp.to(my.dtype) * s_dir
                my = my + delta_mix
            x = self.xhc1.write(x, my, pass_idx=pass_idx)
            xin_moe = self.xhc2.read(x, pass_idx=pass_idx)
            moe_out = self.moe(self.n2(xin_moe), pass_idx=pass_idx, delta_z=delta_z)
            if self.sage_clr and pass_idx > 0:
                drift = (moe_out - xin_moe).norm(dim=-1, keepdim=True)
                k_esc = max(1, moe_out.shape[1] // 4)
                thresh = torch.topk(drift, k_esc, dim=1).values[:, -1:, :]
                esc_mask = (drift >= thresh).to(moe_out.dtype)
                m_dir = esc_mask * moe_out
                if self.rms_vis_scale:
                    m_dir = m_dir / _rms_scale(m_dir) * _rms_scale(xin_moe)
                moe_out = moe_out + self.psi_esc.to(moe_out.dtype) * m_dir
            x = self.xhc2.write(x, moe_out, pass_idx=pass_idx)
            if self.moe._last_z_loss is not None:
                aux = aux + self.moe._last_z_loss
            return (x, aux, v_out) if return_v else (x, aux)
        if self.n_passes > 1:
            p_idx = min(pass_idx, self.n_passes - 1)
            x = x + self.pass_gate.to(x.dtype) * self.pass_emb.weight[p_idx].to(x.dtype)
        x_n1 = self._apply_canon(self.n1(x))
        v_out = None
        if self.is_attn:
            mix_out = self.mix(x_n1, pos_ids=pos_ids, attn_mask=attn_mask, cu_seqlens=cu_seqlens, v0=v0, return_v=return_v)
            if return_v:
                my, v_out = mix_out
            else:
                my = mix_out
            aux = x.new_zeros((), dtype=torch.float32)
        else:
            my, aux = self.mix(x_n1, cu_seqlens=cu_seqlens, doc_ids=doc_ids, pos_ids=pos_ids)
        if self.cp_dves and pass_idx > 0:
            if self.is_attn:
                my = my + self.beta_v.to(my.dtype) * self.u_proj(my) - self.alpha_diff.to(my.dtype) * (my - x)
            else:
                my = my + self.kappa_surp.to(my.dtype) * (my - x).detach()
        x = x + my
        moe_out = self.moe(self.n2(x), pass_idx=pass_idx, delta_z=delta_z)
        if self.moe._last_z_loss is not None:
            aux = aux + self.moe._last_z_loss
        if self.sage_clr and pass_idx > 0:
            drift = (moe_out - x).norm(dim=-1, keepdim=True)
            k_esc = max(1, moe_out.shape[1] // 4)
            thresh = torch.topk(drift, k_esc, dim=1).values[:, -1:, :]
            esc_mask = (drift >= thresh).to(moe_out.dtype)
            moe_out = moe_out + self.psi_esc.to(moe_out.dtype) * esc_mask * moe_out
        x = x + moe_out
        return (x, aux, v_out) if return_v else (x, aux)


class EngramMemory(nn.Module):
    """O(1) hashed bigram/trigram conditional memory (arXiv:2601.07372) with zero-init output."""
    def __init__(self, n_slots: int, engram_dim: int, d: int):
        super().__init__()
        self.n_slots = int(n_slots)
        self.engram_table = nn.Embedding(self.n_slots, engram_dim)
        nn.init.normal_(self.engram_table.weight, 0.0, 0.02)
        self.engram_gate = nn.Linear(d, 1, bias=True)
        nn.init.zeros_(self.engram_gate.weight)
        nn.init.zeros_(self.engram_gate.bias)
        self.engram_out = nn.Linear(engram_dim, d, bias=False)
        nn.init.zeros_(self.engram_out.weight)

    def forward(self, idx: torch.Tensor, h: torch.Tensor, pos_ids=None) -> torch.Tensor:
        idx64 = idx.to(torch.int64)
        p1 = F.pad(idx64[:, :-1], (1, 0), value=0)
        p2 = F.pad(idx64, (2, 0), value=0)[:, :-2]
        if pos_ids is not None:
            p1 = p1.masked_fill(pos_ids < 1, 0)
            p2 = p2.masked_fill(pos_ids < 2, 0)
        h2 = (((idx64 * 1315423911) ^ (p1 * 2654435761)) & 0x7FFFFFFF) % self.n_slots
        h3 = (((idx64 * 2246822519) ^ (p1 * 3266489917) ^ (p2 * 668265263)) & 0x7FFFFFFF) % self.n_slots
        e = (self.engram_table(h2) + self.engram_table(h3)).to(h.dtype)
        gate = torch.sigmoid(self.engram_gate(h))
        return gate * self.engram_out(e)


class CrossPassAttnResCtrl(nn.Module):
    """Zero-shock rank-r gated cross-pass AttnRes controller (CO-CPAR)."""
    def __init__(self, d: int, rank: int = 64):
        super().__init__()
        self.q_ar = nn.Parameter(torch.zeros(d))
        self.w_h = nn.Linear(d, rank, bias=False)
        self.w_m = nn.Linear(d, rank, bias=False)
        self.co_cpar_out = nn.Linear(rank, d, bias=False)
        nn.init.zeros_(self.co_cpar_out.weight)

    def forward(self, hs: torch.Tensor, prev_states: list[torch.Tensor]) -> torch.Tensor:
        def _rn(t: torch.Tensor) -> torch.Tensor:
            tf = t.float()
            return (tf * torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(t.dtype)

        prev_norm = [_rn(s) for s in prev_states]
        m = None
        if _fla_fused_attnres is not None and hs.is_cuda:
            try:
                m = _fla_fused_attnres(self.q_ar.to(hs.dtype), prev_norm, torch.ones_like(self.q_ar, dtype=hs.dtype))
            except Exception:
                m = None
        if m is None:
            H_stack = torch.stack(prev_norm, dim=2)
            aw = torch.softmax(torch.einsum("d,btsd->bts", self.q_ar.to(hs.dtype), H_stack).float(), dim=-1).to(hs.dtype)
            m = torch.einsum("bts,btsd->btd", aw, H_stack)
        hs_n = _rn(hs)
        m_n = _rn(m)
        return self.co_cpar_out(F.silu(self.w_h(hs_n)) * self.w_m(m_n))


def _compute_knapsack_ckpt_mask(
    exec_plan: list[tuple[int, int]],
    blocks: nn.ModuleList,
    ckpt_frac: float,
    gdn_ms: float,
    gdn_mem: float,
    gqa_ms: float,
    gqa_mem: float,
) -> tuple[bool, ...]:
    """Exact 0/1 Knapsack DP selecting which blocks to leave uncheckpointed to maximize saved recompute_ms."""
    n = len(exec_plan)
    if n == 0 or ckpt_frac >= 1.0:
        return (True,) * n
    if ckpt_frac <= 0.0:
        return (False,) * n
    naive_unckpt = [i for i in range(n) if not (int((i + 1) * ckpt_frac) > int(i * ckpt_frac))]
    items = [(gqa_mem, gqa_ms) if blocks[bi].is_attn else (gdn_mem, gdn_ms) for bi, _ in exec_plan]
    budget_gib = sum(items[i][0] for i in naive_unckpt)
    unit = 0.01  # 0.01 GiB quantization
    cap = max(0, int(round(budget_gib / unit)))
    weights = [max(1, int(round(m / unit))) for m, _ in items]
    values = [float(v) for _, v in items]
    dp = [0.0] * (cap + 1)
    keep = [[False] * (cap + 1) for _ in range(n)]
    for i in range(n):
        w_i, v_i = weights[i], values[i]
        if w_i > cap:
            continue
        for c in range(cap, w_i - 1, -1):
            cand = dp[c - w_i] + v_i
            if cand > dp[c]:
                dp[c] = cand
                keep[i][c] = True
    unckpt = set()
    c = cap
    for i in range(n - 1, -1, -1):
        if keep[i][c]:
            unckpt.add(i)
            c -= weights[i]
    return tuple(i not in unckpt for i in range(n))


def _relph_apply_step(
    h: torch.Tensor,
    h_prev: torch.Tensor,
    p_state: torch.Tensor,
    gamma: torch.Tensor,
    eta: torch.Tensor,
    c_val: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Relativistic momentum + Cauchy-midpoint overshoot brake for looped core passes."""
    f = h - h_prev
    f_n2 = f.float().pow(2).sum(dim=-1, keepdim=True)
    p_n2 = p_state.float().pow(2).sum(dim=-1, keepdim=True)
    dot = (p_state.float() * f.float()).sum(dim=-1, keepdim=True)
    align = dot / (torch.sqrt(p_n2 * f_n2) + 1e-6)
    g_k = torch.sigmoid(gamma).float()
    e_k = F.softplus(eta).float()
    f_eff = f.float() * torch.rsqrt(1.0 + f_n2 / (4.0 * c_val * c_val))
    p_mom = g_k * p_state.float() + e_k * f_eff
    p_brk = (0.5 * e_k / (1.0 + g_k)) * f_eff
    p_next = torch.where(align < 0.0, p_brk, p_mom)
    v = p_next * torch.rsqrt(1.0 + p_next.pow(2).sum(dim=-1, keepdim=True) / (c_val * c_val))
    return (h_prev.float() + v).to(h.dtype), p_next.to(h.dtype)


class AureliusZeroLM(nn.Module):
    def __init__(self, cfg: ModelConfig, act_ckpt: bool = False):
        super().__init__()
        self.cfg = cfg
        self.act_ckpt = act_ckpt
        self._ckpt_mask_cache: dict = {}
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d)
        self.blocks = nn.ModuleList()
        shared = None
        for i in range(cfg.n_layers):
            is_attn = (i + 1) % 4 == 0
            in_core = cfg.loop_core > 0 and cfg.loop_prelude <= i < (cfg.loop_prelude + cfg.loop_core)
            n_p = cfg.loop_passes if in_core else 1
            if cfg.tied_g2:
                if i % 2 == 0:
                    shared = BatchedExperts(cfg.n_experts, cfg.d, cfg.h_exp)
                self.blocks.append(AureliusZeroBlock(cfg, is_attn, shared_experts=shared, n_passes=n_p))
            else:
                self.blocks.append(AureliusZeroBlock(cfg, is_attn, shared_experts=None, n_passes=n_p))
        self.norm = RMSNorm(cfg.d)
        if cfg.loop_h0_anchor:
            self.h0_anchor_gate = nn.Parameter(torch.zeros(1))
        if cfg.loop_token_recycle_gate:
            self.recycle_proj = nn.Linear(cfg.d, 1, bias=True)
            self.recycle_alpha = nn.Parameter(torch.zeros(1))
        if cfg.workspace_slots > 0:
            self.ws_init = nn.Parameter(torch.randn(1, cfg.workspace_slots, cfg.workspace_dim) * 0.02)
            self.ws_q = nn.Linear(cfg.d, cfg.workspace_dim, bias=False)
            self.ws_k = nn.Linear(cfg.workspace_dim, cfg.workspace_dim, bias=False)
            self.ws_v = nn.Linear(cfg.workspace_dim, cfg.workspace_dim, bias=False)
            self.ws_out = nn.Linear(cfg.workspace_dim, cfg.d, bias=False)
            nn.init.zeros_(self.ws_out.weight)
            self.ws_write_q = nn.Linear(cfg.workspace_dim, cfg.workspace_dim, bias=False)
            self.ws_write_k = nn.Linear(cfg.d, cfg.workspace_dim, bias=False)
            self.ws_write_v = nn.Linear(cfg.d, cfg.workspace_dim, bias=False)
            self.ws_write_gate = nn.Parameter(torch.zeros(1))
            if cfg.ws_surprisal_gate:
                self.ws_surp_proj = nn.Linear(cfg.d, 1, bias=True)
                nn.init.zeros_(self.ws_surp_proj.weight)
                nn.init.zeros_(self.ws_surp_proj.bias)
        self.head = nn.Linear(cfg.d, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight
        self._liger_flce = None
        self._fla_flce = None
        try:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
            self._liger_flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="sum")
        except Exception:
            pass
        try:
            from fla.modules import FusedLinearCrossEntropyLoss
            self._fla_flce = FusedLinearCrossEntropyLoss(ignore_index=-100, reduction="sum", num_chunks=8)
        except Exception:
            pass
        if cfg.ouro_halt_weight > 0.0:
            self.ouro_halt_head = nn.Linear(cfg.d, 1, bias=True)
            nn.init.zeros_(self.ouro_halt_head.weight)
            nn.init.constant_(self.ouro_halt_head.bias, -1.0)
        if cfg.co_cpar and cfg.loop_core > 0:
            self.co_cpar_origin_gate = nn.Parameter(torch.zeros(1))
            self.co_cpar_ctrls = nn.ModuleList([CrossPassAttnResCtrl(cfg.d, cfg.co_cpar_rank) for _ in range(cfg.loop_core)])
        if cfg.loop_snrl and cfg.loop_core > 0:
            self.snrl_gamma_vel = nn.Parameter(torch.zeros(1))
            self.snrl_gamma_orth = nn.Parameter(torch.zeros(1))
            self.snrl_logit_mu = nn.Parameter(torch.zeros(1))
        if cfg.scal_loop and cfg.loop_core > 0:
            self.scal_gamma_and = nn.Parameter(torch.zeros(1))
            self.scal_gamma_damp = nn.Parameter(torch.zeros(1))
            self.scal_c0 = nn.Parameter(torch.tensor([-2.0]))
            self.scal_nu = nn.Parameter(torch.zeros(1))
        if cfg.relph_symploop and cfg.loop_core > 0:
            self.relph_gamma = nn.Parameter(torch.full((1,), -1.5))
            self.relph_eta = nn.Parameter(torch.full((1,), -0.5))
            self.relph_blend = nn.Parameter(torch.zeros(1))
        if cfg.cp_dves or cfg.stream_attnres_only:
            self.w_attnres = nn.Parameter(torch.zeros(cfg.d))
            self.eta_attnres = nn.Parameter(torch.zeros(1))
        if cfg.sage_clr:
            self.alpha_lat = nn.Parameter(torch.zeros(1))
            self.halt_head = nn.Linear(cfg.d, 1, bias=False)
            nn.init.zeros_(self.halt_head.weight)
        if cfg.mtp_weight > 0.0:
            self.mtp_proj = nn.Linear(cfg.d, cfg.d, bias=False)
            self.mtp_norm = RMSNorm(cfg.d)
        self.engram = EngramMemory(cfg.engram_slots, cfg.engram_dim, cfg.d) if cfg.engram_slots > 0 else None
        eff_layers = cfg.n_layers if cfg.loop_core == 0 else (cfg.n_layers - cfg.loop_core + cfg.loop_core * cfg.loop_passes)
        res_std = 0.02 / math.sqrt(2 * eff_layers)
        for name, m in self.named_modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.Linear) and not name.endswith(("w_up", "q_up", "halt_head", "o_gate", "sh_gate", "gdn2_erase", "gdn2_write", "engram_gate", "engram_out", "g_kda_up", "mhc_pre", "mhc_post", "mhc_log_h", "thought_proj", "ws_out", "ws_surp_proj", "co_cpar_out", "phase_up", "dyn_k2_gate", "diff_gate_proj", "spinor_theta_up", "spinor_psi_up")):
                nn.init.normal_(m.weight, 0.0, res_std if name.endswith(("o", "o_proj", "sw2")) else 0.02)
            elif isinstance(m, BatchedExperts):
                nn.init.normal_(m.w1, 0.0, 0.02); nn.init.normal_(m.w3, 0.0, 0.02); nn.init.normal_(m.w2, 0.0, res_std)

    def forward_loss(self, idx, targets, chunk_tokens: int = 2048, eval_passes: int | None = None,
                     ntp_denom: float | None = None, mtp_denom: float | None = None, aux_scale: float = 1.0):
        skip_am = bool(idx.is_cuda and _fla_forgetting_attn is not None and not self.cfg.attn_sink and self.cfg.attn_logit_softcap == 0.0)
        pos_ids, attn_mask, cu_seqlens, doc_ids = (
            _build_doc_metadata(idx, self.cfg.eos_id, skip_attn_mask=skip_am) if self.cfg.doc_mask else (None, None, None, None)
        )
        if cu_seqlens is not None and hasattr(torch, "_dynamo"):
            try:
                torch._dynamo.mark_dynamic(cu_seqlens, 0)
            except Exception:
                pass
        h = self.emb(idx)
        if self.cfg.use_xhc:
            B, T, D = h.shape
            streams = h.new_zeros((B, T, 4, D))
            streams[:, :, 0, :] = h
            h = streams
        aux_tot = h.new_zeros((), dtype=torch.float32)
        if self.cfg.loop_core > 0:
            p_end = self.cfg.loop_prelude
            c_end = p_end + self.cfg.loop_core
            if eval_passes is not None:
                n_passes = eval_passes
            elif self.training and self.cfg.train_loop_passes > 0:
                n_passes = int(self.cfg.train_loop_passes)
            elif self.training and self.cfg.loop_stochastic_k:
                max_k = max(self.cfg.loop_passes, self.cfg.loop_max_passes)
                if self.cfg.loop_passes == 1 and max_k <= 1:
                    n_passes = 1
                elif max_k <= 2:
                    n_passes = 2 if float(torch.rand(1).item()) < 0.75 else 1
                elif max_k == 3:
                    u = float(torch.rand(1).item())
                    n_passes = 1 if u < 0.15 else (2 if u < 0.80 else 3)
                else:
                    n_passes = int(torch.randint(1, max_k + 1, (1,)).item())
            elif self.training and self.cfg.loop_passes_min > 0 and self.cfg.loop_passes_min < self.cfg.loop_passes:
                n_passes = int(torch.randint(self.cfg.loop_passes_min, self.cfg.loop_passes + 1, (1,)).item())
            else:
                n_passes = self.cfg.loop_passes
            exec_plan = [(i, 0) for i in range(p_end)]
            for k in range(n_passes):
                exec_plan.extend((i, k) for i in range(p_end, c_end))
            exec_plan.extend((i, 0) for i in range(c_end, self.cfg.n_layers))
            p1_end_step = p_end + self.cfg.loop_core - 1
        else:
            n_passes = 1
            exec_plan = [(i, 0) for i in range(self.cfg.n_layers)]
            p1_end_step = -1

        use_attnres = bool(self.cfg.cp_dves or self.cfg.stream_attnres_only)
        h_hist = [h[:, :, 0, :] if self.cfg.use_xhc else h] if use_attnres else None
        p1_h = None
        p1_h_full = None
        anchor_rms = None
        ckpt_every = max(1, int(self.cfg.act_ckpt_every))
        engram_bi = max(0, (self.cfg.loop_prelude // 2) - 1) if self.cfg.loop_prelude > 0 else 0
        h0_anchor = h.detach() if self.cfg.loop_h0_anchor else None
        h0_s0 = (h[:, :, 0, :] if self.cfg.use_xhc else h).detach() if self.cfg.moe_thought_router else None
        h_prev_core = h
        h_before_core = h
        p_last_h = None
        pass_h_list = []
        pass_h_full_list = []
        v0_attn = None
        scal_prev_s0 = None
        scal_prev2_s0 = None
        scal_prev_delta = None
        h_prelude_out = None
        prev_core_states = None
        cur_core_states = []
        h_snrl_start = None
        snrl_vel = None
        relph_h_prev = None
        relph_p = None
        ws_state = self.ws_init.expand(h.shape[0], -1, -1).to(h.dtype) if self.cfg.workspace_slots > 0 else None
        ckpt_frac = float(getattr(self.cfg, "act_ckpt_frac", -1.0))
        ckpt_mask = None
        if self.act_ckpt and self.training and 0.0 <= ckpt_frac <= 1.0 and getattr(self.cfg, "act_ckpt_policy", "uniform") == "knapsack":
            cache_key = (len(exec_plan), round(ckpt_frac, 4), self.cfg.act_ckpt_gdn_ms, self.cfg.act_ckpt_gdn_mem, self.cfg.act_ckpt_gqa_ms, self.cfg.act_ckpt_gqa_mem)
            ckpt_mask = self._ckpt_mask_cache.get(cache_key)
            if ckpt_mask is None:
                ckpt_mask = _compute_knapsack_ckpt_mask(
                    exec_plan, self.blocks, ckpt_frac,
                    self.cfg.act_ckpt_gdn_ms, self.cfg.act_ckpt_gdn_mem,
                    self.cfg.act_ckpt_gqa_ms, self.cfg.act_ckpt_gqa_mem,
                )
                self._ckpt_mask_cache[cache_key] = ckpt_mask
        for step_bi, (bi, p_idx) in enumerate(exec_plan):
            if self.cfg.co_cpar and self.cfg.loop_core > 0 and p_idx >= 1:
                if bi == self.cfg.loop_prelude and h_prelude_out is not None:
                    h = h + torch.tanh(self.co_cpar_origin_gate).to(h.dtype) * (h_prelude_out - h)
                if self.cfg.loop_prelude <= bi < self.cfg.loop_prelude + self.cfg.loop_core and prev_core_states:
                    ci = bi - self.cfg.loop_prelude
                    hs_cpar = h[:, :, 0, :] if self.cfg.use_xhc else h
                    cpar_delta = self.co_cpar_ctrls[ci](hs_cpar, prev_core_states)
                    if self.cfg.use_xhc:
                        h = h.clone()
                        h[:, :, 0, :] = h[:, :, 0, :] + cpar_delta
                    else:
                        h = h + cpar_delta
            if self.cfg.loop_h0_anchor and p_idx >= 1 and bi == self.cfg.loop_prelude:
                h = h + torch.tanh(self.h0_anchor_gate).to(h.dtype) * h0_anchor
            if self.cfg.loop_snrl and self.cfg.loop_core > 0 and bi == self.cfg.loop_prelude:
                h_snrl_start = h[:, :, 0, :] if self.cfg.use_xhc else h
            if self.cfg.scal_loop and self.cfg.loop_core > 0 and bi == self.cfg.loop_prelude:
                scal_prev2_s0 = scal_prev_s0
                scal_prev_s0 = h[:, :, 0, :] if self.cfg.use_xhc else h
            if (self.cfg.loop_token_recycle_gate or self.cfg.ws_surprisal_gate) and bi == self.cfg.loop_prelude:
                h_prev_core = h
            if self.cfg.loop_damping_beta < 1.0 and p_idx >= 1 and bi == self.cfg.loop_prelude:
                h_before_core = h
            dz = ((h[:, :, 0, :] if self.cfg.use_xhc else h) - h0_s0) if self.cfg.moe_thought_router else None
            blk = self.blocks[bi]
            if self.cfg.attn_value_residual and blk.is_attn and v0_attn is None:
                h, aux, v0_attn = blk(h, pass_idx=p_idx, pos_ids=pos_ids, attn_mask=attn_mask, cu_seqlens=cu_seqlens, doc_ids=doc_ids, delta_z=dz, return_v=True)
            else:
                v0_arg = v0_attn if (self.cfg.attn_value_residual and blk.is_attn) else None
                if ckpt_mask is not None:
                    do_ckpt = ckpt_mask[step_bi]
                elif 0.0 <= ckpt_frac <= 1.0:
                    do_ckpt = (int((step_bi + 1) * ckpt_frac) > int(step_bi * ckpt_frac))
                else:
                    do_ckpt = (step_bi % ckpt_every == 0)
                if self.act_ckpt and self.training and do_ckpt:
                    h, aux = checkpoint(blk, h, p_idx, pos_ids, attn_mask, cu_seqlens, doc_ids, dz, v0_arg, use_reentrant=False)
                else:
                    h, aux = blk(h, pass_idx=p_idx, pos_ids=pos_ids, attn_mask=attn_mask, cu_seqlens=cu_seqlens, doc_ids=doc_ids, delta_z=dz, v0=v0_arg)
            if self.cfg.scal_loop and self.cfg.loop_core > 0 and bi == (self.cfg.loop_prelude + self.cfg.loop_core - 1):
                cur_s0 = h[:, :, 0, :] if self.cfg.use_xhc else h
                delta_k = cur_s0 - scal_prev_s0
                if p_idx >= 1 and scal_prev_delta is not None and scal_prev2_s0 is not None:
                    dr = (delta_k - scal_prev_delta).detach().float()
                    num = (delta_k.detach().float() * dr).sum(dim=-1, keepdim=True)
                    den = 1.5 * (dr.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                    theta = 1.5 * torch.tanh(num / den)
                    lam_k = 1.0 / (1.0 + F.softplus(self.scal_c0) * (float(p_idx) ** (F.softplus(self.scal_nu) + 0.5)))
                    corr = (
                        -torch.tanh(self.scal_gamma_and).to(h.dtype) * theta.to(h.dtype) * ((scal_prev_s0 - scal_prev2_s0).detach() + (delta_k - scal_prev_delta).detach())
                        + torch.tanh(self.scal_gamma_damp).to(h.dtype) * (lam_k - 1.0).to(h.dtype) * delta_k
                    )
                    if self.cfg.use_xhc:
                        h = h + F.pad(corr.unsqueeze(2).transpose(-2, -1), (0, 3)).transpose(-2, -1)
                    else:
                        h = h + corr
                    if self.training and self.cfg.scal_contract_w > 0.0:
                        ratio = delta_k.float().norm(dim=-1) / (scal_prev_delta.detach().float().norm(dim=-1) + 1e-6)
                        aux_tot = aux_tot + (self.cfg.scal_contract_w * F.relu(ratio - 0.85).pow(2).mean()) / max(1e-8, aux_scale)
                scal_prev_delta = delta_k
            if self.cfg.loop_damping_beta < 1.0 and self.cfg.loop_core > 0 and p_idx >= 1 and bi == (self.cfg.loop_prelude + self.cfg.loop_core - 1):
                db = float(self.cfg.loop_damping_beta)
                h = (1.0 - db) * h_before_core + db * h
            if self.cfg.loop_token_recycle_gate and p_idx >= 1 and bi == (self.cfg.loop_prelude + self.cfg.loop_core - 1):
                hs0 = h[:, :, 0, :] if self.cfg.use_xhc else h
                hp0 = h_prev_core[:, :, 0, :] if self.cfg.use_xhc else h_prev_core
                g_rec = torch.sigmoid(self.recycle_proj(hs0 - hp0).float()).to(h.dtype)
                if self.cfg.use_xhc:
                    g_rec = g_rec.unsqueeze(2)
                h = h + torch.tanh(self.recycle_alpha).to(h.dtype) * (1.0 - g_rec) * (h_prev_core - h)
            if ws_state is not None and bi == (self.cfg.loop_prelude + self.cfg.loop_core - 1):
                hs0 = h[:, :, 0, :] if self.cfg.use_xhc else h
                wq = self.ws_q(hs0)
                wk = self.ws_k(ws_state)
                wv = self.ws_v(ws_state)
                w_read = F.scaled_dot_product_attention(wq, wk, wv)
                w_delta = self.ws_out(w_read)
                if self.cfg.use_xhc:
                    h = h.clone()
                    h[:, :, 0, :] = h[:, :, 0, :] + w_delta
                else:
                    h = h + w_delta
                hs_post = h[:, :, 0, :] if self.cfg.use_xhc else h
                ws_v_in = hs_post
                if self.cfg.ws_surprisal_gate:
                    hp0_ws = h_prev_core[:, :, 0, :] if self.cfg.use_xhc else h_prev_core
                    surp_g = torch.sigmoid(self.ws_surp_proj((hs_post - hp0_ws).detach()).float()).to(hs_post.dtype)
                    ws_v_in = ws_v_in * surp_g
                ws_upd = F.scaled_dot_product_attention(self.ws_write_q(ws_state), self.ws_write_k(hs_post), self.ws_write_v(ws_v_in))
                ws_state = ws_state + torch.tanh(self.ws_write_gate).to(ws_state.dtype) * ws_upd
            aux_tot = aux_tot + aux
            if self.training and self.cfg.res_norm_thermostat > 0.0:
                hs_rnt = h[:, :, 0, :] if self.cfg.use_xhc else h
                log_rms = hs_rnt.float().pow(2).mean(dim=-1).clamp_min(1e-8).sqrt().log()
                aux_tot = aux_tot + (self.cfg.res_norm_thermostat / max(1, self.cfg.n_layers)) * (
                    F.relu(log_rms - math.log(16.0)).pow(2).mean() + F.relu(math.log(0.25) - log_rms).pow(2).mean()
                )
            if self.engram is not None and bi == engram_bi and p_idx == 0:
                if self.cfg.use_xhc:
                    s0 = h[:, :, 0:1, :] + self.engram(idx, h[:, :, 0, :], pos_ids).unsqueeze(2)
                    h = torch.cat([s0, h[:, :, 1:, :]], dim=2)
                else:
                    h = h + self.engram(idx, h, pos_ids)
            if self.cfg.loop_core > 0 and bi == (self.cfg.loop_prelude - 1):
                h_prelude_out = h
                s0_pre = h[:, :, 0, :] if self.cfg.use_xhc else h
                anchor_rms = _rms_scale(s0_pre)
            if self.cfg.loop_norm_anchor and self.cfg.loop_core > 0 and bi == (self.cfg.loop_prelude + self.cfg.loop_core - 1) and anchor_rms is not None:
                if self.cfg.use_xhc:
                    s0_c = h[:, :, 0:1, :]
                    cur_rms = _rms_scale(s0_c.squeeze(2)).unsqueeze(2)
                    h = torch.cat([s0_c * (anchor_rms.unsqueeze(2) / cur_rms), h[:, :, 1:, :]], dim=2)
                else:
                    h = h * (anchor_rms / _rms_scale(h))
            if h_hist is not None and (bi == (self.cfg.loop_prelude - 1) or (self.cfg.loop_core > 0 and bi == (self.cfg.loop_prelude + self.cfg.loop_core - 1))):
                h_hist.append(h[:, :, 0, :] if self.cfg.use_xhc else h)
            if step_bi == p1_end_step:
                p1_h = h[:, :, 0, :] if self.cfg.use_xhc else h
                p1_h_full = h
            if self.cfg.loop_core > 0 and bi == (self.cfg.loop_prelude + self.cfg.loop_core - 1):
                if self.cfg.loop_snrl and h_snrl_start is not None:
                    hs_cur = h[:, :, 0, :] if self.cfg.use_xhc else h
                    delta_p = hs_cur - h_snrl_start
                    if p_idx == 0:
                        snrl_vel = delta_p
                    elif snrl_vel is not None:
                        v_prev = snrl_vel.detach()
                        cos_al = F.cosine_similarity(delta_p.float(), v_prev.float(), dim=-1, eps=1e-6).unsqueeze(-1)
                        restart = F.relu(cos_al)
                        mu = torch.sigmoid(self.snrl_logit_mu.float())
                        d_norm = delta_p.float().norm(dim=-1, keepdim=True).detach()
                        v_norm = v_prev.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        vel_push = torch.tanh(self.snrl_gamma_vel.float()) * mu * restart * (d_norm / v_norm) * v_prev.float()
                        v_hat = v_prev.float() / v_norm
                        par_comp = (delta_p.float() * v_hat).sum(dim=-1, keepdim=True) * v_hat
                        orth_corr = -torch.tanh(self.snrl_gamma_orth.float()) * par_comp
                        corr = (vel_push + orth_corr).to(h.dtype)
                        if self.cfg.use_xhc:
                            h = h.clone()
                            h[:, :, 0, :] = h[:, :, 0, :] + corr
                        else:
                            h = h + corr
                        snrl_vel = (mu * restart * v_prev.float() + delta_p.float()).to(h.dtype)
                if self.cfg.relph_symploop:
                    h_cur_rp = h[:, :, 0, :] if self.cfg.use_xhc else h
                    if p_idx == 0:
                        relph_h_prev = h_cur_rp.detach()
                        relph_p = torch.zeros_like(relph_h_prev)
                    elif relph_h_prev is not None:
                        h_new_rp, p_new_rp = _relph_apply_step(
                            h_cur_rp, relph_h_prev, relph_p, self.relph_gamma, self.relph_eta
                        )
                        delta_rp = torch.tanh(self.relph_blend).to(h.dtype) * (h_new_rp - h_cur_rp)
                        if self.cfg.use_xhc:
                            h = h.clone()
                            h[:, :, 0, :] = h[:, :, 0, :] + delta_rp
                        else:
                            h = h + delta_rp
                        relph_h_prev = (h[:, :, 0, :] if self.cfg.use_xhc else h).detach()
                        relph_p = p_new_rp.detach()
                pass_h_list.append(h[:, :, 0, :] if self.cfg.use_xhc else h)
                pass_h_full_list.append(h)
            if self.cfg.co_cpar and self.cfg.loop_core > 0 and self.cfg.loop_prelude <= bi < self.cfg.loop_prelude + self.cfg.loop_core:
                cur_core_states.append(h[:, :, 0, :] if self.cfg.use_xhc else h)
                if bi == self.cfg.loop_prelude + self.cfg.loop_core - 1:
                    prev_core_states = cur_core_states
                    cur_core_states = []
            if self.cfg.loop_core > 0 and p_idx == (n_passes - 1) and bi == (self.cfg.loop_prelude + self.cfg.loop_core - 1):
                p_last_h = h[:, :, 0, :] if self.cfg.use_xhc else h
        if self.training and self.cfg.use_xhc and self.cfg.xhc_orth_weight > 0.0 and h.shape[2] > 1:
            hn = F.normalize(h.float(), dim=-1)
            gram = torch.einsum("btid,btjd->btij", hn, hn)
            eye = torch.eye(h.shape[2], device=h.device, dtype=gram.dtype)
            aux_tot = aux_tot + self.cfg.xhc_orth_weight * (gram - eye).pow(2).mean()
        if self.cfg.use_xhc:
            h = h[:, :, 0, :]
        if self.cfg.post_coda_aux and self.cfg.loop_core > 0:
            coda_start = self.cfg.loop_prelude + self.cfg.loop_core
            def _run_coda(h_in: torch.Tensor) -> torch.Tensor:
                hc = h_in
                for c_bi in range(coda_start, self.cfg.n_layers):
                    if self.act_ckpt and self.training:
                        hc, _ = checkpoint(self.blocks[c_bi], hc, 0, pos_ids, attn_mask, cu_seqlens, doc_ids, None, None, use_reentrant=False)
                    else:
                        hc, _ = self.blocks[c_bi](hc, pass_idx=0, pos_ids=pos_ids, attn_mask=attn_mask, cu_seqlens=cu_seqlens, doc_ids=doc_ids)
                return hc[:, :, 0, :] if self.cfg.use_xhc else hc
            if p1_h_full is not None:
                p1_h = _run_coda(p1_h_full)
            if len(pass_h_full_list) >= 2:
                pass_h_list = [_run_coda(ph) for ph in pass_h_full_list[:-1]] + [pass_h_list[-1]]
        if use_attnres and h_hist:
            ctx_res = None
            if _fla_fused_attnres is not None and h.is_cuda:
                try:
                    ctx_res = _fla_fused_attnres(self.w_attnres.to(h.dtype), h_hist, torch.ones_like(self.w_attnres, dtype=h.dtype))
                except Exception:
                    ctx_res = None
            if ctx_res is None:
                H_stack = torch.stack(h_hist, dim=2)
                attn_w = torch.softmax(torch.einsum("d,btsd->bts", self.w_attnres.to(h.dtype), H_stack), dim=-1)
                ctx_res = torch.einsum("bts,btsd->btd", attn_w, H_stack)
            if self.cfg.rms_vis_scale:
                ctx_res = ctx_res / _rms_scale(ctx_res) * _rms_scale(h)
            h = h + self.eta_attnres.to(h.dtype) * ctx_res
        if self.cfg.sage_clr:
            n_lat = 1 if self.training else 2
            for _ in range(n_lat):
                halt_p = torch.sigmoid(self.halt_head(h))
                lat_upd = halt_p * (h / _rms_scale(h) * _rms_scale(h) if self.cfg.rms_vis_scale else h)
                h = h + self.alpha_lat.to(h.dtype) * lat_upd
        h_pre_norm = h
        h = self.norm(h)
        if self.cfg.doc_mask:
            targets_eff = targets.clone()
            targets_eff[idx == self.cfg.eos_id] = -100
        else:
            targets_eff = targets
        flat_h, flat_t = h.reshape(-1, self.cfg.d), targets_eff.reshape(-1)
        total = flat_h.shape[0]
        valid = (
            torch.tensor(float(ntp_denom), device=flat_h.device, dtype=torch.float32).clamp(min=1.0)
            if ntp_denom is not None
            else ((flat_t != -100).sum().to(torch.float32).clamp(min=1.0) if self.cfg.doc_mask else float(total))
        )
        rho1_k = float(self.cfg.rho1_keep_frac)
        flce = self._liger_flce if self._liger_flce is not None else (self._fla_flce if flat_h.is_cuda else None)
        use_liger = bool(self.cfg.liger_ce) and (rho1_k >= 1.0) and (flce is not None)
        if use_liger:
            ce_loss = flce(flat_h, flat_t, self.head.weight) / valid if flce is self._fla_flce else flce(self.head.weight, flat_h, flat_t) / valid
        fused_aux_kd = False
        if not use_liger:
            if self.training and 0.0 < rho1_k < 1.0:
                tok_losses = []
                for s in range(0, total, chunk_tokens):
                    e = min(total, s + chunk_tokens)
                    tok_losses.append(F.cross_entropy(self.head(flat_h[s:e]).float(), flat_t[s:e], ignore_index=-100, reduction="none"))
                all_l = torch.cat(tok_losses, dim=0)
                v_mask = (flat_t != -100)
                v_losses = all_l[v_mask] if self.cfg.doc_mask else all_l
                k_keep = max(1, int(v_losses.numel() * rho1_k))
                top_l, _ = torch.topk(v_losses.detach(), k=k_keep, sorted=False)
                thresh = top_l.min()
                keep_w = (v_losses.detach() >= thresh).to(v_losses.dtype)
                ce_loss = (v_losses * keep_w).sum() / keep_w.sum().clamp(min=1.0)
            else:
                ce_sum = flat_h.new_zeros((), dtype=torch.float32)
                do_aux_kd = bool(self.training and (self.cfg.aux_ce_weight > 0.0 or self.cfg.self_kd_weight > 0.0) and p1_h is not None and n_passes >= 2)
                p1_flat = self.norm(p1_h).reshape(-1, self.cfg.d) if do_aux_kd else None
                aux_sum = flat_h.new_zeros((), dtype=torch.float32)
                kd_sum = flat_h.new_zeros((), dtype=torch.float32)
                for s in range(0, total, chunk_tokens):
                    e = min(total, s + chunk_tokens)
                    l_fin = self.head(flat_h[s:e]).float()
                    if do_aux_kd:
                        l_p1 = self.head(p1_flat[s:e]).float()
                        if self.training and self.cfg.lg_rho_alpha > 0.0:
                            ce_k = F.cross_entropy(l_fin, flat_t[s:e], ignore_index=-100, reduction="none")
                            ce_1 = F.cross_entropy(l_p1.detach(), flat_t[s:e], ignore_index=-100, reduction="none")
                            i_loop = (ce_1 - ce_k).detach()
                            u_sc = F.relu(i_loop) + 1.5 * F.relu(-i_loop)
                            m_v = (flat_t[s:e] != -100).float()
                            eu = torch.exp(u_sc.clamp(max=5.0)) * m_v
                            w_tok = (1.0 - self.cfg.lg_rho_alpha) + self.cfg.lg_rho_alpha * (eu / (eu.sum() / m_v.sum().clamp(min=1.0)).clamp(min=1e-6))
                            ce_sum = ce_sum + (ce_k * w_tok * m_v).sum()
                        else:
                            ce_sum = ce_sum + F.cross_entropy(l_fin, flat_t[s:e], ignore_index=-100, reduction="sum")
                        if self.cfg.aux_ce_weight > 0.0:
                            aux_sum = aux_sum + F.cross_entropy(l_p1, flat_t[s:e], ignore_index=-100, reduction="sum")
                        if self.cfg.self_kd_weight > 0.0:
                            mask = (flat_t[s:e] != -100).float()
                            kl_tok = F.kl_div(F.log_softmax(l_p1, dim=-1), F.softmax(l_fin.detach(), dim=-1), reduction="none").sum(dim=-1)
                            kd_sum = kd_sum + (kl_tok * mask).sum()
                    else:
                        ce_sum = ce_sum + F.cross_entropy(l_fin, flat_t[s:e], ignore_index=-100, reduction="sum")
                ce_loss = ce_sum / valid
                if do_aux_kd:
                    fused_aux_kd = True
                    if self.cfg.aux_ce_weight > 0.0:
                        aux_tot = aux_tot + (self.cfg.aux_ce_weight * (aux_sum / valid)) / max(1e-8, aux_scale)
                    if self.cfg.self_kd_weight > 0.0:
                        aux_tot = aux_tot + (self.cfg.self_kd_weight * (kd_sum / valid)) / max(1e-8, aux_scale)
        if self.training and self.cfg.loop_mmla_rho2 > 0.0 and p1_h is not None and p_last_h is not None and n_passes >= 2:
            delta_sq = (p_last_h.float() - p1_h.float()).pow(2).sum(dim=-1).mean()
            rho2_lim = float(self.cfg.loop_mmla_rho2)
            aux_tot = aux_tot + 1e-3 * F.relu(delta_sq - rho2_lim) / max(1.0, rho2_lim)
        loss = ce_loss + aux_tot * aux_scale
        if self.training and len(pass_h_list) >= 2 and (self.cfg.loop_mono_weight > 0.0 or self.cfg.ouro_halt_weight > 0.0):
            R = len(pass_h_list)
            sub_stride = max(1, total // 256)
            sub_t = flat_t[::sub_stride]
            sub_valid = sub_t != -100
            if sub_valid.any():
                sub_t_v = sub_t[sub_valid]
                pass_ces = []
                for pk in range(R):
                    if pk == R - 1:
                        pass_ces.append(F.cross_entropy(self.head(flat_h[::sub_stride][sub_valid]).float(), sub_t_v, reduction="none"))
                    else:
                        pk_h = self.norm(pass_h_list[pk]).reshape(-1, self.cfg.d)[::sub_stride][sub_valid]
                        pass_ces.append(F.cross_entropy(self.head(pk_h).float(), sub_t_v, reduction="none"))
                if self.cfg.loop_mono_weight > 0.0:
                    mono_pen = pass_ces[0].new_zeros(())
                    for pk in range(1, R):
                        mono_pen = mono_pen + F.relu(pass_ces[pk] - pass_ces[pk - 1].detach()).mean()
                    loss = loss + self.cfg.loop_mono_weight * (mono_pen / float(R - 1))
                if self.cfg.ouro_halt_weight > 0.0:
                    ce_final = pass_ces[-1].detach()
                    q_logits = []
                    for pk in range(R):
                        pk_raw = pass_h_list[pk].reshape(-1, self.cfg.d)[::sub_stride][sub_valid]
                        q_logits.append(self.ouro_halt_head(pk_raw).squeeze(-1).float())
                    rem = pass_ces[0].new_ones(sub_t_v.shape[0])
                    halt_loss = pass_ces[0].new_zeros(())
                    for pk in range(R - 1):
                        p_k = rem * torch.sigmoid(q_logits[pk])
                        rem = rem - p_k
                        improved = (pass_ces[pk].detach() <= ce_final + 0.05).float()
                        halt_loss = halt_loss + F.binary_cross_entropy_with_logits(q_logits[pk], improved)
                    loss = loss + self.cfg.ouro_halt_weight * (halt_loss / float(R - 1))

        if self.training and self.cfg.mtp_weight > 0.0 and h_pre_norm.shape[1] > 1:
            mtp_h = self.mtp_norm(self.mtp_proj(h_pre_norm[:, :-1])).reshape(-1, self.cfg.d)
            mtp_t_2d = targets_eff[:, 1:].clone()
            if self.cfg.doc_mask:
                mtp_t_2d[(idx[:, :-1] == self.cfg.eos_id) | (idx[:, 1:] == self.cfg.eos_id)] = -100
            mtp_t = mtp_t_2d.reshape(-1)
            mtp_valid = (
                torch.tensor(float(mtp_denom), device=mtp_h.device, dtype=torch.float32).clamp(min=1.0)
                if mtp_denom is not None
                else ((mtp_t != -100).sum().to(torch.float32).clamp(min=1.0) if self.cfg.doc_mask else float(mtp_t.numel()))
            )
            if use_liger:
                mtp_sum = flce(mtp_h, mtp_t, self.head.weight) if flce is self._fla_flce else flce(self.head.weight, mtp_h, mtp_t)
                loss = loss + self.cfg.mtp_weight * (mtp_sum / mtp_valid)
            else:
                mtp_sum = mtp_h.new_zeros((), dtype=torch.float32)
                for s in range(0, mtp_h.shape[0], chunk_tokens):
                    e = min(mtp_h.shape[0], s + chunk_tokens)
                    mtp_sum = mtp_sum + F.cross_entropy(self.head(mtp_h[s:e]).float(), mtp_t[s:e], ignore_index=-100, reduction="sum")
                loss = loss + self.cfg.mtp_weight * (mtp_sum / mtp_valid)

        if (not fused_aux_kd) and self.training and (self.cfg.aux_ce_weight > 0.0 or self.cfg.self_kd_weight > 0.0) and p1_h is not None and n_passes >= 2:
            p1_flat = self.norm(p1_h).reshape(-1, self.cfg.d)
            if self.cfg.aux_ce_weight > 0.0:
                if use_liger:
                    aux_sum = flce(p1_flat, flat_t, self.head.weight) if flce is self._fla_flce else flce(self.head.weight, p1_flat, flat_t)
                else:
                    aux_sum = p1_flat.new_zeros((), dtype=torch.float32)
                    for s in range(0, total, chunk_tokens):
                        e = min(total, s + chunk_tokens)
                        aux_sum = aux_sum + F.cross_entropy(self.head(p1_flat[s:e]).float(), flat_t[s:e], ignore_index=-100, reduction="sum")
                loss = loss + self.cfg.aux_ce_weight * (aux_sum / valid)
            if self.cfg.self_kd_weight > 0.0:
                def _kd_chunk(h_p1_c: torch.Tensor, h_fin_c: torch.Tensor, t_c: torch.Tensor, w_head: torch.Tensor) -> torch.Tensor:
                    l_p1 = F.linear(h_p1_c, w_head).float()
                    with torch.no_grad():
                        p_fin = F.softmax(F.linear(h_fin_c, w_head).float(), dim=-1)
                    mask = (t_c != -100).float()
                    kl_tok = F.kl_div(F.log_softmax(l_p1, dim=-1), p_fin, reduction="none").sum(dim=-1)
                    return (kl_tok * mask).sum()

                kd_stride = max(1, int(self.cfg.self_kd_stride))
                p1_kd = p1_flat[::kd_stride] if kd_stride > 1 else p1_flat
                fin_kd = flat_h[::kd_stride].detach() if kd_stride > 1 else flat_h.detach()
                t_kd = flat_t[::kd_stride] if kd_stride > 1 else flat_t
                kd_n = p1_kd.shape[0]
                kd_sum = p1_flat.new_zeros((), dtype=torch.float32)
                for s in range(0, kd_n, chunk_tokens):
                    e = min(kd_n, s + chunk_tokens)
                    if self.act_ckpt and kd_n > chunk_tokens:
                        kd_sum = kd_sum + checkpoint(_kd_chunk, p1_kd[s:e], fin_kd[s:e], t_kd[s:e], self.head.weight, use_reentrant=False)
                    else:
                        kd_sum = kd_sum + _kd_chunk(p1_kd[s:e], fin_kd[s:e], t_kd[s:e], self.head.weight)
                kd_denom = valid / float(kd_stride) if kd_stride > 1 else valid
                loss = loss + self.cfg.self_kd_weight * (kd_sum / kd_denom)

        return loss

    def update_router_biases(self, lr: float = 1e-3):
        for blk in self.blocks:
            blk.moe.update_router_bias(lr=lr)


def newton_schulz_5(G, steps=5):
    a, b, c = (3.4445, -4.7750, 2.0315)
    is_2d = G.ndim == 2
    X = G.unsqueeze(0) if is_2d else G
    X = X.bfloat16()
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-1, -2)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(-1, -2))
        X = a * X + torch.bmm(b * A + c * torch.bmm(A, A), X)
    if transposed:
        X = X.transpose(-1, -2)
    return X.squeeze(0) if is_2d else X


def polar_express_5(G, steps=5):
    # Wave-B winner: Zero-state exact Schatten-8 Polar Express (PE-Mixed-5-S8)
    coeffs = [
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
    ]
    is_2d = G.ndim == 2
    X = (G.unsqueeze(0) if is_2d else G).float()
    tr = X.shape[-2] > X.shape[-1]
    if tr:
        X = X.transpose(-1, -2)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if steps > len(coeffs):
        coeffs = coeffs + [coeffs[-1]] * (steps - len(coeffs))
    for i, (a, b, c) in enumerate(coeffs[:steps]):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = torch.bmm(A, A)
        if i == 0:
            s8 = (B * B).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-30).pow(0.125)
            alpha = (1.0 / (1.01 * s8)).clamp(max=1e6)
            X = ((a * alpha) * X + torch.bmm((b * (alpha ** 3)) * A + (c * (alpha ** 5)) * B, X)).bfloat16()
        else:
            X = a * X + torch.bmm(b * A + c * B, X)
    if tr:
        X = X.transpose(-1, -2)
    return (X.squeeze(0) if is_2d else X).bfloat16()


def _to_bf16_sr(t: torch.Tensor) -> torch.Tensor:
    """Unbiased float32 -> bfloat16 stochastic rounding (sign-magnitude symmetric)."""
    x = t.float().contiguous()
    if x.numel() == 0:
        return x.bfloat16()
    max_bf16 = 3.3895313892515355e38
    x = x.clamp(-max_bf16, max_bf16)
    u16 = torch.randint(0, 1 << 16, x.shape, device=x.device, dtype=torch.int32)
    rounded = ((x.view(torch.int32) + u16) & ~0xFFFF).view(torch.float32)
    return rounded.bfloat16()


class HybridMuonAdamW:
    def __init__(self, model: nn.Module, muon_lr=0.02, adam_lr=3e-4, momentum=0.95, adam_beta1: float = 0.9, adam_beta2=0.95, muon_wd: float = 0.0, adam_wd: float = 0.1, cpu_offload: bool = False, ns_steps: int = 5, fp8_muon_state: bool = False, adam_master: str = "off", muon_rms_scale: bool = False, polar_express: bool = False, normuon: bool = False, normuon_beta2: float = 0.95, cautious: bool = False, gate_lr_mult: float = 1.0, include_frozen_routers: bool = False, parent_router_lr_mult: float = 0.2, manifold_muon_core_cap: float = 0.0, manifold_muon_retract_rate: float = 0.05, manifold_power_iters: int = 3, core_block_range: tuple[int, int] = (4, 16), ssbr_eta: float = 0.0, ssbr_every: int = 10, adaptive_ssbr: bool = False, expert_equinorm_wd: float = 0.0, compile_orth: bool = False, muon_sr: bool = False):
        self.muon_params, adam_params, self.adam_vis_params, seen = [], [], [], set()
        gate_params, router_params, spinor_params = [], [], []
        adam_base_names, gate_names, router_names, spinor_names = [], [], [], []
        self._model_param_specs, self.muon_names, self.adam_names = [], [], []
        if adam_master not in ("off", "norm", "norm-xhc", "selective", "all"):
            raise ValueError(f"Unknown Adam master policy {adam_master}")
        self.adam_master = adam_master
        self._masters = {}
        norm_ids = {id(m.w) for m in model.modules() if isinstance(m, RMSNorm)}
        xhc_ids = {id(p) for m in model.modules() if isinstance(m, xHCSinkhorn) for p in m.parameters()}
        for name, p in model.named_parameters():
            canon = name.replace("._orig_mod.", ".")
            is_frozen_router = include_frozen_routers and ("routers." in canon)
            if (not p.requires_grad and not is_frozen_router) or id(p) in seen:
                continue
            seen.add(id(p))
            self._model_param_specs.append((canon, p.ndim, tuple(p.shape)))
            if p.ndim in (2, 3) and not any(k in name for k in ("emb", "head", "router", "pass_", "xhc", "log_h", "h_pre", "h_post", "o_gate", "sh_gate", "gdn2_erase", "gdn2_write", "engram", "a_proj", "b_proj", "conv_q", "conv_k", "conv_v", "g_kda_", "mhc_", "dyn_k2_gate", "pass_step_gate", "h0_anchor_gate", "ws_", "thought_proj", "swa_", "pass_mlp_gain", "recycle_", "kda_neg_gate", "canon_conv", "diff_gate_proj", "ouro_halt_head", "phase_down", "phase_up", "co_cpar", "u_proj", "mtp_proj", "spinor_")):
                self.muon_params.append(p)
                self.muon_names.append(canon)
            else:
                keep = (adam_master == "all" or
                        (adam_master in ("norm", "norm-xhc") and id(p) in norm_ids) or
                        (adam_master == "norm-xhc" and id(p) in xhc_ids) or
                        (adam_master == "selective" and not any(x in canon for x in ("engram", "gdn2_erase", "gdn2_write"))))
                if keep and p.dtype in (torch.bfloat16, torch.float16):
                    master = nn.Parameter(p.detach().float())
                    self._masters[canon] = (p, master)
                    target_p = master
                    self.adam_vis_params.append(p)
                else:
                    target_p = p
                    self.adam_vis_params.append(p)
                if include_frozen_routers and ("routers." in canon):
                    router_params.append(target_p)
                    router_names.append(canon)
                elif "spinor_" in canon:
                    spinor_params.append(target_p)
                    spinor_names.append(canon)
                elif gate_lr_mult != 1.0 and ("o_gate" in canon or "sh_gate" in canon):
                    gate_params.append(target_p)
                    gate_names.append(canon)
                else:
                    adam_params.append(target_p)
                    adam_base_names.append(canon)
                self.adam_names.append(canon)
        self.muon_lr, self.momentum, self.muon_wd, self.cpu_offload, self.ns_steps, self.fp8_muon_state = muon_lr, momentum, float(muon_wd), cpu_offload, ns_steps, fp8_muon_state
        base_orth = polar_express_5 if polar_express else newton_schulz_5
        if compile_orth and torch.cuda.is_available():
            try:
                self._orth_fn = torch.compile(base_orth, dynamic=True)
            except Exception:
                self._orth_fn = base_orth
        else:
            self._orth_fn = base_orth
        self.muon_rms_scale, self.polar_express, self.cautious, self.muon_sr = bool(muon_rms_scale), bool(polar_express), bool(cautious), bool(muon_sr)
        self.manifold_muon_core_cap = float(manifold_muon_core_cap)
        self.ssbr_eta = float(ssbr_eta)
        self.ssbr_every = max(1, int(ssbr_every))
        self.adaptive_ssbr = bool(adaptive_ssbr)
        self.expert_equinorm_wd = float(expert_equinorm_wd)
        self._step_count = 0
        self.manifold_muon_retract_rate = float(manifold_muon_retract_rate)
        self.manifold_power_iters = int(manifold_power_iters)
        c_start, c_end = int(core_block_range[0]), int(core_block_range[1])
        self._is_core_2d = []
        for canon, p in zip(self.muon_names, self.muon_params):
            is_c = False
            if p.ndim == 2 and c_end > c_start and canon.startswith("blocks."):
                try:
                    b_idx = int(canon.split(".")[1])
                    is_c = (c_start <= b_idx < c_end)
                except (IndexError, ValueError):
                    is_c = False
            self._is_core_2d.append(is_c)
        self._core_power_v = {}
        buf_dtype = torch.int8 if fp8_muon_state else torch.bfloat16
        self.muon_bufs = [torch.zeros(p.shape, dtype=buf_dtype, device=("cpu" if cpu_offload else p.device)) for p in self.muon_params]
        self.muon_scales = [1.0 for _ in self.muon_params]
        self.normuon = bool(normuon)
        self.normuon_beta2 = float(normuon_beta2)
        self.normuon_v = [torch.zeros(p.shape[:-1] + (1,), dtype=torch.float32, device=("cpu" if cpu_offload else p.device)) for p in self.muon_params] if self.normuon else []
        all_adam = adam_params + gate_params + router_params + spinor_params
        use_fused = bool((not cpu_offload) and all_adam and all(p.is_cuda for p in all_adam))
        adam_kw = dict(lr=adam_lr, betas=(adam_beta1, adam_beta2), weight_decay=adam_wd)
        if use_fused:
            adam_kw["fused"] = True
        if gate_params or router_params or spinor_params:
            groups = [{"params": adam_params, "lr": adam_lr, "lr_mult": 1.0, "group_name": "adam_base"}]
            self._adam_group_names = [list(adam_base_names)]
            if gate_params:
                groups.append({"params": gate_params, "lr": adam_lr * float(gate_lr_mult), "lr_mult": float(gate_lr_mult), "group_name": "gate"})
                self._adam_group_names.append(list(gate_names))
            if router_params:
                groups.append({"params": router_params, "lr": adam_lr * float(parent_router_lr_mult), "lr_mult": float(parent_router_lr_mult), "group_name": "parent_router"})
                self._adam_group_names.append(list(router_names))
            if spinor_params:
                groups.append({"params": spinor_params, "lr": adam_lr * 0.1, "lr_mult": 0.1, "weight_decay": 0.0, "group_name": "spinor"})
                self._adam_group_names.append(list(spinor_names))
            self.adam = torch.optim.AdamW(groups, **adam_kw)
        else:
            self._adam_group_names = [list(adam_base_names)]
            self.adam = torch.optim.AdamW(adam_params, **adam_kw)

    def zero_grad(self):
        self.adam.zero_grad(set_to_none=True)
        for p, _ in self._masters.values():
            p.grad = None
        for p in self.muon_params:
            p.grad = None

    def step(self, lr_scale: float = 1.0, ns_steps: int | None = None, muon_grad_finite: bool | None = None):
        self._step_count += 1
        steps = self.ns_steps if ns_steps is None else int(ns_steps)
        with torch.no_grad():
            for i, (p, buf) in enumerate(zip(self.muon_params, self.muon_bufs)):
                if muon_grad_finite is False:
                    break
                if p.grad is None or (muon_grad_finite is None and not torch.isfinite(p.grad).all()):
                    continue
                g = p.grad.bfloat16()
                orth_fn = self._orth_fn
                if self.fp8_muon_state:
                    b = buf.to(device=p.device, dtype=torch.bfloat16) * self.muon_scales[i]
                    b.mul_(self.momentum).add_(g)
                    upd = orth_fn(g + self.momentum * b, steps=steps)
                    amax = max(float(b.abs().max().item()), 1e-8)
                    new_s = amax / 127.0
                    buf.copy_((b / new_s).round().clamp(-127, 127).to(torch.int8).to(buf.device))
                    self.muon_scales[i] = new_s
                    del b
                elif self.cpu_offload:
                    b = buf.to(p.device)
                    b.mul_(self.momentum).add_(g)
                    upd = orth_fn(g + self.momentum * b, steps=steps)
                    buf.copy_(b.cpu())
                    del b
                else:
                    buf.mul_(self.momentum).add_(g)
                    upd = orth_fn(g + self.momentum * buf, steps=steps)
                if self.normuon:
                    v_row = upd.float().pow(2).mean(dim=-1, keepdim=True)
                    v_buf = self.normuon_v[i]
                    v_dev = v_buf.to(p.device) if self.cpu_offload else v_buf
                    v_dev.mul_(self.normuon_beta2).add_(v_row, alpha=1.0 - self.normuon_beta2)
                    if self.cpu_offload:
                        v_buf.copy_(v_dev.cpu())
                    r_scale = torch.rsqrt(v_dev + 1e-8)
                    r_scale = r_scale / r_scale.mean().clamp(min=1e-6)
                    upd = (upd.float() * r_scale).to(upd.dtype)
                if self.cautious:
                    mask = (upd.float() * g.float() > 0).to(upd.dtype)
                    if p.ndim == 3:
                        mask = mask / mask.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-3)
                    else:
                        mask = mask / mask.mean().clamp(min=1e-3)
                    upd = upd * mask
                aspect = (p.shape[-1] / p.shape[-2]) if p.ndim == 3 else (p.shape[-2] / p.shape[-1])
                scale = (0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))) if self.muon_rms_scale else (max(1.0, aspect) ** 0.5)
                if self.muon_sr and p.dtype == torch.bfloat16:
                    pf = p.float()
                    if self.muon_wd > 0.0:
                        pf.mul_(1.0 - self.muon_lr * lr_scale * self.muon_wd)
                    pf.add_(upd.float(), alpha=-self.muon_lr * lr_scale * scale)
                    if self.expert_equinorm_wd > 0.0 and p.ndim == 3 and p.shape[0] > 1:
                        en = pf.flatten(1).norm(dim=1)
                        en_mean = en.mean().clamp(min=1e-6)
                        ratio = (en / en_mean).pow(2) - 1.0
                        decay = (self.muon_lr * lr_scale * self.expert_equinorm_wd * ratio).clamp(-0.02, 0.02)
                        pf.mul_((1.0 - decay).view(-1, 1, 1))
                    if self.ssbr_eta > 0.0 and self._is_core_2d[i] and (self._step_count % self.ssbr_every == 0):
                        P = self._orth_fn(pf.bfloat16(), steps=5).float()
                        if self.adaptive_ssbr:
                            sigma_bar = (pf * P).sum() / (P.pow(2).sum() + 1e-8)
                            e_w = (pf - sigma_bar * P).norm() / (pf.norm() + 1e-8)
                            eta_eff = self.ssbr_eta * (e_w / 0.35).clamp(0.25, 2.0)
                            pf.sub_(eta_eff * (pf - sigma_bar * P))
                        else:
                            rms_p = pf.pow(2).mean().sqrt().clamp(min=1e-8)
                            rms_P = P.pow(2).mean().sqrt().clamp(min=1e-8)
                            pf.mul_(1.0 - self.ssbr_eta).add_(P * (rms_p / rms_P), alpha=self.ssbr_eta)
                    if self.manifold_muon_core_cap > 0.0 and self._is_core_2d[i] and (self._step_count % self.ssbr_every == 0):
                        v = self._core_power_v.get(i)
                        if v is None or v.device != pf.device:
                            v = torch.randn(pf.shape[1], 1, device=pf.device, dtype=torch.float32)
                            v = v / (v.norm() + 1e-12)
                        for _ in range(self.manifold_power_iters):
                            u_pow = pf @ v
                            u_pow = u_pow / (u_pow.norm() + 1e-12)
                            v = pf.T @ u_pow
                            v = v / (v.norm() + 1e-12)
                        self._core_power_v[i] = v
                        sn = (pf @ v).norm()
                        scale_t = torch.where(
                            sn > self.manifold_muon_core_cap,
                            1.0 - self.manifold_muon_retract_rate * (1.0 - self.manifold_muon_core_cap / sn.clamp_min(1e-6)),
                            sn.new_ones(()),
                        )
                        pf.mul_(scale_t)
                    p.copy_(_to_bf16_sr(pf))
                    continue
                if self.muon_wd > 0.0:
                    p.mul_(1.0 - self.muon_lr * lr_scale * self.muon_wd)
                p.add_(upd.to(p.dtype), alpha=-self.muon_lr * lr_scale * scale)
                if self.expert_equinorm_wd > 0.0 and p.ndim == 3 and p.shape[0] > 1:
                    en = p.float().flatten(1).norm(dim=1)
                    en_mean = en.mean().clamp(min=1e-6)
                    ratio = (en / en_mean).pow(2) - 1.0
                    decay = (self.muon_lr * lr_scale * self.expert_equinorm_wd * ratio).clamp(-0.02, 0.02)
                    p.mul_((1.0 - decay).view(-1, 1, 1).to(p.dtype))
                if self.ssbr_eta > 0.0 and self._is_core_2d[i] and (self._step_count % self.ssbr_every == 0):
                    pf = p.float()
                    P = self._orth_fn(p.bfloat16(), steps=5).float()
                    if self.adaptive_ssbr:
                        sigma_bar = (pf * P).sum() / (P.pow(2).sum() + 1e-8)
                        e_w = (pf - sigma_bar * P).norm() / (pf.norm() + 1e-8)
                        eta_eff = self.ssbr_eta * (e_w / 0.35).clamp(0.25, 2.0)
                        p.sub_((eta_eff * (pf - sigma_bar * P)).to(p.dtype))
                    else:
                        rms_p = pf.pow(2).mean().sqrt().clamp(min=1e-8)
                        rms_P = P.pow(2).mean().sqrt().clamp(min=1e-8)
                        P = P * (rms_p / rms_P)
                        p.mul_(1.0 - self.ssbr_eta).add_(P.to(p.dtype), alpha=self.ssbr_eta)
                if self.manifold_muon_core_cap > 0.0 and self._is_core_2d[i] and (self._step_count % self.ssbr_every == 0):
                    pf = p.float()
                    v = self._core_power_v.get(i)
                    if v is None or v.device != pf.device:
                        v = torch.randn(pf.shape[1], 1, device=pf.device, dtype=torch.float32)
                        v = v / (v.norm() + 1e-12)
                    for _ in range(self.manifold_power_iters):
                        u_pow = pf @ v
                        u_pow = u_pow / (u_pow.norm() + 1e-12)
                        v = pf.T @ u_pow
                        v = v / (v.norm() + 1e-12)
                    self._core_power_v[i] = v
                    sn = (pf @ v).norm()
                    scale_t = torch.where(
                        sn > self.manifold_muon_core_cap,
                        1.0 - self.manifold_muon_retract_rate * (1.0 - self.manifold_muon_core_cap / sn.clamp_min(1e-6)),
                        sn.new_ones(()),
                    )
                    p.mul_(scale_t.to(p.dtype))
        # Copy only after caller-side accumulation and clipping of visible gradients.
        for p, master in self._masters.values():
            master.grad = None if p.grad is None else p.grad.detach().float()
        cautious_snaps = []
        if self.cautious:
            for pg in self.adam.param_groups:
                lr_g, wd_g = float(pg["lr"]), float(pg["weight_decay"])
                for p in pg["params"]:
                    if p.grad is not None:
                        cautious_snaps.append((p, p.detach().clone(), p.grad.detach().clone(), lr_g, wd_g))
        self.adam.step()
        if self.cautious and cautious_snaps:
            with torch.no_grad():
                for p, pre_w, g_snap, lr_g, wd_g in cautious_snaps:
                    pre_decayed = pre_w * (1.0 - lr_g * wd_g)
                    adam_step = pre_decayed - p
                    mask = (adam_step.float() * g_snap.float() > 0).to(p.dtype)
                    mask = mask / mask.mean().clamp(min=1e-3)
                    p.copy_(pre_decayed - adam_step * mask)
        with torch.no_grad():
            for p, master in self._masters.values():
                if master.grad is not None:
                    p.copy_(master)
                master.grad = None

    def state_dict(self):
        result = {"muon_bufs": [b.cpu() for b in self.muon_bufs], "muon_scales": list(self.muon_scales), "adam": self.adam.state_dict()}
        if self.normuon:
            result["normuon_v"] = [v.cpu() for v in self.normuon_v]
        if self._masters:
            result["master_policy"] = self.adam_master
            result["adam_masters"] = {k: m.detach().cpu().clone() for k, (_, m) in self._masters.items()}
        return result

    def load_state_dict(self, sd, grafted_keys: set[str] | None = None):
        graft = set(grafted_keys or ())
        if graft:
            muon_overlap = graft & set(self.muon_names)
            assert not muon_overlap, f"Cannot graft Muon params mid-run: {sorted(muon_overlap)[:5]}"
        saved = sd.get("adam_masters")
        if self.normuon and "normuon_v" in sd:
            for v_dst, v_src in zip(self.normuon_v, sd["normuon_v"]):
                v_dst.copy_(v_src.to(v_dst.device))
        if saved is not None or "master_policy" in sd:
            expected_masters = set(self._masters) - graft
            if (saved is None or sd.get("master_policy") != self.adam_master
                    or set(saved) != expected_masters):
                raise ValueError("Resume requires the original --adam-master policy and parameter set")
        with torch.no_grad():
            for k, (p, master) in self._masters.items():
                # load_ckpt restores visible model weights first. Old checkpoints
                # cannot recover precision discarded by their previous optimizer.
                if saved is None or k in graft:
                    master.copy_(p)
                else:
                    v = saved[k]
                    if v.dtype != torch.float32 or v.shape != p.shape or not torch.equal(v.to(p), p):
                        raise ValueError(f"Master and visible weights disagree at {k}")
                    master.copy_(v)
        exact_match = (
            len(sd["muon_bufs"]) == len(self.muon_bufs)
            and all(b.shape == sb.shape for b, sb in zip(self.muon_bufs, sd["muon_bufs"]))
        )
        if exact_match:
            for b, sb in zip(self.muon_bufs, sd["muon_bufs"]):
                b.copy_(sb.to(b.device))
            if "muon_scales" in sd:
                self.muon_scales = [float(s) for s in sd["muon_scales"]]
            if not graft:
                self.adam.load_state_dict(sd["adam"])
                return
            old_adam = sd["adam"]
            old_pgs = old_adam.get("param_groups", [])
            if len(old_pgs) > len(self._adam_group_names):
                raise RuntimeError(
                    f"Opt-in graft param_group count mismatch: saved={len(old_pgs)} vs current={len(self._adam_group_names)}"
                )
            old_state = old_adam.get("state", {})
            new_state = {}
            new_pgs = []
            next_id = 0
            for gi, grp_names in enumerate(self._adam_group_names):
                cur_pg = self.adam.param_groups[gi]
                if gi >= len(old_pgs):
                    # Newly added opt-in group (e.g. spinor 0.1x rotor LR group): all params must be grafted.
                    assert all(cname in graft for cname in grp_names), f"New group {gi} contains non-grafted params"
                    new_ids = list(range(next_id, next_id + len(grp_names)))
                    next_id += len(grp_names)
                    new_pg = {k: v for k, v in cur_pg.items() if k != "params"}
                    new_pg["params"] = new_ids
                    new_pgs.append(new_pg)
                    continue
                old_pg = old_pgs[gi]
                old_ids = old_pg["params"]
                non_graft_ids = []
                new_ids = []
                for local_idx, cname in enumerate(grp_names):
                    new_id = next_id
                    next_id += 1
                    new_ids.append(new_id)
                    if cname not in graft:
                        non_graft_ids.append((local_idx, new_id))
                if len(non_graft_ids) != len(old_ids):
                    raise RuntimeError(
                        f"Opt-in graft group {gi} size mismatch: old={len(old_ids)} vs non_graft_new={len(non_graft_ids)}"
                    )
                for old_id, (local_idx, new_id) in zip(old_ids, non_graft_ids):
                    if old_id in old_state:
                        st_entry = old_state[old_id]
                        p_target = cur_pg["params"][local_idx]
                        for sk in ("exp_avg", "exp_avg_sq"):
                            if sk in st_entry and tuple(st_entry[sk].shape) != tuple(p_target.shape):
                                raise RuntimeError(
                                    f"Opt-in graft shape mismatch at {grp_names[local_idx]}[{sk}]: "
                                    f"{tuple(st_entry[sk].shape)} vs {tuple(p_target.shape)}"
                                )
                        new_state[new_id] = st_entry
                new_pg = dict(old_pg)
                new_pg["params"] = new_ids
                new_pgs.append(new_pg)
            self.adam.load_state_dict({"state": new_state, "param_groups": new_pgs})
            print(f"[resume] allow-optin-graft: grafted {len(graft)} fresh zero-shock Adam opt-in params", flush=True)
            return

        # Legacy migration: checkpoints saved before a_proj/b_proj/conv_* were excluded from Muon.
        legacy_excl = ("emb", "head", "router", "pass_", "xhc", "log_h", "h_pre", "h_post", "o_gate", "sh_gate", "gdn2_erase", "gdn2_write", "engram")
        legacy_muon, legacy_adam = [], []
        for canon, ndim, shape in self._model_param_specs:
            if ndim in (2, 3) and not any(k in canon for k in legacy_excl):
                legacy_muon.append((canon, shape))
            else:
                legacy_adam.append((canon, shape))

        adam_pgs = sd["adam"].get("param_groups", [])
        if (
            len(legacy_muon) != len(sd["muon_bufs"])
            or not all(sh == tuple(sb.shape) for (_, sh), sb in zip(legacy_muon, sd["muon_bufs"]))
            or len(adam_pgs) != 1
            or len(legacy_adam) != len(adam_pgs[0]["params"])
            or not set(self.muon_names).issubset({n for n, _ in legacy_muon})
        ):
            raise RuntimeError(
                f"Optimizer state mismatch: current muon={len(self.muon_bufs)} adam={len(self.adam_names)}, "
                f"saved muon={len(sd['muon_bufs'])} adam={sum(len(pg['params']) for pg in adam_pgs)}, "
                f"legacy_expected muon={len(legacy_muon)} adam={len(legacy_adam)}"
            )

        legacy_muon_idx = {n: i for i, (n, _) in enumerate(legacy_muon)}
        for i, name in enumerate(self.muon_names):
            li = legacy_muon_idx[name]
            self.muon_bufs[i].copy_(sd["muon_bufs"][li].to(self.muon_bufs[i].device))
            if "muon_scales" in sd:
                self.muon_scales[i] = float(sd["muon_scales"][li])

        legacy_adam_idx = {n: i for i, (n, _) in enumerate(legacy_adam)}
        old_state = sd["adam"]["state"]
        new_state = {}
        for new_i, name in enumerate(self.adam_names):
            if name in legacy_adam_idx and legacy_adam_idx[name] in old_state:
                new_state[new_i] = old_state[legacy_adam_idx[name]]
        new_pg = dict(adam_pgs[0])
        new_pg["params"] = list(range(len(self.adam_names)))
        self.adam.load_state_dict({"state": new_state, "param_groups": [new_pg]})
        print(
            f"[resume] migrated legacy optimizer state: moved {len(legacy_muon) - len(self.muon_names)} params "
            f"from Muon ({len(legacy_muon)}->{len(self.muon_names)}) to Adam ({len(legacy_adam)}->{len(self.adam_names)}); "
            f"preserved {len(self.muon_names)} Muon + {len(new_state)} Adam states",
            flush=True,
        )


def _restore_fp32_router_buffers(model: nn.Module):
    for mod in model.modules():
        if isinstance(mod, AuxFreeSparseMoE):
            mod.router_bias.data = mod.router_bias.data.float()
            mod._pending_counts.data = mod._pending_counts.data.float()
            if hasattr(mod, "split_cut"):
                mod.split_cut.data = mod.split_cut.data.float()
            if hasattr(mod, "dyn_p_thresh"):
                mod.dyn_p_thresh.data = mod.dyn_p_thresh.data.float()


def _set_parent_routers_frozen(model: nn.Module, frozen: bool):
    for mod in model.modules():
        if isinstance(mod, AuxFreeSparseMoE):
            mod.freeze_parent_router = frozen
            mod.routers.requires_grad_(not frozen)


def _fsync_path(path: Path, is_dir: bool = False):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_ckpt(ckpt_dir: Path, model: AureliusZeroLM, opt: HybridMuonAdamW, step: int, shard_idx: int, tok_off: int, weights_only: bool = False, data_meta: dict | None = None):
    import shutil, uuid
    if ckpt_dir.is_symlink() or (ckpt_dir.name.startswith("ckpt_step_") and ckpt_dir.exists()):
        raise RuntimeError(f"Refusing to overwrite checkpoint or link: {ckpt_dir}")
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    gen_id = uuid.uuid4().hex
    stage_dir = ckpt_dir.parent / f"ckpt_tmp_{gen_id}"
    stage_dir.mkdir(parents=False, exist_ok=False)
    try:
        sd = {
            k: ((v.float() if k.endswith(("router_bias", "split_cut", "dyn_p_thresh")) else v.bfloat16()).contiguous() if v.is_floating_point() else v.contiguous())
            for k, v in model.state_dict().items()
            if k != "head.weight"
        }
        st_save_file(sd, str(stage_dir / "model.safetensors"))
        _fsync_path(stage_dir / "model.safetensors")
        if not weights_only:
            torch.save({"gen_id": gen_id, "step": step, "shard_idx": shard_idx, "tok_off": tok_off, "opt": opt.state_dict(), "data_meta": data_meta or {}}, stage_dir / "trainer_state.pt")
            _fsync_path(stage_dir / "trainer_state.pt")
        (stage_dir / "meta.json").write_text(json.dumps({"gen_id": gen_id, "step": step, "shard_idx": shard_idx, "tok_off": tok_off, **(data_meta or {})}))
        _fsync_path(stage_dir / "meta.json")
        _fsync_path(stage_dir, is_dir=True)
        if ckpt_dir.exists():
            backup_dir = ckpt_dir.parent / f"ckpt_old_{gen_id}"
            os.replace(ckpt_dir, backup_dir)
            try:
                os.replace(stage_dir, ckpt_dir)
            except Exception:
                os.replace(backup_dir, ckpt_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.replace(stage_dir, ckpt_dir)
        _fsync_path(ckpt_dir.parent, is_dir=True)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


_OPTIN_KEY_TOKENS = (
    "w_attnres", "eta_attnres", "beta_v", "alpha_diff", "u_proj", "kappa_surp",
    "psi_esc", "alpha_lat", "halt_head", "mtp_proj", "mtp_norm",
    "engram", "gdn2_erase", "gdn2_write", "o_gate", "sh_gate", "w_down", "w_up", "q_down", "q_up", "conv_q", "conv_k", "conv_v", "sinks",
    "g_kda_", "mhc_", "dyn_k2_gate", "swa_", "pass_mlp_gain", "h0_anchor_gate", "recycle_", "ws_", "thought_proj", "co_cpar", "phase_", "snrl_", "kda_neg_gate", "dyn_p_thresh", "diff_alpha", "diff_gate_proj", "val_res_alpha", "canon_", "scal_", "cbxhc_", "dsp_", "relph_", "spinor_",
)


def _remap_state_dict(sd: dict, model: nn.Module, allow_missing_optin: bool = False, return_missing: bool = False):
    canon = {k.replace("._orig_mod.", "."): v for k, v in sd.items()}
    remapped = {}
    missing = []
    for tk in model.state_dict().keys():
        if tk == "head.weight" or tk.endswith(("._cos", "._sin")):
            continue
        ck = tk.replace("._orig_mod.", ".")
        if ck in canon:
            remapped[tk] = canon[ck]
        else:
            missing.append(tk)
    if allow_missing_optin and missing:
        hard_missing = [k for k in missing if not any(tok in k for tok in _OPTIN_KEY_TOKENS)]
        assert not hard_missing, f"Missing non-opt-in keys when loading state_dict: {hard_missing[:5]} (total {len(hard_missing)})"
        print(f"[init-from-safetensors] initialized {len(missing)} zero-init opt-in keys fresh", flush=True)
    else:
        assert not missing, f"Missing keys when loading state_dict: {missing[:5]} (total {len(missing)})"
    if return_missing:
        return remapped, missing
    return remapped


def _resume_state(p: Path):
    for name in ("trainer_state.pt", "model.safetensors"):
        if not (p / name).is_file() or (p / name).is_symlink():
            raise RuntimeError(f"Incomplete checkpoint: {p}/{name}")
    st = torch.load(p / "trainer_state.pt", map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(st.get("opt"), dict):
        raise RuntimeError(f"Missing optimizer: {p}")
    meta = p / "meta.json"
    side = json.loads(meta.read_text()) if meta.exists() else None
    for key in ("step", "shard_idx", "tok_off"):
        val = st.get(key)
        if type(val) is not int or val < 0 or (side is not None and side.get(key) != val):
            raise RuntimeError(f"Invalid or conflicting {key}: {p}")
    if p.name.startswith("ckpt_step_") and int(p.name.removeprefix("ckpt_step_")) != st["step"]:
        raise RuntimeError(f"Checkpoint directory and state disagree: {p}")
    for key, value in (st.get("data_meta") or {}).items():
        if side is not None and side.get(key) != value:
            raise RuntimeError(f"Inconsistent {key}: {p}")
    if side is not None and ("gen_id" in st or "gen_id" in side):
        if not isinstance(st.get("gen_id"), str) or not st.get("gen_id") or side.get("gen_id") != st.get("gen_id"):
            raise RuntimeError(f"Inconsistent gen_id: {p}")
    return st


def _select_resume_ckpt(out_dir: Path) -> Path | None:
    # Historical numbered links are mutable views of ckpt_final. Never rank by link name.
    candidates = []
    for p in sorted(out_dir.glob("ckpt_step_*")) + [out_dir / "ckpt_latest", out_dir / "ckpt_final"]:
        if p.is_symlink():
            if p.name.startswith("ckpt_step_") and p.resolve() == (out_dir / "ckpt_final").resolve() and p.is_dir():
                continue
            raise RuntimeError(f"Unexpected checkpoint symlink: {p}")
        if p.exists():
            st = _resume_state(p)
            rank = (
                int(st["step"]),
                int(st["shard_idx"]),
                int(st["tok_off"]),
                1 if not p.is_symlink() else 0,
                str(st.get("gen_id") or ""),
                p.stat().st_mtime_ns,
                p.name,
            )
            candidates.append((rank, p))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _resume_plan(out_dir, args):
    if args.resume and args.init_from_safetensors:
        raise RuntimeError("Choose either resume or initialization")
    if args.keep_ckpts < 0 or args.resume_floor < 0 or args.steps < 1:
        raise RuntimeError("Invalid training bounds")
    interrupted = out_dir / "ckpt_latest_tmp"
    if interrupted.exists() or interrupted.is_symlink():
        raise RuntimeError(f"Inspect interrupted rolling save before restarting: {interrupted}")
    chosen = _select_resume_ckpt(out_dir)
    if chosen is None:
        if args.resume or args.resume_floor or (out_dir / "train_metrics.jsonl").exists():
            raise RuntimeError(f"No resumable checkpoint in {out_dir}")
        return None
    if not args.resume:
        raise RuntimeError(f"Use --resume for existing run: {out_dir}")
    step = _resume_state(chosen)["step"]
    if not args.resume_floor <= step < args.steps:
        raise RuntimeError(f"Checkpoint step {step} outside [{args.resume_floor}, {args.steps})")
    return chosen


def _prune_after_restore(out_dir: Path, restored: Path, keep: int):
    import shutil
    if not keep:
        return
    restored_manifest = (_resume_state(restored).get("data_meta") or {}).get("manifest_sha256")
    protected = {restored.resolve()} | {p.resolve() for p in out_dir.iterdir() if p.is_symlink()}
    saves = []
    for p in out_dir.glob("ckpt_step_*"):
        if p.is_dir() and not p.is_symlink():
            st = _resume_state(p)
            if (st.get("data_meta") or {}).get("manifest_sha256") == restored_manifest:
                saves.append((st["step"], p))
    saves.sort()
    for _, p in saves[:-keep]:
        if p.resolve() not in protected and set(f.name for f in p.iterdir()) <= {"trainer_state.pt", "model.safetensors", "meta.json"}:
            print(f"Pruning {p} after restoration from {restored}", flush=True)
            shutil.rmtree(p)


def load_ckpt(ckpt_dir: Path, model: AureliusZeroLM, opt: HybridMuonAdamW, expected_data_meta: dict | None = None, allow_shard_switch: bool = False, allow_optin_graft: bool = False):
    sd = st_load_file(str(ckpt_dir / "model.safetensors"))
    if allow_optin_graft:
        remapped, missing = _remap_state_dict(sd, model, allow_missing_optin=True, return_missing=True)
        grafted_keys = {k.replace("._orig_mod.", ".") for k in missing}
    else:
        remapped = _remap_state_dict(sd, model)
        grafted_keys = set()
    model.load_state_dict(remapped, strict=False)
    model.head.weight = model.emb.weight
    _restore_fp32_router_buffers(model)
    st = _resume_state(ckpt_dir)
    saved_meta = st.get("data_meta") or {}
    switched = False
    if expected_data_meta:
        for key, digest in expected_data_meta.items():
            if saved_meta.get(key) != digest:
                if allow_shard_switch:
                    switched = True
                else:
                    raise RuntimeError(f"Missing or mismatched {key} on resume: {ckpt_dir}")
    if grafted_keys:
        opt.load_state_dict(st["opt"], grafted_keys=grafted_keys)
    else:
        opt.load_state_dict(st["opt"])
    if switched:
        print(f"[resume] shard switch allowed: manifest changed, resetting shard_idx=0 tok_off=0", flush=True)
        return int(st["step"]), 0, 0
    return int(st["step"]), int(st["shard_idx"]), int(st["tok_off"])


def run_test_resume():
    import tempfile

    torch.manual_seed(42)
    cfg = PRESETS["tiny-smoke"]
    data = torch.randint(0, cfg.vocab_size, (6, cfg.seq_len + 1))

    torch.manual_seed(123)
    m1 = AureliusZeroLM(cfg)
    o1 = HybridMuonAdamW(m1)
    for s in range(3):
        o1.zero_grad()
        l1 = m1.forward_loss(data[s : s + 2, :-1], data[s : s + 2, 1:])
        l1.backward()
        o1.step()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        torch.manual_seed(123)
        m2 = AureliusZeroLM(cfg)
        o2 = HybridMuonAdamW(m2)
        for s in range(2):
            o2.zero_grad()
            l2 = m2.forward_loss(data[s : s + 2, :-1], data[s : s + 2, 1:])
            l2.backward()
            o2.step()
        save_ckpt(td_p, m2, o2, step=2, shard_idx=0, tok_off=0)

        m3 = AureliusZeroLM(cfg)
        o3 = HybridMuonAdamW(m3)
        load_ckpt(td_p, m3, o3)
        o3.zero_grad()
        l3 = m3.forward_loss(data[2:4, :-1], data[2:4, 1:])
        l3.backward()
        o3.step()

        # Verify safetensors reload parity
        m3.eval(); m1.eval()
        with torch.no_grad():
            d_loss = abs(float(l1.item()) - float(l3.item()))
            p_diff = max(float((a - b).abs().max().item()) for a, b in zip(m1.parameters(), m3.parameters()))
    assert d_loss < 1e-4 and p_diff < 5e-3, f"Resume mismatch: d_loss={d_loss}, p_diff={p_diff}"

    # Also test looped Prelude -> Core x K -> Coda + xHC N=4 + act_ckpt=True + eval_passes=1,2,3
    loop_cfg = ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=2, h_exp=32, vocab_size=256, seq_len=64, chunk_size=16, use_xhc=True, loop_prelude=1, loop_core=2, loop_passes=2)
    torch.manual_seed(123)
    ml = AureliusZeroLM(loop_cfg, act_ckpt=True)
    ol = HybridMuonAdamW(ml)
    for s in range(2):
        ol.zero_grad()
        ll = ml.forward_loss(data[s : s + 2, :-1], data[s : s + 2, 1:])
        ll.backward()
        ml.update_router_biases()
        ol.step()
    ml.eval()
    with torch.no_grad():
        for kp in (1, 2, 3):
            lk = ml.forward_loss(data[2:4, :-1], data[2:4, 1:], eval_passes=kp)
            assert torch.isfinite(lk), f"Non-finite looped loss at K={kp}"

    # Verify FP8Linear CPU fallback & --init-from-safetensors round-trip
    with tempfile.TemporaryDirectory() as td2:
        p_st = Path(td2) / "init.safetensors"
        enable_fp8_linears(ml)
        l_fp8 = ml.forward_loss(data[0:2, :-1], data[0:2, 1:])
        assert torch.isfinite(l_fp8), "Non-finite FP8 fallback loss"
        sd_bf16 = {k: (v.bfloat16().contiguous() if v.is_floating_point() else v.contiguous()) for k, v in ml.state_dict().items() if k != "head.weight"}
        st_save_file(sd_bf16, str(p_st))
        ml2 = AureliusZeroLM(loop_cfg)
        ml2.load_state_dict(st_load_file(str(p_st)), strict=False)
        ml2.head.weight = ml2.emb.weight

    # Verify cpu_offload=True parity & weights_only=True save_ckpt
    torch.manual_seed(99)
    ma = AureliusZeroLM(cfg)
    oa = HybridMuonAdamW(ma, cpu_offload=False)
    torch.manual_seed(99)
    mb = AureliusZeroLM(cfg)
    ob = HybridMuonAdamW(mb, cpu_offload=True)
    for s in range(2):
        oa.zero_grad(); ob.zero_grad()
        la = ma.forward_loss(data[s : s + 2, :-1], data[s : s + 2, 1:])
        lb = mb.forward_loss(data[s : s + 2, :-1], data[s : s + 2, 1:])
        la.backward(); lb.backward()
        oa.step(); ob.step()
    offload_max_diff = max(float((a - b).abs().max().item()) for a, b in zip(ma.parameters(), mb.parameters()))
    assert offload_max_diff < 1e-6, f"cpu_offload mismatch: {offload_max_diff}"
    with tempfile.TemporaryDirectory() as td3:
        wo_dir = Path(td3) / "wo"
        save_ckpt(wo_dir, mb, ob, step=2, shard_idx=0, tok_off=0, weights_only=True)
        assert (wo_dir / "model.safetensors").exists() and not (wo_dir / "trainer_state.pt").exists()
    # Verify ns_steps=3 runs cleanly & fp8_muon_state=True parity
    ons = HybridMuonAdamW(mb, cpu_offload=False, ns_steps=3)
    ons.zero_grad()
    lns = mb.forward_loss(data[0:2, :-1], data[0:2, 1:])
    lns.backward()
    ons.step()
    assert torch.isfinite(lns)

    torch.manual_seed(77)
    m_bf = AureliusZeroLM(cfg)
    o_bf = HybridMuonAdamW(m_bf, fp8_muon_state=False)
    torch.manual_seed(77)
    m_q8 = AureliusZeroLM(cfg)
    o_q8 = HybridMuonAdamW(m_q8, fp8_muon_state=True)
    for s in range(2):
        o_bf.zero_grad(); o_q8.zero_grad()
        l_bf = m_bf.forward_loss(data[s : s + 2, :-1], data[s : s + 2, 1:])
        l_q8 = m_q8.forward_loss(data[s : s + 2, :-1], data[s : s + 2, 1:])
        l_bf.backward(); l_q8.backward()
        o_bf.step(); o_q8.step()
    fp8_muon_diff = max(float((a - b).abs().max().item()) for a, b in zip(m_bf.parameters(), m_q8.parameters()))
    assert fp8_muon_diff < 5e-3, f"fp8_muon_state mismatch: {fp8_muon_diff}"

    # Verify _orig_mod. remapping loads all block weights into uncompiled model
    with tempfile.TemporaryDirectory() as td4:
        p_om = Path(td4) / "orig_mod.safetensors"
        sd_om = {(k.replace("blocks.", "blocks._orig_mod.", 1) if k.startswith("blocks.") else k): v.bfloat16().contiguous() for k, v in m_bf.state_dict().items() if k != "head.weight"}
        # Proper blocks.<i>._orig_mod. format
        sd_om = {}
        for k, v in m_bf.state_dict().items():
            if k == "head.weight":
                continue
            parts = k.split(".", 2)
            nk = f"{parts[0]}.{parts[1]}._orig_mod.{parts[2]}" if len(parts) == 3 and parts[0] == "blocks" else k
            sd_om[nk] = v.bfloat16().contiguous() if v.is_floating_point() else v.contiguous()
        st_save_file(sd_om, str(p_om))
        m_uncomp = AureliusZeroLM(cfg)
        m_uncomp.load_state_dict(_remap_state_dict(st_load_file(str(p_om)), m_uncomp), strict=False)
        m_uncomp.head.weight = m_uncomp.emb.weight
        om_diff = max(float((a.bfloat16() - b.bfloat16()).abs().max().item()) for a, b in zip(m_bf.parameters(), m_uncomp.parameters()))
        assert om_diff == 0.0, f"_orig_mod. remap mismatch: {om_diff}"
    # Verify topk1_ste=True restores router gradient without forward loss shock
    cfg_tk_off = ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, topk1_ste=False)
    cfg_tk_on = ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, topk1_ste=True)
    torch.manual_seed(7)
    m_tk_off = AureliusZeroLM(cfg_tk_off)
    m_tk_on = AureliusZeroLM(cfg_tk_on)
    m_tk_on.load_state_dict(m_tk_off.state_dict())
    xtk = torch.randint(0, 256, (2, 32))
    ytk = torch.randint(0, 256, (2, 32))
    l_off = m_tk_off.forward_loss(xtk, ytk)
    l_off.backward()
    l_on = m_tk_on.forward_loss(xtk, ytk)
    l_on.backward()
    assert abs(float(l_off.item()) - float(l_on.item())) < 1e-4, "topk1_ste forward loss mismatch"
    gn_off = sum(float(p.grad.norm().item()) for n, p in m_tk_off.named_parameters() if "router" in n and p.grad is not None)
    gn_on = sum(float(p.grad.norm().item()) for n, p in m_tk_on.named_parameters() if "router" in n and p.grad is not None)
    topk1_ratio = gn_on / max(1e-12, gn_off)
    assert topk1_ratio > 10.0, f"topk1_ste_grad_ratio too small: {topk1_ratio}"

    # Verify manifest pinning, rolling ckpt_latest resume selection, and FP32 router_bias
    with tempfile.TemporaryDirectory() as td_m:
        td_mp = Path(td_m)
        m_fp = AureliusZeroLM(cfg).to(dtype=torch.bfloat16)
        _restore_fp32_router_buffers(m_fp)
        o_fp = HybridMuonAdamW(m_fp)
        dm_a = {"manifest_sha256": "aaa", "train_shards_sha256": "111"}
        dm_b = {"manifest_sha256": "bbb", "train_shards_sha256": "222"}
        save_ckpt(td_mp / "ckpt_step_000001", m_fp, o_fp, 1, 0, 10, data_meta=dm_a)
        save_ckpt(td_mp / "ckpt_latest", m_fp, o_fp, 5, 0, 50, data_meta=dm_a)
        sel = _select_resume_ckpt(td_mp)
        assert sel is not None and sel.name == "ckpt_latest", f"Expected ckpt_latest, got {sel}"
        try:
            load_ckpt(sel, m_fp, o_fp, expected_data_meta=dm_b)
            raise AssertionError("Expected RuntimeError on shard manifest mismatch")
        except RuntimeError:
            pass
        load_ckpt(sel, m_fp, o_fp, expected_data_meta=dm_a)
        for mod in m_fp.modules():
            if isinstance(mod, AuxFreeSparseMoE):
                assert mod.router_bias.dtype == torch.float32, f"Expected float32 router_bias, got {mod.router_bias.dtype}"

    # Verify zero-shock GDN-2, EngramMemory, Cautious Muon+AdamW, and opt-in init remapping
    cfg_base = ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=2, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16)
    cfg_upg = ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=2, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, gdn2_decoupled=True, engram_slots=256, engram_dim=32, cp_dves=True, mtp_weight=0.15)
    torch.manual_seed(11)
    m_base = AureliusZeroLM(cfg_base)
    m_upg = AureliusZeroLM(cfg_upg)
    m_upg.load_state_dict(_remap_state_dict(m_base.state_dict(), m_upg, allow_missing_optin=True), strict=False)
    m_upg.head.weight = m_upg.emb.weight
    xz = torch.randint(0, 256, (2, 32))
    yz = torch.randint(0, 256, (2, 32))
    m_base.eval(); m_upg.eval()
    with torch.no_grad():
        l_z0 = float(m_base.forward_loss(xz, yz).item())
        l_z1 = float(m_upg.forward_loss(xz, yz).item())
    zero_shock = abs(l_z0 - l_z1)
    assert zero_shock < 1e-6, f"Expected zero-shock on GDN2+Engram+CP_DVES init, got {zero_shock}"
    # Verify gdn_conv zero-shock, a_proj/b_proj excluded from Muon, cp_dves gated in Prelude/Coda, and loop_norm_anchor
    cfg_conv = ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=2, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, gdn_conv=True, loop_prelude=1, loop_core=2, loop_passes=2, cp_dves=True, loop_norm_anchor=True)
    m_conv = AureliusZeroLM(cfg_conv)
    assert not hasattr(m_conv.blocks[0], "u_proj") and not hasattr(m_conv.blocks[0], "kappa_surp"), "Prelude must not have cp_dves params"
    assert not hasattr(m_conv.blocks[3], "u_proj") and not hasattr(m_conv.blocks[3], "kappa_surp"), "Coda must not have cp_dves params"
    o_conv = HybridMuonAdamW(m_conv, cautious=True)
    muon_ids = {id(p) for p in o_conv.muon_params}
    for n, p in m_conv.named_parameters():
        if "a_proj" in n or "b_proj" in n or "conv_" in n:
            assert id(p) not in muon_ids, f"{n} must not be in Muon params"
    m_conv.eval()
    with torch.no_grad():
        for kp in (1, 2, 3, 4):
            assert torch.isfinite(m_conv.forward_loss(xz, yz, eval_passes=kp)), f"Non-finite norm-anchored loss at K={kp}"
    m_conv.train()
    m_upg.train()
    o_caut = HybridMuonAdamW(m_upg, cautious=True)
    for _ in range(2):
        o_caut.zero_grad()
        lc = m_upg.forward_loss(xz, yz)
        lc.backward()
        o_caut.step()
        assert torch.isfinite(lc), "Non-finite cautious loss"

    # Verify zero-shock --attn-sink (SDPAWithSink) + --swiglu-clamp + doc_mask=True + sinks.grad
    for dm_flag in (False, True):
        cfg_sink = ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=2, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, attn_sink=True, swiglu_clamp=7.0, doc_mask=dm_flag)
        m_sink = AureliusZeroLM(cfg_sink)
        m_sink.load_state_dict(_remap_state_dict(m_base.state_dict(), m_sink, allow_missing_optin=True), strict=False)
        m_sink.head.weight = m_sink.emb.weight
        m_sink.eval()
        with torch.no_grad():
            l_sink = float(m_sink.forward_loss(xz, yz).item())
        assert abs(l_sink - l_z0) < 1e-4, f"Expected zero-shock on attn_sink+swiglu_clamp (doc_mask={dm_flag}), got {abs(l_sink - l_z0)}"
        m_sink.train()
        o_sink = HybridMuonAdamW(m_sink)
        sink_muon_ids = {id(p) for p in o_sink.muon_params}
        for n, p in m_sink.named_parameters():
            if "sinks" in n:
                assert id(p) not in sink_muon_ids, f"{n} must not be in Muon params"
        o_sink.zero_grad()
        ls = m_sink.forward_loss(xz, yz)
        ls.backward()
        sink_mods = [mod for mod in m_sink.modules() if isinstance(mod, CausalSelfAttn)]
        assert sink_mods and all(mod.sinks.grad is not None and torch.isfinite(mod.sinks.grad).all() for mod in sink_mods)

    # Verify _to_bf16_sr unbiasedness on small updates (1e-5 added to 1.0)
    torch.manual_seed(0)
    sr_trials = torch.stack([_to_bf16_sr(torch.full((256,), 1.0 + 1e-5, dtype=torch.float32)).float() for _ in range(1000)])
    sr_mean_shift = float(sr_trials.mean().item()) - 1.0
    assert 2e-6 < sr_mean_shift < 3e-5, f"_to_bf16_sr unbiasedness check failed: shift={sr_mean_shift}"

    # Verify post_coda_aux=True forward/backward finiteness
    cfg_pca = ModelConfig(d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True, loop_prelude=1, loop_core=4, loop_passes=2, aux_ce_weight=0.1, self_kd_weight=0.1, post_coda_aux=True)
    m_pca = AureliusZeroLM(cfg_pca)
    l_pca = m_pca.forward_loss(xz, yz)
    assert torch.isfinite(l_pca)
    l_pca.backward()

    # Verify train_loop_passes=1 -> 2 checkpoint compatibility
    with tempfile.TemporaryDirectory() as tlp_tmp:
        tlp_dir = Path(tlp_tmp) / "ckpt_tlp"
        cfg_tlp1 = ModelConfig(d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True, loop_prelude=1, loop_core=4, loop_passes=2, train_loop_passes=1)
        m_tlp1 = AureliusZeroLM(cfg_tlp1)
        opt_tlp1 = HybridMuonAdamW(m_tlp1, muon_lr=0.01, adam_lr=3e-4)
        m_tlp1.train()
        opt_tlp1.zero_grad()
        l_tlp1 = m_tlp1.forward_loss(xz, yz)
        assert torch.isfinite(l_tlp1)
        l_tlp1.backward()
        assert m_tlp1.blocks[1].moe.routers[1].weight.grad is None, "routers[1] should not receive grad when train_loop_passes=1"
        save_ckpt(tlp_dir, m_tlp1, opt_tlp1, 1, 0, 0)
        cfg_tlp2 = ModelConfig(d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True, loop_prelude=1, loop_core=4, loop_passes=2, train_loop_passes=2)
        m_tlp2 = AureliusZeroLM(cfg_tlp2)
        opt_tlp2 = HybridMuonAdamW(m_tlp2, muon_lr=0.01, adam_lr=3e-4)
        load_ckpt(tlp_dir, m_tlp2, opt_tlp2)
        m_tlp2.train()
        opt_tlp2.zero_grad()
        l_tlp2 = m_tlp2.forward_loss(xz, yz)
        assert torch.isfinite(l_tlp2)
        l_tlp2.backward()
        assert m_tlp2.blocks[1].moe.routers[1].weight.grad is not None and torch.isfinite(m_tlp2.blocks[1].moe.routers[1].weight.grad).all()

    # Verify Knapsack-DP activation checkpointing selection & exact numerical parity vs uniform
    cfg_kn = ModelConfig(d=64, n_layers=8, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True, loop_prelude=2, loop_core=4, loop_passes=2, act_ckpt_frac=0.5, act_ckpt_policy="knapsack")
    cfg_un = ModelConfig(d=64, n_layers=8, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True, loop_prelude=2, loop_core=4, loop_passes=2, act_ckpt_frac=0.5, act_ckpt_policy="uniform")
    torch.manual_seed(7)
    m_un = AureliusZeroLM(cfg_un, act_ckpt=True)
    m_kn = AureliusZeroLM(cfg_kn, act_ckpt=True)
    m_kn.load_state_dict(m_un.state_dict())
    # Verify DP prioritizes higher ms/GiB density (GQA=200ms/1.0GiB > GDN=50ms/1.0GiB)
    test_plan = [(i, 0) for i in range(8)]
    test_mask = _compute_knapsack_ckpt_mask(test_plan, m_kn.blocks, 0.5, gdn_ms=50.0, gdn_mem=1.0, gqa_ms=200.0, gqa_mem=1.0)
    unckpt_gqa = sum(1 for i, ck in enumerate(test_mask) if (not ck) and m_kn.blocks[i].is_attn)
    assert unckpt_gqa == 2, f"Expected Knapsack DP to leave both high-density GQA blocks unckpt, got {unckpt_gqa}"
    m_un.train(); m_kn.train()
    l_un = m_un.forward_loss(xz, yz); l_un.backward()
    l_kn = m_kn.forward_loss(xz, yz); l_kn.backward()
    kn_loss_diff = abs(float(l_kn.item()) - float(l_un.item()))
    kn_grad_diff = max(
        float((a.grad - b.grad).abs().max().item())
        for a, b in zip(m_un.parameters(), m_kn.parameters())
        if a.grad is not None and b.grad is not None
    )
    assert kn_loss_diff < 1e-6 and kn_grad_diff < 1e-5, f"Knapsack parity failed: loss={kn_loss_diff}, grad={kn_grad_diff}"

    # Verify PC-CBxHC pass_idx >= 2 gate leaves pass_idx=2 unchanged when cbxhc_alpha_rot != 0
    xhc_gate = xHCSinkhorn(4, pc_cbxhc=True, n_passes=2, role_plane=(0, 1))
    with torch.no_grad():
        xhc_gate.cbxhc_alpha_rot.fill_(0.5)
        xhc_gate.cbxhc_beta_rw.fill_(0.5)
        xhc_gate.cbxhc_u.fill_(0.3)
        xhc_gate.cbxhc_v.fill_(0.3)
    xhc_base = xHCSinkhorn(4, pc_cbxhc=False)
    xhc_base.load_state_dict({k: v for k, v in xhc_gate.state_dict().items() if "cbxhc_" not in k}, strict=True)
    st_test = torch.randn(1, 4, 4, 16)
    dl_test = torch.randn(1, 4, 16)
    assert torch.equal(xhc_gate.read(st_test, pass_idx=2), xhc_base.read(st_test, pass_idx=2)), "PC-CBxHC gate failed on read(pass_idx=2)"
    assert torch.equal(xhc_gate.write(st_test, dl_test, pass_idx=2), xhc_base.write(st_test, dl_test, pass_idx=2)), "PC-CBxHC gate failed on write(pass_idx=2)"
    assert not torch.equal(xhc_gate.read(st_test, pass_idx=0), xhc_base.read(st_test, pass_idx=0)), "Expected PC-CBxHC active at pass_idx=0"

    # Verify mid-run allow_optin_graft=True resume (pc_cbxhc + relph_symploop onto base selective-master ckpt)
    with tempfile.TemporaryDirectory() as td_g:
        g_dir = Path(td_g) / "ckpt_base"
        cfg_g0 = ModelConfig(d=64, n_layers=8, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True, loop_prelude=2, loop_core=4, loop_passes=2, pc_cbxhc=False, relph_symploop=False)
        cfg_g1 = ModelConfig(d=64, n_layers=8, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True, loop_prelude=2, loop_core=4, loop_passes=2, pc_cbxhc=True, relph_symploop=True)
        torch.manual_seed(19)
        mg0 = AureliusZeroLM(cfg_g0).to(torch.bfloat16)
        _restore_fp32_router_buffers(mg0)
        og0 = HybridMuonAdamW(mg0, muon_lr=0.01, adam_lr=3e-4, adam_master="selective")
        for _ in range(2):
            og0.zero_grad()
            lg0 = mg0.forward_loss(xz, yz)
            lg0.backward()
            og0.step()
        mg0.eval()
        with torch.no_grad():
            base_g_loss = float(mg0.forward_loss(xz, yz).item())
        save_ckpt(g_dir, mg0, og0, step=2, shard_idx=0, tok_off=0)
        mg1 = AureliusZeroLM(cfg_g1).to(torch.bfloat16)
        _restore_fp32_router_buffers(mg1)
        og1 = HybridMuonAdamW(mg1, muon_lr=0.01, adam_lr=3e-4, adam_master="selective")
        load_ckpt(g_dir, mg1, og1, allow_optin_graft=True)
        mg1.eval()
        with torch.no_grad():
            graft_g_diff = abs(float(mg1.forward_loss(xz, yz).item()) - base_g_loss)
        assert graft_g_diff == 0.0, f"Expected zero-shock graft diff 0.0, got {graft_g_diff}"
        mg1.train()
        for _ in range(2):
            og1.zero_grad()
            lg1 = mg1.forward_loss(xz, yz)
            assert torch.isfinite(lg1)
            lg1.backward()
            og1.step()
        # Check gradients reached grafted params on final backward
        assert mg1.relph_blend.grad is not None and torch.isfinite(mg1.relph_blend.grad).all()
        assert mg1.blocks[0].xhc1.cbxhc_alpha_rot.grad is not None and torch.isfinite(mg1.blocks[0].xhc1.cbxhc_alpha_rot.grad).all()

    # Verify _build_doc_metadata consecutive-EOS collapse and CUDA gridY <= 2048 cap
    eos_run = torch.full((16, 2048), 5, dtype=torch.long)
    eos_run[0, :1500] = 1
    eos_run[1, :] = 1
    eos_run[2:, :1900] = 1
    _, _, cu_run, _ = _build_doc_metadata(eos_run, eos_id=1, skip_attn_mask=True)
    assert cu_run.numel() - 1 <= 32, f"Expected consecutive EOS collapse <= 32 segments, got {cu_run.numel() - 1}"
    alt_eos = torch.tensor([1, 5] * 1024, dtype=torch.long).unsqueeze(0).expand(4, 2048).contiguous()
    _, _, cu_alt, _ = _build_doc_metadata(alt_eos, eos_id=1, skip_attn_mask=True)
    assert cu_alt.numel() - 1 == 4, f"Expected >2048 transitions fallback to B=4 segments, got {cu_alt.numel() - 1}"

    # Verify native Spinor-GDN zero-shock parity, gradient flow, and allow_optin_graft with 0.1x rotor LR group
    with tempfile.TemporaryDirectory() as td_sp:
        sp_dir = Path(td_sp) / "ckpt_sp_base"
        cfg_sp0 = ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=False, spinor_gdn=False)
        cfg_sp1 = ModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=False, spinor_gdn=True)
        torch.manual_seed(29)
        ms0 = AureliusZeroLM(cfg_sp0).to(torch.bfloat16)
        os0 = HybridMuonAdamW(ms0, muon_lr=0.01, adam_lr=3e-4, adam_master="selective")
        for _ in range(2):
            os0.zero_grad(); ms0.forward_loss(xz, yz).backward(); os0.step()
        ms0.eval()
        with torch.no_grad():
            sp_base_loss = float(ms0.forward_loss(xz, yz).item())
        save_ckpt(sp_dir, ms0, os0, step=2, shard_idx=0, tok_off=0)
        ms1 = AureliusZeroLM(cfg_sp1).to(torch.bfloat16)
        os1 = HybridMuonAdamW(ms1, muon_lr=0.01, adam_lr=3e-4, adam_master="selective")
        load_ckpt(sp_dir, ms1, os1, allow_optin_graft=True)
        ms1.eval()
        with torch.no_grad():
            sp_graft_diff = abs(float(ms1.forward_loss(xz, yz).item()) - sp_base_loss)
        assert sp_graft_diff == 0.0, f"Expected spinor zero-shock diff 0.0, got {sp_graft_diff}"
        ms1.train()
        for _ in range(2):
            os1.zero_grad()
            l_sp = ms1.forward_loss(xz, yz)
            assert torch.isfinite(l_sp)
            l_sp.backward()
            os1.step()
        sp_gdn = ms1.blocks[0].mix
        with torch.no_grad():
            sp_gdn.spinor_gamma_t.fill_(0.2)
            sp_gdn.spinor_gamma_p.fill_(0.2)
            nn.init.normal_(sp_gdn.spinor_theta_up.weight, std=0.05)
            nn.init.normal_(sp_gdn.spinor_psi_up.weight, std=0.05)
        os1.zero_grad()
        l_sp2 = ms1.forward_loss(xz, yz)
        l_sp2.backward()
        assert sp_gdn.spinor_gamma_t.grad is not None and torch.isfinite(sp_gdn.spinor_gamma_t.grad).all()
        assert sp_gdn.spinor_gamma_p.grad is not None and torch.isfinite(sp_gdn.spinor_gamma_p.grad).all()
        assert any(pg.get("group_name") == "spinor" and abs(pg["lr"] - 3e-5) < 1e-8 for pg in os1.adam.param_groups)

    print(json.dumps({"RESUME_TEST_PASS": True, "d_loss": d_loss, "param_max_diff": p_diff, "loop_eval_K123": "PASS", "fp8_fallback_and_init_st": "PASS", "cpu_offload_max_diff": offload_max_diff, "ns_steps_3": "PASS", "fp8_muon_state_max_diff": fp8_muon_diff, "orig_mod_remap": "PASS", "topk1_ste_grad_ratio": round(topk1_ratio, 1), "manifest_pinning": "PASS", "rolling_resume_select": "PASS", "router_bias_fp32": "PASS", "gdn2_engram_zero_shock": round(zero_shock, 8), "cautious_opt_step": "PASS", "train_loop_passes_ckpt_compat": "PASS", "knapsack_ckpt_parity": "PASS", "pc_cbxhc_pass_gate": "PASS", "allow_optin_graft_resume": "PASS", "doc_metadata_eos_guard": "PASS", "spinor_gdn_zero_shock_graft": "PASS"}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="zero-4b-a1b-untied")
    ap.add_argument("--shards-dir", default="/media/aurelien033/T7 Shield/aurelius_zero_shards")
    ap.add_argument("--out-dir", default="/home/aurelien033/aurelius_zero/runs/default")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--micro-bs", type=int, default=1)
    ap.add_argument("--act-ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--test-resume", action="store_true")
    ap.add_argument("--loop-passes", type=int, default=None)
    ap.add_argument("--train-loop-passes", type=int, default=0)
    ap.add_argument("--eval-passes", type=int, default=None)
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=0)
    ap.add_argument("--n-experts", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--h-exp", type=int, default=None)
    ap.add_argument("--shared-expert", action="store_true")
    ap.add_argument("--lr-muon", type=float, default=0.02)
    ap.add_argument("--lr-adam", type=float, default=3e-4)
    ap.add_argument("--adam-master", choices=("off", "norm", "norm-xhc", "selective", "all"), default="off",
                    help="Optional FP32 AdamW master copies and moments. Muon and inference weights are unchanged in dtype.")
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--adam-beta1", type=float, default=0.9)
    ap.add_argument("--adam-beta2", type=float, default=0.95)
    ap.add_argument("--muon-wd", type=float, default=0.0)
    ap.add_argument("--adam-wd", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--lr-schedule", choices=("wsd", "cosine"), default="wsd")
    ap.add_argument("--total-steps", type=int, default=30518)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-floor", type=int, default=0)
    ap.add_argument("--keep-ckpts", type=int, default=0)
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--init-from-safetensors", default=None)
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=None)
    ap.add_argument("--cpu-opt-offload", action="store_true")
    ap.add_argument("--weights-only-ckpt", action="store_true")
    ap.add_argument("--ns-steps", type=int, default=5)
    ap.add_argument("--rolling-ckpt", action="store_true")
    ap.add_argument("--fp8-muon-state", action="store_true")
    ap.add_argument("--topk1-ste", action="store_true")
    ap.add_argument("--attn-head-gate", action="store_true")
    ap.add_argument("--shared-token-gate", action="store_true")
    ap.add_argument("--parent-experts", type=int, default=0)
    ap.add_argument("--freeze-parent-router", action="store_true")
    ap.add_argument("--doc-mask", action="store_true")
    ap.add_argument("--grouped-moe", action="store_true")
    ap.add_argument("--decoupled-clip", action="store_true")
    ap.add_argument("--muon-rms-scale", action="store_true")
    ap.add_argument("--polar-express", action="store_true")
    ap.add_argument("--normuon", action="store_true")
    ap.add_argument("--ouro-halt-weight", type=float, default=0.0)
    ap.add_argument("--loop-mono-weight", type=float, default=0.0)
    ap.add_argument("--ws-surprisal-gate", action="store_true")
    ap.add_argument("--xhc-orth-weight", type=float, default=0.0)
    ap.add_argument("--router-z-loss", type=float, default=0.0)
    ap.add_argument("--co-cpar", action="store_true")
    ap.add_argument("--co-cpar-rank", type=int, default=64)
    ap.add_argument("--ssbr-eta", type=float, default=0.0)
    ap.add_argument("--ssbr-every", type=int, default=10)
    ap.add_argument("--expert-equinorm-wd", type=float, default=0.0)
    ap.add_argument("--router-ss-aste", action="store_true")
    ap.add_argument("--gdn-data-phase", action="store_true")
    ap.add_argument("--loop-snrl", action="store_true")
    ap.add_argument("--gdn-gate-thermostat", type=float, default=0.0)
    ap.add_argument("--attn-diff-gate", action="store_true")
    ap.add_argument("--res-norm-thermostat", type=float, default=0.0)
    ap.add_argument("--loop-sparse-moe-frac", type=float, default=1.0)
    ap.add_argument("--attn-value-residual", action="store_true")
    ap.add_argument("--canon-a", action="store_true")
    ap.add_argument("--scal-loop", action="store_true")
    ap.add_argument("--scal-contract-w", type=float, default=0.0)
    ap.add_argument("--pc-cbxhc", action="store_true")
    ap.add_argument("--dsp-gdn", action="store_true")
    ap.add_argument("--adaptive-ssbr", action="store_true")
    ap.add_argument("--lg-rho-alpha", type=float, default=0.0)
    ap.add_argument("--muon-sr", action="store_true")
    ap.add_argument("--post-coda-aux", action="store_true")
    ap.add_argument("--qk-clip", type=float, default=0.0)
    ap.add_argument("--act-ckpt-every", type=int, default=1)
    ap.add_argument("--act-ckpt-frac", type=float, default=-1.0)
    ap.add_argument("--act-ckpt-policy", choices=("uniform", "knapsack"), default="uniform")
    ap.add_argument("--d", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--n-heads", type=int, default=None)
    ap.add_argument("--n-kv", type=int, default=None)
    ap.add_argument("--loop-prelude", type=int, default=None)
    ap.add_argument("--loop-core", type=int, default=None)
    ap.add_argument("--model-config-json", type=str, default=None)
    ap.add_argument("--wsd-decay-frac", type=float, default=0.15)
    ap.add_argument("--cp-dves", action="store_true")
    ap.add_argument("--sage-clr", action="store_true")
    ap.add_argument("--mtp-weight", type=float, default=0.0)
    ap.add_argument("--aux-ce", type=float, default=0.0)
    ap.add_argument("--self-kd", type=float, default=0.0)
    ap.add_argument("--self-kd-stride", type=int, default=1)
    ap.add_argument("--loop-passes-min", type=int, default=0)
    ap.add_argument("--rms-vis-scale", action="store_true")
    ap.add_argument("--xhc-break-sym", action="store_true")
    ap.add_argument("--gdn2-decoupled", action="store_true")
    ap.add_argument("--kda-channel-decay", action="store_true")
    ap.add_argument("--xhc-dynamic-mhc", action="store_true")
    ap.add_argument("--moe-dynamic-top-p", type=float, default=0.0)
    ap.add_argument("--loop-stochastic-k", action="store_true")
    ap.add_argument("--loop-mmla-rho2", type=float, default=0.0)
    ap.add_argument("--loop-damping-beta", type=float, default=1.0)
    ap.add_argument("--loop-max-passes", type=int, default=2)
    ap.add_argument("--gdn-horizon-reg", type=float, default=0.0)
    ap.add_argument("--gdn-multi-horizon-reg", type=float, default=0.0)
    ap.add_argument("--loop-h0-anchor", action="store_true")
    ap.add_argument("--workspace-slots", type=int, default=0)
    ap.add_argument("--workspace-dim", type=int, default=256)
    ap.add_argument("--moe-thought-router", action="store_true")
    ap.add_argument("--gdn-swa-window", type=int, default=0)
    ap.add_argument("--mlp-pass-adapter", action="store_true")
    ap.add_argument("--loop-token-recycle-gate", action="store_true")
    ap.add_argument("--gdn-conv", action="store_true")
    ap.add_argument("--loop-norm-anchor", action="store_true")
    ap.add_argument("--engram-slots", type=int, default=0)
    ap.add_argument("--engram-dim", type=int, default=128)
    ap.add_argument("--cautious", action="store_true")
    ap.add_argument("--attn-sink", action="store_true")
    ap.add_argument("--swiglu-clamp", type=float, default=0.0)
    ap.add_argument("--stream-attnres-only", action="store_true")
    ap.add_argument("--skip-expert-tau", type=float, default=0.0)
    ap.add_argument("--ns-steps-cooldown", type=int, default=0)
    ap.add_argument("--gate-lr-mult", type=float, default=1.0)
    ap.add_argument("--unfreeze-parent-router-step", type=int, default=0)
    ap.add_argument("--parent-router-lr-mult", type=float, default=0.2)
    ap.add_argument("--gdn-long-memory-init", action="store_true")
    ap.add_argument("--gqa-log-scaling-alpha", type=float, default=0.0)
    ap.add_argument("--gqa-log-scaling-n-floor", type=int, default=8192)
    ap.add_argument("--use-value-norm-no-gamma", action="store_true")
    ap.add_argument("--qk-l2-clip-threshold", type=float, default=0.0)
    ap.add_argument("--manifold-muon-core-cap", type=float, default=0.0)
    ap.add_argument("--manifold-muon-retract-rate", type=float, default=0.05)
    ap.add_argument("--liger-ce", action="store_true")
    ap.add_argument("--rho1-keep-frac", type=float, default=1.0)
    ap.add_argument("--router-bias-lr", type=float, default=1e-3)
    ap.add_argument("--kda-neg-eigval", action="store_true")
    ap.add_argument("--moe-target-avg-k", type=float, default=0.0)
    ap.add_argument("--attn-logit-softcap", type=float, default=0.0)
    ap.add_argument("--gdn-horizon-max", type=float, default=0.995)
    ap.add_argument("--allow-shard-switch", action="store_true")
    ap.add_argument("--relph-symploop", action="store_true")
    ap.add_argument("--spinor-gdn", action="store_true")
    ap.add_argument("--allow-optin-graft", action="store_true")
    args = ap.parse_args()

    if args.test_resume:
        run_test_resume()
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = _resume_plan(out_dir, args)
    cfg = copy.deepcopy(PRESETS[args.preset])
    if args.model_config_json:
        mc_data = json.loads(Path(args.model_config_json).read_text())
        mc_dict = mc_data.get("dst_cfg", mc_data)
        for k, v in mc_dict.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    if args.d is not None:
        cfg.d = int(args.d)
    if args.n_layers is not None:
        cfg.n_layers = int(args.n_layers)
    if args.n_heads is not None:
        cfg.n_heads = int(args.n_heads)
    if args.n_kv is not None:
        cfg.n_kv = int(args.n_kv)
    if args.loop_prelude is not None:
        cfg.loop_prelude = int(args.loop_prelude)
    if args.loop_core is not None:
        cfg.loop_core = int(args.loop_core)
    if args.topk1_ste:
        cfg.topk1_ste = True
    if args.attn_head_gate:
        cfg.attn_head_gate = True
    if args.shared_token_gate:
        cfg.shared_token_gate = True
    if args.parent_experts > 0:
        cfg.parent_experts = args.parent_experts
    if args.freeze_parent_router:
        cfg.freeze_parent_router = True
    if args.doc_mask:
        cfg.doc_mask = True
    if args.grouped_moe:
        cfg.grouped_moe = True
    if args.qk_clip > 0.0:
        cfg.qk_clip_tau = float(args.qk_clip)
    if args.gqa_log_scaling_alpha > 0.0:
        cfg.gqa_log_scaling_alpha = float(args.gqa_log_scaling_alpha)
    cfg.gqa_log_scaling_n_floor = int(args.gqa_log_scaling_n_floor)
    if args.use_value_norm_no_gamma:
        cfg.use_value_norm_no_gamma = True
    if args.qk_l2_clip_threshold > 0.0:
        cfg.qk_l2_clip_threshold = float(args.qk_l2_clip_threshold)
    if args.liger_ce:
        cfg.liger_ce = True
    if args.rho1_keep_frac < 1.0:
        cfg.rho1_keep_frac = float(args.rho1_keep_frac)
    if args.act_ckpt_every > 1:
        cfg.act_ckpt_every = int(args.act_ckpt_every)
    if args.act_ckpt_frac >= 0.0:
        cfg.act_ckpt_frac = float(args.act_ckpt_frac)
    cfg.act_ckpt_policy = str(args.act_ckpt_policy)
    if args.vocab_size is not None:
        cfg.vocab_size = args.vocab_size
    if args.n_experts is not None:
        cfg.n_experts = args.n_experts
    if args.top_k is not None:
        cfg.top_k = args.top_k
    if args.h_exp is not None:
        cfg.h_exp = args.h_exp
    if args.shared_expert:
        cfg.shared_expert = True
    if args.loop_passes is not None:
        cfg.loop_passes = args.loop_passes
    if args.train_loop_passes > 0:
        cfg.train_loop_passes = int(args.train_loop_passes)
    if args.cp_dves:
        cfg.cp_dves = True
    if args.stream_attnres_only:
        cfg.stream_attnres_only = True
    if args.skip_expert_tau > 0.0:
        cfg.skip_expert_tau = float(args.skip_expert_tau)
    if args.unfreeze_parent_router_step > 0:
        cfg.unfreeze_parent_router_step = int(args.unfreeze_parent_router_step)
    if args.gdn_long_memory_init:
        cfg.gdn_long_memory_init = True
    if args.sage_clr:
        cfg.sage_clr = True
    if args.mtp_weight > 0.0:
        cfg.mtp_weight = float(args.mtp_weight)
    if args.aux_ce > 0.0:
        cfg.aux_ce_weight = float(args.aux_ce)
    if args.self_kd > 0.0:
        cfg.self_kd_weight = float(args.self_kd)
    cfg.self_kd_stride = max(1, int(args.self_kd_stride))
    if args.loop_passes_min > 0:
        cfg.loop_passes_min = int(args.loop_passes_min)
    if args.seq_len > 0:
        cfg.seq_len = int(args.seq_len)
    if args.rms_vis_scale:
        cfg.rms_vis_scale = True
    if args.xhc_break_sym:
        cfg.xhc_break_sym = True
    if args.gdn2_decoupled:
        cfg.gdn2_decoupled = True
    if args.kda_channel_decay:
        cfg.kda_channel_decay = True
    if args.xhc_dynamic_mhc:
        cfg.xhc_dynamic_mhc = True
    if args.moe_dynamic_top_p > 0.0:
        cfg.moe_dynamic_top_p = float(args.moe_dynamic_top_p)
    if args.loop_stochastic_k:
        cfg.loop_stochastic_k = True
    if args.loop_mmla_rho2 > 0.0:
        cfg.loop_mmla_rho2 = float(args.loop_mmla_rho2)
    if args.loop_damping_beta < 1.0:
        cfg.loop_damping_beta = float(args.loop_damping_beta)
    if args.loop_max_passes > 2:
        cfg.loop_max_passes = int(args.loop_max_passes)
    if args.gdn_horizon_reg > 0.0:
        cfg.gdn_horizon_reg = float(args.gdn_horizon_reg)
    if args.gdn_multi_horizon_reg > 0.0:
        cfg.gdn_multi_horizon_reg = float(args.gdn_multi_horizon_reg)
    if args.loop_h0_anchor:
        cfg.loop_h0_anchor = True
    if args.workspace_slots > 0:
        cfg.workspace_slots = int(args.workspace_slots)
        cfg.workspace_dim = int(args.workspace_dim)
    if args.moe_thought_router:
        cfg.moe_thought_router = True
    if args.gdn_swa_window > 0:
        cfg.gdn_swa_window = int(args.gdn_swa_window)
    if args.mlp_pass_adapter:
        cfg.mlp_pass_adapter = True
    if args.loop_token_recycle_gate:
        cfg.loop_token_recycle_gate = True
    if args.gdn_conv:
        cfg.gdn_conv = True
    if args.loop_norm_anchor:
        cfg.loop_norm_anchor = True
    if args.engram_slots > 0:
        cfg.engram_slots = int(args.engram_slots)
    if args.engram_dim > 0:
        cfg.engram_dim = int(args.engram_dim)
    if args.attn_sink:
        cfg.attn_sink = True
    if args.swiglu_clamp > 0.0:
        cfg.swiglu_clamp = float(args.swiglu_clamp)
    if args.kda_neg_eigval:
        cfg.kda_neg_eigval = True
    if args.moe_target_avg_k > 0.0:
        cfg.moe_target_avg_k = float(args.moe_target_avg_k)
    if args.attn_logit_softcap > 0.0:
        cfg.attn_logit_softcap = float(args.attn_logit_softcap)
    cfg.gdn_horizon_max = float(args.gdn_horizon_max)
    cfg.ouro_halt_weight = float(args.ouro_halt_weight)
    cfg.loop_mono_weight = float(args.loop_mono_weight)
    cfg.ws_surprisal_gate = bool(args.ws_surprisal_gate)
    cfg.xhc_orth_weight = float(args.xhc_orth_weight)
    cfg.router_z_loss = float(args.router_z_loss)
    cfg.co_cpar = bool(args.co_cpar)
    cfg.co_cpar_rank = int(args.co_cpar_rank)
    cfg.router_ss_aste = bool(args.router_ss_aste)
    cfg.gdn_data_phase = bool(args.gdn_data_phase)
    cfg.loop_snrl = bool(args.loop_snrl)
    cfg.gdn_gate_thermostat = float(args.gdn_gate_thermostat)
    cfg.attn_diff_gate = bool(args.attn_diff_gate)
    cfg.res_norm_thermostat = float(args.res_norm_thermostat)
    cfg.loop_sparse_moe_frac = float(args.loop_sparse_moe_frac)
    cfg.attn_value_residual = bool(args.attn_value_residual)
    cfg.canon_a = bool(args.canon_a)
    cfg.scal_loop = bool(args.scal_loop)
    cfg.scal_contract_w = float(args.scal_contract_w)
    cfg.pc_cbxhc = bool(args.pc_cbxhc)
    cfg.dsp_gdn = bool(args.dsp_gdn)
    cfg.lg_rho_alpha = float(args.lg_rho_alpha)
    cfg.post_coda_aux = bool(args.post_coda_aux)
    cfg.relph_symploop = bool(args.relph_symploop)
    cfg.spinor_gdn = bool(args.spinor_gdn)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    manifest_bytes = (Path(args.shards_dir) / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    train_shards = [s["file"] for s in manifest["shards"] if s["file"].startswith("train_")][args.shard_start : args.shard_end]
    val_shards = [s["file"] for s in manifest["shards"] if s["file"].startswith("val_")]
    data_meta = {
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "train_shards_sha256": hashlib.sha256(json.dumps(train_shards).encode()).hexdigest(),
    }
    m = AureliusZeroLM(cfg, act_ckpt=args.act_ckpt).to(device=device, dtype=torch.bfloat16)
    _restore_fp32_router_buffers(m)
    if args.init_from_safetensors:
        sd_init = st_load_file(args.init_from_safetensors)
        m.load_state_dict(_remap_state_dict(sd_init, m, allow_missing_optin=True), strict=False)
        m.head.weight = m.emb.weight
        if args.xhc_break_sym:
            with torch.no_grad():
                for mod in m.modules():
                    if isinstance(mod, xHCSinkhorn) and mod.h_pre.numel() >= 4:
                        if float((mod.h_pre[2] - mod.h_pre[3]).abs().item()) < 1e-5 and float((mod.h_post[2] - mod.h_post[3]).abs().item()) < 1e-5:
                            mod.h_pre[2] += 1e-3
                            mod.h_pre[3] -= 1e-3
                            mod.h_post[2] += 1e-3
                            mod.h_post[3] -= 1e-3
                            mod.log_h[2, 3] += 0.5
                            mod.log_h[3, 2] -= 0.5
    if args.fp8:
        enable_fp8_linears(m)
    if args.compile:
        for i in range(len(m.blocks)):
            m.blocks[i] = torch.compile(m.blocks[i])
    include_frozen_routers = bool(args.freeze_parent_router and args.unfreeze_parent_router_step > 0)
    core_range = (cfg.loop_prelude, cfg.loop_prelude + cfg.loop_core) if cfg.loop_core > 0 else (0, 0)
    opt = HybridMuonAdamW(m, muon_lr=args.lr_muon, adam_lr=args.lr_adam, momentum=args.muon_momentum, adam_beta1=args.adam_beta1, adam_beta2=args.adam_beta2, muon_wd=args.muon_wd, adam_wd=args.adam_wd, cpu_offload=args.cpu_opt_offload, ns_steps=args.ns_steps, fp8_muon_state=args.fp8_muon_state, adam_master=args.adam_master, muon_rms_scale=args.muon_rms_scale, polar_express=args.polar_express, normuon=args.normuon, cautious=args.cautious, gate_lr_mult=args.gate_lr_mult, include_frozen_routers=include_frozen_routers, parent_router_lr_mult=args.parent_router_lr_mult, manifold_muon_core_cap=args.manifold_muon_core_cap, manifold_muon_retract_rate=args.manifold_muon_retract_rate, core_block_range=core_range, ssbr_eta=args.ssbr_eta, ssbr_every=args.ssbr_every, adaptive_ssbr=args.adaptive_ssbr, expert_equinorm_wd=args.expert_equinorm_wd, compile_orth=bool(args.compile and device == "cuda"), muon_sr=args.muon_sr)

    start_step, shard_idx, tok_off = 0, 0, 0
    if rc is not None:
        start_step, shard_idx, tok_off = load_ckpt(rc, m, opt, expected_data_meta=data_meta, allow_shard_switch=args.allow_shard_switch, allow_optin_graft=args.allow_optin_graft)
        if not args.resume_floor <= start_step < args.steps:
            raise RuntimeError(f"Out-of-range restored step {start_step}")
        for pg in opt.adam.param_groups:
            pg["betas"] = (args.adam_beta1, args.adam_beta2)
            pg["weight_decay"] = args.adam_wd

    if not (0 <= shard_idx < len(train_shards)):
        raise RuntimeError(f"Checkpoint shard_idx {shard_idx} out of range [0, {len(train_shards)})")
    shard_name = train_shards[shard_idx]
    shard_path = Path(args.shards_dir) / shard_name
    if not shard_path.is_file():
        raise RuntimeError(f"Missing shard file: {shard_path}")
    shard_entry = next((s for s in manifest.get("shards", []) if s.get("file") == shard_name), None)
    if shard_entry is not None and "tokens" in shard_entry:
        expected_bytes = int(shard_entry["tokens"]) * 2
        actual_bytes = shard_path.stat().st_size
        if actual_bytes < expected_bytes:
            raise RuntimeError(f"Truncated shard {shard_name}: {actual_bytes} < {expected_bytes} bytes")
    arr = np.memmap(shard_path, dtype=np.uint16, mode="r")
    if tok_off > len(arr):
        raise RuntimeError("Checkpoint cursor exceeds shard")
    stride = cfg.seq_len + 1
    if tok_off % stride != 0:
        old_off = tok_off
        new_off = ((tok_off + stride - 1) // stride) * stride
        if new_off + args.micro_bs * stride > len(arr):
            shard_idx = (shard_idx + 1) % len(train_shards)
            tok_off = 0
            arr = np.memmap(Path(args.shards_dir) / train_shards[shard_idx], dtype=np.uint16, mode="r")
        else:
            tok_off = new_off
        print(f"[resume] realigned tok_off {old_off} -> {tok_off} (shard_idx={shard_idx}) for stride={stride}", flush=True)
    if rc is not None:
        _prune_after_restore(out_dir, rc, args.keep_ckpts)
    log_f = open(out_dir / "train_metrics.jsonl", "a")
    routers_unfrozen = False

    for step in range(start_step, args.steps):
        if args.freeze_parent_router and args.unfreeze_parent_router_step > 0 and not routers_unfrozen and step >= args.unfreeze_parent_router_step:
            _set_parent_routers_frozen(m, False)
            routers_unfrozen = True
            print(f"[stage2] Unfroze parent routers at step {step} with lr_mult={args.parent_router_lr_mult}", flush=True)
        t0 = time.perf_counter()
        cur_ns_steps = args.ns_steps
        if args.lr_schedule == "wsd":
            decay_start = int((1.0 - args.wsd_decay_frac) * args.total_steps)
            if step < args.warmup_steps:
                lr_scale = (step + 1) / max(1, args.warmup_steps)
            elif step < decay_start:
                lr_scale = 1.0
            else:
                lr_scale = max(0.05, 1.0 - 0.95 * (step - decay_start) / max(1, args.total_steps - decay_start))
                if args.ns_steps_cooldown > 0:
                    cur_ns_steps = args.ns_steps_cooldown
        else:
            lr_scale = (step + 1) / max(1, args.warmup_steps) if step < args.warmup_steps else 0.1 + 0.9 * 0.5 * (
                1.0 + math.cos(math.pi * (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
            )
        for pg in opt.adam.param_groups:
            pg["lr"] = args.lr_adam * pg.get("lr_mult", 1.0) * lr_scale
        opt.zero_grad()
        loss_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        stride = cfg.seq_len + 1
        if tok_off % stride != 0:
            raise ValueError(f"Misaligned cursor tok_off={tok_off} for stride {stride}")
        chunks = []
        total_ntp_valid = 0
        total_mtp_valid = 0
        for _ in range(args.grad_accum):
            need = args.micro_bs * stride
            if tok_off + need > len(arr):
                shard_idx = (shard_idx + 1) % len(train_shards)
                tok_off = 0
                arr = np.memmap(Path(args.shards_dir) / train_shards[shard_idx], dtype=np.uint16, mode="r")
            np_chunk = np.array(arr[tok_off : tok_off + need], dtype=np.int32).reshape(args.micro_bs, stride)
            if cfg.doc_mask:
                total_ntp_valid += int(np.count_nonzero(np_chunk[:, :-1] != cfg.eos_id))
                total_mtp_valid += int(np.count_nonzero((np_chunk[:, :-2] != cfg.eos_id) & (np_chunk[:, 1:-1] != cfg.eos_id)))
            else:
                total_ntp_valid += int(args.micro_bs * (stride - 1))
                total_mtp_valid += int(args.micro_bs * max(0, stride - 2))
            chunk = torch.from_numpy(np_chunk).to(device, non_blocking=True).long()
            tok_off += need
            chunks.append(chunk)
        total_ntp_valid = max(1, total_ntp_valid)
        total_mtp_valid = max(1, total_mtp_valid)
        for chunk in chunks:
            loss = m.forward_loss(
                chunk[:, :-1], chunk[:, 1:],
                ntp_denom=float(total_ntp_valid),
                mtp_denom=float(total_mtp_valid),
                aux_scale=1.0 / args.grad_accum,
            )
            loss.backward()
            loss_acc_t = loss_acc_t + loss.detach().float()
        loss_acc = float(loss_acc_t.item())
        muon_finite = None
        if args.decoupled_clip:
            gn = float(torch.nn.utils.clip_grad_norm_(opt.adam_vis_params, 1.0).item())
            if opt.muon_params:
                m_gn = torch.nn.utils.clip_grad_norm_(opt.muon_params, 5.0)
                muon_finite = math.isfinite(float(m_gn.item()))
        else:
            gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
        cur_rb_lr = 0.0 if (args.lr_schedule == "wsd" and step >= int((1.0 - args.wsd_decay_frac) * args.total_steps)) else args.router_bias_lr
        m.update_router_biases(lr=cur_rb_lr)
        opt.step(lr_scale=lr_scale, ns_steps=cur_ns_steps, muon_grad_finite=muon_finite)
        if args.qk_clip > 0.0:
            with torch.no_grad():
                for mod in m.modules():
                    if isinstance(mod, CausalSelfAttn) and mod._last_smax is not None:
                        over = mod._last_smax > args.qk_clip
                        if over.any():
                            gamma = torch.clamp(args.qk_clip / mod._last_smax.clamp(min=1e-6), max=1.0).sqrt()
                            qw = mod.q.weight.view(mod.nh, mod.hd, -1)
                            qw.mul_(gamma.view(mod.nh, 1, 1).to(qw.dtype))
                            g_kv = gamma.view(mod.nkv, mod.nh // mod.nkv).amax(dim=1)
                            kw = mod.k.weight.view(mod.nkv, mod.hd, -1)
                            kw.mul_(g_kv.view(mod.nkv, 1, 1).to(kw.dtype))
        dt = time.perf_counter() - t0
        toks_step = args.micro_bs * cfg.seq_len * args.grad_accum
        rec = {
            "step": step + 1,
            "tokens_seen": (step + 1) * toks_step,
            "loss": round(loss_acc, 4),
            "grad_norm": round(gn, 3),
            "lr_scale": round(lr_scale, 4),
            "dt_s": round(dt, 3),
            "tok_per_s": round(toks_step / max(1e-6, dt), 1),
            "peak_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if torch.cuda.is_available() else 0.0,
        }
        if args.val_every > 0 and (step + 1) % args.val_every == 0 and val_shards:
            m.eval()
            val_arr = np.memmap(Path(args.shards_dir) / val_shards[0], dtype=np.uint16, mode="r")
            v_tot, v_n = 0.0, 0
            with torch.no_grad():
                for vi in range(0, min(len(val_arr) - (cfg.seq_len + 1), 16 * (cfg.seq_len + 1)), cfg.seq_len + 1):
                    vc = torch.from_numpy(np.array(val_arr[vi : vi + cfg.seq_len + 1], dtype=np.int64)).unsqueeze(0).to(device)
                    v_tot += float(m.forward_loss(vc[:, :-1], vc[:, 1:]).item())
                    v_n += 1
            rec["val_loss"] = round(v_tot / max(1, v_n), 4)
            with torch.no_grad():
                alphas = [torch.exp(-F.softplus(blk.mix.a_proj.bias.float())).median().item() for blk in m.blocks if isinstance(blk.mix, ChunkGDN)]
                if alphas:
                    rec["gdn_alpha_med"] = round(sum(alphas) / len(alphas), 4)
                    aw_norms = [blk.mix.a_proj.weight.float().norm(dim=1).mean().item() for blk in m.blocks if isinstance(blk.mix, ChunkGDN)]
                    rec["gdn_aw_norm"] = round(sum(aw_norms) / len(aw_norms), 3)
                rb_stds = [blk.moe.router_bias.float().std().item() for blk in m.blocks if hasattr(blk.moe, "router_bias")]
                if rb_stds:
                    rec["rb_std"] = round(sum(rb_stds) / len(rb_stds), 4)
                if cfg.use_xhc:
                    s23 = [float((blk.xhc1.h_pre[2] - blk.xhc1.h_pre[3]).abs().item()) for blk in m.blocks if hasattr(blk, "xhc1")]
                    if s23:
                        rec["xhc_s23_diff"] = round(sum(s23) / len(s23), 5)
                if cfg.moe_dynamic_top_p > 0.0:
                    k2_vals = [float(blk.moe._last_k2_t.item()) if getattr(blk.moe, "_last_k2_t", None) is not None else 0.0 for blk in m.blocks]
                    rec["moe_avg_k"] = round(1.0 + sum(k2_vals) / max(1, len(k2_vals)), 3)
                if cfg.loop_core > 0 and (step + 1) % (2 * args.val_every) == 0:
                    for ep in (1, 3):
                        vt, vn = 0.0, 0
                        for vi in range(0, min(len(val_arr) - (cfg.seq_len + 1), 4 * (cfg.seq_len + 1)), cfg.seq_len + 1):
                            vc = torch.from_numpy(np.array(val_arr[vi : vi + cfg.seq_len + 1], dtype=np.int64)).unsqueeze(0).to(device)
                            vt += float(m.forward_loss(vc[:, :-1], vc[:, 1:], eval_passes=ep).item())
                            vn += 1
                        rec[f"val_loss_k{ep}"] = round(vt / max(1, vn), 4)
            m.train()
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if args.ckpt_every > 0 and (step + 1) % args.ckpt_every == 0:
            if args.rolling_ckpt:
                import shutil
                tmp_c = out_dir / "ckpt_latest_tmp"
                if tmp_c.exists():
                    shutil.rmtree(tmp_c)
                save_ckpt(tmp_c, m, opt, step + 1, shard_idx, tok_off, weights_only=args.weights_only_ckpt, data_meta=data_meta)
                tgt_c = out_dir / "ckpt_latest"
                if tgt_c.exists():
                    shutil.rmtree(tgt_c)
                tmp_c.rename(tgt_c)
            else:
                save_ckpt(out_dir / f"ckpt_step_{step + 1:06d}", m, opt, step + 1, shard_idx, tok_off, weights_only=args.weights_only_ckpt, data_meta=data_meta)
    save_ckpt(out_dir / "ckpt_final", m, opt, args.steps, shard_idx, tok_off, weights_only=args.weights_only_ckpt, data_meta=data_meta)


if __name__ == "__main__":
    main()
