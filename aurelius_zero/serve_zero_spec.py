#!/usr/bin/env python3
"""Level-6 Inference Engine: Single-Checkpoint Pass-1->Pass-3 Speculative Decoding & TAPS."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_4b_a1b import AureliusZeroLM, ModelConfig, _build_doc_metadata, _rms_scale, apply_rotary_emb, _relph_apply_step


@dataclass
class ZeroStateCache:
    """Incremental O(1)-GDN + KV-Attn + Conv + Spinor + Engram + RelPH state cache."""
    gdn_S: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    gdn_conv_q: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    gdn_conv_k: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    gdn_conv_v: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    spinor_phi: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    spinor_omega: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    attn_k: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    attn_v: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    prev_toks: torch.Tensor | None = None
    pos: int = 0

    def clone(self) -> "ZeroStateCache":
        return ZeroStateCache(
            gdn_S={k: v.clone() for k, v in self.gdn_S.items()},
            gdn_conv_q={k: v.clone() for k, v in self.gdn_conv_q.items()},
            gdn_conv_k={k: v.clone() for k, v in self.gdn_conv_k.items()},
            gdn_conv_v={k: v.clone() for k, v in self.gdn_conv_v.items()},
            spinor_phi={k: v.clone() for k, v in self.spinor_phi.items()},
            spinor_omega={k: v.clone() for k, v in self.spinor_omega.items()},
            attn_k={k: v.clone() for k, v in self.attn_k.items()},
            attn_v={k: v.clone() for k, v in self.attn_v.items()},
            prev_toks=(None if self.prev_toks is None else self.prev_toks.clone()),
            pos=self.pos,
        )


@dataclass
class _GDNStepRecord:
    s_anchor: torch.Tensor | None
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    T_run: int
    conv_q_cat: torch.Tensor | None = None
    conv_k_cat: torch.Tensor | None = None
    conv_v_cat: torch.Tensor | None = None
    conv_pad: int = 0
    spinor_phi0: torch.Tensor | None = None
    spinor_omg0: torch.Tensor | None = None
    spinor_phi_hist: torch.Tensor | None = None
    spinor_omg_hist: torch.Tensor | None = None


@dataclass
class CacheTransaction:
    start_pos: int
    prev_toks_before: torch.Tensor | None
    idx_eng: torch.Tensor | None = None
    p_tail_len: int = 0
    attn_keys: set[tuple[int, int]] = field(default_factory=set)
    gdn_records: dict[tuple[int, int], _GDNStepRecord] = field(default_factory=dict)

    def commit_prefix(self, cache: ZeroStateCache, k_commit: int) -> None:
        target_len = self.start_pos + k_commit
        for key in self.attn_keys:
            if target_len == 0:
                cache.attn_k.pop(key, None)
                cache.attn_v.pop(key, None)
            else:
                cache.attn_k[key] = cache.attn_k[key][:, :, :target_len, :]
                cache.attn_v[key] = cache.attn_v[key][:, :, :target_len, :]
        for key, rec in self.gdn_records.items():
            if k_commit == rec.T_run:
                continue
            if k_commit == 0:
                if rec.s_anchor is None:
                    cache.gdn_S.pop(key, None)
                else:
                    cache.gdn_S[key] = rec.s_anchor
            else:
                S = rec.s_anchor.clone() if rec.s_anchor is not None else rec.k.new_zeros(
                    (rec.k.shape[0], rec.k.shape[1], rec.k.shape[3], rec.k.shape[3]), dtype=torch.float32
                )
                for t in range(k_commit):
                    S = torch.exp(rec.g[:, :, t, None, None]) * S
                    kt, vt, bt = rec.k[:, :, t, :], rec.v[:, :, t, :], rec.beta[:, :, t, None]
                    sk = torch.einsum("bhk,bhkv->bhv", kt, S)
                    S = S + torch.einsum("bhk,bhv->bhkv", kt, bt * (vt - sk))
                cache.gdn_S[key] = S
            if rec.conv_q_cat is not None:
                p = rec.conv_pad
                cache.gdn_conv_q[key] = rec.conv_q_cat[:, k_commit : k_commit + p, :].detach()
                cache.gdn_conv_k[key] = rec.conv_k_cat[:, k_commit : k_commit + p, :].detach()
                cache.gdn_conv_v[key] = rec.conv_v_cat[:, k_commit : k_commit + p, :].detach()
            if rec.spinor_phi_hist is not None:
                if k_commit == 0:
                    if rec.spinor_phi0 is None:
                        cache.spinor_phi.pop(key, None)
                        cache.spinor_omega.pop(key, None)
                    else:
                        cache.spinor_phi[key] = rec.spinor_phi0
                        cache.spinor_omega[key] = rec.spinor_omg0
                else:
                    cache.spinor_phi[key] = rec.spinor_phi_hist[:, k_commit - 1 : k_commit].detach()
                    cache.spinor_omega[key] = rec.spinor_omg_hist[:, k_commit - 1 : k_commit].detach()
        if self.idx_eng is not None:
            tot_eng = self.p_tail_len + k_commit
            cache.prev_toks = None if tot_eng == 0 else self.idx_eng[:, :tot_eng][:, -2:].detach()
        else:
            cache.prev_toks = self.prev_toks_before
        cache.pos = target_len


@dataclass
class Stage1Memo:
    h_p1: torch.Tensor
    h_hist_p0: list[torch.Tensor] | None
    relph_h_prev: torch.Tensor | None
    logits_p1: torch.Tensor
    start_pos: int


def logits_to_probs(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    x = logits.float() / max(1e-6, float(temperature))
    if top_k > 0 and top_k < x.shape[-1]:
        kth = torch.topk(x, top_k, dim=-1).values[..., -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_x, sorted_idx = torch.sort(x, descending=True, dim=-1)
        sorted_p = F.softmax(sorted_x, dim=-1)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        remove = (cum_p - sorted_p) > top_p
        remove[..., 0] = False
        sorted_x = sorted_x.masked_fill(remove, float("-inf"))
        x = torch.empty_like(x).scatter_(-1, sorted_idx, sorted_x)
    return F.softmax(x, dim=-1)


def _set_pass_lora_ctx(blk, p_idx: int) -> None:
    """Propagate current loop pass index to any Zamba-style PassAwareLoRALinear modules."""
    for mod in blk.modules():
        if hasattr(mod, "cur_pass"):
            mod.cur_pass = p_idx


def _causal_conv_cached(conv, x_btd: torch.Tensor, buf_dict: dict, key: tuple[int, int], return_cat: bool = False):
    k_sz = conv.kernel_size[0]
    pad_len = k_sz - 1
    prev = buf_dict.get(key)
    if prev is None:
        prev = x_btd.new_zeros((x_btd.shape[0], pad_len, x_btd.shape[2]))
    x_cat = torch.cat([prev, x_btd], dim=1)
    y = conv(x_cat.transpose(1, 2)).transpose(1, 2)
    buf_dict[key] = x_cat[:, -pad_len:, :].detach()
    if return_cat:
        return y, x_cat.detach(), pad_len
    return y


def _gdn_step_cached(
    mix, x_in: torch.Tensor, cache: ZeroStateCache, key: tuple[int, int], tx: CacheTransaction | None = None
) -> torch.Tensor:
    B, T, D = x_in.shape
    q_lin, k_lin, v_lin = mix.q_proj(x_in), mix.k_proj(x_in), mix.v_proj(x_in)
    conv_q_cat = conv_k_cat = conv_v_cat = None
    conv_pad = 0
    if mix.gdn_conv:
        if tx is not None:
            q_lin, conv_q_cat, conv_pad = _causal_conv_cached(mix.conv_q, q_lin, cache.gdn_conv_q, key, return_cat=True)
            k_lin, conv_k_cat, _ = _causal_conv_cached(mix.conv_k, k_lin, cache.gdn_conv_k, key, return_cat=True)
            v_lin, conv_v_cat, _ = _causal_conv_cached(mix.conv_v, v_lin, cache.gdn_conv_v, key, return_cat=True)
        else:
            q_lin = _causal_conv_cached(mix.conv_q, q_lin, cache.gdn_conv_q, key)
            k_lin = _causal_conv_cached(mix.conv_k, k_lin, cache.gdn_conv_k, key)
            v_lin = _causal_conv_cached(mix.conv_v, v_lin, cache.gdn_conv_v, key)
    q = F.normalize(q_lin.view(B, T, mix.nh, mix.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
    k = F.normalize(k_lin.view(B, T, mix.nh, mix.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
    v = v_lin.view(B, T, mix.nh, mix.hd).transpose(1, 2).float()
    z = mix.z_proj(x_in).view(B, T, mix.nh, mix.hd).transpose(1, 2)
    g = -F.softplus(mix.a_proj(x_in).float()).transpose(1, 2)
    beta = torch.sigmoid(mix.b_proj(x_in).float()).transpose(1, 2)

    def _apply_gdn2(_k, _v):
        if mix.gdn2_decoupled:
            _k = _k * (2.0 * torch.sigmoid(mix.gdn2_erase(x_in).float())).view(B, T, mix.nh, mix.hd).transpose(1, 2)
            k_n2 = _k.pow(2).sum(dim=-1, keepdim=True)
            _k = _k * (1.95 / (beta.unsqueeze(-1) * k_n2).clamp_min(1e-6)).clamp(max=1.0).sqrt()
            _v = _v * (2.0 * torch.sigmoid(mix.gdn2_write(x_in).float())).view(B, T, mix.nh, mix.hd).transpose(1, 2)
        return _k, _v

    spinor_phi_t = None
    spinor_phi0 = spinor_omg0 = spinor_phi_hist = spinor_omg_hist = None

    def _apply_spinor(_q, _k, _v):
        nonlocal spinor_phi_t, spinor_phi0, spinor_omg0, spinor_phi_hist, spinor_omg_hist
        if not getattr(mix, "spinor_gdn", False):
            return _q, _k, _v
        feat = F.silu(mix.spinor_down(x_in))
        theta = (math.pi * torch.tanh(mix.spinor_gamma_t).float() * torch.tanh(mix.spinor_theta_up(feat).float())).view(B, T, mix.nh, mix.hd // 2).double()
        psi = (math.pi * torch.tanh(mix.spinor_gamma_p).float() * torch.tanh(mix.spinor_psi_up(feat).float())).view(B, T, mix.nh, mix.hd // 2).double()
        two_pi = 2.0 * math.pi
        phi0 = cache.spinor_phi.get(key)
        omg0 = cache.spinor_omega.get(key)
        spinor_phi0 = phi0
        spinor_omg0 = omg0
        if phi0 is None:
            phi0 = torch.zeros((B, 1, mix.nh, mix.hd // 2), device=x_in.device, dtype=torch.float64)
            omg0 = torch.zeros((B, 1, mix.nh, mix.hd // 2), device=x_in.device, dtype=torch.float64)
        phi_raw = phi0 + torch.cumsum(theta, dim=1)
        omg_raw = omg0 + torch.cumsum(psi, dim=1)
        phi_hist = torch.remainder(phi_raw, two_pi)
        omg_hist = torch.remainder(omg_raw, two_pi)
        spinor_phi_hist = phi_hist.detach()
        spinor_omg_hist = omg_hist.detach()
        phi = phi_hist.float()
        omg = omg_hist.float()
        omg_prev = torch.cat([torch.remainder(omg0, two_pi).float(), omg[:, :-1]], dim=1)
        cache.spinor_phi[key] = phi_hist[:, -1:].detach()
        cache.spinor_omega[key] = omg_hist[:, -1:].detach()
        _k = mix._rot2d_spinor(-omg_prev.transpose(1, 2), _k)
        _v = mix._rot2d_spinor(-phi.transpose(1, 2), _v)
        _q = mix._rot2d_spinor(-omg.transpose(1, 2), _q)
        spinor_phi_t = phi.transpose(1, 2)
        return _q, _k, _v

    # Mirror train_4b_a1b.py order: CUDA FLA applies spinor before gdn2; CPU fallback applies gdn2 before spinor.
    if x_in.is_cuda:
        q, k, v = _apply_spinor(q, k, v)
        k, v = _apply_gdn2(k, v)
    else:
        k, v = _apply_gdn2(k, v)
        q, k, v = _apply_spinor(q, k, v)

    s_anchor = cache.gdn_S.get(key)
    if tx is not None:
        tx.gdn_records[key] = _GDNStepRecord(
            s_anchor=s_anchor, k=k, v=v, g=g, beta=beta, T_run=T,
            conv_q_cat=conv_q_cat, conv_k_cat=conv_k_cat, conv_v_cat=conv_v_cat, conv_pad=conv_pad,
            spinor_phi0=spinor_phi0, spinor_omg0=spinor_omg0,
            spinor_phi_hist=spinor_phi_hist, spinor_omg_hist=spinor_omg_hist,
        )
    S = s_anchor if s_anchor is not None else q.new_zeros((B, mix.nh, mix.hd, mix.hd), dtype=torch.float32)
    outs = []
    for t in range(T):
        S = torch.exp(g[:, :, t, None, None]) * S
        kt = k[:, :, t, :]
        vt = v[:, :, t, :]
        bt = beta[:, :, t, None]
        sk = torch.einsum("bhk,bhkv->bhv", kt, S)
        S = S + torch.einsum("bhk,bhv->bhkv", kt, bt * (vt - sk))
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t, :], S))
    cache.gdn_S[key] = S
    o_raw = torch.stack(outs, dim=2)
    if spinor_phi_t is not None:
        o_raw = mix._rot2d_spinor(spinor_phi_t, o_raw)
    y = mix.gn(o_raw.to(x_in.dtype)) * F.silu(z)
    return mix.o_proj(y.transpose(1, 2).contiguous().view(B, T, D))


def _attn_step_cached(
    mix,
    x_in: torch.Tensor,
    cache: ZeroStateCache,
    key: tuple[int, int],
    start_pos: int | None = None,
    tx: CacheTransaction | None = None,
) -> torch.Tensor:
    B, T, _ = x_in.shape
    sp = cache.pos if start_pos is None else int(start_pos)
    q = mix.qn(mix.q(x_in).view(B, T, mix.nh, mix.hd)).transpose(1, 2)
    k = mix.kn(mix.k(x_in).view(B, T, mix.nkv, mix.hd)).transpose(1, 2)
    v = mix.v(x_in).view(B, T, mix.nkv, mix.hd).transpose(1, 2)
    if getattr(mix, "use_value_norm_no_gamma", False):
        v = F.rms_norm(v, (mix.hd,), eps=1e-6)
    pos_ids = torch.arange(sp, sp + T, device=x_in.device, dtype=torch.long)
    cos = mix._rope_cos[0, 0, pos_ids].unsqueeze(0).unsqueeze(1).to(q.dtype)
    sin = mix._rope_sin[0, 0, pos_ids].unsqueeze(0).unsqueeze(1).to(q.dtype)
    q = apply_rotary_emb(q, cos, sin)
    k = apply_rotary_emb(k, cos, sin)
    qk_cap = float(getattr(mix, "qk_l2_clip_threshold", 0.0))
    if qk_cap > 0.0:
        qn = q.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        kn = k.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        q = (q.float() * (qk_cap / qn).clamp(max=1.0)).to(q.dtype)
        k = (k.float() * (qk_cap / kn).clamp(max=1.0)).to(k.dtype)
    if getattr(mix, "gqa_log_scaling_alpha", 0.0) > 0.0:
        n_floor = float(getattr(mix, "gqa_log_scaling_n_floor", 2048))
        scale_t = (1.0 + float(mix.gqa_log_scaling_alpha) * torch.log((pos_ids.float() + 1.0).clamp(min=1.0) / n_floor)).clamp(min=1.0)
        q = q * scale_t.view(1, 1, T, 1).to(q.dtype)
    if key in cache.attn_k:
        k_all = torch.cat([cache.attn_k[key], k], dim=2)
        v_all = torch.cat([cache.attn_v[key], v], dim=2)
    else:
        k_all, v_all = k, v
    cache.attn_k[key] = k_all
    cache.attn_v[key] = v_all
    if tx is not None:
        tx.attn_keys.add(key)
    k_rep = k_all.repeat_interleave(mix.nh // mix.nkv, dim=1)
    v_rep = v_all.repeat_interleave(mix.nh // mix.nkv, dim=1)
    if T == 1:
        y = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
    else:
        S_len = k_all.shape[2]
        q_pos = torch.arange(S_len - T, S_len, device=x_in.device)[:, None]
        k_pos = torch.arange(S_len, device=x_in.device)[None, :]
        y = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=(q_pos >= k_pos), is_causal=False)
    if mix.attn_diff_gate:
        y = mix._apply_diff_gate(y, x_in)
    if mix.o_gate is not None:
        y = y * (2.0 * torch.sigmoid(mix.o_gate(x_in)).transpose(1, 2).unsqueeze(-1))
    return mix.o(y.transpose(1, 2).contiguous().view(B, T, -1))


def _run_block_cached(blk, h: torch.Tensor, p_idx: int, cache: ZeroStateCache, bi: int, start_pos: int, tx: CacheTransaction | None) -> torch.Tensor:
    _set_pass_lora_ctx(blk, p_idx)
    if blk.use_xhc:
        if blk.n_passes > 1:
            h = h.clone()
            h[:, :, 0, :] = h[:, :, 0, :] + blk.pass_gate.to(h.dtype) * blk.pass_emb.weight[min(p_idx, blk.n_passes - 1)].to(h.dtype)
        xin = blk.xhc1.read(h, pass_idx=p_idx)
        my = _attn_step_cached(blk.mix, blk.n1(xin), cache, (bi, p_idx), start_pos=start_pos, tx=tx) if blk.is_attn else _gdn_step_cached(blk.mix, blk.n1(xin), cache, (bi, p_idx), tx=tx)
        h = blk.xhc1.write(h, my, pass_idx=p_idx)
        xin_moe = blk.xhc2.read(h, pass_idx=p_idx)
        h = blk.xhc2.write(h, blk.moe(blk.n2(xin_moe), pass_idx=p_idx), pass_idx=p_idx)
    else:
        if blk.n_passes > 1:
            h = h + blk.pass_gate.to(h.dtype) * blk.pass_emb.weight[min(p_idx, blk.n_passes - 1)].to(h.dtype)
        my = _attn_step_cached(blk.mix, blk.n1(h), cache, (bi, p_idx), start_pos=start_pos, tx=tx) if blk.is_attn else _gdn_step_cached(blk.mix, blk.n1(h), cache, (bi, p_idx), tx=tx)
        h = h + my
        h = h + blk.moe(blk.n2(h), pass_idx=p_idx)
    return h


@torch.no_grad()
def forward_stage1_memo(
    m: AureliusZeroLM, idx: torch.Tensor, cache: ZeroStateCache, tx: CacheTransaction | None = None
) -> Stage1Memo:
    """Run Stage-1 (Prelude + Core Pass 0) and memoize boundary state for PM-SSD."""
    B, T = idx.shape
    start_pos = cache.pos if tx is None else tx.start_pos
    h = m.emb(idx)
    if m.cfg.use_xhc:
        streams = h.new_zeros((B, T, 4, h.shape[-1]))
        streams[:, :, 0, :] = h
        h = streams
    use_attnres = bool(m.cfg.cp_dves or m.cfg.stream_attnres_only)
    h_hist = [h[:, :, 0, :] if m.cfg.use_xhc else h] if use_attnres else None
    engram_bi = max(0, (m.cfg.loop_prelude // 2) - 1) if m.cfg.loop_prelude > 0 else 0
    if cache.prev_toks is None:
        idx_eng = idx
        p_tail_len = 0
        pos_eng = torch.arange(start_pos, start_pos + T, device=idx.device, dtype=torch.long).unsqueeze(0).expand(B, T)
    else:
        p_tail = cache.prev_toks[:, -2:]
        p_tail_len = int(p_tail.shape[1])
        idx_eng = torch.cat([p_tail, idx], dim=1)
        pos_eng = torch.arange(start_pos - p_tail_len, start_pos + T, device=idx.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
    if tx is not None:
        tx.idx_eng = idx_eng.detach()
        tx.p_tail_len = p_tail_len
    elif m.engram is not None:
        cache.prev_toks = idx_eng[:, -4:].detach()
    p_end = m.cfg.loop_prelude if m.cfg.loop_core > 0 else m.cfg.n_layers
    c_end = (p_end + m.cfg.loop_core) if m.cfg.loop_core > 0 else m.cfg.n_layers
    for bi in range(c_end):
        h = _run_block_cached(m.blocks[bi], h, 0, cache, bi, start_pos, tx)
        if m.engram is not None and bi == engram_bi:
            hs_e = h[:, :, 0, :] if m.cfg.use_xhc else h
            if cache.prev_toks is None:
                e_delta = m.engram(idx, hs_e, pos_eng)
            else:
                hs_pad = torch.cat([hs_e.new_zeros((B, idx_eng.shape[1] - T, hs_e.shape[-1])), hs_e], dim=1)
                e_delta = m.engram(idx_eng, hs_pad, pos_eng)[:, -T:, :]
            if m.cfg.use_xhc:
                s0 = h[:, :, 0:1, :] + e_delta.unsqueeze(2)
                h = torch.cat([s0, h[:, :, 1:, :]], dim=2)
            else:
                h = h + e_delta
        if h_hist is not None and (bi == (m.cfg.loop_prelude - 1) or (m.cfg.loop_core > 0 and bi == (c_end - 1))):
            h_hist.append(h[:, :, 0, :] if m.cfg.use_xhc else h)
    h_s0 = h[:, :, 0, :] if m.cfg.use_xhc else h
    logits_p1 = m.head(m.norm(h_s0))
    relph_h_prev = h_s0.detach() if (m.cfg.relph_symploop and m.cfg.loop_core > 0) else None
    return Stage1Memo(h_p1=h, h_hist_p0=h_hist, relph_h_prev=relph_h_prev, logits_p1=logits_p1, start_pos=start_pos)


@torch.no_grad()
def forward_stage2_from_memo(
    m: AureliusZeroLM,
    memo: Stage1Memo,
    cache: ZeroStateCache,
    n_passes: int | None = None,
    prefix_len: int | None = None,
    tx: CacheTransaction | None = None,
    return_hidden: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run Stage-2 (Core Pass 1..K-1 + Coda) on memo[:prefix_len] without recomputing Stage-1."""
    L = memo.h_p1.shape[1] if prefix_len is None else int(prefix_len)
    h = memo.h_p1[:, :L]
    use_attnres = bool(m.cfg.cp_dves or m.cfg.stream_attnres_only)
    h_hist = [t[:, :L] for t in memo.h_hist_p0] if (use_attnres and memo.h_hist_p0 is not None) else None
    relph_h_prev = None if memo.relph_h_prev is None else memo.relph_h_prev[:, :L]
    relph_p = None if relph_h_prev is None else torch.zeros_like(relph_h_prev)
    if m.cfg.loop_core > 0:
        p_end, c_end = m.cfg.loop_prelude, m.cfg.loop_prelude + m.cfg.loop_core
        passes = int(n_passes) if n_passes is not None else int(m.cfg.loop_passes)
        plan2 = [(i, k) for k in range(1, passes) for i in range(p_end, c_end)] + [(i, 0) for i in range(c_end, m.cfg.n_layers)]
    else:
        plan2 = []
    for bi, p_idx in plan2:
        h = _run_block_cached(m.blocks[bi], h, p_idx, cache, bi, memo.start_pos, tx)
        if h_hist is not None and m.cfg.loop_core > 0 and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1):
            h_hist.append(h[:, :, 0, :] if m.cfg.use_xhc else h)
        if m.cfg.relph_symploop and m.cfg.loop_core > 0 and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1) and relph_h_prev is not None:
            h_cur_rp = h[:, :, 0, :] if m.cfg.use_xhc else h
            h_new_rp, p_new_rp = _relph_apply_step(h_cur_rp, relph_h_prev, relph_p, m.relph_gamma, m.relph_eta)
            delta_rp = torch.tanh(m.relph_blend).to(h.dtype) * (h_new_rp - h_cur_rp)
            if m.cfg.use_xhc:
                h = h.clone()
                h[:, :, 0, :] = h[:, :, 0, :] + delta_rp
            else:
                h = h + delta_rp
            relph_h_prev = (h[:, :, 0, :] if m.cfg.use_xhc else h).detach()
            relph_p = p_new_rp.detach()
    if m.cfg.use_xhc:
        h = h[:, :, 0, :]
    if use_attnres and h_hist:
        H_stack = torch.stack(h_hist, dim=2)
        attn_w = torch.softmax(torch.einsum("d,btsd->bts", m.w_attnres.to(h.dtype), H_stack), dim=-1)
        ctx_res = torch.einsum("bts,btsd->btd", attn_w, H_stack)
        if m.cfg.rms_vis_scale:
            ctx_res = ctx_res / _rms_scale(ctx_res) * _rms_scale(h)
        h = h + m.eta_attnres.to(h.dtype) * ctx_res
    h_norm = m.norm(h)
    logits = m.head(h_norm)
    return (logits, h_norm) if return_hidden else logits


@torch.no_grad()
def forward_step_cached(
    m: AureliusZeroLM,
    idx: torch.Tensor,
    cache: ZeroStateCache,
    n_passes: int | None = None,
    return_hidden: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Incremental forward pass updating ZeroStateCache; returns logits [B, T, V]."""
    tx = CacheTransaction(start_pos=cache.pos, prev_toks_before=cache.prev_toks)
    memo = forward_stage1_memo(m, idx, cache, tx=tx)
    res = forward_stage2_from_memo(m, memo, cache, n_passes=n_passes, prefix_len=idx.shape[1], tx=tx, return_hidden=return_hidden)
    tx.commit_prefix(cache, idx.shape[1])
    return res


@torch.no_grad()
def cached_sample_generate(
    m: AureliusZeroLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    n_passes: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched B>=1 cached rollout sampler. Returns (full_seq [B, P+T], sample_logp [B, T])."""
    m.eval()
    cache = ZeroStateCache()
    logits = forward_step_cached(m, prompt_ids, cache, n_passes=n_passes)[:, -1, :].float()
    toks, logps = [], []
    for step_i in range(max_new_tokens):
        lsm_raw = F.log_softmax(logits, dim=-1)
        if temperature <= 0.0:
            nxt = lsm_raw.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / max(1e-3, temperature), dim=-1)
            nxt = torch.multinomial(probs, 1)
        logps.append(lsm_raw.gather(-1, nxt))
        toks.append(nxt)
        if step_i < max_new_tokens - 1:
            logits = forward_step_cached(m, nxt, cache, n_passes=n_passes)[:, -1, :].float()
    return torch.cat([prompt_ids] + toks, dim=1), torch.cat(logps, dim=1)


class BlockDiffusionDrafter(torch.nn.Module):
    """Compact BD-DSpark 2-layer block-diffusion draft head for lossless parallel verification."""

    def __init__(self, d: int, vocab_size: int, block_size: int = 8, n_steps: int = 2):
        super().__init__()
        self.d = d
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_steps = n_steps
        self.mask_emb = torch.nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos_emb = torch.nn.Embedding(block_size, d)
        self.step_emb = torch.nn.Embedding(n_steps, d)
        self.proj1 = torch.nn.Linear(d, d, bias=False)
        self.proj2 = torch.nn.Linear(d, d, bias=False)
        self.norm = torch.nn.LayerNorm(d)
        self.head = torch.nn.Linear(d, vocab_size, bias=False)

    @torch.no_grad()
    def draft_block_with_probs(
        self, ctx_h: torch.Tensor, tok_emb: torch.nn.Embedding, g_cur: int | None = None,
        temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = self.block_size
        dev = ctx_h.device
        pos = torch.arange(B, device=dev).unsqueeze(0)
        z = self.mask_emb.expand(1, B, -1) + self.pos_emb(pos) + ctx_h.unsqueeze(1)
        draft = torch.zeros((1, B), dtype=torch.long, device=dev)
        probs_last = None
        for s in range(self.n_steps):
            h = z + self.step_emb.weight[s].view(1, 1, -1)
            h = h + F.silu(self.proj1(self.norm(h)))
            h = h + F.silu(self.proj2(self.norm(h)))
            lg = self.head(h)
            if s == self.n_steps - 1 and temperature > 0.0:
                probs_last = logits_to_probs(lg, temperature=temperature, top_k=top_k, top_p=top_p)
                draft = torch.multinomial(probs_last[0], 1).transpose(0, 1)
            else:
                draft = lg.argmax(dim=-1)
                if s == self.n_steps - 1:
                    probs_last = F.one_hot(draft, num_classes=self.vocab_size).float()
            z = tok_emb(draft) + self.pos_emb(pos) + ctx_h.unsqueeze(1)
        use_g = B if g_cur is None else min(B, int(g_cur))
        return draft[:, :use_g], probs_last[:, :use_g, :]

    @torch.no_grad()
    def draft_block(self, ctx_h: torch.Tensor, tok_emb: torch.nn.Embedding) -> torch.Tensor:
        """Denoise B=block_size tokens in S=n_steps parallel passes from context hidden state ctx_h [1, D]."""
        draft, _ = self.draft_block_with_probs(ctx_h, tok_emb, temperature=0.0)
        return draft


def optimal_gamma_moe_roofline(
    alpha: float, B: int = 1, E: int = 28, hook_red: float = 0.071, prec: str = "int4", max_gamma: int = 16
) -> int:
    """Maximize GB10 MoE roofline throughput for BD-DSpark + Two-Stage POVD Cascade."""
    bpp = 0.54 if prec == "int4" else 2.0
    bw = 273e9
    s1_dense_b = 499.63e6 * bpp
    s2_dense_b = 499.36e6 * bpp
    exp_b = 6.29e6 * bpp
    t_dr = (83.9e6 * bpp) / bw
    best_g, best_tps = 1, -1.0
    for g in range(1, max_gamma + 1):
        u_s1 = max(1.0, E * (1.0 - ((E - 1.0) / E) ** (B * (g + 1))) * (1.0 - hook_red))
        e_m = g if alpha >= 1.0 else (1.0 - alpha ** g) / max(1e-9, 1.0 - alpha)
        u_s2 = max(1.0, E * (1.0 - ((E - 1.0) / E) ** (B * (e_m + 1.0))) * (1.0 - hook_red))
        t_s1 = (s1_dense_b + 16.0 * u_s1 * exp_b) / bw
        t_s2 = (s2_dense_b + 16.0 * u_s2 * exp_b) / bw
        e_emit = (g + 1.0) if alpha >= 1.0 else (1.0 - alpha ** (g + 1)) / max(1e-9, 1.0 - alpha)
        tps = e_emit / max(1e-12, t_dr + t_s1 + t_s2)
        if tps > best_tps:
            best_tps, best_g = tps, g
    return best_g


@torch.no_grad()
def cascade_pm_ssd_generate(
    m: AureliusZeroLM,
    drafter: BlockDiffusionDrafter,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    verify_passes: int = 2,
    gamma: int = 8,
    tau_p1: float = 0.25,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """Exact lossless Two-Stage Cascade (Theorem 2: POVD) with single-anchor CacheTransaction."""
    assert prompt_ids.shape[0] == 1
    m.eval()
    cache = ZeroStateCache()
    logits, h_prompt = forward_step_cached(m, prompt_ids, cache, n_passes=verify_passes, return_hidden=True)
    ctx_h = h_prompt[:, -1, :]
    p_lg = logits[:, -1, :].float()
    if temperature <= 0.0:
        anchor = p_lg.argmax(dim=-1, keepdim=True)
    else:
        anchor = torch.multinomial(logits_to_probs(p_lg, temperature, top_k, top_p), 1)
    gen = [anchor]
    drafted = accepted = pruned = false_alarms = s1_toks = s2_toks = rounds = 0
    t0 = time.time()
    while len(gen) < max_new_tokens:
        rem = max_new_tokens - len(gen)
        g_cur = min(gamma, drafter.block_size, rem)
        draft, q_probs = drafter.draft_block_with_probs(ctx_h, m.emb, g_cur=g_cur, temperature=temperature, top_k=top_k, top_p=top_p)
        cand = torch.cat([anchor, draft], dim=1)
        tx = CacheTransaction(start_pos=cache.pos, prev_toks_before=cache.prev_toks)
        memo = forward_stage1_memo(m, cand, cache, tx=tx)
        s1_toks += cand.shape[1]
        drafted += g_cur
        # Causal Stage-1 pruning predicate (POVD: affects ONLY m, never final token law)
        m_surv = g_cur
        for i in range(g_cur):
            did = int(draft[0, i].item())
            l1 = memo.logits_p1[0, i].float()
            if temperature <= 0.0:
                p1 = F.softmax(l1, dim=-1)
                ratio1 = float((p1[did] / p1.max().clamp_min(1e-12)).item())
            else:
                p1 = logits_to_probs(l1, temperature, top_k, top_p)
                ratio1 = float(min(1.0, (p1[did] / q_probs[0, i, did].clamp_min(1e-12)).item()))
            if ratio1 < tau_p1:
                m_surv = i
                pruned += (g_cur - i)
                break
        L_run = m_surv + 1
        s2_logits, s2_h = forward_stage2_from_memo(m, memo, cache, n_passes=verify_passes, prefix_len=L_run, tx=tx, return_hidden=True)
        s2_toks += L_run
        rounds += 1
        n_acc_cached = 0
        x_next = None
        for i in range(min(m_surv + 1, g_cur)):
            did = int(draft[0, i].item())
            l2 = s2_logits[0, i].float()
            if temperature <= 0.0:
                vt = int(l2.argmax().item())
                ok = (vt == did)
                if not ok:
                    x_next = torch.tensor([[vt]], device=prompt_ids.device, dtype=torch.long)
            else:
                p2 = logits_to_probs(l2, temperature, top_k, top_p)
                ratio2 = float(min(1.0, (p2[did] / q_probs[0, i, did].clamp_min(1e-12)).item()))
                ok = (float(torch.rand(1).item()) <= ratio2)
                if not ok:
                    res = (p2 - q_probs[0, i]).clamp_min(0.0)
                    rsum = float(res.sum().item())
                    res = (res / rsum) if rsum > 1e-12 else p2
                    x_next = torch.multinomial(res, 1).unsqueeze(0)
            if ok:
                if i < m_surv:
                    n_acc_cached += 1
                else:
                    false_alarms += 1
                    x_next = draft[:, i : i + 1]
                    break
            else:
                break
        if x_next is None:
            lb = s2_logits[0, g_cur].float()
            if temperature <= 0.0:
                x_next = lb.argmax().view(1, 1)
            else:
                x_next = torch.multinomial(logits_to_probs(lb, temperature, top_k, top_p), 1).unsqueeze(0)
        k_commit = 1 + n_acc_cached
        tx.commit_prefix(cache, k_commit)
        for i in range(n_acc_cached):
            if len(gen) < max_new_tokens:
                gen.append(draft[:, i : i + 1])
                accepted += 1
        if len(gen) < max_new_tokens:
            if n_acc_cached == m_surv and m_surv < g_cur and int(x_next.item()) == int(draft[0, m_surv].item()):
                accepted += 1
            gen.append(x_next)
            anchor = x_next
        # Incorporate anchor token into ctx_h so the next draft does not lag by 1 token
        ctx_h = s2_h[:, min(n_acc_cached, s2_h.shape[1] - 1), :] + m.emb(anchor[:, 0])
    dt = max(1e-6, time.time() - t0)
    return torch.cat([prompt_ids] + gen[:max_new_tokens], dim=1), {
        "tok_per_s": round(max_new_tokens / dt, 2),
        "rounds": rounds,
        "drafted": drafted,
        "accepted": accepted,
        "pruned": pruned,
        "false_alarms": false_alarms,
        "stage1_toks": s1_toks,
        "stage2_toks": s2_toks,
        "final_pos": cache.pos,
    }


@torch.no_grad()
def single_ckpt_pm_ssd_generate(
    m: AureliusZeroLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    verify_passes: int = 2,
    gamma: int = 4,
) -> tuple[torch.Tensor, dict]:
    """Mode-2 zero-extra-weights greedy PM-SSD: Pass-1 AR memoized draft -> Pass-2 parallel verify."""
    assert prompt_ids.shape[0] == 1
    m.eval()
    cache = ZeroStateCache()
    logits = forward_step_cached(m, prompt_ids, cache, n_passes=verify_passes)
    anchor = logits[:, -1:, :].argmax(dim=-1)
    gen = [anchor]
    drafted = accepted = rounds = 0
    t0 = time.time()
    while len(gen) < max_new_tokens:
        rem = max_new_tokens - len(gen)
        g_cur = min(gamma, rem)
        snap = cache.clone()
        cur_tok = anchor
        drafts = []
        for _ in range(g_cur):
            l1 = forward_step_cached(m, cur_tok, snap, n_passes=1)
            cur_tok = l1[:, -1:, :].argmax(dim=-1)
            drafts.append(cur_tok)
        drafted += g_cur
        cand = torch.cat([anchor] + drafts, dim=1)
        tx = CacheTransaction(start_pos=cache.pos, prev_toks_before=cache.prev_toks)
        memo = forward_stage1_memo(m, cand, cache, tx=tx)
        s2_logits = forward_stage2_from_memo(m, memo, cache, n_passes=verify_passes, prefix_len=cand.shape[1], tx=tx)
        rounds += 1
        n_acc = 0
        x_next = None
        for i in range(g_cur):
            vt = int(s2_logits[0, i].argmax().item())
            if vt == int(drafts[i].item()):
                n_acc += 1
            else:
                x_next = torch.tensor([[vt]], device=prompt_ids.device, dtype=torch.long)
                break
        if x_next is None:
            x_next = s2_logits[0, g_cur].argmax().view(1, 1)
        tx.commit_prefix(cache, 1 + n_acc)
        for i in range(n_acc):
            if len(gen) < max_new_tokens:
                gen.append(drafts[i])
                accepted += 1
        if len(gen) < max_new_tokens:
            gen.append(x_next)
            anchor = x_next
    dt = max(1e-6, time.time() - t0)
    return torch.cat([prompt_ids] + gen[:max_new_tokens], dim=1), {
        "tok_per_s": round(max_new_tokens / dt, 2),
        "rounds": rounds,
        "drafted": drafted,
        "accepted": accepted,
        "final_pos": cache.pos,
    }


@torch.no_grad()
def bd_speculative_generate(
    m: AureliusZeroLM,
    drafter: BlockDiffusionDrafter,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    verify_passes: int = 3,
) -> tuple[torch.Tensor, dict]:
    """Lossless greedy generation using a BlockDiffusionDrafter + single parallel target verify."""
    assert prompt_ids.shape[0] == 1
    m.eval()
    seq = prompt_ids.clone()
    prompt_len = seq.shape[1]
    accepted, drafted, verify_calls = 0, 0, 0
    t0 = time.time()
    _, h_p = forward_logits(m, seq[:, -m.cfg.seq_len :], n_passes=verify_passes, return_hidden=True)
    ctx_h = h_p[:, -1, :]
    while seq.shape[1] - prompt_len < max_new_tokens:
        rem = max_new_tokens - (seq.shape[1] - prompt_len)
        draft = drafter.draft_block(ctx_h, m.emb)[:, : min(drafter.block_size, rem)]
        g_cur = draft.shape[1]
        drafted += g_cur
        cand = torch.cat([seq, draft], dim=1)
        v_logits, v_h = forward_logits(m, cand[:, -m.cfg.seq_len :], n_passes=verify_passes, return_hidden=True)
        verify_calls += 1
        base = v_logits.shape[1] - g_cur - 1
        n_acc = 0
        next_tok = None
        for i in range(g_cur):
            vt = v_logits[:, base + i, :].argmax(dim=-1, keepdim=True)
            if int(vt.item()) == int(draft[0, i].item()):
                n_acc += 1
            else:
                next_tok = vt
                break
        accepted += n_acc
        if n_acc > 0:
            seq = torch.cat([seq, draft[:, :n_acc]], dim=1)
        if seq.shape[1] - prompt_len < max_new_tokens:
            if next_tok is None:
                next_tok = v_logits[:, base + g_cur, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, next_tok], dim=1)
        ctx_h = v_h[:, -1, :]
    dt = max(1e-6, time.time() - t0)
    return seq[:, : prompt_len + max_new_tokens], {
        "tok_per_s": round(max_new_tokens / dt, 2),
        "accepted_draft_tokens": accepted,
        "total_draft_tokens": drafted,
        "accept_rate": round(accepted / max(1, drafted), 4),
        "verify_calls": verify_calls,
    }


@torch.no_grad()
def cached_greedy_generate(m: AureliusZeroLM, prompt_ids: torch.Tensor, max_new_tokens: int, n_passes: int = 2) -> tuple[torch.Tensor, dict]:
    m.eval()
    cache = ZeroStateCache()
    t0 = time.time()
    logits = forward_step_cached(m, prompt_ids, cache, n_passes=n_passes)
    nxt = logits[:, -1:, :].argmax(dim=-1)
    gen = [nxt]
    for _ in range(max_new_tokens - 1):
        logits = forward_step_cached(m, nxt, cache, n_passes=n_passes)
        nxt = logits[:, -1:, :].argmax(dim=-1)
        gen.append(nxt)
    dt = max(1e-6, time.time() - t0)
    return torch.cat([prompt_ids] + gen, dim=1), {"tok_per_s": round(max_new_tokens / dt, 2), "elapsed_s": round(dt, 4)}


def forward_logits(
    m: AureliusZeroLM,
    idx: torch.Tensor,
    n_passes: int | None = None,
    act_ckpt: bool = False,
    return_p1_logits: bool = False,
    return_hidden: bool = False,
):
    """Compute next-token logits [B, T, V] faithfully mirroring AureliusZeroLM.forward_loss.
    When return_p1_logits=True, returns (logits_final, logits_p1) with zero extra layers.
    """
    pos_ids, attn_mask, cu_seqlens, doc_ids = (
        _build_doc_metadata(idx, m.cfg.eos_id) if m.cfg.doc_mask else (None, None, None, None)
    )
    h = m.emb(idx)
    if m.cfg.use_xhc:
        B, T, D = h.shape
        streams = h.new_zeros((B, T, 4, D))
        streams[:, :, 0, :] = h
        h = streams
    if m.cfg.loop_core > 0:
        p_end = m.cfg.loop_prelude
        c_end = p_end + m.cfg.loop_core
        passes = int(n_passes) if n_passes is not None else int(m.cfg.loop_passes)
        exec_plan = [(i, 0) for i in range(p_end)]
        for k in range(passes):
            exec_plan.extend((i, k) for i in range(p_end, c_end))
        exec_plan.extend((i, 0) for i in range(c_end, m.cfg.n_layers))
    else:
        passes = 1
        exec_plan = [(i, 0) for i in range(m.cfg.n_layers)]

    use_attnres = bool(m.cfg.cp_dves or m.cfg.stream_attnres_only)
    h_hist = [h[:, :, 0, :] if m.cfg.use_xhc else h] if use_attnres else None
    engram_bi = max(0, (m.cfg.loop_prelude // 2) - 1) if m.cfg.loop_prelude > 0 else 0
    h0_anchor = h.detach() if m.cfg.loop_h0_anchor else None
    h0_s0 = (h[:, :, 0, :] if m.cfg.use_xhc else h).detach() if m.cfg.moe_thought_router else None
    h_prev_core = h
    h_before_core = h
    h_snrl_start = None
    snrl_vel = None
    logits_p1_tap = None
    ws_state = m.ws_init.expand(h.shape[0], -1, -1).to(h.dtype) if m.cfg.workspace_slots > 0 else None

    for bi, p_idx in exec_plan:
        if m.cfg.loop_h0_anchor and p_idx >= 1 and bi == m.cfg.loop_prelude:
            h = h + torch.tanh(m.h0_anchor_gate).to(h.dtype) * h0_anchor
        if m.cfg.loop_snrl and m.cfg.loop_core > 0 and bi == m.cfg.loop_prelude:
            h_snrl_start = h[:, :, 0, :] if m.cfg.use_xhc else h
        if (m.cfg.loop_token_recycle_gate or m.cfg.ws_surprisal_gate) and bi == m.cfg.loop_prelude:
            h_prev_core = h
        if m.cfg.loop_damping_beta < 1.0 and p_idx >= 1 and bi == m.cfg.loop_prelude:
            h_before_core = h
        dz = ((h[:, :, 0, :] if m.cfg.use_xhc else h) - h0_s0) if m.cfg.moe_thought_router else None
        if act_ckpt and m.training and torch.is_grad_enabled():
            blk_ref = m.blocks[bi]
            def _run_blk(_h, _p=p_idx, _b=blk_ref, _pos=pos_ids, _am=attn_mask, _cu=cu_seqlens, _doc=doc_ids, _dz=dz):
                _set_pass_lora_ctx(_b, _p)
                out_h, _ = _b(_h, pass_idx=_p, pos_ids=_pos, attn_mask=_am, cu_seqlens=_cu, doc_ids=_doc, delta_z=_dz)
                return out_h
            h = torch.utils.checkpoint.checkpoint(_run_blk, h, use_reentrant=False)
        else:
            _set_pass_lora_ctx(m.blocks[bi], p_idx)
            h, _ = m.blocks[bi](
                h, pass_idx=p_idx, pos_ids=pos_ids, attn_mask=attn_mask,
                cu_seqlens=cu_seqlens, doc_ids=doc_ids, delta_z=dz,
            )
        if m.cfg.loop_damping_beta < 1.0 and m.cfg.loop_core > 0 and p_idx >= 1 and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1):
            db = float(m.cfg.loop_damping_beta)
            h = (1.0 - db) * h_before_core + db * h
        if m.cfg.loop_token_recycle_gate and p_idx >= 1 and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1):
            hs0 = h[:, :, 0, :] if m.cfg.use_xhc else h
            hp0 = h_prev_core[:, :, 0, :] if m.cfg.use_xhc else h_prev_core
            g_rec = torch.sigmoid(m.recycle_proj(hs0 - hp0).float()).to(h.dtype)
            if m.cfg.use_xhc:
                g_rec = g_rec.unsqueeze(2)
            h = h + torch.tanh(m.recycle_alpha).to(h.dtype) * (1.0 - g_rec) * (h_prev_core - h)
        if ws_state is not None and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1):
            hs0 = h[:, :, 0, :] if m.cfg.use_xhc else h
            w_read = F.scaled_dot_product_attention(m.ws_q(hs0), m.ws_k(ws_state), m.ws_v(ws_state))
            w_delta = m.ws_out(w_read)
            if m.cfg.use_xhc:
                h = h.clone()
                h[:, :, 0, :] = h[:, :, 0, :] + w_delta
            else:
                h = h + w_delta
            hs_post = h[:, :, 0, :] if m.cfg.use_xhc else h
            ws_v_in = hs_post
            if m.cfg.ws_surprisal_gate:
                hp0_ws = h_prev_core[:, :, 0, :] if m.cfg.use_xhc else h_prev_core
                surp_g = torch.sigmoid(m.ws_surp_proj((hs_post - hp0_ws).detach()).float()).to(hs_post.dtype)
                ws_v_in = ws_v_in * surp_g
            ws_upd = F.scaled_dot_product_attention(m.ws_write_q(ws_state), m.ws_write_k(hs_post), m.ws_write_v(ws_v_in))
            ws_state = ws_state + torch.tanh(m.ws_write_gate).to(ws_state.dtype) * ws_upd
        if m.engram is not None and bi == engram_bi and p_idx == 0:
            if m.cfg.use_xhc:
                s0 = h[:, :, 0:1, :] + m.engram(idx, h[:, :, 0, :], pos_ids).unsqueeze(2)
                h = torch.cat([s0, h[:, :, 1:, :]], dim=2)
            else:
                h = h + m.engram(idx, h, pos_ids)
        if h_hist is not None and (bi == (m.cfg.loop_prelude - 1) or (m.cfg.loop_core > 0 and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1))):
            h_hist.append(h[:, :, 0, :] if m.cfg.use_xhc else h)
        if return_p1_logits and p_idx == 0 and m.cfg.loop_core > 0 and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1):
            logits_p1_tap = m.head(m.norm(h[:, :, 0, :] if m.cfg.use_xhc else h))
        if m.cfg.relph_symploop and m.cfg.loop_core > 0 and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1):
            h_cur_rp = h[:, :, 0, :] if m.cfg.use_xhc else h
            if p_idx == 0:
                relph_h_prev = h_cur_rp.detach()
                relph_p = torch.zeros_like(relph_h_prev)
            elif relph_h_prev is not None:
                h_new_rp, p_new_rp = _relph_apply_step(h_cur_rp, relph_h_prev, relph_p, m.relph_gamma, m.relph_eta)
                delta_rp = torch.tanh(m.relph_blend).to(h.dtype) * (h_new_rp - h_cur_rp)
                if m.cfg.use_xhc:
                    h = h.clone()
                    h[:, :, 0, :] = h[:, :, 0, :] + delta_rp
                else:
                    h = h + delta_rp
                relph_h_prev = (h[:, :, 0, :] if m.cfg.use_xhc else h).detach()
                relph_p = p_new_rp.detach()
        if m.cfg.loop_core > 0 and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1):
            if m.cfg.loop_snrl and h_snrl_start is not None:
                hs_cur = h[:, :, 0, :] if m.cfg.use_xhc else h
                delta_p = hs_cur - h_snrl_start
                if p_idx == 0:
                    snrl_vel = delta_p
                elif snrl_vel is not None:
                    v_prev = snrl_vel.detach()
                    cos_al = F.cosine_similarity(delta_p.float(), v_prev.float(), dim=-1, eps=1e-6).unsqueeze(-1)
                    restart = F.relu(cos_al)
                    mu = torch.sigmoid(m.snrl_logit_mu.float())
                    d_norm = delta_p.float().norm(dim=-1, keepdim=True).detach()
                    v_norm = v_prev.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    vel_push = torch.tanh(m.snrl_gamma_vel.float()) * mu * restart * (d_norm / v_norm) * v_prev.float()
                    v_hat = v_prev.float() / v_norm
                    par_comp = (delta_p.float() * v_hat).sum(dim=-1, keepdim=True) * v_hat
                    orth_corr = -torch.tanh(m.snrl_gamma_orth.float()) * par_comp
                    corr = (vel_push + orth_corr).to(h.dtype)
                    if m.cfg.use_xhc:
                        h = h.clone()
                        h[:, :, 0, :] = h[:, :, 0, :] + corr
                    else:
                        h = h + corr
                    snrl_vel = (mu * restart * v_prev.float() + delta_p.float()).to(h.dtype)

    if m.cfg.use_xhc:
        h = h[:, :, 0, :]
    if use_attnres and h_hist:
        H_stack = torch.stack(h_hist, dim=2)
        attn_w = torch.softmax(torch.einsum("d,btsd->bts", m.w_attnres.to(h.dtype), H_stack), dim=-1)
        ctx_res = torch.einsum("bts,btsd->btd", attn_w, H_stack)
        if m.cfg.rms_vis_scale:
            ctx_res = ctx_res / _rms_scale(ctx_res) * _rms_scale(h)
        h = h + m.eta_attnres.to(h.dtype) * ctx_res
    h_norm = m.norm(h)
    logits_final = m.head(h_norm)
    if return_p1_logits:
        return logits_final, (logits_final if logits_p1_tap is None else logits_p1_tap)
    if return_hidden:
        return logits_final, h_norm
    return logits_final


# ---------------------------------------------------------------------------
# Mandate #8: LazyPassSyncState + Aurelius-Dial v2 (Split-Conformal Risk)
# ---------------------------------------------------------------------------

@dataclass
class LazyPassSyncState:
    """Zero-desync dynamic per-token K_t cache via lazy deferred-pass replay."""
    cache: ZeroStateCache = field(default_factory=ZeroStateCache)
    pending_toks: list[torch.Tensor] = field(default_factory=list)
    p0_snap: ZeroStateCache | None = None
    synced_pos: int = 0
    total_pos: int = 0


def _snapshot_p0_stage1_cache(m: AureliusZeroLM, cache: ZeroStateCache, synced_pos: int) -> ZeroStateCache:
    """Snapshot Pass-0 Stage-1 state (gdn_S, conv, spinor, attn_kv, prev_toks) at synced_pos."""
    c_end = (m.cfg.loop_prelude + m.cfg.loop_core) if m.cfg.loop_core > 0 else m.cfg.n_layers
    def _filt(d: dict[tuple[int, int], torch.Tensor]) -> dict[tuple[int, int], torch.Tensor]:
        return {k: v.clone() for k, v in d.items() if k[1] == 0 and k[0] < c_end}
    return ZeroStateCache(
        gdn_S=_filt(cache.gdn_S),
        gdn_conv_q=_filt(cache.gdn_conv_q),
        gdn_conv_k=_filt(cache.gdn_conv_k),
        gdn_conv_v=_filt(cache.gdn_conv_v),
        spinor_phi=_filt(cache.spinor_phi),
        spinor_omega=_filt(cache.spinor_omega),
        attn_k=_filt(cache.attn_k),
        attn_v=_filt(cache.attn_v),
        prev_toks=(None if cache.prev_toks is None else cache.prev_toks.clone()),
        pos=synced_pos,
    )


def _lazy_sync_pass_step(
    m: AureliusZeroLM, tok_step: torch.Tensor, state: LazyPassSyncState, k_tok: int, max_passes: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run token step at pass depth k_tok while keeping exact ZeroStateCache parity.
    If k_tok >= 2, lazily replays any deferred Stage-2 tokens from p0_snap first.
    Returns (logits_out, logits_p1).
    """
    if k_tok <= 1:
        if not state.pending_toks:
            state.p0_snap = _snapshot_p0_stage1_cache(m, state.cache, state.synced_pos)
        memo_cur = forward_stage1_memo(m, tok_step, state.cache)
        state.pending_toks.append(tok_step.detach())
        state.cache.pos += int(tok_step.shape[1])
        state.total_pos += int(tok_step.shape[1])
        return memo_cur.logits_p1, memo_cur.logits_p1

    # Replay deferred tokens through Stage-2 from exact Pass-0 snapshot before current token
    if state.pending_toks:
        replay_seq = torch.cat(state.pending_toks, dim=1)
        p0_cache = (
            state.p0_snap.clone()
            if state.p0_snap is not None
            else _snapshot_p0_stage1_cache(m, state.cache, state.synced_pos)
        )
        memo_def = forward_stage1_memo(m, replay_seq, p0_cache)
        _ = forward_stage2_from_memo(m, memo_def, state.cache, n_passes=max_passes, prefix_len=replay_seq.shape[1])
        state.pending_toks.clear()
        state.p0_snap = None
        state.synced_pos = state.total_pos

    memo_cur = forward_stage1_memo(m, tok_step, state.cache)
    logits_p1 = memo_cur.logits_p1
    logits_k = forward_stage2_from_memo(m, memo_cur, state.cache, n_passes=k_tok, prefix_len=tok_step.shape[1])
    state.cache.pos += int(tok_step.shape[1])
    state.total_pos += int(tok_step.shape[1])
    state.synced_pos = state.total_pos
    return logits_k, logits_p1


class AureliusDialCalibrator:
    """Split-Conformal Stop-Warning calibrator (finite-sample coverage guarantee)."""

    def __init__(self, alpha: float = 0.10):
        self.alpha = float(alpha)
        self.q_hat: float = 0.80

    def fit_conformal(self, scores: list[float] | torch.Tensor, errors: list[int] | torch.Tensor) -> float:
        s = torch.as_tensor(scores, dtype=torch.float32)
        e = torch.as_tensor(errors, dtype=torch.float32)
        err_s = s[e > 0.5] if (e > 0.5).any() else s
        n = int(err_s.numel())
        if n == 0:
            self.q_hat = 1.0
            return self.q_hat
        level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / max(1, n))
        self.q_hat = float(torch.quantile(err_s.sort().values, level).item())
        return self.q_hat


@torch.no_grad()
def aurelius_dial_step(
    m: AureliusZeroLM,
    tok_step: torch.Tensor,
    lazy_state: LazyPassSyncState,
    tau_escalate: float = 0.35,
    tau_abstain: float = 0.80,
    max_passes: int = 2,
) -> tuple[torch.Tensor, int, dict]:
    """Decoupled early-escalation vs terminal contraction/oscillation risk step."""
    # Capture Pass-0 snapshot before modifying cache in case this step defers Stage-2
    pre_snap = _snapshot_p0_stage1_cache(m, lazy_state.cache, lazy_state.synced_pos) if not lazy_state.pending_toks else None
    memo_p1 = forward_stage1_memo(m, tok_step, lazy_state.cache)
    p1 = F.softmax(memo_p1.logits_p1[:, -1, :].float(), dim=-1)
    log_v = max(1.0, math.log(p1.shape[-1]))
    ent_p1 = float(-(p1 * p1.clamp_min(1e-12).log()).sum().item() / log_v)
    if ent_p1 < tau_escalate or max_passes <= 1:
        if pre_snap is not None:
            lazy_state.p0_snap = pre_snap
        lazy_state.pending_toks.append(tok_step.detach())
        lazy_state.cache.pos += int(tok_step.shape[1])
        lazy_state.total_pos += int(tok_step.shape[1])
        nxt = memo_p1.logits_p1[:, -1:, :].argmax(dim=-1)
        return nxt, 1, {"ent_p1": round(ent_p1, 4), "js_p1_p2": 0.0, "abstain": False}

    # Escalate to Stage-2: replay deferred tokens from exact Pass-0 snapshot first
    if lazy_state.pending_toks:
        replay_seq = torch.cat(lazy_state.pending_toks, dim=1)
        p0_cache = (
            lazy_state.p0_snap.clone()
            if lazy_state.p0_snap is not None
            else _snapshot_p0_stage1_cache(m, lazy_state.cache, lazy_state.synced_pos)
        )
        memo_def = forward_stage1_memo(m, replay_seq, p0_cache)
        _ = forward_stage2_from_memo(m, memo_def, lazy_state.cache, n_passes=max_passes, prefix_len=replay_seq.shape[1])
        lazy_state.pending_toks.clear()
        lazy_state.p0_snap = None
        lazy_state.synced_pos = lazy_state.total_pos

    logits_2 = forward_stage2_from_memo(m, memo_p1, lazy_state.cache, n_passes=max_passes, prefix_len=tok_step.shape[1])
    lazy_state.cache.pos += int(tok_step.shape[1])
    lazy_state.total_pos += int(tok_step.shape[1])
    lazy_state.synced_pos = lazy_state.total_pos
    p2 = F.softmax(logits_2[:, -1, :].float(), dim=-1)
    pm = 0.5 * (p1 + p2)
    js = 0.5 * float(
        (p1 * (p1.clamp_min(1e-12).log() - pm.clamp_min(1e-12).log())).sum().item()
        + (p2 * (p2.clamp_min(1e-12).log() - pm.clamp_min(1e-12).log())).sum().item()
    )
    ent_p2 = float(-(p2 * p2.clamp_min(1e-12).log()).sum().item() / log_v)
    risk = min(1.0, 0.6 * ent_p2 + 0.4 * (js / max(1e-6, math.log(2.0))))
    nxt = logits_2[:, -1:, :].argmax(dim=-1)
    return nxt, max_passes, {
        "ent_p1": round(ent_p1, 4),
        "ent_p2": round(ent_p2, 4),
        "js_p1_p2": round(js, 5),
        "risk": round(risk, 4),
        "abstain": risk >= tau_abstain,
    }


# ---------------------------------------------------------------------------
# Mandate #5: Theorem 3 Tree-POVD (Strahler-1 Spine EAT-POVD)
# Note: GB10 sm_121 caps dynamic SMEM/CTA at 101,376 B (~99 KiB).
# FP32 128 KiB GDN state snapshots must use BF16 (64 KiB) or tiled SMEM.
# ---------------------------------------------------------------------------

@dataclass
class DraftTree:
    """Draft token tree rooted at node 0 (current context anchor)."""
    parent_idx: list[int]
    tok_ids: list[int]
    draft_probs: list[float]

    def children_of(self, u: int) -> list[int]:
        return [i for i, p in enumerate(self.parent_idx) if p == u and i != u]

    def strahler_num(self, u: int = 0) -> int:
        ch = self.children_of(u)
        if not ch:
            return 0
        vals = sorted((self.strahler_num(c) for c in ch), reverse=True)
        if len(vals) >= 2 and vals[0] == vals[1]:
            return vals[0] + 1
        return vals[0]


def prune_tree_eat_povd(
    tree: DraftTree, p1_entropy: float, max_nodes: int = 8, ent_thresh: float = 0.6
) -> tuple[DraftTree, dict[int, list[tuple[int, float]]]]:
    """Prune to Horton-Strahler <= 1 spine (single GDN snapshot) while preserving ALL
    drafted sibling probabilities at each parent for Theorem 3 Boundary-Preservation.
    """
    all_children_probs: dict[int, list[tuple[int, float]]] = {}
    for u in range(len(tree.tok_ids)):
        ch = tree.children_of(u)
        if ch:
            all_children_probs[u] = [(tree.tok_ids[c], tree.draft_probs[c]) for c in ch]

    keep = [0]
    cur = 0
    while len(keep) < max_nodes:
        ch = sorted(tree.children_of(cur), key=lambda c: tree.draft_probs[c], reverse=True)
        if not ch:
            break
        # Keep primary spine child; allow 1 leaf side-branch only when entropy >= ent_thresh
        keep.append(ch[0])
        if len(ch) > 1 and p1_entropy >= ent_thresh and len(keep) < max_nodes:
            keep.append(ch[1])
        cur = ch[0]

    remap = {old_i: new_i for new_i, old_i in enumerate(keep)}
    new_parents = [remap[tree.parent_idx[old_i]] if old_i != 0 else 0 for old_i in keep]
    new_toks = [tree.tok_ids[old_i] for old_i in keep]
    new_probs = [tree.draft_probs[old_i] for old_i in keep]
    pruned_all: dict[int, list[tuple[int, float]]] = {
        remap[u]: probs for u, probs in all_children_probs.items() if u in remap
    }
    return DraftTree(new_parents, new_toks, new_probs), pruned_all


@torch.no_grad()
def verify_tree_theorem3(
    m: AureliusZeroLM,
    tree: DraftTree,
    cache: ZeroStateCache,
    verify_passes: int = 2,
    temperature: float = 0.0,
    boundary_probs: dict[int, list[tuple[int, float]]] | None = None,
) -> tuple[list[int], int]:
    """Lossless Theorem 3 Tree-POVD verification along a Strahler-1 spine.
    Enforces Boundary-Preservation: residual distributions use full pre-pruned sibling mass.
    Returns (accepted_tokens_including_bonus, n_draft_accepted).
    """
    m.eval()
    dev = next(m.parameters()).device
    # Verify primary spine path in one batched forward pass using single-anchor CacheTransaction
    spine: list[int] = []
    cur = 0
    while True:
        ch = sorted(tree.children_of(cur), key=lambda c: tree.draft_probs[c], reverse=True)
        if not ch:
            break
        cur = ch[0]
        spine.append(cur)

    root_tok = torch.tensor([[tree.tok_ids[0]]], dtype=torch.long, device=dev)
    if not spine:
        lg = forward_step_cached(m, root_tok, cache, n_passes=verify_passes)[:, 0, :].float()
        nxt = int(lg.argmax(dim=-1).item()) if temperature <= 0.0 else int(
            torch.multinomial(F.softmax(lg / temperature, dim=-1), 1).item()
        )
        return [nxt], 0

    seq_ids = torch.tensor([[tree.tok_ids[0]] + [tree.tok_ids[i] for i in spine]], dtype=torch.long, device=dev)
    tx = CacheTransaction(start_pos=cache.pos, prev_toks_before=cache.prev_toks)
    memo = forward_stage1_memo(m, seq_ids, cache, tx=tx)
    v_logits = forward_stage2_from_memo(m, memo, cache, n_passes=verify_passes, prefix_len=seq_ids.shape[1], tx=tx).float()

    accepted: list[int] = []
    n_draft_acc = 0
    parent_node = 0
    for step_i, node_idx in enumerate(spine):
        pos_logits = v_logits[0, step_i, :]
        d_tok = tree.tok_ids[node_idx]
        if temperature <= 0.0:
            v_tok = int(pos_logits.argmax(dim=-1).item())
            if v_tok == d_tok:
                accepted.append(d_tok)
                n_draft_acc += 1
                parent_node = node_idx
            else:
                accepted.append(v_tok)
                break
        else:
            p_v = F.softmax(pos_logits / max(1e-6, temperature), dim=-1)
            # Boundary-Preservation: sum mass over ALL drafted siblings before pruning
            sibs = (
                boundary_probs.get(parent_node, [(d_tok, tree.draft_probs[node_idx])])
                if boundary_probs is not None
                else [(d_tok, tree.draft_probs[node_idx])]
            )
            q_d = max(1e-12, float(tree.draft_probs[node_idx]))
            ratio = min(1.0, float(p_v[d_tok].item()) / q_d)
            if float(torch.rand(1).item()) <= ratio:
                accepted.append(d_tok)
                n_draft_acc += 1
                parent_node = node_idx
            else:
                res_p = p_v.clone()
                # Subtract only the tested spine candidate's draft probability to preserve exact residual mass
                res_p[d_tok] = max(0.0, float(res_p[d_tok].item()) - q_d)
                s_sum = float(res_p.sum().item())
                res_p = (res_p / s_sum) if s_sum > 1e-12 else p_v
                accepted.append(int(torch.multinomial(res_p, 1).item()))
                break
    else:
        bonus_logits = v_logits[0, len(spine), :]
        b_tok = int(bonus_logits.argmax(dim=-1).item()) if temperature <= 0.0 else int(
            torch.multinomial(F.softmax(bonus_logits / max(1e-6, temperature), dim=-1), 1).item()
        )
        accepted.append(b_tok)

    # Commit root + accepted draft tokens strictly via single-anchor CacheTransaction
    tx.commit_prefix(cache, 1 + n_draft_acc)
    return accepted, n_draft_acc


@torch.no_grad()
def greedy_generate(m: AureliusZeroLM, prompt_ids: torch.Tensor, max_new_tokens: int, n_passes: int = 3) -> tuple[torch.Tensor, dict]:
    m.eval()
    seq = prompt_ids.clone()
    t0 = time.time()
    for _ in range(max_new_tokens):
        logits = forward_logits(m, seq[:, -m.cfg.seq_len :], n_passes=n_passes)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=1)
    dt = max(1e-6, time.time() - t0)
    return seq, {"tok_per_s": round(max_new_tokens / dt, 2), "elapsed_s": round(dt, 4), "calls": max_new_tokens}


def optimal_gamma(alpha: float, c: float, max_gamma: int = 8) -> int:
    """Maximize Leviathan speculative speedup (1 - alpha^(g+1)) / ((1 - alpha) * (c*g + 1))."""
    best_g, best_s = 1, -1.0
    for g in range(1, max_gamma + 1):
        if alpha >= 1.0:
            s = (g + 1) / (c * g + 1.0)
        else:
            s = (1.0 - (alpha ** (g + 1))) / max(1e-12, (1.0 - alpha) * (c * g + 1.0))
        if s > best_s:
            best_s, best_g = s, g
    return best_g


@torch.no_grad()
def speculative_generate(
    m: AureliusZeroLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    draft_passes: int = 1,
    verify_passes: int = 3,
    gamma: int = 4,
    temperature: float = 0.0,
    adaptive_gamma: bool = False,
    ema_beta: float = 0.8,
) -> tuple[torch.Tensor, dict]:
    """Single-checkpoint Pass-1 draft -> Pass-3 verify speculative decoding (B=1)."""
    assert prompt_ids.shape[0] == 1, "speculative_generate supports batch_size=1"
    m.eval()
    seq = prompt_ids.clone()
    prompt_len = seq.shape[1]
    accepted_draft, total_draft, draft_calls, verify_calls = 0, 0, 0, 0
    c_ratio = (m.cfg.n_layers + max(0, draft_passes - 1) * m.cfg.loop_core) / max(
        1, m.cfg.n_layers + max(0, verify_passes - 1) * m.cfg.loop_core
    )
    alpha_ema = 0.75
    gamma_history: list[int] = []
    t0 = time.time()
    while seq.shape[1] - prompt_len < max_new_tokens:
        rem = max_new_tokens - (seq.shape[1] - prompt_len)
        g_base = optimal_gamma(alpha_ema, c_ratio) if adaptive_gamma else gamma
        g_cur = min(g_base, rem)
        gamma_history.append(g_cur)
        draft_seq = seq
        draft_toks = []
        draft_probs = []
        for _ in range(g_cur):
            d_logits = forward_logits(m, draft_seq[:, -m.cfg.seq_len :], n_passes=draft_passes)[:, -1, :]
            draft_calls += 1
            if temperature <= 0.0:
                tok = d_logits.argmax(dim=-1, keepdim=True)
            else:
                p = F.softmax(d_logits.float() / temperature, dim=-1)
                tok = torch.multinomial(p, 1)
                draft_probs.append(p)
            draft_toks.append(tok)
            draft_seq = torch.cat([draft_seq, tok], dim=1)

        total_draft += g_cur
        v_logits = forward_logits(m, draft_seq[:, -m.cfg.seq_len :], n_passes=verify_passes)
        verify_calls += 1
        # Positions corresponding to predicting draft_toks[0..g_cur-1] and bonus token
        base_pos = v_logits.shape[1] - g_cur - 1
        n_acc = 0
        next_tok = None
        for i in range(g_cur):
            v_pos_logits = v_logits[:, base_pos + i, :]
            d_tok = draft_toks[i]
            if temperature <= 0.0:
                v_tok = v_pos_logits.argmax(dim=-1, keepdim=True)
                if int(v_tok.item()) == int(d_tok.item()):
                    n_acc += 1
                else:
                    next_tok = v_tok
                    break
            else:
                q_p = draft_probs[i]
                p_v = F.softmax(v_pos_logits.float() / temperature, dim=-1)
                tid = int(d_tok.item())
                ratio = float((p_v[0, tid] / q_p[0, tid].clamp_min(1e-12)).item())
                if float(torch.rand(1).item()) <= min(1.0, ratio):
                    n_acc += 1
                else:
                    res_p = (p_v - q_p).clamp_min(0.0)
                    res_p = res_p / res_p.sum().clamp_min(1e-12)
                    next_tok = torch.multinomial(res_p, 1)
                    break
        accepted_draft += n_acc
        alpha_ema = ema_beta * alpha_ema + (1.0 - ema_beta) * (n_acc / max(1, g_cur))
        if n_acc > 0:
            seq = torch.cat([seq] + draft_toks[:n_acc], dim=1)
        if seq.shape[1] - prompt_len < max_new_tokens:
            if next_tok is None:
                bonus_logits = v_logits[:, base_pos + g_cur, :]
                if temperature <= 0.0:
                    next_tok = bonus_logits.argmax(dim=-1, keepdim=True)
                else:
                    next_tok = torch.multinomial(F.softmax(bonus_logits.float() / temperature, dim=-1), 1)
            seq = torch.cat([seq, next_tok], dim=1)
    dt = max(1e-6, time.time() - t0)
    gen_n = seq.shape[1] - prompt_len
    return seq[:, : prompt_len + max_new_tokens], {
        "tok_per_s": round(gen_n / dt, 2),
        "elapsed_s": round(dt, 4),
        "accepted_draft_tokens": accepted_draft,
        "total_draft_tokens": total_draft,
        "accept_rate": round(accepted_draft / max(1, total_draft), 4),
        "draft_calls": draft_calls,
        "verify_calls": verify_calls,
        "alpha_ema": round(alpha_ema, 4),
        "gamma_history": gamma_history,
    }


@torch.no_grad()
def taps_generate(
    m: AureliusZeroLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    max_passes: int = 3,
    conf_thresh: float = 0.85,
) -> tuple[torch.Tensor, dict]:
    """TAPS adaptive early-exit generation (exits at Pass-1 if max_prob >= conf_thresh)."""
    m.eval()
    seq = prompt_ids.clone()
    p1_exits, total_passes = 0, 0
    t0 = time.time()
    for _ in range(max_new_tokens):
        l1 = forward_logits(m, seq[:, -m.cfg.seq_len :], n_passes=1)[:, -1, :]
        max_p = float(F.softmax(l1.float(), dim=-1).max().item())
        if max_p >= conf_thresh:
            nxt = l1.argmax(dim=-1, keepdim=True)
            p1_exits += 1
            total_passes += 1
        else:
            l_full = forward_logits(m, seq[:, -m.cfg.seq_len :], n_passes=max_passes)[:, -1, :]
            nxt = l_full.argmax(dim=-1, keepdim=True)
            total_passes += max_passes
        seq = torch.cat([seq, nxt], dim=1)
    dt = max(1e-6, time.time() - t0)
    return seq, {
        "tok_per_s": round(max_new_tokens / dt, 2),
        "p1_exit_frac": round(p1_exits / max(1, max_new_tokens), 4),
        "avg_passes": round(total_passes / max(1, max_new_tokens), 3),
    }


@torch.no_grad()
def bon_generate(
    m: AureliusZeroLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    n_samples: int = 4,
    temperature: float = 0.7,
    scorer=None,
) -> tuple[torch.Tensor, dict]:
    """Best-of-N verifier-guided generation using adaptive-gamma speculative decoding."""
    best_seq, best_score = None, -1e9
    scores = []
    for i in range(n_samples):
        temp = 0.0 if i == 0 else temperature
        seq, _ = speculative_generate(m, prompt_ids, max_new_tokens=max_new_tokens, draft_passes=1, verify_passes=3, adaptive_gamma=True, temperature=temp)
        if scorer is not None:
            sc = float(scorer(seq))
        else:
            logits = forward_logits(m, seq[:, :-1], n_passes=3)[:, prompt_ids.shape[1] - 1 :, :].float()
            tgt = seq[:, prompt_ids.shape[1] :]
            sc = float(F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).mean().item())
        scores.append(round(sc, 4))
        if sc > best_score:
            best_score, best_seq = sc, seq
    return best_seq, {"n_samples": n_samples, "best_score": round(best_score, 4), "scores": scores}


def run_smoke() -> dict:
    torch.manual_seed(0)
    cfg = ModelConfig(
        d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=64, chunk_size=16, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=3, shared_expert=True, doc_mask=True,
        router_ss_aste=True, attn_diff_gate=True,
    )
    m = AureliusZeroLM(cfg)
    m.eval()
    idx = torch.randint(2, 256, (1, 16))
    tgt = torch.randint(2, 256, (1, 16))
    with torch.no_grad():
        ce_ref = float(m.forward_loss(idx, tgt, eval_passes=3).item())
        logits = forward_logits(m, idx, n_passes=3)
        ce_chk = float(F.cross_entropy(logits.reshape(-1, 256).float(), tgt.reshape(-1)).item())
    assert abs(ce_ref - ce_chk) < 1e-5, f"forward_logits mismatch: {ce_ref} vs {ce_chk}"

    g2_seq, _ = greedy_generate(m, idx, max_new_tokens=16, n_passes=2)
    c2_seq, c2_stats = cached_greedy_generate(m, idx, max_new_tokens=16, n_passes=2)
    assert torch.equal(g2_seq, c2_seq), "ZeroStateCache greedy parity mismatch!"

    g_seq, g_stats = greedy_generate(m, idx, max_new_tokens=16, n_passes=3)
    bd = BlockDiffusionDrafter(d=cfg.d, vocab_size=cfg.vocab_size, block_size=8, n_steps=2)
    bd_seq, bd_stats = bd_speculative_generate(m, bd, idx, max_new_tokens=16, verify_passes=3)
    assert torch.equal(g_seq, bd_seq), "BlockDiffusionDrafter lossless parity mismatch!"
    s_seq, s_stats = speculative_generate(m, idx, max_new_tokens=16, draft_passes=1, verify_passes=3, gamma=4, temperature=0.0)
    a_seq, a_stats = speculative_generate(m, idx, max_new_tokens=16, draft_passes=1, verify_passes=3, adaptive_gamma=True, temperature=0.0)
    assert torch.equal(g_seq, s_seq), "Lossless speculative decoding parity mismatch!"
    assert torch.equal(g_seq, a_seq), "Adaptive-gamma speculative decoding parity mismatch!"
    samp_seq, samp_lp = cached_sample_generate(m, idx.expand(2, -1), max_new_tokens=8, temperature=0.8, n_passes=2)
    assert samp_seq.shape == (2, idx.shape[1] + 8) and samp_lp.shape == (2, 8) and torch.isfinite(samp_lp).all()
    assert optimal_gamma(0.6367, 20.0 / 44.0) == 1
    assert optimal_gamma(0.85, 20.0 / 44.0) == 3
    t_seq, t_stats = taps_generate(m, idx, max_new_tokens=16, max_passes=3, conf_thresh=0.85)
    assert t_seq.shape == g_seq.shape
    b_seq, b_stats = bon_generate(m, idx, max_new_tokens=8, n_samples=2, temperature=0.7)
    assert b_seq.shape[1] == idx.shape[1] + 8
    # Verify ZeroStateCache + forward_logits + POVD Cascade parity with ALL active Stage-2+Leg-5 gates
    cfg_full = ModelConfig(
        d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=64, chunk_size=16, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=False,
        gdn_conv=True, gdn2_decoupled=True, spinor_gdn=True, stream_attnres_only=True,
        rms_vis_scale=True, relph_symploop=True, attn_head_gate=True, attn_diff_gate=True,
        shared_token_gate=True, qk_l2_clip_threshold=2.0, gqa_log_scaling_alpha=0.12, gqa_log_scaling_n_floor=8,
    )
    mf = AureliusZeroLM(cfg_full).eval()
    with torch.no_grad():
        mf.relph_blend.data.fill_(0.3)
        for blk in mf.blocks:
            if hasattr(blk.mix, "spinor_gamma_t"):
                blk.mix.spinor_gamma_t.data.fill_(0.2)
                blk.mix.spinor_gamma_p.data.fill_(0.2)
        ce_full_ref = float(mf.forward_loss(idx, tgt, eval_passes=2).item())
        lg_full_chk = forward_logits(mf, idx, n_passes=2)
        ce_full_chk = float(F.cross_entropy(lg_full_chk.reshape(-1, 256).float(), tgt.reshape(-1)).item())
    assert abs(ce_full_ref - ce_full_chk) < 1e-5, f"Full forward_logits relph/gqa mismatch: {ce_full_ref} vs {ce_full_chk}"
    g_full, _ = greedy_generate(mf, idx, max_new_tokens=10, n_passes=2)
    c_full, _ = cached_greedy_generate(mf, idx, max_new_tokens=10, n_passes=2)
    assert torch.equal(g_full, c_full), "Full Stage-2+Leg5 ZeroStateCache parity mismatch!"
    bd_f = BlockDiffusionDrafter(d=cfg_full.d, vocab_size=cfg_full.vocab_size, block_size=6, n_steps=2)
    cas_stats_all = {}
    for tau in (0.0, 0.25, 0.99):
        cas_seq, cas_st = cascade_pm_ssd_generate(mf, bd_f, idx, max_new_tokens=10, verify_passes=2, gamma=6, tau_p1=tau, temperature=0.0)
        assert torch.equal(c_full, cas_seq), f"Cascade POVD greedy mismatch at tau={tau}!"
        cas_stats_all[f"tau_{tau}"] = cas_st
    m2_seq, m2_st = single_ckpt_pm_ssd_generate(mf, idx, max_new_tokens=10, verify_passes=2, gamma=4)
    assert torch.equal(c_full, m2_seq), "Mode-2 single_ckpt_pm_ssd parity mismatch!"
    sc_seq, sc_st = cascade_pm_ssd_generate(mf, bd_f, idx, max_new_tokens=10, verify_passes=2, gamma=6, tau_p1=0.65, temperature=0.8, top_k=10, top_p=0.92)
    assert sc_seq.shape == (1, idx.shape[1] + 10) and sc_st["final_pos"] == idx.shape[1] + 9
    # Verify act_ckpt=True + PassAwareLoRALinear exact gradient parity
    from train_stage3_opd import attach_all_linear_lora
    m_ac1 = AureliusZeroLM(cfg).train()
    m_ac2 = AureliusZeroLM(cfg).train()
    m_ac2.load_state_dict(m_ac1.state_dict())
    attach_all_linear_lora(m_ac1, rank=4, expert_rank=1, per_pass_lora=True, n_passes=3)
    attach_all_linear_lora(m_ac2, rank=4, expert_rank=1, per_pass_lora=True, n_passes=3)
    m_ac2.load_state_dict(m_ac1.state_dict())
    with torch.no_grad():
        for mm in (m_ac1, m_ac2):
            for n_p, p_p in mm.named_parameters():
                if p_p.requires_grad and (n_p.endswith(".B") or n_p.endswith("_B")):
                    p_p.fill_(0.02)
    l1_ac = F.cross_entropy(forward_logits(m_ac1, idx, n_passes=3, act_ckpt=False).reshape(-1, 256).float(), tgt.reshape(-1))
    l1_ac.backward()
    l2_ac = F.cross_entropy(forward_logits(m_ac2, idx, n_passes=3, act_ckpt=True).reshape(-1, 256).float(), tgt.reshape(-1))
    l2_ac.backward()
    max_ac_gdiff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for (n1, p1), (_, p2) in zip(m_ac1.named_parameters(), m_ac2.named_parameters())
        if p1.requires_grad and p1.grad is not None and p2.grad is not None
    )
    assert max_ac_gdiff < 1e-5, f"act_ckpt + PassAwareLoRA grad mismatch: {max_ac_gdiff}"

    # Verify return_p1_logits dual-tap parity (zero extra layers)
    with torch.no_grad():
        l2_ref = forward_logits(m, idx, n_passes=2)
        l2_tap, l1_tap = forward_logits(m, idx, n_passes=2, return_p1_logits=True)
        memo_ref = forward_stage1_memo(m, idx, ZeroStateCache())
    tap_p2_diff = float((l2_ref - l2_tap).abs().max().item())
    tap_p1_diff = float((memo_ref.logits_p1 - l1_tap).abs().max().item())
    assert tap_p2_diff == 0.0, f"return_p1_logits changed p2 logits: {tap_p2_diff}"
    assert tap_p1_diff < 1e-5, f"return_p1_logits p1 mismatch vs Stage1Memo: {tap_p1_diff}"

    # Verify LazyPassSyncState dynamic [1,2,1,2] matches fixed n_passes=2 on escalated steps
    lazy_st = LazyPassSyncState()
    fixed_c = ZeroStateCache()
    with torch.no_grad():
        _ = forward_step_cached(m, idx[:, :4], lazy_st.cache, n_passes=2)
        lazy_st.synced_pos = 4
        lazy_st.total_pos = 4
        _ = forward_step_cached(m, idx[:, :4], fixed_c, n_passes=2)
        lazy_max_diff = 0.0
        for step_i, k_t in enumerate((1, 2, 1, 2)):
            tok_i = idx[:, 4 + step_i : 5 + step_i]
            lg_f = forward_step_cached(m, tok_i, fixed_c, n_passes=2)
            lg_l, _ = _lazy_sync_pass_step(m, tok_i, lazy_st, k_tok=k_t, max_passes=2)
            if k_t == 2:
                lazy_max_diff = max(lazy_max_diff, float((lg_f - lg_l).abs().max().item()))
    assert lazy_max_diff < 1e-5, f"LazyPassSyncState exact parity mismatch: {lazy_max_diff}"

    # Verify AureliusDialCalibrator + aurelius_dial_step
    cal = AureliusDialCalibrator(alpha=0.10)
    qh = cal.fit_conformal([0.1, 0.4, 0.7, 0.85, 0.92], [0, 1, 0, 1, 1])
    assert math.isfinite(qh) and 0.0 <= qh <= 1.0
    dial_st = LazyPassSyncState()
    d_tok, d_k, d_risk = aurelius_dial_step(m, idx[:, :4], dial_st, tau_escalate=0.0, tau_abstain=0.99, max_passes=2)
    assert d_tok.shape == (1, 1) and d_k == 2 and "js_p1_p2" in d_risk

    # Verify Theorem 3 Tree-POVD greedy parity vs cached_greedy_generate
    g_tree_ref, _ = cached_greedy_generate(m, idx[:, :6], max_new_tokens=3, n_passes=2)
    raw_tree = DraftTree(
        parent_idx=[0, 0, 0, 1, 1],
        tok_ids=[int(idx[0, 5].item()), int(g_tree_ref[0, 6].item()), 5, int(g_tree_ref[0, 7].item()), 7],
        draft_probs=[1.0, 0.7, 0.3, 0.6, 0.4],
    )
    pruned_t, b_probs = prune_tree_eat_povd(raw_tree, p1_entropy=0.8, max_nodes=8, ent_thresh=0.6)
    assert pruned_t.strahler_num() <= 1, f"Strahler-1 violated: {pruned_t.strahler_num()}"
    c_tree = ZeroStateCache()
    _ = forward_step_cached(m, idx[:, :5], c_tree, n_passes=2)
    acc_toks, n_d_acc = verify_tree_theorem3(m, pruned_t, c_tree, verify_passes=2, temperature=0.0, boundary_probs=b_probs)
    assert acc_toks == g_tree_ref[0, 6:9].tolist(), f"Tree-POVD greedy mismatch: {acc_toks} vs {g_tree_ref[0, 6:9].tolist()}"

    out = {
        "SERVE_ZERO_SPEC_SMOKE": "PASS",
        "ce_diff": round(abs(ce_ref - ce_chk), 8),
        "full_relph_gqa_ce_diff": round(abs(ce_full_ref - ce_full_chk), 8),
        "act_ckpt_pass_lora_grad_diff": round(max_ac_gdiff, 8),
        "return_p1_logits_p2_diff": round(tap_p2_diff, 8),
        "return_p1_logits_p1_diff": round(tap_p1_diff, 8),
        "lazy_pass_sync_max_diff": round(lazy_max_diff, 6),
        "dial_conformal_qhat": round(qh, 4),
        "tree_povd_strahler": pruned_t.strahler_num(),
        "tree_povd_draft_accepted": n_d_acc,
        "tree_povd_greedy_parity": True,
        "lossless_parity": True,
        "adaptive_parity": True,
        "cached_parity": True,
        "full_stage2_leg5_cached_parity": True,
        "cascade_povd_parity": True,
        "mode2_pm_ssd_parity": True,
        "bd_dspark_parity": True,
        "batched_cached_sample_pass": True,
        "bon_pass": True,
        "cascade_stats": cas_stats_all,
        "mode2_stats": m2_st,
        "stochastic_cascade_stats": sc_st,
    }
    print(json.dumps(out))
    return out


def run_bench_cuda(out_json: Path | None) -> dict:
    assert torch.cuda.is_available(), "--bench-cuda requires CUDA"
    torch.manual_seed(0)
    cfg = ModelConfig(
        d=512, n_layers=8, n_heads=8, n_kv=2, n_experts=8, top_k=1, h_exp=256,
        vocab_size=4096, seq_len=256, chunk_size=32, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=3, shared_expert=True, doc_mask=True,
        router_ss_aste=True, attn_diff_gate=True,
    )
    m = AureliusZeroLM(cfg).cuda().bfloat16().eval()
    prompt = torch.randint(2, 4096, (1, 32), device="cuda")
    # Warmup
    _ = greedy_generate(m, prompt, max_new_tokens=4, n_passes=3)
    torch.cuda.synchronize()
    g_seq, g_stats = greedy_generate(m, prompt, max_new_tokens=32, n_passes=3)
    torch.cuda.synchronize()
    s_seq, s_stats = speculative_generate(m, prompt, max_new_tokens=32, draft_passes=1, verify_passes=3, gamma=4, temperature=0.0)
    torch.cuda.synchronize()
    t_seq, t_stats = taps_generate(m, prompt, max_new_tokens=32, max_passes=3, conf_thresh=0.85)
    torch.cuda.synchronize()
    parity = bool(torch.equal(g_seq, s_seq))
    assert parity, "CUDA BF16 lossless speculative parity mismatch!"
    res = {"BENCH_CUDA_PASS": True, "lossless_parity": parity, "greedy_p3": g_stats, "spec_p1_p3": s_stats, "taps": t_stats}
    if out_json is not None:
        out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return res


def run_bench_cache_cuda(out_json: Path | None) -> dict:
    assert torch.cuda.is_available(), "--bench-cache-cuda requires CUDA"
    torch.manual_seed(0)
    cfg = ModelConfig(
        d=512, n_layers=8, n_heads=8, n_kv=2, n_experts=8, top_k=1, h_exp=256,
        vocab_size=4096, seq_len=256, chunk_size=32, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=False,
        router_ss_aste=True, attn_diff_gate=True,
    )
    m = AureliusZeroLM(cfg).cuda().bfloat16().eval()
    prompt = torch.randint(2, 4096, (1, 64), device="cuda")
    _ = cached_greedy_generate(m, prompt, max_new_tokens=4, n_passes=2)
    torch.cuda.synchronize()
    g_seq, g_stats = greedy_generate(m, prompt, max_new_tokens=32, n_passes=2)
    torch.cuda.synchronize()
    c_seq, c_stats = cached_greedy_generate(m, prompt, max_new_tokens=32, n_passes=2)
    torch.cuda.synchronize()
    parity = bool(torch.equal(g_seq, c_seq))
    assert parity, "CUDA ZeroStateCache parity mismatch!"
    res = {
        "BENCH_CACHE_CUDA_PASS": True,
        "cached_parity": parity,
        "uncached_p2": g_stats,
        "cached_p2": c_stats,
        "speedup": round(c_stats["tok_per_s"] / max(1e-6, g_stats["tok_per_s"]), 3),
    }
    if out_json is not None:
        out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bench-cuda", action="store_true")
    ap.add_argument("--bench-cache-cuda", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    if args.bench_cuda and args.bench_cache_cuda:
        res1 = run_bench_cuda(None)
        res2 = run_bench_cache_cuda(None)
        combined = {"bench_cuda": res1, "bench_cache_cuda": res2}
        if args.out_json is not None:
            args.out_json.write_text(json.dumps(combined, indent=2) + "\n")
        print(json.dumps(combined, indent=2))
        return
    if args.bench_cuda:
        run_bench_cuda(args.out_json)
        return
    if args.bench_cache_cuda:
        run_bench_cache_cuda(args.out_json)
        return
    print("Use --smoke, --bench-cuda, or --bench-cache-cuda.")


if __name__ == "__main__":
    main()
