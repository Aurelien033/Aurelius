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


def _set_pass_lora_ctx(blk, p_idx: int) -> None:
    """Propagate current loop pass index to any Zamba-style PassAwareLoRALinear modules."""
    for mod in blk.modules():
        if hasattr(mod, "cur_pass"):
            mod.cur_pass = p_idx


def _causal_conv_cached(conv, x_btd: torch.Tensor, buf_dict: dict, key: tuple[int, int]) -> torch.Tensor:
    k_sz = conv.kernel_size[0]
    pad_len = k_sz - 1
    prev = buf_dict.get(key)
    if prev is None:
        prev = x_btd.new_zeros((x_btd.shape[0], pad_len, x_btd.shape[2]))
    x_cat = torch.cat([prev, x_btd], dim=1)
    y = conv(x_cat.transpose(1, 2)).transpose(1, 2)
    buf_dict[key] = x_cat[:, -pad_len:, :].detach()
    return y


def _gdn_step_cached(mix, x_in: torch.Tensor, cache: ZeroStateCache, key: tuple[int, int]) -> torch.Tensor:
    B, T, D = x_in.shape
    q_lin, k_lin, v_lin = mix.q_proj(x_in), mix.k_proj(x_in), mix.v_proj(x_in)
    if mix.gdn_conv:
        q_lin = _causal_conv_cached(mix.conv_q, q_lin, cache.gdn_conv_q, key)
        k_lin = _causal_conv_cached(mix.conv_k, k_lin, cache.gdn_conv_k, key)
        v_lin = _causal_conv_cached(mix.conv_v, v_lin, cache.gdn_conv_v, key)
    q = F.normalize(q_lin.view(B, T, mix.nh, mix.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
    k = F.normalize(k_lin.view(B, T, mix.nh, mix.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
    v = v_lin.view(B, T, mix.nh, mix.hd).transpose(1, 2).float()
    z = mix.z_proj(x_in).view(B, T, mix.nh, mix.hd).transpose(1, 2)
    spinor_phi_t = None
    if getattr(mix, "spinor_gdn", False):
        feat = F.silu(mix.spinor_down(x_in))
        theta = (math.pi * torch.tanh(mix.spinor_gamma_t).float() * torch.tanh(mix.spinor_theta_up(feat).float())).view(B, T, mix.nh, mix.hd // 2).double()
        psi = (math.pi * torch.tanh(mix.spinor_gamma_p).float() * torch.tanh(mix.spinor_psi_up(feat).float())).view(B, T, mix.nh, mix.hd // 2).double()
        two_pi = 2.0 * math.pi
        phi0 = cache.spinor_phi.get(key)
        omg0 = cache.spinor_omega.get(key)
        if phi0 is None:
            phi0 = torch.zeros((B, 1, mix.nh, mix.hd // 2), device=x_in.device, dtype=torch.float64)
            omg0 = torch.zeros((B, 1, mix.nh, mix.hd // 2), device=x_in.device, dtype=torch.float64)
        phi_raw = phi0 + torch.cumsum(theta, dim=1)
        omg_raw = omg0 + torch.cumsum(psi, dim=1)
        phi = torch.remainder(phi_raw, two_pi).float()
        omg = torch.remainder(omg_raw, two_pi).float()
        omg_prev = torch.cat([torch.remainder(omg0, two_pi).float(), omg[:, :-1]], dim=1)
        cache.spinor_phi[key] = torch.remainder(phi_raw[:, -1:], two_pi).detach()
        cache.spinor_omega[key] = torch.remainder(omg_raw[:, -1:], two_pi).detach()
        k = mix._rot2d_spinor(-omg_prev.transpose(1, 2), k)
        v = mix._rot2d_spinor(-phi.transpose(1, 2), v)
        q = mix._rot2d_spinor(-omg.transpose(1, 2), q)
        spinor_phi_t = phi.transpose(1, 2)
    g = -F.softplus(mix.a_proj(x_in).float()).transpose(1, 2)
    beta = torch.sigmoid(mix.b_proj(x_in).float()).transpose(1, 2)
    if mix.gdn2_decoupled:
        k = k * (2.0 * torch.sigmoid(mix.gdn2_erase(x_in).float())).view(B, T, mix.nh, mix.hd).transpose(1, 2)
        k_n2 = k.pow(2).sum(dim=-1, keepdim=True)
        k = k * (1.95 / (beta.unsqueeze(-1) * k_n2).clamp_min(1e-6)).clamp(max=1.0).sqrt()
        v = v * (2.0 * torch.sigmoid(mix.gdn2_write(x_in).float())).view(B, T, mix.nh, mix.hd).transpose(1, 2)
    S = cache.gdn_S.get(key)
    if S is None:
        S = q.new_zeros((B, mix.nh, mix.hd, mix.hd), dtype=torch.float32)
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


def _attn_step_cached(mix, x_in: torch.Tensor, cache: ZeroStateCache, key: tuple[int, int]) -> torch.Tensor:
    B, T, _ = x_in.shape
    q = mix.qn(mix.q(x_in).view(B, T, mix.nh, mix.hd)).transpose(1, 2)
    k = mix.kn(mix.k(x_in).view(B, T, mix.nkv, mix.hd)).transpose(1, 2)
    v = mix.v(x_in).view(B, T, mix.nkv, mix.hd).transpose(1, 2)
    pos_ids = torch.arange(cache.pos, cache.pos + T, device=x_in.device, dtype=torch.long)
    cos = mix._rope_cos[0, 0, pos_ids].unsqueeze(0).unsqueeze(1).to(q.dtype)
    sin = mix._rope_sin[0, 0, pos_ids].unsqueeze(0).unsqueeze(1).to(q.dtype)
    q = apply_rotary_emb(q, cos, sin)
    k = apply_rotary_emb(k, cos, sin)
    if key in cache.attn_k:
        k_all = torch.cat([cache.attn_k[key], k], dim=2)
        v_all = torch.cat([cache.attn_v[key], v], dim=2)
    else:
        k_all, v_all = k, v
    cache.attn_k[key] = k_all
    cache.attn_v[key] = v_all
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


@torch.no_grad()
def forward_step_cached(m: AureliusZeroLM, idx: torch.Tensor, cache: ZeroStateCache, n_passes: int | None = None) -> torch.Tensor:
    """Incremental forward pass updating ZeroStateCache; returns logits [B, T, V]."""
    B, T = idx.shape
    h = m.emb(idx)
    if m.cfg.use_xhc:
        streams = h.new_zeros((B, T, 4, h.shape[-1]))
        streams[:, :, 0, :] = h
        h = streams
    if m.cfg.loop_core > 0:
        p_end, c_end = m.cfg.loop_prelude, m.cfg.loop_prelude + m.cfg.loop_core
        passes = int(n_passes) if n_passes is not None else int(m.cfg.loop_passes)
        exec_plan = [(i, 0) for i in range(p_end)] + [(i, k) for k in range(passes) for i in range(p_end, c_end)] + [(i, 0) for i in range(c_end, m.cfg.n_layers)]
    else:
        exec_plan = [(i, 0) for i in range(m.cfg.n_layers)]
    use_attnres = bool(m.cfg.cp_dves or m.cfg.stream_attnres_only)
    h_hist = [h[:, :, 0, :] if m.cfg.use_xhc else h] if use_attnres else None
    engram_bi = max(0, (m.cfg.loop_prelude // 2) - 1) if m.cfg.loop_prelude > 0 else 0
    if cache.prev_toks is None:
        idx_eng = idx
        pos_eng = torch.arange(cache.pos, cache.pos + T, device=idx.device, dtype=torch.long).unsqueeze(0).expand(B, T)
    else:
        p_tail = cache.prev_toks[:, -2:]
        idx_eng = torch.cat([p_tail, idx], dim=1)
        pos_eng = torch.arange(cache.pos - p_tail.shape[1], cache.pos + T, device=idx.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
    relph_h_prev = None
    relph_p = None
    for bi, p_idx in exec_plan:
        blk = m.blocks[bi]
        _set_pass_lora_ctx(blk, p_idx)
        if blk.use_xhc:
            if blk.n_passes > 1:
                h = h.clone()
                h[:, :, 0, :] = h[:, :, 0, :] + blk.pass_gate.to(h.dtype) * blk.pass_emb.weight[min(p_idx, blk.n_passes - 1)].to(h.dtype)
            xin = blk.xhc1.read(h, pass_idx=p_idx)
            my = _attn_step_cached(blk.mix, blk.n1(xin), cache, (bi, p_idx)) if blk.is_attn else _gdn_step_cached(blk.mix, blk.n1(xin), cache, (bi, p_idx))
            h = blk.xhc1.write(h, my, pass_idx=p_idx)
            xin_moe = blk.xhc2.read(h, pass_idx=p_idx)
            h = blk.xhc2.write(h, blk.moe(blk.n2(xin_moe), pass_idx=p_idx), pass_idx=p_idx)
        else:
            if blk.n_passes > 1:
                h = h + blk.pass_gate.to(h.dtype) * blk.pass_emb.weight[min(p_idx, blk.n_passes - 1)].to(h.dtype)
            my = _attn_step_cached(blk.mix, blk.n1(h), cache, (bi, p_idx)) if blk.is_attn else _gdn_step_cached(blk.mix, blk.n1(h), cache, (bi, p_idx))
            h = h + my
            h = h + blk.moe(blk.n2(h), pass_idx=p_idx)
        if m.engram is not None and bi == engram_bi and p_idx == 0:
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
        if h_hist is not None and (bi == (m.cfg.loop_prelude - 1) or (m.cfg.loop_core > 0 and bi == (m.cfg.loop_prelude + m.cfg.loop_core - 1))):
            h_hist.append(h[:, :, 0, :] if m.cfg.use_xhc else h)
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
    cache.prev_toks = idx_eng[:, -2:].detach()
    cache.pos += T
    if m.cfg.use_xhc:
        h = h[:, :, 0, :]
    if use_attnres and h_hist:
        H_stack = torch.stack(h_hist, dim=2)
        attn_w = torch.softmax(torch.einsum("d,btsd->bts", m.w_attnres.to(h.dtype), H_stack), dim=-1)
        ctx_res = torch.einsum("bts,btsd->btd", attn_w, H_stack)
        if m.cfg.rms_vis_scale:
            ctx_res = ctx_res / _rms_scale(ctx_res) * _rms_scale(h)
        h = h + m.eta_attnres.to(h.dtype) * ctx_res
    return m.head(m.norm(h))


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
    def draft_block(self, ctx_h: torch.Tensor, tok_emb: torch.nn.Embedding) -> torch.Tensor:
        """Denoise B=block_size tokens in S=n_steps parallel passes from context hidden state ctx_h [1, D]."""
        B = self.block_size
        dev = ctx_h.device
        pos = torch.arange(B, device=dev).unsqueeze(0)
        z = self.mask_emb.expand(1, B, -1) + self.pos_emb(pos) + ctx_h.unsqueeze(1)
        draft = torch.zeros((1, B), dtype=torch.long, device=dev)
        for s in range(self.n_steps):
            h = z + self.step_emb.weight[s].view(1, 1, -1)
            h = h + F.silu(self.proj1(self.norm(h)))
            h = h + F.silu(self.proj2(self.norm(h)))
            draft = self.head(h).argmax(dim=-1)
            z = tok_emb(draft) + self.pos_emb(pos) + ctx_h.unsqueeze(1)
        return draft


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
    while seq.shape[1] - prompt_len < max_new_tokens:
        rem = max_new_tokens - (seq.shape[1] - prompt_len)
        ctx_h = m.emb(seq[:, -1])  # lightweight context seed
        draft = drafter.draft_block(ctx_h, m.emb)[:, : min(drafter.block_size, rem)]
        g_cur = draft.shape[1]
        drafted += g_cur
        cand = torch.cat([seq, draft], dim=1)
        v_logits = forward_logits(m, cand[:, -m.cfg.seq_len :], n_passes=verify_passes)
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
) -> torch.Tensor:
    """Compute next-token logits [B, T, V] faithfully mirroring AureliusZeroLM.forward_loss."""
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
        _set_pass_lora_ctx(m.blocks[bi], p_idx)
        if act_ckpt and m.training and torch.is_grad_enabled():
            blk_ref = m.blocks[bi]
            def _run_blk(_h, _p=p_idx, _b=blk_ref, _pos=pos_ids, _am=attn_mask, _cu=cu_seqlens, _doc=doc_ids, _dz=dz):
                out_h, _ = _b(_h, pass_idx=_p, pos_ids=_pos, attn_mask=_am, cu_seqlens=_cu, doc_ids=_doc, delta_z=_dz)
                return out_h
            h = torch.utils.checkpoint.checkpoint(_run_blk, h, use_reentrant=False)
        else:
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
    return m.head(m.norm(h))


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
    # Verify ZeroStateCache parity with gdn_conv + gdn2_decoupled + spinor_gdn + stream_attnres_only + relph_symploop
    cfg_full = ModelConfig(
        d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=64, chunk_size=16, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=False,
        gdn_conv=True, gdn2_decoupled=True, spinor_gdn=True, stream_attnres_only=True,
        rms_vis_scale=True, relph_symploop=True, attn_head_gate=True, attn_diff_gate=True,
        shared_token_gate=True,
    )
    mf = AureliusZeroLM(cfg_full).eval()
    g_full, _ = greedy_generate(mf, idx, max_new_tokens=8, n_passes=2)
    c_full, _ = cached_greedy_generate(mf, idx, max_new_tokens=8, n_passes=2)
    assert torch.equal(g_full, c_full), "Full Stage-2+Leg5 ZeroStateCache parity mismatch!"
    out = {
        "SERVE_ZERO_SPEC_SMOKE": "PASS",
        "ce_diff": round(abs(ce_ref - ce_chk), 8),
        "lossless_parity": True,
        "adaptive_parity": True,
        "cached_parity": True,
        "full_stage2_leg5_cached_parity": True,
        "bd_dspark_parity": True,
        "batched_cached_sample_pass": True,
        "bon_pass": True,
        "cached_stats": c2_stats,
        "bd_stats": bd_stats,
        "spec_stats": s_stats,
        "adaptive_stats": a_stats,
        "taps_stats": t_stats,
        "bon_stats": b_stats,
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
