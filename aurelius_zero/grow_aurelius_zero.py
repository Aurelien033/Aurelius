#!/usr/bin/env python3
"""Composable zero-shock progressive growth for Aurelius Zero checkpoints."""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_4b_a1b as tz


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_params(cfg: tz.ModelConfig) -> dict[str, int]:
    m = tz.AureliusZeroLM(cfg)
    total = sum(p.numel() for n, p in m.named_parameters() if "head.weight" not in n)
    return {"total_params": int(total)}


def grow_experts(sd: dict[str, torch.Tensor], cfg: tz.ModelConfig, target_e: int, mode: str = "tree", seed: int = 42) -> tuple[dict[str, torch.Tensor], tz.ModelConfig]:
    if target_e <= cfg.n_experts:
        return sd, cfg
    g = torch.Generator().manual_seed(seed)
    n_old = cfg.n_experts
    n_new = target_e
    n_add = n_new - n_old
    cfg2 = copy.deepcopy(cfg)
    cfg2.n_experts = n_new
    if cfg2.parent_experts <= 0:
        cfg2.parent_experts = n_old

    out = dict(sd)
    for bi in range(cfg.n_layers):
        pre = f"blocks.{bi}.moe."
        for wname in ("experts.w1", "experts.w2", "experts.w3"):
            k = pre + wname
            if k not in out:
                continue
            w = out[k]
            if mode == "tree":
                extra = torch.empty((n_add, *w.shape[1:]), dtype=w.dtype, device=w.device)
                for j in range(n_add):
                    donor = j % n_old
                    extra[j].copy_(w[donor])
                out[k] = torch.cat([w, extra], dim=0)
            else:
                if wname == "experts.w2":
                    extra = torch.zeros((n_add, *w.shape[1:]), dtype=w.dtype, device=w.device)
                else:
                    extra = torch.randn((n_add, *w.shape[1:]), generator=g, dtype=torch.float32).to(w.dtype) * 0.02
                out[k] = torch.cat([w, extra], dim=0)

        if mode == "tree":
            n_p = cfg2.parent_experts
            in_core = cfg.loop_core > 0 and cfg.loop_prelude <= bi < (cfg.loop_prelude + cfg.loop_core)
            n_passes = cfg.loop_passes if in_core else 1
            old_extra = n_old - n_p
            new_extra = n_new - n_p
            sp_old = out.get(pre + "split_parent", torch.full((n_passes, max(0, old_extra)), -1, dtype=torch.int64))
            sa_old = out.get(pre + "split_axis", torch.zeros((n_passes, max(0, old_extra)), dtype=torch.int64))
            sc_old = out.get(pre + "split_cut", torch.zeros((n_passes, max(0, old_extra)), dtype=torch.float32))
            sd_old = out.get(pre + "split_child", torch.full((n_passes, max(0, old_extra)), -1, dtype=torch.int64))

            sp_new = torch.full((n_passes, new_extra), -1, dtype=torch.int64)
            sa_new = torch.zeros((n_passes, new_extra), dtype=torch.int64)
            sc_new = torch.zeros((n_passes, new_extra), dtype=torch.float32)
            sd_new = torch.full((n_passes, new_extra), -1, dtype=torch.int64)
            if old_extra > 0:
                sp_new[:, :old_extra] = sp_old
                sa_new[:, :old_extra] = sa_old
                sc_new[:, :old_extra] = sc_old
                sd_new[:, :old_extra] = sd_old
            for j in range(n_add):
                r = old_extra + j
                donor = j % n_old
                sp_new[:, r] = donor
                sa_new[:, r] = j % n_p
                sc_new[:, r] = 0.0
                sd_new[:, r] = n_old + j
            out[pre + "split_parent"] = sp_new
            out[pre + "split_axis"] = sa_new
            out[pre + "split_cut"] = sc_new
            out[pre + "split_child"] = sd_new
        else:
            for rk in list(out.keys()):
                if rk.startswith(pre + "routers.") and rk.endswith(".weight"):
                    rw = out[rk]
                    extra_r = torch.cat([rw[j % n_old : (j % n_old) + 1] for j in range(n_add)], dim=0)
                    out[rk] = torch.cat([rw, extra_r], dim=0)
            rb_k = pre + "router_bias"
            if rb_k in out:
                rb = out[rb_k]
                dormant = torch.full((rb.shape[0], n_add), float(rb.min().item()) - 2.0, dtype=rb.dtype)
                out[rb_k] = torch.cat([rb, dormant], dim=1)
            cfg2.parent_experts = 0
    return out, cfg2


def grow_h_exp(sd: dict[str, torch.Tensor], cfg: tz.ModelConfig, target_h: int, mode: str = "zero_pad", seed: int = 42) -> tuple[dict[str, torch.Tensor], tz.ModelConfig]:
    if target_h <= cfg.h_exp:
        return sd, cfg
    g = torch.Generator().manual_seed(seed)
    h_old = cfg.h_exp
    cfg2 = copy.deepcopy(cfg)
    cfg2.h_exp = target_h
    out = dict(sd)

    for bi in range(cfg.n_layers):
        pre = f"blocks.{bi}.moe."
        if mode == "net2wider" and target_h == 2 * h_old:
            for k in (pre + "experts.w1", pre + "experts.w3"):
                if k in out:
                    out[k] = torch.cat([out[k], out[k]], dim=2)
            if pre + "experts.w2" in out:
                w2 = out[pre + "experts.w2"] * 0.5
                eps = torch.randn(w2.shape, generator=g, dtype=torch.float32).to(w2.dtype) * 1e-4
                out[pre + "experts.w2"] = torch.cat([w2 + eps, w2 - eps], dim=1)
            for k in (pre + "sw1.weight", pre + "sw3.weight"):
                if k in out:
                    out[k] = torch.cat([out[k], out[k]], dim=0)
            if pre + "sw2.weight" in out:
                sw2 = out[pre + "sw2.weight"] * 0.5
                eps = torch.randn(sw2.shape, generator=g, dtype=torch.float32).to(sw2.dtype) * 1e-4
                out[pre + "sw2.weight"] = torch.cat([sw2 + eps, sw2 - eps], dim=1)
        else:
            dh = target_h - h_old
            for k in (pre + "experts.w1", pre + "experts.w3"):
                if k in out:
                    w = out[k]
                    pad = torch.randn((w.shape[0], w.shape[1], dh), generator=g, dtype=torch.float32).to(w.dtype) * 0.02
                    out[k] = torch.cat([w, pad], dim=2)
            if pre + "experts.w2" in out:
                w2 = out[pre + "experts.w2"]
                pad = torch.zeros((w2.shape[0], dh, w2.shape[2]), dtype=w2.dtype, device=w2.device)
                out[pre + "experts.w2"] = torch.cat([w2, pad], dim=1)
            for k in (pre + "sw1.weight", pre + "sw3.weight"):
                if k in out:
                    w = out[k]
                    pad = torch.randn((dh, w.shape[1]), generator=g, dtype=torch.float32).to(w.dtype) * 0.02
                    out[k] = torch.cat([w, pad], dim=0)
            if pre + "sw2.weight" in out:
                sw2 = out[pre + "sw2.weight"]
                pad = torch.zeros((sw2.shape[0], dh), dtype=sw2.dtype, device=sw2.device)
                out[pre + "sw2.weight"] = torch.cat([sw2, pad], dim=1)
    return out, cfg2


def grow_depth(sd: dict[str, torch.Tensor], cfg: tz.ModelConfig, target_layers: int, insert: str = "core_end", init_mode: str = "llama_pro") -> tuple[dict[str, torch.Tensor], tz.ModelConfig]:
    if target_layers <= cfg.n_layers:
        return sd, cfg
    add_l = target_layers - cfg.n_layers
    if add_l % 4 != 0:
        raise ValueError(f"target_layers - n_layers must be a multiple of 4 (got {add_l})")
    cfg2 = copy.deepcopy(cfg)
    cfg2.n_layers = target_layers

    if insert == "core_end":
        insert_at = cfg.loop_prelude + cfg.loop_core
        cfg2.loop_core = cfg.loop_core + add_l
    else:
        insert_at = cfg.n_layers

    out = {}
    for k, v in sd.items():
        if k.startswith("blocks."):
            parts = k.split(".", 2)
            bi = int(parts[1])
            new_bi = bi + add_l if bi >= insert_at else bi
            out[f"blocks.{new_bi}.{parts[2]}"] = v
        else:
            out[k] = v

    donor_base = max(0, insert_at - 4)
    zero_suffixes = (
        "mix.o.weight", "mix.o_proj.weight", "mix.swa_gate.weight", "mix.swa_gate.bias",
        "moe.experts.w2", "moe.sw2.weight", "pass_gate",
        "beta_v", "alpha_diff", "kappa_surp", "psi_esc", "canon_gate",
    )
    for m in range(add_l):
        new_bi = insert_at + m
        donor_bi = donor_base + (m % 4)
        d_pre = f"blocks.{donor_bi}."
        n_pre = f"blocks.{new_bi}."
        for k, v in sd.items():
            if not k.startswith(d_pre):
                continue
            suf = k[len(d_pre):]
            nv = v.clone()
            if init_mode == "cold_zero" or any(suf.endswith(zs) for zs in zero_suffixes):
                if nv.is_floating_point():
                    nv.zero_()
            if suf.endswith("xhc1.log_h") or suf.endswith("xhc2.log_h"):
                nv.fill_(-20.0)
                nv.fill_diagonal_(20.0)
            elif suf.endswith("xhc1.h_pre") or suf.endswith("xhc2.h_pre") or suf.endswith("xhc1.h_post") or suf.endswith("xhc2.h_post"):
                nv.zero_()
                nv[0] = 1.0
            elif "mhc_" in suf and nv.is_floating_point():
                nv.zero_()
            out[n_pre + suf] = nv
    return out, cfg2


def grow_width(sd: dict[str, torch.Tensor], cfg: tz.ModelConfig, target_d: int, mode: str = "zero_pad", seed: int = 42) -> tuple[dict[str, torch.Tensor], tz.ModelConfig]:
    if target_d <= cfg.d:
        return sd, cfg
    g = torch.Generator().manual_seed(seed)
    d_old = cfg.d
    hd = d_old // cfg.n_heads
    gqa = cfg.n_heads // cfg.n_kv
    if target_d % (hd * gqa) != 0:
        raise ValueError(f"target_d={target_d} must be divisible by hd*gqa={hd*gqa}")

    cfg2 = copy.deepcopy(cfg)
    cfg2.d = target_d
    cfg2.n_heads = target_d // hd
    cfg2.n_kv = cfg2.n_heads // gqa
    nh_old, nkv_old = cfg.n_heads, cfg.n_kv
    nh_new, nkv_new = cfg2.n_heads, cfg2.n_kv

    if mode == "hyperclone":
        if target_d % d_old != 0:
            raise ValueError("hyperclone requires target_d to be an integer multiple of d")
        mult = target_d // d_old
        out = {}
        for k, v in sd.items():
            if k == "emb.weight":
                out[k] = v.repeat(1, mult)
            elif k in ("norm.w", "mtp_norm.w"):
                out[k] = (v / float(mult)).repeat(mult)
            elif k.endswith(".n1.w") or k.endswith(".n2.w"):
                out[k] = v.repeat(mult)
            elif k.endswith(".qn.w") or k.endswith(".kn.w") or k.endswith(".gn.w"):
                out[k] = v
            elif k.endswith("experts.w1") or k.endswith("experts.w3"):
                out[k] = (v / float(mult)).repeat(1, mult, 1)
            elif k.endswith("experts.w2"):
                out[k] = v.repeat(1, 1, mult)
            elif k.endswith("sw1.weight") or k.endswith("sw3.weight"):
                out[k] = (v / float(mult)).repeat(1, mult)
            elif k == "engram.engram_table.weight":
                out[k] = v
            elif k.endswith("sw2.weight"):
                out[k] = v.repeat(mult, 1)
            elif k.endswith(".pass_emb.weight"):
                out[k] = v.repeat(1, mult)
            elif k.endswith(".w"):
                out[k] = v.repeat(mult) if v.shape[0] == d_old else v
            elif v.ndim == 2 and v.shape == (d_old, d_old):
                blk = torch.zeros((target_d, target_d), dtype=v.dtype)
                for m_i in range(mult):
                    blk[m_i * d_old : (m_i + 1) * d_old, m_i * d_old : (m_i + 1) * d_old] = v
                out[k] = blk
            elif k.endswith(".mix.a_proj.weight") or k.endswith(".mix.b_proj.weight") or k.endswith(".mix.k.weight") or k.endswith(".mix.v.weight"):
                out[k] = (v / float(mult)).repeat(mult, mult)
            elif k.endswith(".mix.a_proj.bias") or k.endswith(".mix.b_proj.bias"):
                out[k] = v.repeat(mult)
            elif v.ndim == 2 and v.shape[1] == d_old:
                out[k] = (v / float(mult)).repeat(1, mult)
            elif v.ndim == 2 and v.shape[0] == d_old:
                out[k] = v.repeat(mult, 1)
            elif v.ndim == 1 and v.shape[0] == d_old:
                out[k] = v.repeat(mult)
            else:
                out[k] = v
        return out, cfg2

    # zero_pad mode
    scale_rms = math.sqrt(float(d_old) / float(target_d))
    dd = target_d - d_old
    out = {}

    def _pad_in(w: torch.Tensor, in_old: int, in_new: int, std: float = 0.02) -> torch.Tensor:
        if in_new == in_old:
            return w
        pad = torch.randn((w.shape[0], in_new - in_old), generator=g, dtype=torch.float32).to(w.dtype) * std
        return torch.cat([w, pad], dim=1)

    def _pad_2d_both(w: torch.Tensor, out_new: int, in_new: int, zero_new_out: bool = False, std: float = 0.02) -> torch.Tensor:
        out_old, in_old = w.shape
        res = torch.zeros((out_new, in_new), dtype=w.dtype)
        res[:out_old, :in_old] = w
        if in_new > in_old and not zero_new_out:
            res[:out_old, in_old:] = torch.randn((out_old, in_new - in_old), generator=g, dtype=torch.float32).to(w.dtype) * std
        if out_new > out_old and not zero_new_out:
            res[out_old:, :in_old] = torch.randn((out_new - out_old, in_old), generator=g, dtype=torch.float32).to(w.dtype) * std
            if in_new > in_old:
                res[out_old:, in_old:] = torch.randn((out_new - out_old, in_new - in_old), generator=g, dtype=torch.float32).to(w.dtype) * std
        return res

    for k, v in sd.items():
        if k == "emb.weight":
            pad = torch.zeros((v.shape[0], dd), dtype=v.dtype)
            out[k] = torch.cat([v, pad], dim=1)
        elif k in ("norm.w", "mtp_norm.w") or k.endswith(".n1.w") or k.endswith(".n2.w"):
            pad = torch.ones((dd,), dtype=v.dtype)
            out[k] = torch.cat([v * scale_rms, pad], dim=0)
        elif k.endswith(".pass_emb.weight"):
            out[k] = torch.cat([v, torch.zeros((v.shape[0], dd), dtype=v.dtype)], dim=1)
        elif k.endswith("experts.w1") or k.endswith("experts.w3"):
            pad = torch.randn((v.shape[0], dd, v.shape[2]), generator=g, dtype=torch.float32).to(v.dtype) * 0.02
            out[k] = torch.cat([v, pad], dim=1)
        elif k.endswith("experts.w2"):
            pad = torch.zeros((v.shape[0], v.shape[1], dd), dtype=v.dtype)
            out[k] = torch.cat([v, pad], dim=2)
        elif k.endswith("sw1.weight") or k.endswith("sw3.weight"):
            out[k] = _pad_in(v, d_old, target_d)
        elif k.endswith("sw2.weight"):
            out[k] = torch.cat([v, torch.zeros((dd, v.shape[1]), dtype=v.dtype)], dim=0)
        elif k.endswith(".mix.o.weight") or k.endswith(".mix.o_proj.weight") or k.endswith(".mix.swa_o.weight") or k.endswith(".u_proj.weight") or k.endswith("engram_out.weight") or k.endswith("ws_out.weight"):
            out[k] = _pad_2d_both(v, target_d, target_d if v.shape[1] == d_old else v.shape[1], zero_new_out=True)
        elif k.endswith(".mix.q.weight") or k.endswith(".mix.q_proj.weight") or k.endswith(".mix.k_proj.weight") or k.endswith(".mix.v_proj.weight") or k.endswith(".mix.z_proj.weight"):
            out[k] = _pad_2d_both(v, target_d, target_d, zero_new_out=False)
        elif k.endswith(".mix.k.weight") or k.endswith(".mix.v.weight"):
            out[k] = _pad_2d_both(v, nkv_new * hd, target_d, zero_new_out=False)
        elif k.endswith(".mix.a_proj.weight") or k.endswith(".mix.b_proj.weight"):
            out[k] = _pad_2d_both(v, nh_new, target_d, zero_new_out=False)
        elif k.endswith(".mix.a_proj.bias") or k.endswith(".mix.b_proj.bias"):
            out[k] = torch.cat([v, torch.zeros((nh_new - nh_old,), dtype=v.dtype)], dim=0)
        elif k.endswith(".mix.sinks"):
            out[k] = torch.cat([v, torch.full((nh_new - nh_old,), -20.0, dtype=v.dtype)], dim=0)
        elif k.endswith(".mix.val_res_alpha"):
            out[k] = torch.cat([v, torch.zeros((nkv_new - nkv_old,), dtype=v.dtype)], dim=0)
        elif k.endswith(".mix.diff_alpha"):
            out[k] = torch.cat([v, torch.zeros((nh_new - nh_old,), dtype=v.dtype)], dim=0)
        elif k.endswith(".mix.o_gate.weight") or k.endswith(".mix.diff_gate_proj.weight"):
            out[k] = _pad_2d_both(v, nh_new, target_d, zero_new_out=True)
        elif k.endswith(".mix.o_gate.bias") or k.endswith(".mix.diff_gate_proj.bias"):
            out[k] = torch.cat([v, torch.zeros((nh_new - nh_old,), dtype=v.dtype)], dim=0)
        elif k.endswith(".mix.conv_q.weight") or k.endswith(".mix.conv_k.weight") or k.endswith(".mix.conv_v.weight"):
            pad = torch.zeros((dd, 1, v.shape[2]), dtype=v.dtype)
            pad[:, 0, -1] = 1.0
            out[k] = torch.cat([v, pad], dim=0)
        elif k.endswith(".canon_conv.weight"):
            pad = torch.zeros((dd, 1, v.shape[2]), dtype=v.dtype)
            out[k] = torch.cat([v, pad], dim=0)
        elif v.ndim == 2 and v.shape[1] == d_old and v.shape[0] != d_old:
            out[k] = _pad_in(v, d_old, target_d)
        elif v.ndim == 2 and v.shape == (d_old, d_old):
            out[k] = _pad_2d_both(v, target_d, target_d, zero_new_out=False)
        else:
            out[k] = v
    return out, cfg2


def grow_passes(sd: dict[str, torch.Tensor], cfg: tz.ModelConfig, target_k: int) -> tuple[dict[str, torch.Tensor], tz.ModelConfig]:
    if target_k <= cfg.loop_passes:
        return sd, cfg
    k_old = cfg.loop_passes
    cfg2 = copy.deepcopy(cfg)
    cfg2.loop_passes = target_k
    out = dict(sd)
    for bi in range(cfg.loop_prelude, cfg.loop_prelude + cfg.loop_core):
        pre = f"blocks.{bi}."
        if pre + "pass_emb.weight" in out:
            pe = out[pre + "pass_emb.weight"]
            out[pre + "pass_emb.weight"] = torch.cat([pe, pe[-1:].repeat(target_k - k_old, 1)], dim=0)
        for p_idx in range(k_old, target_k):
            rk_src = f"{pre}moe.routers.{k_old - 1}.weight"
            if rk_src in out:
                out[f"{pre}moe.routers.{p_idx}.weight"] = out[rk_src].clone()
        for buf in ("moe.router_bias", "moe.split_parent", "moe.split_axis", "moe.split_cut", "moe.split_child", "moe.dyn_p_thresh", "moe.pass_mlp_gain"):
            bk = pre + buf
            if bk in out:
                t = out[bk]
                out[bk] = torch.cat([t, t[-1:].repeat(target_k - k_old, *([1] * (t.ndim - 1)))], dim=0)
    return out, cfg2


def grow_engram_slots(sd: dict[str, torch.Tensor], cfg: tz.ModelConfig, target_slots: int) -> tuple[dict[str, torch.Tensor], tz.ModelConfig]:
    if target_slots <= cfg.engram_slots:
        return sd, cfg
    if cfg.engram_slots <= 0 or target_slots % cfg.engram_slots != 0:
        raise ValueError(f"target_slots={target_slots} must be an integer multiple of engram_slots={cfg.engram_slots}")
    mult = target_slots // cfg.engram_slots
    cfg2 = copy.deepcopy(cfg)
    cfg2.engram_slots = target_slots
    out = dict(sd)
    if "engram.engram_table.weight" in out:
        out["engram.engram_table.weight"] = out["engram.engram_table.weight"].repeat(mult, 1)
    return out, cfg2


def verify_parity(sd_src: dict, cfg_src: tz.ModelConfig, sd_dst: dict, cfg_dst: tz.ModelConfig, device: str = "cpu", max_loss_tol: float = 1e-4) -> dict:
    torch.manual_seed(123)
    m_src = tz.AureliusZeroLM(cfg_src).to(device).eval()
    m_dst = tz.AureliusZeroLM(cfg_dst).to(device).eval()
    m_src.load_state_dict(tz._remap_state_dict(sd_src, m_src, allow_missing_optin=True), strict=False)
    m_dst.load_state_dict(tz._remap_state_dict(sd_dst, m_dst, allow_missing_optin=True), strict=False)
    x = torch.randint(2, min(cfg_src.vocab_size, 256), (2, min(cfg_src.seq_len, 32)), device=device)
    with torch.no_grad():
        l_src = float(m_src.forward_loss(x, x, eval_passes=cfg_src.loop_passes, aux_scale=0.0).item())
        l_dst = float(m_dst.forward_loss(x, x, eval_passes=cfg_src.loop_passes, aux_scale=0.0).item())
    diff = abs(l_dst - l_src)
    assert diff <= max_loss_tol, f"Parity failed: l_src={l_src}, l_dst={l_dst}, diff={diff}"
    return {"l_src": round(l_src, 6), "l_dst": round(l_dst, 6), "loss_diff": diff}


def run_self_test() -> dict:
    torch.manual_seed(0)
    cfg = tz.ModelConfig(
        d=64, n_layers=8, n_heads=4, n_kv=2, n_experts=6, top_k=1, h_exp=32,
        vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
        engram_slots=64, engram_dim=16,
    )
    m0 = tz.AureliusZeroLM(cfg)
    sd0 = {k: v.detach().clone() for k, v in m0.state_dict().items() if "head.weight" not in k}

    # 1. Axis A1: recursive 2-gen tree split 6 -> 8 -> 10
    sd_e1, cfg_e1 = grow_experts(sd0, cfg, 8, mode="tree")
    sd_e2, cfg_e2 = grow_experts(sd_e1, cfg_e1, 10, mode="tree")
    p_a1 = verify_parity(sd0, cfg, sd_e2, cfg_e2, max_loss_tol=1e-6)

    # 2. Axis A2: h_exp 32 -> 48 zero_pad & 32 -> 64 net2wider
    sd_h1, cfg_h1 = grow_h_exp(sd0, cfg, 48, mode="zero_pad")
    p_a2_zp = verify_parity(sd0, cfg, sd_h1, cfg_h1, max_loss_tol=1e-6)
    sd_h2, cfg_h2 = grow_h_exp(sd0, cfg, 64, mode="net2wider")
    p_a2_nw = verify_parity(sd0, cfg, sd_h2, cfg_h2, max_loss_tol=1e-5)

    # 3. Axis B: depth 8 -> 12 core_end
    sd_d, cfg_d = grow_depth(sd0, cfg, 12, insert="core_end", init_mode="llama_pro")
    p_b = verify_parity(sd0, cfg, sd_d, cfg_d, max_loss_tol=1e-6)

    # 4. Axis C: width 64 -> 96 zero_pad & 64 -> 128 hyperclone
    sd_w1, cfg_w1 = grow_width(sd0, cfg, 96, mode="zero_pad")
    p_c_zp = verify_parity(sd0, cfg, sd_w1, cfg_w1, max_loss_tol=5e-4)
    sd_w2, cfg_w2 = grow_width(sd0, cfg, 128, mode="hyperclone")
    p_c_hc = verify_parity(sd0, cfg, sd_w2, cfg_w2, max_loss_tol=1e-5)

    # 5. Axis D: passes 2 -> 3 & engram 64 -> 256
    sd_p, cfg_p = grow_passes(sd0, cfg, 3)
    p_d1 = verify_parity(sd0, cfg, sd_p, cfg_p, max_loss_tol=1e-6)
    sd_eng, cfg_eng = grow_engram_slots(sd0, cfg, 256)
    p_d2 = verify_parity(sd0, cfg, sd_eng, cfg_eng, max_loss_tol=1e-6)

    # 6. Full 4-axis composed growth + step-1 grad check
    s, c = grow_experts(sd0, cfg, 10, mode="tree")
    s, c = grow_h_exp(s, c, 48, mode="zero_pad")
    s, c = grow_depth(s, c, 12, insert="core_end")
    s, c = grow_width(s, c, 96, mode="zero_pad")
    s, c = grow_passes(s, c, 3)
    s, c = grow_engram_slots(s, c, 256)
    p_comp = verify_parity(sd0, cfg, s, c, max_loss_tol=5e-4)

    m_comp = tz.AureliusZeroLM(c)
    m_comp.load_state_dict(tz._remap_state_dict(s, m_comp, allow_missing_optin=True), strict=False)
    x = torch.randint(2, 256, (2, 32))
    loss = m_comp.forward_loss(x, x)
    loss.backward()
    assert m_comp.emb.weight.grad[:, 64:].abs().sum().item() > 0.0, "Zero grad on new width emb"
    assert m_comp.blocks[6].mix.o_proj.weight.grad.abs().sum().item() > 0.0, "Zero grad on inserted depth block"

    out = {
        "GROW_SELF_TEST": "PASS",
        "axis_a1_tree": p_a1["loss_diff"],
        "axis_a2_zp": p_a2_zp["loss_diff"],
        "axis_a2_nw": p_a2_nw["loss_diff"],
        "axis_b_depth": p_b["loss_diff"],
        "axis_c_zp": p_c_zp["loss_diff"],
        "axis_c_hc": p_c_hc["loss_diff"],
        "axis_d_passes": p_d1["loss_diff"],
        "axis_d_engram": p_d2["loss_diff"],
        "composed_4axis": p_comp["loss_diff"],
    }
    print(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path)
    ap.add_argument("--src-config", type=str)
    ap.add_argument("--dst", type=Path)
    ap.add_argument("--grow-experts", type=int, default=0)
    ap.add_argument("--expert-mode", choices=("tree", "flat_sigmoid"), default="tree")
    ap.add_argument("--grow-h-exp", type=int, default=0)
    ap.add_argument("--h-exp-mode", choices=("zero_pad", "net2wider"), default="zero_pad")
    ap.add_argument("--grow-depth", type=int, default=0)
    ap.add_argument("--depth-insert", choices=("core_end", "coda_end"), default="core_end")
    ap.add_argument("--depth-init", choices=("llama_pro", "cold_zero"), default="llama_pro")
    ap.add_argument("--grow-width", type=int, default=0)
    ap.add_argument("--width-mode", choices=("zero_pad", "hyperclone"), default="zero_pad")
    ap.add_argument("--grow-passes", type=int, default=0)
    ap.add_argument("--grow-engram-slots", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verify-parity", action="store_true", default=True)
    ap.add_argument("--max-loss-tol", type=float, default=1e-4)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert args.src and args.src_config and args.dst, "Must pass --src, --src-config, and --dst"
    from safetensors.torch import load_file, save_file

    if args.src_config in tz.PRESETS:
        src_cfg = copy.deepcopy(tz.PRESETS[args.src_config])
    else:
        src_cfg = tz.ModelConfig(**json.loads(Path(args.src_config).read_text()))

    sd_src = load_file(str(args.src))
    sd, cfg = dict(sd_src), copy.deepcopy(src_cfg)
    ops = []
    if args.grow_experts > cfg.n_experts:
        sd, cfg = grow_experts(sd, cfg, args.grow_experts, mode=args.expert_mode, seed=args.seed)
        ops.append(f"experts:{src_cfg.n_experts}->{cfg.n_experts}({args.expert_mode})")
    if args.grow_h_exp > cfg.h_exp:
        sd, cfg = grow_h_exp(sd, cfg, args.grow_h_exp, mode=args.h_exp_mode, seed=args.seed)
        ops.append(f"h_exp:{src_cfg.h_exp}->{cfg.h_exp}({args.h_exp_mode})")
    if args.grow_depth > cfg.n_layers:
        sd, cfg = grow_depth(sd, cfg, args.grow_depth, insert=args.depth_insert, init_mode=args.depth_init)
        ops.append(f"depth:{src_cfg.n_layers}->{cfg.n_layers}({args.depth_insert})")
    if args.grow_width > cfg.d:
        sd, cfg = grow_width(sd, cfg, args.grow_width, mode=args.width_mode, seed=args.seed)
        ops.append(f"width:{src_cfg.d}->{cfg.d}({args.width_mode})")
    if args.grow_passes > cfg.loop_passes:
        sd, cfg = grow_passes(sd, cfg, args.grow_passes)
        ops.append(f"passes:{src_cfg.loop_passes}->{cfg.loop_passes}")
    if args.grow_engram_slots > cfg.engram_slots:
        sd, cfg = grow_engram_slots(sd, cfg, args.grow_engram_slots)
        ops.append(f"engram:{src_cfg.engram_slots}->{cfg.engram_slots}")

    parity = verify_parity(sd_src, src_cfg, sd, cfg, max_loss_tol=args.max_loss_tol) if args.verify_parity else {}
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.dst.with_suffix(".safetensors.tmp")
    save_file(sd, str(tmp))
    os.replace(tmp, args.dst)

    receipt = {
        "src": str(args.src),
        "dst": str(args.dst),
        "src_sha256": _sha256_file(args.src),
        "dst_sha256": _sha256_file(args.dst),
        "operations_applied": ops,
        "src_cfg": dataclasses.asdict(src_cfg),
        "dst_cfg": dataclasses.asdict(cfg),
        "parity": parity,
        "diloco_outer_state_action": "reset_required",
    }
    receipt_p = args.dst.with_suffix(".growth_receipt.json")
    receipt_p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"GROW_COMPLETE": True, "dst": str(args.dst), "ops": ops, "parity": parity}))


if __name__ == "__main__":
    main()
