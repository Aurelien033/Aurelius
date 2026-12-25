#!/usr/bin/env python3
"""Self-contained JAX/XLA Aurelius-Zero Foundry for free Colab TPU v5e-1 (16 GB HBM)."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def log(msg: str) -> None:
    print(f"[tpu_foundry] {msg}", flush=True)


def ensure_deps() -> None:
    for pkg in ("huggingface_hub",):
        try:
            __import__(pkg)
        except ImportError:
            log(f"Installing {pkg}...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


@dataclass
class ProxyConfig:
    d: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv: int = 2
    n_experts: int = 8
    h_exp: int = 384
    vocab_size: int = 32768
    seq_len: int = 512
    loop_prelude: int = 2
    loop_core: int = 4
    loop_passes: int = 2


def download_shards(hf_repo: str, prefixes: list[str], work_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    from huggingface_hub import hf_hub_download

    tok = os.environ.get("HF_TOKEN") or None
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pfx in prefixes:
        log(f"Downloading shards from {hf_repo}/{pfx}...")
        tr_chunks = []
        for i in range(3):
            fn = f"{pfx}/train_{i:04d}.bin"
            try:
                lp = hf_hub_download(hf_repo, fn, repo_type="dataset", token=tok, local_dir=str(work_dir))
                arr = np.memmap(lp, dtype=np.uint16, mode="r")
                tr_chunks.append(np.array(arr[: min(len(arr), 10_000_000)], dtype=np.int32))
            except Exception as e:
                log(f"Skip {fn}: {e}")
        vp = hf_hub_download(hf_repo, f"{pfx}/val_0000.bin", repo_type="dataset", token=tok, local_dir=str(work_dir))
        varr = np.memmap(vp, dtype=np.uint16, mode="r")
        val_np = np.array(varr[: min(len(varr), 524_288)], dtype=np.int32)
        tr_np = np.concatenate(tr_chunks) if tr_chunks else val_np
        out[pfx] = (tr_np, val_np)
        log(f"Loaded {pfx}: train_toks={len(tr_np):,} val_toks={len(val_np):,}")
    return out


def make_batches(arr: np.ndarray, seq_len: int, max_seqs: int = 4096) -> np.ndarray:
    stride = seq_len + 1
    n = min(len(arr) // stride, max_seqs)
    return arr[: n * stride].reshape(n, stride)


def run_foundry(args: argparse.Namespace) -> dict:
    import jax
    import jax.numpy as jnp

    log(f"JAX devices: {jax.devices()} backend={jax.default_backend()}")
    cfg = ProxyConfig(
        d=128 if args.self_test else 512,
        n_layers=4 if args.self_test else 8,
        n_heads=4 if args.self_test else 8,
        n_kv=2,
        n_experts=4 if args.self_test else 8,
        h_exp=128 if args.self_test else 384,
        vocab_size=1024 if args.self_test else 32768,
        seq_len=64 if args.self_test else 512,
        loop_prelude=1 if args.self_test else 2,
        loop_core=2 if args.self_test else 4,
        loop_passes=2,
    )

    if args.self_test:
        rng_np = np.random.default_rng(42)
        syn = rng_np.integers(0, cfg.vocab_size, size=(128, cfg.seq_len + 1), dtype=np.int32)
        data_map = {"synthetic": (syn[:-16], syn[-16:])}
        stable_key = "synthetic"
        anneal_key = "synthetic"
    else:
        ensure_deps()
        work_dir = Path("/content/tpu_foundry_data")
        work_dir.mkdir(parents=True, exist_ok=True)
        prefixes = ["aurelius_zero/stage2_v3_stable"]
        if args.suite == "v3_anneal_mix":
            prefixes.append("aurelius_zero/stage2_v3_anneal")
        raw = download_shards(args.hf_repo, prefixes, work_dir)
        data_map = {
            k: (make_batches(tr, cfg.seq_len, 50000), make_batches(va, cfg.seq_len, 512))
            for k, (tr, va) in raw.items()
        }
        stable_key = "aurelius_zero/stage2_v3_stable"
        anneal_key = "aurelius_zero/stage2_v3_anneal"

    def rmsnorm(x, w, eps=1e-6):
        xf = x.astype(jnp.float32)
        return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype) * w.astype(x.dtype)

    def apply_rope(x, cos, sin):
        d2 = x.shape[-1] // 2
        x1, x2 = x[..., :d2], x[..., d2:]
        return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

    inv_freq = 1.0 / (500000.0 ** (jnp.arange(0, cfg.d // cfg.n_heads, 2, dtype=jnp.float32) / (cfg.d // cfg.n_heads)))
    freqs = jnp.outer(jnp.arange(cfg.seq_len, dtype=jnp.float32), inv_freq)
    cos_t = jnp.cos(freqs)[None, :, None, :].astype(jnp.bfloat16)
    sin_t = jnp.sin(freqs)[None, :, None, :].astype(jnp.bfloat16)

    ALL_SUITES = [
        "k1k2_switch_sweep", "ssbr_lr_sweep", "pass_extrap_reg", "v3_anneal_mix", "muon_ns_steps_sweep",
        "gdhc_residual_retention", "smebu_router_balancing", "zamba_per_pass_lora_pretrain",
        "muon_ns3_stabilized_pe", "liquid_tri_hybrid_swa_conv", "opd_topk_self_distill_pretrain",
        "marin_hyperball_xsa_tpu", "smebu_qk_mult_anneal_tpu",
        "v0_pass_xsa_wavelet_tpu", "lcmhc_preorth_cfpcs_tpu",
        "mochi_sconv_xsa_qk166_tpu", "mochi_hyperball_smebu_beta085_tpu",
    ]
    def init_params(seed=42, lora_rank: int = 0, use_gdhc: bool = False, use_head_gate: bool = False, use_conv7: bool = False):
        key = jax.random.PRNGKey(seed)
        def randn(shape, scale=0.02):
            nonlocal key
            key, sk = jax.random.split(key)
            return (jax.random.normal(sk, shape, dtype=jnp.float32) * scale).astype(jnp.bfloat16)
        hd = cfg.d // cfg.n_heads
        params = {
            "emb": randn((cfg.vocab_size, cfg.d), 0.02),
            "head": randn((cfg.vocab_size, cfg.d), 0.02),
            "norm": jnp.ones((cfg.d,), dtype=jnp.bfloat16),
            "blocks": [],
        }
        for _ in range(cfg.n_layers):
            bp = {
                "n1": jnp.ones((cfg.d,), dtype=jnp.bfloat16),
                "n2": jnp.ones((cfg.d,), dtype=jnp.bfloat16),
                "q": randn((cfg.n_heads * hd, cfg.d)),
                "k": randn((cfg.n_kv * hd, cfg.d)),
                "v": randn((cfg.n_kv * hd, cfg.d)),
                "o": randn((cfg.d, cfg.n_heads * hd)),
                "qn": jnp.ones((hd,), dtype=jnp.bfloat16),
                "kn": jnp.ones((hd,), dtype=jnp.bfloat16),
                "router": randn((cfg.n_experts, cfg.d), 0.01),
                "sw1": randn((cfg.h_exp, cfg.d)),
                "sw2": randn((cfg.h_exp, cfg.d)),
                "sw3": randn((cfg.d, cfg.h_exp)),
                "ew1": randn((cfg.n_experts, cfg.h_exp, cfg.d)),
                "ew2": randn((cfg.n_experts, cfg.h_exp, cfg.d)),
                "ew3": randn((cfg.n_experts, cfg.d, cfg.h_exp)),
                "cayley": jnp.zeros((cfg.loop_core, 4, 4), dtype=jnp.float32),
            }
            if use_gdhc:
                init_log = jnp.full((4, 4), -6.0, dtype=jnp.float32).at[jnp.arange(4), jnp.arange(4)].set(5.0)
                bp["mhc_log_h"] = init_log
                bp["gdhc_decay"] = jnp.array(4.0, dtype=jnp.float32)
                bp["gdhc_erase_beta"] = jnp.array(-4.0, dtype=jnp.float32)
            if lora_rank > 0:
                bp["la_q"] = randn((3, lora_rank, cfg.d), 0.01)
                bp["lb_q"] = jnp.zeros((3, cfg.n_heads * hd, lora_rank), dtype=jnp.bfloat16)
                bp["la_o"] = randn((3, lora_rank, cfg.n_heads * hd), 0.01)
                bp["lb_o"] = jnp.zeros((3, cfg.d, lora_rank), dtype=jnp.bfloat16)
                bp["la_sw1"] = randn((3, lora_rank, cfg.d), 0.01)
                bp["lb_sw1"] = jnp.zeros((3, cfg.h_exp, lora_rank), dtype=jnp.bfloat16)
                bp["la_sw3"] = randn((3, lora_rank, cfg.h_exp), 0.01)
                bp["lb_sw3"] = jnp.zeros((3, cfg.d, lora_rank), dtype=jnp.bfloat16)
            if use_head_gate:
                bp["o_gate"] = jnp.zeros((cfg.n_heads, cfg.d), dtype=jnp.bfloat16)
            if use_conv7:
                bp["conv_bcx"] = randn((3 * cfg.d, cfg.d), 0.01)
                bp["conv_dw"] = jnp.zeros((cfg.d, 7), dtype=jnp.float32).at[:, 6].set(1.0)
                bp["conv_out"] = jnp.zeros((cfg.d, cfg.d), dtype=jnp.bfloat16)
            params["blocks"].append(bp)
        return params

    def sinkhorn_mhc(log_h):
        M = log_h.astype(jnp.float32)
        for _ in range(3):
            M = M - jax.nn.logsumexp(M, axis=-1, keepdims=True)
            M = M - jax.nn.logsumexp(M, axis=-2, keepdims=True)
        return jnp.exp(M)

    def block_fwd(h, bp, pass_idx, use_pass_gated_cayley, k_train, gdhc_mode="none", use_lora=False, lora_scale=1.0, use_head_gate=False, use_conv7=False, swa_window=0, r_bias=None, use_xsa=False, qk_mult=1.0):
        B, T, _, D = h.shape
        hd = D // cfg.n_heads
        xin = rmsnorm(h[:, :, 0, :], bp["n1"])
        if use_conv7:
            bcx = xin @ bp["conv_bcx"].T
            Bg, Cg, Xc = jnp.split(bcx, 3, axis=-1)
            bx = (Bg * Xc).astype(jnp.float32)
            # Causal depthwise conv1d k=7 via padded dot
            bx_pad = jnp.pad(bx, ((0, 0), (6, 0), (0, 0)))
            acc_c = jnp.zeros_like(bx)
            for j in range(7):
                acc_c = acc_c + bx_pad[:, j : j + T, :] * bp["conv_dw"][None, None, :, j]
            c_out = ((acc_c.astype(h.dtype) * Cg) @ bp["conv_out"].T)
            xin = xin + c_out
        if use_lora:
            p_i = min(pass_idx, 2)
            q_lin = (xin @ bp["q"].T) + ((xin @ bp["la_q"][p_i].T) @ bp["lb_q"][p_i].T) * lora_scale
        else:
            q_lin = xin @ bp["q"].T
        q = rmsnorm(q_lin.reshape(B, T, cfg.n_heads, hd), bp["qn"])
        k = rmsnorm((xin @ bp["k"].T).reshape(B, T, cfg.n_kv, hd), bp["kn"])
        v = (xin @ bp["v"].T).reshape(B, T, cfg.n_kv, hd)
        q = apply_rope(q, cos_t[:, :T], sin_t[:, :T])
        k = apply_rope(k, cos_t[:, :T], sin_t[:, :T])
        rep = cfg.n_heads // cfg.n_kv
        kr, vr = jnp.repeat(k, rep, axis=2), jnp.repeat(v, rep, axis=2)
        qf = jnp.transpose(q, (0, 2, 1, 3)).astype(jnp.float32)
        kf = jnp.transpose(kr, (0, 2, 1, 3)).astype(jnp.float32)
        vf = jnp.transpose(vr, (0, 2, 1, 3)).astype(jnp.float32)
        att = (qf @ jnp.swapaxes(kf, -1, -2)) * (qk_mult / math.sqrt(hd))
        idx_t = jnp.arange(T)
        causal = idx_t[:, None] >= idx_t[None, :]
        if swa_window > 0:
            causal = causal & ((idx_t[:, None] - idx_t[None, :]) < swa_window)
        att = jnp.where(causal, att, -1e9)
        y_h = jax.nn.softmax(att, axis=-1) @ vf
        if use_xsa:
            v_unit = vf / (jnp.linalg.norm(vf, axis=-1, keepdims=True) + 1e-6)
            y_h = y_h - jnp.sum(y_h * v_unit, axis=-1, keepdims=True) * v_unit
        attn_h = jnp.transpose(y_h.astype(h.dtype), (0, 2, 1, 3))
        if use_head_gate:
            og = (2.0 * jax.nn.sigmoid((xin @ bp["o_gate"].T).astype(jnp.float32))).astype(h.dtype)
            attn_h = attn_h * og[..., None]
        attn_flat = attn_h.reshape(B, T, D)
        if use_lora:
            p_i = min(pass_idx, 2)
            attn_out = (attn_flat @ bp["o"].T) + ((attn_flat @ bp["la_o"][p_i].T) @ bp["lb_o"][p_i].T) * lora_scale
        else:
            attn_out = attn_flat @ bp["o"].T

        xm = rmsnorm((h[:, :, 0, :] + attn_out), bp["n2"])
        if use_lora:
            p_i = min(pass_idx, 2)
            sw1_out = (xm @ bp["sw1"].T) + ((xm @ bp["la_sw1"][p_i].T) @ bp["lb_sw1"][p_i].T) * lora_scale
            sh_mid = jax.nn.silu(sw1_out) * (xm @ bp["sw2"].T)
            sh = (sh_mid @ bp["sw3"].T) + ((sh_mid @ bp["la_sw3"][p_i].T) @ bp["lb_sw3"][p_i].T) * lora_scale
        else:
            sh = (jax.nn.silu(xm @ bp["sw1"].T) * (xm @ bp["sw2"].T)) @ bp["sw3"].T
        logits_r = (xm @ bp["router"].T).astype(jnp.float32)
        if r_bias is not None:
            logits_r_sel = logits_r + r_bias[None, None, :]
        else:
            logits_r_sel = logits_r
        probs_r = jax.nn.softmax(logits_r, axis=-1)
        idx_r = jnp.argmax(logits_r_sel, axis=-1)
        load_b = jnp.mean(jax.nn.one_hot(idx_r, cfg.n_experts, dtype=jnp.float32), axis=(0, 1))
        w_r = jnp.take_along_axis(probs_r, idx_r[..., None], axis=-1)[..., 0].astype(h.dtype)
        exp_out = jnp.zeros_like(xm)
        for e in range(cfg.n_experts):
            mask_e = (idx_r == e).astype(h.dtype)[..., None] * w_r[..., None]
            g1_e = jax.nn.silu(xm @ bp["ew1"][e].T)
            g2_e = xm @ bp["ew2"][e].T
            exp_out = exp_out + ((g1_e * g2_e) @ bp["ew3"][e].T) * mask_e
        delta = attn_out + sh + exp_out

        if gdhc_mode != "none":
            T_mat = sinkhorn_mhc(bp["mhc_log_h"]).astype(h.dtype)
            h_mix = jnp.einsum("ij,btjd->btid", T_mat, h)
            g_dec = jax.nn.sigmoid(bp["gdhc_decay"].astype(jnp.float32)).astype(h.dtype)
            h_mix = h_mix * g_dec
            if gdhc_mode == "decay_erase":
                u_f = delta.astype(jnp.float32)
                u_hat = (u_f / (jnp.linalg.norm(u_f, axis=-1, keepdims=True) + 1e-6)).astype(h.dtype)
                proj = jnp.einsum("btid,btd->bti", h_mix, u_hat)
                beta_e = jax.nn.sigmoid(bp["gdhc_erase_beta"].astype(jnp.float32)).astype(h.dtype)
                h_mix = h_mix - beta_e * proj[..., None] * u_hat[:, :, None, :]
            h = h_mix.at[:, :, 0, :].add(delta)
        else:
            h = h.at[:, :, 0, :].add(delta)

        if use_pass_gated_cayley and pass_idx < k_train:
            S = bp["cayley"][0] - bp["cayley"][0].T
            I4 = jnp.eye(4, dtype=jnp.float32)
            Q = jnp.linalg.solve(I4 + 0.5 * S, I4 - 0.5 * S).astype(h.dtype)
            h = jnp.einsum("ij,btjd->btid", Q, h)
        return h, load_b

    def chunk_ce(out, head_w, y):
        B, T, D = out.shape
        c_sz = min(128, T)
        n_c = max(1, T // c_sz)
        out_c = out[:, : n_c * c_sz].reshape(B, n_c, c_sz, D).transpose(1, 0, 2, 3)
        y_c = y[:, : n_c * c_sz].reshape(B, n_c, c_sz).transpose(1, 0, 2)
        def ce_chunk(acc, xy_c):
            oc, yc = xy_c
            logits = (oc @ head_w.T).astype(jnp.float32)
            log_p = jax.nn.log_softmax(logits, axis=-1)
            nll = -jnp.take_along_axis(log_p, yc[..., None], axis=-1)[..., 0]
            return acc + jnp.mean(nll), None
        total_nll, _ = jax.lax.scan(ce_chunk, jnp.zeros((), dtype=jnp.float32), (out_c, y_c))
        return total_nll / n_c

    def decoupled_topk_kl_jax(s_logits, t_logits, topk=64, reverse=False):
        sl = s_logits.astype(jnp.float32)
        tl = jax.lax.stop_gradient(t_logits.astype(jnp.float32))
        pt = jax.nn.softmax(tl, axis=-1)
        ps = jax.nn.softmax(sl, axis=-1)
        top_tl, top_idx = jax.lax.top_k(tl, min(topk, tl.shape[-1]))
        top_sl = jnp.take_along_axis(sl, top_idx, axis=-1)
        pt_k = jax.nn.softmax(top_tl, axis=-1)
        ps_k = jax.nn.softmax(top_sl, axis=-1)
        lpt_k = jax.nn.log_softmax(top_tl, axis=-1)
        lps_k = jax.nn.log_softmax(top_sl, axis=-1)
        if reverse:
            kl_sup = jnp.sum(ps_k * (lps_k - lpt_k), axis=-1)
        else:
            kl_sup = jnp.sum(pt_k * (lpt_k - lps_k), axis=-1)
        tm = jnp.clip(jnp.sum(jnp.take_along_axis(pt, top_idx, axis=-1), axis=-1), 1e-6, 1.0 - 1e-6)
        sm = jnp.clip(jnp.sum(jnp.take_along_axis(ps, top_idx, axis=-1), axis=-1), 1e-6, 1.0 - 1e-6)
        if reverse:
            kl_m = sm * (jnp.log(sm) - jnp.log(tm)) + (1.0 - sm) * (jnp.log(1.0 - sm) - jnp.log(1.0 - tm))
        else:
            kl_m = tm * (jnp.log(tm) - jnp.log(sm)) + (1.0 - tm) * (jnp.log(1.0 - tm) - jnp.log(1.0 - sm))
        return jnp.mean(kl_sup + kl_m)

    def hidden_fwd(params, x, n_passes: int, loop_beta: float, pass_gated_cayley: bool, k_train: int, gdhc_mode="none", use_lora=False, lora_scale=1.0, use_head_gate=False, use_conv7=False, swa_window=0, router_biases=None, tbptd_nm=False, tbptd_nm_alpha=1.0, use_xsa=False, qk_mult=1.0):
        h0 = params["emb"][x]
        B, T, D = h0.shape
        h = jnp.zeros((B, T, 4, D), dtype=h0.dtype).at[:, :, 0, :].set(h0)
        p_end, c_end = cfg.loop_prelude, cfg.loop_prelude + cfg.loop_core
        layer_loads = [jnp.zeros((cfg.n_experts,), dtype=jnp.float32) for _ in range(cfg.n_layers)]
        layer_counts = [0 for _ in range(cfg.n_layers)]
        def _rb(i):
            return None if router_biases is None else router_biases[i]
        def _swa(i):
            return swa_window if (swa_window > 0 and (i % 2 == 0)) else 0
        for i in range(p_end):
            h, lb = block_fwd(h, params["blocks"][i], 0, False, k_train, gdhc_mode=gdhc_mode, use_lora=False, use_head_gate=use_head_gate, use_conv7=use_conv7, swa_window=_swa(i), r_bias=_rb(i), use_xsa=use_xsa, qk_mult=qk_mult)
            layer_loads[i] = layer_loads[i] + lb
            layer_counts[i] += 1
        h_pre = jax.lax.stop_gradient(h)
        for p_idx in range(n_passes):
            if tbptd_nm and p_idx >= 1:
                rms_pre = jnp.sqrt(jnp.mean(h_pre.astype(jnp.float32) ** 2, axis=(-2, -1), keepdims=True) + 1e-6)
                rms_cur = jnp.sqrt(jnp.mean(jax.lax.stop_gradient(h).astype(jnp.float32) ** 2, axis=(-2, -1), keepdims=True) + 1e-6)
                log_r = jnp.clip(jnp.log(rms_pre) - jnp.log(rms_cur), -4.0, 4.0)
                h = h * jnp.exp(tbptd_nm_alpha * log_r).astype(h.dtype)
            h_prev = h
            for i in range(p_end, c_end):
                h, lb = block_fwd(h, params["blocks"][i], p_idx, pass_gated_cayley, k_train, gdhc_mode=gdhc_mode, use_lora=use_lora, lora_scale=lora_scale, use_head_gate=use_head_gate, use_conv7=use_conv7, swa_window=_swa(i), r_bias=_rb(i), use_xsa=use_xsa, qk_mult=qk_mult)
                layer_loads[i] = layer_loads[i] + lb
                layer_counts[i] += 1
            if loop_beta < 1.0 and p_idx >= 1:
                h = (1.0 - loop_beta) * h_prev + loop_beta * h
            if tbptd_nm and p_idx < (n_passes - 1):
                h = jax.lax.stop_gradient(h)
        for i in range(c_end, cfg.n_layers):
            h, lb = block_fwd(h, params["blocks"][i], 0, False, k_train, gdhc_mode=gdhc_mode, use_lora=False, use_head_gate=use_head_gate, use_conv7=use_conv7, swa_window=_swa(i), r_bias=_rb(i), use_xsa=use_xsa, qk_mult=qk_mult)
            layer_loads[i] = layer_loads[i] + lb
            layer_counts[i] += 1
        avg_loads = [layer_loads[i] / float(max(1, layer_counts[i])) for i in range(cfg.n_layers)]
        return rmsnorm(h[:, :, 0, :], params["norm"]), h, avg_loads

    def loss_fn(params, x, y, n_passes: int, loop_beta: float, pass_gated_cayley: bool, k_train: int, gdhc_mode="none", use_lora=False, lora_scale=1.0, use_head_gate=False, use_conv7=False, swa_window=0, router_biases=None, kd_mode="none", tbptd_nm=False, tbptd_nm_alpha=1.0, use_xsa=False, qk_mult=1.0):
        out, _, avg_loads = hidden_fwd(params, x, n_passes, loop_beta, pass_gated_cayley, k_train, gdhc_mode=gdhc_mode, use_lora=use_lora, lora_scale=lora_scale, use_head_gate=use_head_gate, use_conv7=use_conv7, swa_window=swa_window, router_biases=router_biases, tbptd_nm=tbptd_nm, tbptd_nm_alpha=tbptd_nm_alpha, use_xsa=use_xsa, qk_mult=qk_mult)
        ce = chunk_ce(out, params["head"], y)
        if kd_mode == "none":
            return ce, avg_loads
        out_p1, _, _ = hidden_fwd(params, x, 1, loop_beta, pass_gated_cayley, k_train, gdhc_mode=gdhc_mode, use_lora=use_lora, lora_scale=lora_scale, use_head_gate=use_head_gate, use_conv7=use_conv7, swa_window=swa_window, router_biases=router_biases, use_xsa=use_xsa, qk_mult=qk_mult)
        sl_kd = (out_p1[:, : min(128, x.shape[1])] @ params["head"].T).astype(jnp.float32)
        tl_kd = jax.lax.stop_gradient((out[:, : min(128, x.shape[1])] @ params["head"].T).astype(jnp.float32))
        ce_p1 = jnp.mean(-jnp.take_along_axis(jax.nn.log_softmax(sl_kd, axis=-1), y[:, : min(128, x.shape[1]), None], axis=-1)[..., 0])
        if kd_mode == "ce_only":
            return ce + 0.1 * ce_p1, avg_loads
        if kd_mode == "full_kl":
            lps = jax.nn.log_softmax(sl_kd, axis=-1)
            lpt = jax.nn.log_softmax(tl_kd, axis=-1)
            kl = jnp.mean(jnp.sum(jnp.exp(lpt) * (lpt - lps), axis=-1))
            return ce + 0.1 * ce_p1 + 0.1 * kl, avg_loads
        if kd_mode == "dtopk64_fwd":
            return ce + 0.1 * ce_p1 + 0.1 * decoupled_topk_kl_jax(sl_kd, tl_kd, topk=64, reverse=False), avg_loads
        return ce + 0.1 * ce_p1 + 0.1 * decoupled_topk_kl_jax(sl_kd, tl_kd, topk=64, reverse=True), avg_loads

    def orth_update(g, steps=4, polar_express=False, fp32_orth=False, s8_orth=False):
        if g.ndim < 2:
            return g
        trans = g.shape[-2] > g.shape[-1]
        if s8_orth:
            xf = g.astype(jnp.float32)
            if trans:
                xf = jnp.swapaxes(xf, -1, -2)
            frob = jnp.maximum(jnp.linalg.norm(xf, axis=(-2, -1), keepdims=True), 1e-7)
            x0 = xf / frob
            A = x0 @ jnp.swapaxes(x0, -1, -2)
            B = A @ A
            s8 = jnp.power(jnp.maximum(jnp.sum(B * B, axis=(-2, -1), keepdims=True), 1e-30), 0.125)
            alpha = jnp.minimum(1.0 / (1.01 * s8), 1e6)
            coeffs = [
                (8.2051, -22.9019, 16.4607),
                (4.0664, -2.8612, 0.5184),
                (3.9096, -2.8234, 0.5250),
                (3.2856, -2.4153, 0.4853),
                (2.2779, -1.6198, 0.3985),
            ]
            a0, b0, c0 = coeffs[0]
            x = ((a0 * alpha) * x0 + ((b0 * (alpha ** 3)) * A + (c0 * (alpha ** 5)) * B) @ x0).astype(jnp.bfloat16)
            for a, b, c in coeffs[1:steps]:
                A_bf = x @ jnp.swapaxes(x, -1, -2)
                x = a * x + (b * A_bf + c * (A_bf @ A_bf)) @ x
            x = jnp.swapaxes(x, -1, -2) if trans else x
            return x.astype(g.dtype)
        x = g.astype(jnp.float32 if fp32_orth else jnp.bfloat16)
        if trans:
            x = jnp.swapaxes(x, -1, -2)
        denom = (jnp.linalg.norm(x, axis=(-2, -1), keepdims=True) * (1.01 if fp32_orth else 1.0)) + 1e-7
        x = x / denom
        coeffs = [(8.2872, -23.5958, 17.3003), (4.1070, -2.9478, 0.5448), (3.9486, -2.9089, 0.5518), (3.3184, -2.4884, 0.5100), (2.3006, -1.6689, 0.4188)] if polar_express else [(3.4445, -4.7750, 2.0315)] * steps
        for a, b, c in coeffs[:steps]:
            A = x @ jnp.swapaxes(x, -1, -2)
            x = a * x + (b * A + c * (A @ A)) @ x
        x = jnp.swapaxes(x, -1, -2) if trans else x
        return x.astype(g.dtype)

    def run_arm(
        name: str, tr_data: np.ndarray, val_sets: dict[str, np.ndarray], *,
        switch_frac=0.5, muon_lr=0.015, ssbr_eta=2e-3, adaptive_ssbr=True,
        ns_steps=4, polar_express=False, fp32_orth=False, s8_orth=False, cautious_muon=False, qk_clip_cap=0.0,
        loop_beta=1.0, pass_gated_cayley=False, stochastic_k=False,
        gdhc_mode="none", rb_mode="none", rb_lr=2e-4, lora_rank=0,
        use_head_gate=False, use_conv7=False, swa_window=0, kd_mode="none",
        tbptd_mode="none", use_xsa=False, qk_mult=1.0, hyperball_muon=False,
    ):
        use_gdhc = (gdhc_mode != "none")
        use_lora = (lora_rank > 0)
        lora_scale = 1.0 / max(1, lora_rank)
        params = init_params(42, lora_rank=lora_rank, use_gdhc=use_gdhc, use_head_gate=use_head_gate, use_conv7=use_conv7)
        def is_muon_key(ps: str, pv) -> bool:
            if pv.ndim < 2:
                return False
            for skip in ("emb", "head", "cayley", "mhc_", "gdhc_", "la_", "lb_", "o_gate", "conv_dw", "router"):
                if skip in ps:
                    return False
            return True

        init_norms = jax.tree_util.tree_map(lambda v: jnp.maximum(jnp.linalg.norm(v.astype(jnp.float32)), 1e-6), params)
        muon_m = jax.tree_util.tree_map_with_path(
            lambda p, v: jnp.zeros_like(v) if is_muon_key("/".join(str(x) for x in p), v) else jnp.zeros((), dtype=jnp.bfloat16),
            params,
        )
        adam_m = jax.tree_util.tree_map_with_path(
            lambda p, v: jnp.zeros((), dtype=jnp.float32) if is_muon_key("/".join(str(x) for x in p), v) else jnp.zeros_like(v, dtype=jnp.float32),
            params,
        )
        adam_v = jax.tree_util.tree_map_with_path(
            lambda p, v: jnp.zeros((), dtype=jnp.float32) if is_muon_key("/".join(str(x) for x in p), v) else jnp.zeros_like(v, dtype=jnp.float32),
            params,
        )
        rb_state = [jnp.zeros((cfg.n_experts,), dtype=jnp.float32) for _ in range(cfg.n_layers)]
        rv_state = [jnp.zeros((cfg.n_experts,), dtype=jnp.float32) for _ in range(cfg.n_layers)]

        def single_step_core(p, mm, am, av, rbs, rvs, x, y, step_i, n_passes: int):
            use_tbptd = (tbptd_mode != "none") and (n_passes >= 2)
            use_tbptd_nm = (tbptd_mode == "joint_nm_ramp") and (n_passes >= 2)
            nm_alpha = jnp.minimum(1.0, (step_i + 1.0) / 200.0) if use_tbptd_nm else 0.0
            (loss, avg_loads), grads = jax.value_and_grad(loss_fn, argnums=0, has_aux=True)(
                p, x, y, n_passes, loop_beta, pass_gated_cayley, 2,
                gdhc_mode, use_lora, lora_scale, use_head_gate, use_conv7, swa_window,
                (rbs if rb_mode != "none" else None), kd_mode, use_tbptd, nm_alpha,
                use_xsa, qk_mult,
            )
            gnorm = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)))
            clip = jnp.minimum(1.0, 1.0 / (gnorm + 1e-6))
            grads = jax.tree_util.tree_map(lambda g: g * clip.astype(g.dtype), grads)
            lr_s = jnp.minimum(1.0, (step_i + 1.0) / 25.0)
            def upd(path, pv, gv, mv, amv, avv, r0):
                ps = "/".join(str(z) for z in path)
                if is_muon_key(ps, pv):
                    nm = (0.95 * mv.astype(jnp.float32) + gv.astype(jnp.float32)).astype(mv.dtype)
                    u = orth_update(gv.astype(pv.dtype) + 0.95 * nm, steps=ns_steps, polar_express=polar_express, fp32_orth=fp32_orth, s8_orth=s8_orth)
                    if cautious_muon:
                        mask = (u.astype(jnp.float32) * gv.astype(jnp.float32) > 0).astype(pv.dtype)
                        u = u * mask
                    if hyperball_muon:
                        u_f = u.astype(jnp.float32)
                        u_dir = u_f / (jnp.linalg.norm(u_f) + 1e-7)
                        npv_f = pv.astype(jnp.float32) - (muon_lr * lr_s * r0) * u_dir
                        npv = (npv_f * (r0 / jnp.maximum(jnp.linalg.norm(npv_f), 1e-6))).astype(pv.dtype)
                    else:
                        damp = (ssbr_eta / (1.0 + gnorm)) if adaptive_ssbr else ssbr_eta
                        npv = (pv.astype(jnp.float32) * (1.0 - muon_lr * lr_s * (0.005 + damp)) - (muon_lr * lr_s) * u.astype(jnp.float32)).astype(pv.dtype)
                    if qk_clip_cap > 0.0 and ("['q']" in ps or "['k']" in ps):
                        rms = jnp.sqrt(jnp.mean(npv.astype(jnp.float32) ** 2) + 1e-8)
                        sc = jnp.minimum(1.0, qk_clip_cap / rms)
                        npv = (npv.astype(jnp.float32) * sc.astype(jnp.float32)).astype(pv.dtype)
                    return npv.astype(pv.dtype), nm.astype(mv.dtype), amv.astype(amv.dtype), avv.astype(avv.dtype)
                nam = (0.9 * amv.astype(jnp.float32) + 0.1 * gv.astype(jnp.float32)).astype(amv.dtype)
                nav = (0.99 * avv.astype(jnp.float32) + 0.01 * (gv.astype(jnp.float32) ** 2)).astype(avv.dtype)
                npv = (pv.astype(jnp.float32) - (3e-4 * lr_s) * nam.astype(jnp.float32) / (jnp.sqrt(nav.astype(jnp.float32)) + 1e-8)).astype(pv.dtype)
                return npv.astype(pv.dtype), mv.astype(mv.dtype), nam.astype(amv.dtype), nav.astype(avv.dtype)
            flat_p, td = jax.tree_util.tree_flatten_with_path(p)
            res = [upd(pp, pv, gv, mv, amv, avv, r0) for (pp, pv), gv, mv, amv, avv, r0 in zip(flat_p, jax.tree_util.tree_leaves(grads), jax.tree_util.tree_leaves(mm), jax.tree_util.tree_leaves(am), jax.tree_util.tree_leaves(av), jax.tree_util.tree_leaves(init_norms))]
            new_rbs, new_rvs = rbs, rvs
            if rb_mode != "none":
                target = 1.0 / float(cfg.n_experts)
                new_rbs, new_rvs = [], []
                for bi in range(cfg.n_layers):
                    err = target - jax.lax.stop_gradient(avg_loads[bi])
                    if rb_mode == "sign":
                        new_rbs.append(jnp.clip(rbs[bi].astype(jnp.float32) + rb_lr * jnp.sign(err), -1.0, 1.0).astype(rbs[bi].dtype))
                        new_rvs.append(rvs[bi].astype(rvs[bi].dtype))
                    else:
                        nv = (0.9 * rvs[bi].astype(jnp.float32) + 0.1 * jnp.tanh(err * float(cfg.n_experts) * 2.0)).astype(rvs[bi].dtype)
                        new_rbs.append(jnp.clip(rbs[bi].astype(jnp.float32) + rb_lr * nv.astype(jnp.float32), -1.0, 1.0).astype(rbs[bi].dtype))
                        new_rvs.append(nv)
            new_p = jax.tree_util.tree_map(lambda o, i: o.astype(i.dtype), jax.tree_util.tree_unflatten(td, [r[0] for r in res]), p)
            new_mm = jax.tree_util.tree_map(lambda o, i: o.astype(i.dtype), jax.tree_util.tree_unflatten(td, [r[1] for r in res]), mm)
            new_am = jax.tree_util.tree_map(lambda o, i: o.astype(i.dtype), jax.tree_util.tree_unflatten(td, [r[2] for r in res]), am)
            new_av = jax.tree_util.tree_map(lambda o, i: o.astype(i.dtype), jax.tree_util.tree_unflatten(td, [r[3] for r in res]), av)
            new_rbs = [o.astype(i.dtype) for o, i in zip(new_rbs, rbs)]
            new_rvs = [o.astype(i.dtype) for o, i in zip(new_rvs, rvs)]
            return new_p, new_mm, new_am, new_av, new_rbs, new_rvs, loss, avg_loads

        def make_step_fn(n_passes: int):
            @jax.jit(donate_argnums=(0, 1, 2, 3, 4, 5))
            def step_fn(p, mm, am, av, rbs, rvs, x, y, step_i):
                return single_step_core(p, mm, am, av, rbs, rvs, x, y, step_i, n_passes)
            return step_fn

        bs = 4 if args.self_test else 16
        tr_mod = max(1, len(tr_data) - bs)
        tr_seq_w = tr_data.shape[1]

        def make_scan_fn(n_passes: int, scan_k: int = 10):
            @jax.jit(donate_argnums=(0, 1, 2, 3, 4, 5))
            def scan_fn(p, mm, am, av, rbs, rvs, tr_dev, start_step):
                def body(carry, k_off):
                    pc, mmc, amc, avc, rbsc, rvsc = carry
                    s_cur = start_step + k_off
                    idx = (s_cur * bs) % tr_mod
                    batch = jax.lax.dynamic_slice(tr_dev, (idx, 0), (bs, tr_seq_w))
                    np, nmm, nam, nav, nrbs, nrvs, loss_v, loads_v = single_step_core(
                        pc, mmc, amc, avc, rbsc, rvsc, batch[:, :-1], batch[:, 1:], s_cur, n_passes
                    )
                    return (np, nmm, nam, nav, nrbs, nrvs), (loss_v, loads_v)
                carry_out, (losses, loads_seq) = jax.lax.scan(body, (p, mm, am, av, rbs, rvs), jnp.arange(scan_k))
                return (*carry_out, losses[-1], [l[-1] for l in loads_seq])
            return scan_fn

        step_fns = {1: make_step_fn(1), 2: make_step_fn(2)}
        if stochastic_k:
            step_fns[3] = make_step_fn(3)
        scan_k = 10
        scan_fns = {1: make_scan_fn(1, scan_k), 2: make_scan_fn(2, scan_k)}

        @jax.jit(static_argnums=(4,))
        def eval_out_fn(p, rbs, x, y, k_eval):
            out, h_full, _ = hidden_fwd(
                p, x, k_eval, loop_beta, pass_gated_cayley, 2,
                gdhc_mode, use_lora, lora_scale, use_head_gate, use_conv7, swa_window,
                (rbs if rb_mode != "none" else None), False, 1.0, use_xsa, qk_mult,
            )
            ce = chunk_ce(out, p["head"], y)
            cm_last = jnp.mean(jnp.linalg.norm(jnp.mean(h_full.astype(jnp.float32), axis=2), axis=-1))
            cm_first = jnp.mean(jnp.linalg.norm(p["emb"][x].astype(jnp.float32) / 4.0, axis=-1))
            arg = jnp.argmax(out[:, : min(128, x.shape[1])] @ p["head"].T, axis=-1)
            return ce, cm_last / jnp.maximum(cm_first, 1e-6), arg

        tr_dev = jax.device_put(jnp.asarray(tr_data))
        budget = 4.0 if args.self_test else float(args.budget_s)
        max_steps = 3 if args.self_test else int(args.max_steps)
        t0 = time.time()
        step = 0
        last_loads = None
        while (time.time() - t0) < budget and (max_steps <= 0 or step < max_steps):
            el = time.time() - t0
            if stochastic_k:
                k_cur = (step % 3) + 1
            elif kd_mode != "none":
                k_cur = 2
            elif tbptd_mode != "none":
                k_cur = 1 if (step % 20) < 7 else 2
            elif max_steps > 0:
                k_cur = 1 if step < int(switch_frac * max_steps) else 2
            else:
                k_cur = 1 if el < (switch_frac * budget) else 2
            if not args.self_test and not stochastic_k and tbptd_mode == "none" and kd_mode == "none":
                sw_step = int(switch_frac * max_steps) if max_steps > 0 else -1
                can_scan = (max_steps <= 0 or step + scan_k <= max_steps) and (sw_step < 0 or step >= sw_step or step + scan_k <= sw_step)
                if can_scan and k_cur in scan_fns:
                    params, muon_m, adam_m, adam_v, rb_state, rv_state, loss_v, last_loads = scan_fns[k_cur](
                        params, muon_m, adam_m, adam_v, rb_state, rv_state, tr_dev, step
                    )
                    step += scan_k
                    if step == scan_k or step % 50 == 0:
                        log(f"arm={name} step={step} k={k_cur} loss={float(loss_v):.4f} elapsed={time.time()-t0:.1f}s")
                    continue
            i = (step * bs) % tr_mod
            batch = jax.lax.dynamic_slice(tr_dev, (i, 0), (bs, tr_seq_w))
            params, muon_m, adam_m, adam_v, rb_state, rv_state, loss_v, last_loads = step_fns[k_cur](
                params, muon_m, adam_m, adam_v, rb_state, rv_state,
                batch[:, :-1], batch[:, 1:], step,
            )
            step += 1
            if step == 1 or step % 50 == 0:
                log(f"arm={name} step={step} k={k_cur} loss={float(loss_v):.4f} elapsed={time.time()-t0:.1f}s")
            if args.self_test and step >= 3:
                break

        row = {
            "name": name,
            "steps_done": step,
            "elapsed_s": round(time.time() - t0, 2),
            "tokens_seen": step * bs * cfg.seq_len,
            "train_seqs": int(len(tr_data)),
            "epochs_seen": round((step * bs) / max(1, len(tr_data)), 3),
        }
        if last_loads is not None and rb_mode != "none":
            loads_np = np.stack([np.asarray(lb) for lb in last_loads], axis=0)
            p_safe = np.clip(loads_np, 1e-8, 1.0)
            ent = -np.sum(p_safe * np.log(p_safe), axis=-1) / math.log(float(cfg.n_experts))
            row["router_ent"] = round(float(np.mean(ent)), 4)
            row["router_max_skew"] = round(float(np.mean(np.max(loads_np, axis=-1) * float(cfg.n_experts))), 4)
            rb_np = np.stack([np.asarray(rb) for rb in rb_state], axis=0)
            row["rb_var"] = round(float(np.var(rb_np)), 6)
        has_nan = False
        for vname, vdata in val_sets.items():
            n_vb = 1 if args.self_test else min(32, max(1, len(vdata) // bs))
            max_p = 6 if args.suite in ("k1k2_switch_sweep", "pass_extrap_reg", "zamba_per_pass_lora_pretrain", "huginn_tbptd_v2_vs_full_k2", "pe_s8_cautious_extrap", "marin_hyperball_xsa_tpu", "smebu_qk_mult_anneal_tpu", "v0_pass_xsa_wavelet_tpu", "lcmhc_preorth_cfpcs_tpu", "mochi_sconv_xsa_qk166_tpu", "mochi_hyperball_smebu_beta085_tpu") else 4
            pfx = "" if vname == "val" else f"{vname}_"
            vl_acc: dict[int, list[float]] = {p_eval: [] for p_eval in range(1, max_p + 1)}
            cm_acc: list[float] = []
            ag12_acc: list[float] = []
            ag13_acc: list[float] = []
            for vbi in range(n_vb):
                vb = vdata[vbi * bs : min((vbi + 1) * bs, len(vdata))]
                if len(vb) == 0:
                    continue
                vx, vy = jnp.asarray(vb[:, :-1]), jnp.asarray(vb[:, 1:])
                args_by_p = {}
                for p_eval in range(1, max_p + 1):
                    vl_j, cm_ratio, arg_p = eval_out_fn(params, rb_state, vx, vy, p_eval)
                    vl = float(vl_j)
                    if math.isnan(vl) or math.isinf(vl):
                        has_nan = True
                    else:
                        vl_acc[p_eval].append(vl)
                    if p_eval == 2 and gdhc_mode != "none":
                        cm_acc.append(float(cm_ratio))
                    if p_eval in (1, 2, 3):
                        args_by_p[p_eval] = arg_p
                if 1 in args_by_p and 2 in args_by_p:
                    ag12_acc.append(float(jnp.mean((args_by_p[1] == args_by_p[2]).astype(jnp.float32))))
                if 1 in args_by_p and 3 in args_by_p:
                    ag13_acc.append(float(jnp.mean((args_by_p[1] == args_by_p[3]).astype(jnp.float32))))
            for p_eval in range(1, max_p + 1):
                vals = vl_acc[p_eval]
                row[f"{pfx}val_loss_p{p_eval}"] = None if not vals else round(sum(vals) / len(vals), 4)
            if cm_acc:
                row[f"{pfx}common_mode_ratio"] = round(sum(cm_acc) / len(cm_acc), 3)
            if ag12_acc:
                row[f"{pfx}agree_p1_p2"] = round(sum(ag12_acc) / len(ag12_acc), 4)
            if ag13_acc:
                row[f"{pfx}agree_p1_p3"] = round(sum(ag13_acc) / len(ag13_acc), 4)
        row["has_nan"] = has_nan
        log(f"DONE {json.dumps(row)}")
        return row

    tr_s, val_s = data_map[stable_key]
    arms_out = []
    if args.suite == "k1k2_switch_sweep":
        for sf in (0.0, 0.35, 0.50, 0.70):
            arms_out.append(run_arm(f"switch_{sf:.2f}", tr_s, {"val": val_s}, switch_frac=sf))
    elif args.suite == "ssbr_lr_sweep":
        for nm, lr, eta, ad in [("base_no_ssbr", 0.015, 0.0, False), ("ssbr_015_2e3", 0.015, 2e-3, True), ("ssbr_020_2e3", 0.020, 2e-3, True), ("ssbr_015_4e3", 0.015, 4e-3, True)]:
            arms_out.append(run_arm(nm, tr_s, {"val": val_s}, muon_lr=lr, ssbr_eta=eta, adaptive_ssbr=ad))
    elif args.suite == "pass_extrap_reg":
        arms_out.append(run_arm("k1k2_base", tr_s, {"val": val_s}))
        arms_out.append(run_arm("stochastic_k123", tr_s, {"val": val_s}, stochastic_k=True))
        arms_out.append(run_arm("loop_beta_085", tr_s, {"val": val_s}, loop_beta=0.85))
        arms_out.append(run_arm("cayley_pass_gated", tr_s, {"val": val_s}, pass_gated_cayley=True))
    elif args.suite == "v3_anneal_mix":
        tr_a, val_a = data_map[anneal_key]
        n_m = min(len(tr_s), len(tr_a))
        tr_mix = np.empty((n_m, tr_s.shape[1]), dtype=np.int32)
        tr_mix[0::2] = tr_s[:n_m][0::2]
        tr_mix[1::2] = tr_a[:n_m][1::2]
        vsets = {"stable": val_s, "anneal": val_a}
        arms_out.append(run_arm("stable_only", tr_s, vsets))
        arms_out.append(run_arm("anneal_only", tr_a, vsets))
        arms_out.append(run_arm("mix_50_50", tr_mix, vsets))
    elif args.suite == "muon_ns_steps_sweep":
        for nm, ns, pe in [("ns_3", 3, False), ("ns_4", 4, False), ("ns_5", 5, False), ("polar_express_5", 5, True)]:
            arms_out.append(run_arm(nm, tr_s, {"val": val_s}, ns_steps=ns, polar_express=pe))
    elif args.suite == "gdhc_residual_retention":
        arms_out.append(run_arm("xhc_base", tr_s, {"val": val_s}, gdhc_mode="none"))
        arms_out.append(run_arm("gdhc_decay_only", tr_s, {"val": val_s}, gdhc_mode="decay"))
        arms_out.append(run_arm("gdhc_decay_erasure", tr_s, {"val": val_s}, gdhc_mode="decay_erase"))
        arms_out.append(run_arm("gdhc_decay_erasure_cayley", tr_s, {"val": val_s}, gdhc_mode="decay_erase", pass_gated_cayley=True))
    elif args.suite == "smebu_router_balancing":
        arms_out.append(run_arm("no_bias_base", tr_s, {"val": val_s}, rb_mode="none"))
        arms_out.append(run_arm("auxfree_sign_2e4", tr_s, {"val": val_s}, rb_mode="sign", rb_lr=2e-4))
        arms_out.append(run_arm("arcee_smebu_2e4", tr_s, {"val": val_s}, rb_mode="smebu", rb_lr=2e-4))
        arms_out.append(run_arm("arcee_smebu_5e4", tr_s, {"val": val_s}, rb_mode="smebu", rb_lr=5e-4))
    elif args.suite == "zamba_per_pass_lora_pretrain":
        arms_out.append(run_arm("shared_core_base", tr_s, {"val": val_s}, lora_rank=0))
        arms_out.append(run_arm("zamba_per_pass_r8", tr_s, {"val": val_s}, lora_rank=8))
        arms_out.append(run_arm("zamba_per_pass_r16", tr_s, {"val": val_s}, lora_rank=16))
        arms_out.append(run_arm("zamba_r16_plus_stochk", tr_s, {"val": val_s}, lora_rank=16, stochastic_k=True))
    elif args.suite == "muon_ns3_stabilized_pe":
        arms_out.append(run_arm("ns_3_base", tr_s, {"val": val_s}, ns_steps=3))
        arms_out.append(run_arm("ns_3_cautious", tr_s, {"val": val_s}, ns_steps=3, cautious_muon=True))
        arms_out.append(run_arm("pe_4_fp32_cautious", tr_s, {"val": val_s}, ns_steps=4, polar_express=True, fp32_orth=True, cautious_muon=True))
        arms_out.append(run_arm("ns_3_qkclip_muon", tr_s, {"val": val_s}, ns_steps=3, qk_clip_cap=0.05))
    elif args.suite == "liquid_tri_hybrid_swa_conv":
        arms_out.append(run_arm("gqa_base", tr_s, {"val": val_s}))
        arms_out.append(run_arm("lfm3_head_gate", tr_s, {"val": val_s}, use_head_gate=True))
        arms_out.append(run_arm("lfm3_conv7_gate", tr_s, {"val": val_s}, use_head_gate=True, use_conv7=True))
        arms_out.append(run_arm("tri_hybrid_conv7_swa128_global", tr_s, {"val": val_s}, use_head_gate=True, use_conv7=True, swa_window=128))
    elif args.suite == "opd_topk_self_distill_pretrain":
        arms_out.append(run_arm("no_self_kd", tr_s, {"val": val_s}, kd_mode="ce_only"))
        arms_out.append(run_arm("full_kl_010", tr_s, {"val": val_s}, kd_mode="full_kl"))
        arms_out.append(run_arm("decoupled_top64_fwd_010", tr_s, {"val": val_s}, kd_mode="dtopk64_fwd"))
        arms_out.append(run_arm("decoupled_top64_rev_010", tr_s, {"val": val_s}, kd_mode="dtopk64_rev"))
    elif args.suite == "pe_mixed5_s8_vs_frob":
        arms_out.append(run_arm("pe_bf16_4_base", tr_s, {"val": val_s}, ns_steps=4, polar_express=True))
        arms_out.append(run_arm("pe_mixed5_frob", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, fp32_orth=True))
        arms_out.append(run_arm("pe_mixed5_s8", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True))
        arms_out.append(run_arm("pe_mixed5_s8_cautious", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True))
    elif args.suite == "huginn_tbptd_v2_vs_full_k2":
        arms_out.append(run_arm("k1_only", tr_s, {"val": val_s}, switch_frac=1.0))
        arms_out.append(run_arm("full_k2_35_65", tr_s, {"val": val_s}, switch_frac=0.35))
        arms_out.append(run_arm("tbptd_raw_35_65", tr_s, {"val": val_s}, tbptd_mode="raw"))
        arms_out.append(run_arm("tbptd_joint_nm_ramp", tr_s, {"val": val_s}, tbptd_mode="joint_nm_ramp"))
    elif args.suite == "pe_s8_cautious_combo":
        arms_out.append(run_arm("base_s8_cautious", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True))
        arms_out.append(run_arm("s8_cautious_headgate", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True))
        arms_out.append(run_arm("s8_cautious_headgate_smebu", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, rb_mode="smebu", rb_lr=2e-4))
        arms_out.append(run_arm("s8_cautious_headgate_smebu_lr020", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, rb_mode="smebu", rb_lr=2e-4, muon_lr=0.020))
    elif args.suite == "pe_s8_cautious_extrap":
        arms_out.append(run_arm("s8_hg_base_k2", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True))
        arms_out.append(run_arm("s8_hg_stochk", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, stochastic_k=True))
        arms_out.append(run_arm("s8_hg_loopbeta085", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, loop_beta=0.85))
        arms_out.append(run_arm("s8_hg_cayley_gdhc", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, pass_gated_cayley=True, gdhc_mode="decay_erase"))
    elif args.suite == "pe_s8_cautious_best_stack":
        arms_out.append(run_arm("s8_hg_base", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True))
        arms_out.append(run_arm("s8_hg_beta085_smebu1e4", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, loop_beta=0.85, rb_mode="smebu", rb_lr=1e-4))
        arms_out.append(run_arm("s8_hg_stochk_smebu1e4", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, stochastic_k=True, rb_mode="smebu", rb_lr=1e-4))
        arms_out.append(run_arm("s8_hg_beta090_zamba8", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, loop_beta=0.90, lora_rank=8))
    elif args.suite == "marin_hyperball_xsa_tpu":
        arms_out.append(run_arm("s8_hg_base", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True))
        arms_out.append(run_arm("s8_hg_hyperball_muonh", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True))
        arms_out.append(run_arm("s8_hg_xsa", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, use_xsa=True))
        arms_out.append(run_arm("s8_hg_muonh_xsa_stochk", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True, use_xsa=True, stochastic_k=True))
    elif args.suite == "smebu_qk_mult_anneal_tpu":
        arms_out.append(run_arm("s8_hg_base", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True))
        arms_out.append(run_arm("s8_hg_qk166", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, qk_mult=1.66))
        arms_out.append(run_arm("s8_hg_muonh_smebu1e4", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True, rb_mode="smebu", rb_lr=1e-4))
        arms_out.append(run_arm("s8_hg_muonh_xsa_beta085", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True, use_xsa=True, loop_beta=0.85))
    elif args.suite == "v0_pass_xsa_wavelet_tpu":
        arms_out.append(run_arm("s8_hg_base", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True))
        arms_out.append(run_arm("s8_hg_conv7", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, use_conv7=True))
        arms_out.append(run_arm("s8_hg_xsa_conv7", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, use_xsa=True, use_conv7=True))
        arms_out.append(run_arm("s8_hg_xsa_conv7_qk166", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, use_xsa=True, use_conv7=True, qk_mult=1.66))
    elif args.suite == "lcmhc_preorth_cfpcs_tpu":
        arms_out.append(run_arm("s8_hg_base", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True))
        arms_out.append(run_arm("s8_hg_cayley_gdhc", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, pass_gated_cayley=True, gdhc_mode="decay_erase"))
        arms_out.append(run_arm("s8_hg_muonh_cayley_gdhc", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True, pass_gated_cayley=True, gdhc_mode="decay_erase"))
        arms_out.append(run_arm("s8_hg_muonh_cayley_gdhc_smebu", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True, pass_gated_cayley=True, gdhc_mode="decay_erase", rb_mode="smebu", rb_lr=1e-4))
    elif args.suite == "mochi_sconv_xsa_qk166_tpu":
        arms_out.append(run_arm("s8_hg_base", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True))
        arms_out.append(run_arm("s8_hg_xsa_qk166", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, use_xsa=True, qk_mult=1.66))
        arms_out.append(run_arm("s8_hg_conv7_xsa_qk166", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, use_conv7=True, use_xsa=True, qk_mult=1.66))
        arms_out.append(run_arm("s8_hg_muonh_conv7_xsa_qk166", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True, use_conv7=True, use_xsa=True, qk_mult=1.66))
    elif args.suite == "mochi_hyperball_smebu_beta085_tpu":
        arms_out.append(run_arm("s8_hg_base", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True))
        arms_out.append(run_arm("s8_hg_muonh_qk166", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True, qk_mult=1.66))
        arms_out.append(run_arm("s8_hg_muonh_qk166_smebu", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True, qk_mult=1.66, rb_mode="smebu", rb_lr=1e-4))
        arms_out.append(run_arm("s8_hg_muonh_qk166_smebu_beta085", tr_s, {"val": val_s}, ns_steps=5, polar_express=True, s8_orth=True, cautious_muon=True, use_head_gate=True, hyperball_muon=True, qk_mult=1.66, rb_mode="smebu", rb_lr=1e-4, loop_beta=0.85))

    res = {"experiment": args.job_id, "suite": args.suite, "arms": arms_out}
    Path("results.json").write_text(json.dumps(res, indent=2))
    if not args.self_test:
        try:
            from huggingface_hub import HfApi
            tok = os.environ.get("HF_TOKEN") or None
            if tok:
                HfApi(token=tok).upload_file(
                    path_or_fileobj="results.json",
                    path_in_repo=f"aurelius_zero/tpu_foundry/{args.job_id}.json",
                    repo_id=args.hf_repo,
                    repo_type="dataset",
                )
        except Exception as e:
            log(f"HF upload warn: {e}")
    print("RESULT_JSON:" + json.dumps(res), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="k1k2_switch_sweep", choices=[
        "k1k2_switch_sweep", "ssbr_lr_sweep", "pass_extrap_reg", "v3_anneal_mix", "muon_ns_steps_sweep",
        "gdhc_residual_retention", "smebu_router_balancing", "zamba_per_pass_lora_pretrain",
        "muon_ns3_stabilized_pe", "liquid_tri_hybrid_swa_conv", "opd_topk_self_distill_pretrain",
        "pe_mixed5_s8_vs_frob", "huginn_tbptd_v2_vs_full_k2",
        "pe_s8_cautious_combo", "pe_s8_cautious_extrap", "pe_s8_cautious_best_stack",
        "marin_hyperball_xsa_tpu", "smebu_qk_mult_anneal_tpu",
        "v0_pass_xsa_wavelet_tpu", "lcmhc_preorth_cfpcs_tpu",
        "mochi_sconv_xsa_qk166_tpu", "mochi_hyperball_smebu_beta085_tpu",
    ])
    ap.add_argument("--job-id", default="colab_tpu_foundry")
    ap.add_argument("--budget-s", type=float, default=540.0)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--hf-repo", default="Aurelien33/aurelius-k4pool-private")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    run_foundry(args)


if __name__ == "__main__":
    main()
