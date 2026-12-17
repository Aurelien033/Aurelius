#!/usr/bin/env python3
"""8-chip JAX/XLA AureliusZeroLM (zero-4b-a1b-loop2) TPU trainer.
Exact safetensors key-for-key compatibility with train_4b_a1b.py & diloco_merge.py."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


@dataclass
class TPUModelConfig:
    d: int = 2048
    n_layers: int = 20
    n_heads: int = 16
    n_kv: int = 4
    n_experts: int = 23
    top_k: int = 1
    h_exp: int = 1024
    vocab_size: int = 32768
    seq_len: int = 2048
    chunk_size: int = 32
    use_xhc: bool = True
    shared_expert: bool = True
    loop_prelude: int = 4
    loop_core: int = 12
    loop_passes: int = 2
    attn_sink: bool = False
    swiglu_clamp: float = 0.0


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rmsnorm(x, w, eps=1e-6):
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv).astype(x.dtype) * w.astype(x.dtype)


def apply_rotary_emb(x, cos, sin):
    cos = cos.astype(x.dtype)
    sin = sin.astype(x.dtype)
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def causal_self_attn(x, p, cos, sin, nh, nkv, hd):
    B, T, _ = x.shape
    q = rmsnorm((x @ p["q.weight"].T).reshape(B, T, nh, hd), p["qn.w"])
    k = rmsnorm((x @ p["k.weight"].T).reshape(B, T, nkv, hd), p["kn.w"])
    v = (x @ p["v.weight"].T).reshape(B, T, nkv, hd)
    q = jnp.transpose(apply_rotary_emb(jnp.transpose(q, (0, 2, 1, 3)), cos[:, :, :T, :], sin[:, :, :T, :]), (0, 2, 1, 3))
    k = jnp.transpose(apply_rotary_emb(jnp.transpose(k, (0, 2, 1, 3)), cos[:, :, :T, :], sin[:, :, :T, :]), (0, 2, 1, 3))
    if "sinks" in p:
        rep = nh // nkv
        k_r = jnp.repeat(k, rep, axis=2)
        v_r = jnp.repeat(v, rep, axis=2)
        qf = jnp.transpose(q, (0, 2, 1, 3)).astype(jnp.float32)
        kf = jnp.transpose(k_r, (0, 2, 1, 3)).astype(jnp.float32)
        vf = jnp.transpose(v_r, (0, 2, 1, 3)).astype(jnp.float32)
        att = (qf @ jnp.swapaxes(kf, -1, -2)) / math.sqrt(hd)
        mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))
        att = jnp.where(mask, att, -1e9)
        s_col = jnp.broadcast_to(p["sinks"].astype(jnp.float32)[None, :, None, None], (B, nh, T, 1))
        w = jax.nn.softmax(jnp.concatenate([s_col, att], axis=-1), axis=-1)[..., 1:]
        out = jnp.transpose((w @ vf).astype(x.dtype), (0, 2, 1, 3))
    elif hasattr(jax.nn, "dot_product_attention"):
        out = jax.nn.dot_product_attention(q.astype(x.dtype), k.astype(x.dtype), v.astype(x.dtype), is_causal=True)
    else:
        rep = nh // nkv
        k = jnp.repeat(k, rep, axis=2)
        v = jnp.repeat(v, rep, axis=2)
        qf = jnp.transpose(q, (0, 2, 1, 3)).astype(jnp.float32)
        kf = jnp.transpose(k, (0, 2, 1, 3)).astype(jnp.float32)
        vf = jnp.transpose(v, (0, 2, 1, 3)).astype(jnp.float32)
        att = (qf @ jnp.swapaxes(kf, -1, -2)) / math.sqrt(hd)
        mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))
        att = jnp.where(mask, att, -1e9)
        w = jax.nn.softmax(att, axis=-1)
        out = jnp.transpose((w @ vf).astype(x.dtype), (0, 2, 1, 3))
    return out.reshape(B, T, nh * hd) @ p["o.weight"].T


def chunk_gdn(x, p, nh, hd, c_size):
    B, T, D = x.shape
    q = (x @ p["q_proj.weight"].T).reshape(B, T, nh, hd).astype(jnp.float32)
    k = (x @ p["k_proj.weight"].T).reshape(B, T, nh, hd).astype(jnp.float32)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-12)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-12)
    q, k = jnp.transpose(q, (0, 2, 1, 3)), jnp.transpose(k, (0, 2, 1, 3))
    v = jnp.transpose((x @ p["v_proj.weight"].T).reshape(B, T, nh, hd).astype(jnp.float32), (0, 2, 1, 3))
    z = jnp.transpose((x @ p["z_proj.weight"].T).reshape(B, T, nh, hd), (0, 2, 1, 3))
    g = jnp.transpose(-jax.nn.softplus((x @ p["a_proj.weight"].T + p["a_proj.bias"]).astype(jnp.float32)), (0, 2, 1))
    beta = jnp.transpose(jax.nn.sigmoid((x @ p["b_proj.weight"].T + p["b_proj.bias"]).astype(jnp.float32)), (0, 2, 1))

    n_chunks = T // c_size
    q_c = q.reshape(B, nh, n_chunks, c_size, hd).transpose(2, 0, 1, 3, 4)
    k_c = k.reshape(B, nh, n_chunks, c_size, hd).transpose(2, 0, 1, 3, 4)
    v_c = v.reshape(B, nh, n_chunks, c_size, hd).transpose(2, 0, 1, 3, 4)
    g_c = g.reshape(B, nh, n_chunks, c_size).transpose(2, 0, 1, 3)
    b_c = beta.reshape(B, nh, n_chunks, c_size).transpose(2, 0, 1, 3)

    eye = jnp.eye(c_size, dtype=jnp.float32)
    tril_m = jnp.tril(jnp.ones((c_size, c_size), dtype=jnp.bool_))
    s_tril = jnp.tril(jnp.ones((c_size, c_size), dtype=jnp.bool_), k=-1)

    def scan_fn(S, elems):
        Q, K, V, gc, bc = elems
        g_cum = jnp.cumsum(gc, axis=-1)
        d_mat = jnp.exp(jnp.minimum(g_cum[..., :, None] - g_cum[..., None, :], 0.0)) * tril_m
        M = jnp.where(s_tril, (K @ jnp.swapaxes(K, -1, -2)) * d_mat * bc[..., None], 0.0)
        rhs = jnp.concatenate([bc[..., None] * V, bc[..., None] * jnp.exp(g_cum)[..., None] * K], axis=-1)
        sol = jax.lax.linalg.triangular_solve(eye + M, rhs, left_side=True, lower=True, unit_diagonal=True)
        V_new = sol[..., :hd] - (sol[..., hd:] @ S)
        out_c = (Q * jnp.exp(g_cum)[..., None]) @ S + ((Q @ jnp.swapaxes(K, -1, -2)) * d_mat) @ V_new
        g_end = g_cum[..., -1:]
        S_next = S * jnp.exp(g_end)[..., None] + jnp.swapaxes(K * jnp.exp(jnp.minimum(g_end - g_cum, 0.0))[..., None], -1, -2) @ V_new
        return S_next, out_c

    S0 = jnp.zeros((B, nh, hd, hd), dtype=jnp.float32)
    _, outs = jax.lax.scan(scan_fn, S0, (q_c, k_c, v_c, g_c, b_c))
    y = jnp.transpose(outs, (1, 2, 0, 3, 4)).reshape(B, nh, T, hd).astype(x.dtype)
    y = rmsnorm(y, p["gn.w"]) * jax.nn.silu(z)
    return jnp.transpose(y, (0, 2, 1, 3)).reshape(B, T, D) @ p["o_proj.weight"].T


def _swiglu_jax(h1, h3, swiglu_clamp: float = 0.0):
    if swiglu_clamp > 0.0:
        return jax.nn.silu(jnp.minimum(h1, swiglu_clamp)) * jnp.clip(h3, -swiglu_clamp, swiglu_clamp)
    return jax.nn.silu(h1) * h3


def aux_free_moe(x, p, router_bias, pass_idx, n_experts, shared_expert, swiglu_clamp: float = 0.0):
    B, T, D = x.shape
    flat = x.reshape(-1, D)
    r_w = p[f"routers.{pass_idx}.weight"]
    probs = jax.nn.softmax((flat @ r_w.T).astype(jnp.float32), axis=-1)
    scores = probs + router_bias[pass_idx][None, :]
    topk_idx = jnp.argmax(scores, axis=-1)
    ar = jnp.arange(flat.shape[0])
    topk_w = probs[ar, topk_idx]
    topk_w = (topk_w / (topk_w + 1e-6)).astype(x.dtype)
    counts = jnp.bincount(topk_idx, length=n_experts).astype(jnp.float32)

    w1, w2, w3 = p["experts.w1"], p["experts.w2"], p["experts.w3"]
    if hasattr(jax.lax, "ragged_dot"):
        order = jnp.argsort(topk_idx)
        inv_order = jnp.argsort(order)
        x_sorted = flat[order]
        gs = jnp.bincount(topk_idx, length=n_experts).astype(jnp.int32)
        h1 = jax.lax.ragged_dot(x_sorted, w1, gs)
        h3 = jax.lax.ragged_dot(x_sorted, w3, gs)
        o_sorted = jax.lax.ragged_dot(_swiglu_jax(h1, h3, swiglu_clamp), w2, gs)
        out = o_sorted[inv_order] * topk_w[:, None]
    else:
        def expert_fn(ei):
            mask = (topk_idx == ei).astype(x.dtype)[:, None]
            xi = flat * mask
            he = _swiglu_jax(xi @ w1[ei], xi @ w3[ei], swiglu_clamp)
            return (he @ w2[ei]) * mask
        out = sum(expert_fn(ei) for ei in range(n_experts)) * topk_w[:, None]

    if shared_expert:
        sh = _swiglu_jax(flat @ p["sw1.weight"].T, flat @ p["sw3.weight"].T, swiglu_clamp) @ p["sw2.weight"].T
        out = out + sh
    return out.reshape(B, T, D), counts


def xhc_read(streams, h_pre):
    return jnp.einsum("n,btnd->btd", h_pre.astype(streams.dtype), streams)


def xhc_write(streams, delta, log_h, h_post):
    M = log_h.astype(jnp.float32)
    for _ in range(3):
        M = M - jax.nn.logsumexp(M, axis=-1, keepdims=True)
        M = M - jax.nn.logsumexp(M, axis=-2, keepdims=True)
    return jnp.einsum("ij,btjd->btid", jnp.exp(M).astype(streams.dtype), streams) + jnp.einsum("n,btd->btnd", h_post.astype(streams.dtype), delta)


def run_block(cfg: TPUModelConfig, bp, router_bias, x, is_attn, n_passes, pass_idx, cos, sin):
    p_idx = min(pass_idx, n_passes - 1)
    if n_passes > 1:
        pe = (bp["pass_gate"].astype(x.dtype) * bp["pass_emb.weight"][p_idx].astype(x.dtype))
        x = x.at[:, :, 0, :].add(pe)
    xin = rmsnorm(xhc_read(x, bp["xhc1.h_pre"]), bp["n1.w"])
    if is_attn:
        my = causal_self_attn(xin, bp["mix"], cos, sin, cfg.n_heads, cfg.n_kv, cfg.d // cfg.n_heads)
    else:
        my = chunk_gdn(xin, bp["mix"], cfg.n_heads, cfg.d // cfg.n_heads, cfg.chunk_size)
    x = xhc_write(x, my, bp["xhc1.log_h"], bp["xhc1.h_post"])
    moe_in = rmsnorm(xhc_read(x, bp["xhc2.h_pre"]), bp["n2.w"])
    moe_out, counts = aux_free_moe(moe_in, bp["moe"], router_bias, p_idx, cfg.n_experts, cfg.shared_expert, cfg.swiglu_clamp)
    x = xhc_write(x, moe_out, bp["xhc2.log_h"], bp["xhc2.h_post"])
    return x, counts


def build_exec_plan(cfg: TPUModelConfig):
    if cfg.loop_core > 0:
        p_end, c_end = cfg.loop_prelude, cfg.loop_prelude + cfg.loop_core
        plan = [(i, 0) for i in range(p_end)]
        for k in range(cfg.loop_passes):
            plan.extend((i, k) for i in range(p_end, c_end))
        plan.extend((i, 0) for i in range(c_end, cfg.n_layers))
        return plan
    return [(i, 0) for i in range(cfg.n_layers)]


def forward_loss(cfg: TPUModelConfig, params, router_biases, idx, targets, cos, sin, chunk_tokens=512):
    h = params["emb.weight"][idx]
    B, T, D = h.shape
    streams = jnp.zeros((B, T, 4, D), dtype=h.dtype).at[:, :, 0, :].set(h)
    counts_acc = [jnp.zeros_like(rb) for rb in router_biases]
    for bi, p_idx in build_exec_plan(cfg):
        is_attn = (bi + 1) % 4 == 0
        in_core = cfg.loop_core > 0 and cfg.loop_prelude <= bi < (cfg.loop_prelude + cfg.loop_core)
        n_p = cfg.loop_passes if in_core else 1
        blk_fn = jax.checkpoint(lambda s, b_p, rb: run_block(cfg, b_p, rb, s, is_attn, n_p, p_idx, cos, sin))
        streams, cnt = blk_fn(streams, params["blocks"][bi], router_biases[bi])
        counts_acc[bi] = counts_acc[bi].at[min(p_idx, n_p - 1)].add(cnt)
    h_out = rmsnorm(streams[:, :, 0, :], params["norm.w"])
    flat_h = h_out.reshape(-1, D)
    flat_t = targets.reshape(-1)
    emb_T = params["emb.weight"].T
    total = flat_h.shape[0]
    ce_sum = jnp.zeros((), dtype=jnp.float32)
    for s in range(0, total, chunk_tokens):
        e = min(total, s + chunk_tokens)
        logits = (flat_h[s:e] @ emb_T).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt_l = logits[jnp.arange(e - s), flat_t[s:e]]
        ce_sum = ce_sum + jnp.sum(lse - tgt_l)
    return ce_sum / total, counts_acc


def newton_schulz_jax(G, steps=3):
    a, b, c = 3.4445, -4.7750, 2.0315
    is_2d = G.ndim == 2
    X = (G[None, ...] if is_2d else G).astype(jnp.bfloat16)
    tr = X.shape[-2] > X.shape[-1]
    if tr:
        X = jnp.swapaxes(X, -1, -2)
    X = X / (jnp.linalg.norm(X, axis=(-2, -1), keepdims=True) + 1e-7)
    for _ in range(steps):
        A = X @ jnp.swapaxes(X, -1, -2)
        X = a * X + (b * A + c * (A @ A)) @ X
    if tr:
        X = jnp.swapaxes(X, -1, -2)
    return X[0] if is_2d else X


def is_muon_key(path_str: str, val) -> bool:
    return val.ndim in (2, 3) and not any(k in path_str for k in ("emb", "head", "router", "pass_", "xhc", "log_h", "h_pre", "h_post", "a_proj", "b_proj", "sinks"))


def load_safetensors_to_tree(path: str, cfg: TPUModelConfig):
    from safetensors import safe_open
    orig_keys = []
    flat = {}
    with safe_open(path, framework="numpy") as f:
        for k in f.keys():
            orig_keys.append(k)
            flat[k.replace("._orig_mod.", ".")] = f.get_tensor(k)
    params = {"emb.weight": jnp.asarray(flat["emb.weight"], dtype=jnp.bfloat16), "norm.w": jnp.asarray(flat["norm.w"], dtype=jnp.float32), "blocks": []}
    router_biases = []
    for i in range(cfg.n_layers):
        pref = f"blocks.{i}."
        bp = {"mix": {}, "moe": {}, "n1.w": jnp.asarray(flat[pref + "n1.w"], dtype=jnp.float32), "n2.w": jnp.asarray(flat[pref + "n2.w"], dtype=jnp.float32)}
        for k, v in flat.items():
            if not k.startswith(pref):
                continue
            sub = k[len(pref):]
            if sub.startswith("mix."):
                dt = jnp.float32 if sub.endswith(".w") else jnp.bfloat16
                bp["mix"][sub[4:]] = jnp.asarray(v, dtype=dt)
            elif sub.startswith("moe.router_bias"):
                router_biases.append(jnp.asarray(v, dtype=jnp.float32))
            elif sub.startswith("moe."):
                bp["moe"][sub[4:]] = jnp.asarray(v, dtype=jnp.bfloat16)
            elif sub.startswith(("xhc1.", "xhc2.", "pass_")):
                dt = jnp.float32 if sub.startswith(("xhc1.", "xhc2.")) else jnp.bfloat16
                bp[sub] = jnp.asarray(v, dtype=dt)
        if cfg.attn_sink and ((i + 1) % 4 == 0) and "sinks" not in bp["mix"]:
            bp["mix"]["sinks"] = jnp.full((cfg.n_heads,), -20.0, dtype=jnp.float32)
        params["blocks"].append(bp)
    return params, router_biases, orig_keys


def save_tree_to_safetensors(path: str, params, router_biases, orig_keys: list[str]):
    from safetensors.numpy import save_file
    canon_np = {"emb.weight": np.asarray(jax.device_get(params["emb.weight"].astype(jnp.bfloat16))), "norm.w": np.asarray(jax.device_get(params["norm.w"].astype(jnp.bfloat16)))}
    for i, bp in enumerate(params["blocks"]):
        pref = f"blocks.{i}."
        canon_np[pref + "n1.w"] = np.asarray(jax.device_get(bp["n1.w"].astype(jnp.bfloat16)))
        canon_np[pref + "n2.w"] = np.asarray(jax.device_get(bp["n2.w"].astype(jnp.bfloat16)))
        canon_np[pref + "moe.router_bias"] = np.asarray(jax.device_get(router_biases[i].astype(jnp.float32)))
        for sk, sv in bp["mix"].items():
            canon_np[pref + "mix." + sk] = np.asarray(jax.device_get(sv.astype(jnp.bfloat16)))
        for sk, sv in bp["moe"].items():
            canon_np[pref + "moe." + sk] = np.asarray(jax.device_get(sv.astype(jnp.bfloat16)))
        for sk, sv in bp.items():
            if sk.startswith(("xhc1.", "xhc2.", "pass_")):
                canon_np[pref + sk] = np.asarray(jax.device_get(sv.astype(jnp.bfloat16)))
    out_sd = {ok: canon_np[ok.replace("._orig_mod.", ".")] for ok in orig_keys}
    tmp = path + ".tmp"
    save_file(out_sd, tmp)
    os.replace(tmp, path)


def run_self_test():
    cfg = TPUModelConfig(d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32, vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True, shared_expert=True, loop_prelude=1, loop_core=2, loop_passes=2)
    k = jax.random.PRNGKey(0)
    inv_freq = 1.0 / (500000.0 ** (jnp.arange(0, 16, 2, dtype=jnp.float32) / 16))
    freqs = jnp.outer(jnp.arange(32, dtype=jnp.float32), inv_freq)
    cos, sin = jnp.cos(freqs)[None, None, ...].astype(jnp.bfloat16), jnp.sin(freqs)[None, None, ...].astype(jnp.bfloat16)
    # Build tiny params
    params = {"emb.weight": jax.random.normal(k, (256, 64), jnp.bfloat16) * 0.02, "norm.w": jnp.ones((64,), jnp.bfloat16), "blocks": []}
    rbs = []
    for i in range(4):
        is_a = (i + 1) % 4 == 0
        n_p = 2 if 1 <= i < 3 else 1
        mix = {"q.weight": jax.random.normal(k, (64, 64), jnp.bfloat16) * 0.02, "k.weight": jax.random.normal(k, (32, 64), jnp.bfloat16) * 0.02, "v.weight": jax.random.normal(k, (32, 64), jnp.bfloat16) * 0.02, "o.weight": jax.random.normal(k, (64, 64), jnp.bfloat16) * 0.02, "qn.w": jnp.ones((16,), jnp.bfloat16), "kn.w": jnp.ones((16,), jnp.bfloat16)} if is_a else {"q_proj.weight": jax.random.normal(k, (64, 64), jnp.bfloat16) * 0.02, "k_proj.weight": jax.random.normal(k, (64, 64), jnp.bfloat16) * 0.02, "v_proj.weight": jax.random.normal(k, (64, 64), jnp.bfloat16) * 0.02, "z_proj.weight": jax.random.normal(k, (64, 64), jnp.bfloat16) * 0.02, "o_proj.weight": jax.random.normal(k, (64, 64), jnp.bfloat16) * 0.02, "a_proj.weight": jax.random.normal(k, (4, 64), jnp.bfloat16) * 0.02, "a_proj.bias": jnp.zeros((4,), jnp.bfloat16), "b_proj.weight": jax.random.normal(k, (4, 64), jnp.bfloat16) * 0.02, "b_proj.bias": jnp.zeros((4,), jnp.bfloat16), "gn.w": jnp.ones((16,), jnp.bfloat16)}
        moe = {"experts.w1": jax.random.normal(k, (4, 64, 32), jnp.bfloat16) * 0.02, "experts.w2": jax.random.normal(k, (4, 32, 64), jnp.bfloat16) * 0.02, "experts.w3": jax.random.normal(k, (4, 64, 32), jnp.bfloat16) * 0.02, "sw1.weight": jax.random.normal(k, (32, 64), jnp.bfloat16) * 0.02, "sw2.weight": jax.random.normal(k, (64, 32), jnp.bfloat16) * 0.02, "sw3.weight": jax.random.normal(k, (32, 64), jnp.bfloat16) * 0.02}
        for pi in range(n_p):
            moe[f"routers.{pi}.weight"] = jax.random.normal(k, (4, 64), jnp.bfloat16) * 0.02
        bp = {"mix": mix, "moe": moe, "n1.w": jnp.ones((64,), jnp.bfloat16), "n2.w": jnp.ones((64,), jnp.bfloat16), "xhc1.h_pre": jnp.array([1.0, 0.0, 0.0, 0.0], jnp.bfloat16), "xhc1.h_post": jnp.array([1.0, 0.0, 0.0, 0.0], jnp.bfloat16), "xhc1.log_h": jnp.full((4, 4), -6.0, jnp.bfloat16), "xhc2.h_pre": jnp.array([1.0, 0.0, 0.0, 0.0], jnp.bfloat16), "xhc2.h_post": jnp.array([1.0, 0.0, 0.0, 0.0], jnp.bfloat16), "xhc2.log_h": jnp.full((4, 4), -6.0, jnp.bfloat16)}
        if n_p > 1:
            bp["pass_emb.weight"] = jnp.zeros((n_p, 64), jnp.bfloat16)
            bp["pass_gate"] = jnp.zeros((1,), jnp.bfloat16)
        params["blocks"].append(bp)
        rbs.append(jnp.zeros((n_p, 4), jnp.float32))
    x = jax.random.randint(k, (2, 33), 0, 256)
    (loss, _), grads = jax.value_and_grad(forward_loss, argnums=1, has_aux=True)(cfg, params, rbs, x[:, :-1], x[:, 1:], cos, sin, 64)
    assert jnp.isfinite(loss), f"Non-finite loss: {loss}"
    print(json.dumps({"TPU_JAX_SELF_TEST": "PASS", "loss": round(float(loss), 4)}))


def _resolve_input_path(path_str: str, filename_hint: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    # Kaggle mounts datasets at /kaggle/input/<slug> or /kaggle/input/datasets/<owner>/<slug>
    for root in (Path("/kaggle/input"), Path("/kaggle/input/datasets")):
        if root.exists():
            matches = list(root.rglob(filename_hint))
            if matches:
                resolved = matches[0].parent if p.suffix == "" else matches[0]
                print(f"[tpu_jax] Resolved {path_str} -> {resolved}", flush=True)
                return resolved
    raise FileNotFoundError(f"Could not find {path_str} (or {filename_hint} under /kaggle/input)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from-safetensors", default=None)
    ap.add_argument("--shards-dir", default=None)
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--steps", type=int, default=7630)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--int8-muon", action="store_true")
    ap.add_argument("--ns-steps", type=int, default=3)
    ap.add_argument("--max-hours", type=float, default=7.8)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--attn-sink", action="store_true")
    ap.add_argument("--swiglu-clamp", type=float, default=0.0)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    cfg = TPUModelConfig(attn_sink=args.attn_sink, swiglu_clamp=float(args.swiglu_clamp))
    devs = jax.devices()
    print("[tpu_jax] JAX devices:", devs, flush=True)
    if not any(d.platform == "tpu" for d in devs):
        raise RuntimeError(f"No TPU device attached! Got {devs}")
    mesh = Mesh(mesh_utils.create_device_mesh((len(devs),)), ("fsdp",))
    rep_sharding = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("fsdp", None))

    def shard_spec(path, val):
        if val.ndim >= 2:
            for ax, sz in enumerate(val.shape):
                if sz % len(devs) == 0:
                    spec = [None] * val.ndim
                    spec[ax] = "fsdp"
                    return NamedSharding(mesh, P(*spec))
        return rep_sharding

    ckpt_path = _resolve_input_path(args.init_from_safetensors, Path(args.init_from_safetensors).name)
    params, router_biases, orig_keys = load_safetensors_to_tree(str(ckpt_path), cfg)
    params = jax.tree_util.tree_map_with_path(lambda p, v: jax.device_put(v, shard_spec(p, v)), params)
    dummy_scalar = jnp.zeros((), dtype=jnp.bfloat16)
    mb_dtype = jnp.int8 if args.int8_muon else jnp.bfloat16
    muon_bufs = jax.tree_util.tree_map_with_path(lambda p, v: jax.device_put(jnp.zeros_like(v, dtype=mb_dtype), shard_spec(p, v)) if is_muon_key("/".join(str(x) for x in p), v) else jax.device_put(dummy_scalar, rep_sharding), params)
    muon_scales = jax.tree_util.tree_map_with_path(lambda p, v: jax.device_put(jnp.ones((), dtype=jnp.float32), rep_sharding), params)
    adam_m = jax.tree_util.tree_map_with_path(lambda p, v: jax.device_put(dummy_scalar, rep_sharding) if is_muon_key("/".join(str(x) for x in p), v) else jax.device_put(jnp.zeros_like(v, dtype=jnp.float32), shard_spec(p, v)), params)
    adam_v = jax.tree_util.tree_map_with_path(lambda p, v: jax.device_put(dummy_scalar, rep_sharding) if is_muon_key("/".join(str(x) for x in p), v) else jax.device_put(jnp.zeros_like(v, dtype=jnp.float32), shard_spec(p, v)), params)

    inv_freq = 1.0 / (500000.0 ** (jnp.arange(0, 128, 2, dtype=jnp.float32) / 128))
    freqs = jnp.outer(jnp.arange(cfg.seq_len, dtype=jnp.float32), inv_freq)
    cos, sin = jnp.cos(freqs)[None, None, ...].astype(jnp.bfloat16), jnp.sin(freqs)[None, None, ...].astype(jnp.bfloat16)

    @jax.jit(donate_argnums=(0, 1, 2, 3, 4, 5))
    def train_step(params, muon_bufs, muon_scales, adam_m, adam_v, router_biases, x, y, lr_s, step_idx):
        ga = max(1, int(args.grad_accum))
        if ga > 1:
            def acc_fn(carry, xy):
                l_acc, c_acc, g_acc = carry
                xm, ym = xy
                (lm, cm), gm = jax.value_and_grad(forward_loss, argnums=1, has_aux=True)(cfg, params, router_biases, xm, ym, cos, sin, 512)
                c_acc_new = [ca + cm_i for ca, cm_i in zip(c_acc, cm)]
                g_acc_new = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, gm)
                return (l_acc + lm, c_acc_new, g_acc_new), None
            init_c = [jnp.zeros_like(rb) for rb in router_biases]
            init_g = jax.tree_util.tree_map(jnp.zeros_like, params)
            (loss_s, counts, grads_s), _ = jax.lax.scan(acc_fn, (jnp.zeros((), dtype=jnp.float32), init_c, init_g), (x, y))
            loss = loss_s / ga
            grads = jax.tree_util.tree_map(lambda g: g / ga, grads_s)
        else:
            (loss, counts), grads = jax.value_and_grad(forward_loss, argnums=1, has_aux=True)(cfg, params, router_biases, x, y, cos, sin, 512)
        gnorm = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)))
        clip_s = jnp.minimum(1.0, 1.0 / (gnorm + 1e-6))
        grads = jax.tree_util.tree_map(lambda g: g * clip_s.astype(g.dtype), grads)

        def upd_param(path, p, g, mb, ms, am, av):
            ps = "/".join(str(z) for z in path)
            if is_muon_key(ps, p):
                if args.int8_muon:
                    bf = mb.astype(jnp.bfloat16) * ms.astype(jnp.bfloat16)
                    nb_f = 0.95 * bf + g.astype(jnp.bfloat16)
                    u = newton_schulz_jax(g.astype(jnp.bfloat16) + 0.95 * nb_f, steps=args.ns_steps)
                    amax = jnp.maximum(jnp.max(jnp.abs(nb_f)).astype(jnp.float32), 1e-8)
                    new_s = amax / 127.0
                    nb = jnp.clip(jnp.round(nb_f.astype(jnp.float32) / new_s), -127.0, 127.0).astype(jnp.int8)
                else:
                    nb = 0.95 * mb + g.astype(jnp.bfloat16)
                    u = newton_schulz_jax(g.astype(jnp.bfloat16) + 0.95 * nb, steps=args.ns_steps)
                    new_s = ms
                np_w = p * (1.0 - 0.02 * lr_s * 0.005) - (0.02 * lr_s * math.sqrt(max(1.0, p.shape[-2] / p.shape[-1]))) * u.astype(p.dtype)
                return np_w, nb, new_s, am, av
            nm = 0.9 * am + 0.1 * g.astype(jnp.float32)
            nv = 0.99 * av + 0.01 * (g.astype(jnp.float32) ** 2)
            mh = nm / (1.0 - 0.9 ** (step_idx + 1))
            vh = nv / (1.0 - 0.99 ** (step_idx + 1))
            np_w = (p.astype(jnp.float32) * (1.0 - 3e-4 * lr_s * 0.1) - (3e-4 * lr_s) * mh / (jnp.sqrt(vh) + 1e-8)).astype(p.dtype)
            return np_w, mb, ms, nm, nv

        flat_p, treedef = jax.tree_util.tree_flatten_with_path(params)
        flat_g = jax.tree_util.tree_leaves(grads)
        flat_mb = jax.tree_util.tree_leaves(muon_bufs)
        flat_ms = jax.tree_util.tree_leaves(muon_scales)
        flat_am = jax.tree_util.tree_leaves(adam_m)
        flat_av = jax.tree_util.tree_leaves(adam_v)
        res = [upd_param(p_path, pv, gv, mbv, msv, amv, avv) for (p_path, pv), gv, mbv, msv, amv, avv in zip(flat_p, flat_g, flat_mb, flat_ms, flat_am, flat_av)]
        new_p = jax.tree_util.tree_unflatten(treedef, [r[0] for r in res])
        new_mb = jax.tree_util.tree_unflatten(treedef, [r[1] for r in res])
        new_ms = jax.tree_util.tree_unflatten(treedef, [r[2] for r in res])
        new_am = jax.tree_util.tree_unflatten(treedef, [r[3] for r in res])
        new_av = jax.tree_util.tree_unflatten(treedef, [r[4] for r in res])
        new_rb = [rb + 1e-3 * jnp.sign((1.0 / cfg.n_experts) - c / jnp.maximum(1.0, jnp.sum(c, axis=-1, keepdims=True))) for rb, c in zip(router_biases, counts)]
        return new_p, new_mb, new_ms, new_am, new_av, new_rb, loss, gnorm

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = _resolve_input_path(args.shards_dir, "manifest.json")
    manifest = json.loads((shards_dir / "manifest.json").read_text())
    train_shards = [s["file"] for s in manifest["shards"] if s["file"].startswith("train_")]
    shard_idx, tok_off = 0, 0
    arr = np.memmap(shards_dir / train_shards[shard_idx], dtype=np.uint16, mode="r")
    t0 = time.time()
    log_f = open(out_dir / "train_metrics.jsonl", "a")
    steps_done = 0
    last_loss = None

    for step in range(args.steps):
        if (time.time() - t0) / 3600.0 >= args.max_hours:
            print(f"[tpu_jax] Reached --max-hours {args.max_hours}; saving cleanly at step {step}.", flush=True)
            break
        ga = max(1, int(args.grad_accum))
        need = ga * args.batch_size * (cfg.seq_len + 1)
        if tok_off + need > len(arr):
            shard_idx = (shard_idx + 1) % len(train_shards)
            tok_off = 0
            arr = np.memmap(shards_dir / train_shards[shard_idx], dtype=np.uint16, mode="r")
        raw_c = np.array(arr[tok_off : tok_off + need], dtype=np.int32)
        chunk = raw_c.reshape(ga, args.batch_size, cfg.seq_len + 1) if ga > 1 else raw_c.reshape(args.batch_size, cfg.seq_len + 1)
        tok_off += need
        lr_s = min(1.0, (step + 1) / 25.0)
        ts = time.perf_counter()
        ga_sharding = NamedSharding(mesh, P(None, "fsdp", None)) if ga > 1 else data_sharding
        params, muon_bufs, muon_scales, adam_m, adam_v, router_biases, loss, gnorm = train_step(
            params, muon_bufs, muon_scales, adam_m, adam_v, router_biases, jax.device_put(jnp.asarray(chunk[..., :-1]), ga_sharding), jax.device_put(jnp.asarray(chunk[..., 1:]), ga_sharding), lr_s, step
        )
        loss_v = float(loss)
        dt = time.perf_counter() - ts
        tok_s = (ga * args.batch_size * cfg.seq_len) / max(1e-6, dt)
        last_loss = round(loss_v, 4)
        steps_done = step + 1
        rec = {"step": steps_done, "tokens_seen": steps_done * ga * args.batch_size * cfg.seq_len, "loss": last_loss, "grad_norm": round(float(gnorm), 3), "dt_s": round(dt, 3), "tok_per_s": round(tok_s, 1)}
        log_f.write(json.dumps(rec) + "\n")
        if steps_done % 25 == 0 or steps_done == 1:
            log_f.flush()
            print(json.dumps(rec), flush=True)
        if args.save_every > 0 and steps_done % args.save_every == 0:
            save_tree_to_safetensors(str(out_dir / "model.safetensors"), params, router_biases, orig_keys)

    out_st = out_dir / "model.safetensors"
    save_tree_to_safetensors(str(out_st), params, router_biases, orig_keys)
    rec = {
        "complete": True,
        "base_sha256": sha256_file(ckpt_path),
        "branch_sha256": sha256_file(out_st),
        "steps": steps_done,
        "tokens_seen": steps_done * max(1, int(args.grad_accum)) * args.batch_size * cfg.seq_len,
        "final_loss": last_loss,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "tpu_r1_receipt.json").write_text(json.dumps(rec, indent=2))
    print("[tpu_jax] COMPLETE:", json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
