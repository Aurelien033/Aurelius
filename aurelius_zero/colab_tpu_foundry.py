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
                tr_chunks.append(np.array(arr[: min(len(arr), 4_000_000)], dtype=np.int32))
            except Exception as e:
                log(f"Skip {fn}: {e}")
        vp = hf_hub_download(hf_repo, f"{pfx}/val_0000.bin", repo_type="dataset", token=tok, local_dir=str(work_dir))
        varr = np.memmap(vp, dtype=np.uint16, mode="r")
        val_np = np.array(varr[: min(len(varr), 262_144)], dtype=np.int32)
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
            k: (make_batches(tr, cfg.seq_len, 4096), make_batches(va, cfg.seq_len, 256))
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

    def init_params(seed=42):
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
            params["blocks"].append({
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
            })
        return params

    def block_fwd(h, bp, pass_idx, use_pass_gated_cayley, k_train):
        B, T, _, D = h.shape
        hd = D // cfg.n_heads
        xin = rmsnorm(h[:, :, 0, :], bp["n1"])
        q = rmsnorm((xin @ bp["q"].T).reshape(B, T, cfg.n_heads, hd), bp["qn"])
        k = rmsnorm((xin @ bp["k"].T).reshape(B, T, cfg.n_kv, hd), bp["kn"])
        v = (xin @ bp["v"].T).reshape(B, T, cfg.n_kv, hd)
        q = apply_rope(q, cos_t[:, :T], sin_t[:, :T])
        k = apply_rope(k, cos_t[:, :T], sin_t[:, :T])
        rep = cfg.n_heads // cfg.n_kv
        kr, vr = jnp.repeat(k, rep, axis=2), jnp.repeat(v, rep, axis=2)
        qf = jnp.transpose(q, (0, 2, 1, 3)).astype(jnp.float32)
        kf = jnp.transpose(kr, (0, 2, 1, 3)).astype(jnp.float32)
        vf = jnp.transpose(vr, (0, 2, 1, 3)).astype(jnp.float32)
        att = (qf @ jnp.swapaxes(kf, -1, -2)) / math.sqrt(hd)
        att = jnp.where(jnp.tril(jnp.ones((T, T), dtype=jnp.bool_)), att, -1e9)
        attn_out = jnp.transpose((jax.nn.softmax(att, axis=-1) @ vf).astype(h.dtype), (0, 2, 1, 3)).reshape(B, T, D) @ bp["o"].T
        h = h.at[:, :, 0, :].add(attn_out)

        xm = rmsnorm(h[:, :, 0, :], bp["n2"])
        sh = (jax.nn.silu(xm @ bp["sw1"].T) * (xm @ bp["sw2"].T)) @ bp["sw3"].T
        logits_r = xm @ bp["router"].T
        probs_r = jax.nn.softmax(logits_r.astype(jnp.float32), axis=-1)
        idx_r = jnp.argmax(probs_r, axis=-1)
        w_r = jnp.take_along_axis(probs_r, idx_r[..., None], axis=-1)[..., 0].astype(h.dtype)
        # Memory-efficient loop over experts (avoids 4D [B,T,h_exp,d] weight gather)
        exp_out = jnp.zeros_like(xm)
        for e in range(cfg.n_experts):
            mask_e = (idx_r == e).astype(h.dtype)[..., None] * w_r[..., None]
            g1_e = jax.nn.silu(xm @ bp["ew1"][e].T)
            g2_e = xm @ bp["ew2"][e].T
            exp_out = exp_out + ((g1_e * g2_e) @ bp["ew3"][e].T) * mask_e
        h = h.at[:, :, 0, :].add(sh + exp_out)
        if use_pass_gated_cayley and pass_idx < k_train:
            S = bp["cayley"][0] - bp["cayley"][0].T
            I4 = jnp.eye(4, dtype=jnp.float32)
            Q = jnp.linalg.solve(I4 + 0.5 * S, I4 - 0.5 * S).astype(h.dtype)
            h = jnp.einsum("ij,btjd->btid", Q, h)
        return h

    block_fwd_ckpt = jax.checkpoint(block_fwd, static_argnums=(2, 3, 4))

    def loss_fn(params, x, y, n_passes: int, loop_beta: float, pass_gated_cayley: bool, k_train: int):
        h0 = params["emb"][x]
        B, T, D = h0.shape
        h = jnp.zeros((B, T, 4, D), dtype=h0.dtype).at[:, :, 0, :].set(h0)
        p_end, c_end = cfg.loop_prelude, cfg.loop_prelude + cfg.loop_core
        for i in range(p_end):
            h = block_fwd_ckpt(h, params["blocks"][i], 0, False, k_train)
        for p_idx in range(n_passes):
            h_prev = h
            for i in range(p_end, c_end):
                h = block_fwd_ckpt(h, params["blocks"][i], p_idx, pass_gated_cayley, k_train)
            if loop_beta < 1.0 and p_idx >= 1:
                h = (1.0 - loop_beta) * h_prev + loop_beta * h
        for i in range(c_end, cfg.n_layers):
            h = block_fwd_ckpt(h, params["blocks"][i], 0, False, k_train)
        out = rmsnorm(h[:, :, 0, :], params["norm"])
        c_sz = min(128, T)
        n_c = T // c_sz
        out_c = out.reshape(B, n_c, c_sz, D).transpose(1, 0, 2, 3)
        y_c = y.reshape(B, n_c, c_sz).transpose(1, 0, 2)
        def ce_chunk(acc, xy_c):
            oc, yc = xy_c
            logits = (oc @ params["head"].T).astype(jnp.float32)
            log_p = jax.nn.log_softmax(logits, axis=-1)
            nll = -jnp.take_along_axis(log_p, yc[..., None], axis=-1)[..., 0]
            return acc + jnp.mean(nll), None
        total_nll, _ = jax.lax.scan(ce_chunk, jnp.zeros((), dtype=jnp.float32), (out_c, y_c))
        return total_nll / n_c

    def orth_update(g, steps=4, polar_express=False):
        if g.ndim < 2:
            return g
        x = g.astype(jnp.bfloat16)
        trans = x.shape[-2] > x.shape[-1]
        if trans:
            x = jnp.swapaxes(x, -1, -2)
        x = x / (jnp.linalg.norm(x, axis=(-2, -1), keepdims=True) + 1e-7)
        coeffs = [(8.2872, -23.5958, 17.3003), (4.1070, -2.9478, 0.5448), (3.9486, -2.9089, 0.5518), (3.3184, -2.4884, 0.5100), (2.3006, -1.6689, 0.4188)] if polar_express else [(3.4445, -4.7750, 2.0315)] * steps
        for a, b, c in coeffs[:steps]:
            A = x @ jnp.swapaxes(x, -1, -2)
            x = a * x + (b * A + c * (A @ A)) @ x
        return jnp.swapaxes(x, -1, -2) if trans else x

    def run_arm(name: str, tr_data: np.ndarray, val_sets: dict[str, np.ndarray], *, switch_frac=0.5, muon_lr=0.015, ssbr_eta=2e-3, adaptive_ssbr=True, ns_steps=4, polar_express=False, loop_beta=1.0, pass_gated_cayley=False, stochastic_k=False):
        params = init_params(42)
        def is_muon_key(ps: str, pv) -> bool:
            return pv.ndim >= 2 and ("emb" not in ps) and ("head" not in ps) and ("cayley" not in ps)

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

        def make_step_fn(n_passes: int):
            @jax.jit
            def step_fn(p, mm, am, av, x, y, step_i):
                loss, grads = jax.value_and_grad(loss_fn, argnums=0)(p, x, y, n_passes, loop_beta, pass_gated_cayley, 2)
                gnorm = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)))
                clip = jnp.minimum(1.0, 1.0 / (gnorm + 1e-6))
                grads = jax.tree_util.tree_map(lambda g: g * clip.astype(g.dtype), grads)
                lr_s = jnp.minimum(1.0, (step_i + 1.0) / 25.0)
                def upd(path, pv, gv, mv, amv, avv):
                    ps = "/".join(str(z) for z in path)
                    is_2d = pv.ndim >= 2 and ("emb" not in ps) and ("head" not in ps) and ("cayley" not in ps)
                    if is_2d:
                        nm = 0.95 * mv + gv.astype(pv.dtype)
                        u = orth_update(gv.astype(pv.dtype) + 0.95 * nm, steps=ns_steps, polar_express=polar_express)
                        damp = (ssbr_eta / (1.0 + gnorm)) if adaptive_ssbr else ssbr_eta
                        npv = pv * (1.0 - muon_lr * lr_s * (0.005 + damp)) - (muon_lr * lr_s) * u.astype(pv.dtype)
                        return npv, nm, amv, avv
                    nam = 0.9 * amv + 0.1 * gv.astype(jnp.float32)
                    nav = 0.99 * avv + 0.01 * (gv.astype(jnp.float32) ** 2)
                    npv = (pv.astype(jnp.float32) - (3e-4 * lr_s) * nam / (jnp.sqrt(nav) + 1e-8)).astype(pv.dtype)
                    return npv, mv, nam, nav
                flat_p, td = jax.tree_util.tree_flatten_with_path(p)
                res = [upd(pp, pv, gv, mv, amv, avv) for (pp, pv), gv, mv, amv, avv in zip(flat_p, jax.tree_util.tree_leaves(grads), jax.tree_util.tree_leaves(mm), jax.tree_util.tree_leaves(am), jax.tree_util.tree_leaves(av))]
                return (
                    jax.tree_util.tree_unflatten(td, [r[0] for r in res]),
                    jax.tree_util.tree_unflatten(td, [r[1] for r in res]),
                    jax.tree_util.tree_unflatten(td, [r[2] for r in res]),
                    jax.tree_util.tree_unflatten(td, [r[3] for r in res]),
                    loss,
                )
            return step_fn

        step_fns = {1: make_step_fn(1), 2: make_step_fn(2)}
        if stochastic_k:
            step_fns[3] = make_step_fn(3)

        @jax.jit(static_argnums=(3,))
        def eval_fn(p, x, y, k_eval):
            return loss_fn(p, x, y, k_eval, loop_beta, pass_gated_cayley, 2)

        bs = 4 if args.self_test else 8
        budget = 4.0 if args.self_test else float(args.budget_s)
        t0 = time.time()
        step = 0
        while (time.time() - t0) < budget:
            el = time.time() - t0
            if stochastic_k:
                k_cur = (step % 3) + 1
            else:
                k_cur = 1 if el < (switch_frac * budget) else 2
            i = (step * bs) % max(1, len(tr_data) - bs)
            batch = tr_data[i : i + bs]
            params, muon_m, adam_m, adam_v, loss_v = step_fns[k_cur](
                params, muon_m, adam_m, adam_v, jnp.asarray(batch[:, :-1]), jnp.asarray(batch[:, 1:]), step
            )
            step += 1
            if step == 1 or step % 50 == 0:
                log(f"arm={name} step={step} k={k_cur} loss={float(loss_v):.4f} elapsed={time.time()-t0:.1f}s")
            if args.self_test and step >= 3:
                break

        row = {"name": name, "steps_done": step, "elapsed_s": round(time.time() - t0, 2)}
        for vname, vdata in val_sets.items():
            vb = vdata[: min(bs, len(vdata))]
            for p_eval in (1, 2, 3, 4, 5, 6):
                if args.suite != "k1k2_switch_sweep" and args.suite != "pass_extrap_reg" and p_eval > 4:
                    continue
                vl = float(eval_fn(params, jnp.asarray(vb[:, :-1]), jnp.asarray(vb[:, 1:]), p_eval))
                pfx = "" if vname == "val" else f"{vname}_"
                row[f"{pfx}val_loss_p{p_eval}"] = round(vl, 4)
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
    ap.add_argument("--suite", default="k1k2_switch_sweep", choices=["k1k2_switch_sweep", "ssbr_lr_sweep", "pass_extrap_reg", "v3_anneal_mix", "muon_ns_steps_sweep"])
    ap.add_argument("--job-id", default="colab_tpu_foundry")
    ap.add_argument("--budget-s", type=float, default=540.0)
    ap.add_argument("--hf-repo", default="Aurelien33/aurelius-k4pool-private")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    run_foundry(args)


if __name__ == "__main__":
    main()
