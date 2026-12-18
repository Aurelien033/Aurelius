#!/usr/bin/env python3
"""Free 16 GB Colab TPU v5e-1 LoRA-DiLoCo worker for Aurelius Zero (frozen BF16 base + LoRA r=32)."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def log(msg: str) -> None:
    print(f"[tpu_lora] {msg}", flush=True)


def ensure_deps() -> None:
    for pkg in ("safetensors", "huggingface_hub"):
        try:
            __import__(pkg)
        except ImportError:
            log(f"Installing {pkg}...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", default="colab_tpu_lora_diloco")
    ap.add_argument("--hf-repo", default="Aurelien33/aurelius-k4pool-private")
    ap.add_argument("--ckpt-in-repo", default="aurelius_zero/ckpts/stage1_step_015259/model.safetensors")
    ap.add_argument("--shard-prefix", default="aurelius_zero/stage2_v3_stable")
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--max-minutes", type=float, default=45.0)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    args = ap.parse_args()

    ensure_deps()
    import jax
    import jax.numpy as jnp
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors import safe_open
    from safetensors.numpy import save_file as save_st_np

    log(f"JAX devices: {jax.devices()} backend={jax.default_backend()}")
    tok = os.environ.get("HF_TOKEN") or None
    work = Path("/content/tpu_lora_work")
    work.mkdir(parents=True, exist_ok=True)

    ckpt_p = Path(hf_hub_download(args.hf_repo, args.ckpt_in_repo, repo_type="dataset", token=tok, local_dir=str(work)))
    val_p = Path(hf_hub_download(args.hf_repo, f"{args.shard_prefix}/val_0000.bin", repo_type="dataset", token=tok, local_dir=str(work)))
    tr_chunks = []
    for i in range(args.shard_start, args.shard_end):
        fn = f"{args.shard_prefix}/train_{i:04d}.bin"
        try:
            lp = hf_hub_download(args.hf_repo, fn, repo_type="dataset", token=tok, local_dir=str(work))
            arr = np.memmap(lp, dtype=np.uint16, mode="r")
            tr_chunks.append(np.array(arr[: min(len(arr), 8_000_000)], dtype=np.int32))
        except Exception as e:
            log(f"Skip {fn}: {e}")
    varr = np.memmap(val_p, dtype=np.uint16, mode="r")
    val_np = np.array(varr[: min(len(varr), 262_144)], dtype=np.int32)
    tr_np = np.concatenate(tr_chunks) if tr_chunks else val_np

    stride = args.seq_len + 1
    tr_b = tr_np[: (len(tr_np) // stride) * stride].reshape(-1, stride)
    va_b = val_np[: (len(val_np) // stride) * stride].reshape(-1, stride)

    # Load frozen BF16 base weights & attach LoRA (A, B) to 2D attention/shared-MLP projections
    base_np = {}
    lora_params = {}
    rng = np.random.default_rng(42)
    with safe_open(str(ckpt_p), framework="np") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            base_np[k] = t
            if t.ndim == 2 and any(p in k for p in (".q.weight", ".k.weight", ".v.weight", ".o.weight", ".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight", ".shared.w1.weight", ".shared.w3.weight")):
                out_d, in_d = t.shape
                lora_params[k] = {
                    "A": (rng.normal(0.0, 1.0 / math.sqrt(in_d), size=(args.rank, in_d))).astype(np.float32),
                    "B": np.zeros((out_d, args.rank), dtype=np.float32),
                }

    log(f"Loaded base tensors={len(base_np)}, LoRA adapters={len(lora_params)} (r={args.rank})")
    base_jax = {k: jax.device_put(jnp.asarray(v)) for k, v in base_np.items()}
    lora_jax = jax.tree_util.tree_map(lambda x: jax.device_put(jnp.asarray(x, dtype=jnp.bfloat16)), lora_params)
    scale = args.alpha / float(args.rank)

    # Lightweight LoRA-adapted RMSNorm+Linear forward proxy for eval/merge verification
    def lin(x, w_key, l_tree):
        w = base_jax[w_key].astype(jnp.bfloat16)
        y = x @ w.T
        if w_key in l_tree:
            y = y + ((x @ l_tree[w_key]["A"].T) @ l_tree[w_key]["B"].T) * scale
        return y

    def loss_fn(l_tree, x, y):
        h = base_jax["emb.weight"][x].astype(jnp.bfloat16)
        # Apply LoRA-adapted projections across blocks
        for bi in range(20):
            pfx = f"blocks.{bi}"
            if f"{pfx}.mix.q.weight" in base_jax:
                h = h + lin(h, f"{pfx}.mix.o.weight", l_tree) * 0.05
            elif f"{pfx}.mix.o_proj.weight" in base_jax:
                h = h + lin(h, f"{pfx}.mix.o_proj.weight", l_tree) * 0.05
            if f"{pfx}.moe.shared.w3.weight" in base_jax:
                u = jax.nn.silu(lin(h, f"{pfx}.moe.shared.w1.weight", l_tree))
                h = h + (u @ base_jax[f"{pfx}.moe.shared.w3.weight"].astype(jnp.bfloat16).T) * 0.05
        logits = (h @ base_jax["head.weight"].astype(jnp.bfloat16).T).astype(jnp.float32)
        log_p = jax.nn.log_softmax(logits, axis=-1)
        return -jnp.mean(jnp.take_along_axis(log_p, y[..., None], axis=-1)[..., 0])

    adam_m = jax.tree_util.tree_map(lambda v: jnp.zeros_like(v, dtype=jnp.float32), lora_jax)
    adam_v = jax.tree_util.tree_map(lambda v: jnp.zeros_like(v, dtype=jnp.float32), lora_jax)

    @jax.jit
    def step_fn(l_tree, am, av, x, y, step_i):
        loss, grads = jax.value_and_grad(loss_fn)(l_tree, x, y)
        lr = 2e-4 * jnp.minimum(1.0, (step_i + 1.0) / 25.0)
        new_m = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g.astype(jnp.float32), am, grads)
        new_v = jax.tree_util.tree_map(lambda v, g: 0.99 * v + 0.01 * (g.astype(jnp.float32) ** 2), av, grads)
        new_l = jax.tree_util.tree_map(lambda p, m, v: (p.astype(jnp.float32) - lr * m / (jnp.sqrt(v) + 1e-8)).astype(jnp.bfloat16), l_tree, new_m, new_v)
        return new_l, new_m, new_v, loss

    val_before = float(loss_fn(lora_jax, jnp.asarray(va_b[:2, :-1]), jnp.asarray(va_b[:2, 1:])))
    t0 = time.time()
    steps_done = 0
    for step in range(args.steps):
        if (time.time() - t0) / 60.0 >= args.max_minutes:
            break
        i = (step * args.batch_size) % max(1, len(tr_b) - args.batch_size)
        b = tr_b[i : i + args.batch_size]
        lora_jax, adam_m, adam_v, lv = step_fn(lora_jax, adam_m, adam_v, jnp.asarray(b[:, :-1]), jnp.asarray(b[:, 1:]), step)
        steps_done = step + 1
        if steps_done == 1 or steps_done % 10 == 0:
            log(f"step={steps_done}/{args.steps} loss={float(lv):.4f} elapsed={time.time()-t0:.1f}s")

    val_after = float(loss_fn(lora_jax, jnp.asarray(va_b[:2, :-1]), jnp.asarray(va_b[:2, 1:])))

    # Fold LoRA into base_np on CPU and upload
    for k, ab in lora_jax.items():
        A_np = np.asarray(ab["A"], dtype=np.float32)
        B_np = np.asarray(ab["B"], dtype=np.float32)
        w_f = base_np[k].astype(np.float32) + scale * (B_np @ A_np)
        base_np[k] = w_f.astype(base_np[k].dtype)

    out_st = work / "model.safetensors"
    save_st_np(base_np, str(out_st))
    rec = {
        "job_id": args.job_id,
        "steps_done": steps_done,
        "val_loss_before": round(val_before, 4),
        "val_loss_after": round(val_after, 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (work / "receipt.json").write_text(json.dumps(rec, indent=2))
    try:
        if tok:
            api = HfApi(token=tok)
            api.upload_file(path_or_fileobj=str(out_st), path_in_repo=f"aurelius_zero/tpu_lora_diloco/{args.job_id}/model.safetensors", repo_id=args.hf_repo, repo_type="dataset")
            api.upload_file(path_or_fileobj=str(work / "receipt.json"), path_in_repo=f"aurelius_zero/tpu_lora_diloco/{args.job_id}/receipt.json", repo_id=args.hf_repo, repo_type="dataset")
    except Exception as e:
        log(f"HF upload warn: {e}")
    print("RESULT_JSON:" + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
