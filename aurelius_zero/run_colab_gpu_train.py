#!/usr/bin/env python3
"""Credit-aware Colab GPU DiLoCo wrapper invoked by offload_pipeline.py when CU >= min_gpu_cu."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def latest_ckpt() -> Path:
    s2 = Path("/home/aurelien033/aurelius_zero/runs/stage2_v2_10b_loop2_xhc")
    if s2.exists():
        cands = []
        for d in [s2 / "ckpt_final", *s2.glob("ckpt_step_*")]:
            st = d / "model.safetensors"
            if not st.is_file():
                continue
            step = -1
            meta_p = d / "meta.json"
            if meta_p.is_file():
                try:
                    step = int(json.loads(meta_p.read_text()).get("step", -1))
                except Exception:
                    step = -1
            if step < 0 and d.name.startswith("ckpt_step_"):
                try:
                    step = int(d.name.split("_")[-1])
                except Exception:
                    step = -1
            cands.append((step, st.stat().st_mtime, st))
        if cands:
            cands.sort(key=lambda x: (x[0], x[1]))
            return cands[-1][2]
        up_st = s2 / "stage1_upcycled_4b_28exp" / "model.safetensors"
        if up_st.is_file():
            return up_st
    raise FileNotFoundError("No Stage-2 4.086B (28-expert) Aurelius Zero checkpoint found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--acct", required=True, choices=["1", "2"])
    ap.add_argument("--gpus", default="A100,L4,G4,T4")
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=10)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--chain-from", default=None)
    ap.add_argument("--max-rounds", type=int, default=3)
    args = ap.parse_args()

    ckpt = latest_ckpt()
    if args.chain_from:
        cand = Path("/home/aurelien033/aurelius_zero/diloco_branches") / args.chain_from / "model.safetensors"
        assert cand.is_file(), f"Missing --chain-from checkpoint: {cand}"
        ckpt = cand
    out_dir = Path("/home/aurelien033/aurelius_zero/diloco_branches") / args.job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", "/home/aurelien033/aurelius_zero/run_colab_diloco_direct.py",
        "--accts", args.acct,
        "--gpus", args.gpus,
        "--shard-range", f"{args.shard_start}:{args.shard_end}",
        "--steps", str(args.steps),
        "--init-ckpt", str(ckpt),
        "--out-dir", str(out_dir),
        "--max-rounds", str(args.max_rounds),
    ]
    rc = subprocess.run(cmd).returncode
    res = {
        "job_id": args.job_id,
        "acct": args.acct,
        "rc": rc,
        "init_ckpt": str(ckpt),
        "out_dir": str(out_dir),
    }
    print("RESULT_JSON:" + json.dumps(res), flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
