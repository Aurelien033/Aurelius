#!/usr/bin/env python3
"""GB10 Stage-2 throughput canary: Lean vs Full across mbs/gacc/act-ckpt-frac/k1."""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path("/home/aurelien033/aurelius_zero")
PY = "/home/aurelien033/.venvs/q35/bin/python"
OUT_RECEIPT = ROOT / "gb10_stage2_speed_canary_receipt.json"
SHARDS = "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_stable"

LEAN_FLAGS = [
    "--doc-mask", "--liger-ce", "--attn-head-gate", "--shared-token-gate",
    "--router-ss-aste", "--router-z-loss", "1e-3",
    "--attn-diff-gate", "--gdn-gate-thermostat", "1e-3",
    "--gdn-conv", "--gdn2-decoupled", "--engram-slots", "262144",
    "--mtp-weight", "0.3", "--aux-ce", "0.3", "--self-kd", "0.1",
    "--polar-express", "--normuon", "--cautious", "--adam-master", "selective",
]

FULL_EXTRA_FLAGS = [
    "--kda-channel-decay", "--xhc-dynamic-mhc", "--moe-dynamic-top-p", "0.45",
    "--moe-target-avg-k", "1.15", "--loop-stochastic-k", "--loop-max-passes", "3",
    "--gdn-swa-window", "256", "--mlp-pass-adapter", "--loop-token-recycle-gate",
    "--ouro-halt-weight", "0.02", "--loop-mono-weight", "0.05", "--ws-surprisal-gate",
    "--gdn-data-phase", "--loop-snrl",
]

ARMS = [
    {"name": "baseline_s2_lean_ace1_mbs16", "profile": "lean", "ace": 1, "ckpt_frac": -1.0, "mbs": 16, "gacc": 2, "loop_passes": 2},
    {"name": "s2_lean_ace1_mbs32", "profile": "lean", "ace": 1, "ckpt_frac": -1.0, "mbs": 32, "gacc": 1, "loop_passes": 2},
    {"name": "s2_lean_ckptfrac50_mbs16", "profile": "lean", "ace": 1, "ckpt_frac": 0.50, "mbs": 16, "gacc": 2, "loop_passes": 2},
    {"name": "s2_lean_ckptfrac75_mbs32", "profile": "lean", "ace": 1, "ckpt_frac": 0.75, "mbs": 32, "gacc": 1, "loop_passes": 2},
    {"name": "s2_full_fixed_ace2_mbs16", "profile": "full", "ace": 2, "ckpt_frac": -1.0, "mbs": 16, "gacc": 2, "loop_passes": 2},
    {"name": "s2_lean_k1_mbs32", "profile": "lean", "ace": 1, "ckpt_frac": -1.0, "mbs": 32, "gacc": 1, "loop_passes": 1},
]


def _build_cmd(arm: dict, out_dir: Path, steps: int) -> list[str]:
    cmd = [
        PY, str(ROOT / "train_4b_a1b.py"),
        "--preset", "zero-4b-a1b-loop2", "--n-experts", "28", "--top-k", "1", "--h-exp", "1024",
        "--shared-expert", "--micro-bs", str(arm["mbs"]), "--grad-accum", str(arm["gacc"]),
        "--loop-passes", str(arm["loop_passes"]),
        "--act-ckpt", "--act-ckpt-every", str(arm["ace"]),
        "--compile", "--grouped-moe",
        "--shards-dir", SHARDS, "--out-dir", str(out_dir),
        "--steps", str(steps), "--total-steps", str(steps),
    ]
    if arm["ckpt_frac"] >= 0.0:
        cmd.extend(["--act-ckpt-frac", str(arm["ckpt_frac"])])
    cmd.extend(LEAN_FLAGS)
    if arm["profile"] == "full":
        cmd.extend(FULL_EXTRA_FLAGS)
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps", type=int, default=15)
    args = ap.parse_args()
    if args.dry_run:
        help_out = subprocess.check_output(
            [PY, str(ROOT / "train_4b_a1b.py"), "--help"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            text=True,
        )
        all_flags = sorted(set(re.findall(r"--[a-z0-9-]+", " ".join(LEAN_FLAGS + FULL_EXTRA_FLAGS + ["--act-ckpt-frac"]))))
        unknown = [f for f in all_flags if f not in help_out]
        assert not unknown, f"Unknown canary flags: {unknown}"
        print(json.dumps({"CANARY_DRY_RUN": "PASS", "flags_verified": len(all_flags), "arms": ARMS, "steps": args.steps}, indent=2))
        return
    if subprocess.run(["pgrep", "-f", "train_4b_a1b.py"], capture_output=True).returncode == 0:
        raise SystemExit("ABORT: live train_4b_a1b.py detected. Wait for Stage-1 to finish.")

    results = {}
    best_arm, best_tps = None, -1.0
    for arm in ARMS:
        out_dir = Path(f"/tmp/gb10_s2_canary_{arm['name']}")
        subprocess.run(["rm", "-rf", str(out_dir)], check=False)
        cmd = _build_cmd(arm, out_dir, args.steps)
        rc = subprocess.run(cmd, check=False).returncode
        mp = out_dir / "train_metrics.jsonl"
        if rc != 0 or not mp.exists():
            results[arm["name"]] = {"ok": False, "rc": rc}
            continue
        rows = [json.loads(l) for l in mp.read_text().splitlines() if l.strip()]
        tps = [float(r["tok_per_s"]) for r in rows if int(r.get("step", 0)) >= 5 and "tok_per_s" in r]
        peaks = [float(r["peak_gib"]) for r in rows if "peak_gib" in r]
        med_tps = round(statistics.median(tps), 1) if tps else 0.0
        max_peak = round(max(peaks), 3) if peaks else 999.0
        safe = max_peak < 105.0
        results[arm["name"]] = {"ok": True, "median_tok_per_s": med_tps, "max_peak_gib": max_peak, "safe": safe}
        if safe and med_tps > best_tps:
            best_tps, best_arm = med_tps, arm["name"]

    receipt = {"recommended_arm": best_arm, "best_tok_per_s": best_tps, "arms": results}
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
