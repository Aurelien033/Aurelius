#!/usr/bin/env python3
"""GB10 Stage-2 throughput canary: Full (30-flag) vs Lean (proven core) across act-ckpt-every."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path("/home/aurelien033/aurelius_zero")
PY = "/home/aurelien033/.venvs/q35/bin/python"
OUT_RECEIPT = ROOT / "gb10_stage2_speed_canary_receipt.json"
SHARDS = "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_stable"

ARMS = [
    {"name": "full_30flag_ace1", "profile": "full", "ace": 1, "mbs": 8, "gacc": 4},
    {"name": "full_30flag_ace2", "profile": "full", "ace": 2, "mbs": 8, "gacc": 4},
    {"name": "lean_ace2_mbs16", "profile": "lean", "ace": 2, "mbs": 16, "gacc": 2},
    {"name": "lean_ace3_mbs16", "profile": "lean", "ace": 3, "mbs": 16, "gacc": 2},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps", type=int, default=15)
    args = ap.parse_args()
    if args.dry_run:
        print(json.dumps({"CANARY_DRY_RUN": "PASS", "arms": ARMS, "steps": args.steps}, indent=2))
        return
    if subprocess.run(["pgrep", "-f", "train_4b_a1b.py"], capture_output=True).returncode == 0:
        raise SystemExit("ABORT: live train_4b_a1b.py detected. Wait for Stage-1 to finish.")

    results = {}
    best_arm, best_tps = None, -1.0
    for arm in ARMS:
        out_dir = Path(f"/tmp/gb10_s2_canary_{arm['name']}")
        subprocess.run(["rm", "-rf", str(out_dir)], check=False)
        env = dict(os.environ, STAGE2_PROFILE=arm["profile"], STAGE2_ACT_CKPT_EVERY=str(arm["ace"]))
        cmd = [
            PY, str(ROOT / "train_4b_a1b.py"),
            "--preset", "zero-4b-a1b-loop2", "--n-experts", "28", "--top-k", "1", "--h-exp", "1024",
            "--shared-expert", "--micro-bs", str(arm["mbs"]), "--grad-accum", str(arm["gacc"]),
            "--act-ckpt", "--act-ckpt-every", str(arm["ace"]), "--compile", "--grouped-moe",
            "--shards-dir", SHARDS, "--out-dir", str(out_dir),
            "--steps", str(args.steps), "--total-steps", str(args.steps),
        ]
        rc = subprocess.run(cmd, env=env, check=False).returncode
        mp = out_dir / "train_metrics.jsonl"
        if rc != 0 or not mp.exists():
            results[arm["name"]] = {"ok": False, "rc": rc}
            continue
        rows = [json.loads(l) for l in mp.read_text().splitlines() if l.strip()]
        tps = [float(r["tok_per_s"]) for r in rows if int(r.get("step", 0)) >= 5 and "tok_per_s" in r]
        peaks = [float(r["peak_gib"]) for r in rows if "peak_gib" in r]
        med_tps = round(statistics.median(tps), 1) if tps else 0.0
        max_peak = round(max(peaks), 3) if peaks else 999.0
        safe = max_peak < 110.0
        results[arm["name"]] = {"ok": True, "median_tok_per_s": med_tps, "max_peak_gib": max_peak, "safe": safe}
        if safe and med_tps > best_tps:
            best_tps, best_arm = med_tps, arm["name"]

    receipt = {"recommended_arm": best_arm, "best_tok_per_s": best_tps, "arms": results}
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
