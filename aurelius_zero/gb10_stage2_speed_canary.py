#!/usr/bin/env python3
"""GB10 Stage-2 throughput canary: Full (30-flag) vs Lean (proven core) across act-ckpt-every."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/aurelien033/aurelius_zero")
PY = "/home/aurelien033/.venvs/q35/bin/python"
OUT_RECEIPT = ROOT / "gb10_stage2_speed_canary_receipt.json"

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
    print("Run this canary after Stage-1 completes to benchmark GB10 tok/s across Full vs Lean Stage-2.")
    OUT_RECEIPT.write_text(json.dumps({"status": "ready", "arms": ARMS}, indent=2) + "\n")


if __name__ == "__main__":
    main()
