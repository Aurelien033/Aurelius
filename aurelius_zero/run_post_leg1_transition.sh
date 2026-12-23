#!/usr/bin/env bash
set -euo pipefail

# Turnkey Post-Leg-1 -> Leg-2 Transition Script (safe: aborts if Leg 1 is still live)
if pgrep -f "train_4b_a1b.py" >/dev/null 2>&1; then
  echo "ABORT: live train_4b_a1b.py process is still running!" >&2
  exit 2
fi

PY="/home/aurelien033/.venvs/q35/bin/python"
AZ="/home/aurelien033/aurelius_zero"
RUN_DIR="$AZ/runs/stage2_v2_10b_loop2_xhc"

echo "[1/4] Backing up train_4b_a1b.py and applying Wave-B winners..."
cp -n "$AZ/train_4b_a1b.py" "$AZ/train_4b_a1b.py.leg1.bak"
"$PY" "$AZ/apply_leg2_wave_b_patch.py" --target "$AZ/train_4b_a1b.py"

if [[ "${1:-}" == "--merge-diloco" ]]; then
  echo "[2/4] Merging recovered w1+w2 DiLoCo branches (with cosine safety gate)..."
  "$PY" "$AZ/diloco_merge.py" \
    --base "$RUN_DIR/ckpt_step_012000/model.safetensors" \
    --branches "$AZ/diloco_branches/colab_gpu_diloco_w1/model.safetensors" "$AZ/diloco_branches/colab_gpu_diloco_w2/model.safetensors" \
    --out "$RUN_DIR/ckpt_diloco_w1w2_merged.safetensors" \
    --outer-lr 0.7 --outer-mom 0.0 --min-cosine 0.15 --polar-cautious \
    --receipt "/home/aurelien033/Aurelius/docs/reports/diloco_w1_w2_merge_receipt.json"
else
  echo "[2/4] Skipping DiLoCo merge (pass --merge-diloco to enable)."
fi

echo "[3/4] Running GB10 sm_121 NVFP4 MoE canary..."
GB10_GPU_FRAC=0.85 "$PY" "$AZ/gb10_sm121_moe_canary.py" --bench-cuda \
  --out-json "/home/aurelien033/Aurelius/docs/reports/gb10_sm121_moe_canary_live.json"

echo "[4/4] Running Phase-2 canary gate to unlock gb10-zero-stage2-leg2..."
"$PY" "$AZ/phase2_canary_gate.py" \
  --metrics-jsonl "$RUN_DIR/train_metrics.jsonl" \
  --gate-out "$RUN_DIR/PHASE2_LEG2_READY.gate" \
  --min-steps 20
echo "Transition complete: PHASE2_LEG2_READY.gate created."
