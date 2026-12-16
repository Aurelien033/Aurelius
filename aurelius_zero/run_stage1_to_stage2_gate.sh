#!/usr/bin/env bash
set -euo pipefail

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY_RUN=1
fi

ROOT="/home/aurelien033/aurelius_zero"
PY="/home/aurelien033/.venvs/q35/bin/python"
RUN_DIR="$ROOT/runs/stage1_option_a_loop2_xhc"
SWA_OUT="$ROOT/runs/stage1_swa_2b/model.safetensors"
EVAL_DIR="$ROOT/runs/stage1_gate_eval"
VAL_SHARD="/media/aurelien033/T7 Shield/aurelius_zero_shards_option_a_2b/val_0000.bin"

if [ "$DRY_RUN" -eq 0 ] && pgrep -f "train_4b_a1b.py" >/dev/null 2>&1; then
  echo "ABORT: live train_4b_a1b.py process detected. Wait for Stage-1 Leg 1F to finish first." >&2
  exit 1
fi

echo "=== Step 1: SWA Cooldown Merge (29500, 30000, ckpt_final) ==="
CKPTS=(
  "$RUN_DIR/ckpt_step_029500/model.safetensors"
  "$RUN_DIR/ckpt_step_030000/model.safetensors"
  "$RUN_DIR/ckpt_final/model.safetensors"
)
if [ "$DRY_RUN" -eq 1 ]; then
  echo "[DRY-RUN] $PY $ROOT/average_ckpts_swa.py --ckpts ${CKPTS[*]} --out $SWA_OUT"
  echo "[DRY-RUN] $PY $ROOT/eval_ladder.py --ckpt $RUN_DIR/ckpt_final/model.safetensors --val-shard \"$VAL_SHARD\" --max-seqs 8 --out-json $EVAL_DIR/ckpt_final.json"
  echo "[DRY-RUN] $PY $ROOT/eval_ladder.py --ckpt $SWA_OUT --val-shard \"$VAL_SHARD\" --max-seqs 8 --out-json $EVAL_DIR/stage1_swa_2b.json"
  echo "[DRY-RUN] 20-step GB10 --act-ckpt-every {1,2,3} throughput canary"
  exit 0
fi

"$PY" "$ROOT/average_ckpts_swa.py" --ckpts "${CKPTS[@]}" --out "$SWA_OUT"
mkdir -p "$EVAL_DIR"
"$PY" "$ROOT/eval_ladder.py" --ckpt "$RUN_DIR/ckpt_final/model.safetensors" --val-shard "$VAL_SHARD" --max-seqs 8 --out-json "$EVAL_DIR/ckpt_final.json"
"$PY" "$ROOT/eval_ladder.py" --ckpt "$SWA_OUT" --val-shard "$VAL_SHARD" --max-seqs 8 --out-json "$EVAL_DIR/stage1_swa_2b.json"

echo "=== Step 3: 20-step GB10 --act-ckpt-every {1,2,3} Canary ==="
for ACE in 1 2 3; do
  CANARY_DIR="/tmp/gb10_actckpt_canary_${ACE}"
  rm -rf "$CANARY_DIR"
  "$PY" "$ROOT/train_4b_a1b.py" --preset zero-4b-a1b-loop2 --n-experts 23 --top-k 1 --h-exp 1024 \
    --shared-expert --micro-bs 16 --grad-accum 2 --act-ckpt --act-ckpt-every "$ACE" --compile \
    --shards-dir "/media/aurelien033/T7 Shield/aurelius_zero_shards_option_a_2b" \
    --out-dir "$CANARY_DIR" --steps 20 --total-steps 20 --init-from-safetensors "$RUN_DIR/ckpt_final/model.safetensors"
done
