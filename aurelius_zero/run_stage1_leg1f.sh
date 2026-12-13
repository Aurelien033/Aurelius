#!/usr/bin/env bash
set -euo pipefail

RECEIPT="<WORKSPACE>/aurelius_zero/gb10_prelaunch_gate_receipt.json"
RUN_DIR="<WORKSPACE>/aurelius_zero/runs/stage1_option_a_loop2_xhc"

if [ ! -e "$RUN_DIR/ckpt_step_022889" ] && [ -f "$RUN_DIR/ckpt_final/trainer_state.pt" ]; then
  CKPT_STEP=$(<WORKSPACE>/.venvs/q35/bin/python -c "import torch; print(torch.load('$RUN_DIR/ckpt_final/trainer_state.pt', map_location='cpu').get('step', 0))" 2>/dev/null || echo 0)
  if [ "$CKPT_STEP" -ge 22889 ]; then
    ln -s "$RUN_DIR/ckpt_final" "$RUN_DIR/ckpt_step_022889"
    echo "[stage1-leg1f] Symlinked ckpt_step_022889 -> ckpt_final (verified step=$CKPT_STEP)"
  else
    echo "[stage1-leg1f] WARNING: ckpt_final step=$CKPT_STEP < 22889; skipping alias"
  fi
fi

FLAGS=$(<WORKSPACE>/.venvs/q35/bin/python -c "
import json
from pathlib import Path
p = Path('$RECEIPT')
if p.exists():
    d = json.loads(p.read_text())
    if d.get('recommended_4b_cli_flags'):
        print(d['recommended_4b_cli_flags'])
        raise SystemExit(0)
print('--preset zero-4b-a1b-loop2 --n-experts 23 --top-k 1 --h-exp 1024 --shared-expert --micro-bs 16 --grad-accum 2 --act-ckpt --compile')
")

FP8_FLAG=$(<WORKSPACE>/.venvs/q35/bin/python -c "import json; from pathlib import Path; p=Path('<WORKSPACE>/aurelius_zero/gb10_fp8_gate_receipt.json'); print('--fp8' if p.exists() and json.loads(p.read_text()).get('enable_fp8') else '')")
FLAGS="$FLAGS $FP8_FLAG"
echo "[stage1-leg1f] Launching with flags: $FLAGS"
exec <WORKSPACE>/.venvs/q35/bin/python -I -u <WORKSPACE>/aurelius_zero/train_4b_a1b.py \
  $FLAGS \
  --shards-dir "/media/aurelien033/T7 Shield/aurelius_zero_shards_option_a_2b" \
  --out-dir "$RUN_DIR" \
  --steps 30518 \
  --total-steps 30518 \
  --adam-beta2 0.99 \
  --adam-master all \
  --grouped-moe \
  --decoupled-clip \
  --lr-schedule wsd \
  --warmup-steps 300 \
  --val-every 100 \
  --ckpt-every 500 \
  --resume
