#!/usr/bin/env bash
set -euo pipefail

LEG_NUM="${1:?Usage: run_stage2_1b_leg.sh <1..8>}"
TARGET_STEPS=$(( LEG_NUM * 15259 ))
PREV_STEPS=$(( (LEG_NUM - 1) * 15259 ))
TOTAL_STEPS=122072

RECEIPT="<WORKSPACE>/aurelius_zero/gb10_prelaunch_gate_receipt.json"
RUN_DIR="<WORKSPACE>/aurelius_zero/runs/stage2_v2_10b_loop2_xhc"
if [ -f "<WORKSPACE>/aurelius_zero/runs/stage1_merged_3b/model.safetensors" ]; then
  INIT_ST="<WORKSPACE>/aurelius_zero/runs/stage1_merged_3b/model.safetensors"
else
  INIT_ST="<WORKSPACE>/aurelius_zero/runs/stage1_option_a_loop2_xhc/ckpt_final/model.safetensors"
fi
if [ -f "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_stable/manifest.json" ]; then
  SHARDS_DIR="/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_stable"
else
  SHARDS_DIR="/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v2"
fi

if [ "$LEG_NUM" -gt 1 ]; then
  PREV_TAG=$(printf "ckpt_step_%06d" "$PREV_STEPS")
  if [ ! -e "$RUN_DIR/$PREV_TAG" ] && [ -f "$RUN_DIR/ckpt_final/trainer_state.pt" ]; then
    CKPT_STEP=$(<WORKSPACE>/.venvs/q35/bin/python -c "import torch; print(torch.load('$RUN_DIR/ckpt_final/trainer_state.pt', map_location='cpu').get('step', 0))" 2>/dev/null || echo 0)
    if [ "$CKPT_STEP" -ge "$PREV_STEPS" ]; then
      ln -s "$RUN_DIR/ckpt_final" "$RUN_DIR/$PREV_TAG"
      echo "[stage2-leg${LEG_NUM}] Symlinked $PREV_TAG -> ckpt_final (verified step=$CKPT_STEP)"
    else
      echo "[stage2-leg${LEG_NUM}] WARNING: ckpt_final step=$CKPT_STEP < $PREV_STEPS; skipping alias"
    fi
  fi
fi

KEEP_CKPTS="${KEEP_CKPTS:-2}"
if [ -d "$RUN_DIR" ]; then
  <WORKSPACE>/.venvs/q35/bin/python - "$RUN_DIR" "$KEEP_CKPTS" <<'PY'
import os, shutil, sys
from pathlib import Path

run_dir = Path(sys.argv[1]).resolve()
keep_n = max(1, int(sys.argv[2]))
protected = set()
for name in ("ckpt_final", "ckpt_latest", "stage1_upcycled_4b_28exp"):
    p = run_dir / name
    if p.exists() or p.is_symlink():
        protected.add(p.resolve())
for p in run_dir.iterdir():
    if p.is_symlink():
        protected.add(p.resolve())

ckpts = []
for p in run_dir.iterdir():
    if p.is_dir() and not p.is_symlink() and p.name.startswith("ckpt_step_"):
        if (p / "model.safetensors").exists() and (p / "trainer_state.pt").exists():
            try:
                step = int(p.name.split("_")[-1])
                ckpts.append((step, p))
            except ValueError:
                pass
ckpts.sort(key=lambda x: x[0])
to_keep = {p.resolve() for _, p in ckpts[-keep_n:]} | protected
for step, p in ckpts:
    if p.resolve() not in to_keep:
        print(f"[stage2-prune] Removing old checkpoint {p.name} (keeping latest {keep_n})", flush=True)
        shutil.rmtree(p)
PY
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

RESUME_OR_INIT="--resume"
if ! ls "$RUN_DIR"/ckpt_step_* >/dev/null 2>&1; then
  UPCYCLED_ST="$RUN_DIR/stage1_upcycled_4b_28exp/model.safetensors"
  if [ ! -f "$UPCYCLED_ST" ]; then
    echo "[stage2-leg${LEG_NUM}] Upcycling Stage-1 (23 exp, 3.457B) -> 28 experts (4.086B) via hierarchical split + zero-shock gates..."
    CUDA_VISIBLE_DEVICES="" <WORKSPACE>/.venvs/q35/bin/python -u <WORKSPACE>/aurelius_zero/upcycle_zero_to_4b.py \
      --mode hierarchical \
      --calib-shards-dir "$SHARDS_DIR" \
      --calib-windows 8 \
      --src "$INIT_ST" \
      --dst "$UPCYCLED_ST" \
      --target-experts 28 \
      --add-attn-head-gate \
      --add-shared-token-gate
  fi
  RESUME_OR_INIT="--init-from-safetensors $UPCYCLED_ST"
fi

echo "[stage2-leg${LEG_NUM}] Target=${TARGET_STEPS}/${TOTAL_STEPS} flags: $FLAGS $RESUME_OR_INIT"
exec <WORKSPACE>/.venvs/q35/bin/python -I -u <WORKSPACE>/aurelius_zero/train_4b_a1b.py \
  $FLAGS \
  --n-experts 28 \
  --parent-experts 23 \
  --freeze-parent-router \
  --unfreeze-parent-router-step 200 \
  --parent-router-lr-mult 0.2 \
  --topk1-ste \
  --grouped-moe \
  --skip-expert-tau 0.005 \
  --adam-master all \
  --doc-mask \
  --decoupled-clip \
  --qk-clip 100.0 \
  --gqa-log-scaling-alpha 0.1 \
  --gqa-log-scaling-n-floor 8192 \
  --manifold-muon-core-cap 12.0 \
  --manifold-muon-retract-rate 0.05 \
  --act-ckpt-every 1 \
  --attn-head-gate \
  --shared-token-gate \
  --gate-lr-mult 10.0 \
  --stream-attnres-only \
  --mtp-weight 0.15 \
  --aux-ce 0.10 \
  --self-kd 0.15 \
  --gdn-conv \
  --gdn2-decoupled \
  --engram-slots 262144 \
  --engram-dim 128 \
  --cautious \
  --loop-norm-anchor \
  --rms-vis-scale \
  --xhc-break-sym \
  --wsd-decay-frac 0.30 \
  $RESUME_OR_INIT \
  --shards-dir "$SHARDS_DIR" \
  --out-dir "$RUN_DIR" \
  --steps "$TARGET_STEPS" \
  --total-steps "$TOTAL_STEPS" \
  --adam-beta2 0.999 \
  --lr-muon 0.015 \
  --muon-momentum 0.75 \
  --adam-beta1 0.75 \
  --muon-wd 0.005 \
  --adam-wd 0.03 \
  --ns-steps 4 \
  --ns-steps-cooldown 10 \
  --lr-schedule wsd \
  --warmup-steps 500 \
  --val-every 250 \
  --ckpt-every 2000
