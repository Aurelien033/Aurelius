#!/usr/bin/env bash
set -euo pipefail

LEG_NUM="${1:?Usage: run_stage2_1b_leg.sh <1..8>}"
[[ "$LEG_NUM" =~ ^[1-8]$ ]] || { echo "Expected leg 1..8" >&2; exit 2; }
TARGET_STEPS="${STAGE2_TARGET_STEPS_OVERRIDE:-$(( LEG_NUM * 15259 ))}"
STAGE2_SEQ_LEN=2048
STAGE2_MBS=8
STAGE2_GACC=4
if [ "$LEG_NUM" -ge 5 ] && [ "$LEG_NUM" -le 6 ]; then
  STAGE2_SEQ_LEN=4096
  STAGE2_MBS=8
  STAGE2_GACC=2
elif [ "$LEG_NUM" -ge 7 ]; then
  STAGE2_SEQ_LEN=8192
  STAGE2_MBS=4
  STAGE2_GACC=2
fi
STAGE2_PROFILE="${STAGE2_PROFILE:-lean}"
STAGE2_CURRICULUM="${STAGE2_CURRICULUM:-k1_to_k2}"
STAGE2_MTP_WEIGHT="${STAGE2_MTP_WEIGHT:-0.0}"
STAGE2_AUX_CE="${STAGE2_AUX_CE:-0.10}"
STAGE2_SELF_KD="${STAGE2_SELF_KD:-0.0}"
STAGE2_ACT_CKPT_POLICY="${STAGE2_ACT_CKPT_POLICY:-knapsack}"
V2_FLAGS=""
if [ "${STAGE2_V2_UPCYCLE:-1}" = "1" ]; then
  if [ "$STAGE2_PROFILE" = "lean" ]; then
    V2_FLAGS="--normuon --polar-express --muon-sr --ssbr-eta 2e-3 --ssbr-every 10 --adaptive-ssbr --expert-equinorm-wd 0.05 --attn-diff-gate --gdn-gate-thermostat 1e-3 --self-kd-stride 4"
    if [ "$STAGE2_SEQ_LEN" -eq 2048 ]; then
      STAGE2_MBS="${STAGE2_MBS_OVERRIDE:-16}"
      STAGE2_GACC="${STAGE2_GACC_OVERRIDE:-2}"
      if [ "$LEG_NUM" -le 4 ] && [ "$STAGE2_CURRICULUM" = "k1_to_k2" ]; then
        STAGE2_ACT_CKPT_FRAC="${STAGE2_ACT_CKPT_FRAC:-0.70}"
      else
        STAGE2_ACT_CKPT_FRAC="${STAGE2_ACT_CKPT_FRAC:-0.80}"
      fi
    fi
  else
    V2_FLAGS="--kda-channel-decay --xhc-dynamic-mhc --moe-dynamic-top-p 0.45 --moe-target-avg-k 1.15 --loop-stochastic-k --loop-max-passes 3 --loop-mmla-rho2 1576.0 --gdn-horizon-reg 1e-4 --gdn-multi-horizon-reg 1e-3 --loop-h0-anchor --workspace-slots 8 --moe-thought-router --gdn-swa-window 256 --mlp-pass-adapter --loop-token-recycle-gate --polar-express --normuon --muon-sr --post-coda-aux --ouro-halt-weight 0.02 --loop-mono-weight 0.05 --ws-surprisal-gate --xhc-orth-weight 1e-3 --router-z-loss 1e-3 --ssbr-eta 2e-3 --ssbr-every 10 --adaptive-ssbr --expert-equinorm-wd 0.05 --router-ss-aste --attn-diff-gate --gdn-gate-thermostat 1e-3"
  fi
fi
LIGER_FLAG=$(/home/aurelien033/.venvs/q35/bin/python -c "import importlib.util; print('--liger-ce' if importlib.util.find_spec('liger_kernel') else '')" 2>/dev/null || true)

PREV_STEPS=$(( (LEG_NUM - 1) * 15259 ))
TOTAL_STEPS=122072

RECEIPT="/home/aurelien033/aurelius_zero/gb10_prelaunch_gate_receipt.json"
RUN_DIR="${STAGE2_RUN_DIR_OVERRIDE:-/home/aurelien033/aurelius_zero/runs/stage2_v2_10b_loop2_xhc}"
INIT_ST=$(/home/aurelien033/.venvs/q35/bin/python -c "
import json
from pathlib import Path
hr = Path('/home/aurelien033/aurelius_zero/gb10_stage1_handoff_receipt.json')
if hr.exists():
    sel = json.loads(hr.read_text()).get('selected_init_safetensors', '')
    if sel and Path(sel).is_file():
        print(sel)
        raise SystemExit(0)
for p in (
    '/home/aurelien033/aurelius_zero/runs/stage1_swa_2b/model.safetensors',
    '/home/aurelien033/aurelius_zero/runs/stage1_merged_3b/model.safetensors',
    '/home/aurelien033/aurelius_zero/runs/stage1_option_a_loop2_xhc/ckpt_final/model.safetensors',
):
    if Path(p).is_file():
        print(p)
        raise SystemExit(0)
print('/home/aurelien033/aurelius_zero/runs/stage1_option_a_loop2_xhc/ckpt_final/model.safetensors')
")
STAGE2_ACT_CKPT_EVERY="${STAGE2_ACT_CKPT_EVERY:-$(/home/aurelien033/.venvs/q35/bin/python -c "
import json
from pathlib import Path
p = Path('/home/aurelien033/aurelius_zero/gb10_actckpt_canary_receipt.json')
if p.exists():
    v = int(json.loads(p.read_text()).get('recommended_act_ckpt_every', 1))
    if 1 <= v <= 4:
        print(v)
        raise SystemExit(0)
print(1)
")}"
[[ "$STAGE2_ACT_CKPT_EVERY" =~ ^[1-4]$ ]] || { echo "Expected STAGE2_ACT_CKPT_EVERY in 1..4" >&2; exit 2; }
STAGE2_GDN_HMAX=0.995
if [ "$LEG_NUM" -ge 5 ]; then
  STAGE2_GDN_HMAX=0.999
fi
SHARD_SWITCH_FLAG=""
if [ -n "${STAGE2_SHARDS_OVERRIDE:-}" ]; then
  SHARDS_DIR="$STAGE2_SHARDS_OVERRIDE"
elif [ "$LEG_NUM" -ge 7 ] && [ -f "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v4_hq_anneal/manifest.json" ] && [ "$(ls "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v4_hq_anneal"/train_*.bin 2>/dev/null | wc -l)" -ge 40 ]; then
  SHARDS_DIR="/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v4_hq_anneal"
  SHARD_SWITCH_FLAG="--allow-shard-switch --rho1-keep-frac 0.65"
elif [ "$LEG_NUM" -ge 7 ] && [ -f "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_anneal/manifest.json" ] && [ "$(ls "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_anneal"/train_*.bin 2>/dev/null | wc -l)" -ge 40 ]; then
  SHARDS_DIR="/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_anneal"
  SHARD_SWITCH_FLAG="--allow-shard-switch --rho1-keep-frac 0.65"
elif [ -f "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v4_hq_stable/manifest.json" ] && [ "$(ls "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v4_hq_stable"/train_*.bin 2>/dev/null | wc -l)" -ge 100 ]; then
  SHARDS_DIR="/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v4_hq_stable"
elif [ -f "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_stable/manifest.json" ] && [ "$(ls "/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_stable"/train_*.bin 2>/dev/null | wc -l)" -ge 100 ]; then
  SHARDS_DIR="/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_stable"
else
  SHARDS_DIR="/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v2"
fi

KEEP_CKPTS="${KEEP_CKPTS:-2}"
[[ "$KEEP_CKPTS" =~ ^[0-9]+$ ]] || { echo "Expected nonnegative KEEP_CKPTS" >&2; exit 2; }

FLAGS=$(/home/aurelien033/.venvs/q35/bin/python -c "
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

FP8_FLAG=$(/home/aurelien033/.venvs/q35/bin/python -c "import json; from pathlib import Path; p=Path('/home/aurelien033/aurelius_zero/gb10_fp8_gate_receipt.json'); print('--fp8' if p.exists() and json.loads(p.read_text()).get('enable_fp8') else '')")
FLAGS="$FLAGS $FP8_FLAG"

RESUME_OR_INIT="--resume"
if [[ "$LEG_NUM" == 1 && ! -e "$RUN_DIR/train_metrics.jsonl" ]] && ! compgen -G "$RUN_DIR/ckpt_*" >/dev/null; then
  if [[ "$INIT_ST" == */ckpt_final/model.safetensors ]]; then
    /home/aurelien033/.venvs/q35/bin/python -I - "$INIT_ST" <<'PY_CHECK'
import sys, torch
from pathlib import Path
p = Path(sys.argv[1])
st = torch.load(p.parent / "trainer_state.pt", map_location="cpu", weights_only=True, mmap=True)
if not p.is_file() or st.get("step") != 30518:
    raise SystemExit("Expected completed Stage 1 at step 30518")
PY_CHECK
  fi
  UPCYCLED_ST="$RUN_DIR/stage1_upcycled_4b_28exp/model.safetensors"
  if [ ! -f "$UPCYCLED_ST" ]; then
    echo "[stage2-leg${LEG_NUM}] Upcycling Stage-1 (23 exp, 3.457B) -> 28 experts (4.086B) via hierarchical split + zero-shock gates..."
    CUDA_VISIBLE_DEVICES="" /home/aurelien033/.venvs/q35/bin/python -u /home/aurelien033/aurelius_zero/upcycle_zero_to_4b.py \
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

CURRICULUM_FLAGS=""
if [ "$STAGE2_CURRICULUM" = "k1_to_k2" ]; then
  if [ "$LEG_NUM" -le 4 ]; then
    V2_FLAGS="${V2_FLAGS//--loop-stochastic-k/}"
    V2_FLAGS="${V2_FLAGS//--loop-max-passes 3/}"
    CURRICULUM_FLAGS="--train-loop-passes 1"
  else
    CURRICULUM_FLAGS="--train-loop-passes 2"
  fi
fi
if [ -n "${STAGE2_ACT_CKPT_FRAC:-}" ]; then
  CURRICULUM_FLAGS="$CURRICULUM_FLAGS --act-ckpt-frac ${STAGE2_ACT_CKPT_FRAC}"
fi
STAGE2_LEG5_PROMOTIONS="${STAGE2_LEG5_PROMOTIONS:-1}"
if [ "$LEG_NUM" -ge 5 ] && [ "$STAGE2_LEG5_PROMOTIONS" = "1" ]; then
  CURRICULUM_FLAGS="$CURRICULUM_FLAGS --relph-symploop --allow-optin-graft"
fi

echo "[stage2-leg${LEG_NUM}] Target=${TARGET_STEPS}/${TOTAL_STEPS} curriculum=${STAGE2_CURRICULUM} flags: $FLAGS $CURRICULUM_FLAGS $RESUME_OR_INIT"
if [ "${STAGE2_DRY_RUN_MEM_GATE:-0}" = "1" ] || [[ " $* " == *" --dry-run-mem-gate "* ]]; then
  echo "[stage2-dry-run] SHARDS_DIR=$SHARDS_DIR"
  echo "[stage2-dry-run] INIT_ST=$INIT_ST ACT_CKPT_EVERY=$STAGE2_ACT_CKPT_EVERY"
  echo "[stage2-dry-run] FLAGS=$FLAGS --micro-bs 8 --grad-accum 4 --adam-master selective"
  /home/aurelien033/.venvs/q35/bin/python -c "import fla; print('[stage2-dry-run] fla=', fla.__version__)"
  exit 0
fi
exec /home/aurelien033/.venvs/q35/bin/python -I -u /home/aurelien033/aurelius_zero/train_4b_a1b.py \
  $FLAGS \
  --seq-len "$STAGE2_SEQ_LEN" \
  --micro-bs "$STAGE2_MBS" \
  --grad-accum "$STAGE2_GACC" \
  $LIGER_FLAG \
  $V2_FLAGS \
  $CURRICULUM_FLAGS \
  --n-experts 28 \
  --parent-experts 23 \
  --freeze-parent-router \
  --unfreeze-parent-router-step 200 \
  --parent-router-lr-mult 0.2 \
  --topk1-ste \
  --grouped-moe \
  --skip-expert-tau 0.005 \
  --adam-master selective \
  --doc-mask \
  --decoupled-clip \
  --qk-l2-clip-threshold 23.7 \
  --gqa-log-scaling-alpha 0.0 \
  --gqa-log-scaling-n-floor 2048 \
  --manifold-muon-core-cap 12.0 \
  --manifold-muon-retract-rate 0.05 \
  --act-ckpt-every "$STAGE2_ACT_CKPT_EVERY" \
  --act-ckpt-policy "$STAGE2_ACT_CKPT_POLICY" \
  --attn-head-gate \
  --shared-token-gate \
  --gate-lr-mult 10.0 \
  --stream-attnres-only \
  --mtp-weight "$STAGE2_MTP_WEIGHT" \
  --aux-ce "$STAGE2_AUX_CE" \
  --self-kd "$STAGE2_SELF_KD" \
  --gdn-conv \
  --gdn2-decoupled \
  --engram-slots 262144 \
  --engram-dim 128 \
  --cautious \
  --rms-vis-scale \
  --xhc-break-sym \
  --wsd-decay-frac 0.30 \
  --resume-floor "$PREV_STEPS" --keep-ckpts "$KEEP_CKPTS" \
  $RESUME_OR_INIT $SHARD_SWITCH_FLAG \
  --gdn-horizon-max "$STAGE2_GDN_HMAX" \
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
  --ns-steps-cooldown 4 \
  --lr-schedule wsd \
  --warmup-steps 500 \
  --val-every "${STAGE2_VAL_EVERY_OVERRIDE:-250}" \
  --ckpt-every "${STAGE2_CKPT_EVERY_OVERRIDE:-500}" \
  --router-bias-lr 2e-4
