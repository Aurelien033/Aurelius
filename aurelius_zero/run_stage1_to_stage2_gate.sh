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

"$PY" - "$EVAL_DIR/stage1_swa_2b.json" "$EVAL_DIR/ckpt_final.json" "$SWA_OUT" "$RUN_DIR/ckpt_final/model.safetensors" "$ROOT/gb10_stage1_handoff_receipt.json" <<'PY_HANDOFF'
import json, sys
from pathlib import Path
swa_j = json.loads(Path(sys.argv[1]).read_text())
fin_j = json.loads(Path(sys.argv[2]).read_text())
swa_p2 = float(swa_j.get("val_loss_p2", 1e9))
fin_p2 = float(fin_j.get("val_loss_p2", 1e9))
winner = "swa" if swa_p2 <= fin_p2 else "final"
selected = sys.argv[3] if winner == "swa" else sys.argv[4]
receipt = {
    "selected_init_safetensors": selected,
    "swa_val_loss_p2": swa_p2,
    "final_val_loss_p2": fin_p2,
    "winner": winner,
}
Path(sys.argv[5]).write_text(json.dumps(receipt, indent=2) + "\n")
print("[handoff]", json.dumps(receipt))
PY_HANDOFF

echo "=== Step 3: 20-step GB10 --act-ckpt-every {1,2,3} Canary ==="
for ACE in 1 2 3; do
  CANARY_DIR="/tmp/gb10_actckpt_canary_${ACE}"
  rm -rf "$CANARY_DIR"
  "$PY" "$ROOT/train_4b_a1b.py" --preset zero-4b-a1b-loop2 --n-experts 23 --top-k 1 --h-exp 1024 \
    --shared-expert --micro-bs 16 --grad-accum 2 --act-ckpt --act-ckpt-every "$ACE" --compile \
    --shards-dir "/media/aurelien033/T7 Shield/aurelius_zero_shards_option_a_2b" \
    --out-dir "$CANARY_DIR" --steps 20 --total-steps 20 --init-from-safetensors "$RUN_DIR/ckpt_final/model.safetensors" || echo "[canary] ACE=$ACE failed/OOM, skipping"
done

"$PY" - "$ROOT/gb10_actckpt_canary_receipt.json" <<'PY_CANARY'
import json, statistics, sys
from pathlib import Path
candidates = {}
best_ace, best_tps = 1, -1.0
for ace in (1, 2, 3):
    mp = Path(f"/tmp/gb10_actckpt_canary_{ace}/train_metrics.jsonl")
    if not mp.exists():
        continue
    rows = [json.loads(line) for line in mp.read_text().splitlines() if line.strip()]
    tps_vals = [float(r["tok_per_s"]) for r in rows if int(r.get("step", 0)) >= 5 and "tok_per_s" in r]
    peaks = [float(r["peak_gib"]) for r in rows if "peak_gib" in r]
    if not tps_vals or not peaks:
        continue
    med_tps = statistics.median(tps_vals)
    max_peak = max(peaks)
    safe = max_peak < 110.0
    candidates[str(ace)] = {"median_tok_per_s": round(med_tps, 2), "max_peak_gib": round(max_peak, 3), "safe": safe}
    if safe and med_tps > best_tps:
        best_tps = med_tps
        best_ace = ace
receipt = {"recommended_act_ckpt_every": best_ace, "candidates": candidates}
Path(sys.argv[1]).write_text(json.dumps(receipt, indent=2) + "\n")
print("[canary-receipt]", json.dumps(receipt))
PY_CANARY
