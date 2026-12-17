#!/usr/bin/env bash
set -euo pipefail

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY_RUN=1
fi

ROOT="/home/aurelien033/aurelius_zero"
PY="/home/aurelien033/.venvs/q35/bin/python"
PIP="/home/aurelien033/.venvs/q35/bin/pip"

if [ "$DRY_RUN" -eq 0 ] && pgrep -f "train_4b_a1b.py" >/dev/null 2>&1; then
  echo "ABORT: live train_4b_a1b.py detected. Wait for Stage-1 Leg 1F to finish first." >&2
  exit 1
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[DRY-RUN] $PIP install --no-deps liger-kernel==0.8.7"
  echo "[DRY-RUN] $PY LigerFusedLinearCrossEntropyLoss parity check"
  echo "[DRY-RUN] $PY $ROOT/gb10_stage2_speed_canary.py"
  exit 0
fi

"$PIP" install --no-deps "liger-kernel==0.8.7"
"$PY" - <<'PY_LIGER'
import torch, torch.nn.functional as F
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
torch.manual_seed(0)
w = torch.randn(32768, 256, device="cuda", dtype=torch.bfloat16)
x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
t = torch.randint(0, 32768, (64,), device="cuda")
l_ref = F.cross_entropy(F.linear(x, w).float(), t)
l_lig = LigerFusedLinearCrossEntropyLoss()(w, x, t).float()
diff = float((l_ref - l_lig).abs().item())
assert diff < 1e-3, f"Liger CE parity failed: {diff}"
print(f"LIGER_CE_PARITY_PASS: diff={diff:.6f}")
PY_LIGER

"$PY" "$ROOT/gb10_stage2_speed_canary.py"
