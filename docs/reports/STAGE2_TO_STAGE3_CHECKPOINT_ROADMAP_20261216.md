# Aurelius Zero — Stage-2 to Stage-4 Checkpoint & Next-Steps Roadmap

**Date:** 2026-12-16  
**Baseline:** Live Stage-1 Leg 1F (`PID 1239724`, `3.457B` total / `~1.0B` active, 23 experts, `k=2` looped core) at step `27,154 / 30,518` (`1.780B / 2.000B` tokens, `~26h` remaining).

---

## 1. Pre-Stage-2 Pilot Gates (Running Now)

| Gate | Target | Pass Criterion | Action on Pass / Fail |
|---|---|---|---|
| **Gate 0A: `acct1` ValRes + Canon-A Pilot** | `christienantonio/aurelius-pilot-valres-canon-a1-20261216` (350 steps × 3 arms) | `val_loss_p2` improves over `baseline` with `<5%` step-time overhead | Enable `--attn-value-residual` and/or `--canon-a` in Stage-2 `V2_FLAGS` |
| **Gate 0B: `acct2` TPU v5e-8 Probe** | `aurelius32/aurelius-tpu-v5e-8-probe-a2-20261216` (`8× TPU v5e = 128 GB HBM`) | `TPU_PROBE_PASS == true` & measured BF16 TFLOPS | Launch `train_4b_a1b_tpu_jax.py` DiLoCo burst workers |
| **Gate 0C: Sparse-MoE Pass-2** *(Resolved)* | `kaggle_sparse_moe_a1_20261216.json` | `0.6` frac regressed `+0.0273` val loss for `0.19%` time | **REJECTED** — keep `--loop-sparse-moe-frac 1.0` |

---

## 2. Stage-1 Completion & Evaluation Gate (`2.0B` Tokens)

- **Checkpoint:** `ckpt_step_030518` (`2.000B` tokens, WSD cooldown complete).
- **Decision Gate 1 (Stage-1 Final Eval):**
  - Verify `K=1,2,3,4` loop-pass monotonicity (`val_loss_p2 < val_loss_p1`).
  - Export `safetensors` and run `audit_stage2_readiness.py` (`PASS`).

---

## 3. Stage-2: 4.086B-Total / 1.0B-Active Scaling (`2.0B → 10.0B` Local + `5B–10B` TPU DiLoCo = `15B–20B` Total)

**Data Assets Ready on T7 Shield:**
- `aurelius_zero_shards_stage2_v3_stable` (`149` train shards, `~10.85B` tokens across web/math/code/stem/synth/think)
- `aurelius_zero_shards_stage2_v3_anneal` (`68` train shards, high-quality anneal mix)
- `aurelius_zero_shards_stage2_v2` (`502` train shards, `~25B` tokens)

**8 Local Legs (`15,259` steps / `1.0B` tokens per leg) via `run_stage2_1b_leg.sh`:**

1. **Leg 1 (`2.0B → 3.0B`, steps `0 → 15,259`):**
   - **Gate 2A (Upcycle Zero-Shock):** Hierarchical split `23 → 28` experts (`4.086B` total) + zero-init opt-in gates (`--attn-value-residual`, `--canon-a` if Gate 0A passes). Verify `zero_shock_diff == 0.0` before stepping.
   - **Curriculum (`STAGE2_CURRICULUM=k1_to_k2`):** Legs 1–4 run `--loop-passes 1` for maximum `tok/s` throughput on the `10.85B` v3 stable mix.
2. **Legs 2–4 (`3.0B → 6.0B`, steps `15,259 → 61,036`):**
   - High-throughput `k=1` pretraining on `v3_stable` + periodic `acct1`/`acct2` TPU v5e-8 DiLoCo bursts (`train_4b_a1b_tpu_jax.py` + `diloco_merge.py`) adding `~5B FREE tokens/wk` (`40 FREE hrs/wk`).
   - **Gate 2B (DiLoCo Merge Parity):** Verify merged checkpoint `val_loss` improves over both local and TPU branches before resuming next leg.
3. **Leg 5 (`6.0B → 7.0B`, steps `61,036 → 76,295`) — `k1_to_k2` Transition:**
   - **Gate 2C (`k1_to_k2` Transition):** `run_stage2_1b_leg.sh` switches to `--loop-passes 2` (`STAGE2_CURRICULUM=k1_to_k2`). Verify smooth loss curve and `val_loss_p2 < val_loss_p1` within 500 steps.
4. **Leg 6 (`7.0B → 8.0B`, steps `76,295 → 91,554`):**
   - Full `k=2` looped-core refinement on `v3_stable`.
5. **Legs 7–8 (`8.0B → 10.0B`, steps `91,554 → 122,072`) — Anneal Phase:**
   - **Gate 2D (v3-Anneal Switch):** Auto-switches to `aurelius_zero_shards_stage2_v3_anneal` + WSD cooldown. Verify final Stage-2 `val_loss` and `K=1..4` loop depth scaling.

---

## 4. Stage-3: Long-Context Extension (`2k → 8k → 32k`)

- **Phase 3A (`2k → 8k`):** YaRN / RoPE base scaling + GDN recurrent state continuity across chunks.
- **Phase 3B (`8k → 32k`):** Long-context needle-in-a-haystack (NIAH) + repo-level code/math evaluation gate.
- **Gate 3:** `< 5%` perplexity degradation at `32k` vs `2k` and `> 95%` NIAH recall.

---

## 5. Stage-4: Post-Training & Serving (`ZeroStateCache`)

- **SFT:** High-signal instruction, math, and multi-step reasoning trajectories.
- **RLVR:** Verifiable rewards on math & code (`gsm8k`, `MATH`, unit-tested code) with loop-depth calibration (`K=1` fast path vs `K=2..4` deep reasoning).
- **Serving:** `serve_zero_spec.py` with `ZeroStateCache` (verified **`1.707x`** CUDA speedup on `acct2`).
