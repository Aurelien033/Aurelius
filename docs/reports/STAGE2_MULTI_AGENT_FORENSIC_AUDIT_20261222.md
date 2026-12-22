# Stage-2 Multi-Agent Forensic Audit & Phase-1 Fixes (2026-12-22)

**Result:** Eight read-only subagents audited live checkpoints, optimizer states, codebase paths, equations, and `45` cross-fleet experiments (`CUDA_VISIBLE_DEVICES=""`). The audit confirmed seven bugs (`B1`-`B7`), falsified four suspected bugs, corrected the `FP32` `polar_express_5` timing estimate, and delivered four proof-backed upgrades. Phase-1 safe fixes are applied and verified without touching live GB10 Stage-2 Leg 1 (`PID 3559626`).

---

## 1. Live GB10 Stage-2 Leg 1 Telemetry & Throughput Root Cause

- **Process**: `PID 3559626` (`stage2_v2_10b_loop2_xhc`), `step 11,960 / 15,259` (**78.4%** at `15:54 EST`), `783,810,560` Stage-2 tokens (`2.784B` active).
- **Hardware**: `NVIDIA GB10`, `73°C`, `55.39 W`, `2437 MHz`, `96%` GPU utilization, `71.79 GiB` peak memory, `0 us` throttling counters.
- **ETA**: Remaining `~3,299` steps complete in `~25.3` hours (`Dec 23 ~17:15 EST`).
- **Throughput shift at `step 5,334`**: Median speed dropped from `2,554 tok/s` (steps `1-5,333`) to `2,363 tok/s` (steps `5,335+`). `leg1.log` shows `torch._dynamo` hit `config.recompile_limit (8)` on stride and branch guards and fell back on dynamic frames.
- **T7 Shield shards**: `v3_stable` (`7.00B` tok), `v3_anneal` (`3.00B` tok), and `v4_hq_anneal` (`2.05B` tok) are intact.

---

## 2. Epistemic Correction: `115.51 TFLOP` Muon GEMM Cost & `PE-Mixed-5`

- **Correction**: Earlier notes claimed full `FP32` `polar_express_5` adds `< 0.5%` step time on GB10. That estimate was wrong because `Muon` orthogonalizes `4.016B` of `4.246B` parameters (`94.58%`), which requires **`115.51 TFLOPs` of GEMMs per step** at `k=5`.
- **Consequence**: Pure `FP32` non-Tensor-Core execution adds `~4-8 s/step` (`+15-28%` wall-time penalty).
- **Solution (`PE-Mixed-5`)**: Compute the `1.01` norm cushion and Step 1 in `FP32`, then run Steps `2-5` in `BF16` on Tensor Cores.
- **SVD Proof (`(1024, 2048)` heavy-tailed, `cond = 3840`)**:

| Variant | FrobErr | `s_max` | `<Q, Qe>/r` | Est. Step Overhead |
|---|---|---|---|---|
| Live `PE-bf16` (4 steps, `norm+1e-7`) | `0.7553` | `1.5602` | `0.3014` | baseline |
| **`PE-Mixed-5` (`FP32` `1.01*norm` + Step 1, `BF16` 2-5)** | **`0.5328`** | **`1.1234`** | **`0.5392` (`+78.9%`)** | **`< 0.15 s` (`+0.5%`)** |
| Full `FP32` `PE-5` | `0.5323` | ~`1.12` | ~`0.539` | `~4-8 s` (`+15-28%`) |

- **Mechanism**: Step 1 has `27x` L1 coefficient cancellation (`8.2872 - 23.5958 + 17.3003`), and Step 5 is the terminal minimax equalizer. Running `1.01*norm` + Step 1 in `FP32` eliminates 7-bit mantissa cancellation and prevents the `x0 = 1.0039 -> 2.6e51` boundary blow-up.

---

## 3. Seven Confirmed Bugs (`B1`-`B7`) & Four Falsified Alarms

| ID | Location | Finding | Severity | Status |
|---|---|---|---|---|
| **B1** | `train_4b_a1b.py:2197-2198` + `split_cut` | `41/100` `split_cut=inf` dead child slots poison `NorMuon` `r_scale.mean()`, crushing active expert LR by **`50x-220x`** (`rn_mean=0.0046`) | CRITICAL | Live in Leg 1 (Phase 2) |
| **B2** | `run_stage2_1b_leg.sh:227` + `train_4b_a1b.py:2025` | `--polar-express` + `--ns-steps 4` drops Step-5 equalizer (`s_max=1.560`); missing `1.01` cushion risks overflow | CRITICAL | Live in Leg 1 (Phase 2) |
| **B3** | `train_4b_a1b.py:1546` + core | Pure `K=1` freezes `routers.1` (`diff=0.0`), causes `10.6x` `xHC` norm shock (`217 -> 2,314`), drifts `val_k2` `+0.114` nats; core `sigma_max` shrank `71-86%` | HIGH | Live in Leg 1 (Phase 2) |
| **B4** | `ckpt_config_utils.py:97,162-165` | Checked `.relph_gamma` instead of top-level `"relph_gamma"`; `_remap_state_dict` masked dropped keys from `incompatible.unexpected_keys` | CRITICAL | **Fixed in Phase 1** |
| **B5** | `dispatcher.sh:22-74` | Tail-requeue launched downstream legs out of order; missing Stage-3/4 scripts in `gb10_busy()` | HIGH | **Fixed in Phase 1** |
| **B6** | `train_stage3_rlvr.py:255-326` | `mod.scale=0` erased Stage-3A OPD under `k3 KL=0.20`; 1-step/rollout gave `ratio===1.0` (GSPO/CISPO/Clip-Higher no-ops) | CRITICAL | **Fixed in Phase 1** |
| **B7** | `run_stage2_1b_leg.sh:89-194` | Dead `--gdn-horizon-max 0.999` in `lean`; `--gqa-log-scaling-alpha 0.0` at `4K/8K`; raw-loss `--rho1-keep-frac 0.65` | MEDIUM | Latent (Legs 5-8, Phase 2) |

### Key Evidence for `B1` (`ckpt_step_011500` Tensor Proof)
- `upcycle_zero_to_4b.py --calib-windows 8` left `split_cut = inf` on `41/100` Pass-0 slots (all `5` child slots in blocks `0, 4, 5, 6, 9, 10, 12`).
- Dead slots keep `v = 0`, giving `r_scale = rsqrt(0 + 1e-8) = 10,000` (versus active `~39-50`).
- Global `r_scale.mean()` (`2,581-9,325`) divides active expert updates by `~200x` (`blk 7 exp 15` `rn_mean = 0.0046`), while dead children sit at `1.07-5.16`.
- Under `--muon-wd 0.005` + `--expert-equinorm-wd 0.05`, `blk 6 exp 17` froze (`cos(W_11500, W_0) = 0.99765`, norm shrunk `369.97 -> 109.38`).
- Measured child divergence (`relF = 0.093-0.134`) is uncorrelated BF16 stochastic-rounding diffusion (`cos(res_23, res_24) = 0.0030`), not specialization.
- **Phase-2 Fix**: Replace global `r_scale.mean()` with Li et al. (`arXiv:2510.05491`) per-expert Frobenius preservation over `dim=(-2,-1)`, freeze `v` on zero-grad experts, and update `split_cut` via online EMA median (`0.995 * sc + 0.005 * batch_median`).

### Key Evidence for `B3` (Core Drift & Spectral Collapse)
- From step `6,250` to `11,750`, `val_loss_k1` improved (`2.325 -> 2.298`), while `val_loss_k2` degraded (`2.1405 -> 2.2221`, peak `2.2543`) and `val_loss_k3` degraded (`2.6313 -> 2.8672`, peak `2.9260`).
- Core `routers.1` and `router_bias[1]` have `0.0` updates.
- Core `sigma_max` collapsed (`blk 6 q_proj: 21.68 -> 2.73`, `z_proj: 37.43 -> 2.28`), leaving `--manifold-muon-core-cap 12.0` inactive.

### Four Falsified False Alarms
1. `ckpt_final` writes full `trainer_state.pt` and resumes cleanly at `15,259` and `61,036`.
2. Unset `STAGE2_ACT_CKPT_FRAC` at Legs 5-8 safely uses `100%` block checkpointing (`~51-54 GiB`).
3. `allow_optin_graft` loads `relph_*` with `0.0` shock.
4. `save_lora_adapter` already creates parent directories.

---

## 4. Cross-Fleet Meta-Analysis Ledger (`45` Completed Suites)

- **Tier-1 Unconfounded Winners (Promote)**
  1. `PE-Mixed-5` + Cautious Muon: `-0.1649` nats `val_loss_p2` vs `ns_3_base` (`-0.0745` vs `ns_3_cautious`, `4,000` matched steps, `0.64` epochs on TPU `V5E1`; see `colab_tpu_muon_ns3_stabilized_pe.json`).
  2. `Arcee SMEBU` smooth momentum router bias: `-0.0992` nats (Kaggle GPU, `28` experts), `-0.0512` nats (Colab `T4`, `3.43x` lower bias variance), equal-step TPU win (`5.0170` vs `5.0330`).
  3. Apple Hook temporal coactivation (`lambda=0.01`): `-0.0351` nats and `-0.297` to `-0.355` fewer unique experts per `8`-token window (`-7.1%` DRAM expert fetches).
  4. Decoupled Top-64 Reverse KL Self-OPD (`Stage-3A`): Already wired in `train_stage3_opd.py`.
- **Tier-2 (Prioritized for Tonight's `1`-Epoch TPU Slots)**
  - `Zamba2` per-pass LoRA (`r=16`) + `stochastic_k`: Flattened `p6 - p2` spread (`+0.409 -> +0.042` nats), lifted `agree_p1_p3` (`46.0% -> 76.2%`), equal-step `r16` beat `r8` by `-0.0325` nats.
- **Tier-3 Cleanly Falsified (Reject)**
  - Baidu `GDHC` scalar decay/erasure: `0.000` nat gain (`+0.020` worse with Cayley) at `+7.5-11.3%` wall-clock cost (`colab_tpu_gdhc_residual_retention.json`).
  - `Canon-A` solo conv: `+0.0495` nats worse (`kaggle_canon_a_solo_a1`).
  - Residual Norm Thermostat (`rnt_1e3`): `+0.0337` nats worse (`kaggle_wizard_a2`).

---

## 5. Four Proof-Backed Breakthrough Designs

1. **Huginn Norm-Matched TBPTD (`Leg 2+`)**: Run Prelude (`0..3`) with grad (`e`), Core Pass 1 (`4..15, k=0`) under `torch.no_grad()` while logging `_pending_counts[0]`, anchor Pass-2 entry via `e + gamma * (s1_sg * RMS(e)/RMS(s1_sg) - e)`, then run Core Pass 2 (`k=1`) + Coda (`16..19`) with grad (`35% K=1 + 65% TBPTD-K2`). Measured CPU proof: **`992` autograd nodes (`3.21M` saved elements = `1.02x` `K=1` memory)** vs `1,525` (`4.88M` = `1.55x`) for full `K=2`, and `~1.10x` compute (saving `~10` GB10 days across Legs 2-4).
2. **Two-Stage Cascade Speculative Decoding (`BD-DSpark` + `PM-SSD`)**: PM-SSD (`Prelude + Core Pass 1` memoized, `Core Pass 2 + Coda` parallel verify) passed `23`-round forced-rejection stress tests with `tok_equal = True` and `max_logit_diff = 1.19e-7` (`+15.3-25.0%` vs Naive `LoopSpec`). On GB10 (`273 GB/s`), any serial `K=1` drafter hits an Amdahl ceiling (`<= 1.16x` over `AR_K2`). Parallel `8`-token `BD-DSpark` (`~0.08 GB`) + Stage-1 Pass-1 early-reject + Stage-2 surviving-prefix PM-SSD projects **`2.3x-2.8x` (`~250-310 tok/s`)** exact lossless `K=2` decoding.
3. **Legs 5-8 Long-Context Hybrid Package + `1 - sqrt(p)` WSD**: Wire `--gdn-horizon-max` into `ChunkGDN` via hard decay clamp plus decay-regulated write `min(1, sqrt((1 - exp(2*g_t)) / (1 - 0.995^2))) * v_tilde`; enable `--gqa-log-scaling-alpha 0.12 --gqa-log-scaling-n-floor 2048` (`1.000x` at `t<=2048`, `1.166x` at `t=8192`); replace raw-loss `--rho1-keep-frac 0.65` with `1.0` (or excess pass loss); use `1 - sqrt(p)` WSD decay.
4. **Frozen-OPD-Anchored Multi-Epoch `GSPO-CISPO` (`Stage-3B`)**: Snapshot `--init-adapter` weights before RLVR updates so `ref_logps` anchors to Stage-3A OPD instead of zero-scale base, and run `--ppo-epochs 3` inner updates per rollout group so off-policy clipping (`ratio != 1.0`) is active (**applied and verified in Phase 1**).

---

## 6. Phase-1 Applied Changes & Phase-2 Transition Protocol

### Phase-1 Fixes Applied Today (Zero Impact on Live Leg 1)
- `ckpt_config_utils.py`: Detect top-level `"relph_gamma"` and compute `raw_unexpected` directly against `sd.keys()` before `strict_trained_keys`.
- `eval_ladder.py`: Create `args.out_json.parent` before writing JSON output.
- `train_stage3_rlvr.py`: Add frozen `--init-adapter` OPD reference snapshot and `--ppo-epochs 3` (verified via `--smoke`: `ref_snap_diff = 0.0`, `ep2_max_ratio_dev = 0.211813`, `chain_adapter_keys = 170/170`).
- `dispatcher.sh` & `queue.json`: Stop tail-requeue on `gb10` (re-insert at HEAD, `limit=12` for `run_stage2_1b_leg.sh`), halt serial `gb10-zero-stage*` jobs on stage failure, add `train_stage3_opd.py`, `azr_selfplay_loop.py`, and `serve_zero_spec.py` to `gb10_busy()`, append `--ppo-epochs 3` to `gb10-zero-stage3b-rlvr`, and gate `gb10-zero-stage2-leg2` on `PHASE2_LEG2_READY.gate` (`serial_barrier: true`).
- `offload_queue.json`: Prioritized `colab_tpu_zamba_per_pass_lora_clean_1ep` (acct `1`) and `colab_tpu_smebu_router_balancing_clean_1ep` (acct `2`) first for tonight's TPU window.

### Phase-2 Checklist (Between Leg 1 End & Leg 2 Start)
1. Patch `train_4b_a1b.py` and `run_stage2_1b_leg.sh`: `NorMuon` per-expert Frobenius preservation + zero-grad `v` freeze; online `split_cut` EMA unfreezing; `PE-Mixed-5` (`--ns-steps 5`); live mid-leg checkpoint pruning; `Arcee SMEBU` + Apple Hook coactivation; Huginn Norm-Matched TBPTD; Legs 5-8 GDN clamp + GQA log-scaling (`0.12`) + `--rho1-keep-frac 1.0` + `1 - sqrt(p)` WSD.
2. Run a 20-step GB10 resume canary; verify zero NaNs and active expert updates.
3. Touch `/home/aurelien033/aurelius_zero/runs/stage2_v2_10b_loop2_xhc/PHASE2_LEG2_READY.gate` to release Leg 2.
