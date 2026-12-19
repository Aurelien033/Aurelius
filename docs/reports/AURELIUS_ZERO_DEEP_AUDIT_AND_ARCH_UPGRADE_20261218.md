# Aurelius-Zero-4B-A1B Deep Audit & Architecture Upgrade Report (2026-12-18)

## 1. Executive Verdict

**Do we need to improve the architecture to hit our targets?**  
**YES — through surgical, zero-shock upgrades and ruthless cleanup of 40-flag bloat, NOT a from-scratch restart.**

Stage-1 (`stage1_option_a_loop2_xhc`) completed cleanly at **step 30,518 (`2.000B` tokens, `val_loss = 2.0368` at step 30,500)**. Our forensic audit of `train_4b_a1b.py` (3,082 lines), `run_stage2_1b_leg.sh`, `diloco_merge.py`, `eval_ladder.py`, `train_stage3_rlvr.py`, and the live `ckpt_step_030000` weights uncovered **10 concrete, high-impact bugs and architectural bottlenecks** that were silently throttling Stage-1 cooldown, causing `+6.17` nat entry shocks in Stage-2, and inflating DiLoCo merge variance.

---

## 2. Ten-Finding Forensic Code & Checkpoint Audit

1. **BF16 Muon Precision Underflow (`train_4b_a1b.py`)**:
   - *Math*: At `w = 0.15`, BF16 half-ULP is `4.88e-4`. During WSD cooldown (`lr_scale = 0.15`), Muon update RMS is `4.97e-5` (`0.10×` half-ULP) — **100.0% of updates round to exact zero**. Even at peak LR (`0.015`), **85.9%** of updates underflow. Weight decay (`1.12e-5`) is **100% zeroed** at all steps.
   - *Empirical*: Between `ckpt_step_029500` and `ckpt_step_030000` (500 cooldown steps), **97.0% of `experts.w1` and `experts.w2` entries did not change by a single bit**.
   - *Fix*: Added `--muon-sr` (sign-magnitude symmetric BF16 stochastic rounding `_to_bf16_sr`) in `HybridMuonAdamW.step()`.
2. **Stage-2 `router_ss_aste` +6.17 Nat Entry Shock (`run_stage2_1b_leg.sh`)**:
   - *Empirical*: Turning `--router-ss-aste` ON over `ckpt_step_030000` caused `CE` to jump from `4.1482` to `10.3218` (**`+6.1736` nats shock**), because `router_ss_aste` forces forward routing weight to `1.0` instead of `p / detach(p)` when `softmax` is already saturated.
   - *Fix*: Removed `--router-ss-aste` from the default `lean` Stage-2 profile (kept `--topk1-ste` which is zero-shock).
3. **GDN Gate Thermostat Quadratic Explosion (`train_4b_a1b.py` lines 635, 672)**:
   - *Empirical*: On `ckpt_step_030000`, `blk01` and `blk02` have `max|a_raw| = 153.8` and `117.5`. The quadratic penalty `relu(|a| - 6)^2` added **`+24.059` nats** to the loss (`mean = 1002.5` across 24 GDN evals).
   - *Fix*: Replaced `.pow(2)` with bounded-gradient `F.smooth_l1_loss(..., beta=2.0)`.
4. **Pre-Coda vs Post-Coda Multi-Pass Supervision (`train_4b_a1b.py`)**:
   - *Empirical*: On `ckpt_step_030000`, `pre_coda_CE = 6.1548` vs `post_coda_CE = 4.0874` (`2.07` nats gap). Supervising `aux_ce` / `self_kd` / `loop_mono` on pre-Coda states forces Pass-1 to speak in Coda-output space.
   - *Fix*: Added `--post-coda-aux` flag to run the 4-layer Coda (`blocks[16:20]`) on `p1_h` and intermediate `pass_h_list` states.
5. **3D `BatchedExperts` Aspect-Ratio & Cautious Mask Bugs (`train_4b_a1b.py` lines 1946–1950)**:
   - `BatchedExperts` has shape `(E, d_in, d_out)` (transposed relative to 2D `nn.Linear(d_out, d_in)`). Fixed aspect-ratio scaling (`p.shape[-1] / p.shape[-2]` for 3D) and per-expert `mask.mean(dim=(-2, -1), keepdim=True)` for `--cautious`.
6. **Muon Exclusion List Gaps (`train_4b_a1b.py` line 1824)**:
   - Added `canon_conv`, `diff_gate_proj`, `ouro_halt_head`, `phase_down`, `phase_up`, `co_cpar`, `u_proj`, `mtp_proj` to the AdamW exclusion list.
7. **Silent Telemetry & Hardcoded Cooldown Cutoff (`train_4b_a1b.py` lines 3003, 3041, 3052)**:
   - Fixed `moe_avg_k` reading `_last_k2_t` (was always `1.000`), replaced hardcoded `0.85` with `1.0 - args.wsd_decay_frac`, and added `gdn_aw_norm` logging.
8. **DiLoCo Round-1 Nesterov 1.9× Overshoot (`diloco_merge.py` lines 183–202)**:
   - On Round 1 (`prev_v` empty), `avg_d + outer_mom * v` evaluated to `(1 + 0.9) * avg_d = 1.9 * avg_d`, explaining the `+0.27` nat regression in `kaggle_foundry_diloco_a2_20261217.json`. Fixed to use `avg_d` on Round 1.
9. **Broken `eval_associative_recall` (`eval_ladder.py` lines 39–70)**:
   - Was running 1-pass `pass_idx=0` instead of `forward_logits(m, seq, n_passes=m.cfg.loop_passes)`. Fixed.
10. **Broken `train_stage3_rlvr.py` KL Penalty (`train_stage3_rlvr.py` line 218)**:
    - Was subtracting `-kl_beta * logp` (entropy bonus / reward hacking) instead of `kl_beta * (logp_tok - ref_logp_tok).mean()` against the frozen base model (`scale=0.0`). Fixed.

---

## 3. Quantitative Physics & Prior-Session Synthesis

- **Stage-1 Empirical Scaling Law** (264 plateau points, `0.026B → 1.697B` tokens):  
  $$L(D_B) = 1.6150 + 0.6441 \cdot D_B^{-0.3729} \quad (\text{RMSE} = 0.05384)$$
  WSD cooldown (`1.704B → 1.973B`) dropped `2.1496 → 2.0390` (`-0.1106` nats; `2.0368` at step 30,500).
- **GDN Recurrent State Capacity**: `hd = 128` (`15` GDN layers = `240` heads = `15.0 MiB` FP32). Operational capacity `~64` pairs/head (`15,360` aggregate).
- **Engram Collision SNR**: At `N = 262,144` (`64 MiB`), `2M` active n-grams give `λ = 7.63` (`SNR = -8.8 dB`). Scaling to `N = 1,048,576` (`256 MiB`) improves SNR by `+6 dB`.
- **GB10 Roofline**: `100 TFLOP/s` BF16, `273 GB/s` LPDDR5X (`ridge = 366.3 FLOP/byte`). Stage-1 ran at `2,380 tok/s` (`20.2%` MFU). Switching Stage-2 default from `full` (30+ flags) to `lean` (`13` verified flags + `mbs=16, gacc=2`) avoids `~1,600 tok/s` (`57.9` days/8B) and targets `~3,800 tok/s` (`24.4` days/8B, accelerated further by TPU/Kaggle DiLoCo).
- **Completed Foundry Pilots**:
  - `colab_tpu_ssbr_lr_sweep.json`: `ssbr_020_2e3` won **`4.7622` p2** vs `5.8297` (`-1.0675` nats!).
  - `kaggle_foundry_cfp_loop_20261218.json`: `k1k23_adaptive_ssbr_cfp` beat `stoch` across all passes `p1..p6`.
  - `kaggle_foundry_muon_wd_sweep_20261218.json`: `wd_005_eq05` (`muon_wd=0.005, equinorm=0.05`) won `p1..p4`.
  - `kaggle_foundry_grow_parity_20261218.json`: `cuda_zero_shock_diff = 0.0`.

---

## 4. Verification Gates & Pushed Kaggle Pilots

All 6 CPU/readiness verification gates **PASSED** after final edits:
- `train_4b_a1b.py --test-resume`: **PASS** (includes `_to_bf16_sr` unbiasedness & `post_coda_aux` finiteness)
- `audit_stage2_readiness.py`: **PASS** (`flags_verified: 13`, `zero_shock_diff: 0.0`)
- `grow_aurelius_zero.py --self-test`: **PASS** (`finegrained_split: 4.77e-07`)
- `diloco_merge.py --self-test`: **PASS** (Round-1 Nesterov fix verified)
- `serve_zero_spec.py --smoke`: **PASS** (`ce_diff: 0.0`, `lossless_parity: true`)
- `train_stage3_rlvr.py --smoke`: **PASS** (`pg_loss: 0.1085`)

**Pushed Kaggle GPU Pilots (`offload_pipeline.py --once`)**:
- `kaggle_foundry_pccbxhc_gated_20261218` (fixed `xHCSinkhorn` patch) — **RUNNING** on `acct2`
- `kaggle_foundry_muon_sr_postcoda_20261218` (BF16 SR + Post-Coda cooldown ablation) — **RUNNING** on `acct2`
- `kaggle_foundry_finegrained_split_20261218` (`E24, k2, h192` vs `E12, k1, h384`) — **QUEUED**
- `kaggle_foundry_xhc_vs_single_20261218` (`xHC` vs single-stream) — **QUEUED**
