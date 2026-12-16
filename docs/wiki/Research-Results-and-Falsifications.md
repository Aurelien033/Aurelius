# Research Results and Falsifications

Aurelius publishes both confirmed wins and falsifications/nulls.

## Published Wins & Replications

| Study | Date | Finding |
|---|---|---|
| **SISA Follow-Up (Qwen & Mistral-7B)** | `2026-11-25/29` | Margin-based admission **PASSED** (`24/32` benefit, `0` harm on Qwen; replicated `24` benefit, `0` harm on Mistral-7B). |
| **P3 RLVR from-base (Aurelius-9B)** | `2026-12-05` | **PASS / REAL** (`n=840`): **`+4.77 pp` Mean4** (Code `+10.00`, Science `+5.00`, Cyber `+2.00`, Math `+2.08`). |
| **Distillation v3 (Aurelius-9B)** | `2026-12-05` | Length-balanced KD cut truncations `69%` (`36 → 11`), **`+0.77 pp` Mean4**, `0` real drops. |
| **112-Byte Conditional-28 ValueReadout** | `2026-12-12` | **`-1.74%` PPL** on `65,536` held-out targets (`32/32` shards, `+59` correct / `+31` novel); **`-2.06%`** post-restart. Caveats: no clear 32-token rollout win, `-8` on digits, `3.56 ms/tok` Python prototype. |
| **5-Branch DiLoCo Pre-Merge & MXFP4** | `2026-12-12/13` | `538` keys / `0` non-finite deltas (`recommended_max_outer_lr = 0.0728`); Muon keeps MoE kurtosis at `2.438` (`19.606 dB` MXFP4; Hadamard *hurts* `-0.701 dB`). |
| **Kaggle `acct2` Self-OPD + LoRA Pilot** | `2026-12-15` | `lora_all_linear_r16` beat `lora_attn_only_r16` (`1.1376` vs `1.1412` at `p3`). `self_opd_all_r16` cut `p1` `1.3156 → 1.1665`; `r=1` hit `1.1751` (`94%` of `r=16` gain). |

## Systems & Precision Audits (2026-12-12)

- **BF16 RMSNorm Freeze**: `87,168 / 87,168` weights stuck at `1.0` across steps `14,000–15,500`; fixed via FP32 `--adam-master`.
- **xHC Lane 2/3 Collapse**: `7,104 / 7,104` outputs bitwise identical; fixed via `--xhc-break-sym` + `--xhc-orth-weight`.
- **Block-15 `RMS ≈ 1,341`**: Fixed via `stopgrad(RMS(h))` scaling (`--rms-vis-scale`).
- **Hierarchical `23 → 28` Upcycling**: `0` changed logits / `0` flips across `201,326,592` BF16 logits (`100/100` new experts reached).
- **`ChunkGDN` Remainder Parity**: `T=44` FP32 `max_diff = 1.9e-6`, `0` top-1 flips.

## Published Nulls, Divergences & Falsifications

- **SISA Top-1 Admission Rule**: Failed pre-registered check (kept published as null).
- **Rejection-SFT (`2026-09`)**: Within noise (`+0.8pp` / `+1.2pp`, round-2 `-7.2pp`).
- **`TRACE_PLAN` Ordered Two-Pointer Selector (`2026-12-12`)**: **FALSIFIED (`0/6` criteria passed)** across `4,032` prompts; `single` and `relative` won.
- **Unrestricted-48 ValueReadout (`2026-12-12`)**: Rejected (`-142` fewer correct first occurrences).
- **Dec 6–12 Canary & Pilot Nulls**: `muon_mom=0.97` (`NaN`), `z_loss >= 1e-3` + `aux_draft=0.15` + `softcap=30` (`NaN`), raw FIM without sentinels (regressed), `loop2-depth-dropout` / `sage_clr` / `crosspass_r16` (rejected), `OpenThoughts-114k` (`dup_frac = 0.998`).
- **Self-OPD Pass-3 Anchor Caveat (`2026-12-15`)**: Optimizing Pass-1 alone regressed Pass-3 (`1.1902 → 1.2084`), proving Stage-3 Self-OPD requires a Pass-3 CE anchor.
- **Unnormalized `CO-CPAR` BF16 Overflow (`2026-12-15`, Kaggle `acct1`)**: `co_cpar_only` regressed `p2` (`6.9378 → 6.9674`) and hit `NaN` at `p4` due to quadratic `silu(w_h(hs))*w_m(m)` growth (`co_cpar_ssbr_mono` still proved `SSBR` cut `core_mean_cond` `9.5×`: `2,555.51 → 268.76`). Caught before Stage-2: `--co-cpar` disabled in `run_stage2_1b_leg.sh` and `CrossPassAttnResCtrl` patched with RMSNorm.
- **Stage-2 Zero-Shock & Security Audits (`2026-12-15`)**: `audit_stage2_readiness.py` caught `--use-value-norm-no-gamma` as the sole non-zero-shock flag (`0.0135` step-0 shock); removed from `run_stage2_1b_leg.sh` (`zero_shock_diff=0.0` verified). Upgraded `serde_json` `1.0.151→1.0.157` (`cargo audit` exit `0`).
- **Kaggle Isolated v2 & Anchored Self-OPD (`2026-12-15`)**: `ssbr_only` (`p2=6.9245, cond=288.0`) and `eed_wd_only` (`p2=6.9227`) both beat `seq_loop_base` (`6.9378`), while `co_cpar_rmsnorm` was finite (`p4=6.9651`) but rejected (`p2=6.9428`). `anchored_opd_r16` improved all 3 passes (`p1=1.1804, p3=1.1396`), with `r=1` capturing `88%` of the gain.

## Wizard GPU Tournament (2026-12-15)
- `kaggle_wizard_a1_20261215.json`: `champ_plus_ss_aste` won all 4 passes (`p1=6.9563, p2=6.9229, p3=6.9277, p4=6.9422` vs `6.9808/6.9410/6.9380/6.9483`). `dp_gdn` & `snrl` slightly behind on Stage-2 LM (kept opt-in).
- `kaggle_wizard_a2_20261215.json`: `dp_gdn` beat `gdn_baseline` on Mod-4 parity (`1.3332` vs `1.3445`); `wizard_all_swa3` hit `1.0846` on `p2`.
- `kaggle_wizard_wave2_a2_20261215.json`: `plus_zs_sgda` beat `control_wizard_a2` on `p2/p3/p4` (`1.4003/1.4057/1.4313` vs `1.4026/1.4125/1.4381`); `plus_rnt_1e3` lagged (`p2=1.4363`, kept opt-in).

## Stage-2 Combo, Stage-3 CUDA & Speculative Inference (2026-12-16)
- `kaggle_stage2_combo_a1_20261216.json`: `full_locked_stage2_combo` (`SS-ASTE + ZS-SGDA + GDN-Gate-Thermostat 1e-3 + NorMuon + SSBR + EED-WD`) **crushed** `champ_plus_ss_aste` across all 4 passes (`p1=6.9750 vs 7.0416`, `p2=6.9432 vs 7.0210`, `p3=6.9524 vs 7.0207`, `p4=6.9743 vs 7.0316`, `dead_routed_frac=0.0`).
- `kaggle_stage3_cuda_a2_20261216.json`: `STAGE3_CUDA_BATTLE_PASS: true` (`r=16` & `r=1` OPD zero-shock `0.0`, `0.78 GB` peak VRAM, `azr_smoke` 4/4 PASS, `rlvr_r1` `0.565 GB` peak VRAM).
- `eval_ckpt_025000.json`: `val_loss_p2 = 3.6975` (`val_ppl_p2 = 40.34`, improved from `3.7205` at step `22,000`).

- `kaggle_spec_rlvr_a2_20261216.json`: `BENCH_CUDA_PASS: true`, `lossless_parity: true`, `spec_p1_p3 = 11.42 tok/s` vs `greedy_p3 = 7.41 tok/s` (**`1.541×` CUDA speedup** at `accept_rate=0.8621`), `STAGE3_RLVR_REAL_LOOP_PASS: true` on CUDA (`rank=1, wrapped_layers=68`).
- `kaggle_stage2_lr_sweep_a1_20261216.json`: `muon_lr=0.015` **swept all 4 passes** (`p1=7.1740, p2=7.1364, p3=7.1437, p4=7.1671`), beating `0.012` (`p2=7.2160`) and `0.020` (`p2=7.1994`) — `--lr-muon 0.015` confirmed locked in `run_stage2_1b_leg.sh`.
