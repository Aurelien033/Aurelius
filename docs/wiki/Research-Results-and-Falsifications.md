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

## 2026-12-18 Kaggle Foundry Tournament & Blackwell GB10 Audits

### Confirmed Wins
- **`k1_to_k2` curriculum** (`kaggle_foundry_k1_to_k2_curriculum_20261218.json`): `k1_50pct_then_k2` beat `pure_k2` by `-0.270` nats (`5.2248 vs 5.4950`, `1,352.1 vs 1,060.0 tok/s`); `k1_75pct_then_k2` hit `5.1266` (`1,490.3 tok/s`, **`+40.6%`** speed). **Deployed live** via `--train-loop-passes`.
- **`aux_only_fast`** (`kaggle_foundry_mtp_aux_kd_ablation_20261218.json`): `mtp=0, aux_ce=0.10, self_kd=0` beat `full_mtp_aux_kd` on both speed (`1,091.5 vs 1,033.8 tok/s`) and loss (`5.4550 vs 5.4815`). **Deployed live**.
- **`pccbxhc_gated_graft`** (`kaggle_foundry_pccbxhc_stage2_graft_20261218.json`): `graft_loss_diff = 0.0`; beat `base_continue` across all 4 passes (`p1: 5.0813 vs 5.1073`, `p2: 5.0760 vs 5.0984`, `p3: 5.0930 vs 5.1160`, `p4: 5.1124 vs 5.1378`). **Promoted for Legs 5–8** (`pass_idx < 2` gate).
- **`relph_symploop`** (`kaggle_foundry_relph_dualot_regpolar_20261218.json`): beat `baseline_euler_bb_pe5` on every pass `p1..p6` (`p2: 5.6007 vs 5.6035`, `p6: 5.6912 vs 5.7080`, `-0.0168` nats), lower router TV (`0.2758 vs 0.2861`), negligible speed cost (`1,350.6 vs 1,353.3 tok/s`). **Promoted for Legs 5–8**.
- **`omni_moextend_graft`** (`kaggle_foundry_omni_moextend_graft_20261218.json`): `text_zero_shock_diff = 0.0` confirmed (`8 → 12` experts).
- **Knapsack-DP Checkpointing** (`gb10_knapsack_ckpt_profile_20261218.json`): `+729.7 ms/mb` (`+0.86%`) at `seq_len=4096` (`mbs=8`, `(2,7)` vs `(6,1)`). **Default for Legs 2–8**.
- **GDN `seq_len=4096/8192` Stability Audit** (`gdn_seq4096_stability_audit_20261218.json`): Cleared Subagent B's synthetic `NaN` flag; **all CPU (`2048, 4096`) and CUDA (`2048, 4096, 8192`) cases finite** (`fla_chunk_gdn_active=true`, `peak_gib=1.371`).
- **`Spinor-GDN` non-Abelian state tracking** (`kaggle_foundry_spinor_gdn_pilot_20261218.json`, 19/19 Kaggle jobs complete): **`s3_word_acc = 0.3607`** vs `0.2076` (`std_gdn`, **`+15.3 pp` / `1.74×`**) and `0.1965` (`gdn_data_phase_key_only`); `z3_mod3_acc = 0.3546 vs 0.3470`. LM `p2 = 5.5301 vs 5.5004` (`std_gdn`) — kept opt-in for formal/Stage-3+ research.
- **Colab `V5E1` `pass_extrap_reg`** (`colab_tpu_pass_extrap_reg.json`, `7,688–10,377` steps): **`stochastic_k123`** monotonically improved from `p1=4.5273` to **`p6=4.4285`** (**`-1.1513` nats** vs `k1k2_base` `5.5798`); **`cayley_pass_gated`** independently replicated `Gated-PC-CBxHC` (`p2=4.5782 vs 5.0120`, `-0.4338` nats).
- **Colab `V5E1` `k1k2_switch_sweep`** (`colab_tpu_k1k2_switch_sweep.json`, `9,576–11,000` steps): **`switch_0.50`** won multi-pass extrapolation `p3..p6` (`p3=4.9475, p6=5.4649` vs `switch_0.00` `p6=5.8351`), validating the Leg 4→5 `50%` switch point (`switch_0.70` regressed all passes).
- **Stage-2 Step-824 `cu_seqlens` EOS Overflow Fix**: `train_0001.bin` offset `3,999,648` had `30,286` consecutive `EOS` tokens → `N*HV = 484,592 > 65,535` CUDA `gridY` crash. Fixed in `_build_doc_metadata` (consecutive-EOS collapse + `<= 2048` cap) + `--ckpt-every 500`; `STEP824_CUDA_REPRO_PASS` (`n_docs=16, N*HV=256`).

### Falsifications, Regressions & Caveats (Kept Held / Fixed)
- **`--gqa-log-scaling-alpha 0.1` regression** (`kaggle_foundry_gdn_ctx_ext_20261218.json`): `hmax999_nolog` won `256` (`5.3321`) and `1024` (`6.3324`), whereas `hmax999_log01` regressed both (`5.3854` and `6.3524`, `+0.053` nats). **Disabled (`0.0`)** in `run_stage2_1b_leg.sh`.
- **Standalone dynamic Blackwell FP8 training** (`gb10_fp8_blackwell_canary_20261218.json`): **`recommend_enable_fp8 = false`** (`0.77–0.78×` FWD+BWD vs BF16 due to `273 GB/s` LPDDR5X quant round-trips). Raw `torch._scaled_mm` is `1.71–1.73×` (`148.3 TF/s`), `MXFP8` is `1.65×`, and **NVFP4 (`F.scaled_mm`) is `2.35×` (`150.2 TF/s`)**; `torch._scaled_grouped_mm` is unsupported on `sm_121`.
- **`dualot_moe_eta015` & `adaptive_regpolar_muon`** (`kaggle_foundry_relph_dualot_regpolar_20261218.json`): `dualot_moe` spiked `router_p0_tv = 0.7183` (`vs 0.2861`) and regressed `p2` (`5.6495 vs 5.6035`); `adaptive_regpolar_muon` regressed `p2` (`5.7062`) and slowed throughput (`1,269.9 tok/s`). Both **held**.
- **`fox_gqa` short-context regression** (`kaggle_foundry_fox_gqa_ctm_sync_20261218.json`): Regressed `p1..p4` (`p2: 5.6123 vs 5.5940`) despite slight `1024_p2` edge (`5.1610 vs 5.1670`). **Held** pending dedicated long-context ablation.
- **`ctm_sync_readout` matched falsification** (`kaggle_foundry_ctm_sync_matched_20261218.json`, `20/20` Kaggle jobs complete): Once `aux_ce=0.10` was matched on both arms, `baseline_aux01` beat `ctm_sync_matched_aux01` on every pass and `1024_p2` (`p1: 5.3961 vs 5.4056`, `p2: 5.4231 vs 5.4377`, `p3: 5.4704 vs 5.4978`, `p4: 5.5209 vs 5.5627`, `1024_p2: 5.0086 vs 5.0140`). Confirms the earlier `fox_gqa_ctm_sync` win was an `aux_ce`-omission confounder. Kept **OFF**.

## 2026-12-19/20 Frontier Synthesis, Forensics & Clean GPU Tournament

### Confirmed Wins
- **`Arcee SMEBU` (`smebu_2e4`)** (`kaggle_foundry_smebu_gspo_clean_20261220.json` & `colab_t4_smebu_gspo_clean_20261220.json`): Beat DeepSeek sign bias (`sign_2e4`) across all 4 passes (**`p2: 6.5522 vs 6.6514`, `-0.0992` nats**; vs `no_bias 6.6422`, `-0.0900` nats) with **`3.4×` lower `bias_step_var`** (`8.686e-9 vs 2.9667e-8`). Top post-Leg-1 MoE router upgrade candidate.
- **Frozen-Ref `GSPO + CISPO + DAPO Clip-Higher + TAR`** (`kaggle_foundry_smebu_gspo_clean_20261220.json`): Beat frozen-ref `GRPO` with **`val_loss_p2 = 8.8496 vs 10.2057` (`-1.3561` nats)**, **`+7.4%` mean reward** (`0.0550 vs 0.0512`), and lower KL drift (`1.7136 vs 2.0365`).
- **`Zamba2` Per-Pass LoRA + Decoupled Top-64 Reverse KL** (`kaggle_foundry_zamba_opd_20261220.json`): `zamba_r8x2_dtopk64_rev` won `val_loss_p1` (`6.3012`) and `val_loss_p4` (`6.2995`) with `88.38%` `p1/p3` agreement. **`--opd-reverse` promoted to Stage-3A**.
- **Forward-Hook Apple Expert Coactivation (`hook_coact_001`)** (`kaggle_foundry_bddspark_hfinal_coact_20261220.json`): Lowered `val_loss_p2` by **`-0.0351` nats** (`6.2632 vs 6.2983`) AND reduced `unique_experts_per_8tok` **`4.168 → 3.871` (`-7.1%`)**.
- **`h_final`-Conditioned `BD-DSpark` (`B=8, S=2`)** (`kaggle_foundry_bddspark_hfinal_coact_20261220.json`): **`mean_prefix_accepted_of_8 = 0.562`** (`3.0×` raw-emb `0.188`), `step2_target_greedy_agree = 0.1172`, `lossless_greedy_parity = true`.
- **`Spinor-GDN` Native Stage-2 Graft** (`kaggle_foundry_spinor_relph_stochk_20261219.json`): Exact `graft_loss_diff = 0.0`; beat `base_continue` on all 4 passes (`p4: 5.5192 vs 5.5354`, `-0.0162` nats).
- **Colab `V5E1` `v3_anneal_mix`** (`colab_tpu_v3_anneal_mix.json`): `anneal_only` beat `stable_only` and `mix_50_50` on every pass (`anneal p2: 4.6330 vs 4.7120 vs 5.1415`), confirming pure-anneal switch at Legs 7–8.
- **Colab `V5E1` `muon_ns_steps_sweep`** (`colab_tpu_muon_ns_steps_sweep.json`): `ns_3` swept `ns_4` and `ns_5` (`p2: 4.6899 vs 4.9505 vs 4.9818`).

### Falsifications, Regressions & Honest Nulls
- **`GDHC` short-run regression** (`kaggle_foundry_gdhc_smebu_20261220.json`): Cut `cm_growth_ratio` (`199.998 → 162.187`), but worsened 48-step `val_loss_p2` (`6.3800 → 6.5073`) and added `+0.77 GiB` VRAM. Hold for long-horizon post-Leg-1 ablation only.
- **From-scratch `Spinor-GDN` / `GDHC` stacking** (`kaggle_foundry_liquid_swa_spinor_20261220.json`): `relph_only` (`5.6987`) beat `relph_plus_spinor` (`5.7765`) and `relph_plus_spinor_plus_gdhc` (`5.8934`) at 48 steps. Keep `Spinor-GDN` as a post-warmup graft only.
- **Uncapped BF16 `polar_express_5` on TPU** (`colab_tpu_muon_ns_steps_sweep.json`): Hit `NaN` without `--muon-sr` and manifold cap (`12.0`).
- **Raw-emb `BD-DSpark` (`kaggle_foundry_apple_coact_bddspark_20261220.json`)**: Only `0.188` prefix accepted (`3.0×` worse than `h_final`-conditioned).
- **Earlier 2026-12-20 script bugs (re-run & replaced)**: First `stage_b_smebu` skipped bias updates (wrong `_last_counts` field); first `stage_b_gspo_cispo` recomputed `ref_lp` from live model (`kl=0.0`). Both replaced cleanly in `smebu_gspo_clean_20261220`.

## 2026-12-19 Kaggle Foundry Pilots & End-to-End Chaining
- **`leg5_combo_stochk`** (`kaggle_foundry_leg5_combo_stochk_20261219.json`):
  - **`leg5_plus_stochk123`** beat both `base_k1_to_k2` and `leg5_pccbxhc_relph` across `p3..p6` (`p3: 5.5189 vs 5.5202`, `p4: 5.5372 vs 5.5440`, `p5: 5.5569 vs 5.5702`, `p6: 5.5773 vs 5.5964`), at `+20.4%` VRAM (`4.8476 vs 4.0258 GiB`).
  - `leg5_pccbxhc_relph` at fixed `k=2` beat `p1` (`5.5007 vs 5.5179`) but regressed `p3..p6` (`p6: 5.6292 vs 5.5964`) — **`--relph-symploop` held from Leg 5** pending 5-arm isolation in `run_chained_leg5_suite_20261219.py`.
- **`rlvr_k3_offpolicy`** (`kaggle_foundry_rlvr_k3_offpolicy_20261219.json`):
  - Proper off-policy `pi_old` rollout separation + non-negative Schulman `k3` KL verified (`kl_div >= 28.99 > 0`).
  - **`grpo_k3_beta005`** beat `0.02` by **`-3.97` nats** (`val_loss_p2: 10.3854 vs 14.3596`) with `2.9×` lower `grad_norm_std` (`18.36 vs 53.17`). **Promoted `--kl-beta 0.05` default** in `train_stage3_rlvr.py`.
  - `ht_gscispo_piold_k3_beta005` got best reward (`-7.0671`) and `100%` alive tokens, but `7.6×` higher `grad_norm_std` (`138.91`) — kept **held**.
- **`fox_gqa_longctx` FALSIFIED** (`kaggle_foundry_fox_gqa_longctx_20261219.json`): Gentle retention-bias `FoX-GQA` lost to `baseline_gqa` across **all three** context lengths (`512_p2: 5.0218 vs 5.0040`, `1024_p2: 4.8623 vs 4.8245`, `2048_p2: 4.8667 vs 4.8279`). Kept **OFF**.
- **Chained Leg 5 Mega-Suite** (`kaggle_foundry_chained_leg5_suite_20261219.json`):
  - **5-arm isolation (`stage_a`)**: **`relph_only`** won `p2` (`5.7283 vs 5.7488`, `1,370.9 tok/s`, `4.08 GiB`); **`stochk123_only`** won `p1` (`5.7334`) and `p4..p6` (`5.7845 vs 5.8290`, `+18.3%` VRAM). `pc_cbxhc_only` trailed `base` (`p2: 5.7558`). **Swapped Leg 5 promotion to `--relph-symploop --allow-optin-graft`**.
  - **Off-policy RLVR `k3` sweep (`stage_b`)**: **`kl_beta = 0.20`** swept reward (`-6.7719`), KL (`2.9175`), grad std (`4.17`), and `val_loss_p2` (`7.7226 vs 8.4085` at `0.05`). **Promoted `--kl-beta 0.20`** in `train_stage3_rlvr.py` and `queue.json`.
  - **Cooldown `ns_steps` (`stage_c`)**: **`ns_cd_4`** beat `8` and `10` on all 4 passes (`p2: 6.4150 vs 6.4218`). **Promoted `--ns-steps-cooldown 4`**.
- **Chained Stage-3 Mega-Suite** (`kaggle_foundry_chained_stage3_suite_20261219.json`):
  - **Anchored Self-OPD (`stage_a`)**: **`p1_weight = 0.50`** swept all 3 passes (`p1=6.9910`, `p3=7.0413`, `99.39%` `p1/p3` top-1 agreement).
  - **`Spinor-GDN` `0.1×` rotor LR (`stage_b`)**: **BREAKTHROUGH — swept every metric**: `s3_word_acc = 0.3730 vs 0.2261` (`+14.7 pp`), AND beat `std_gdn` on **all 4 LM passes** (`p1: 6.0289 vs 6.0627`, `p2: 6.0196 vs 6.0541`, **`-0.0345` nats**, `p4: 6.0565 vs 6.0911`). Integrated natively as `--spinor-gdn` in `train_4b_a1b.py`.
- **Linear-KL negative hacking & floored CISPO drift** (`kaggle_foundry_stage3_rlvr_kl_20261218.json`, `kaggle_foundry_ht_gscispo_rlvr_20261218.json`): Linear `logp - ref_logp` went `-0.80` to `-6.01`, driving `val_loss` to `10.68–12.40`. **Fixed in `train_stage3_rlvr.py`** with non-negative Schulman `k3` KL (`>= 0.0`). Floored `w_is >= 0.8` without `pi_old` rollout separation caused `ht_gscispo_k3_kl` drift (`kl_div = 36.038`); **held** pending proper off-policy `pi_old` rollout separation.
- **Theoretical Falsifications**: Naive $H$-table Engram split yields `0 dB` gain (Shannon conservation); naive partial damping in `RelPH-SympLoop` creates a period-2 limit cycle (`align=-1.0`, cured by Cauchy-midpoint brake); Nous DeMo 2D Block-DCT (`cos=0.306` at `100×`) loses to raw Top-K (`0.312`).
