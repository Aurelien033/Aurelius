# Aurelius-Zero Deep Architectural Audit & Breakthroughs (2026-12-23)

**Scope:** Cross-subsystem audit of `AureliusZeroLM` (`4.086B`, `28` experts, `d=2048`, `3:1` ChunkGDN:GQA, `loop_prelude=4, loop_core=12, loop_coda=4`), `HybridMuonAdamW`, `LoRAMuon`, `serve_zero_spec.py`, Stage-3 OPD/RLVR/AZR, GB10 Blackwell (`sm_121`) systems, and adversarial falsification across `96` cloud JSON reports.

---

## 1. Proven vs Falsified vs Untested Evidence Matrix

### A. Proven Wins (Controlled Equal-Step Hardware Runs)
| Mechanism | Evidence Source | Measured Delta | Status in Aurelius-Zero |
|---|---|---|---|
| **Cautious Muon** | `colab_tpu_muon_ns3_stabilized_pe.json`, `colab_tpu_pe_mixed5_s8_vs_frob.json` | **`-0.0904`** (`4.4728` vs `4.5632` NS-3); **`-0.0529`** (`4.2104` vs `4.2633` PE-S8) | Active (`--cautious`), but post-orth application breaks polar spectrum |
| **`PE-Mixed-5-S8`** | `colab_tpu_pe_mixed5_s8_vs_frob.json`, `kaggle_v2_pe_s8_normuon_20261222.json` | **`-0.0068`** TPU; **`-0.0223`** w/ NorMuon-v2+Cap (`6.5542` vs `6.5765`) | **Patched into Leg 2** via `apply_leg2_wave_b_patch.py` |
| **LFM-3 Per-Head Output Gate** | `colab_tpu_liquid_tri_hybrid_swa_conv.json`, `colab_tpu_pe_s8_cautious_combo.json` | **`-0.0533`** (`4.2495` vs `4.3028`); **`-0.0337`** on S8+Cautious (`4.1767`) | Active (`--attn-head-gate`) |
| **Multi-Scale ChunkGDN (`0.70..0.999`) + GQA Log-Scale** | `kaggle_v2_multiscale_gdn_gqa_20261222.json` | **`-0.0637` / `-0.0609` / `-0.0444`** at `256/512/1024` | **Patched into Leg 2** (`gdn_long_memory_init`); GQA log-scale queued for Legs 5-8 |
| **Full `K=2` BPTT (`35/65` switch)** | `colab_tpu_huginn_tbptd_v2_vs_full_k2.json`, `kaggle_v2_tbptd_relph_20261222.json` | **`-0.1073`** at P2 vs `k1_only` (`4.2885` vs `4.3958`) | Currently forced to `K=1` in Legs 1-4 (`k1_to_k2`) -> **restore `K=2` early** |
| **Stochastic `K` (`1,2,3`, NO Zamba)** | `colab_tpu_pe_s8_cautious_extrap.json`, `colab_tpu_pe_s8_cautious_best_stack.json` | **`-0.1442` at P6** (`4.2798` vs `4.4240`), `agree_p1_p2=0.9153` | Isolate to a short post-Leg-4 depth-extrapolation leg (`+0.0392` P2, `+31.4%` time) |
| **Arcee SMEBU (`2e-4`)** | `colab_tpu_smebu_router_balancing_clean_1ep.json`, `kaggle_foundry_smebu_gspo_clean_20261220.json` | **`-0.0107`** TPU; **`-0.0900`** Kaggle | **Patched into Leg 2** (`cap_smebu_v2` + finite `split_cut` guard) |
| **Apple Hook Coactivation (`lambda=0.01`)** | `kaggle_foundry_bddspark_hfinal_coact_20261220.json` | **`-0.0351`** (`6.2632` vs `6.2983`), `-7.1%` unique experts/window | Queued for Stage-2 Legs 3-8 / Aurelius v2 |
| **HyperMoE (`B=8, r=16`)** | `kaggle_wave3_hypermoe_spectral_20261223.json` | **`-0.0602` nats** vs independent MoE at `1.78x` smaller MoE bytes (`4.516 MB` vs `8.016 MB`) | Queued for Aurelius v2 & pretraining ablation |
| **TTT-Fixed Fast Weight (`L=64..512`)** | `kaggle_wave3_ttt_fixed_hyperball_20261223.json` | **`+0.7446`** cosine gain at `L=64` (`0.7370` vs `-0.0076`) | Synthetic recall verified; LM pretraining ablation running |

### B. Falsified on Real Hardware (DO NOT SHIP)
| Candidate | Source JSON | Failure Mode |
|---|---|---|
| **Huginn TBPTD (raw & norm-matched)** | `colab_tpu_huginn_tbptd_v2_vs_full_k2.json` | **`+0.3488` / `+0.4194`** nats worse (`4.6373` / `4.7079` vs `4.2885`) |
| **Zamba2 Per-Pass LoRA (`r8`/`r16`)** | `colab_tpu_zamba_per_pass_lora_clean_1ep.json`, `colab_tpu_pe_s8_cautious_best_stack.json` | **`+0.0072..+0.0505`** worse P2, **`+0.087..+0.136`** worse P6 (time-cap multi-epoch confound exposed) |
| **LFM-3 Conv7 & Tri-Hybrid SWA128** | `colab_tpu_liquid_tri_hybrid_swa_conv.json` | **`+0.5491` / `+0.5106`** worse (`4.8519` / `4.8134` vs `4.3028`) |
| **`PE-Mixed-5-Frob`** | `colab_tpu_pe_mixed5_s8_vs_frob.json` | Collapsed to **`10.3972`** (`ln(32768)` uniform logits) |
| **Hyperball (`MuonH`) & `XSA` (current stack)** | `kaggle_wave3_ttt_fixed_hyperball_20261223.json`, `kaggle_wave3_diloco_h100_muloco_20261223.json` | **`+0.0160`** (`5.2302` vs `5.2142`) & slower; `XSA` **`+0.0251`**; DiLoCo Hyperball `7.28..8.01` vs Linear `4.96..5.93` |
| **Decoupled Top-64 Self-KD (Pretrain)** | `colab_tpu_opd_topk_self_distill_pretrain.json` | **`+0.0105`** worse P2 (`4.2920` vs `4.2815`) and `+40%` slower; keep strictly for Stage-3 OPD |
| **GDHC Decay / Erasure / Cayley** | `colab_tpu_gdhc_residual_retention.json` | `0.000` gain (`+0.020` worse w/ Cayley) at `+7.5-11.3%` cost |
| **PC-CBXHC & FoX-GQA & Spectral Mem** | `kaggle_foundry_chained_leg5_suite_20261219.json`, `kaggle_foundry_fox_gqa_longctx_20261219.json`, `kaggle_wave3_hypermoe_spectral_20261223.json` | All negative or neutral (`+0.0070`, `+0.0378`, `-0.001..+0.003` cos) |

---

## 2. Deep Subsystem Diagnostics (Leg 1 `ckpt_final` & Codebase)

1. **ChunkGDN Decay Collapse (`gdn_alpha_med=0.4998`, `gdn_aw_norm` `-37%`)**:
   - `gdn_long_memory_init` was `False` in `lean`, so `a_proj.bias = 0` (`alpha = exp(-softplus(0)) = 0.50`, 1-token half-life).
   - `HybridMuonAdamW` routed `a_proj` into `adam_base` with `adam_wd=0.03`, shrinking `a_proj.weight` by 37% (`6.356 -> 3.998`).
2. **`gdn2_erase` / `gdn2_write` Spectral Blowup (`sigma_max = 175.745`, `13` core tensors `> 12.0`)**:
   - Zero-initialized `2048x2048` layers excluded from Muon, `adam_master="selective"` FP32 masters, and `manifold_muon_core_cap=12.0`. Radial-drift invariance in `c_sc` pushed singular values to `175.7`, saturating `2 * sigmoid(W x)`.
3. **Loop-Core Pass Divergence (`val_loss_p1=2.0199 -> p2=2.2048 -> p3=2.5706 -> p4=3.0739`) & `xhc_s23_diff` `23.4x` Drift**:
   - `STAGE2_CURRICULUM=k1_to_k2` forced `--train-loop-passes 1` for Legs 1-4, leaving `pass_emb[1]` and `routers[1]` untrained.
   - `xHCSinkhorn` left `h_pre` and `h_post` unconstrained (no `sigmoid` / `2*sigmoid` mHC bounds), causing exponential bilinear saddle escape between streams 2 and 3 (`0.00206 -> 0.04823`).
4. **MoE `split_cut` Dead Slots (`0.6375` active) & Router Orthogonality (`cos=0.0884`)**:
   - `102/160` finite `split_cut` entries (`p0=0.59, p1=0.7167`); `inf` slots permanently starve child experts, and `update_router_bias()` never balances `split_cut`.
5. **GB10 Throughput (`-18.6%`: `2,549 -> 2,091 tok/s`) & `342.34 GB` Unpruned Checkpoints**:
   - `val_every=250` ran `bs=1` inside `torch.compile`, tripping `recompile_limit=8` and forcing eager fallback.
   - `_prune_after_restore` only ran at startup, never after periodic `save_ckpt` (`19` dirs = `342.34 GB`).
   - `STAGE2_ACT_CKPT_FRAC=0.70` left `23.21 GiB` unused (`71.79 / 95 GiB`); `0.55` targets `~87.5 GiB` safely.
6. **Stage-3A/3B Gaps**:
   - `train_stage3_opd.py`: `--ext-teacher-weight` is dead; runs off-policy on `train_bin` rather than student-sampled OPD.
   - `train_stage3_rlvr.py`: `loss_gspo` (`L208`) re-introduces length bias; `rollout_passes = min(2, ...)` starves Pass-3 LoRA.

---

## 3. Top-10 Highest-ROI Implementations (Ranked by Expected `val_loss` Gain / Risk)

1. **NorMuon-v2 Per-Expert Frobenius Fix + `a_proj` `wd=0.0` + `gdn2_erase/write` FP32 Master & Spectral Cap `<= 4.0`** (Very Low risk; fixes P1 decay collapse and `sigma_max=175.7`).
2. **Reorder `NorMuon` + `Cautious` BEFORE `PE-Mixed-5-S8`** (Very Low risk; preserves exact unit-singular-value polar spectrum while keeping `-0.05` to `-0.09` Cautious gain).
3. **Restore Full `K=2` BPTT (`35/65`) + Bounded mHC (`h_pre=sigmoid`, `h_post=2*sigmoid`, 10 Sinkhorn steps) + Lyapunov Contractive `beta_k`** (Low risk; recovers `-0.1073` nats and eliminates `23.4x` `xhc_s23_diff` escape).
4. **GB10 Systems Bundle: Periodic `_prune_ckpts`, `torch.compiler.disable()` on Val, `act_ckpt_frac=0.55`, `bincount`, Fused `w13` `F.grouped_mm`** (Very Low risk; recovers `+18.6%` to `+40%` throughput and prevents `4.15 TB` disk exhaustion).
5. **Heal `split_cut` (`0.6375 -> 1.0`) + Online `split_cut` EMA + Enable `moe_dynamic_top_p=0.55` (`dyn_k2_gate=0.25`) + Align `routers[0..1]`** (Low risk; unlocks `36.25%` starved child expert capacity).
6. **Multi-Scale `ChunkGDN` (`0.70..0.999`) + `GQA Log-Scaling` (`alpha=0.12`, `n_floor=2048`) + Selective NoPE (Layer 19)** (Low-Medium risk; `-0.0609` nats + clean `2K -> 128K` context extension).
7. **Apple Hook Temporal Coactivation (`lambda=0.01`)** (Low-Medium risk; `-0.0351` nats and `-7.1%` expert thrashing).
8. **Stage-3A True On-Policy Trajectory Repair (`NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` / `Qwen3-30B-A3B`) + Pass-3 Self-OPD + Fixed `loss_gspo` (`rollout_passes=3`) + SWE-smith-lite** (Medium risk; solves cross-tokenizer barrier and unlocks RLVR Pass-3).
9. **Aurelius Test-Time Scaling Engine (`Tree-POVD` + `LazyPassSyncState` + `TTTLoopFastWeight` Rollback + `Aurelius-Dial` + `NVFP4-H16`)** (Medium risk; lossless speculative self-drafting + `+0.7446` fast-weight recall).
10. **Aurelius v2 Clean-Room MoE: `HyperMoE (B=8, r=16)` + `LatentMoE (d=2048 -> 1024)` + `SwitchHead` on GQA** (Medium-High risk; multiplicative `1.78x * 2x` parameter/bandwidth compression with `-0.0602` nats gain).
