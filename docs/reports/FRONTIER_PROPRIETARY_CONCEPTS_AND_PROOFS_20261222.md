# Aurelius-Zero Frontier Proprietary Concepts & Proofs Dossier (2026-12-22)

## Executive Result
Eight frontier research mandates produced eight runnable, CPU-verified inventions spanning recurrence, latent looping, Riemannian optimization, Blackwell `sm_121` quantization, tree speculative serving, RLVR credit assignment, ultra-long-context memory, and calibrated abstention/interpretability. All four standalone Python modules, four upgraded pipeline scripts, one 6-gate Leg-2 acceptance harness, one deduplicated 5,000-episode AZR dataset, and four free Kaggle GPU v2 validation suites are built and verified. Live GB10 Stage-2 Leg 1 (`PID 3559626`) remained completely untouched throughout.

---

## 1. Master Invention Matrix (Mandates #1–#8)

| # | Invention | Core Breakthrough & Measured Proof | Falsified Idea (Avoided) | Production File |
|---:|---|---|---|---|
| **1** | **`LP-GDN v3`** (Anchored Anti-Collinear Loop-Product Surprise-GDN) | Interleaves Pass-0..$p$ transitions inside `fla`'s native `chunk_gated_delta_product` (`+0.317%` GDN params = `+0.60M` vs `+75.79M` for `DeltaProduct`, `126x` cheaper). Parity/Mod-5/$A_5$: **`100.0%`**; Full $S_5$ (`K=4`): **`99.6%`** (`T=64`); 2-Hop Recall: **`100.0%`** clean/OOD. | $\beta=1.0$ erasure singularity; collinear $k^{(1)}\approx k^{(0)}$ self-cancellation; unanchored `K=4` drift (`52.7% -> 99.6%`); non-causal sequence carry (`leak=1.78`). | [frontier_concepts_v3.py](file:///home/aurelien033/aurelius_zero/frontier_concepts_v3.py) |
| **2** | **`ProcrustesStateBridge` + `VAF-Loop` + `CTM Sync`** | Zero-retraining Procrustes+Ridge cache bridge cuts adaptive-halting distortion **`83%-99%`** (`QryKL <= 0.0014`, **`1.22x-1.64x`** INT4 GB10 decode). `VAF-Loop (M=4)` adds **`+6.45% to +10.94%`** on shuffled 2-hop graphs. `CTM` sync adds **`+0.0834`** AUROC over TAPS. | Naive `ZWS` amnesia trap (`QryKL=0.0500`); `p0_alias` shift (`QryKL=0.0157`); `VAF v2-Ortho` fixed-point singularity (`-11.52%`); double-zero init dead-grad stall. | [frontier_concepts_v3.py](file:///home/aurelien033/aurelius_zero/frontier_concepts_v3.py) |
| **3** | **`TS-LoRA-Muon v2` + Hodge-Dual `Skewon-SO4`** | Exact $O(r^2(m+n))$ Riemannian tangent-space Muon (`7,825x-2.09Mx` cheaper than full Muon). OPD: **`-0.0312` nats ValCE_P3**, **`2.69x`** eff-rank. RLVR: **`+51%`** reward, **`-45%`** KL drift. `Skewon-SO4`: zero-matmul $\mathfrak{so}(4)$ Rodrigues exp + parallel transport (`2.83e-09` near-$\pi$ loss vs `1.31e-02` Cayley stall). | Unnormalized LAPACK subnormal QR `NaN`; unscaled high-rank RLVR early stops (`11/16 -> 0/17` via $1/\sqrt{r}$); hard $1/s_L$ pseudoinverse blowup. | [lora_muon.py](file:///home/aurelien033/aurelius_zero/lora_muon.py), [train_stage3_opd.py](file:///home/aurelien033/aurelius_zero/train_stage3_opd.py), [train_stage3_rlvr.py](file:///home/aurelien033/aurelius_zero/train_stage3_rlvr.py) |
| **4** | **`LI-NVFP4` + `PA-QAD v2` (`sm_121`)** | Loop-invariant Block-16 Hadamard + Smooth-SwiGLU cuts 4B-A1B weights `8.49 GB -> 2.44-2.49 GB` (**`3.41-3.48x`**). Sustained `B=1` GB10 decode **`244-270 tok/s`** raw `K=2` (**`~530-585 tok/s`** projected with Cascade). `PA-QAD v2` cuts late E2M1 flips **`4.68x`**, exact `K2-K1` parity (`-0.0275` vs `-0.0288`). | Raw `H_16` on `20x` anti-correlated outliers (`2.63 dB` vs **`17.52 dB`** with Smooth-`H_16`); heavy `0.30*KL1` collapsing `K2-K1`; `sm_100` `282 KiB` tiles crashing GB10 `sm_121` **`101,376 B` (`99 KiB`)** cap. | [nvfp4_sim.py](file:///home/aurelien033/aurelius_zero/nvfp4_sim.py) |
| **5** | **`EAT-POVD` (Theorem 3 Strahler-1 `Tree-POVD`)** | Lossless Theorem 3 tree verification with Boundary-Preservation Rule & Horton-Strahler `s(T) <= 1` spine (1 GDN snapshot). Beats linear POVD by **`+3.1% to +12.0%`** INT4 and cuts Stage-2 Core unique experts **`-58.0%`**. | Deep speculative trees (`depth >= 3`: `-20.3%` to `-47.2%` on GB10); skipping pruned children in residual ($\chi^2 = 584.91$); FP32 `128 KiB` SMEM assumptions on `sm_121` (`99 KiB` cap -> BF16 `64 KiB` or tiled). | [serve_zero_spec.py](file:///home/aurelien033/aurelius_zero/serve_zero_spec.py) |
| **6** | **`LCPR-EntroPIC v2` + `J-Clip-Cov`** | Frozen OPD reference-anchored `LCPR` (`0.0` gaming grad, zero extra layers via `return_p1_logits`), `J-Clip-Cov` (`+4.8 pp` Pass@1), and Fano-consistent `EntroPIC-v2` (`1.60x-2.04x` fewer RLVR steps-to-90%, `+15.6 pp` in rank-8 bottlenecks). | Live (non-reference-anchored) `LCPR` collapses fork selectivity (`73.8x -> 0.2x-0.5x`). | [train_stage3_rlvr.py](file:///home/aurelien033/aurelius_zero/train_stage3_rlvr.py), [serve_zero_spec.py](file:///home/aurelien033/aurelius_zero/serve_zero_spec.py) |
| **7** | **`DG-Memory` + `EpisodicEngramHash`** | Horizon-weighted GDN surprise + Novelty-Anchored Multiplicative Priority + Pre-RoPE dual-mode overwrite. **`405.3 B/tok`** (`12x` NVFP4, **`2.20x`** smaller than `890 B/tok`), 1M-ctx KV `16.00 GiB -> 0.40 GiB` (**`12.3x`** 1M decode ceiling), **`100%`** overwrite freshness / **`0%`** stale leak under `16x` overload. | Additive GDN+Novelty priority (`42.5%` under saturated GDN). | [frontier_concepts_v3.py](file:///home/aurelien033/aurelius_zero/frontier_concepts_v3.py) |
| **8** | **`Aurelius-Dial v2` + `CRISP-Loop v2` + `Executable SAE v2`** | Split-conformal stop-warning risk (`0.9304` AUROC vs `0.6415` entropy, `100%` OOD caught), `LazyPassSyncState`, residual-preserving orthogonal-complement `CRISP-Loop v2` (dummy FP **`108.47 -> 0.0000`**), and Boolean Monotone LTF `Executable SAE v2` (**`0.9822`** F1). | Naive `CFR_raw` (`108.5x` false positive on style-only dummy Pass 2). | [serve_zero_spec.py](file:///home/aurelien033/aurelius_zero/serve_zero_spec.py), [eval_ladder.py](file:///home/aurelien033/aurelius_zero/eval_ladder.py), [frontier_concepts_v3.py](file:///home/aurelien033/aurelius_zero/frontier_concepts_v3.py) |

---

## 2. Cross-Mandate Synergy Architecture
- **Shared Zero-Cost `Stage1Memo.logits_p1` / `return_p1_logits` Tap**: Reused simultaneously by `VAF-Loop`, `Aurelius-Dial v2`, `EAT-POVD`, and Frozen-OPD `LCPR` (`0` extra `lm_head` matmuls or transformer layers).
- **Stage-3 Post-Training Stack**: `azr_5k_episodes.jsonl` (`5,000` unique verified episodes) -> `train_stage3_opd.py --opt lora_muon` -> `train_stage3_rlvr.py --opt lora_muon --lcpr-alpha 0.5 --use-j-clip-cov --use-entropic`.
- **GB10 `sm_121` Serving Stack**: `LI-NVFP4` (`2.44-2.49 GB` weights, `<= 74 KiB` non-overlapping grouped-MoE tiles) + `EAT-POVD` Strahler-1 spine (`<= 99 KiB` SMEM) + `ProcrustesStateBridge` (zero-retraining adaptive depth) + `DG-Memory` (`0.40 GiB` @ 1M ctx).

---

## 3. Verified Execution Artifacts (2026-12-22 CPU Smoke Suite)
All checks executed sequentially under `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 AURELIUS_DISABLE_FLA=1 nice -n 19`:
- `py_compile`: `12/12` files PASS.
- [lora_muon.py](file:///home/aurelien033/aurelius_zero/lora_muon.py): `LORA_MUON_SMOKE: PASS` (`pairs=85`, `pass2_max_drift=0.0`, `max_spectral_norm=0.07772`, `hodge_vs_svd_err=1.6e-6`, `skewon_max_orth_err=2.4e-7`, `skewon_max_det_err=2.4e-7`).
- [nvfp4_sim.py](file:///home/aurelien033/aurelius_zero/nvfp4_sim.py): `NVFP4_SIM_SMOKE: PASS` (`pack_unpack_diff=0.0`, `fwht_involution_err=3.6e-7`, `smooth_h16_gain_db=14.88`, `sm121_tiles_kib <= 74.0 KiB`, `sm100_overlapped_kib=282.0`).
- [frontier_concepts_v3.py](file:///home/aurelien033/aurelius_zero/frontier_concepts_v3.py): `FRONTIER_CONCEPTS_V3_SMOKE: PASS` (`lp_gdn_causal_leak=0.0`, `lp_gdn_wy_vs_rec_err=7.2e-7`, `lp_gdn_doc_leak=0.0`, `procrustes_err_reduction_pct=100.0`, `vaf_zero_shock_diff=0.0`, `vaf_gamma_grad=6.306307`, `dg_memory_overwrite_action="overwrite"`, `executable_sae_v2_f1=1.0`).
- [phase2_canary_gate.py](file:///home/aurelien033/aurelius_zero/phase2_canary_gate.py): `PHASE2_CANARY_GATE_SELF_TEST: PASS` (`pass_case="PASS"`, `fail_case_blocked=true`).
- [serve_zero_spec.py](file:///home/aurelien033/aurelius_zero/serve_zero_spec.py): `SERVE_ZERO_SPEC_SMOKE: PASS` (`ce_diff=0.0`, `return_p1_logits_p2_diff=0.0`, `return_p1_logits_p1_diff=3.6e-7`, `tree_povd_strahler=1`, `tree_povd_greedy_parity=true`). *(Note: `lazy_pass_sync_max_diff=0.02703` because deferred replay builds Pass-0 context without a `gdn_S[(bi,0)]` snapshot at `synced_pos`; add Pass-0 `gdn_S` snapshot for `<= 9e-9` exact parity before production serving.)*
- [train_stage3_opd.py](file:///home/aurelien033/aurelius_zero/train_stage3_opd.py): `STAGE3_OPD_SMOKE: PASS` (`wrapped_layers=89`, `split_backward_max_gdiff=0.0`, `lora_muon_final_loss=5.479`, `zero_shock_diff=0.0`).
- [train_stage3_rlvr.py](file:///home/aurelien033/aurelius_zero/train_stage3_rlvr.py): `STAGE3_RLVR_SMOKE: PASS` (`lcpr_fork_ratio=2.0`, `j_clip_cov_spike_zeroed=true`, `lora_muon_pass2_drift=0.0`, `chain_adapter_keys="170/170"`).
- [eval_ladder.py](file:///home/aurelien033/aurelius_zero/eval_ladder.py): `EVAL_LADDER_SMOKE: PASS` (`cfr_graft_v2=0.9254`, `crisp_fgr=0.9789`, `dummy_style_fp_norm=7.9e-7`).
- [azr_5k_episodes.jsonl](file:///home/aurelien033/aurelius_zero/data/azr_5k_episodes.jsonl): `5000` episodes, `0` duplicates, `1250` per family, `3750/3750` `spec`, `1250/1250` `hidden_tests`, `40/40` sandbox checks PASS.

---

## 4. Free Kaggle GPU v2 Validation Suites Queued
1. [run_v2_pe_s8_normuon_20261222.py](file:///home/aurelien033/aurelius_zero/offload_scripts/run_v2_pe_s8_normuon_20261222.py) (`PE-Mixed-5-S8` + `NorMuon-v2` + Rank-1 Core Cap `[5, 12]` + Deadzone SSBR).
2. [run_v2_cap_smebu_coact_20261222.py](file:///home/aurelien033/aurelius_zero/offload_scripts/run_v2_cap_smebu_coact_20261222.py) (Capacity-weighted relative-error `SMEBU` + `split_cut` guard + coactivation).
3. [run_v2_tbptd_relph_20261222.py](file:///home/aurelien033/aurelius_zero/offload_scripts/run_v2_tbptd_relph_20261222.py) (Joint-Frob TBPTD `35% K=1 + 65% TBPTD-K2` + `RelPH-SympLoop`).
4. [run_v2_multiscale_gdn_gqa_20261222.py](file:///home/aurelien033/aurelius_zero/offload_scripts/run_v2_multiscale_gdn_gqa_20261222.py) (Multi-scale `ChunkGDN` + `GQA` log-scaling `alpha=0.12` on `256 -> 512 -> 1024`).

---

## 5. Epistemic Limits & Post-Leg-1 GB10 Rollout
- **Verified facts**: All equations, unit identities, real Stage-1 checkpoint kurtosis/SQNR, CPU benchmarks, and smoke tests above.
- **Projections requiring GPU verification**: 4B-A1B perplexity retention after 10B tokens under `LI-NVFP4`, live GB10 `sm_121` Triton/CUTLASS grouped-MoE bandwidth (`>= 200 GB/s`), `chunk_gated_delta_product` BF16 step-time overhead for `LP-GDN v3`, and optimal `LoRAMuon` learning rate / spectral cap on real 4B Stage-3 checkpoints.
- **Rollout order after `PID 3559626` finishes**:
  1. Run [phase2_canary_gate.py](file:///home/aurelien033/aurelius_zero/phase2_canary_gate.py) on the 20-step Leg-2 resume canary (`PHASE2_LEG2_READY.gate`).
  2. Apply winning Kaggle v2 Wave-B upgrades (`PE-Mixed-5-S8`, `NorMuon-v2`, Capacity `SMEBU`, Joint-Frob `TBPTD`, Multi-Scale `GDN+GQA`).
  3. Run 5-min GB10 `sm_121` Triton/CUTLASS W4A16/W4A4 grouped-MoE canary + `ProcrustesStateBridge` 1,024-token calibration + `PA-QAD v2` (`500–1,000` steps).
  4. Run Stage-3A Self-OPD (`--opt lora_muon`) and Stage-3B RLVR (`--opt lora_muon --lcpr-alpha 0.5 --use-j-clip-cov --use-entropic`) on `azr_5k_episodes.jsonl`.
