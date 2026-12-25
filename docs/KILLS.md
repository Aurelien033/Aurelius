# Aurelius Kills Registry

Do not re-test any killed direction below unless its explicit revival condition is met.

| Mechanism / Direction | Status | Measured Evidence | Root Cause | Revival Condition |
|---|---|---|---|---|
| `phantom_k2` (unsupervised Pass-2) | KILLED | Regressed Pass-2 NLL in Dec 24 Kaggle pilot (`run_rescue_tbptd_phantom_fourier_20261224.py`) | No gradient supervision on Pass 2 | Only with full-scale `k=2` + `--post-coda-aux` |
| `gdn_trapezoidal` alone (without Spinor+KDA+) | KILLED | `5.17483` vs `4.95638` base (`+0.218 nats`, `kaggle_verify_spinor_kdaplus_trap_mimo_20261224.json`) | Phase distortion without rotor & channel decay | Keep only bundled in `Spinor-KDA+-Trapezoidal` |
| `joint_opd_rl` (simultaneous OPD + RL) | KILLED | `6.99225` vs `4.94587` sequential (`+2.046 nats`, `kaggle_opd_branch_drgrpo_gspo_chain_20261224.json`) | Conflicting KL/PG gradients destabilize policy | Never mix; keep strict Sequential OPD -> RLVR |
| `fenchel_fwpkm` (on 4L proxy) | KILLED | `3.83974` vs `3.80909` `static_engram` (`kaggle_v2_fenchel_fwpkm_engram_20261225.json`) | Slow+fast key interference adds overhead without gain | Revisit only at `>=400M` active with real long-doc memory eval |
| `nvfp4_ms_eden` (`<1B` active proxy) | KILLED | `4.02606` vs `3.97380` `bf16_base` (`kaggle_verify_nvfp4_ms_eden_4b_proxy_20261224.json`) | FP4 quantization noise exceeds capacity margin | Keep BF16 for training; evaluate FP4 for inference only |
| `mega_stack_all` (`qk_mult=1.66` on linear GDN) | KILLED | `5.20350` vs `4.94647` `spinor_kdaplus` (`+0.257 nats`, `kaggle_v2_mega_stack_spinor_kdaplus_mochi_20261225.json`) | Unnormalized linear GDN state scales quadratically with `qk_mult` | Keep `qk_mult=1.66` strictly on softmax GQA layers, never GDN |
| Stateless `SparseLoCo k=20%` | KILLED | `5.61527` even with EF+CGAD vs `5.08292` `single_branch` (`kaggle_verify_sparseloco_ef_cgad_20261224.json`) | Aggressive sparsification drops signal faster than EF recovers | Use lossless `zstd` XOR delta sync |
| Unrescaled `CompleteP` (`d=128 -> d=256`) | KILLED | `4.60605` vs `4.57066` `muon_polar_cautious` (`kaggle_v2_completep_muon_hyperball_20261225.json`) | `1/sqrt(L)` downscaled residual signal without matched LR | Revisit only with calibrated per-layer LR multipliers |
| `v4_hq_anneal` for Stage-2 Legs 7–8 | KILLED | `0` `<\|think\|>` (ID `6`) tokens vs `20,791` `</think>`; `6.94%` code (`v4_hq_anneal/manifest.json`) | Missing `_normalize_think_tags` + doc-weighted sampling | Rebuild anneal shards with `_normalize_think_tags` and token-deficit weighting |
| Stale L4 DiLoCo (`NSR=118.5`) | KILLED | `mean_pairwise_cosine=0.008367`, `implied_nsr=118.5` across `r2/r4/r7/b1` (`64.86 CU` burned) | `4,741`-step stale anchor + `100`-step cold restarts + `41%` I/O tax | Only merge/run with `<500`-step fresh anchor, HF/GCS staging, and `--snr-opt-lr` |
