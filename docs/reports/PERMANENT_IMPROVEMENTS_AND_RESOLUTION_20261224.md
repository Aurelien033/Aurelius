# Permanent Engineering Improvements & Open-Uncertainty Resolution (2026-12-24)

## 1. Permanent System Fixes Implemented & Verified

| Component | Permanent Improvement | Verification |
|---|---|---|
| `serve_zero_spec.py` | Wired target `h_final` (`m.norm(h)`) context conditioning into `cascade_pm_ssd_generate` and `bd_speculative_generate` via `return_hidden=True` on `forward_stage2_from_memo`, `forward_step_cached`, and `forward_logits` (replacing raw `m.emb(...)` seeds). | `SERVE_ZERO_SPEC_SMOKE: PASS` (`bd_dspark_parity: true`, `cascade_povd_parity: true`) |
| `train_stage3_rlvr.py` | Hardened `verify_python_syntax` (rejects `.git/`/`subprocess`/`sys.exit(0)` cheats and trivial `pass`/constant ASTs), added `verify_lean4_proof` (`sorry`/`admit`/`axiom`/`native_decide` gate + tactic check), and added `OnlineAWEMonitor` (`arXiv:2612.20932`) for online short-accept hack detection. | `STAGE3_RLVR_SMOKE: PASS` |
| `diloco_merge.py` | Added persistent per-worker error-feedback (`--error-feedback-dir`, saving canonical `ef_worker_{bi}.safetensors`) for `SparseLoCo` and `CGAD` exponential staleness damping (`--branch-staleness`, `--cgad-lambda`). | `DILOCO_SELF_TEST: PASS` (`ef_sparseloco: PASS`, `cgad: PASS`) |
| `apply_leg3_master_patch.py` | Added smooth `4.0 * tanh(x / 4.0)` cap on `gdn2_erase`/`gdn2_write` (both FLA and Python paths) and `LC-mHC` `2.5x` RMS common-mode energy guard in `xHCSinkhorn.write` (without touching live `PID 782241`). | `LEG3_MASTER_PATCH_SELF_TEST: PASS` (25 anchors, `loss=4.3843`) |
| `run_colab_diloco_direct.py` | Added automatic `zstd` install on Colab remotes so `download_branch_delta` streams multi-threaded `zstd -3 -T0` XOR deltas cleanly. | `py_compile` PASS |
| `offload_pipeline.py` & `offload_queue.json` | Enforced `chain_from` completion gating on `colab_gpu` dispatch (preventing premature chain forks) and added parallel Chain B (`colab_gpu_chainB_leg2_b1..b4`, shards `140..180`) to saturate both Colab accounts concurrently. | `py_compile` & JSON PASS |

---

## 2. Four Open-Uncertainty Kaggle Verification Experiments Dispatched
1. `run_verify_spinor_kdaplus_trap_mimo_20261224.py`: Tests whether combining `Spinor` 2D rotation + `KDA+` symmetric decay + `MIMO` rank-4 rescues standalone trapezoidal mixing (`L=256->512`).
2. `run_verify_sparseloco_ef_cgad_20261224.py`: Tests whether persistent error feedback (`e_k`) + `CGAD` + `Hyperball SWA` eliminates the `5.832 -> 4.866` stateless SparseLoCo regression across multi-round syncs.
3. `run_verify_nvfp4_ms_eden_4b_proxy_20261224.py`: Tests `NVFP4 + 16x16 RHT + MS-EDEN` on FFN-only (keeping Attention/`lm_head` in BF16) vs `FP4-RTN-all` and `BF16` (`L=256->512`).
4. `run_verify_dflash_hfinal_vs_emb_20261224.py`: Benchmarks `BlockDiffusionDrafter` greedy acceptance rate when conditioned on target `h_final` vs `m.emb` on real shards.
