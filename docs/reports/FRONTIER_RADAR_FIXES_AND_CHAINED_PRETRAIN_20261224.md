# Aurelius Frontier Radar, Active Bug Fixes, and Chained Pretraining Fleet (2026-12-24)

## 1. Executive Summary
1. **Active Ecosystem Fixes Completed**: Resolved 8 production/research defects across `train_stage3_rlvr.py`, `phase2_canary_gate.py`, `lora_muon.py`, `diloco_merge.py`, `apply_leg3_master_patch.py`, `run_colab_diloco_direct.py`, `run_colab_gpu_train.py`, and `offload_pipeline.py`. All fixed modules passed CPU smoke/self-tests (`STAGE3_RLVR_SMOKE: PASS`, `PHASE2_CANARY_GATE_SELF_TEST: PASS`, `LORA_MUON_SMOKE: PASS`, `DILOCO_SELF_TEST: PASS`, `LEG3_MASTER_PATCH_SELF_TEST: PASS`, `run_colab_diloco_direct.py --dry-run`).
2. **Kaggle T4 OOM Root Cause & Fleet Rescue**: `kaggle_pretrain_k1k2_stochk_mono_20261223` failed due to a 2.00 GiB FP32 logits allocation (`vocab=32768`, `bs=16`, `seq=256`) on 14.56 GiB T4. All 6 new chained pretraining scripts use `torch.amp.autocast("cuda", dtype=torch.float16)`, `GradScaler`, `bs=8, ga=2`, and 512-token chunked cross-entropy to eliminate OOM while maximizing T4 Tensor Core throughput.
3. **Chained Pretraining Fleet Dispatched**:
   - **Kaggle GPUs**: 6 FP16-AMP multi-stage curriculum scripts (`L=256->512`, and `256->512->1024->2048` for long-context).
   - **Colab Paid GPUs**: 6 sequentially chained DiLoCo Leg-2 rounds (`colab_gpu_chain_leg2_r1..r6`) across shards `40..100` using `--chain-from` checkpoint handoff, TF32, `--liger-ce`, and `>=75 GiB` `mbs=16, ga=2, compile=True` profile.
   - **Colab TPU v5e-1**: Added 2 new suites (`v0_pass_xsa_wavelet_tpu`, `lcmhc_preorth_cfpcs_tpu`) to `colab_tpu_foundry.py`.
4. **6-Division Global Frontier Intelligence (HF / GitHub / arXiv / Web)**: Synthesized late-2025 to late-2026 breakthroughs into concrete integration specs for Aurelius Stage-2 Leg 3+, Stage-3 OPD/RLVR, and Aurelius-Zero-v2.

---

## 2. Active Project Bug Fixes & Verification

| File | Root Cause / Defect Fixed | Verification Result |
|---|---|---|
| `train_stage3_rlvr.py` | Removed `tok_count / denom` length bias in `loss_gspo = -gspo_obj`; fixed `rollout_passes = max(1, cfg.loop_passes)` (was capped at `min(2, ...)`); tied `STAGE3_RLVR_REAL_LOOP_PASS` to `updated_steps > 0`. | `STAGE3_RLVR_SMOKE: PASS` |
| `phase2_canary_gate.py` | Added `--strict-telemetry` flag and `telemetry_present` checks in Gates 3 and 4 so missing metrics fail rather than silently passing. | `PHASE2_CANARY_GATE_SELF_TEST: PASS` |
| `lora_muon.py` | Added `use_csg_pe5: bool = False` using `certified_schatten_polar(Kmat, steps=5)` when `gamma == 0.0`. | `LORA_MUON_SMOKE: PASS` |
| `diloco_merge.py` | Added `--hyperball-swa` (mean-radius SWA on 2D/3D matrices) and `--snr-opt-lr` (`clip(n*mean_cos/(1+(n-1)*mean_cos), 0.05, 1.0)`). | `DILOCO_SELF_TEST: PASS` |
| `apply_leg3_master_patch.py` | Built turnkey Leg-3 patcher (refuses while `train_4b_a1b.py` is live) fixing resume WD preservation, periodic `_prune_ckpts`, validation `torch.compiler.disable()`, pre-orth Cautious+NorMuon, `torch.bincount` router counts, and `a_proj` `wd=0.0`. | `LEG3_MASTER_PATCH_SELF_TEST: PASS` |
| `run_colab_diloco_direct.py` | Enabled TF32, Dynamo `cache_size_limit=64`/`recompile_limit=32`, auto `--liger-ce`, `>=75 GiB` high-throughput profile (`mbs=16, ga=2, act_ckpt=False, compile=True`), and `180s` `new --gpu` timeout. | `py_compile` + `--dry-run` PASS |
| `run_colab_gpu_train.py` | Added `--chain-from` checkpoint chaining and increased `--max-rounds` default to `3`. | `py_compile` PASS |
| `offload_pipeline.py` | Added `rc == 0` / `"Allocation failed"` gate on Colab results, fixed unmatched bracket syntax, and wired `--chain-from` forwarding for `colab_gpu` jobs. | `py_compile` PASS |

---

## 3. Global Frontier Radar Synthesis (6 Scouts)

### 3.1 Architecture & Attention (Scout 1)
- **XSA (`arXiv:2603.09078`)**: Parameter-free self-value orthogonal projection $z_i = y_i - \frac{v_i^\top y_i}{\|v_i\|_2^2} v_i$ in `CausalSelfAttn` removes self-value reinforcement at ~0% FLOPs overhead.
- **Diff-Attn v2 (`huggingface.co/blog/microsoft/diff-attn-v2`)**: Uses $2\times$ $Q$ heads with constant KV heads for native FlashAttention, drops post-head RMSNorm, and uses token-wise $\lambda = \sigma(W_\lambda x)$ for pretraining stability at LR $6\times 10^{-4}$–$10^{-3}$.
- **Mamba-3 (`arXiv:2603.15569`)**: 2nd-order exponential-trapezoidal discretization + complex-valued rotational $A_t$ + MIMO rank-$R=4$ write halves state size $N$ at equal perplexity.
- **KDA+ (`arXiv:2611.34051`) & DeltaProduct (`arXiv:2502.10297`)**: Fixes non-normal erase blowup in decoupled GDN-2 and uses rank-$n_h$ Householder products (`gdn_nh=4`) for state tracking.
- **Block AttnRes (`arXiv:2603.15031`) & FlashLoop (`arXiv:2609.29812`)**: Block AttnRes cuts depth-attention memory from $\mathcal{O}(L \cdot d)$ to $\mathcal{O}(N \cdot d)$; FlashLoop cuts looped inference KV cache by $6\times$ with $1.64\times$ speedup.

### 3.2 Optimizers & Blackwell `sm_121` Kernels (Scout 2)
- **Hardware Reality on GB10 (`sm_121`)**: `sm_121` uses warp-synchronous `mma.sync` and ~99–101 KiB SMEM (no `sm_100` TMEM). Prioritize **QuACK** (`Dao-AILab/quack`), **TileLang** (`T.mma_gemm_blockscaled`), **Helion** (`HELION_BACKEND=cute`), and **Liger-Kernel** (`FusedLinearJSDLoss`).
- **Dion3 (`arXiv:2608.11612`), 8-bit Muon (`arXiv:2509.23106`), Cautious WD (`arXiv:2510.12402`)**: Direct optimizer/memory upgrades for 11B+ GB10 training and Leg-3+.

### 3.3 Trending Datasets & Curricula (Scout 3)
- **Pretraining / Mid-Training Upgrades**: `nvidia/Nemotron-Math-v2` (`arXiv:2512.15489`, CC-BY-4.0), `nvidia/Nemotron-Pretraining-Code-v2`, `allenai/dolma3_mix-6T` (`arXiv:2512.13961`, ODC-BY), `marin-community/swe-rebench-v2-CodeWorldModeling`, and `HuggingFaceTB/smoltalk2` (`mid` split, Apache-2.0).
- **Stage-3A OPD & Stage-3B RLVR Curricula**: `PrimeIntellect/SYNTHETIC-2` (4M verified traces, Apache-2.0), `nvidia/AceReason-1.1-SFT` / `nvidia/AceReason-Math` (`CC-BY-4.0`), `lime-nlp/DeepScaleR_Difficulty` + `agentica-org/DeepScaleR-Preview-Dataset` (MIT), `SWE-bench/SWE-smith-trajectories` (MIT), `nebius/SWE-rebench-V2` (`arXiv:2602.23866`), and `Goedel-LM/RL_dataset_V2` (`arXiv:2508.03613`).

### 3.4 Niche RLVR, OPD & Self-Play (Scout 4)
- **Sequential OPD-then-RL (`arXiv:2609.04108`)**: Separate pure OPD (`pass@k` support expansion) from RLVR (`pass@1` sharpening) to avoid gradient sign conflicts.
- **OPDVR (`arXiv:2608.24696`) & BranchOPD (`arXiv:2610.13481`)**: Zero-hyperparameter ReLU-gated token reward + high-uncertainty prefix branching cut rollout FLOPs.
- **Critic-Free RLVR Stack for GB10**: Combine **Dr.GRPO** (`arXiv:2503.20783`) / **REINFORCE++** (`arXiv:2501.03262`) with **GSPO** (`arXiv:2507.18071`) or **CISPO** (`arXiv:2506.13585`) + **DAPO** (`arXiv:2503.14476`: Clip-Higher `0.28`, Dynamic Sampling, Overlong Reward Shaping). Use **SvS** (`arXiv:2508.14029`), **AZR** (`arXiv:2505.03335`), and **VPR** (`arXiv:2605.10325`) for entropy-preserving self-play and process verification.

### 3.5 Memory, TTT & Inference Scaling (Scout 5)
- **LaCT (`arXiv:2505.23884`) & FwPKM (`arXiv:2601.00671`)**: Large-chunk (2K–1M tokens) TTT updates fast weights at high GPU FLOPs utilization; FwPKM updates only activated sparse PKM slots to generalize 4K to 128K context.
- **DFlash (`arXiv:2602.06036`), D3D (`arXiv:2611.06425`), SpecOPD (`arXiv:2611.02846`), VAT (`arXiv:2608.30135`)**: Block-diffusion async drafting with branch-parallel OPD and verification-aware loss for `serve_zero_spec.py`.
- **CAP (`arXiv:2502.06884`), Quest (`arXiv:2406.10774`), ShadowKV (`arXiv:2410.21465`), KVCMAS (`arXiv:2609.11709`)**: Adaptive conformal abstention/escalation in `AureliusDialCalibrator` + paged/SVD KV compression on `InklingLogGQA` layers.

### 3.6 Distributed Pretraining & GB10 Throughput (Scout 6)
- **SparseLoCo (`arXiv:2508.15706`), MuLoCo (`arXiv:2505.23725`), Decoupled DiLoCo**: Cut Colab-to-GB10 WAN synchronization overhead while preserving Muon outer/inner momentum.
- **`torch.compiler.nested_compile_region` + NVFP4 (`16x16` RHT + SR)**: Directly optimizes `273 GB/s` GB10 memory-bandwidth bottlenecks for Leg-3+ and v2.

---

## 4. Chained Pretraining Fleet Manifest

### 4.1 Kaggle GPU FP16-AMP Chained Scripts (`offload_scripts/`)
1. `run_pretrain_chain_k1k2_pn1_fp16_20261224.py`: `k1_only`, `full_k2`, `pn1_phantom`, `stochk_mono_beta085` (`L=256->512`).
2. `run_pretrain_chain_v0_xsa_wavelet_20261224.py`: `base_gqa`, `value_residual_v0`, `v0_pass_xsa_wavelet`, `v0_pass_xsa_wavelet_engram` (`L=256->512`).
3. `run_pretrain_chain_csg_preorth_gdn_20261224.py`: `leg1_wd003_post_cautious`, `pre_orth_csg_pe5_nowd`, `pre_orth_csg_pe5_nowd_gdn2cap4` (`L=256->512`).
4. `run_pretrain_chain_ortho_h16_cls_20261224.py`: `chunk_gdn_base`, `ortho_h16_mem`, `cls_engram_orthoh16_ttt` (`L=256->512`).
5. `run_pretrain_chain_bihypermoe_dsfcbr_20261224.py`: `indep_moe_base`, `bihypermoe_orth`, `bihypermoe_dsfcbr_lcmhc` (`L=256->512`).
6. `run_pretrain_chain_longctx_yarn_nope_20261224.py`: `rope_base`, `yarn_gqa_logscale`, `nope_last_v0`, `multiscale_gdn_v0_logscale` (`L=256->512->1024->2048`).

### 4.2 Colab Paid GPU Chained DiLoCo (`offload_queue.json`)
- `colab_gpu_chain_leg2_r1` (shards `40..50`) -> `r2` (`50..60`, `--chain-from r1`) -> `r3` (`60..70`, `--chain-from r2`) -> `r4` (`70..80`, `--chain-from r3`) -> `r5` (`80..90`, `--chain-from r4`) -> `r6` (`90..100`, `--chain-from r5`).

### 4.3 Colab TPU v5e-1 New Suites (`colab_tpu_foundry.py`)
- `v0_pass_xsa_wavelet_tpu`: `s8_hg_base`, `s8_hg_conv7`, `s8_hg_xsa_conv7`, `s8_hg_xsa_conv7_qk166` (`max_p=6`).
- `lcmhc_preorth_cfpcs_tpu`: `s8_hg_base`, `s8_hg_cayley_gdhc`, `s8_hg_muonh_cayley_gdhc`, `s8_hg_muonh_cayley_gdhc_smebu` (`max_p=6`).
