# Frontier Equations and Innovations

All Stage-2 architectural and optimizer upgrades in `aurelius_zero/train_4b_a1b.py` and `aurelius_zero/run_stage2_1b_leg.sh` are **opt-in** and **zero-shock** at initialization.

## Tier 0 + Tier 1 Equations (Implemented & CPU-Verified)

1. **NorMuon (`--normuon`)**: Row-wise second-moment EMA scaling after orthogonalization in `HybridMuonAdamW` (with `normuon_v` `state_dict`/`load_state_dict` support).
2. **Polar Express (`--polar-express`)**: 5-step polynomial orthogonalization in `HybridMuonAdamW`.
3. **ValueNorm No-Gamma (`--use-value-norm-no-gamma`)**: Parameter-free value normalization.
4. **Ouro Halting + Pass-Monotonicity (`--ouro-halt-weight 0.02`, `--loop-mono-weight 0.05`)**: Zero-init `ouro_halt_head` (`bias = -1.0`) + monotonicity hinge across passes (`256`-token stride-subsampled slice).
5. **Surprisal-Gated Workspace Write (`--ws-surprisal-gate`)**: Zero-init `ws_surp_proj` gating workspace value writes by pass-to-pass hidden delta.
6. **xHC Orthogonality Regularizer (`--xhc-orth-weight 1e-3`)**: Frobenius penalty on normalized stream Gram matrix `(gram - I)^2` to prevent lane collapse.
7. **Router Z-Loss (`--router-z-loss 1e-3`)**: Log-sum-exp squared penalty on MoE router logits.
8. **Rho-1 Anneal Token Selection (`--rho1-keep-frac 0.65`)**: Active in Stage-2 Legs 7–8.
9. **Fused AttnRes Fast Path**: `fla.ops.attnres.fused_attnres` on CUDA with automatic PyTorch fallback.

## Thinking Machines Lab Wave-1 Equations (Implemented & CPU-Verified)

Derived from Thinking Machines Lab's 2025–Dec 2026 research (*Inkling 2 Mini*, *Modular Manifolds*, *End-to-End 4-Bit Training*, *On-Policy Distillation*, *LoRA Without Regret*) and audited against `ckpt_step_022000`:

1. **`CO-CPAR` (`--co-cpar --co-cpar-rank 64`, REJECTED / kept OFF)**: Zero-shock interpolated common-origin gate + per-core-layer `CrossPassAttnResCtrl`; RMSNorm fixed `p4=NaN` (`6.9651` finite) on Kaggle `acct1_v2`, but `p2=6.9428` lost to `seq_loop_base` (`6.9378`).
   - Cost: `9.49M` params (`0.274%` of `3.457B`), `40.11M` FLOPs/tok (`1.432%` of $K=3$ active FLOPs).
   - Memory advantage: `3:1` GDN:Attn keeps $K=3$ 1M-context state at `23.64 GB` (`4.00×` smaller than pure-attention `94.49 GB`).
2. **`SSBR` (`--ssbr-eta 2e-3 --ssbr-every 10`)**: Soft Stiefel-Band Polar Retraction on `core_block_range` 2D matrices via `polar_express_5` with RMS-norm preservation.
   - Real `ckpt_step_022000` simulation (`blocks.8._orig_mod.mix.k_proj.weight`, `cond=46,417.7`): single `eta=0.05` step cut `cond` `2.12×` (`46,418 → 21,937`) at `cos_sim = 0.999653`.
3. **`EED-WD` (`--expert-equinorm-wd 0.05`)**: Expert Equi-Norm Weight Decay on 3D `BatchedExperts` to equalize expert norm spread (`norm_cv = 0.451–0.462` in `ckpt_step_022000`).

## Real `ckpt_step_022000` Quantization & Geometry Audits

- **Selective RHT-16 on NVFP4 (block-16)**: `core_mix` jumps `+0.80 dB` (`19.66 → 20.46 dB`), `coda_mix` `+0.79 dB` (`19.67 → 20.46 dB`); `core_moe` is already `20.46 dB` without RHT.
- **Transpose Bias**: `9.23%–10.89%` under RTN, cut to `5.78%–5.84%` with 8× Stochastic Rounding.
- **Effective Rank**: `1,528.8–1,615.4 / 2,048` (`74.6%–78.9%`), confirming healthy capacity.

## Wave-2 Roadmap

1. **Selective-RHT `NVFP4-FPROP` + `SR-MXFP8-BWD` + `MXFP8-Coda`** on Blackwell GB10 (`2.40×` GEMM / `1.36×–1.61×` step speedup).
2. **`ATLAS` Omega-Rule** sliding-window momentum delta-rule inside GDN.
3. **`InfiLoop + TAPS`** (Trajectory Adaptive Progress-Fluctuation Scheduler) for `K=4..8+`.
4. **`LOTUS` + Dual-Teacher `Self-OPD` + `LoRA Without Regret` (`r=1` RLVR) + Batch-Invariant Kernels**.
5. **`RLM` Python REPL** in `agent/` + **Single-Checkpoint `Pass-1/Pass-3` Full-Duplex Mode** in `gateway/`.

## 2026-12-15 (Creation-to-Completion Wizard Campaign)
- **Master Blueprint:** Published [`AURELIUS_CREATION_TO_COMPLETION_MASTER_BLUEPRINT_20261215.md`](../reports/AURELIUS_CREATION_TO_COMPLETION_MASTER_BLUEPRINT_20261215.md) covering Levels 0–6.
- **New Proprietary Mechanisms:** `SS-ASTE` (`--router-ss-aste`), `DP-GDN` (`--gdn-data-phase`), `SNRL` (`--loop-snrl`), `GDN-Gate-Thermostat` (`--gdn-gate-thermostat`), `ZS-SGDA` (`--attn-diff-gate`), `RNT` (`--res-norm-thermostat`, opt-in), and `AZR-Lite` (`azr_selfplay_loop.py`).
- **Stage-2 Config Locked:** Enabled `--router-ss-aste --attn-diff-gate --gdn-gate-thermostat 1e-3`; removed `--kda-neg-eigval`.

## 2026-12-16 (Stage-3 & Serving)
- **`BatchedLoRAExperts` (`train_stage3_opd.py`):** Wraps `BatchedExperts` (`w1, w2, w3`) at `r=1` (`5.16M` params / `9.84 MB` BF16), unlocking `3.52B` routed MoE params in Stage-3A/3B.
- **Adaptive Leviathan $\gamma^*(\alpha, c)$ (`serve_zero_spec.py`):** Online EMA $\hat{\alpha}$ selects $\gamma^* = \arg\max_\gamma \frac{1-\alpha^{\gamma+1}}{(1-\alpha)(c\gamma+1)}$ (`1.541×` measured CUDA BF16 speedup).
- **GB10 `273 GB/s` Throughput Fixes (`train_4b_a1b.py`):** `muon_grad_finite` sync-free step, `fused=True` AdamW, `chunk_tokens=2048` with fused `aux_ce`/`self_kd`, and `int32` non-blocking H2D transfers.

## 2026-12-18 (Frontier Inventions & Global AI-Lab Morphs)

Reproducible CPU proof suites: `verify_frontier_inventions_20261218.py` ([`frontier_inventions_math_verify_20261218.json`](../reports/frontier_inventions_math_verify_20261218.json), `ALL_FRONTIER_PROOFS_PASS: true`) and `verify_lab_morphs_20261218.py` ([`lab_morphs_math_verify_20261218.json`](../reports/lab_morphs_math_verify_20261218.json), `ALL_LAB_MORPH_PROOFS_PASS: true`).

### Six Novel Frontier Inventions
| Mechanism | Core Equation / Principle | Status |
|---|---|---|
| **`Spinor-GDN`** | Bilateral $\mathrm{SO}(2)$ gauge-transformed delta-rule (`5.33e-15` FP64 gauge error, `0.0` zero-shock, exact $S_3$ relations) | **`STATE-TRACKING WIN`** (`s3_word_acc = 0.3607 vs 0.2076` std / `0.1965` key-only; LM `p2 = 5.5301 vs 5.5004`, held opt-in) |
| **`RelPH-SympLoop`** | Relativistic momentum + Cauchy-midpoint overshoot brake $\eta_{\text{brake}} = \frac{0.5\eta}{1+\gamma}$ (`align=+0.9375`, cures period-2 limit cycle) | **`PROMOTED LEG 5`** (`--relph-symploop`, beats baseline `p1..p6`, `-0.0168` at `p6`) |
| **`DualOT-MoE`** | Entropic OT log-ratio dual router balancing (replaces bang-bang `sign`) | `FALSIFIED / HELD` (`router_p0_tv = 0.7183 vs 0.2861`, regressed `p1..p6`) |
| **`Adaptive-RegPolar-Muon`** | Load-adaptive Tikhonov damping on low-load 3D MoE experts | `FALSIFIED / HELD` (regressed `p1..p6`, `-6.2%` speed) |
| **`TwoTier-Q4-CS-Engram`** | Two-tier Q4 compressed-sensing Engram (`+11.99 dB` Zipf / `+11.90 dB` tail vs `0 dB` naive H-split) | `CPU-VERIFIED` (Stage-3+ memory upgrade) |
| **`PowerSGD-Q4-Polar-DiLoCo`** | Low-rank Q4 + polar outer merge (`cos=0.571` at `113.8×`, `0.974` at `28.4×`) | `CPU-VERIFIED` (beats Nous DeMo 2D-DCT `0.306`) |

### Seven Morphed Global AI-Lab Equations (22-Lab Survey)
| Mechanism | Origin Morphed | Key Metric / Verdict | Status |
|---|---|---|---|
| **`k1_to_k2` + `aux_only_fast`** | Ouro / LoopLM curriculum | `2.10×` live GB10 speedup (`2,458–2,612 tok/s`), `-0.270/-0.368` nats iso-time | **`DEPLOYED LIVE`** |
| **`Gated-PC-CBxHC`** | DeepSeek mHC + pass-conditioned Cayley rotation (`pass_idx < 2`) | `graft_loss_diff=0.0`, beats baseline `p1..p4` (`-0.0224` at `p2`) | **`PROMOTED LEG 5`** |
| **Knapsack-DP Checkpointing** | Exact 0/1 DP using measured GB10 GDN/GQA cost/mem | `+729.7 ms/mb` (`+0.86%`) at `seq=4096` | **`DEPLOYED LEGS 2–8`** |
| **`Schulman-k3` KL** | Thinking Machines non-negative KL estimator | Cures linear-KL negative hacking (`-0.80` to `-6.01` → `>= 0.0`) | **`FIXED IN STAGE-3`** |
| **`FoX-GQA`** | Songlin Yang Forgetting Transformer inside `_fla_forgetting_attn` | `2.88×` needle mass at `T=256` CPU; Kaggle short-ctx regressed `p1..p4` (won `1024_p2` `5.161 vs 5.167`) | `HELD` (needs long-ctx test) |
| **`CTM-Sync-Readout`** | Sakana factored temporal mean/var readout (`16,384×` less VRAM) | Won `p1..p4` + `1024_p2` (`5.1462 vs 5.167`), **BUT** script omitted `aux_ce` | `CONFOUNDER-FLAGGED / NEEDS MATCHED RERUN` |
| **`HT-GS-CISPO` / `NVFP4`** | Qwen GSPO + MiniMax CISPO / NVIDIA Blackwell `sm_121` | `57.7×` / `95.1×` MSE cut CPU; floored `w_is>=0.8` drifted without `pi_old` on Kaggle; raw `NVFP4 = 2.35×` (`150.2 TF/s`) | `HELD` (inference NVFP4 path open) |

Full blueprints: [`AURELIUS_FRONTIER_CONCEPTS_AND_PROCESS_BLUEPRINT_20261218.md`](../reports/AURELIUS_FRONTIER_CONCEPTS_AND_PROCESS_BLUEPRINT_20261218.md), [`AURELIUS_GLOBAL_AI_LAB_MORPH_BLUEPRINT_20261218.md`](../reports/AURELIUS_GLOBAL_AI_LAB_MORPH_BLUEPRINT_20261218.md), [`GB10_KNAPSACK_AND_BLACKWELL_FP8_CANARY_20261218.md`](../reports/GB10_KNAPSACK_AND_BLACKWELL_FP8_CANARY_20261218.md).
