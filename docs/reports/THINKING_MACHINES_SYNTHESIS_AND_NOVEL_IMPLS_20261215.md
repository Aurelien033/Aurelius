# Thinking Machines Lab Synthesis, `ckpt_step_022000` Audit & Novel Implementations (2026-12-15)

## 1. Thinking Machines Lab Research Drops (2025 → Dec 2026)

1. **Inkling 2 Mini / Base** (Nov 24 & Dec 11, 2026; `26.4B` total / `5.4B` active, Apache-2.0):
   - Looped MoE (`6` prelude + `12` core × `3` passes + `6` coda = `48` logical layers).
   - **Common Origin + Cross-Pass AttnRes**: every pass restarts from the prelude output, and each core sublayer reads cross-pass messages from pass `p-1` via a gated rank-64 controller.
   - Mixed-precision distribution: `NVFP4` on layers `0–19`, `MXFP8` on coda `20–23`.
2. **End-to-End 4-Bit Training** (Jack Cook et al., Nov 13, 2026):
   - Blackwell-native `NVFP4` (block-16) FPROP + `MXFP8` (block-32) DGRAD/WGRAD.
   - Solves 1D block-16 transpose mismatch ($Q_{16}(W) \neq Q_{16}(W^T)^T$) via **Dequant → Transpose → Stochastic Rounding (SR) to MXFP8** so $\mathbb{E}[w_q] = \mathbb{E}[(w_q^T)^T]$, plus Random Hadamard Transforms (RHT).
3. **Interaction Models** (`TML-Interaction-Small`, May 11, 2026):
   - Full-duplex `200ms` micro-turn multi-stream (`0.40s` turn latency) pairing a fast Interaction Model with an asynchronous Background Reasoning Model.
4. **On-Policy Distillation (OPD)** (Kevin Lu et al., Oct 27, 2025):
   - Student generates rollouts; teacher grades those exact tokens via reverse-KL per-token advantage $A_t = \log \pi_T(x_t) - \log \pi_\theta(x_t)$ inside RL importance sampling (`9–30×` cheaper than sparse GRPO).
5. **LoRA Without Regret** (John Schulman et al., Sep 29, 2025):
   - Matches FullFT iff applied to **all linear + MoE/MLP layers** with `~10×` FullFT LR and small batches (`< 32`). For **RLVR**, **rank-1 matches FullFT**.
6. **Modular Manifolds** (Jeremy Bernstein, Sep 26, 2025):
   - Manifold Muon constrains weights to the Stiefel manifold ($W^T W = I$, $\kappa = 1$) via spectral-norm steepest descent + dual ascent.
7. **Defeating Nondeterminism in LLM Inference** (Horace He et al., Sep 10, 2025):
   - Batch-invariant RMSNorm/MatMul/Attention kernels eliminate RL train/inference mismatch and ensure bit-reproducible evals.

---

## 2. Real `ckpt_step_022000` Empirical Audits (`CPU-only`)

### A. NVFP4 (block-16), Selective RHT-16, and Transpose-SR Bias
| Weight Group | Kurtosis | Raw `NVFP4` SQNR | `NVFP4 + RHT-16` SQNR | RHT Gain | Transpose Mismatch (`RTN` → `SR 8×`) |
|---|---:|---:|---:|---:|---|
| `prelude_moe` (`w1`) | `2.786` | `20.34 dB` | `20.45 dB` | `+0.10 dB` | `10.89%` → `5.84%` |
| `core_moe` (`w1`) | `3.322` | `20.46 dB` | `20.44 dB` | `-0.03 dB` | `10.05%` → `5.82%` |
| `coda_moe` (`w1`) | `3.083` | `20.27 dB` | `20.45 dB` | `+0.17 dB` | `9.23%` → `5.78%` |
| `prelude_mix` (`q/o`) | `2.954` | `20.03 dB` | `20.46 dB` | `+0.43 dB` | — |
| `core_mix` (`q/o`) | `2.145` | `19.66 dB` | `20.46 dB` | **`+0.80 dB`** | — |
| `coda_mix` (`q/o`) | `2.158` | `19.67 dB` | `20.46 dB` | **`+0.79 dB`** | — |

### B. Spectral Norm, Condition Number & Effective Rank
- `prelude` (`n=4`): `mean_smax=25.45`, `mean_cond=63,748`, `max_cond=233,391`
- `core` (`n=8`, looped): **`mean_smax=28.33`**, **`mean_cond=77,443`**, **`max_cond=304,148`**
- `coda` (`n=6`): `mean_smax=27.35`, `mean_cond=87,780`, `max_cond=348,939`
- **Effective Rank** (`exp(H(s_i / sum s))`): `1528.8–1615.4 / 2048` (`74.6%–78.9%`) — healthy capacity, no rank collapse.
- **`SSBR` simulation** on `blocks.8._orig_mod.mix.k_proj.weight` (`2048×2048`, `cond=46,417.7`):
  - `eta=0.05`: `cond → 21,936.6` (`2.12×` drop), `cos_sim=0.999653`
  - `eta=0.10`: `cond → 14,058.9` (`3.30×` drop), `cos_sim=0.998463`

### C. MoE Expert Norm Inequality & xHC Lane Dominance
- Experts are orthogonal (`mean_cos=0.0005–0.0023`), but **norm inequality** is large: `norm_cv=0.451` at block 12 (`161.5–460.8`) and `0.462` at block 19 (`136.5–464.8`, `3.41×` spread).
- `xHC` `h_pre` remains lane-0 dominated (`min=0.000–0.125`, `max=1.000`).

---

## 3. Wave-1 Implementations (Wired in `train_4b_a1b.py` & `run_stage2_1b_leg.sh`)

1. **`CO-CPAR` (Common-Origin Cross-Pass AttnRes + Rank-64 Controller)**:
   - Zero-shock interpolated origin `h += tanh(co_cpar_origin_gate) * (h_prelude_out - h)` + per-core-layer `CrossPassAttnResCtrl(d, rank=64)` with zero-init `co_cpar_out`.
   - Cost: **`9.49M` params** (`0.274%` of `3.457B`), **`40.11M` FLOPs/tok** (`1.432%` of $K=3$ active FLOPs).
   - State memory at $K=3$ (`3:1` GDN:Attn): **`0.202 GB`** at `8K` (`3.66×` smaller than pure-attn `0.738 GB`), **`23.64 GB`** at `1M` (`4.00×` smaller than pure-attn `94.49 GB`).
2. **`SSBR` (Soft Stiefel-Band Polar Retraction)**:
   - Every `ssbr_every=10` steps on `core_block_range`: `P = polar_express_5(p) * (rms_p / rms_P); p = (1 - eta)*p + eta*P` (`eta=2e-3`).
3. **`EED-WD` (Expert Equi-Norm Weight Decay)**:
   - On 3D `BatchedExperts`: `ratio = (||W_e|| / mean_e ||W_e||)^2 - 1`, `decay = clip(lr * wd_eq * ratio, -0.02, 0.02)`, `W_e *= (1 - decay)`.

---

## 4. Wave-2 Intensive Breakthrough Roadmap

1. **Selective-RHT `NVFP4-FPROP` + `SR-MXFP8-BWD` + `MXFP8-Coda` on Blackwell GB10**:
   - `2.40×` GEMM speedup → **`1.36×–1.61×` end-to-end GB10 step speedup** (`45%–65%` GEMM fraction).
2. **`ATLAS` Omega-Rule Sliding-Window Momentum Delta-Rule in GDN**:
   - Multi-token associative recall inside GDN without expanding the `O(d_k d_v)` recurrent state.
3. **`InfiLoop + TAPS` (Trajectory Adaptive Progress-Fluctuation Scheduler)**:
   - Test-time `K=4..8+` scaling without overthinking/drift.
4. **`LOTUS` Parallel Latent-CoT + Dual-Teacher `Self-OPD` (`Pass-3 → Pass-1` + `Aurelius-9B / Inkling-2-Mini`) + `LoRA Without Regret` + Batch-Invariant Kernels**:
   - `r=16` all-linear+MoE OPD/SFT: `76.02M` params (`1.22 GB` BF16+AdamW); `r=1` RLVR: `4.75M` params (`76 MB`).
5. **`RLM` (Recursive Language Model) Python REPL in `agent/` + Single-Checkpoint `Pass-1/Pass-3` Full-Duplex Interaction Mode in `gateway/`**.
