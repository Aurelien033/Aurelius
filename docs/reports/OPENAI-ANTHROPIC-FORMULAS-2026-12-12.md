# OpenAI & Anthropic GitHub Deep-Dive: 8 Calculated Formulas & Zero-Shock Upgrades for Aurelius-Zero-4B-A1B & Aurelius-9B

> **Date:** 2026-12-12  
> **Scope:** Exhaustive audit of `github.com/openai`, `triton-lang/triton`, `github.com/anthropics`, `github.com/safety-research`, and `decoderesearch/circuit-tracer`, paired with Python numerical simulations (`sim_openai_anthropic_formulas.json`) and CPU-verified zero-shock implementations.

---

## 1. Executive Summary of Implemented Code Upgrades

| Target File | Upgrade Implemented | Primary Source | CPU Verification |
| :--- | :--- | :--- | :--- |
| [train_4b_a1b.py](file:///home/aurelien033/aurelius_zero/train_4b_a1b.py) | `--attn-sink` (`SDPAWithSink` zeroed KV slot, `sinks=-20.0` zero-shock) & `--swiglu-clamp` (`L=7.0`) | `openai/gpt-oss`, `openai/circuit_sparsity` | `--test-resume` PASS |
| [aurelius_im3_trainer.py](file:///home/aurelien033/aurelius_zero/aurelius_im3_trainer.py) | `w2s_binary_logconf_loss`, `w2s_token_distill_loss`, `PSRReLUSteer` (zero-init), `alpha_kl_steering_ridge` | `openai/weak-to-strong`, `safety-research/constitutional-adapters` | `IM3_SELF_TEST: PASS` (`alpha_kl=0.01`) |
| [aurelius_think_engine.py](file:///home/aurelien033/aurelius_zero/aurelius_think_engine.py) | `effort_to_depth_and_budget`, `assistant_axis_cap`, `preventative_subspace_project` | `anthropics/claude-cookbooks`, `safety-research/assistant-axis`, `persona_vectors` | `THINK_ENGINE_SMOKE: PASS` |
| [mxfp4_gptq_lite.py](file:///home/aurelien033/aurelius_zero/mxfp4_gptq_lite.py) | OCP MXFP4 (`E2M1` + `UE8M0`, `B=32`, `4.25 bpp`) + `GPTQ-lite` 5-percentile row-wise clip search | `openai/gpt-oss`, `openai/parameter-golf` | `MXFP4_SELF_TEST: PASS` (`16.66 dB` SQNR) |

---

## 2. Numerical Results of the 8 Calculated Formulas

### Formula 1: Attention-Sink Softmax & Exact Gradient (`openai/gpt-oss` + `openai/circuit_sparsity`)
Adding a learned per-head virtual key logit $s_{h,m}$ with $\mathbf{V}_{\text{sink}} \equiv \mathbf{0}$ yields:
$$\alpha_{h,m,q,\text{sink}} = \frac{\exp(s_{h,m})}{\sum_{k \le q}\exp(z_{h,m,q,k}) + \exp(s_{h,m})}, \qquad \frac{\partial \mathcal{L}}{\partial s_{h,m}} = -\sum_q \alpha_{h,m,q,\text{sink}} \left\langle \frac{\partial \mathcal{L}}{\partial \mathbf{o}_{h,m,q}}, \mathbf{o}_{h,m,q} \right\rangle$$

- **Parameter overhead:** `80` scalars on Aurelius-Zero (`5 GQA × 16 heads`); `256` scalars on Aurelius-9B (`8 GQA × 32 heads`).
- **Autograd vs Analytical Gradient Max Error:** `3.05e-5` (verified).
- **Zero-Shock Init (`s_h = -20.0`):** `alpha_sink = 0.0`, `zero_shock_max_diff = 6e-7`.

### Formula 2: Clamped SwiGLU + OCP MXFP4 (`4.25 bpp`) + `GPTQ-lite` (`openai/gpt-oss` + `openai/parameter-golf`)
- **Kurtosis & Outlier Suppression (`N=200,000` Student-t `df=3.5`):**
  - Unclamped SwiGLU: `kurtosis = 790.3`, `|y|_max = 365.029`
  - `gpt-oss` Clamped (`L=7.0, alpha=1.702`): `kurtosis = 39.32`, `|y|_max = 56.000`
  - Stage-2 Zero-Shock Clamped (`L=7.0`, standard SiLU): `kurtosis = 50.73`, `|y|_max = 48.955`
- **MXFP4 (`4.25 bpp`) SQNR & Footprints:**
  - Gaussian MoE `(1024, 2048)`: `18.86 dB`; Heavy-tailed MoE: `17.44 dB`
  - Aurelius-Zero Routed MoE Footprint: Stage-1 `5.78 GB -> 1.54 GB`; Stage-2 `7.04 GB -> 1.87 GB`
- **Memory-Bandwidth Decode Ceilings (`tok/s`):**
  - **Aurelius-Zero on GB10 (`273 GB/s` spec / `161 GB/s` meas):** `136.5 -> 280.9 tok/s` (spec), `80.5 -> 165.7 tok/s` (meas)
  - **Aurelius-Zero on H200 (`4800 GB/s`):** `2400.0 -> 4938.9 tok/s`
  - **Aurelius-9B on GB10 (`273 GB/s`) / H200 (`4800 GB/s`):** `15.2 -> 43.7 tok/s` (GB10), `266.7 -> 768.0 tok/s` (H200)

### Formula 3: Weak-to-Strong Quantile-Calibrated `L_conf` (`openai/weak-to-strong`)
$$\mathcal{L}_{\text{conf}}(f, f_w) = (1 - \alpha(t)) \mathrm{CE}(f, f_w) + \alpha(t) \mathrm{CE}(f, \hat{f}_{\text{hard}})$$
- With `weak_acc = 0.878`, student reaches `0.9905` (`PGR = 0.9221`) at `alpha_max = 0.0` and `0.9900` (`PGR = 0.9180`) at `alpha_max = 0.25`.

### Formula 4: Lagrangian Effort-Budget & Loop-Depth Optimal Control (GPT-5 Router × Claude `effort`)
Solving $\max_{B, K} p(B, K \mid x) - \lambda \cdot \operatorname{Cost}(B, K, x)$ for Aurelius-Zero (`L_eff(K) = 8 + 12K`):
- **Low (`lambda=0.0020`):** Easy `K*=3, B*=4174` (`acc=0.9569`); Medium `K*=4, B*=4959` (`acc=0.7925`); Hard `K*=4, B*=6336` (`acc=0.5192`).
- **Medium–Max (`lambda <= 0.0008`):** Easy `K*=3, B*=7335..8192` (`acc=0.9668..0.9683`); Medium/Hard `K*=4, B*=8192` (`acc=0.8064 / 0.5289`).

### Formula 5: All-Layer Zero-Init PSR ReLU Steer + `AlphaKL` Ridge (`safety-research/constitutional-adapters`)
$$\mathbf{w} = (H_m^\top H_m + \beta M_b + \alpha I)^{-1} H_m^\top \mathbf{1}$$
- Exact `AlphaKL` bisection hits `kl_budget = 0.01 nats/pos` at `beta* = 3.823` (`target_proj = 0.5872`).
- **BF16 Merge Wash-out vs Runtime PSR Hook:** BF16 weight merging retains only `61.35%` of $\Delta W$ norm (`cosine_sim = 0.4618`), whereas runtime `PSRReLUSteer` retains `100.0%`.

### Formula 6: Assistant-Axis One-Sided Activation Capping + QR Subspace Projection (`safety-research/assistant-axis`, `persona_vectors`)
- At `tau = 2.0`: `benign_rel_distortion = 0.0` (`0.0%`), while suppressing `33.75%` of drift (`66.86%` at `tau = 1.0`).
- QR orthogonal gradient projection `(I - Q Q^T) g` on a 3D protected subspace (`math`, `verbosity`, `sycophancy`) retains `>99.9%` of gradient norm in `d=2048` and `d=4096`.

### Formula 7: OpenAI TopK SAE Scaling Law (`Gao et al. 2024`) × Anthropic Superposition (`Elhage et al. 2022`)
- Expanding Stage-1 (`23` routed experts, `n = 23,552`) to Stage-2 (`28` routed experts, `n = 28,672`) yields `+21.74%` dictionary capacity at fixed active FLOPs, reducing polysemantic interference.

### Formula 8: Calibration & `pass@k` vs `pass^k` (`Yao et al. 2024`)
- At per-trial `p = 0.70` (`c=11/16`): `pass@4 = 0.9962` vs `pass^4 = 0.1813`; `pass@8 = 1.0000` vs `pass^8 = 0.0128`.
- **Actionable Takeaway:** `Best-of-N` + `retool_tir_step` verification is mandatory to bridge `pass@k` to `pass^k` reliability.
