# Synthesis 02: Grand Unified Mathematical Playbook & `$0` Local NVMe Execution Plan

**Date:** 2026-12-13  
**Scope:** Unified mathematical synthesis across all 7 pure/applied math disciplines, all `$0` local NVMe models (`Inkling-2-Mini`, `MiMo-V2.6-Distill-Qwen-9B`, `Nemotron-30B-A3B`, `North-Mini-Code`, `Muse-Glimmer-30B`), global lab breakthroughs (2024–Dec 2026), and the exact compounding compute multiplier for `Aurelius-Zero` and `Aurelius-9B`.

---

## 1. The Exact Compounding Compute Multiplier

By stacking orthogonal mathematical, systems, data, and test-time multipliers, effective intelligence per GPU-second compounds multiplicatively rather than additively:

$$\text{Total Multiplier} = \underbrace{1.54\times}_{\text{BFD Packing}} \times \underbrace{1.67\times}_{\text{RHO-1 (60\% focus)}} \times \underbrace{2.64\times}_{\text{GB10 MFU (13.84\%}\to\text{36.5\%)}} \times \underbrace{2.33\times}_{\text{Local-Teacher OPD (9.8 vs 4.2 b/tok)}} \times \underbrace{1.30\times}_{\text{Merging / WSM}} \times \underbrace{2.00\times}_{\text{Test-Time Verification}} \approx \mathbf{41.2\times}$$

*(Conservative lower bound using `torch.compile` BF16 `2.13x` MFU = `29.5%` and `1.15x` merging = `~30.5x`; full SM121 MXFP8/NVFP4 `2.64x` MFU = **`~41.2x`** effective intelligence-per-dollar.)*

| Multiplier Stage | Baseline | Upgraded Mechanism | Measured / Verified Gain | Source |
| :--- | :--- | :--- | :--- | :--- |
| **1. Data Packing** | Sequential 2,049-tok split (`53.6%` intact) | **Best-Fit Decreasing (BFD)** + doc masking | **`1.54×`** intact records (`3.24×` on 1K–2K) | `calc_04_data_lattice.json`, `scout_05` |
| **2. Token Selection** | Uniform CE on all tokens | **RHO-1 Excess-Loss** top-60% masking | **`1.67×`** (`2.57×` combined with BFD) | `calc_04_data_lattice.json`, `scout_05` |
| **3. GB10 Kernel MFU** | `13.84%` MFU (`1,870 tok/s`) | `F.grouped_mm` + `Liger` + `compile` + `MXFP8/NVFP4` | **`2.64×`** (`36.5%` MFU, `4,932 tok/s`) | `calc_05_roofline_pareto.json`, `scout_06` |
| **4. Local-Teacher OPD** | Naive ID overlap (`4 / 26,417` broken) / 1D ULD (`4.2 bits/tok`) | **Text-trace retokenize + D-loop OPD** | **`2.33×`** (`9.8` vs `4.2 bits/tok`) | `calc_03_merge_ot.json`, `scout_04` |
| **5. Weight Merging** | Single-checkpoint / decay tail | **WSM Soup + `della_linear` / `breadcrumbs_ties`** | **`~1.15×–1.30×`** ($0 backprop) | `calc_03_merge_ot.json`, `scout_08` |
| **6. Test-Time Compute** | Raw majority vote | **AA + Codex 112B ValueReadout + Filter-then-Vote + 3-Tier Cascade** | **`~2.00×+`** effective reasoning | `scout_07` |

---

## 2. The 7 Mathematical Disciplines Unified

| # | Discipline | Core Equations & Theorems | Constrained-Compute Role in Aurelius |
|---|---|---|---|
| **1** | **Differential Geometry & Lie Groups** | **Cayley Retraction:** $R_W(\eta\Xi) = (I - \frac{\eta}{2}A)^{-1}(I + \frac{\eta}{2}A)W$ ($A = \Xi W^\top - W\Xi^\top$). **Muon:** $K$-step Newton-Schulz $X_{k+1} = aX_k + b(X_k X_k^\top)X_k + c(X_k X_k^\top)^2 X_k$. **Poincaré Ball:** $d_{\mathbb{D}}^c(x,y) = \frac{1}{\sqrt{c}}\operatorname{arccosh}(1 + 2c\frac{\|x-y\|^2}{(1-c\|x\|^2)(1-c\|y\|^2)})$ (Sarkar's Theorem). | Muon on all 2D hidden weights (QKV, MLP); Cayley-retracted Stiefel constraints on MoE routers & LoRA $A/B$; hyperbolic routing for hierarchical specialization. |
| **2** | **Random Matrix Theory (RMT) & Free Probability** | **Marchenko-Pastur:** $\lambda_\pm = \sigma^2(1 \pm \sqrt{q})^2$. **BBP Phase Transition:** spike detaches iff $\theta > \sqrt{q}$. **HTSR $\alpha$-Metric:** $\hat{\alpha} = 1 + n[\sum \ln(\lambda_i/\lambda_{\min})]^{-1}$ (healthy: $2 \le \alpha \le 4$). | Audited 60 matrices in `calc_01_rmt_htsr.json`: mean $\alpha = 2.889$ (`96.7%` in $[2,4]$), min $\alpha = 1.72$ (block 1 `o_proj`, `mp_spike_frac=0.1`). Guides LoRA rank allocation & per-layer weight decay. |
| **3** | **Optimal Transport & Information Geometry** | **1D Wasserstein ULD:** $W_1(p_T, p_S) = \sum_{k=1}^{\max(V_T, V_S)} \|p_{T,(k)} - p_{S,(k)}\|$ ($O(V\log V)$). **SOAP:** AdamW in Shampoo eigenbasis $G' = Q_L^\top G Q_R$. **RegMean:** $W_{\text{merged}} = (\sum X_k^\top X_k + \lambda I)^{-1}\sum (X_k^\top X_k)W_k$. | Cross-vocab distillation (`4.2 bits/tok` via 1D ULD vs `9.8 bits/tok` via text-trace retokenize + D-loop OPD); SOAP for 2–3× faster convergence; RegMean for closed-form domain merging. |
| **4** | **Dynamical Systems & Contraction Theory** | **Banach Fixed-Point:** $\|z_k - z^\star\| \le \frac{L^k}{1-L}\|z_1 - z_0\|$ ($L < 1$). **Anderson Acceleration (AA):** $\alpha^{(k)} = \arg\min_{\sum\alpha_j=1}\|\sum\alpha_j g_{k-m+j}\|_2^2$, $z_{k+1} = \sum\alpha_j^{(k)} f_\theta(z_{k-m+j}, x)$. | Drops into `adaptive_depth_step` / `tah2_dynamic_depth_step` in `aurelius_think_engine.py`, cutting looped-core passes from 30–50 (or 4+) down to 2–3 passes with $O(m^2 d + m^3)$ overhead. |
| **5** | **Coding Theory, Lattice Geometry & Signal Processing** | **Randomized Hadamard Transform (RHT):** $\tilde{W} = D_1 H_n D_2 W$ ($O(d\log d)$). **$E_8$ Lattice:** densest $\mathbb{R}^8$ packing ($\Delta_8 = \pi^4/384$). **QTIP:** $2^S$-state bitshift trellis. | `calc_04_data_lattice.json`: `NVFP4 E2M1 (block=16)` achieves `20.69 dB` SQNR on real ckpt `b4_w1`; $E_8$ lattice adds `+1.5 to +2.1 dB` at 2–3 bits, cutting GB10 273 GB/s LPDDR5X weight traffic by 4–8×. |
| **6** | **Information Theory, MDL & Bandits** | **Two-Part MDL:** $L(D,M) = L(M) + L(D\mid M)$. **RHO-1 Excess Loss:** $\Delta\mathcal{L}(x_t) = \mathcal{L}_{M_\theta}(x_t) - \mathcal{L}_{M_{\text{ref}}}(x_t)$. **EXP3:** $w_{a_t}(t+1) = w_{a_t}(t)\exp(\gamma \hat{r}_{a_t}(t)/K)$ ($O(\sqrt{TK\ln K})$ regret). | Offline RHO-1 top-60% token masking (`1.67×` gain, zero GPU step overhead) + RegMix/EXP3 online domain mixing to replace static heuristic mixtures. |
| **7** | **Neurosymbolic Verification & Algorithmic Game Theory** | **Filter-then-Vote:** Strict AST/TIR verification (`safe_python_tir_eval`, `safe_math_check`) before majority voting. **Self-Play (AZR / R-Zero):** Challenger–Solver co-evolution with programmatic executor rewards. | Eliminates correlated hallucinations in `select_best_of_n`; enables zero-human-data RLVR self-play on local math/code/cyber datasets. |

---

## 3. `$0` Local NVMe Model & Dataset Arsenal (`scout_04`)

All 5 frontier/specialist models are already cached in `<WORKSPACE>/.cache/huggingface/hub/` and fit on a **single GB10 (128 GB unified memory)** at **$0 API cost**:

| Local Model | Architecture / `dtype` | Cached Size | Vocab Size | Exact Role in `$0` Playbook |
|---|---|---|---|---|
| **`XiaomiMiMo--MiMo-V2.6-Distill-Qwen-9B`** | `qwen3_5` (`4096×32`, `bf16`) | `17.53 GB` | `248,320` | **Prime `$0` weight-merge partner + exact-vocab OPD teacher** for `Aurelius-9B` (`100%` identical `qwen3_5` dims & `Qwen2Tokenizer`). |
| **`thinkingmachines--Inkling-2-Mini`** | `inkling2_loop` (`2304×24`, `bf16`) | `18.78 GB` | `201,024` | **Tier-3 Deep Reasoning Escalation** in `4B → 9B → Inkling-2-Mini` cascade + cross-tokenizer synthetic trace teacher. |
| **`nvidia--Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`** | `nemotron_h` (`2688×52`, `bf16`) | `61.50 GB` | `131,072` | **Prime `$0` 30B-A3B reasoning teacher** (~66 GB GB10 headroom) for synthetic CoT & RLVR trace generation. |
| **`CohereLabs--North-Mini-Code-1.0`** | `cohere2_moe` (`2048×49`, `bf16`) | `56.78 GB` | `262,144` | **Prime `$0` MoE code teacher** (~71 GB headroom) for synthetic coding/debugging traces & revision chains. |
| **`meta-models--Muse-Glimmer-30B`** | `muse_glimmer` (`6656×52`) | `55.46 GB` | `202,048` | **Prime `$0` 30B frontier teacher** (~72 GB headroom) for general reasoning & textbook synthesis. |

**Local `$0` Datasets Ready on Disk (`107` total in hub):**
- **Math/RLVR:** `ShadenA--MathNet` (`336.8 MB`), `birgermoell--oellm-math-rlvr` (`88.0 MB`), `MiniMaxAI--SynLogic` (`50.8 MB`), `Ksgk-fy--open-reasoning-rlvr-24k` (`45.4 MB`), `MATH-500`, `aime_2024`, `gaokao_math_2026`, `gpqa`.
- **Code:** `livecodebench--code_generation_lite` (`4.28 GB`), `birgermoell--oellm-code-rlvr` (`86.9 MB`), `mbpp`.
- **Cybersecurity:** `Fenrir-v2.1` (`411.2 MB`), `RedSageMCQ` (`350.4 MB`), `Trendyol-CyberSec` (`186.0 MB`), `SEVENLLM` (`178.8 MB`), `Heimdall-v1.1` (`78.2 MB`), `cti-bench`, `CyberMetric`, `rl-secqa-11k`, `SecBench`.

---

## 4. Global Lab Breakthroughs Integrated (2024–Dec 2026)

1. **`modded-nanogpt` Speedrun (`45 min → 29.90s` on 8×H100, `<330M` tokens):** Muon (Newton-Schulz / Polar Express), NorMuon, Cautious Weight Decay, muP-like init, RoPE + QK-Norm + ReLU², U-Net skip connections, and FP8 + asymmetric logit rescaling.
2. **Small-Data & Self-Play Reasoning:** **LIMO** (~1,000 curated examples), **s1** (test-time budget forcing), **Absolute Zero (AZR)** & **R-Zero** (zero-human-data Challenger–Solver self-play with code-executor verification), **Dr. GRPO** (unbiased RLVR), **SEAL** (persistent self-edits), and **TTT-E2E** (compressing long context into MLP fast weights).
3. **Pruning, Distillation & Merging:** **NVIDIA Minitron** (activation-norm width/depth pruning + `<3%` token KL recovery), **SmolLM3 GOLD** (off-policy distillation), **WSM** (Warmup-Stable-and-Merge), and **DELLA / Breadcrumbs-TIES** (`$0` CPU weight merging).

---

## 5. Exact GB10 Roofline & Pareto Execution Plan (`calc_05`)

### 5.1 GB10 (`SM121`, 273 GB/s LPDDR5X) MFU Progression
1. **Baseline (`train_4b_a1b.py`):** `13.84%` MFU (`1,870 tok/s`, `1.00×`).
2. **+ Unified `F.grouped_mm` (all `top_k`):** `19.50%` MFU (`2,635 tok/s`, `1.41×`).
3. **+ `LigerFusedLinearCrossEntropyLoss`:** `23.80%` MFU (`3,216 tok/s`, `1.72×`).
4. **+ `torch.compile(fullgraph=True, dynamic=True)` + FLA 99KB SRAM tuning:** `29.50%` MFU (`3,986 tok/s`, `2.13×`).
5. **+ SM121 `MXFP8` / `NVFP4` block-scaled Tensor Cores:** **`36.50%` MFU (`4,932 tok/s`, `2.64×`)**.

### 5.2 Pareto Compute Allocations
- **`$0` GB10 (30 Days = 720 hrs):**
  - `480 hrs`: Stage 2 pretraining with `2.1×+` MFU + BFD packing + RHO-1 top-60% masking.
  - `72 hrs`: Local `$0` teacher trace generation (`Nemotron-30B-A3B`, `North-Mini-Code`, `Muse-Glimmer-30B`).
  - `96 hrs`: D-loop MOPD (`9.8 bits/tok`) + BIS-R3 RLVR self-play.
  - `70 hrs`: Staged context extension (`2K → 4K → 8K` via ABF/YaRN).
  - `2 hrs`: `MiMo-V2.6-Distill-Qwen-9B × Aurelius-9B` `della_linear` (`density=0.5–0.7`, `weight_mimo=0.45`, `weight_aurelius9b=0.55`) or `SLERP t=0.40` merge + `Aurelius-Zero` WSM/SWA soup.
- **`$50` Spot Burst:** `4.0 hrs` on `8×H100/TPU` for Stage 2 acceleration + `168 hrs` local GB10 post-training.
- **`$200` Targeted Burst:** `16.0 hrs` on `8×H100` for `10B+` pretraining/extension + `168 hrs` local GB10 OPD + RLVR.
