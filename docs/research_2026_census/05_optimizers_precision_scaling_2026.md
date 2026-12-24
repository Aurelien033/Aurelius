# 2026 Research Census: Optimizers, Low-Precision Training & Scaling Laws

**Date:** 2026-12-24  
**Scope:** Dec 2025 – Dec 2026 breakthroughs + key 2025 precursors (`[VERIFIED]` via `search_web` & local Aurelius code inspection).  
**Evidence Tags:** `[VERIFIED]` = directly observed in search results or Aurelius source; `[INFERRED]` = engineering deduction from verified facts; `[UNVERIFIED/OPEN]` = open question or unverified detail.

---

## 1. Verified Timeline (Dec 2025 – Dec 2026, + Key 2025 Precursors)

### Key 2025 Precursors (Baseline Anchors)
- **2024-09 (2025 baseline):** **AdEMAMix** (`arXiv:2409.03137`) & **SOAP** (`arXiv:2409.11321`) — dual-EMA momentum and Shampoo-eigenbasis Adam (`[VERIFIED]`).
- **2024-11 / ICLR 2026:** **Cautious Optimizers** (`arXiv:2411.16085`) — sign-aligned update masking (`[VERIFIED]`).
- **2025-02:** **Scion** (`arXiv:2502.07529`, ICML 2025 Spotlight) & **Straight to Zero** (`arXiv:2502.15938`) — norm-constrained LMOs and linear decay-to-zero (`[VERIFIED]`).
- **2025-04:** **Dion** (`arXiv:2504.05295`) — amortized power-iteration orthonormalization for distributed sharded weights (`[VERIFIED]`).
- **2025-05:** **Polar Express** (`arXiv:2505.16932`, ICLR 2026 Oral) & **Quartet** (`arXiv:2505.14669`, ICML 2025) — minimax-optimal matrix sign polynomials and native MXFP4 scaling laws (`[VERIFIED]`).
- **2025-07:** **WSM** (`arXiv:2507.17634`) — Warmup-Stable-and-Merge decay-free LR schedule via checkpoint merging (`[VERIFIED]`).
- **2025-09:** **Fantastic Pretraining Optimizers I** (`arXiv:2509.02046`), **8-bit Muon** (`arXiv:2509.23106`), **NVFP4 Pretraining** (`arXiv:2509.25149`), **RLVR Scaling** (`arXiv:2509.25300`) (`[VERIFIED]`).
- **2025-10:** **NorMuon** (`arXiv:2510.05491`), **Cautious Weight Decay** (`arXiv:2510.12402`, ICLR 2026), **MARS-M** (`arXiv:2510.21800`), **TetraJet-v2** (`arXiv:2510.27527`, ICML 2026), **Reusing Overtrained LLMs** (`arXiv:2510.06548`), **SFT-RL Quagmires** (`arXiv:2510.01624`) (`[VERIFIED]`).

### Dec 2025 – Dec 2026 Census
- **2025-12:** **Dion2** (`arXiv:2512.16928`) — shrinks Muon orthogonalization cost by selectively orthonormalizing a fraction of rows/columns per step (`[VERIFIED]`).
- **2026-01:** **Quartet II** (`arXiv:2601.22813`) — NVFP4 pretraining with **MS-EDEN** unbiased gradient estimation (up to `4.2x` speedup over BF16 on Blackwell) (`[VERIFIED]`).
- **2026-01:** **Mano** (`arXiv:2601.23000`) — tangent-space momentum projection onto a rotational Oblique manifold (`[VERIFIED]`).
- **2026-03:** **To Use or not to Use Muon** (`arXiv:2603.00742`) — proves Muon strips GD's sequential simplicity bias (`[VERIFIED]`). **SFT vs RL** (`arXiv:2603.13985`) (`[VERIFIED]`).
- **2026-04:** **Test-Time Scaling Makes Overtraining Compute-Optimal** (`arXiv:2604.01411`) — $T^2$ scaling laws shift compute-optimal budgets into overtraining (`[VERIFIED]`).
- **2026-05:** **MuonQ** (`arXiv:2605.11396`, CoLM 2026) — 4-bit Muon state quantization (`7.3x` memory cut) via directional fidelity (`[VERIFIED]`). **Prescriptive Data-Constrained Scaling** (`arXiv:2605.01640`, COLM) (`[VERIFIED]`).
- **2026-06:** **Hyperball Optimization / MuonH** (`arXiv:2606.16899`) — fixes Frobenius norms of weights & updates, recovering `20–30%` token-equivalent speedup up to 1.2B (`[VERIFIED]`).
- **2026-07:** **WSqD** (`arXiv:2607.10959`) — horizon-free shifted inverse-sqrt base + linear cooldown (`[VERIFIED]`). **Hyperball May Not Be a Free Lunch** (`arXiv:2607.22444`) (`[VERIFIED]`). **Pretraining-to-Post-RL** (`arXiv:2607.16097`) (`[VERIFIED]`).
- **2026-08:** **Dion3** (`arXiv:2608.11612`) — full-stack orthogonal updates (CuteDSL kernels, Gram Newton-Schulz, megabatching) (`[VERIFIED]`). **Skewon / Stiefel Muon** (`arXiv:2608.06218`) — exact closed-form Stiefel Muon update (`[VERIFIED]`).
- **2026-09:** **HyperTransfer** (`arXiv:2609.07017`) — proves dynamic equivalence between Base Optimizers and Hyperball on scale-invariant nets (`[VERIFIED]`).
- **2026-12:** **End-to-End Scaling Ladders via IRT** (`arXiv:2612.36051`) — Item Response Theory scaling across 470M–8B; SFT+GRPO yields `1.84x` compute multiplier over SFT (`[VERIFIED]`).

---

## 2. Deep Mechanism Archaeology

### 2.1 Matrix Orthogonalization, Polar Polynomials & Distributed Variants
- **Muon Baseline & Update Rule:** For a 2D weight matrix $W_t \in \mathbb{R}^{m \times n}$, Muon forms Nesterov momentum $M_t = \mu M_{t-1} + G_t$ (or $G_t + \mu M_t$) and applies an approximate matrix sign $\text{msign}(\cdot)$ via 5 iterations of an odd polynomial $X_{k+1} = a_k X_k + b_k (X_k X_k^T) X_k + c_k (X_k X_k^T)^2 X_k$, scaled by aspect ratio $\sqrt{\max(1, m/n)}$ or RMS scale $0.2\sqrt{\max(m, n)}$ (`[VERIFIED]` in `train_4b_a1b.py` L2208).
- **Polar Express (`arXiv:2505.16932`):** Standard Newton-Schulz (NS) uses fixed cubic coefficients that converge slowly for small singular values (`[VERIFIED]`). Polar Express solves a per-step minimax optimization problem to choose iteration-specific polynomial coefficients $(a_k, b_k, c_k)$ that maximize the worst-case contraction of singular values toward $1$ under `bfloat16` precision (`[VERIFIED]`).
- **NorMuon (`arXiv:2510.05491`):** Muon's polar factor $O = \text{msign}(M)$ equalizes singular values but leaves row (neuron) norms highly non-uniform (`[VERIFIED]`). NorMuon tracks a row-wise second-order EMA:
  - $v_t = \beta_2 v_{t-1} + (1 - \beta_2) \text{mean}_{\text{col}}(U_t^2)$, and rescales rows by $r_t = \text{rsqrt}(v_t + \epsilon) / \text{mean}(\text{rsqrt}(v_t + \epsilon))$ (`[VERIFIED]` in `train_4b_a1b.py` L2191-2199).
  - **Critical ordering:** Row-normalization (`NorMuon`) and masking (`Cautious`) distort the unit singular spectrum if applied *after* orthogonalization; applying them *before* `polar_express_5` preserves orthogonality (`[VERIFIED]` in `apply_leg3_master_patch.py` L8).
- **Dion / Dion2 / Dion3 (`arXiv:2504.05295`, `2512.16928`, `2608.11612`):**
  - **Dion:** Replaces NS with amortized power iteration on momentum buffers aligned with FSDP/TP weight sharding (`[VERIFIED]`).
  - **Dion2:** Shrinks orthogonalization compute/communication by selectively orthonormalizing only a fraction of rows/columns per step (`[VERIFIED]`).
  - **Dion3:** Full-stack revision pairing Gram Newton-Schulz ($G^T G$ or $G G^T$) with custom CuteDSL kernels, megabatched communication, and refined row-selection rules (`[VERIFIED]`).
- **8-bit Muon (`arXiv:2509.23106`) & MuonQ (`arXiv:2605.11396`):**
  - **8-bit Muon:** Lacks Adam's $v_t$ second-moment accumulator, preventing error compounding under simple blockwise linear `int8` quantization (`62%–74%` state memory reduction with parity on val loss) (`[VERIFIED]`).
  - **MuonQ (4-bit):** Because `msign` discards singular magnitudes, naive 4-bit quantization rotates singular vectors (`[VERIFIED]`). MuonQ uses pre-quantization normalization, structural decomposition for dominant singular components, and $\mu$-law companding to achieve `7.3x` memory compression (`[VERIFIED]`).

### 2.2 Geometry, Variance Reduction & Cautious Rules
- **Hyperball (`MuonH`, `arXiv:2606.16899`):** Constrains both weight matrices and updates to fixed Frobenius norms:
  - $W_t \leftarrow r \cdot \frac{W_t - \eta \hat{U}_t}{\|W_t - \eta \hat{U}_t\|_F}$ where $\hat{U}_t = U_t / \|U_t\|_F$ and $r = \|W_0\|_F$ (`[VERIFIED]`).
  - Removes decoupled WD tuning, improves width/depth LR transfer, and yields `20–30%` token-equivalent speedup on Qwen3-style models up to `1.2B` (`[VERIFIED]`).
- **Mano (`arXiv:2601.23000`) & Skewon (`arXiv:2608.06218`):**
  - **Mano:** Projects momentum onto the tangent space of a rotational Oblique manifold via alternating column-row normalization, avoiding heavy retractions (`[VERIFIED]`).
  - **Skewon:** Proves Muon on the Stiefel manifold admits an exact closed-form update without iterative inner loops, with first-order convergence guarantees (`[VERIFIED]`).
- **Cautious Optimizers (`arXiv:2411.16085`) & Cautious WD (`arXiv:2510.12402`):**
  - Cautious masking zeroes coordinates where update $u_t$ opposes current gradient $g_t$ ($u_t \odot g_t > 0$) and rescales by mask density, preserving Adam's Hamiltonian (`[VERIFIED]`).
  - Cautious WD applies weight decay only where $u_t \odot x_t \ge 0$, preserving the original loss rather than a regularized surrogate (`[VERIFIED]`).
- **MARS-M (`arXiv:2510.21800`):** Integrates scaled stochastic recursive momentum variance reduction into Muon, improving theoretical convergence rate from $\tilde{\mathcal{O}}(T^{-1/4})$ to $\tilde{\mathcal{O}}(T^{-1/3})$ (`[VERIFIED]`).
- **SOAP (`arXiv:2409.11321`), Kron, AdEMAMix (`arXiv:2409.03137`), Scion (`arXiv:2502.07529`):**
  - **SOAP & Kron:** SOAP runs Adam inside Shampoo's Kronecker eigenbasis (`~1.3x` wall-clock speedup over AdamW on `130M–520M` models, excelling at high Chinchilla multiples) (`[VERIFIED]`).
  - **AdEMAMix:** Dual-EMA gradient mixture (short-term + tens-of-thousands-step long-term) (`[VERIFIED]`).
  - **Scion:** Norm-ball LMOs (spectral/sign) storing only weights and half-precision gradients (`[VERIFIED]`).

### 2.3 Low-Precision Training (FP8 / MXFP4 / NVFP4) & Quantization Bounds
- **NVFP4 vs MXFP4 Format Geometry:**
  - **MXFP4 (OCP):** 1D blocks of `32` `E2M1` elements sharing an `E8M0` (power-of-two) scale factor (`[VERIFIED]`).
  - **NVFP4 (Blackwell-native):** Smaller 1D blocks of `16` `E2M1` elements (or $16 \times 16$ 2D blocks) with higher-precision `E4M3` scale factors, cutting outlier granularity error (`[VERIFIED]`).
- **16x16 RHT & Unbiased Rounding:** Applying a $16 \times 16$ Random Hadamard Transform (RHT) rotates block distributions into near-Gaussian profiles, tightly bounding block-level outlier variance (`[VERIFIED]`). Deterministic round-to-nearest (RTN) introduces systematic gradient bias in backward passes, stalling convergence (`[VERIFIED]`).
- **Quartet II (`arXiv:2601.22813`) & MS-EDEN:** Element-wise Stochastic Rounding (SR) preserves unbiasedness but suffers high variance and representation loss (`[VERIFIED]`). MS-EDEN shifts stochasticity to group-wise scale factors after RHT, cutting quantization error by `>2x` vs standard SR (`[VERIFIED]`). Combined with a "4/6" forward scale selection heuristic, Quartet II achieves up to `4.2x` speedup over BF16 on Blackwell (`[VERIFIED]`).
- **TetraJet-v2 (`arXiv:2510.27527`):** Combines unbiased double-block quantization with `OsciReset` (suppressing weight oscillation bottlenecks) and `OutControl` (mixed-precision outlier protection) (`[VERIFIED]`).
- **Blackwell MXFP8 RL & Structured SR (`S3R-EC`):** MXFP8 training (`verl` + Megatron/TE) paired with vLLM/SGLang grid alignment cuts RL rollout KL divergence (`[VERIFIED]`). `S3R-EC` shares random thresholds across tokens/elements while subtracting mean rounding offset, removing vector-unit SR bottlenecks (`[VERIFIED]`).

### 2.4 Schedules & Scaling Laws (WSD, Overtraining, Post-Training)
- **WSD, WSM (`arXiv:2507.17634`), WSqD (`arXiv:2607.10959`) & Linear-to-Zero (`arXiv:2502.15938`):**
  - Linear decay to `0` outperforms cosine decay to `0.1 * lr` under optimal peak LR (`[VERIFIED]`).
  - **WSM:** Replaces explicit LR decay with checkpoint merging over a stable plateau; merge duration is the dominant factor and outperforms standard WSD on MMLU-Pro and MATH (`[VERIFIED]`).
  - **WSqD:** Replaces WSD's constant plateau with a shifted inverse-square-root base ($1/\sqrt{t + c}$) plus linear cooldown, enabling horizon-free continuation (`[VERIFIED]`).
- **Overtraining & Data-Constrained Laws:**
  - **$T^2$ Scaling (`arXiv:2604.01411`):** Factoring in test-time compute (repeated sampling/search) shifts compute-optimal pretraining budgets heavily into the overtraining regime (`[VERIFIED]`).
  - **Multi-Stage Saturation (`arXiv:2510.06548`):** Continual pretraining or model growth on already overtrained weights exhibits logarithmic diminishing returns with first-stage overtraining ratio (`[VERIFIED]`).
  - **Data-Constrained WD (`arXiv:2605.01640`):** Models token-repetition excess loss via an additive overfitting penalty; strong weight decay ($\lambda = 1.0$) slashes this overfitting coefficient by `~70%` (`[VERIFIED]`).
- **Post-Training Scaling (`arXiv:2509.25300`, `2510.01624`, `2612.36051`):**
  - **RLVR Scaling:** Test loss vs compute/data follows predictive power-laws (Qwen2.5 `0.5B–72B`), with latent learning efficiency saturating at large $N$ and performance governed more by total optimization steps than sample uniqueness (`[VERIFIED]`).
  - **SFT-RL Quagmires:** SFT training loss fails to predict post-RLVR performance; `Pass@k` and held-out generalization loss are superior proxies (`[VERIFIED]`).
  - **IRT Scaling Ladders (`arXiv:2612.36051`):** Evaluated across 16 models (`470M–8B`) and 15 benchmarks; Item Response Theory latent capability reduces benchmark prediction error by `1.7x–2.5x` vs BpB, and measures SFT+GRPO as a `1.84x` compute multiplier over SFT alone (`[VERIFIED]`).

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

1. **Equal-Tuning Collapse (`arXiv:2509.02046`):** Claimed `1.4x–2x` optimizer speedups over AdamW often came from under-tuned AdamW baselines; matrix-optimizer speedups shrink from `~1.4x` at small scales to `~1.1x` at `1.2B` under constant WD (`[VERIFIED]`).
2. **Hyperball Critique (`arXiv:2607.22444` & `2609.07017`):** Hyperball's gains largely arise from implicit angular step-size scheduling rather than superior update directions (`[VERIFIED]`); radial updates contribute little to angular movement, and aggressive decay still hurts final loss (`[VERIFIED]`).
3. **Muon Loss of Simplicity Bias & MoE Friction (`arXiv:2603.00742`):** Orthogonalization strips GD's sequential simplicity bias, risking spurious feature fitting (`[VERIFIED]`). Unconstrained Muon destabilizes MoE router load balance (`[VERIFIED]`), and high momentum (`0.97`) caused `NaN` divergence in Aurelius-Zero canaries (`[VERIFIED]` in `README.md`).
4. **SFT-to-RLVR Quagmire (`arXiv:2510.01624`):** Over-optimized or homogeneous SFT can make post-RLVR performance *worse* than RLVR directly on the base model (`[VERIFIED]`).
5. **FP4/BF16 Precision Traps:** Deterministic RTN stalls NVFP4 backward passes; weight oscillation requires explicit suppression (`OsciReset`) (`[VERIFIED]`). Even in BF16, Aurelius-Zero's `87,168` RMSNorm weights froze at `1.0` without FP32 masters (`[VERIFIED]` in `README.md`).

---

## 4. Direct Aurelius Transfer & Integration Opportunities

| Aurelius Target | Current State (`[VERIFIED]` in repo) | 2026 Research Transfer Opportunity | Priority / Risk |
| :--- | :--- | :--- | :--- |
| **`HybridMuonAdamW`** (`train_4b_a1b.py` L2048) | Has `polar_express_5`, `normuon`, `cautious`, `fp8_muon_state` (int8), `muon_sr`, `ssbr_eta`, `manifold_muon_core_cap`, `adam_master`. | 1. **Hyperball (`MuonH`) wrapper:** Replace `muon_wd` + ad-hoc `ssbr_eta` on `core_2d` with exact Frobenius-sphere retraction to test `20–30%` speedup without WD tuning (`[INFERRED]`).<br>2. **Cautious WD (`arXiv:2510.12402`):** 1-line sign mask (`u * p >= 0`) on AdamW/Muon WD.<br>3. **MARS-M (`arXiv:2510.21800`):** Variance-reduced momentum for `muon_params` (`[INFERRED]`). | High / Low risk (ablate on tiny canary first) |
| **Leg-3+ (`apply_leg3_master_patch.py`)** | Already reorders `Cautious + NorMuon` *before* `polar_express_5`, protects `a_proj` (`wd=0.0`), caps `gdn2_erase/write` (`<= 4.0`). | 1. **WSqD (`arXiv:2607.10959`):** If extending Leg-3+ horizon, shift plateau from constant to $1/\sqrt{t}$ before linear-to-zero cooldown.<br>2. **WSM / SWA Soup (`arXiv:2507.17634`):** Merge final $K$ Leg-3 checkpoints instead of single-checkpoint eval (`[INFERRED]`). | High / Very low risk |
| **`lora_muon.py`** | Implements `LoRAMuon` (`O(r^2(m+n))` tangent-space Muon) + `SkewonSO4` closed-form `SO(4)` descent. | 1. **Exact Stiefel Skewon (`arXiv:2608.06218`):** Generalize `SkewonSO4` closed-form polar/geodesic updates to rectangular Stiefel factors $L, R$ (`[INFERRED]`).<br>2. **Stage-3B RLVR Guard (`arXiv:2510.01624`):** Track `Pass@k` & held-out val loss rather than SFT loss before RLVR (`[INFERRED]`). | Medium / Medium risk |
| **`Aurelius-Zero-v2`** (`aurelius_zero_v2_arch.py`) | Clean-slate prototype: `FP32BlockAttnRes`, `Rank64LoopController`, `InklingLogGQA`, Dual-Softcap MoE. | 1. **Blackwell NVFP4 + MS-EDEN (`arXiv:2601.22813`):** Design linear dims as multiples of `16` for `16x16` RHT + MS-EDEN if targeting B200/GB10 (`[INFERRED]`).<br>2. **MuonQ 4-bit state (`arXiv:2605.11396`):** Upgrade `fp8_muon_state` (`int8`) to 4-bit directional companding if memory-bound (`[INFERRED]`).<br>3. **IRT Scaling Ladder (`arXiv:2612.36051`):** Use IRT latent capability across tiny-v2 → 4B-v2 (`[INFERRED]`). | Medium / Low risk (architecture-ready) |

### 4.1 Concrete Integration Notes for Aurelius
- **`HybridMuonAdamW` (`train_4b_a1b.py` L2048–2280):** Already implements `polar_express_5`, `normuon`, `cautious`, `fp8_muon_state` (per-tensor `int8` absmax scale), `muon_sr`, `expert_equinorm_wd`, `ssbr_eta`, and `manifold_muon_core_cap` (power-iteration spectral cap on `core_block_range=(4,16)`) (`[VERIFIED]`). Replacing `ssbr_eta` + `muon_wd` with a Hyperball (`MuonH`) Frobenius retraction test on `tiny-v2` is a 10-line ablation (`[INFERRED]`).
- **`apply_leg3_master_patch.py` (L1–65):** Already patches the Leg-2 → Leg-3 boundary by preserving `wd=0.0` groups on resume, protecting `a_proj`, capping `gdn2_erase/write` spectral norms `<= 4.0`, and reordering `Cautious + NorMuon` *before* `polar_express_5` (`[VERIFIED]`). Adding **Cautious WD** (`u * p >= 0` mask) and **WSM checkpoint merging** over the final Leg-3 checkpoints requires zero architecture changes (`[INFERRED]`).
- **`lora_muon.py` (L1–120):** Implements `LoRAMuon` (`O(r^2(m+n))` tangent-space Muon) and `SkewonSO4` (`[VERIFIED]`). Stage-3A/3B presets (`gamma=0.0/0.15`, `max_spectral_norm=0.25`) align directly with `arXiv:2608.06218` closed-form Stiefel Skewon updates (`[INFERRED]`).
- **`Aurelius-Zero-v2` (`aurelius_zero_v2_arch.py` L20–120):** Default config (`d=2048`, `h_exp=1024`, `gate_rank=64`) has all linear dimensions divisible by `16`, making it natively compatible with `16x16` RHT and NVFP4/MS-EDEN kernels (`[VERIFIED]` dims; `[INFERRED]` kernel compatibility).

---

## 5. Verified Source Table

| Title / Topic | Source URL | Date | Type | License |
| :--- | :--- | :--- | :--- | :--- |
| AdEMAMix | `https://arxiv.org/abs/2409.03137` | 2024-09 | Preprint | arXiv |
| SOAP | `https://arxiv.org/abs/2409.11321` | 2024-09 | Preprint | arXiv |
| Cautious Optimizers | `https://arxiv.org/abs/2411.16085` | 2024-11 / ICLR 2026 | Paper + Repo (`kyleliang919/C-Optim`) | `[UNVERIFIED/OPEN]` |
| Scion | `https://arxiv.org/abs/2502.07529` | 2025-02 / ICML 2025 | Conference | arXiv |
| Straight to Zero | `https://arxiv.org/abs/2502.15938` | 2025-02 | Preprint | arXiv |
| Dion / Dion2 / Dion3 | `https://arxiv.org/abs/2504.05295`, `2512.16928`, `2608.11612` | 2025-04 to 2026-08 | Preprints + `github.com/microsoft/dion` | MIT (`[VERIFIED]`) |
| Quartet & Quartet II | `https://arxiv.org/abs/2505.14669`, `2601.22813` | 2025-05 / 2026-01 | ICML 2025 / Preprint | arXiv |
| Polar Express | `https://arxiv.org/abs/2505.16932` | 2025-05 / ICLR 2026 Oral | Conference | arXiv |
| WSM (Warmup-Stable-Merge) | `https://arxiv.org/abs/2507.17634` | 2025-07 | Preprint | arXiv |
| Fantastic Pretraining Opts I & II (Hyperball) | `https://arxiv.org/abs/2509.02046`, `2606.16899` | 2025-09 / 2026-06 | Preprints | arXiv |
| 8-bit Muon | `https://arxiv.org/abs/2509.23106` | 2025-09 | Preprint | arXiv |
| NVFP4 Pretraining (NVIDIA) | `https://arxiv.org/abs/2509.25149` | 2025-09 | Preprint | arXiv |
| RLVR Scaling Behaviors | `https://arxiv.org/abs/2509.25300` | 2025-09 / ACL 2026 | Conference | arXiv |
| SFT-RL Quagmires | `https://arxiv.org/abs/2510.01624` | 2025-10 / NeurIPS | Conference | arXiv |
| NorMuon | `https://arxiv.org/abs/2510.05491` | 2025-10 | Preprint | arXiv |
| Reusing Overtrained LLMs | `https://arxiv.org/abs/2510.06548` | 2025-10 | Preprint | arXiv |
| Cautious Weight Decay | `https://arxiv.org/abs/2510.12402` | 2025-10 / ICLR 2026 | Conference | arXiv |
| MARS-M | `https://arxiv.org/abs/2510.21800` | 2025-10 | Preprint | arXiv |
| TetraJet-v2 | `https://arxiv.org/abs/2510.27527` | 2025-10 / ICML 2026 | Conference | arXiv |
| Mano | `https://arxiv.org/abs/2601.23000` | 2026-01 | Preprint | arXiv |
| To Use or not to Use Muon | `https://arxiv.org/abs/2603.00742` | 2026-03 | Preprint | arXiv |
| SFT vs RL Post-Training | `https://arxiv.org/abs/2603.13985` | 2026-03 | Preprint | arXiv |
| Test-Time Scaling Overtraining ($T^2$) | `https://arxiv.org/abs/2604.01411` | 2026-04 | Preprint | arXiv |
| Prescriptive Data-Constrained Scaling | `https://arxiv.org/abs/2605.01640` | 2026-05 / COLM | Conference | arXiv |
| MuonQ (4-bit Muon) | `https://arxiv.org/abs/2605.11396` | 2026-05 / CoLM | Conference | arXiv |
| WSqD Schedule | `https://arxiv.org/abs/2607.10959` | 2026-07 | Preprint | arXiv |
| Pretraining to Post-RL | `https://arxiv.org/abs/2607.16097` | 2026-07 | Preprint | arXiv |
| Hyperball May Not Be a Free Lunch | `https://arxiv.org/abs/2607.22444` | 2026-07 | Preprint | arXiv |
| Stiefel Muon / Skewon | `https://arxiv.org/abs/2608.06218` | 2026-08 | Preprint | arXiv |
| HyperTransfer | `https://arxiv.org/abs/2609.07017` | 2026-09 | Preprint | arXiv |
| End-to-End IRT Scaling Ladders | `https://arxiv.org/abs/2612.36051` | 2026-12 | Preprint | arXiv |
