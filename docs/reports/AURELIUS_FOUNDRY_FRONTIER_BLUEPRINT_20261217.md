# The Aurelius Foundry: Frontier Synthesis, Proprietary Inventions & Master Pipeline Blueprint

**Date:** 2026-12-17  
**Mission:** Establish a repeatable, independent, first-principles foundational model factory (**Aurelius Foundry**) that joins the frontier conversation by exploiting **looped hybrid GDN + Attention + xHC + MoE** physics rather than brute-forcing 100k-GPU dense scale.

---

## 1. Global Frontier Synthesis (18 Major & Independent Labs, 2024–2026)

### A. Key Breakthroughs Moving Intelligence per FLOP
- **DeepSeek (V3/R1/NSA/DSA/mHC/Engram):** Aux-loss-free MoE balancing, Multi-Token Prediction (MTP), fine-grained FP8, **mHC** (Birkhoff-polytope Sinkhorn-Knopp doubly stochastic residual mixing), and **Engram** ($O(1)$ conditional $N$-gram memory obeying a U-shaped MoE/Engram sparsity law).
- **Qwen (Qwen3-Next/3.5):** **3:1 Gated DeltaNet (GDN) : Full Attention** hybrid backbone — 75% $O(1)$ recurrent state + 25% periodic sharp retrieval.
- **Moonshot AI (Kimi K2/KDA/MuonClip):** **MuonClip** (Newton-Schulz spectral orthogonalization + QK-clipping yielding ~2× compute efficiency and zero loss spikes across 15.5T tokens) + **KDA** (fine-grained per-channel decay).
- **ByteDance Seed (Ouro):** Pre-trained **Looped Transformers** ($T$ recurrent passes) matching 4× larger dense models (1.4B/2.6B beating 8B–12B) via orthogonal **Recursive Depth ($T$)** + entropy-regulated early exit.
- **MiniMax (M1 / CISPO / Lightning Attention):** **CISPO** (clipping importance sampling weights rather than token policy updates) cutting RL FLOPs to 25–30% of GRPO/DAPO.
- **Google DeepMind (Titans/MIRAS, AlphaEvolve):** Test-time neural memory updated via **surprise (gradient magnitude) + momentum + forgetting**; evolutionary coding agents optimizing kernels & math.
- **Anthropic (CLTs / Character Training):** Cross-Layer Transcoder attribution graphs auditing silent internal workspaces; why-first character training.
- **OpenAI (o1/o3/Deliberative Alignment) & Meta FAIR (COCONUT/BLT/LCM):** Multi-axis test-time compute (latent × search × tool execution) and entropy-driven compute allocation.
- **Thinking Machines Lab:** **On-Policy Distillation (OPD)** (~10× cheaper than RL), **Batch-Invariant Ops (`BIO`)** (bitwise-identical rollout/trainer logprobs), and **LoRA Without Regret** (all-linear + MoE, 10× LR).
- **Sakana AI, Liquid AI, Prime Intellect, AllenAI, Nous, FLA/Songlin Yang, Allen-Zhu, ARC/TTT:** Evolutionary self-improvement (**DGM**), hardware-in-the-loop NAS (**STAR**), decentralized **OpenDiLoCo/PRIME-RL**, deterministic **RLVR** (`Base → SFT → DPO/OPD → RLVR`), **DeMo/DisTrO** ($10^2$–$10^4\times$ comm compression), **FLA/GDN-2/FoX** Triton kernels, **Allen-Zhu's 2-bit/param & SNR laws** (1/8 junk SNR → 1/20 knowledge absorption), and **TRM / TTT-E2E** test-time fast-weight plasticity.

### B. The 10 Defining Traits of Frontier Models (2026)
1. Sub-quadratic 3:1 recurrent-to-attention memory bandwidth.
2. Matrix-geometry optimizers (MuonClip, ~2× compute multiplier).
3. Orthogonal sparsity axes (Aux-free MoE × $O(1)$ Engram conditional memory).
4. Manifold-constrained multi-stream residual routing (Birkhoff polytope / mHC).
5. Recursive latent depth ($T$) & entropy-driven dynamic compute.
6. Dense + bitwise-exact post-training supervision (OPD + CISPO + BIO).
7. High-SNR, multi-paraphrase, verifier-closed data flywheels.
8. Multi-axis test-time compute (latent loops × search × sandbox tools).
9. Long-horizon agentic grounding & self-correction.
10. Principled character calibration & mechanistic attribution auditability.

### C. The 6 Open Bottlenecks Where Even Frontier Labs Are Stuck (Aurelius Whitespace)
1. Co-designing recursive latent depth ($T$) with sub-quadratic GDN+Attn memory.
2. Loop-conditioned residual geometry & preventing representation collapse/overshoot across $T$.
3. Decoupling static 2-bit/param recall from looped MoE reasoning compute.
4. True continual learning & test-time fast-weight plasticity (ARC-AGI-3 wall).
5. Credit assignment for silent latent reasoning (bridging Ouro/COCONUT and RLVR).
6. Calibrated self-halting & latent-to-output faithfulness over long horizons.

---

## 2. Empirical Physics Laws of Aurelius Zero

| Status | Mechanism | Empirical Kaggle Measurement | Design Law |
|---|---|---|---|
| **PROVEN** | `SS-ASTE` Router | Won all 4 passes (`p2=6.9229` vs `6.9410`); recovered `90.1%` dead routed params | Keep routing grads bounded without softmax saturation |
| **PROVEN** | `DiffGate` | Beat control on `p2/p3/p4` (`+1.1%` tok/s) | Zero-shock GQA sibling cancellation sharpens multi-pass attention |
| **PROVEN** | `HybridMuonAdamW` (`Polar+NorMuon+SSBR+EED-WD`) | `p3=6.9258 < p2=6.9283` (zero drift!), `cond=849.5`, `moe_norm_cv=0.0051` | Spectral conditioning of weight-tied core governs multi-pass stability |
| **PROVEN** | `ZeroStateCache` + P1→P3 Spec | **`1.707×`** CUDA speedup; **`86.21%`** P1→P3 draft agreement | Fast-weight GDN gates stay interior; P1 is a high-agreement self-drafter |
| **PROVEN** | `grow_aurelius_zero.py` | `3.46B→4.31B→7.56B→12.33B→15.72B`, `0.0` diff on tree/h_exp/depth/hyperclone/passes/engram | Every new module must be `0.00e+00` zero-shock & 4-axis composable |
| **REJECTED** | `--attn-value-residual` | **`+0.1110` p2** / **`+0.1733` p4** regression | Never anchor active core states back to stale Pass-1 values |
| **REJECTED** | `--canon-a` | **`+0.0495` p2** / **`+0.0883` p4** regression | Never apply static Conv1d inside a weight-tied looped core |
| **REJECTED** | `--loop-sparse-moe-frac 0.6` | **`+0.0273` p2** regression for `0.19%` time | Never prune tokens from MoE mid-loop |
| **REJECTED** | `--res-norm-thermostat` & Unanchored OPD | RNT: `+0.0337` p2; Unanchored OPD: `p3` regressed | Control stability via operator geometry, not norm penalties; always anchor OPD |

---

## 3. The Aurelius Method: 7 Proprietary Inventions & Exact Equations

### Invention 1: `SCAL-Loop` (Spectral Contraction & Type-II Anderson Secant Loop Dynamics)
- **Equations**: For pass $k \ge 2$ with Stream-0 increment $\Delta^{(k)} = \tilde{H}^{(k)}_{:,:,0,:} - h^{(k-1)}$ and $\delta r_t^{(k)} = \Delta_t^{(k)} - \Delta_t^{(k-1)}$:
  $$\theta_t^{(k)} = \tau_{\max}\tanh\!\left(\frac{\langle \Delta_t^{(k)}, \delta r_t^{(k)}\rangle}{\tau_{\max}(\|\delta r_t^{(k)}\|_2^2 + \varepsilon)}\right), \qquad \lambda_k = \frac{1}{1 + \operatorname{softplus}(c_0)(k-1)^{\operatorname{softplus}(\nu)+0.5}}$$
  $$H_{t,:,0,:}^{(k)} = h_t^{(k-1)} + \Delta_t^{(k)} - \tanh(\gamma_{\text{and}})\operatorname{sg}(\theta_t^{(k)})\big[(h_t^{(k-1)}-h_t^{(k-2)}) + \delta r_t^{(k)}\big] + \tanh(\gamma_{\text{damp}})(\lambda_k - 1)\Delta_t^{(k)}$$
  $$\mathcal{L}_{\text{contract}} = \lambda_c \sum_{k=2}^K \mathbb{E}_{b,t}\!\left[\operatorname{ReLU}\!\left(\frac{\|\Delta_{b,t}^{(k)}\|_2}{\operatorname{sg}(\|\Delta_{b,t}^{(k-1)}\|_2)+\varepsilon} - \rho_\star\right)^2\right] \quad (\rho_\star = 0.85)$$
- **Zero-Shock**: $\gamma_{\text{and}} = \gamma_{\text{damp}} = 0 \implies 0.00\text{e+}00$. **Cost**: `4` scalars, `128 MiB` VRAM, `<0.002%` FLOPs.
- **Pilot Gate**: `val_loss_p3 < val_loss_p2` and `val_loss_p4 <= val_loss_p2 + 0.003` (curing $K=3/4$ overshoot). **Stage**: **Stage-2 (Leg 5)**.

### Invention 2: `PC-CBxHC` (Pass-Coupled Cayley–Birkhoff Functional Stream Transport)
- **Equations**: Cures `40/40` `xHC` stream collapse ($M \approx I_4$) by multiplying Sinkhorn $\mathcal{B}_4$ by a pass-indexed $\mathrm{SO}(4)$ Cayley rotation:
  $$A_{\ell,s}^{(p)} = \tanh(\alpha_{\ell,s}^{\text{rot}})(S_{\ell,s}^{(p)} - (S_{\ell,s}^{(p)})^\top), \qquad Q_{\ell,s}^{(p)} = (I_4 - A_{\ell,s}^{(p)})(I_4 + A_{\ell,s}^{(p)})^{-1} \in \mathrm{SO}(4)$$
  $$T_{\ell,s}^{(p)} = Q_{\ell,s}^{(p)}\operatorname{Sinkhorn}_3(\text{log\_h}_{\ell,s}), \qquad \|T_{\ell,s}^{(p)}\|_2 \le \|Q_{\ell,s}^{(p)}\|_2 \|M_{\ell,s}\|_2 \le 1$$
- **Zero-Shock**: $\alpha^{\text{rot}} = \beta^{\text{rw}} = 0 \implies 0.00\text{e+}00$. **Cost**: `1,504` scalars (`6 KB`), `0 B` VRAM.
- **Pilot Gate**: $\ge 0.005$ nats `p2` improvement + stream-2/3 `rel_diff > 0.05`. **Stage**: **Stage-2 (Leg 1/5)**.

### Invention 3: `DSP-GDN` (Dual-Domain Surprise-Plasticity Gated DeltaNet)
- **Equations**: Causal key-novelty $\nu_{t,h} = 1 - \langle k_{t,h}, \operatorname{sg}(\bar{k}_{t-1,h})\rangle / (\|\operatorname{sg}(\bar{k}_{t-1,h})\|_2+\varepsilon)$ + cross-pass surprise $\sigma_t^{(p)}$ (+ test-time retrieval error $\epsilon_{t,h} = \|v_{t,h} - S_{t-1,h}^\top k_{t,h}\|_2 / \|v_{t,h}\|_2$ in `ZeroStateCache`):
  $$\tilde{b}_{t,h} = b_{\text{proj}}(x_t)_h + \tanh(\gamma_{\beta,h})\zeta_{t,h}, \qquad \tilde{a}_{t,h} = a_{\text{proj}}(x_t)_h - \tanh(\gamma_{\alpha,h})\operatorname{ReLU}(-\zeta_{t,h})$$
- **Zero-Shock**: $\gamma_{\beta,h} = \gamma_{\alpha,h} = 0 \implies 0.00\text{e+}00$. **Cost**: `1,440` scalars (`5.8 KB`), `60 KB` infer cache.
- **Pilot Gate**: $\ge +3\%$ synthetic multi-needle recall at `2k` with `<2.5%` time overhead. **Stage**: **Stage-2 (Leg 5) & Stage-3 (`8k→32k`)**.

### Invention 4: `SG-Muon-DiLoCo` (Procrustes-Exact Adaptive SSBR + Outer Polar-Cautious DiLoCo)
- **Equations**: Exact SVD-free singular-value dispersion $\mathcal{E}(W) = \|W - \bar{\sigma}_W P_W\|_F / (\|W\|_F+\varepsilon)$ where $\bar{\sigma}_W = \langle W, P_W\rangle_F / (\|P_W\|_F^2+\varepsilon)$ modulates $\eta_{\text{ssbr}}(W)$; outer DiLoCo applies $\operatorname{PolarExpress}_5$ + cautious mask $\mathbf{1}(\hat{U}^{(r)} \odot \bar{\Delta} > 0)$ per Muon matrix / expert slice.
- **Cost**: `0` params, `0 B` live VRAM. **Pilot Gate**: $\ge 15\%$ `core_mean_cond` reduction + merged `val_loss_p2/p3` beats Euclidean DiLoCo by $\ge 0.005$ nats. **Stage**: **Stage-2 (Leg 1 + TPU/Colab bursts)**.

### Invention 5: `LG-Rho` (Self-Referential Loop-Gain Information-Value Curriculum)
- **Equations**: Reference-free Bayes-factor token utility $I_t^{\text{loop}} = \operatorname{sg}(\mathcal{L}_{\text{CE}}^{(1)} - \mathcal{L}_{\text{CE}}^{(K)})$ weights output CE without a frozen 4B reference model (`-8.2 GiB` VRAM) and feeds per-bucket EMA $\bar{I}_b^{\text{loop}}$ back into `build_shards_stage2_v5_hq.py`.
- **Zero-Shock**: $\alpha(0) = 0 \implies w_t \equiv 1.0$. **Pilot Gate**: Beats Uniform CE and raw top-65% loss filtering by $\ge 0.010$ nats on clean math+code val. **Stage**: **Stage-2 (Legs 5–8) & Stage-3**.

### Invention 6: `LEH-AZR` (Conformal Lyapunov Free-Energy Halting + Verifier-Anchored Self-Play)
- **Equations**: Predictive free energy $\mathcal{F}_t^{(k)} = H(p_t^{(k)}) + \mathbf{1}_{k\ge 2}[\beta_{\text{kl}} D_{\text{KL}}(p_t^{(k)} \| p_t^{(k-1)}) + \beta_{\text{lat}} \|\Delta_t^{(k)}\|_2^2 / \|h_t^{(k-1)}\|_2^2]$ with conformal threshold $\tau_{\mathcal{F}}^{(k)}(\lambda)$ and divergence rollback $\mathcal{F}_t^{(k)} > (1+\delta_{\text{div}})\mathcal{F}_t^{(k-1)}$; paired with Robbins–Monro difficulty control $c_f^{(s+1)} = c_f^{(s)} + \eta_c(\hat{p}_f^{(s)} - 0.5)$ and verifier-gated $K=4 \to K=1/2$ anchored rev-KL distillation over Rank-1/16 LoRA (`~14.5 GiB` VRAM).
- **Pilot Gate**: `skipped_zero_var` drops `100% → <15%`, `pass@1 >= +8%`, `p1_exit_frac >= 0.35` at `<= 0.005` nats delta. **Stage**: **Stage-4 (`IM³` + RLVR)**.

### Invention 7: `ZSC-SpecTree & Foundry-Gate` (Exact-Rollback Prefix-Shared Speculation + Promotion Gate)
- **Mechanism**: Shares $\mathcal{P}_0 = \text{Prelude}(0..3) \circ \text{Core}_{p=0}(4..15)$ (`16/44 = 36.4%` of Pass-3 layers) across $(\gamma+1)$ parallel verification tokens with a `36.0 MB` exact GDN snap-delta ring buffer (`lossless_parity == True`, projected **`2.27×–3.6×`** over uncached P3), governed by the closed-loop promotion functional $\mathcal{U}(\text{arm})$.
- **Stage**: **Stage-4 Serving (`serve_zero_spec.py`)** & **Foundry-Gate active immediately**.

---

## 4. Master Stage-by-Stage Placement & Growth Map

1. **Stage-1 Finish (`ckpt_step_030518`, `2.0B` tok, `3.46B`)**: Resume from `ckpt_step_029000` → final `K=1..4` eval + `audit_stage2_readiness.py` + `gb10_stage2_speed_canary.py` (`1.55×–1.85×` BF16 speedup).
2. **Stage-2 (`4.09B–4.31B`, `2.0B → 10.0B` local + `5B–10B` TPU DiLoCo)**:
   - *Legs 1–4 (`k1_to_k2`, `v5_stable`)*: `PC-CBxHC`, `Adaptive-SSBR`, `Polar-DiLoCo` bursts.
   - *Legs 5–6 (`k=2`)*: `SCAL-Loop`, `DSP-GDN`, `LG-Rho`.
   - *Legs 7–8 (`v4_hq_anneal`)*: WSD cooldown + `LG-Rho`.
3. **Stage-3 (`7.56B → 12.33B` via `grow_aurelius_zero.py`, `8k → 32k` Long-Context)**:
   - Grow `L: 20→24→28`, `E: 28→44→64`, `avg_k: 1.15→2.0` (`0.0` zero-shock) + `v5_longctx_8k_32k` + `DSP-GDN` test-time plasticity.
4. **Stage-4 (`15.72B` R3B or `12.33B` R3A, Post-Training & Serving)**:
   - `IM³` SFT → OPD → `LEH-AZR` (`CISPO-DrGRPO` + Robbins–Monro + `K=4→1/2` self-distill) → `ZSC-SpecTree` serving (`serve_zero_spec.py`).
5. **Aurelius-v2 Foundry (Repeatable 5-Pattern Factory)**:
   - 3-tier proxy ladder (`150M→600M→2B`) + `Foundry-Gate` → V5 high-SNR data line → `FLA` + `BIO` deterministic kernels → `LEH-AZR` verifier gyms + DGM evolutionary harness → 5-rung continuous eval & CLT attribution telemetry.
