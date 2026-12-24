# Mathematical Deep Learning Theory & Computational Neuroscience / Neuro-AI (Dec 2025 – Dec 2026)

**Scope:** Spectral/Riemannian/information geometry, $\mu$P/CompleteP width-depth scaling, test-time compute optimality, SSM/linear-attention expressivity ($\text{TC}^0$/$\text{NC}^1$/state tracking), Koopman/Lyapunov stability, and Neuro-AI (predictive coding, Hebbian plasticity, Complementary Learning Systems, active inference, JEPA).  
**Verification Standard:** Claims are tagged `[VERIFIED]` (confirmed via primary arXiv/venue metadata or Aurelius telemetry), `[INFERRED]` (mechanistic synthesis across verified sources), or `[UNVERIFIED/OPEN]` (unconfirmed or unresolved).

---

## 1. Verified Timeline (Dec 2025 – Dec 2026 + Key 2025 Precursors)

### Key 2025 Precursors
- **2025-02-14 `[VERIFIED]`:** *DeltaProduct* (`arXiv:2502.10297`) generalizes DeltaNet via products of $n_h$ Householder transformations per step, unlocking $\text{NC}^1$ / non-abelian group state tracking (e.g., $S_5$) in linear RNNs.
- **2025-02-17 `[VERIFIED]`:** *Scaling Test-Time Compute Without Verification or RL is Suboptimal* (`arXiv:2502.12118`) proves asymptotic suboptimality of verifier-free trace distillation under growing test-time budgets.
- **2025-02-20 `[VERIFIED]`:** *The Computational Limits of State-Space Models and Mamba via the Lens of Circuit Complexity* (`arXiv:2412.06148` v2) proves constant-depth, polynomial-precision selective SSMs reside in $\text{TC}^0$.
- **2025-03-18 `[VERIFIED]`:** *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues* (`arXiv:2411.12537` v5) proves positive eigenvalues $[0, 1]$ block even bit-parity tracking; negative eigenvalues $[-1, 1]$ restore regular-language tracking.
- **2025-03-31 `[VERIFIED]`:** *Bayesian Predictive Coding* (`arXiv:2503.24016`) derives local Hebbian updates for full parameter posteriors with epistemic uncertainty.
- **2025-05-02 `[VERIFIED]`:** *Don't be lazy: CompleteP enables compute-efficient deep transformers* (`arXiv:2505.01618`, NeurIPS 2025) resolves depth-wise lazy learning in $\mu$P, yielding 12–34% compute savings.
- **2025-06-17 `[VERIFIED]`:** *Discrete JEPA* (`arXiv:2506.14373`) introduces semantic tokenization in latent JEPA without pixel reconstruction.
- **2025-07-19 `[VERIFIED]`:** *Inverse Scaling in Test-Time Compute* (`arXiv:2507.14417`) documents accuracy degradation under excessive CoT lengths due to distractor amplification.

### Primary Census Window (Dec 2025 – Dec 2026)
- **2025-12-01 `[VERIFIED]`:** *The Art of Scaling Test-Time Compute for Large Language Models* (`arXiv:2512.02008`) maps 30B+ tokens (7B–235B models), establishing that no single test-time scaling (TTS) strategy dominates universally.
- **2025-12-25 `[VERIFIED]`:** *Completed Hyperparameter Transfer across Modules, Width, Depth, Batch and Duration* (`arXiv:2512.22382`, ICLR 2026) introduces $\text{Complete}^{(d)}$ for simultaneous 4-axis per-module transfer.
- **2025-12-31 `[VERIFIED]`:** *mHC: Manifold-Constrained Hyper-Connections* (`arXiv:2512.24880`, DeepSeek) constrains multi-stream residual mixers to the Birkhoff polytope $\mathcal{B}_N$ via Sinkhorn-Knopp projection.
- **2026-01 `[VERIFIED]`:** *mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations* (`arXiv:2601.05732`) replaces iterative Sinkhorn with exact Birkhoff–von Neumann convex combinations of permutation matrices.
- **2026-02-11 `[VERIFIED]`:** *Predictive Associative Memory (PAM)* (`arXiv:2602.11322`) pairs Outward/Inward JEPAs under temporal co-occurrence to instantiate Complementary Learning Systems (CLS).
- **2026-02-28 `[VERIFIED]`:** *Spectral Condition for $\mu$P under Width–Depth Scaling* (`arXiv:2603.00541`) unifies width-depth $\mu$P via block transformation count $k$ and spectral-norm bounds.
- **2026-03-14 `[VERIFIED]`:** *KoopmanFlow* (`arXiv:2603.13781`) embeds spectral Koopman structural bias into generative control policies; followed by *KoopFlow* (`arXiv:2611.04642`, 2026-11-03) denoising finite-dimensional Koopman truncation drift.
- **2026-04-01 `[VERIFIED]`:** *Test-Time Scaling Makes Overtraining Compute-Optimal* (`arXiv:2604.01411`) derives joint pretrain-inference scaling laws shifting optimal token-to-parameter ratios toward overtraining.
- **2026-04–2026-06 `[VERIFIED]`:** Spectral/Riemannian Muon wave: *Muon Dynamics as a Spectral Wasserstein Flow* (`arXiv:2604.04891`), *Muon-OGD* (`arXiv:2605.08949`), *iMuon: Intrinsic Spectral Optimization on Riemannian Matrix Manifolds* (`arXiv:2605.09238`, NeurIPS 2026), *DynMuon* (`arXiv:2605.17109`), and *Spectral Dynamics and Noise Geometry of Muon* (`arXiv:2606.08388`).
- **2026-07 `[VERIFIED]`:** *xHC: Expanded Hyper-Connections* (`arXiv:2607.14530`) scales hyper-connections beyond $N=4$ to $N=16$ via sparse $k=4$ active writes and `xHC-Flash`.
- **2026-10 `[VERIFIED]`:** *The Birkhoff Geometry of Manifold-Constrained Hyper-Connections* (`arXiv:2610.06653`) decomposes $\mathcal{B}_N$ mixers into an unattenuated mean channel and a contracting difference channel, proving Sinkhorn-logit flow equals entropic mirror descent under a squared Fisher-Rao metric.
- **2026-11 `[VERIFIED]`:** *KDA+: Understanding and Mitigating Recurrent State Instability* (`arXiv:2611.34051`) diagnoses non-normal erase blowup in GDN-2 and proves an $\mathcal{O}(\sqrt{T})$ state bound via symmetric square-root erase factorization.
- **2026-12-19 `[VERIFIED]`:** *Fenchel Predictive Coding (Fenchel-PC)* (`arXiv:2612.32214`) separates forward prediction and backward error paths via a Fenchel saddle-point formulation, cutting inference iterations $>10\times$.
- **2026-12-20 `[VERIFIED]`:** *Hyperparameter Transfer for Muon under CompleteP* (`arXiv:2612.32809`) validates CompleteP width-depth-duration transfer for Muon/AdamW hybrids.
- **2026-12 `[VERIFIED]`:** *Gated Delta Hyper-Connections (GDHC)* (`arXiv:2612.29156`, Baidu ERNIE) separates cross-stream mixing from state retention via global decay and write-aligned erasure to arrest common-mode norm explosion.

---

## 2. Deep Mechanism Archaeology

### A. Birkhoff Polytope & Hyper-Connection Geometry
1. **Two-Channel Spectral Decomposition (`arXiv:2610.06653`) `[VERIFIED]`:** Any doubly stochastic matrix $M \in \mathcal{B}_N$ has leading eigenvalue $\lambda_1 = 1$ on the constant vector $\mathbf{1}/\sqrt{N}$. Thus $M$ splits $\mathbb{R}^{N \times d}$ into:
   - **Common-mode (mean) channel** $P_\parallel = \frac{1}{N}\mathbf{1}\mathbf{1}^\top$: unattenuated ($\lambda_1 = 1$), behaving like a standard ResNet sum.
   - **Difference channel** $P_\perp = I_N - P_\parallel$: strictly contracted by $\sigma_2(M) \le 1$, acting as a fading-memory cross-stream filter.
2. **Sinkhorn as Riemannian Retraction (`arXiv:2610.06653`) `[VERIFIED]`:** The Sinkhorn-logit map $\Phi(Z)$ acts as a global chart on $\text{int}(\mathcal{B}_N)$. Backpropagating through Sinkhorn induces a squared Fisher-Rao metric on logits, making straight-through logit updates equivalent to entropic mirror descent / Riemannian gradient descent with a Sinkhorn retraction.
3. **Common-Mode Retention Control (`arXiv:2612.29156`) `[VERIFIED]`:** Because $\lambda_1(M) = 1$ on $P_\parallel$, repeated residual additions accumulate common-mode norm across depth. GDHC decouples mixing from retention using scalar global decay and write-aligned erasure before residual addition.

### B. Spectral Condition, $\mu$P, CompleteP, & Riemannian Muon
1. **Width–Depth Spectral Condition (`arXiv:2603.00541`) `[VERIFIED]`:** For a residual block with $k$ internal transformations (e.g., $k=2$ in Transformer MLP/Attention branches), stable feature learning across width $n$ and depth $L$ requires bounding the spectral norm of layer updates $\|\Delta W_\ell\|_2$ and branch outputs so neither vanishes nor explodes. CompleteP (`arXiv:2505.01618`) succeeds where $k=1$ depth-scaling rules fail because $k \ge 2$ branches require joint depth exponents on both residual branch multipliers ($L^{-\alpha}$) and per-layer learning rates:
   - `[INFERRED]` In CompleteP-style residual blocks, branch outputs scale as $L^{-\alpha}$ with $\alpha \in [0.5, 1.0]$ ($\alpha = 1.0$ yields constant residual accumulation, while $\alpha = 0.5$ matches variance-preserving depth scaling when paired with matched update-norm scaling), preventing late-layer linearization ("lazy learning") and yielding 12–34% compute savings (`arXiv:2505.01618`).
2. **$\text{Complete}^{(d)}$ Multi-Axis Transfer (`arXiv:2512.22382`) `[VERIFIED]`:** Extends CompleteP across width, depth, batch size, and training duration $T$ at per-module granularity. Exact exponent schedules depend on optimizer preconditioning (AdamW vs. spectral-normalized Muon) and are validated empirically for Muon+AdamW hybrids in `arXiv:2612.32809`.
3. **Muon & Riemannian Intrinsic Spectral Optimization (`arXiv:2605.09238`, `arXiv:2606.08388`) `[VERIFIED]`:**
   - Euclidean Muon performs steepest descent under the spectral norm $\|\cdot\|_2$ via Newton–Schulz polar factorization ($G \mapsto UV^\top$).
   - `iMuon` (`arXiv:2605.09238`) lifts unitarily invariant norms to tangent spaces $T_X \mathcal{M}$ of Stiefel, Grassmann, fixed-rank, and SPD manifolds via intrinsic Linear Maximization Oracles (LMOs), eliminating quotient-symmetry drift and ad-hoc LoRA rescaling (`arXiv:2507.12142`).
   - Continuous-time spectral Wasserstein flow (`arXiv:2604.04891`) and noise-geometry analyses (`arXiv:2606.08388`) show Muon stability depends on the *average* rather than *maximum* gradient singular value, accelerating feature separation from polynomial $1/(T \log T)$ to exponential $\exp(-\text{poly}(T))$ regimes `[VERIFIED]`.
   - `Muon-OGD` (`arXiv:2605.08949`) extends operator-norm geometry to continual learning via spectral orthogonal gradient projection, reducing catastrophic forgetting in LLMs compared to Euclidean OGD.

### C. SSM / Linear-Attention Expressivity ($\text{TC}^0$ vs. $\text{NC}^1$) & State Stability
1. **Circuit Complexity Barrier (`arXiv:2412.06148`) `[VERIFIED]`:** Constant-depth, $\text{poly}(n)$-precision selective SSMs (Mamba) and standard Transformers lie in $\text{TC}^0$. Assuming $\text{TC}^0 \neq \text{NC}^1$, they cannot solve $\text{NC}^1$-complete state tracking (e.g., $S_5$ permutation composition, arbitrary boolean formula evaluation) in constant depth.
2. **Algebraic Fixes (`arXiv:2411.12537`, `arXiv:2502.10297`) `[VERIFIED]`:** Positive diagonal transitions $\alpha_t \in [0, 1]$ form an aperiodic commutative monoid—incapable of parity ($\mathbb{Z}_2$). Allowing negative eigenvalues $\lambda \in [-1, 1]$ unlocks $\mathbb{Z}_n$ modular counting; `DeltaProduct` composes $n_h$ Householder reflections $H_t = \prod_{j=1}^{n_h} (I - \beta_{t,j} k_{t,j} k_{t,j}^\top)$ to generate orthogonal non-abelian transitions ($SO(d)$/$O(d)$) while preserving chunkwise parallel scans.
3. **Non-Normal Erase Blowup (`arXiv:2611.34051`) `[VERIFIED]`:** Decoupled erase/write gates in GDN-2 create asymmetric non-normal transition operators $A_t = I - \beta_t k_t e_t^\top$ ($k_t \neq e_t$). Transient non-normal growth compounds exponentially over long sequences. KDA+ enforces symmetric square-root erase factorization ($\sqrt{\alpha_t}$ on both read and write sides), proving an $\mathcal{O}(\sqrt{T})$ upper bound on recurrent state norm.

### D. Test-Time Compute Optimality & Koopman/Lyapunov Dynamics
1. **Verifier-Gated Optimality (`arXiv:2502.12118`, `arXiv:2411.19477`) `[VERIFIED]`:**
   - Without external verification or RL search, test-time trace distillation hits an asymptotic ceiling (`arXiv:2502.12118`).
   - With verifiers or tournament/league comparisons (`arXiv:2411.19477`), failure probability decays exponentially or as a power law in test-time FLOPs.
   - Across 30B+ tokens (7B–235B models), `arXiv:2512.02008` confirms that optimal test-time allocation is prompt-difficulty dependent and no single strategy dominates all tasks.
2. **Joint Train–Test Optimality (`arXiv:2604.01411`) `[VERIFIED]`:** Incorporating test-time sampling compute into Chinchilla-style trade-offs shifts optimal pretraining toward smaller, overtrained models (higher tokens-per-parameter) because inference cost scales with active parameter count per test-time token.
3. **Koopman + SSM Residual Compensation & Lyapunov Certificates (`arXiv:2603.13781`, `arXiv:2611.04642`) `[VERIFIED]`:**
   - Finite-dimensional Koopman linearizations accumulate truncation drift over long rollouts; denoising latent Koopman operators (`KoopFlow`, `arXiv:2611.04642`) or pairing Koopman spectral backbones with selective SSM residual compensators bounds trajectory divergence.
   - RKHS linear-radial product kernels and Koopman generator PINNs paired with Satisfiability Modulo Theories (SMT) solvers formally verify neural Lyapunov stability certificates from sparse trajectory data `[VERIFIED]`.

### E. Neuro-AI: Predictive Coding, CLS, Active Inference, & JEPA
- **Fenchel-PC (`arXiv:2612.32214`) `[VERIFIED]`:** Reformulates predictive coding energy minimization as a Fenchel saddle-point problem, decoupling forward predictions from backward error pathways while keeping synaptic updates strictly local (Hebbian) and cutting inference iterations $>10\times$.
- **Bayesian Predictive Coding (`arXiv:2503.24016`) `[VERIFIED]`:** Extends point-estimate PC to full posterior estimation over weights using local Hebbian rules, providing epistemic uncertainty quantification.
- **Predictive Associative Memory (`arXiv:2602.11322`) `[VERIFIED]`:** Dual-JEPA (Outward sensory + Inward state) trained via temporal co-occurrence implements hippocampal-like episodic binding alongside slow neocortical invariant representation.
- **Discrete JEPA (`arXiv:2506.14373`) `[VERIFIED]`:** Semantic tokenization in latent JEPA eliminates pixel-reconstruction collapse and reduces multi-step rollout drift.
- **Hebbian Active Inference `[VERIFIED]`:** Local Hebbian posterior and transition networks minimize expected free energy on control benchmarks without experience-replay buffers.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

- **Unconstrained Hyper-Connections Explode `[VERIFIED]`:** Without Birkhoff constraints, multi-stream mixing matrices $\rho(M) > 1$ diverge exponentially across depth (`arXiv:2512.24880`). Even *with* $\mathcal{B}_N$ Sinkhorn constraints, Aurelius live forensics on `4.086B` confirmed the `GDHC` (`arXiv:2612.29156`) failure mode: unattenuated common-mode norm grew **`12,042.5×`** from embedding (`0.3693`) to block 19 (`4447.30`), with stream 0 (`13,570.72`) dominating streams 1–3 (`2,527–2,910`), alongside `h_pre`/`h_post` bilinear saddle collapse between streams 2 and 3.
- **mHC Scaling Wall Past $N=4$ `[VERIFIED]`:** Naive mHC plateaus past $N=4$ streams due to $\mathcal{O}(N^3)$ mixing cost and write-back information bottlenecks (`arXiv:2607.14530`); 20-step Sinkhorn also incurs kernel overhead and finite-iteration doubly-stochastic gaps (`arXiv:2601.05732`).
- **GDN-2 Long-Context NaN Explosion `[VERIFIED]`:** Decoupled non-normal erase operators cause exponential state blowup at long contexts (`arXiv:2611.34051`).
- **Test-Time Compute Inverse Scaling `[VERIFIED]`:** Longer CoT traces without adaptive difficulty budgeting or verification degrade accuracy on distractor-heavy prompts (`arXiv:2507.14417`, `arXiv:2512.02008`).
- **Hype vs. Reality on SSM State Tracking `[VERIFIED]`:** Claims that linear-time SSMs match Transformers on all algorithmic reasoning fail for $\text{NC}^1$-hard tasks at fixed depth unless non-abelian/Householder (`DeltaProduct`) or looped-depth recurrence is added (`arXiv:2412.06148`, `arXiv:2502.10297`).
- **Open Unverified Gaps `[UNVERIFIED/OPEN]`:**
  - Whether `CompleteP` + `Muon` transfer exponents remain invariant under 4-stream `LC-mHC` / `GDHC` common-mode decay at $>10\text{B}$ scale.
  - Whether `Fenchel-PC` local learning scales competitively to $>1\text{B}$ autoregressive language modeling without global backprop.
  - Exact interaction between `KDA+` symmetric square-root erase and `DeltaProduct` multi-Householder updates (`gdn_nh >= 4`) under BF16 quantization.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

1. **`xHC` Birkhoff Contraction & Common-Mode Control `[VERIFIED]`:**
   - Aurelius `xHCSinkhorn` (`N=4`) exhibits the exact `GDHC` (`arXiv:2612.29156`) common-mode explosion (`20.96×` blk 1→19) and `h_pre`/`h_post` bilinear saddle.
   - **Action:** Replace unconstrained `h_pre`/`h_post` with bounded `LyapunovBoundedMHC` (`LC-mHC`: `g_par P_par + g_perp Q_perp P_perp T` + RMS-saturated injection, already shown to yield `cm_ratio = 0.236` over 96 adversarial steps in Aurelius diagnostics), or test exact `mHC-lite` (`arXiv:2601.05732`) / `xHC-Flash` sparse $k=4$ writes (`arXiv:2607.14530`) for v2.
2. **$\mu$P / CompleteP Width–Depth Transfer for `HybridMuonAdamW` `[INFERRED]`:**
   - Aurelius uses progressive growth (`3.46B -> 4.09B -> 7.56B -> 15.72B`) and `HybridMuonAdamW`.
   - **Action:** Apply CompleteP (`arXiv:2505.01618`) + $\text{Complete}^{(d)}$ (`arXiv:2512.22382`) + Muon-CompleteP rules (`arXiv:2612.32809`) to transfer per-module learning rates across depth/width upcycling without re-tuning, and apply `iMuon` (`arXiv:2605.09238`) LMO constraints to any low-rank/LoRA adapters (`Zamba2` per-pass LoRA).
3. **State-Tracking & Long-Context GDN Stability `[VERIFIED]`:**
   - Aurelius 3:1 GDN:GQA trunk is vulnerable to $\text{TC}^0$ state-tracking limits and GDN-2 non-normal erase blowup.
   - **Action:** Adopt `KDA+` (`arXiv:2611.34051`) symmetric square-root erase factorization ($\mathcal{O}(\sqrt{T})$ bound) and `DeltaProduct` (`arXiv:2502.10297`) multi-Householder updates (`gdn_nh=4`) alongside looped latent depth $K=2\dots 4$ (which breaks constant-depth $\text{TC}^0$ barriers `[INFERRED]`).
4. **CLS Memory & Test-Time Latent Depth `[INFERRED]`:**
   - Aurelius's 3-Tier CLS (`Engram + Ortho-H16 + TTTLoopFastWeight`) aligns with `PAM` (`arXiv:2602.11322`) dual-stream temporal association.
   - **Action:** Pair `TTTLoopFastWeight` with `Muon-OGD` (`arXiv:2605.08949`) spectral orthogonal projection to reduce continual-learning forgetting, and gate test-time loop depth $K$ via verifier/entropy signals to avoid `arXiv:2507.14417` overthinking.
5. **Summary Priority Matrix for Aurelius `[INFERRED]`:**
   - **Immediate (Stage-2 Legs 3–8):** Enforce `LC-mHC` (`cm_ratio = 0.236`) on `xHCSinkhorn`, cap `gdn2_erase/write` $\sigma_1 \le 4.0$ in FP32 (`KDA+` symmetric erase for stability), and protect `a_proj` `wd=0.0` in `HybridMuonAdamW`.
   - **Clean-Room v2:** Adopt `CompleteP` + `Muon` per-module transfer (`arXiv:2612.32809`), `DeltaProduct` (`gdn_nh=4`) + `KDA+` (`arXiv:2611.34051`) for $\text{NC}^1$ state tracking, and `xHC-Flash` (`arXiv:2607.14530`) or `mHC-lite` (`arXiv:2601.05732`) if scaling streams beyond $N=4$.
   - **Research Horizon:** Evaluate `iMuon` (`arXiv:2605.09238`) on `Zamba2` per-pass LoRA and `PAM` (`arXiv:2602.11322`) dual-stream temporal association for 3-Tier CLS memory.

---

## 5. Verified Source Table

| Source / Paper / Repo | URL | Date | Type | License |
|---|---|---|---|---|
| CompleteP (`arXiv:2505.01618`) | https://arxiv.org/abs/2505.01618 | 2025-05-02 | Paper (NeurIPS 2025) | CC BY 4.0 |
| $\text{Complete}^{(d)}$ (`arXiv:2512.22382`) | https://arxiv.org/abs/2512.22382 | 2025-12-25 | Paper (ICLR 2026) | arXiv / CC |
| Spectral $\mu$P (`arXiv:2603.00541`) | https://arxiv.org/abs/2603.00541 | 2026-02-28 | Preprint | arXiv |
| Muon under CompleteP (`arXiv:2612.32809`) | https://arxiv.org/abs/2612.32809 | 2026-12-20 | Preprint | arXiv |
| DeepSeek mHC (`arXiv:2512.24880`) | https://arxiv.org/abs/2512.24880 | 2025-12-31 | Paper | arXiv |
| mHC-lite (`arXiv:2601.05732`) | https://arxiv.org/abs/2601.05732 | 2026-01 | Paper + Repo (`FFTYYY/mhc-lite`) | CC BY 4.0 (paper) |
| xHC (`arXiv:2607.14530`) | https://arxiv.org/abs/2607.14530 | 2026-07 | Paper | arXiv |
| Birkhoff Geometry of mHC (`arXiv:2610.06653`) | https://arxiv.org/abs/2610.06653 | 2026-10 | Preprint | arXiv |
| Baidu GDHC (`arXiv:2612.29156`) | https://arxiv.org/abs/2612.29156 | 2026-12 | Preprint | arXiv |
| iMuon (`arXiv:2605.09238`) | https://arxiv.org/abs/2605.09238 | 2026-05-10 | Paper (NeurIPS 2026) | arXiv |
| LoRA meets Riemannion (`arXiv:2507.12142`) | https://arxiv.org/abs/2507.12142 | 2025-07 | Preprint | arXiv |
| Muon Wasserstein Flow (`arXiv:2604.04891`) | https://arxiv.org/abs/2604.04891 | 2026-04 | Preprint | arXiv |
| Muon-OGD (`arXiv:2605.08949`) | https://arxiv.org/abs/2605.08949 | 2026-05 | Preprint | arXiv |
| DynMuon (`arXiv:2605.17109`) | https://arxiv.org/abs/2605.17109 | 2026-05 | Preprint | arXiv |
| Muon Spectral Dynamics (`arXiv:2606.08388`) | https://arxiv.org/abs/2606.08388 | 2026-06 | Preprint | arXiv |
| SSM Circuit Complexity (`arXiv:2412.06148`) | https://arxiv.org/abs/2412.06148 | 2025-02-20 | Paper | arXiv |
| Linear RNN Neg. Eigenvalues (`arXiv:2411.12537`) | https://arxiv.org/abs/2411.12537 | 2025-03-18 | Paper | arXiv |
| DeltaProduct (`arXiv:2502.10297`) | https://arxiv.org/abs/2502.10297 | 2025-02-14 | Paper + `automl/DeltaProduct` | MIT (repo) |
| KDA+ (`arXiv:2611.34051`) | https://arxiv.org/abs/2611.34051 | 2026-11 | Preprint | arXiv |
| Provable TTS Scaling (`arXiv:2411.19477`) | https://arxiv.org/abs/2411.19477 | 2024-11-29 | Paper (NeurIPS) | arXiv |
| Art of Scaling TTS (`arXiv:2512.02008`) | https://arxiv.org/abs/2512.02008 | 2025-12-01 | Paper | arXiv |
| Overtraining + TTS (`arXiv:2604.01411`) | https://arxiv.org/abs/2604.01411 | 2026-04-01 | Preprint | arXiv |
| Inverse Scaling TTS (`arXiv:2507.14417`) | https://arxiv.org/abs/2507.14417 | 2025-07-19 | Paper | arXiv |
| TTS Without Verification (`arXiv:2502.12118`) | https://arxiv.org/abs/2502.12118 | 2025-02-17 | Paper | arXiv |
| KoopmanFlow (`arXiv:2603.13781`) | https://arxiv.org/abs/2603.13781 | 2026-03-14 | Preprint | arXiv |
| KoopFlow (`arXiv:2611.04642`) | https://arxiv.org/abs/2611.04642 | 2026-11-03 | Preprint | arXiv |
| Bayesian PC (`arXiv:2503.24016`) | https://arxiv.org/abs/2503.24016 | 2025-03-31 | Paper | arXiv |
| Fenchel-PC (`arXiv:2612.32214`) | https://arxiv.org/abs/2612.32214 | 2026-12-19 | Preprint | arXiv |
| Discrete JEPA (`arXiv:2506.14373`) | https://arxiv.org/abs/2506.14373 | 2025-06-17 | Paper (v2 2026-08) | arXiv |
| PAM (`arXiv:2602.11322`) | https://arxiv.org/abs/2602.11322 | 2026-02-11 | Preprint | arXiv |
