# Research Census: Looped Transformers, Latent-Space Reasoning, and Adaptive Computation (Dec 2025 – Dec 24, 2026)

**Scope:** Exhaustive census of looped/recurrent-depth transformers, continuous latent-space reasoning, and adaptive computation from December 2025 through December 24, 2026, anchored by key 2021–2025 precursors.
**Epistemic Tags:** `[VERIFIED]` = directly observed in arXiv API metadata, search-verified papers, or local Aurelius source files; `[INFERRED]` = engineering synthesis across verified sources; `[UNVERIFIED/OPEN]` = unverified detail or open empirical question.

---

## 1. Verified Timeline (Dec 2025 – Dec 24, 2026 + Key Precursors)

### Key Precursors (2021 – Nov 2025)
- **2021-11-09 (`arXiv:2111.05177`)** `[VERIFIED]` — *On Training Implicit Models* (Geng et al.): Introduces **Phantom Gradients** (damped unrolling + truncated Neumann series) to replace exact Implicit Function Theorem (IFT) Jacobian inversion in Deep Equilibrium Models (DEQs), achieving ~1.7x backward speedup.
- **2024-04-02 (`arXiv:2404.02258`)** `[VERIFIED]` — *Mixture-of-Depths (MoD)* (Raposo et al., Google DeepMind/McGill/Mila): Static-graph top-$k$ token routing per layer; bypasses unselected tokens via residual connections, yielding 50–66% inference speedup at fixed $k$ (though GPU wall-clock gains depend on batch size).
- **2024-12-09 (`arXiv:2412.06769`)** `[VERIFIED]` — *Coconut* (Hao et al., Meta FAIR/UCSD; COLM 2025): Feeds last hidden state back as continuous input embedding, enabling implicit breadth-first-style exploration without discrete CoT tokens.
- **2025-02-07 (`arXiv:2502.05171`)** `[VERIFIED]` — *Huginn-3.5B* (Geiping et al., UMD/LLNL): Prelude–Recurrent–Coda depth-recurrent transformer trained on 800B tokens; scales test-time recurrence (`num_steps` up to 16–128) with zero-shot KL early exit and KV-cache sharing.
- **2025-02-17 (`arXiv:2502.12134`)** `[VERIFIED]` — *SoftCoT* (Xu et al., NTU; ACL 2025): Frozen assistant generates instance-specific soft thought tokens mapped via a trainable projection into a frozen target LLM, avoiding catastrophic forgetting.
- **2025-02-28 (`arXiv:2502.21074`)** `[VERIFIED]` — *CODI* (Shen et al., KCL/Turing; EMNLP 2025): Self-distillation between explicit-CoT teacher and implicit-CoT student sharing one backbone, compressing reasoning into continuous vectors.
- **2025-07-02 (`arXiv:2507.02199`)** `[VERIFIED]` — *Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer* (Lu et al.): Probes Huginn-3.5B with Logit/Coda Lens; finds limited/mixed evidence of clean interpretable latent CoT and diminishing returns vs. explicit CoT.
- **2025-07-14 (`arXiv:2507.10524`)** `[VERIFIED]` — *Mixture-of-Recursions (MoR)* (Bae et al., KAIST/Google/Mila): Unifies shared recursive stacks with dynamic token-level depth routing and selective KV caching across 135M–1.7B models.
- **2025-10-29 (`arXiv:2510.25741`, v6 2026-10-11)** `[VERIFIED]` — *Ouro (LoopLM)* (ByteDance Seed/UCSC/Princeton/Mila): Pre-trains 1.4B and 2.6B Looped LMs on 7.7T tokens with entropy-regulated depth allocation ($R=4$ default loops); Ouro-2.6B matches up to 12B dense SOTA (MATH-500 ~90.85%, MMLU-Pro ~55.73%, BBH ~80.46%).

### December 2025 – December 24, 2026
- **2026-02-09 (`arXiv:2602.08332`)** `[VERIFIED]` — *Latent Reasoning with Supervised Thinking States* (Amos et al.): Generates compressed thinking states recurrently while processing inputs.
- **2026-03-16 (`arXiv:2603.15619`)** `[VERIFIED]` — *Mixture-of-Depths Attention (MoDA)*: Allows attention heads to jointly attend to current sequence KV and depth KV from preceding layers via fused kernels.
- **2026 (ICLR 2026 Poster)** `[VERIFIED]` — *MoDr: Mixture-of-Depth-Recurrent Transformers* (Zhang et al.): Replaces Huginn's single linear recurrence with LoRA-based multi-branch hard-gated routing and aux-loss-free load balancing (+7.2% math, +21.21% commonsense over base Huginn).
- **2026-04-06 (`arXiv:2604.04902`)** `[VERIFIED]` — *Are Latent Reasoning Models Easily Interpretable?* (Dilgren & Wiegreffe): Evaluates whether latent reasoning steps are genuinely utilized and proposes natural-language extraction from latent tokens.
- **2026-04-16 (`arXiv:2604.14853`)** `[VERIFIED]` — *Adaptive Test-Time Compute Allocation via Constrained Policy Optimization* (Zhai et al.): Formulates test-time compute budgeting via Lagrangian relaxation and Solve-then-Learn.
- **2026-04-16 (`arXiv:2604.15259`, NeurIPS 2026)** `[VERIFIED]` — *Stability and Generalization in Looped Transformers* (Labovich): Analyzes fixed-point stability, local attractivity, and input-dependence governing test-time depth extrapolation.
- **2026-05-08 (`arXiv:2605.07721`, v3 2026-09-28)** `[VERIFIED]` — *MELT: Memory-Efficient Looped Transformer* (Vendrell et al., Qualcomm AI Research): Decouples reasoning depth from KV-cache memory via a single gated KV cache per layer shared across all loops.
- **2026-05-20 (`arXiv:2605.20670`)** `[VERIFIED]` — *LT2: Linear-Time Looped Transformers* (Deng et al.): Pairs looped token processing with subquadratic/linear-time attention for memory refinement.
- **2026-05-22 (`arXiv:2605.23872`)** `[VERIFIED]` — *Training-Free Looped Transformers* (Chen et al.): Loops mid-stack layers of frozen pretrained checkpoints using ODE-inspired forward Euler damping.
- **2026-06-01 (`arXiv:2606.02871`)** `[VERIFIED]` — *Adaptive Latent Agentic Reasoning (ALAR)* (Jung et al.): Dual-mode agentic router using compact latent reasoning for routine turns and explicit CoT for hard decisions.
- **2026-06-04 (`arXiv:2606.06447`)** `[VERIFIED]` — *Latent Reasoning with Normalizing Flows (NF-CoT)* (Tu et al.): Models continuous thoughts with normalizing flows, preserving KV-cache compatibility and exact likelihoods.
- **2026-09 (`OpenReview / arXiv 2026`)** `[VERIFIED]` — *Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness* (Li, Meta): Identifies non-residual loop-entry INT4 error compounding (*feedback exposure*) and step-0 GPTQ Hessian failure (*calibration blindness*) on Huginn-3.5B.
- **2026-09-24 (`arXiv:2609.29812`)** `[VERIFIED]` — *FlashLoop: Fast and Memory-Efficient Looped Transformers via Lazy Updates* (Yang & Liu, MPI-IS/ELLIS): Training-free token-sparse updates, sparse attention, and KV-residual quantization achieving up to 1.64x speedup and 6x KV-cache reduction.
- **2026-09-29 (`arXiv:2609.36653`)** `[VERIFIED]` — *Scheduling Recursive Reasoning in Looped Transformers* (Wang et al.): Introduces *TAPS* (Trajectory Adaptive Progress-Fluctuation Scheduler) to adapt recursive update step sizes online.
- **2026-09-29 (`arXiv:2609.37379`)** `[VERIFIED]` — *Looped Transformers as Optimizers* (Huang et al.): Frames loop transitions as fast-weight gradient-based optimizer updates (*OperLoop*).
- **2026-10-05 (`arXiv:2610.06833`)** & **2026-10-16 (`arXiv:2610.23036`)** `[VERIFIED]` — *Towards Looped Models Done Right, Part I & II* (Huang et al., IFM/USC/CMU): Part I isolates prelude–core–coda topology, input injection, and MoE transfer; Part II exploits fixed-point convergence for terminal KV-cache sharing, orthogonal input injection, entropy-regularized depth priors, truncated BPTT, and RL rollout reuse.
- **2026-10-30 (`arXiv:2610.42149`, NeurIPS 2026)** `[VERIFIED]` — *LARC: Latent Reasoning in Continuous Space for Unified Multimodal Models*.
- **2026-11-07 (`arXiv:2611.10822`)** `[VERIFIED]` — *Learning When to Think (AIC)* (Salla & Stepputtis): Learns dynamic stopping schedules for iterative RL policies.
- **2026-11-26 (`arXiv:2611.35712`)** `[VERIFIED]` — *Looped Transformers: Architecture, Training, and Inference* (Le et al.): Unified survey/analysis of looped transformer design, training, and inference.
- **2026-12-16 (`arXiv:2612.26220`)** `[VERIFIED]` — *Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity* (Zheng, Liu, Lee): Shows VQ codebooks collapse to 1 vector/position on CODI and Coconut without hurting accuracy; introduces **Q-Latent** deterministic prefix injection (0.67x latency on Llama-3.2-1B).

---

## 2. Deep Mechanism Archaeology

### 2.1 Recurrence Equations & Input Injection
Standard sandwich looped transformers (Huginn, Aurelius, *Looped Models Done Right Part I*) decompose depth into Prelude $P$, shared Core $F_\theta$, and Coda $C$:
$$h^{(0)} = P(x), \qquad h^{(k)} = \mathcal{U}\big(h^{(k-1)},\, F_\theta(h^{(k-1)}, h^{(0)}, \text{KV}^{(k)}),\; \alpha_k\big) \quad (k = 1 \dots K), \qquad y = C(h^{(K)})$$
`[VERIFIED]` Key 2026 refinements to the update $\mathcal{U}$:
- **Damping / ODE Euler & TAPS (`arXiv:2605.23872`, `2609.36653`)** `[VERIFIED]`: Replacing unit step $h^{(k)} = F_\theta(h^{(k-1)})$ with damped/scheduled step $h^{(k)} = (1 - \alpha_k) h^{(k-1)} + \alpha_k F_\theta(h^{(k-1)})$ prevents state explosion when extrapolating $K$ beyond training depth. TAPS adapts $\alpha_k$ online from trajectory progress vs. oscillation.
- **Orthogonal Input Injection (`arXiv:2610.06833`)** `[VERIFIED]`: Naive additive injection $h^{(k-1)} + h^{(0)}$ amplifies or dampens norm across loops; projecting $h^{(0)}$ orthogonally to the recurrent subspace stabilizes fixed-point attractors.
- **Multi-Branch & Fast-Weight Views (`MoDr`, `arXiv:2609.37379`)** `[VERIFIED]`: MoDr routes each loop step through LoRA-parameterized branches with aux-loss-free load balancing; *OperLoop* interprets $F_\theta$ as a local gradient step on fast weights.

### 2.2 Gradient Truncation, Implicit Differentiation & Phantom Gradients
Backpropagating through $K$ unrolled loops scales activation memory as $O(K \cdot L_{\text{core}} \cdot T)$.
- **Exact IFT vs. Phantom-Neumann (`arXiv:2111.05177`)** `[VERIFIED]`: At a fixed point $z^* = F_\theta(z^*, x)$, IFT gives $\frac{\partial \mathcal{L}}{\partial \theta} = \frac{\partial \mathcal{L}}{\partial z^*} (I - J_{F})^{-1} \frac{\partial F_\theta}{\partial \theta}$. Expanding $(I - J_F)^{-1} = \sum_{j=0}^{\infty} J_F^j$ and truncating to $m$ damped unroll steps yields the **Phantom Gradient**, avoiding linear-system solves while matching or beating exact IFT (~1.7x backward speedup).
- **Truncated BPTT at Fixed Points (`arXiv:2610.06833`)** `[VERIFIED]`: *Towards Looped Models Done Right Part II* shows that once trajectories enter a contractive basin near $z^*$, truncating BPTT to the last few steps preserves optimization quality while enabling distilled prefill and fast RL rollout reuse.

### 2.3 KV-Cache Sharing & Memory Decoupling (Ouro vs. MELT vs. FlashLoop vs. MoR)
In naive looped inference (Ouro `2510.25741`, Huginn without sharing), KV cache size scales as $O(K \cdot L_{\text{core}} \cdot T)$, creating a severe memory wall at large $K$ or long context.
- **MELT (`arXiv:2605.07721`)** `[VERIFIED]`: Replaces $(l, k)$-indexed KV caches with **one shared KV cache per layer** updated via a learnable gate across loops (keeping per-loop caches only on a tiny sliding window). Trained from Ouro checkpoints via a 2-phase chunk-wise procedure: (1) interpolated transition, (2) attention-aligned distillation. Achieves constant-memory $O(L_{\text{core}} \cdot T)$ scaling with LoopLM accuracy intact.
- **FlashLoop (`arXiv:2609.29812`)** `[VERIFIED]`: Training-free inference optimization exploiting three empirical redundancies across loops: (1) state deltas concentrate on sparse tokens (**token-sparse updates**), (2) attention shifts concentrate on stable key columns (**sparse attention**), and (3) inter-loop KV residuals $\Delta \text{KV}^{(k)} = \text{KV}^{(k)} - \text{KV}^{(k-1)}$ compress cleanly (**KV-residual quantization**). Yields up to **1.64x** end-to-end speedup and **6x** KV-cache reduction losslessly.
- **MoR (`arXiv:2507.10524`)** `[VERIFIED]`: Solves the missing-KV problem of early-exit transformers by routing tokens dynamically across recursion depths and **selectively caching KV pairs only for active tokens** at each recursion step, plus optional KV-sharing across depths.
- **Fixed-Point Terminal KV Sharing (`arXiv:2610.06833`)** `[VERIFIED]`: Shares terminal fixed-point KV states across generation/prefill once trajectories stabilize.

### 2.4 Adaptive Halting & Test-Time Depth Extrapolation ($K=1 \dots 6+$)
- **Ouro Entropy-Regulated Halting (`arXiv:2510.25741`)** `[VERIFIED]`: Learns an exit gate regularized by entropy over depth allocation during pre-training, allowing easy tokens to exit early while hard tokens ponder longer.
- **Huginn Zero-Shot KL Halting (`arXiv:2502.05171`)** `[VERIFIED]`: Computes KL divergence between consecutive loop output distributions $D_{\text{KL}}(p^{(k)} \| p^{(k-1)}) < \tau$ to halt per token at test time without halting-specific training; scales from $K=16$ up to $128$ steps, matching compute loads of models up to 50B parameters from a 3.5B base.
- **Stability Conditions for Extrapolation (`arXiv:2604.15259`)** `[VERIFIED]`: Test-time extrapolation beyond training depth $K_{\text{train}}$ succeeds only when the recurrent map exhibits **local attractivity** (contractive Jacobian spectral radius $< 1$ around input-dependent fixed points); otherwise states drift or oscillate.
- **Constrained Policy & RL Halting (`arXiv:2604.14853`, `2611.10822`)** `[VERIFIED]`: Zhai et al. formulate test-time compute budgeting via Lagrangian relaxation; AIC (`2611.10822`) learns dynamic stopping schedules inside RL policies rather than using a fixed depth.

### 2.5 Latent-Space Reasoning vs. Explicit CoT Tradeoffs
- **Parallelism vs. Linear Commitment (`arXiv:2412.06769`)** `[VERIFIED]`: Coconut shows continuous latent states can encode multiple candidate paths simultaneously (implicit BFS) rather than committing greedily to one discrete token path.
- **Memory & Throughput (`arXiv:2502.05171`, `2502.21074`, `2606.06447`)** `[VERIFIED]`: Latent reasoning avoids generating long CoT token sequences (shrinking context bloat), while CODI compresses explicit CoT via self-distillation and NF-CoT (`2606.06447`) uses normalizing flows to preserve KV-cache compatibility and exact likelihoods.
- **Dual-Mode Escalation (`arXiv:2606.02871`)** `[VERIFIED]`: ALAR routes routine agentic turns through compact latent reasoning and selectively escalates to explicit text CoT on complex decisions, trading opacity for latency only where safe.
- **Knowledge Manipulation vs. Capacity (`arXiv:2510.25741`)** `[VERIFIED]`: Controlled experiments in Ouro show looping improves *knowledge manipulation* (compositional multi-hop reasoning) rather than raw parametric knowledge storage, and yields latent traces more aligned with final outputs than explicit CoT.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

1. **Token Continuity Collapse in Latent CoT (`arXiv:2612.26220`, Dec 2026)** `[VERIFIED]`: VQ bottleneck experiments on CODI, Coconut, and SIM-CoT-supervised models (up to 3B, 6 latent slots) reveal **rapid codebook collapse to a single active vector per position**. Every input receives identical latent tokens at inference, yet accuracy holds (41.56 vs. 41.94 on Llama-3.2-1B CODI; within 0.7 pts on 3 other backbones). **Hype vs. Reality:** Latent rollout acts primarily as a *training scaffold* rather than an input-dependent continuous reasoning channel at inference; deterministic prefix injection (**Q-Latent**) reproduces rollout accuracy at **0.67x** latency.
2. **Latent CoT Interpretability & Diminishing Returns (`arXiv:2507.02199`, `arXiv:2604.04902`)** `[VERIFIED]`: Logit/Coda Lens probing on Huginn-3.5B finds mixed/inconsistent evidence of human-readable intermediate reasoning steps, and scaling recurrence depth yields diminishing returns compared to explicit verbalized CoT on complex multi-step tasks.
3. **Quantization Feedback Exposure & Calibration Blindness (`Meta, Sep 2026`)** `[VERIFIED]`: Standard INT4 PTQ breaks Huginn-3.5B because (a) quantizing non-residual loop-entry adapters injects errors that compound across loops (*feedback exposure*), and (b) one-step GPTQ calibrates Hessians only on step-0 activations (*calibration blindness*), performing worse than RTN. Fix: accumulate GPTQ Hessians across all recurrence steps.
4. **KV-Cache Memory Wall & Batching Friction (`arXiv:2605.07721`, `2609.29812`, `2404.02258`)** `[VERIFIED]`: Naive LoopLMs erase parameter-efficiency gains with $K\times$ KV-cache bloat and $K\times$ sequential FLOPs; meanwhile MoD/early-exit dynamic routing suffers irregular memory access at large batch sizes on GPUs unless using fixed-$k$ static graphs or fused kernels.
5. **Pre-training vs. Post-training Caveat** `[INFERRED]`: Ouro's 12B-matching gains required **7.7T tokens of pre-training** with looping built in; post-hoc looping of frozen checkpoints (`arXiv:2605.23872`) yields far smaller gains unless paired with careful damping or distillation.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

Aurelius's `zero-4b-a1b-loop2` configuration (`train_4b_a1b.py` / `train_4b_a1b_tpu_jax.py`) already implements a **Huginn/Ouro-style sandwich**: `loop_prelude=4`, `loop_core=12`, `loop_passes=2` (4 prelude + 12 core + 4 coda = 20 physical layers; 32 effective layers at $K=2$), plus `loop_h0_anchor`, `loop_damping_beta`, `loop_snrl`, `relph_symploop`, and `co_cpar` `[VERIFIED]`.

### 4.1 `serve_zero_spec.py` (KV/GDN Cache & Speculative Decoding)
- **Current State (`serve_zero_spec.py`)** `[VERIFIED]`:
  - `ZeroStateCache` stores `attn_k`, `attn_v`, `gdn_S`, `gdn_conv_q/k/v`, and `spinor_phi/omega` keyed by `(bi, p_idx)` — i.e., **separate KV and GDN state per `(layer, pass)`**, scaling cache memory linearly with `loop_passes` ($K$).
  - `Stage1Memo` and `forward_stage2_from_memo` execute Pass-1 $\to$ Pass-$K$ speculative decoding and TAPS-style pass verification without recomputing Stage-1 (`0 <= bi < c_end` for `p_idx=0`).
  - `CacheTransaction.commit_prefix` rolls back or commits partial `attn_k`/`attn_v` and `gdn_S` states per `(bi, p_idx)` after draft verification.
- **Opportunity 1 — FlashLoop-Style Lazy Core Updates (`arXiv:2609.29812`)** `[INFERRED]`:
  - In `forward_stage2_from_memo`, apply **token-sparse updates** and **KV-residual quantization** across `p_idx >= 1` for `p_end <= bi < c_end`.
  - Expected impact: up to 6x attention KV reduction and ~1.6x speedup at $K=3 \dots 6+$ with zero retraining.
- **Opportunity 2 — MELT Gated Single-KV Sharing (`arXiv:2605.07721`)** `[INFERRED]`:
  - For attention layers inside `loop_core`, replace `(bi, p_idx)` KV keys with a single gated `bi` KV entry trained via MELT's 2-phase chunk-wise attention-aligned distillation.
  - Expected impact: decouples $K$ from KV-cache VRAM on GB10 while preserving `CacheTransaction` semantics.
- **Opportunity 3 — Q-Latent / Fixed-Point Prefill (`arXiv:2612.26220`, `2610.06833`)** `[INFERRED]`:
  - Test whether Aurelius's `PassAwareLoRALinear` or loop-entry states exhibit position-collapse on routine prompts; if so, cache deterministic prefill states for Pass-1.

### 4.2 Stage-3 (`train_stage3_opd.py`, `train_stage3_rlvr.py`) & Quantization
- **Current State (`train_stage3_opd.py`)** `[VERIFIED]`:
  - `attach_all_linear_lora` wraps `loop_core` blocks (`p_end <= bi < c_end`) with `PassAwareLoRALinear` (`per_pass_lora=True`, `n_passes=3`), giving pass-specific LoRA adapters on top of shared core weights.
- **Opportunity 4 — Depth Extrapolation ($K=2 \to 3 \dots 6+$) with TAPS & Orthogonal Anchor** `[INFERRED]`:
  - When extrapolating Stage-3 RLVR/OPD to $K \ge 3$, combine Aurelius's existing `loop_damping_beta` and `loop_h0_anchor` with **TAPS online step scheduling (`arXiv:2609.36653`)** and **orthogonal input injection (`arXiv:2610.06833`)** to prevent norm drift.
  - Pair with **AIC-style learned halting (`arXiv:2611.10822`)** in `train_stage3_rlvr.py` to allocate $K$ per problem difficulty.
- **Opportunity 5 — Multi-Step Hessian PTQ for GB10 Deployment** `[INFERRED]`:
  - Any INT4 quantization of `zero-4b-a1b-loop2` must accumulate GPTQ Hessians across all `loop_passes` and keep non-residual loop-entry projections (e.g., `h0_anchor_gate`, `co_cpar_ctrls`, `PassAwareLoRALinear` entry) in BF16/FP16 to avoid **feedback exposure**.

---

## 5. Verified Source Table

| Work / Resource | Date | Type | URL | License |
| :--- | :--- | :--- | :--- | :--- |
| On Training Implicit Models (Phantom/Neumann) | 2021-11-09 | arXiv (`2111.05177`) | https://arxiv.org/abs/2111.05177 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Mixture-of-Depths (MoD) | 2024-04-02 | arXiv (`2404.02258`) | https://arxiv.org/abs/2404.02258 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Coconut | 2024-12-09 | arXiv (`2412.06769`) | https://arxiv.org/abs/2412.06769 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Huginn-3.5B | 2025-02-07 | arXiv (`2502.05171`) / HF / GH | https://arxiv.org/abs/2502.05171 | Apache 2.0 `[VERIFIED]` |
| SoftCoT | 2025-02-17 | arXiv (`2502.12134`) | https://arxiv.org/abs/2502.12134 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| CODI | 2025-02-28 | arXiv (`2502.21074`) | https://arxiv.org/abs/2502.21074 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Decoding Depth-Recurrent Transformer | 2025-07-02 | arXiv (`2507.02199`) | https://arxiv.org/abs/2507.02199 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Mixture-of-Recursions (MoR) | 2025-07-14 | arXiv (`2507.10524`) | https://arxiv.org/abs/2507.10524 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Ouro (LoopLM) | 2025-10-29 | arXiv (`2510.25741`) / HF | https://arxiv.org/abs/2510.25741 | Apache 2.0 (HF weights) `[VERIFIED]` |
| Latent Reasoning w/ Supervised Thinking States | 2026-02-09 | arXiv (`2602.08332`) | https://arxiv.org/abs/2602.08332 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Mixture-of-Depths Attention (MoDA) | 2026-03-16 | arXiv (`2603.15619`) | https://arxiv.org/abs/2603.15619 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| MoDr (ICLR 2026) | 2026 | OpenReview Poster | https://openreview.net (MoDr) | OpenReview `[UNVERIFIED/OPEN]` |
| Are Latent Reasoning Models Interpretable? | 2026-04-06 | arXiv (`2604.04902`) | https://arxiv.org/abs/2604.04902 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Adaptive Compute via Constrained Policy Opt. | 2026-04-16 | arXiv (`2604.14853`) | https://arxiv.org/abs/2604.14853 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Stability & Generalization in Looped Transf. | 2026-04-16 | arXiv (`2604.15259`) | https://arxiv.org/abs/2604.15259 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| MELT (Qualcomm AI Research) | 2026-05-08 | arXiv (`2605.07721`) | https://arxiv.org/abs/2605.07721 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| LT2: Linear-Time Looped Transformers | 2026-05-20 | arXiv (`2605.20670`) | https://arxiv.org/abs/2605.20670 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Training-Free Looped Transformers | 2026-05-22 | arXiv (`2605.23872`) | https://arxiv.org/abs/2605.23872 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Adaptive Latent Agentic Reasoning (ALAR) | 2026-06-01 | arXiv (`2606.02871`) | https://arxiv.org/abs/2606.02871 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Latent Reasoning w/ Normalizing Flows (NF-CoT) | 2026-06-04 | arXiv (`2606.06447`) | https://arxiv.org/abs/2606.06447 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Quantizing Looped Transformers (Feedback Exp.) | 2026-09 | OpenReview / arXiv | https://openreview.net (Meta) | `[UNVERIFIED/OPEN]` |
| FlashLoop (MPI-IS / ELLIS) | 2026-09-24 | arXiv (`2609.29812`) | https://arxiv.org/abs/2609.29812 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Scheduling Recursive Reasoning (TAPS) | 2026-09-29 | arXiv (`2609.36653`) | https://arxiv.org/abs/2609.36653 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Looped Transformers as Optimizers (OperLoop) | 2026-09-29 | arXiv (`2609.37379`) | https://arxiv.org/abs/2609.37379 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Towards Looped Models Done Right, Part II | 2026-10-05 | arXiv (`2610.06833`) | https://arxiv.org/abs/2610.06833 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Towards Looped Models Done Right, Part I | 2026-10-16 | arXiv (`2610.23036`) | https://arxiv.org/abs/2610.23036 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| LARC (Unified Multimodal Latent Reasoning) | 2026-10-30 | arXiv (`2610.42149`) | https://arxiv.org/abs/2610.42149 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Learning When to Think (AIC) | 2026-11-07 | arXiv (`2611.10822`) | https://arxiv.org/abs/2611.10822 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Looped Transformers: Arch, Training, Inference | 2026-11-26 | arXiv (`2611.35712`) | https://arxiv.org/abs/2611.35712 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
| Rethinking Latent Reasoning (Q-Latent) | 2026-12-16 | arXiv (`2612.26220`) | https://arxiv.org/abs/2612.26220 | arXiv non-exclusive `[UNVERIFIED/OPEN]` |
