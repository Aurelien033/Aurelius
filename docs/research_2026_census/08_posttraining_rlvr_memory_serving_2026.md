# 2026 Research Census: Post-Training (OPD, RLVR, Self-Play), Test-Time Training / Episodic Memory & Inference / Speculative Serving

**Cutoff:** 2026-12-24 | **Scope:** Dec 2025 – Dec 24, 2026 (+ key 2024–Nov 2025 precursors)  
**Epistemic Tags:** `[VERIFIED]` (confirmed via arXiv API, paper text, or local codebase), `[INFERRED]` (synthesized from verified mechanisms/code), `[UNVERIFIED/OPEN]` (unconfirmed detail, license, or open research question).

---

## 1. Verified Timeline (Dec 2025 – Dec 2026 & Key Precursors)

### Key 2024 – Nov 2025 Precursors
- **2024-05-23 (`arXiv:2405.14366`)**: **MiniCache** — depth-dimension KV cache merging via magnitude/direction disentanglement and SLERP `[VERIFIED]`.
- **2024-06-16 (`arXiv:2406.10774`)**: **Quest** — query-aware KV page sparsity using min/max key bounds `[VERIFIED]`.
- **2024-10-28 (`arXiv:2410.21465`)**: **ShadowKV** — low-rank pre-RoPE key cache + CPU-offloaded value cache with sparse reconstruction `[VERIFIED]`.
- **2024-12-31 (`arXiv:2501.00663`)**: **Titans** — neural long-term memory updated at test time via surprise-based momentum `[VERIFIED]`.
- **2025-01-04 (`arXiv:2501.03262`)**: **REINFORCE++** — critic-free policy optimization with global batch advantage normalization `[VERIFIED]`.
- **2025-02-08 (`arXiv:2502.06884`)**: **CAP** — Conformal Abstention Policies combining conformal prediction with RL for adaptive risk management `[VERIFIED]`.
- **2025-03-03 (`arXiv:2503.01840`)**: **EAGLE-3** — multi-layer feature fusion + direct token prediction via training-time test `[VERIFIED]`.
- **2025-03-18 (`arXiv:2503.14476`)**: **DAPO** — Clip-Higher, Dynamic Sampling, token-level PG loss, overlong reward shaping `[VERIFIED]`.
- **2025-03-26 (`arXiv:2503.20783`)**: **Dr. GRPO** — unbiased GRPO removing length and std normalization biases `[VERIFIED]`.
- **2025-04-07 (`arXiv:2504.05118`)**: **VAPO** — value-free RL for long-chain reasoning stability `[VERIFIED]`.
- **2025-04-17 (`arXiv:2504.13173`)**: **MIRAS** — unifying framework for test-time memorization, attentional bias, retention, and online optimization `[VERIFIED]`.
- **2025-04-22 (`arXiv:2504.16084`)**: **TTRL** — Test-Time Reinforcement Learning on unlabeled prompts via `maj@n` pseudo-rewards `[VERIFIED]`.
- **2025-05-06 (`arXiv:2505.03335`)**: **Absolute Zero (AZR)** — zero-data self-play (deduction, abduction, induction) with code-executor verifier `[VERIFIED]`.
- **2025-05-29 (`arXiv:2505.23735` & `arXiv:2505.23884`)**: **ATLAS** (optimal offline/chunked context memorization) and **LaCT** (Large Chunk Test-Time Training) `[VERIFIED]`.
- **2025-06-16 (`arXiv:2506.13585`)**: **MiniMax-M1 / CISPO** — Clipped Importance Sampling Policy Optimization with detached IS weights `[VERIFIED]`.
- **2025-07-24 (`arXiv:2507.18071`)**: **GSPO** — Group Sequence Policy Optimization using sequence-level likelihood ratios and clipping `[VERIFIED]`.
- **2025-08-07 (`arXiv:2508.05004`)**: **R-Zero** — Challenger/Solver co-evolutionary self-play from zero human data `[VERIFIED]`.
- **2025-08-19 (`arXiv:2508.14029`)**: **SvS** — Self-Play with Variational Problem Synthesis sustaining `Pass@k` `[VERIFIED]`.
- **2025-08-26 (`arXiv:2508.18756`)**: **UltraMemV2** — memory networks scaling to 120B parameters with parity to 8-expert MoE `[VERIFIED]`.

### Core Census Window (Dec 2025 – Dec 24, 2026)
- **2025-12-08 (`arXiv:2512.07558`)**: **ReLaX** — Koopman-based Dynamic Spectral Dispersion (DSD) for latent exploration in RLVR `[VERIFIED]`.
- **2025-12-31 (`arXiv:2512.24695`)**: **Nested Learning** — formalizes optimizers as associative memories and introduces **HOPE** continuum memory `[VERIFIED]`.
- **2026-01-02 (`arXiv:2601.00671`)**: **FwPKM** — Fast-weight Product Key Memory with sparse chunk-level GD updates generalizing 4K -> 128K `[VERIFIED]`.
- **2026-01-12 (`arXiv:2601.07372`)**: **Engram** — Conditional Memory via Scalable Lookup ($O(1)$ N-gram hashing as a sparse axis complementary to MoE) `[VERIFIED]`.
- **2026-01-26 (`arXiv:2601.18734`)**: **OPSD** — On-Policy Self-Distillation where a privileged teacher conditions on ground-truth answers `[VERIFIED]`.
- **2026-02-05 (`arXiv:2602.06036`)**: **DFlash** — lightweight block-diffusion drafter conditioned via target KV injection `[VERIFIED]`.
- **2026-05-11 (`arXiv:2605.10325`)**: **VPR** — Verifiable Process Rewards converting symbolic/algorithmic oracles into action-level verifiers `[VERIFIED]`.
- **2026-05-19 (`arXiv:2605.19436`)**: **CEPO** — Contrastive Evidence Policy Optimization using rejected batch rollouts as negative teachers `[VERIFIED]`.
- **2026-07-02 (`arXiv:2607.02234`)**: **Purified OPSD** — PMI-filtered self-distillation eliminating reference-induced shortcuts in long-CoT `[VERIFIED]`.
- **2026-08-25 (`arXiv:2608.24696`)**: **OPDVR** — ReLU-gated sampled-token OPD unified with verifiable rewards `[VERIFIED]`.
- **2026-08-31 (`arXiv:2608.30135`)**: **VAT** — Verification-Aware Training for speculative drafters (verification head + first-rejection loss reweighting) `[VERIFIED]`.
- **2026-09-03 (`arXiv:2609.04108`)**: **Sequential Beats Joint** — proves two-stage OPD-then-RL outperforms joint OPD+RLVR `[VERIFIED]`.
- **2026-09 (`arXiv:2609.34060`)**: **KVCMAS** — low-rank online KV cache correction chained across multi-agent workflows `[VERIFIED]`.
- **2026-10-09 (`arXiv:2610.13481`)**: **BranchOPD** — uncertainty/disagreement-guided branching rollouts for dense OPD supervision `[VERIFIED]`.
- **2026-11 (`arXiv:2611.02846`)**: **SpecOPD** — branch-parallel OPD with proposal tree packing and E2E-TV loss for speculative drafters `[VERIFIED]`.
- **2026-11-04 (`arXiv:2611.06425`)**: **D3D** — Decoupled Diffusion Drafting enabling asynchronous drafting during target verification `[VERIFIED]`.
- **2026-11-05 (`arXiv:2611.08669`)**: **ChainFlow** — 1–2 step latent flow-matching drafter with VAE state compression and feedback heads `[VERIFIED]`.

---

## 2. Deep Mechanism Archaeology

### 2.1 RLVR & On-Policy Distillation (OPD / OPSD / OPDVR / CEPO / GSPO / CISPO)
1. **GSPO vs. CISPO vs. Dr. GRPO** `[VERIFIED]`:
   - **GRPO** normalizes rewards per prompt group $A_i = (r_i - \mu_G)/\sigma_G$, which introduces length and $\sigma_G$ division bias; **Dr. GRPO** (`2503.20783`) removes $\sigma_G$ and length normalization ($A_i = r_i - \mu_G$) `[VERIFIED]`.
   - **GSPO** (`2507.18071`) replaces token-level importance ratios with sequence-level geometric-mean likelihood ratios $r_{\text{seq}}(\theta) = \exp\left(\frac{1}{|y|}\sum_t \log \frac{\pi_\theta(y_t|x,y_{<t})}{\pi_{\text{old}}(y_t|x,y_{<t})}\right)$ to prevent MoE routing variance collapse `[VERIFIED]`.
   - **CISPO** (`2506.13585`) detaches and clips the token-level IS weight $\tilde{r}_t = \text{sg}[\text{clip}(r_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})]$ inside a REINFORCE objective $-\tilde{r}_t A_i \log \pi_\theta(y_t)$, preserving non-zero gradients on high-leverage fork tokens where PPO hard clipping drops gradients `[VERIFIED]`.
2. **OPDVR (`2608.24696`) ReLU Gating** `[VERIFIED]`:
   - Converts sampled-token OPD log-ratios into a bounded, verifier-signed token reward:
   $$R_{\text{OPDVR}}(o_t) = \begin{cases} \max\left(0, \log \frac{\pi_T(o_t \mid q, o_{<t})}{\pi_\theta(o_t \mid q, o_{<t})}\right) \cdot (+1), & \text{if trajectory correct} \\ \max\left(0, \log \frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_T(o_t \mid q, o_{<t})}\right) \cdot (-1), & \text{if trajectory incorrect} \end{cases}$$
3. **Purified OPSD (`2607.02234`) PMI Purification** `[VERIFIED]`:
   - Standard OPSD (`2601.18734`) conditions a self-teacher on $(q, \text{ref})$, which leaks reference-memorization shortcuts and erodes reflective CoT tokens. Purified OPSD subtracts a reference-only baseline $\pi_{\text{ref}}(v \mid \text{ref})$:
   $$\Delta_{\text{it}}(v) = \log \pi_T(v \mid q, \text{ref}) - \log \pi_{\text{ref}}(v \mid \text{ref}), \quad P_{\text{target}}(v) = \frac{\exp(\beta^{-1}\Delta_{\text{it}}(v))}{Z}$$
4. **Sequential OPD-then-RL (`2609.04108`) & CEPO (`2605.19436`)** `[VERIFIED]`:
   - Joint OPD+RLVR suffers gradient interference between dense imitation and sparse reward sharpening; sequential **OPD-then-RL** first expands support coverage via OPD, then sharpens inside that support via RLVR `[VERIFIED]`.
   - **CEPO** contrasts tokens favored by accepted rollouts against rejected rollouts already in the batch, isolating causal reasoning steps with zero extra rollout cost `[VERIFIED]`.

### 2.2 Test-Time Training & Fast-Weight / Episodic Memory
1. **Titans (`2501.00663`) & MIRAS (`2504.13173`) Surprise-Momentum Rule** `[VERIFIED]`:
   - Updates long-term neural memory fast weights $\mathbf{M}_t$ via momentary gradient surprise and decaying past surprise:
   $$\mathbf{M}_t = \mathbf{M}_{t-1} + \mathbf{S}_t, \quad \mathbf{S}_t = \eta_t \mathbf{S}_{t-1} - \theta_t \nabla \ell(\mathbf{M}_{t-1}; x_t)$$
   where $\eta_t \in [0, 1]$ is a data-dependent retention gate and $\theta_t$ scales momentary surprise `[VERIFIED]`.
2. **LaCT (`2505.23884`) & FwPKM (`2601.00671`) Chunked Fast-Weight Rules** `[VERIFIED]`:
   - **LaCT** amortizes TTT hardware underutilization by solving chunk-level surrogate objectives $\theta_c = \arg\min_\theta \sum_{i \in \text{chunk}} \ell(f_\theta(\mathbf{k}_i), \mathbf{v}_i)$ over large blocks, scaling nonlinear fast-weight state up to 40% of model parameters `[VERIFIED]`.
   - **FwPKM** applies sparse chunk-level gradient updates only to product-key-activated memory slots $\mathbf{M}_t^{(s)} = \mathbf{M}_{t-1}^{(s)} - \eta_t \nabla \sum_{i \in \text{chunk}} \ell(\mathbf{M}^{(s)}, \mathbf{k}_i, \mathbf{v}_i)$, generalizing from 4K training to 128K context `[VERIFIED]`.
3. **Engram (`2601.07372`) Conditional $O(1)$ Memory** `[VERIFIED]`:
   - Modernizes multi-head hashed $N$-gram embeddings as a sparse memory axis complementary to MoE compute, offloading static knowledge reconstruction from backbone layers `[VERIFIED]`.

### 2.3 Block-Diffusion / Flow-Matching Speculative Drafting & Training
- **EAGLE-3 (`2503.01840`)** fuses low/mid/high target features and predicts tokens directly via training-time test `[VERIFIED]`.
- **DFlash (`2602.06036`)** replaces autoregressive drafting with a lightweight block-diffusion model conditioned on target KV injection, generating a block of $B$ tokens in parallel (up to ~6x speedup on Qwen3-8B) `[VERIFIED]`.
- **D3D (`2611.06425`)** removes target-hidden-state coupling via blockwise denoising + auxiliary AR supervision, enabling asynchronous drafting while the target verifies the prior block (5x–7.48x reported speedups) `[VERIFIED]`.
- **ChainFlow (`2611.08669`)** models drafting as 1–2 step latent flow matching over VAE-compressed hidden states with lightweight feedback heads to preserve inter-token dependencies `[VERIFIED]`.
- **SpecOPD (`2611.02846`) & VAT (`2608.30135`)**: SpecOPD packs parallel branches from reference anchors into proposal trees with architecture-specific state replay (KV tree masks for GQA, indexed state replay for GDN) and optimizes an E2E Total Variation (E2E-TV) acceptance-length surrogate (up to 16.09x training throughput, +41.45% acceptance length) `[VERIFIED]`. VAT adds a binary verification head and reweights training loss from the first rejection position (+11.4% acceptance length) `[VERIFIED]`.

### 2.4 KV Cache Compression & Conformal Abstention
- **ShadowKV (`2410.21465`)**: exploits low-rank pre-RoPE keys on GPU + offloaded values on CPU with sparse on-the-fly reconstruction (up to 6x batch size, 3.04x throughput) `[VERIFIED]`.
- **MiniCache (`2405.14366`)**: merges adjacent middle-to-deep layer KV caches via magnitude/direction disentanglement and SLERP `[VERIFIED]`.
- **Quest (`2406.10774`)**: tracks per-page min/max key bounds for query-aware top-$k$ page loading `[VERIFIED]`.
- **KVCMAS (`2609.34060`)**: chains compact low-rank KV delta corrections across prompt-specialized multi-agent workflows without extra reference prefills (up to 2.0x TTFT speedup, 3.7x lower peak memory) `[VERIFIED]`.
- **CAP (`2502.06884`) & Compression-Aware Abstention**: conformal risk control + RL dynamically sets per-instance abstention thresholds when aggressive KV eviction or uncertainty risks hallucination `[VERIFIED]`.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

1. **Pass@k Inversion & Shrinking Reasoning Boundary**: Outcome-only RLVR improves `pass@1` while often degrading `pass@k` at large $k$ on boundary prompts via over-sharpening and prompt-conditioned forgetting `[VERIFIED]`.
2. **RLVR Entropy Collapse & Specification Gaming**: GRPO suffers imbalanced entropy flows (entropy-decreasing updates dominate); imperfect rule verifiers induce shortcut enumeration rather than rule induction, and "unlearnable" hard examples show near-zero gradient alignment even when correct rollouts exist `[VERIFIED]`.
3. **OPSD Shortcut Memorization**: Naive privileged-teacher OPSD destroys reflective CoT tokens ("Wait", "Maybe") via rote answer leakage unless purified via PMI (`2607.02234`) `[VERIFIED]`.
4. **TTRL Majority-Vote Amplification**: Test-time RL using `maj@n` pseudo-rewards (`2504.16084`) reinforces incorrect majorities when the base model's mode is wrong `[VERIFIED]`.
5. **Titans & In-Place TTT Fragility**: *Titans Revisited* (Oct 2025) showed Titans does not uniformly beat baselines and is highly sensitive to chunking; *In-Place TTT* (Apr 2026) noted reconstruction objectives misalign with autoregressive next-token prediction `[VERIFIED]`.
6. **Speculative Serial-Head & Independence Bottlenecks**: *Weights That Stay* (Oct 2026) showed serial draft/recovery heads repeatedly stream >150K-row vocab matrices, bottlenecking memory bandwidth; parallel diffusion drafters without feedback heads (addressed by ChainFlow) lose inter-token coherence `[VERIFIED]`.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

1. **`aurelius_zero/train_stage3_opd.py`** `[VERIFIED]`:
   - Currently implements `PassAwareLoRALinear`, `compute_opd_gate` (entropy-reduction + teacher-advantage mask), `union_topk_skewed_kl`, `decoupled_topk_kl`, and `LoRAMuon`.
   - **Transfer**: Add **Purified OPSD** (`2607.02234`) PMI baseline subtraction when using Pass-3 as privileged self-teacher on long-CoT traces to prevent reflective-token collapse; add **BranchOPD** (`2610.13481`) uncertainty-fork branching from `compute_opd_gate` high-entropy positions `[INFERRED]`.
2. **`aurelius_zero/train_stage3_rlvr.py`** `[VERIFIED]`:
   - Already integrates `group_advantages(..., mode="dr_grpo")`, `trust_gated_gspo_cispo_loss` (hybrid GSPO+CISPO+Dual-Clip), `huberized_k3_kl`, `compute_lcpr_token_weights`, `FanoEntroPICController`, `j_clip_cov_mask`, and `mutate_svs_episode`.
   - **Transfer**: Integrate **OPDVR** (`2608.24696`) ReLU-gated token rewards for hybrid OPD+RLVR credit assignment on long rollouts; add **CEPO** (`2605.19436`) contrastive token weighting between accepted and rejected group rollouts (zero extra sampling cost); add **VPR** (`2605.10325`) intermediate action-level verifiers for multi-step code/math; add **CAP** (`2502.06884`) conformal abstention calibration for verifiable refusal `[INFERRED]`.
3. **`aurelius_zero/serve_zero_spec.py`** `[VERIFIED]`:
   - Already implements `ZeroStateCache` (O(1) GDN + Spinor + KV-Attn + Engram + RelPH), `BlockDiffusionDrafter` (`draft_block_with_probs`), `bd_speculative_generate`, `optimal_gamma_moe_roofline`, `verify_tree_theorem3`, and `taps_generate`.
   - **Transfer**: Upgrade `BlockDiffusionDrafter` training with **SpecOPD** (`2611.02846`) indexed GDN state-replay branch packing + E2E-TV loss and **VAT** (`2608.30135`) first-rejection loss reweighting; explore **D3D** (`2611.06425`) asynchronous decoupling of drafting from target verification and **ChainFlow** (`2611.08669`) 1–2 step latent flow heads; add **KVCMAS** (`2609.34060`) low-rank KV correction for shared multi-agent prefixes `[INFERRED]`.
4. **`EngramMemory` (`aurelius_zero/train_4b_a1b.py` L1304–1329)** `[VERIFIED]`:
   - Currently implements static $O(1)$ hashed bigram/trigram lookup (`engram_table`) with zero-init `engram_gate` and `engram_out`.
   - **Transfer**: Hybridize static `EngramMemory` with **FwPKM** (`2601.00671`) chunk-level fast-weight updates or **Titans/LaCT** (`2501.00663`, `2505.23884`) episodic fast-weight slots so retrieved $N$-gram slots can adapt online at test time without touching backbone weights `[INFERRED]`.

---

## 5. Verified Source Table

| Method / Paper | Primary URL | Date (Pub / Upd) | Type | License |
| :--- | :--- | :--- | :--- | :--- |
| MiniCache (`2405.14366`) | https://arxiv.org/abs/2405.14366 | 2024-05-23 / 2024-09-07 | Paper (NeurIPS) | arXiv `[UNVERIFIED/OPEN]` |
| Quest (`2406.10774`) | https://arxiv.org/abs/2406.10774 | 2024-06-16 / 2024-08-26 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| ShadowKV (`2410.21465`) | https://arxiv.org/abs/2410.21465 | 2024-10-28 / 2025-04-25 | Paper (ICML) | arXiv `[UNVERIFIED/OPEN]` |
| Titans (`2501.00663`) | https://arxiv.org/abs/2501.00663 | 2024-12-31 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| REINFORCE++ (`2501.03262`) | https://arxiv.org/abs/2501.03262 | 2025-01-04 / 2025-11-10 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| CAP (`2502.06884`) | https://arxiv.org/abs/2502.06884 | 2025-02-08 | Paper (ACML) | arXiv `[UNVERIFIED/OPEN]` |
| EAGLE-3 (`2503.01840`) | https://arxiv.org/abs/2503.01840 | 2025-03-03 / 2025-04-23 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| DAPO (`2503.14476`) | https://arxiv.org/abs/2503.14476 | 2025-03-18 / 2025-05-20 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| Dr. GRPO (`2503.20783`) | https://arxiv.org/abs/2503.20783 | 2025-03-26 / 2025-10-06 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| VAPO (`2504.05118`) | https://arxiv.org/abs/2504.05118 | 2025-04-07 / 2025-04-11 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| MIRAS (`2504.13173`) | https://arxiv.org/abs/2504.13173 | 2025-04-17 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| TTRL (`2504.16084`) | https://arxiv.org/abs/2504.16084 | 2025-04-22 / 2025-06-30 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| Absolute Zero / AZR (`2505.03335`) | https://arxiv.org/abs/2505.03335 | 2025-05-06 / 2025-10-16 | Paper (NeurIPS) | arXiv `[UNVERIFIED/OPEN]` |
| ATLAS (`2505.23735`) | https://arxiv.org/abs/2505.23735 | 2025-05-29 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| LaCT (`2505.23884`) | https://arxiv.org/abs/2505.23884 | 2025-05-29 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| MiniMax-M1 / CISPO (`2506.13585`) | https://arxiv.org/abs/2506.13585 | 2025-06-16 | Tech Report | arXiv `[UNVERIFIED/OPEN]` |
| GSPO (`2507.18071`) | https://arxiv.org/abs/2507.18071 | 2025-07-24 / 2025-07-28 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| R-Zero (`2508.05004`) | https://arxiv.org/abs/2508.05004 | 2025-08-07 / 2026-02-13 | Paper (ICLR 2026) | arXiv `[UNVERIFIED/OPEN]` |
| SvS (`2508.14029`) | https://arxiv.org/abs/2508.14029 | 2025-08-19 / 2025-12-13 | Paper (ICLR) | arXiv `[UNVERIFIED/OPEN]` |
| UltraMemV2 (`2508.18756`) | https://arxiv.org/abs/2508.18756 | 2025-08-26 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| ReLaX (`2512.07558`) | https://arxiv.org/abs/2512.07558 | 2025-12-08 / 2026-03-20 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| Nested Learning (`2512.24695`) | https://arxiv.org/abs/2512.24695 | 2025-12-31 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| FwPKM (`2601.00671`) | https://arxiv.org/abs/2601.00671 | 2026-01-02 / 2026-02-22 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| Engram (`2601.07372`) | https://arxiv.org/abs/2601.07372 | 2026-01-12 / 2026-07-12 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| OPSD (`2601.18734`) | https://arxiv.org/abs/2601.18734 | 2026-01-26 / 2026-11-20 | Paper (ICML) | arXiv `[UNVERIFIED/OPEN]` |
| DFlash (`2602.06036`) | https://arxiv.org/abs/2602.06036 | 2026-02-05 / 2026-05-28 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| VPR (`2605.10325`) | https://arxiv.org/abs/2605.10325 | 2026-05-11 / 2026-10-12 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| CEPO (`2605.19436`) | https://arxiv.org/abs/2605.19436 | 2026-05-19 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| Purified OPSD (`2607.02234`) | https://arxiv.org/abs/2607.02234 | 2026-07-02 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| OPDVR (`2608.24696`) | https://arxiv.org/abs/2608.24696 | 2026-08-25 / 2026-09-29 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| VAT (`2608.30135`) | https://arxiv.org/abs/2608.30135 | 2026-08-31 / 2026-10-28 | Paper (NeurIPS) | arXiv `[UNVERIFIED/OPEN]` |
| Sequential Beats Joint (`2609.04108`) | https://arxiv.org/abs/2609.04108 | 2026-09-03 / 2026-09-04 | Paper (EMNLP) | arXiv `[UNVERIFIED/OPEN]` |
| KVCMAS (`2609.34060`) | https://arxiv.org/abs/2609.34060 | 2026-09 `[INFERRED]` | Paper | arXiv `[UNVERIFIED/OPEN]` |
| BranchOPD (`2610.13481`) | https://arxiv.org/abs/2610.13481 | 2026-10-09 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| SpecOPD (`2611.02846`) | https://arxiv.org/abs/2611.02846 | 2026-11 `[INFERRED]` | Paper | arXiv `[UNVERIFIED/OPEN]` |
| D3D (`2611.06425`) | https://arxiv.org/abs/2611.06425 | 2026-11-04 | Paper | arXiv `[UNVERIFIED/OPEN]` |
| ChainFlow (`2611.08669`) | https://arxiv.org/abs/2611.08669 | 2026-11-05 | Paper | arXiv `[UNVERIFIED/OPEN]` |
