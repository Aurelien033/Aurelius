# 2026 Research Census: Hybrid SSM, Linear Attention, Sparse Attention & Residual Topology

**Scope:** December 2025 – December 24, 2026 (+ key 2023–2025 precursors)  
**Epistemic Tags:** `[VERIFIED]` (confirmed via arXiv/HF/GitHub APIs or local code), `[INFERRED]` (synthesized from verified mechanisms), `[UNVERIFIED/OPEN]` (lacks independent reproduction or formal arXiv pre-print).

---

## 1. Verified Timeline (Dec 2025 – Dec 2026 + Key Precursors)

### Key Precursors (2023 – Nov 2025)
- **2023-08-31** — **YaRN** (`arXiv:2309.00071`): NTK-by-parts RoPE frequency interpolation + temperature scaling for context extension `[VERIFIED]`.
- **2023-12-11** — **GLA** (`arXiv:2312.06635`): Gated Linear Attention with hardware-efficient chunkwise parallel scan `[VERIFIED]`.
- **2024-10-07 / 2024-10-23** — **Differential Transformer v1** (`arXiv:2410.05258`) & **Value Residual Learning / ResFormer** (`arXiv:2410.17897`) `[VERIFIED]`.
- **2024-12-09** — **Gated DeltaNet (GDN)** (`arXiv:2412.06464`): Mamba-2 scalar decay + Householder delta rule `[VERIFIED]`.
- **2025-01-30** — **RoPE to NoPE and Back Again** (`arXiv:2501.18795`): Hybrid RoPE/NoPE layer interleaving with QK-Norm `[VERIFIED]`.
- **2025-02-14 / 16 / 18** — **DeltaProduct** (`arXiv:2502.10297`), **Native Sparse Attention (NSA)** (`arXiv:2502.11089`), **MoBA** (`arXiv:2502.13189`) `[VERIFIED]`.
- **2025-03-03 / 18 / 04-09** — **Forgetting Transformer (FoX)** (`arXiv:2503.02130`), **RWKV-7 "Goose"** (`arXiv:2503.14456`), **FoX ACP** (`arXiv:2504.06949`) `[VERIFIED]`.
- **2025-06-05** — **MesaNet** (`arXiv:2506.05233`): Locally optimal test-time training via chunkwise conjugate-gradient solver `[VERIFIED]`.
- **Mid-2025** — **RWKV-8 "Heron" Roadmap**: DeepEmbed (DE) off-chip vocabulary FFN vectors & ROSA neuro-symbolic exploration (`BlinkDL/RWKV-LM`) `[VERIFIED]`.
- **2025-10-02 / 2025-10-30** — **xLSTM Scaling Laws** (`arXiv:2510.02228`, 80M–7B) & **Kimi Linear / KDA** (`arXiv:2510.26692`, channel-wise decay delta attention) `[VERIFIED]`.

### Core Census Window (Dec 2025 – Dec 24, 2026)
- **2025-12-02** — **DeepSeek-V3.2 / DSA** (`arXiv:2512.02556`): DeepSeek Sparse Attention with lightweight learned indexer `[VERIFIED]`.
- **2025-12-13** — **DroPE** (`arXiv:2512.12167`): Zero-shot context extension by dropping pretrained RoPE at inference/recalibration `[VERIFIED]`.
- **2025-12-19** — **Canon Layers** (`arXiv:2512.17351`, *Physics of LMs Part 4.1*): Short 1D causal convolutions for horizontal token mixing `[VERIFIED]`.
- **2025-12-31** — **mHC** (`arXiv:2512.24880`, DeepSeek-AI): Manifold-Constrained Hyper-Connections via Sinkhorn-Knopp Birkhoff polytope projection `[VERIFIED]`.
- **2026-01-09** — **mHC-lite** (`arXiv:2601.05732`): Exact convex combination of permutation matrices, eliminating 20 Sinkhorn iterations `[VERIFIED]`.
- **2026-01** — **Differential Transformer V2 (DIFF V2)** (`huggingface.co/blog/microsoft/diff-attn-v2`): Extra $Q_2$ heads, FlashAttention-native, removes per-head RMSNorm `[VERIFIED]`.
- **2026-03-10 / 12** — **Exclusive Self Attention (XSA)** (`arXiv:2603.09078`, Apple) & **Partial RoPE** (`arXiv:2603.11611`) `[VERIFIED]`.
- **2026-03-16** — **Attention Residuals / Block AttnRes** (`arXiv:2603.15031`, Kimi Team), **Mamba-3** (`arXiv:2603.15569`), & **Hybrid xLSTM Distillation** (`arXiv:2603.15590`) `[VERIFIED]`.
- **2026-05-13 / 21** — **Delta Attention Residuals** (`arXiv:2605.18855`) & **Gated DeltaNet-2 (GDN-2)** (`arXiv:2605.22791`) `[VERIFIED]`.
- **2026-07-22 / 2026-09-21** — **Multi-Head Attention Residuals (MHAR)** (`arXiv:2607.27230`) & **Complex KDA (CKDA)** (`arXiv:2609.24797`) `[VERIFIED]`.
- **2026-11-03 / 2026-11-25** — **Marin-Mochi 535B-A23B** (`open-athena/Marin-Mochi-535B-A23B`, SConv3 + 3:1 SWA/NoPE, 18.2T tok) & **KDA+** (`arXiv:2611.34051`) `[VERIFIED]`.

---

## 2. Deep Mechanism Archaeology

### 2.1 Linear Attention, Delta Rules & State Space Models
- **Mamba-3** (`arXiv:2603.15569`) `[VERIFIED]`:
  - **Exponential-Trapezoidal Discretization:** Replaces ZOH Euler with two-endpoint integration $h_k = \bar{A}_k h_{k-1} + \bar{B}_k x_k$ using data-dependent $\Delta, B, C$ biases; absorbs local mixing and **eliminates the short 1D Conv** of Mamba-1/2.
  - **Complex-Valued States & MIMO:** Uses RoPE-style 2D rotations in $\mathbb{C}^N$ for parity/state-tracking, plus Multi-Input Multi-Output ($x_k \in \mathbb{R}^P$) to boost decode arithmetic intensity up to $4\times$ at fixed state size $N$ with zero wall-clock decode latency penalty; matches Mamba-2 perplexity at **50% state size**.
- **Gated DeltaNet-2 (GDN-2)** (`arXiv:2605.22791`) & **KDA+** (`arXiv:2611.34051`) `[VERIFIED]`:
  - **GDN-2 Decoupled Erase/Write:** Replaces scalar $\beta_t$ with channel-wise erase gate $b_t \in [0,1]^{d_k}$, write gate $w_t \in [0,1]^{d_v}$, and diagonal decay $D_t = \mathrm{Diag}(\alpha_t)$:
    $$S_t = \left(I - k_t (b_t \odot k_t)^\top\right) D_t S_{t-1} + k_t (w_t \odot v_t)^\top$$
  - **KDA+ Stability Bound:** Unconstrained asymmetric $(b_t, w_t)$ creates non-normal erase operators that can blow up $\|S_t\|$ (`> 10^{36}`). KDA+ restores non-expansive propagation with an $\mathcal{O}(\sqrt{T})$ growth bound over sequence length $T$ while keeping chunkwise parallelism.
- **Complex KDA (CKDA)** (`arXiv:2609.24797`) & **DeltaProduct** (`arXiv:2502.10297`) `[VERIFIED]`:
  - **DeltaProduct:** Takes $n_h$ generalized Householder steps per token, forming diagonal-plus-rank-$n_h$ state transitions to break $\text{TC}^0$ limits on group/parity state-tracking.
  - **CKDA:** Extends KDA to 2D rotations (matching $\text{DeltaProduct}_2$ expressivity) by combining delta updates with negative-eigenvalue reflections.
- **RWKV-7** (`arXiv:2503.14456`) & **RWKV-8** `[VERIFIED]`:
  - **RWKV-7:** Vector-valued gating + in-context learning rates + relaxed value replacement breaks $\text{TC}^0$ bottlenecks with $\mathcal{O}(1)$ inference memory; 2.9B matches 3B Transformer baselines.
  - **RWKV-8 (DeepEmbed):** Learns vocabulary-indexed FFN vectors stored in host RAM/SSD, fetching only active token slices during inference to cut edge VRAM `[VERIFIED]`; ROSA remains `[UNVERIFIED/OPEN]` at frontier scale.
- **xLSTM-2 / Scaling Laws** (`arXiv:2510.02228`, `2603.15590`) & **MesaNet** (`arXiv:2506.05233`) `[VERIFIED]`:
  - **xLSTM:** Pareto-dominates compute-matched Transformers from 80M–7B (`2510.02228`); `2603.15590` distills Llama/Qwen/OLMo into hybrid xLSTM via expert-merging.
  - **MesaNet:** Solves an exact in-context ridge regression objective per step via chunkwise conjugate gradient, trading higher step compute for sharper associative recall.

### 2.2 Attention Refinements, Sparse Attention & Positional Encoding
- **Exclusive Self-Attention (XSA)** (`arXiv:2603.09078`, Apple) `[VERIFIED]`:
  - Removes "attention similarity bias" (high cosine similarity between $y_i$ and $v_i$) with **zero extra parameters** by projecting $y_i$ orthogonal to $\hat{v}_i = v_i / \|v_i\|$:
    $$z_i = y_i - \langle y_i, \hat{v}_i \rangle \hat{v}_i = (I - \hat{v}_i \hat{v}_i^\top) y_i$$
  - Outperforms SA up to 2.7B scale, with gains widening up to 16,384 tokens; complements static attention sinks.
- **Differential Transformer V2 (DIFF V2)** (`huggingface.co/blog/microsoft/diff-attn-v2`) `[VERIFIED]`:
  - Adds secondary query heads ($Q_2$) sharing KV heads so standard **FlashAttention** kernels apply directly (fixing v1's $2\times$ KV read bottleneck).
  - Removes per-head RMSNorm (which caused late-training spikes on 1T+ tokens) and replaces global $\lambda$ with token-specific, head-wise projected $\lambda$.
- **Forgetting Transformer (FoX)** (`arXiv:2503.02130`, `2504.06949`) `[VERIFIED]`:
  - Adds a data-dependent scalar forget gate directly into softmax logits (FlashAttention-compatible, no RoPE required); ACP (`2504.06949`) prunes decayed blocks for $2\text{--}3\times$ attention speedup.
- **Sparse Attention Trio — NSA (`2502.11089`), MoBA (`2502.13189`), DSA (`2512.02556`)** `[VERIFIED]`:
  - **NSA:** Hardware-aligned Triton kernels combining coarse token compression + fine block selection + sliding window.
  - **MoBA:** Top-$k$ MoE routing over KV blocks; `FlashMoBA` achieves up to $14.7\times$ speedup over FA-2 for small blocks.
  - **DSA (DeepSeek-V3.2):** Lightweight learned indexer selects top-$k$ KV tokens per query for 1M+ context efficiency.
- **Canon Layers (`2512.17351`) & Marin-Mochi SConv3 (`open-athena/Marin-Mochi-535B-A23B`)** `[VERIFIED]`:
  - **Canon / SConv3:** Identity-initialized, document-masked depthwise causal Conv1D (`k=4`) placed at **3 sites** in Marin-Mochi: post-$K$ projection, post-Attention output, and post-MLP/MoE output. Compensates for shallow depth (48L, $d=6144$) and bootstraps induction heads.
- **Partial-RoPE (`2603.11611`), NoPE (`2501.18795`, `2512.12167`), YaRN (`2309.00071`), LogScale** `[VERIFIED]`:
  - Rotating 10%–50% of dims (`2603.11611`) matches full RoPE convergence with lower RoPE cache cost. Marin-Mochi uses 50% RoPE on 2,048-token SWA layers + NoPE on every 4th global layer (`262K` context). LogScale ($q \leftarrow q \cdot \max(1, 1 + \alpha \ln(n/n_{\text{floor}}))$) prevents softmax entropy inflation at long context.

### 2.3 Residual Topology & Depth Routing
- **mHC (`arXiv:2512.24880`) & mHC-lite (`arXiv:2601.05732`)** `[VERIFIED]`:
  - **mHC:** Expands residual stream to $n$ parallel streams ($n=4$ typical) and projects mixing matrix $M$ onto the **Birkhoff polytope** $\mathcal{B}_n$ (doubly stochastic: $M_{ij} \ge 0$, row/col sums $=1$) via ~20 Sinkhorn-Knopp iterations, restoring norm-preserving identity mapping.
  - **mHC-lite:** Directly parameterizes $M$ as a convex combination of $n!$ permutation matrices, avoiding Sinkhorn approximation drift and iterative kernel overhead.
- **Block AttnRes (`arXiv:2603.15031`), Delta AttnRes (`2605.18855`), MHAR (`2607.27230`)** `[VERIFIED]`:
  - Replaces unweighted PreNorm sum with content-aware softmax attention over $N \approx 8$ block summaries using a learned pseudo-query ($O(N \cdot d)$ memory, $<4\%$ train / $<2\%$ inference overhead, $\sim 5.5d$ memory I/O vs $\sim 34d$ for mHC).
- **Value-Residual Learning / ResFormer (`arXiv:2410.17897`)** `[VERIFIED]`:
  - Mixes layer-1 value $V^{(1)}$ into deeper layers: $V'^{(n)} = \lambda_1^{(n)} V^{(1)} + \lambda_2^{(n)} V^{(n)}$, preventing lexical dilution and attention concentration.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

- **Unconstrained HC Explosion (`arXiv:2512.24880`)** `[VERIFIED]`: At 27B scale, unconstrained Hyper-Connections exhibit $>3,000\times$ signal gain across depth, causing catastrophic training divergence.
- **GDN-2 Non-Normal State Blow-Up (`arXiv:2611.34051`)** `[VERIFIED]`: Decoupled $(b_t, w_t)$ gates without norm bounds produce non-normal transition operators whose state norm $\|S_t\|$ explodes (`> 10^{36}`) even without active writes.
- **Block AttnRes Replacement Degradation (`arXiv:2605.18855`)** `[VERIFIED]`: AttnRes variants using replacement routing + periodic resets degrade validation perplexity by **+6.9% to +12.3%** past 1B parameters; single-query AttnRes also suffers subspace blindness (motivating MHAR `2607.27230`).
- **Mamba-3 Retrieval & Scale Gaps (`arXiv:2603.15569` / ICLR reviews)** `[VERIFIED]`: Still trails full-attention Transformers on unstructured long-context extraction (SWDE, FDA, NIAH $>4\text{K}$ tokens); MIMO ($r=4$) was primarily ablated at 440M scale, not 1.5B+. Also, $B$-bias alone gives zero gain without paired $C$-bias.
- **Diff-Attn v1 Instability (`huggingface.co/blog/microsoft/diff-attn-v2`)** `[VERIFIED]`: Per-head RMSNorm triggers late-stage training spikes on 1T+ tokens and doubles KV cache reads during decoding (fixed in DIFF V2).
- **mHC I/O Overhead vs. Block AttnRes** `[VERIFIED]`: Multi-stream mHC incurs $\sim 34d$ memory I/O per layer vs $\sim 5.5d$ for Block AttnRes, requiring custom fused kernels to avoid wall-clock slowdowns.
- **Local Aurelius Falsifications (`KAGGLE_DEC24_MARIN_MOCHI_RESULTS.md`, `Research-Results-and-Falsifications.md`)** `[VERIFIED]`:
  - `mochi_latent_quantile_moe` regressed (`5.39366` vs `base_moe 5.30434` at `L256`), whereas `mochi_sconv3_k4` improved (`5.21909` vs `5.30434`).
  - `use_value_norm_no_gamma` caused a `0.0135` step-0 shock in Stage-2 readiness audits and was disabled for Stage-2 Leg-1.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

- **`ChunkGDN` (`aurelius_zero/train_4b_a1b.py:446-730`)** `[VERIFIED]`:
  - *Already implemented:* `gdn2_decoupled` with $1.95/(\beta \|k_{\text{sc}}\|^2)$ norm guard (lines 643–648), `kda_channel_decay`, `kda_neg_eigval`, `spinor_gdn` (2D complex-equivalent frame rotation), `gdn_conv` (`k=4`), and `gdn_swa_window`.
  - *Transfer Opportunity (Stage-2 Leg-3+ / v2):* Add **Mamba-3 exponential-trapezoidal two-point input mixing** (`x_t` + `x_{t-1}` bias) to test whether `gdn_conv` can be absorbed without extra kernel latency, and benchmark **KDA+** (`2611.34051`) non-expansive bounds against the existing `1.95` clamp.
- **`CausalSelfAttn` (`aurelius_zero/train_4b_a1b.py:315-443`)** `[VERIFIED]`:
  - *Already implemented:* `attn_diff_gate` (sibling-head subtraction), `attn_value_residual` (`val_res_alpha`), `gqa_log_scaling_alpha`, `qk_l2_clip_threshold`, `sinks`.
  - *Transfer Opportunity (Stage-2 Leg-3+ / v2):*
    1. **XSA (`2603.09078`):** Zero-parameter orthogonal projection $y - \langle y, \hat{v}\rangle \hat{v}$ directly after `SDPA` / `_fla_forgetting_attn`. Local Kaggle pilot (`mochi_full_attn_xsa_qk166`) already hit `5.08081` vs `rope_base 5.15657` at `L256` (`4.87208` vs `4.90746` at `L2048`) `[VERIFIED]`.
    2. **Partial-RoPE (`2603.11611`) + 3:1 NoPE (`2501.18795`):** Apply 50% RoPE on local/SWA heads and NoPE + LogScale on global layers (`mochi_3to1_nope_logscale` beat `rope_base` at `L2048`: `4.88153` vs `4.90746` at `+7.2%` tok/s) `[VERIFIED]`.
    3. **DIFF V2 (`diff-attn-v2`):** Current `attn_diff_gate` operates post-value aggregation on sibling GQA heads without per-head RMSNorm; validate token-wise $\lambda$ projection scaling at 4B.
- **`xHCSinkhorn` (`aurelius_zero/train_4b_a1b.py:1097-1175`)** `[VERIFIED]`:
  - *Already implemented:* 4-stream Sinkhorn-Knopp (`3` log-space iterations), `dynamic_mhc`, and Cayley orthogonal `pc_cbxhc` rotation (`Q = (I+A)^{-1}(I-A)`).
  - *Transfer Opportunity:* Test **`mHC-lite` (`2601.05732`)** exact permutation-basis parameterization (for $n=4$, 24 permutations or learned subset) to eliminate Sinkhorn approximation gap and cut memory I/O on GB10/Blackwell.
- **`Aurelius-Zero-v2` (`aurelius_zero/aurelius_zero_v2_arch.py:53-220`)** `[VERIFIED]`:
  - *Already implemented:* `FP32BlockAttnRes` (unit-RMS hypersphere projection), `Rank64LoopController`, `InklingLogGQA`, `DualSoftcapSparseMoE`.
  - *Transfer Opportunity:* Upgrade `FP32BlockAttnRes` with **MHAR (`2607.27230`)** multi-head depth queries (e.g., 4 depth heads) to prevent subspace blindness in `loop_core` (`12` layers $\times$ `K` passes), and integrate **Marin-Mochi SConv3** (`k=4` at $K$, attn-out, MoE-out) which won `+0.085` nats on `L256` in local Kaggle tests `[VERIFIED]`.

---

## 5. Verified Source Table

| Work / Resource | Exact URL | Date | Type | License |
| :--- | :--- | :--- | :--- | :--- |
| **Mamba-3** | `https://arxiv.org/abs/2603.15569` | 2026-03-16 | arXiv Paper | arXiv.org perpetual |
| **Gated DeltaNet-2** | `https://arxiv.org/abs/2605.22791` | 2026-05-21 | arXiv Paper | arXiv.org perpetual |
| **KDA+** | `https://arxiv.org/abs/2611.34051` | 2026-11-25 | arXiv Paper | arXiv.org perpetual |
| **Complex KDA (CKDA)** | `https://arxiv.org/abs/2609.24797` | 2026-09-21 | arXiv Paper | arXiv.org perpetual |
| **Kimi Linear (KDA)** | `https://arxiv.org/abs/2510.26692` | 2025-10-30 | arXiv Paper | arXiv.org perpetual |
| **Gated Delta Networks** | `https://arxiv.org/abs/2412.06464` | 2024-12-09 | arXiv Paper | arXiv.org perpetual |
| **DeltaProduct** | `https://arxiv.org/abs/2502.10297` | 2025-02-14 | arXiv Paper | arXiv.org perpetual |
| **RWKV-7 "Goose"** | `https://arxiv.org/abs/2503.14456` | 2025-03-18 | arXiv Paper | arXiv.org perpetual |
| **RWKV-8 / RWKV-LM** | `https://github.com/BlinkDL/RWKV-LM` | 2025–2026 | GitHub Repo | Apache-2.0 |
| **xLSTM Scaling Laws** | `https://arxiv.org/abs/2510.02228` | 2025-10-02 | arXiv Paper | arXiv.org perpetual |
| **Hybrid xLSTM Distill** | `https://arxiv.org/abs/2603.15590` | 2026-03-16 | arXiv Paper | arXiv.org perpetual |
| **GLA** | `https://arxiv.org/abs/2312.06635` | 2023-12-11 | arXiv Paper | arXiv.org perpetual |
| **MesaNet** | `https://arxiv.org/abs/2506.05233` | 2025-06-05 | arXiv Paper | arXiv.org perpetual |
| **NSA** | `https://arxiv.org/abs/2502.11089` | 2025-02-16 | arXiv Paper | arXiv.org perpetual |
| **MoBA** | `https://arxiv.org/abs/2502.13189` | 2025-02-18 | arXiv Paper | arXiv.org perpetual |
| **DeepSeek-V3.2 (DSA)** | `https://arxiv.org/abs/2512.02556` | 2025-12-02 | arXiv Paper | arXiv.org perpetual |
| **XSA** | `https://arxiv.org/abs/2603.09078` | 2026-03-10 | arXiv Paper | arXiv.org perpetual |
| **Diff-Attn v2** | `https://huggingface.co/blog/microsoft/diff-attn-v2` | 2026-01 | Tech Blog | Public / Microsoft |
| **Diff-Attn v1** | `https://arxiv.org/abs/2410.05258` | 2024-10-07 | arXiv Paper | arXiv.org perpetual |
| **FoX & FoX ACP** | `https://arxiv.org/abs/2503.02130` / `2504.06949` | 2025-03 / 04 | arXiv Paper | arXiv.org perpetual |
| **Canon Layers** | `https://arxiv.org/abs/2512.17351` | 2025-12-19 | arXiv Paper | arXiv.org perpetual |
| **Marin-Mochi 535B-A23B** | `https://huggingface.co/open-athena/Marin-Mochi-535B-A23B` | 2026-11-03 | HF Model | OpenMDW-1.1 |
| **Marin Framework** | `https://github.com/marin-community/marin` | 2025–2026 | GitHub Repo | Apache-2.0 |
| **Partial RoPE** | `https://arxiv.org/abs/2603.11611` | 2026-03-12 | arXiv Paper | arXiv.org perpetual |
| **DroPE & RoPE-to-NoPE** | `https://arxiv.org/abs/2512.12167` / `2501.18795` | 2025-12 / 01 | arXiv Paper | arXiv.org perpetual |
| **YaRN** | `https://arxiv.org/abs/2309.00071` | 2023-08-31 | arXiv Paper | arXiv.org perpetual |
| **Block AttnRes** | `https://arxiv.org/abs/2603.15031` | 2026-03-16 | arXiv Paper | arXiv.org perpetual |
| **Delta AttnRes / MHAR** | `https://arxiv.org/abs/2605.18855` / `2607.27230` | 2026-05 / 07 | arXiv Paper | arXiv.org perpetual |
| **mHC & mHC-lite** | `https://arxiv.org/abs/2512.24880` / `2601.05732` | 2025-12 / 2026-01 | arXiv Paper | arXiv.org perpetual |
| **Value Residual (ResFormer)** | `https://arxiv.org/abs/2410.17897` | 2024-10-23 | arXiv Paper | arXiv.org perpetual |
