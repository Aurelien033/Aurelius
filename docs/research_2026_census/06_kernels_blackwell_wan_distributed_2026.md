# 2026 Research Census: Blackwell GPU Kernels & WAN Distributed Pretraining

Scope: NVIDIA Blackwell (`sm_100` vs `sm_120`/`sm_121` GB10), kernel compilers/DSLs, WAN distributed pretraining, and activation checkpointing from December 2025 through December 24, 2026, with key 2025 precursors.
Verification tags: `[VERIFIED]` (confirmed in tool output or local files), `[INFERRED]` (derived from verified specs/code), `[UNVERIFIED/OPEN]` (needs direct local/benchmark confirmation).

---

## 1. Verified Timeline (Dec 2025 – Dec 2026 & Key 2025 Precursors)

### Key 2024–2025 Precursors
- **Jul 2024** `[VERIFIED]`: **FlashAttention-3** (`arXiv:2407.08608`) introduces Hopper WGMMA/TMA asynchrony and FP8 block-quantization.
- **Jul 2024** `[VERIFIED]`: **OpenDiLoCo** (`arXiv:2407.07852`) replicates DeepMind DiLoCo (`arXiv:2311.08105`) over Hivemind across continents.
- **Nov 2024** `[VERIFIED]`: **DeMo** (`arXiv:2411.19870`) applies orthonormal DCT transforms and Top-k momentum sparsification with error feedback.
- **Jan 2025** `[VERIFIED]`: **Streaming DiLoCo** (`arXiv:2501.18512`) fragments outer synchronization and overlaps communication with local training steps.
- **Early 2025** `[VERIFIED]`: **Triton 3.3.0** (CUDA 12.8, PyTorch 2.7) adds foundational `sm_100` and `sm_120` Blackwell target support.
- **Mar 2025** `[VERIFIED]`: **Tiled Flash Linear Attention (TFLA)** (`arXiv:2503.14376`) adds intra-chunk tiling to bound HBM IO for linear RNNs and mLSTM.
- **Apr 2025** `[VERIFIED]`: **TileLang** (`arXiv:2504.17577`) decouples dataflow from scheduling with explicit SMEM/register allocation and layout inference.
- **May 2025** `[VERIFIED]`: **INTELLECT-2** (`arXiv:2505.07291`, 32B) trains via asynchronous RL (`prime-rl`, GRPO) over permissionless compute.
- **May 2025** `[VERIFIED]`: **MuLoCo** (`arXiv:2505.23725`) replaces AdamW with Muon as the DiLoCo inner optimizer, enabling 2-bit outer compression.
- **Aug 2025** `[VERIFIED]`: **SparseLoCo** (`arXiv:2508.15706`) pairs 97–99% Top-k sparsity, 2-bit quantization, and local error feedback.
- **Oct 22, 2025** `[VERIFIED]`: **Helion** (`pytorch/helion`) enters public beta as a PyTorch-native tile DSL compiling to Triton and CuTe-DSL.

### Census Window (Dec 2025 – Dec 24, 2026)
- **Dec 2025** `[VERIFIED]`: **INTELLECT-3** (`arXiv:2512.16144`, 106B MoE / ~12B active on GLM-4.5-Air) trains end-to-end SFT+RL on 512 H200 GPUs.
- **Feb 2026** `[VERIFIED]`: **CUTLASS 4.4.0** ships as **CuTe-DSL** matures out of public beta toward mid-to-late 2026, powering **QuACK** (`Dao-AILab/quack`) kernels.
- **Mar 5, 2026** `[VERIFIED]`: **FlashAttention-4** (`arXiv:2603.05451`) releases in pure CuTe-DSL for `sm_100` (`tcgen05` + TMEM), hitting 1,613 TFLOP/s BF16 on B200.
- **Apr 2026** `[VERIFIED]`: **Decoupled DiLoCo** (`arXiv:2604.21428`) replaces SPMD barriers with async learners, minimum quorums, and token-weighted merging.
- **Apr 2026** `[VERIFIED]`: Meta contributes **Helion** to the PyTorch Foundation under BSD 3-Clause.
- **Mid-2026** `[VERIFIED]`: **Cosine-Gated Adam-Decay (CGAD)** introduces staleness-aware outer decay $\sigma(\tau) = \gamma(\tau)e^{-\alpha\tau}$ for Decoupled DiLoCo.
- **Aug 2026** `[VERIFIED]`: **Hirschberg 0/1 Knapsack** (`arXiv:2608.08740`) cuts PyTorch SAC solver memory from $\mathcal{O}(nW)$ to $\mathcal{O}(W)$ (merged in PyTorch 2.10).
- **Sep 2026** `[VERIFIED]`: **Hardware-Aware FP4 FlashAttention-4** (`arXiv:2609.04105`) addresses low-precision quantization and softmax dependencies on Blackwell.
- **Late 2026** `[VERIFIED]`: **TapeSAC** automates Pareto-optimal selective activation checkpointing via symbolic-shape tracing.
- **Dec 2026** `[VERIFIED]`: **CUTLASS 4.9.0** ships; local Aurelius GB10 (`sm_121`) runs on `torch==2.14.0+cu130` and `triton==3.8.0`.

---

## 2. Deep Mechanism Archaeology

### 2.1 Blackwell ISA Split: `sm_100` vs `sm_120`/`sm_121` (GB10)
| Hardware Feature | `sm_100` (B200 / GB200) | `sm_120` (RTX 5090) / `sm_121` (GB10 DGX Spark) | Source Tag |
| :--- | :--- | :--- | :--- |
| **MMA Instruction** | `tcgen05.mma` (single-thread launch, 2-CTA) | Extended warp-synchronous `mma.sync` | `[VERIFIED]` |
| **Tensor Memory (TMEM)** | 256 KB dedicated per SM | **None** (register-backed accumulators) | `[VERIFIED]` |
| **SMEM per SM / Block** | 228 KB / SM (227 KB / block) | 128 KB / SM (**99 KB / block ceiling**) | `[VERIFIED]` |
| **TMA & Block-Scaled FP4** | TMA + NVFP4 / MXFP4 | TMA + NVFP4 / MXFP4 (48 SMs, 6,144 CUDA cores on GB10) | `[VERIFIED]` |
| **Memory Bandwidth** | Multi-TB/s HBM3e | **273 GB/s** unified 256-bit LPDDR5X-8533 (64/128 GB) | `[VERIFIED]` |

- **PTX / SMEM Consequence** `[VERIFIED]`: `sm_100` and `sm_120`/`sm_121` are binary-incompatible. Kernels using `tcgen05.mma`, TMEM, or >99 KiB SMEM per thread block fail compilation or launch on GB10.
- **TMA + Register Dataflow** `[VERIFIED]`: Both `sm_100` and `sm_120`/`sm_121` include TMA hardware (`mbarrier` bulk async copies from GMEM to SMEM). On `sm_100`, TMA-loaded SMEM feeds `tcgen05` directly into TMEM. On `sm_120`/`sm_121`, threads must load SMEM tiles into registers before executing warp-synchronous `mma.sync` instructions.
- **Roofline Consequence** `[INFERRED]`: GB10 pairs ~1,000 TOPS sparse FP4 (~30 TFLOPS dense FP32/FP16; 86.52 TFLOPS measured BF16 `16384x2048x2048` GEMM in `gb10_fp8_blackwell_canary_20261218.json` `[VERIFIED]`) with 273 GB/s unified LPDDR5X bandwidth. Dense FP16/BF16 arithmetic intensity must exceed ~110–315 FLOP/byte to avoid the LPDDR5X bandwidth wall, making kernel fusion, activation compression, and fused epilogues mandatory.

### 2.2 Kernel Compilers & DSLs
- **FlashAttention-4 (`arXiv:2603.05451`)** `[VERIFIED]`:
  - **Asymmetric Scaling**: On `sm_100`, MMA throughput doubles over Hopper while SMEM bandwidth and SFUs (`exp`) lag by 25–60%.
  - **Co-Design**: FA4 uses TMEM, 2-CTA MMA, software-emulated `exp2` on CUDA cores, conditional softmax rescaling, and pure CuTe-DSL (1,613 TFLOP/s BF16 on B200, 1.3x cuDNN 9.13, 2.7x Triton).
  - **FP4 Extension (`arXiv:2609.04105`)** `[VERIFIED]`: Addresses hardware-aware FP4 quantization and softmax dependencies on Blackwell.
- **CuTe-DSL & QuACK (`CUTLASS 4.x`, `Dao-AILab/quack`)** `[VERIFIED]`:
  - Python-native CuTe layout algebra eliminates C++ template compile times while preserving warp-specialized TMA/MMA control.
  - QuACK provides speed-of-light RMSNorm, LayerNorm, Softmax, Cross-Entropy (FWD+BWD), and GEMM+epilogue kernels for Hopper, B200/B300, and RTX 50-series.
- **Helion vs TileLang vs Triton 3.x** `[VERIFIED]`:
  - **Triton 3.3+** (`3.8.0` on local GB10) handles general block-level kernels and adds Blackwell TMA/MXFP4/NVFP4 support in 3.4–3.5+.
  - **Helion (`pytorch/helion`)** expresses kernels like FlashAttention in ~30 lines of PyTorch-over-tiles and compiles to Triton or CuTe-DSL with automatic search-space autotuning.
  - **TileLang (`tile-ai/tilelang`)** exposes explicit `T.alloc_shared`, `T.alloc_fragment`, and `T.Pipelined` triple-buffering with automatic layout inference for MLA and grouped MoE.
- **Liger-Kernel & FLA/TFLA** `[VERIFIED]`:
  - **Liger-Kernel** fuses RMSNorm, RoPE, SwiGLU, and Cross-Entropy (up to ~60% memory reduction, ~20% throughput gain on A100/H100, plus CuTe-DSL Blackwell fused scaled CE).
  - **TFLA (`arXiv:2503.14376`)** adds intra-chunk sequence tiling to linear RNNs and mLSTM so large chunks fit without materializing intermediate HBM states.

### 2.3 WAN Distributed Pretraining Math
- **Standard DiLoCo (`arXiv:2311.08105`)** `[VERIFIED]`:
  - Worker $k$ executes $H$ inner steps from $\theta^{(t)}$ to $\theta_k^{(t+H)}$ and forms pseudo-gradient $\Delta_k = \theta^{(t)} - \theta_k^{(t+H)}$.
  - Synchronizer averages $\bar{\Delta} = \frac{1}{K}\sum_{k=1}^K w_k \Delta_k$ and applies outer Nesterov momentum:
    $$v^{(t+1)} = \beta v^{(t)} + \bar{\Delta}, \qquad \theta^{(t+1)} = \theta^{(t)} - \eta_{\text{out}}\left(\bar{\Delta} + \beta v^{(t+1)}\right)$$
- **Streaming DiLoCo (`arXiv:2501.18512`)** `[VERIFIED]`:
  - Splits parameters into sequential/strided shards, quantizes outer deltas, and overlaps shard WAN transfer with ongoing inner steps to eliminate peak bandwidth spikes.
- **MuLoCo (`arXiv:2505.23725`)** `[VERIFIED]`:
  - Replaces AdamW with **Muon** as the inner optimizer. Orthogonalized inner updates preserve pseudo-gradient directionality as $K$ scales and tolerate 2-bit outer compression.
- **SparseLoCo (`arXiv:2508.15706`)** `[VERIFIED]`:
  - Applies 97–99% Top-k sparsification (1–3% density) plus 2-bit quantization and local error feedback $e_k^{(t+1)} = \Delta_k^{(t)} + e_k^{(t)} - \mathcal{Q}(\Delta_k^{(t)} + e_k^{(t)})$, approximating outer momentum locally.
- **DeMo (`arXiv:2411.19870`)** `[VERIFIED]`:
  - Applies an orthonormal Discrete Cosine Transform (DCT) and Top-k selection to momentum buffers, subtracting transmitted components locally as built-in error feedback (up to 100x per-step bandwidth cut).
- **Decoupled DiLoCo (`arXiv:2604.21428`) + CGAD** `[VERIFIED]`:
  - Replaces SPMD lock-step barriers with async learners sending parameter fragments to a synchronizer using a **minimum quorum**, **adaptive grace windows**, and **dynamic token-weighted merging** (~88% goodput under chaos-injected failures across simulated 9B–12B runs on 2–5 Gbps WAN links).
  - **Cosine-Gated Adam-Decay (CGAD)** scales stale updates of age $\tau$ by $\sigma(\tau) = \gamma(\tau)e^{-\alpha\tau}$ before Adam moments, zeroing updates past $\tau_{\text{cut}}$.

### 2.4 Memory-Efficient Activation Checkpointing
- **Hirschberg 0/1 Knapsack (`arXiv:2608.08740`)** `[VERIFIED]`:
  - Legacy `dp_knapsack` allocates an $(n+1) \times (W+1)$ table ($\mathcal{O}(nW)$), hitting host OOM around $n \approx 100$ ops on 64 GB RAM.
  - `dp_knapsack_sliding_hirschberg` (merged in PyTorch 2.10) pairs a 2-row sliding window with Hirschberg divide-and-conquer, cutting solver RAM to $\mathcal{O}(W)$, scaling to $n = 2,000+$ ops, and improving runtime by 25–28%.
- **TapeSAC (Late 2026)** `[VERIFIED]`:
  - Uses symbolic-shape tracing and backward-graph analysis to map the Pareto frontier of peak memory vs recomputation time for operator-level SAC.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

- **FA4 & `sm_100` Hype vs GB10 `sm_121` Reality** `[VERIFIED]`: FlashAttention-4's 1,613 TFLOP/s and `tcgen05`/TMEM speedups do **not** transfer to `sm_120`/`sm_121`. Launching `sm_100` kernels on GB10 hits missing-ISA errors or the 99 KiB SMEM ceiling.
- **Legacy Eager FP8 Slowdown on GB10** `[VERIFIED]`: Local `gb10_fp8_blackwell_canary_20261218.json` measures `bf16_linear` at 1.5884 ms (86.52 TFLOPS) vs `legacy_fp8_eager` at 14.6992 ms (9.35 TFLOPS) on `16384x2048x2048`—eager per-tensor quantization overhead causes a ~9.3x regression without fused Triton/CuTe kernels.
- **Naive Top-k DiLoCo Failure** `[VERIFIED]`: `arXiv:2508.15706` shows naive Top-k sparsification degrades convergence both with and without standard error feedback; OpenReview notes mixed downstream variance (e.g., ARC-Easy) and sensitivity to $H$, $\eta_{\text{out}}$, and error-feedback tuning.
- **Async Outer Nesterov Brittleness** `[VERIFIED]`: Standard outer Nesterov momentum diverges or degrades under high pseudo-gradient staleness $\tau$ in async DiLoCo unless replaced by staleness-aware gating (e.g., CGAD).
- **DiLoCo Scaling Degradation with $K$** `[VERIFIED]`: `arXiv:2505.23725` documents AdamW inner-optimizer pseudo-gradient degradation as worker count $K$ increases.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

### 4.1 GB10 (`sm_121`) Kernel & Memory Stack
- **Enforce 99 KiB SMEM & `sm_121` Targets** `[VERIFIED]`:
  - `gb10_sm121_moe_canary.py` enforces `SM121_MAX_SMEM_BYTES` (99 KiB) across NVFP4 grouped-MoE tiles: `prefill_optimal` (`128x128x128_S4`), `prefill_highk` (`128x128x256_S2`), `mid_batch_moe` (`64x128x128_S3`), `decode_w4a16` (`16x64x128_S4`), and `spec_decode_g8` (`32x64x128_S3`).
  - Keep `sm_120`/`sm_121` `mma.sync` paths isolated from `sm_100` `tcgen05` kernels.
- **Eliminate Eager FP8 & Adopt QuACK / TileLang** `[INFERRED]`:
  - Remove eager FP8 fallbacks (`9.35 TFLOPS` vs `86.52 TFLOPS` BF16 on `16384x2048x2048`).
  - Evaluate `Dao-AILab/quack` (Apache-2.0) and `TileLang` (MIT) with explicit `<= 99 KiB` SMEM bounds for GB10 fused RMSNorm, Softmax, Cross-Entropy, and grouped-MoE epilogues.
- **Knapsack SAC Upgrade** `[VERIFIED]` / `[INFERRED]`:
  - `gb10_knapsack_ckpt_profiler.py` profiles Stage-2 GDN and GQA blocks (`seq_len` 2048/4096/8192); in `gb10_knapsack_ckpt_profile_20261218.json` (`seq_len=2048`), checkpointing a GDN block saves `827.874 MB` retained memory at `95.9263 ms` recompute cost (`118.6517 ms/GiB`).
  - Upgrade Stage-2 SAC solving to PyTorch 2.10+ `dp_knapsack_sliding_hirschberg` (`arXiv:2608.08740`) to prevent host-RAM OOM on full 32-block graphs.

### 4.2 `run_colab_diloco_direct.py` & `diloco_merge.py`
- **Existing Alignment** `[VERIFIED]`:
  - `run_colab_diloco_direct.py` installs `flash-linear-attention` and `liger-kernel` (`--liger-ce`), selects VRAM-tiered `mbs`/`ga`/`act_ckpt_frac` across `>=75 GiB` down to `<20 GiB` GPUs, and enables `--act-ckpt-policy knapsack`, `--normuon --polar-express --muon-sr` (MuLoCo-aligned), and `--fp8-muon-state`.
  - `diloco_merge.py` implements `_sparse_compress_delta` (SparsePolarMuLoCo Top-k + 2-bit optimal-scale quantization), `_polar_express_5` (PE-Mixed-5-S8), `hyperball_swa`, `snr_opt_lr`, `norm_equalized_sqrt` token weighting, and unbiased CPU BF16 stochastic rounding (`_to_bf16_sr`).
- **High-Leverage Gaps to Close** `[INFERRED]`:
  1. **Local Error-Feedback Accumulator**: `diloco_merge.py` (`_sparse_compress_delta`) compresses deltas statelessly per merge; add a persistent CPU residual buffer $e_k$ per worker (`SparseLoCo` `arXiv:2508.15706`) before Top-k + 2-bit compression.
  2. **Staleness-Aware Async Outer Merge**: For heterogeneous Colab legs (`G4`/`L4`/`A100`), add `tau`-based CGAD decay or Decoupled DiLoCo (`arXiv:2604.21428`) quorum/grace-window support to `diloco_merge.py`.
  3. **Streaming Fragmentation**: Overlap shard pulls/merges in `run_colab_diloco_direct.py` (`arXiv:2501.18512`) to hide WAN transfer latency on 500M-token legs.

---

## 5. Verified Source Table

| Project / Paper | URL | Date | Type | License | Tag |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DiLoCo** | https://arxiv.org/abs/2311.08105 | 2023-11 | Paper | arXiv | `[VERIFIED]` |
| **OpenDiLoCo** | https://arxiv.org/abs/2407.07852 | 2024-07 | Paper / Code | arXiv / Open | `[VERIFIED]` |
| **FlashAttention-3** | https://arxiv.org/abs/2407.08608 | 2024-07 | Paper / Repo | BSD-3-Clause | `[VERIFIED]` |
| **DeMo** | https://arxiv.org/abs/2411.19870 | 2024-11 | Paper | arXiv | `[VERIFIED]` |
| **Streaming DiLoCo** | https://arxiv.org/abs/2501.18512 | 2025-01 | Paper | arXiv | `[VERIFIED]` |
| **TFLA** | https://arxiv.org/abs/2503.14376 | 2025-03 | Paper | arXiv | `[VERIFIED]` |
| **TileLang** | https://github.com/tile-ai/tilelang | 2025-04 | Paper (`2504.17577`) / Repo | MIT | `[VERIFIED]` |
| **INTELLECT-2** | https://arxiv.org/abs/2505.07291 | 2025-05 | Paper | arXiv | `[VERIFIED]` |
| **MuLoCo** | https://arxiv.org/abs/2505.23725 | 2025-05 | Paper | arXiv | `[VERIFIED]` |
| **SparseLoCo** | https://arxiv.org/abs/2508.15706 | 2025-08 | Paper | arXiv | `[VERIFIED]` |
| **Helion** | https://github.com/pytorch/helion | 2025-10 / 2026-04 | Repo / DSL | BSD-3-Clause | `[VERIFIED]` |
| **INTELLECT-3** | https://arxiv.org/abs/2512.16144 | 2025-12 | Paper | arXiv | `[VERIFIED]` |
| **FlashAttention-4** | https://arxiv.org/abs/2603.05451 | 2026-03 | Paper | arXiv / BSD-3-Clause | `[VERIFIED]` |
| **Decoupled DiLoCo** | https://arxiv.org/abs/2604.21428 | 2026-04 | Paper | arXiv | `[VERIFIED]` |
| **Hirschberg Knapsack** | https://arxiv.org/abs/2608.08740 | 2026-08 | Paper | arXiv / PyTorch 2.10 | `[VERIFIED]` |
| **FP4 FlashAttention-4** | https://arxiv.org/abs/2609.04105 | 2026-09 | Paper | arXiv | `[VERIFIED]` |
| **QuACK** | https://github.com/Dao-AILab/quack | 2025–2026 | Repo | Apache-2.0 | `[VERIFIED]` |
| **CUTLASS 4 / CuTe-DSL** | https://github.com/NVIDIA/cutlass | 2025–2026-12 | Repo / SDK | BSD-3-Clause / NVIDIA EULA | `[VERIFIED]` |
| **Triton 3.x** | https://github.com/triton-lang/triton | 2025–2026 | Repo / Compiler | MIT | `[VERIFIED]` |
| **Liger-Kernel** | https://github.com/linkedin/Liger-Kernel | 2024–2026 | Repo | BSD-2-Clause | `[VERIFIED]` |
| **Flash Linear Attention** | https://github.com/fla-org/flash-linear-attention | 2024–2026 | Repo | MIT | `[VERIFIED]` |
