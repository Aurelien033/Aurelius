# Novel Hypotheses & Cross-Disciplinary Architectural Blueprints for Aurelius-Zero (Dec 24, 2026)

**Target System:** Aurelius-Zero (`4.086B` Stage-2 `3:1` GDN:GQA, `20` physical looped blocks `4 + 12×K + 4`, `d=2048`, `28` sparse MoE experts / `23` parents, `xHCSinkhorn N=4` / `LC-mHC`, `EngramMemory`) and `Aurelius-Zero-v2`.  
**Target Hardware:** NVIDIA GB10 `sm_121` (`128 GB` unified LPDDR5X at `273 GB/s`, `48` SMs, `99 KiB` SMEM/block ceiling, warp-synchronous `mma.sync`, native NVFP4/MXFP4 `16`-element `E2M1` + `E4M3` micro-blocks, `1 PFLOPS` sparse FP4, `86.52 TFLOPS` measured BF16 GEMM), plus Kaggle T4 (`14.56 GiB`) and TPU v5e-8 (`32 GB` / `16 GB` HBM) pilot nodes.  
**Epistemic Standard:** Every prior-art component is anchored to the Dec 2026 Research Census (`01`–`08`, `10`, `12`–`16`) and Dec 24 Kaggle pilot telemetry (`KAGGLE_DEC24_MARIN_MOCHI_RESULTS.md`). Net-new hypotheses are explicitly separated from established mechanisms and paired with falsifiable kill criteria.

---

## Blueprint 1: `Spinor-KDA+-Trapezoidal-MIMO` (Algebraically Stable Non-Abelian Linear Recurrence)

### 1. Novelty Classification vs. Prior Art
- **Established Prior Art:**
  - **GDN / GDN-2** (`arXiv:2412.06464`, `2605.22791`): Scalar/channel-wise decay + decoupled erase/write gates $(b_t, w_t)$.
  - **KDA+** (`arXiv:2611.34051`): Symmetric square-root erase factorization ($\sqrt{\alpha_t}$ on read/write) yielding an $\mathcal{O}(\sqrt{T})$ state-norm bound.
  - **CKDA / Spinor-GDN / Negative-Eigenvalue RNNs** (`arXiv:2609.24797`, `2411.12537`, `train_4b_a1b.py`): 2D rotational frames / negative eigenvalues breaking $\text{TC}^0$ parity/state-tracking limits.
  - **Mamba-3** (`arXiv:2603.15569`): Exponential-trapezoidal two-endpoint discretization (eliminating `k=4` short Conv1D) and MIMO rank-$P$ input/output ($P=4$) raising decode arithmetic intensity $4\times$.
- **Net-New Formulation:**
  - Dec 24 Kaggle pilot (`kaggle_mamba3_trapezoidal_mimo_gdn_20261224.json`) showed `gdn_mamba3_kda_plus` beat `chunk_gdn` (`val_L512`: `3.63175` vs `3.73226`), whereas standalone `gdn_trapezoidal` regressed (`3.84416` vs `3.73226`).
  - **Hypothesis:** Standalone trapezoidal mixing injects unattenuated $x_{t-1}$ energy into a non-normal GDN-2 operator, amplifying transient state drift and diluting rank-1 key-value writes. Unifying **KDA+ symmetric square-root erase**, **Spinor 2D orthogonal frame rotation**, **trapezoidal two-point input mixing**, and **MIMO rank-$P$ ($P=4$) state updates** inside a single fused chunkwise recurrence eliminates the `gdn_conv` (`k=4`) kernel while preserving $\mathcal{O}(\sqrt{T})$ stability and $\text{NC}^1$-capable state tracking.

### 2. Exact Mathematical Formulation & Equations
Let hidden state at token $t$ be $x_t \in \mathbb{R}^d$, projected to MIMO rank-$P$ ($P=4$) keys, values, and queries $K_t, V_t, Q_t \in \mathbb{R}^{d_h \times P}$ per head, with channel decay $\alpha_t \in (0, 1]^{d_h}$, erase/write strength $\beta_t \in (0, 2)$, and trapezoidal mixing weight $\lambda_t = \sigma(W_\lambda x_t) \in (0, 1)$.

1. **Spinor 2D Orthogonal Rotation (breaks $\text{TC}^0$ positive-monoid limit):**
   Partition head channels into $d_h/2$ pairs; define block-diagonal $2 \times 2$ rotation $R(\theta_t) \in SO(d_h)$ with $\theta_t = W_\theta x_t$:
   $$\tilde{k}_t^{(p)} = R(\theta_t)\, \hat{k}_t^{(p)}, \qquad \tilde{q}_t^{(p)} = R(\theta_t)\, \hat{q}_t^{(p)}, \qquad \|\hat{k}_t^{(p)}\|_2 = 1$$

2. **KDA+ Symmetric Square-Root Erase Operator:**
   Define symmetric decay $D_t^{1/2} = \mathrm{Diag}(\sqrt{\alpha_t})$ and rank-$P$ symmetric Householder-like contraction:
   $$A_t = D_t^{1/2} \left(I - \frac{\beta_t}{P} \sum_{p=1}^P \tilde{k}_t^{(p)} (\tilde{k}_t^{(p)})^\top \right) D_t^{1/2}$$
   Because $I - \frac{\beta_t}{P} \tilde{K}_t \tilde{K}_t^\top$ is symmetric with eigenvalues in $[1-\beta_t, 1]$ (for $\beta_t \in (0, 2)$ and orthonormalized/normalized $\tilde{K}_t$) and $D_t^{1/2}$ is positive diagonal, $\|A_t\|_2 \le 1$, enforcing the KDA+ $\mathcal{O}(\sqrt{T})$ state-norm bound.

3. **Mamba-3 Exponential-Trapezoidal Two-Endpoint Update (replaces `gdn_conv`):**
   $$S_t = A_t S_{t-1} + \gamma_t \left[ (1 - \lambda_t) \tilde{K}_t V_t^\top + \lambda_t A_t \tilde{K}_{t-1} V_{t-1}^\top \right], \qquad y_t = \frac{1}{P} \sum_{p=1}^P \left(S_t^\top \tilde{q}_t^{(p)} + C_t x_t\right)$$
   where $\gamma_t = \sigma(W_\gamma x_t)$ is the step-size scale and $C_t x_t$ is the direct skip term. In chunkwise form (chunk size $C=64$), the intra-chunk recurrence reduces to a $64 \times 64$ causal triangular matmul over $P$-ranked blocks, absorbing local $t-1 \to t$ mixing without a separate `Conv1d(k=4)` pass.

### 3. Complexity, Peak Memory & `sm_121` Hardware Fit
- **Time & Arithmetic Intensity:** Removing `gdn_conv` (`k=4` across $Q, K, V$) saves `3` separate HBM/SMEM passes per GDN layer (`15` physical GDN blocks in Aurelius). MIMO $P=4$ converts decode state update $S_{t-1} \to S_t$ from rank-1 outer product (arithmetic intensity $\approx 1$ FLOP/byte) to rank-4 small-GEMM ($4\times$ arithmetic intensity) on `S_t` of fixed size $d_h \times d_h$ (`128 x 128` BF16 = `32 KiB` per head).
- **Peak Memory & `sm_121` Fit:** `32 KiB` state tile + `64 x 128` chunk $Q, K, V$ tiles (`16 KiB` each in BF16) = `80 KiB` total SMEM, staying strictly under the **`99 KiB` per-block ceiling** on GB10 `sm_121` and executing via warp-synchronous `mma.sync` without TMEM or `tcgen05`.
- **Quantization Rule:** Keep $S_t$ and $D_t^{1/2}$ strictly in `BF16/FP32` (per `01_open_weight_models` negative result #2: sub-4-bit recurrent state causes reasoning collapse).

### 4. Failure Modes & Falsification / Kill Criteria
- **Failure Modes:** (1) Rank-$P$ key colinearity ($\tilde{K}_t^\top \tilde{K}_t \not\approx I_P$) weakens the spectral bound if $\beta_t > 2 / \sigma_{\max}(\tilde{K}_t^\top \tilde{K}_t)$; fix via $\beta_t = 1.95 \cdot \sigma(\cdot) / \max(1, \|\tilde{K}_t\|_F^2 / P)$. (2) Eliminating `k=4` conv may hurt induction-head bootstrapping on shallow stacks (`02_hybrid_ssm_attn` SConv3).
- **Kill Criteria (Abort if any hold):**
  1. `val_L512` on `train_0025.bin` is worse than `gdn_mamba3_kda_plus` (`3.63175`) by `> 0.015` nats at matched steps.
  2. Recurrent state norm $\|S_t\|_F$ exceeds `100.0` or exhibits $>2\times$ growth from $L=512$ to $L=4096$ on synthetic parity/copy tasks.
  3. Throughput drops below `90%` of `chunk_gdn` (`29,510.9 tok/s` baseline on Kaggle T4 pilot) due to MIMO $P=4$ register pressure.

### 5. Minimal Kaggle T4 / TPU v5e / GB10 Experimental Protocol
- **Stage A (Kaggle T4, `< 20 min`, `peak_mem < 2 GiB`):** Run 4-arm pilot on `train_0025.bin` (`L=256, 512`) comparing: (1) `gdn_mamba3_kda_plus` (baseline `3.63175`), (2) `spinor_kda_plus_trap_mimo_r4` (no `gdn_conv`), (3) `spinor_kda_plus_trap_mimo_r4 + sconv3_k4`, (4) `spinor_kda_plus_mimo_r4` (no trapezoidal). Log `val_L256`, `val_L512`, `tok_per_s`, and `max(||S_t||_F)` at $L=2048$.
- **Stage B (GB10 `sm_121` CUDA/Triton Canary):** Profile a single `128x128` head tile in `triton==3.8.0` (`SMEM <= 99 KiB`) checking `mma.sync` occupancy and decode latency at $B=1, 8$.

---

## Blueprint 2: `MELT-FlashLoop-D3D` (Constant-VRAM Asynchronous Looped Speculative Serving)

### 1. Novelty Classification vs. Prior Art
- **Established Prior Art:**
  - **MELT** (`arXiv:2605.07721`): Replaces $(l, k)$-indexed KV caches in looped transformers with a single gated KV cache per layer ($O(L \cdot T)$), trained via 2-phase attention-aligned distillation.
  - **FlashLoop** (`arXiv:2609.29812`): Training-free token-sparse loop updates and inter-loop KV-residual quantization ($\Delta \text{KV}^{(k)} = \text{KV}^{(k)} - \text{KV}^{(k-1)}$), cutting KV cache up to $6\times$ and speeding up inference $1.64\times$.
  - **DFlash** (`arXiv:2602.06036`), **D3D** (`arXiv:2611.06425`), **ChainFlow** (`arXiv:2611.08669`): Block-diffusion drafting conditioned on target KV/hidden states (`DFlash`), decoupled async drafting (`D3D`), and 1–2 step latent flow heads (`ChainFlow`).
  - **SpecOPD** (`arXiv:2611.02846`) & **VAT** (`arXiv:2608.30135`): Proposal-tree packing with indexed GDN state replay, E2E-TV acceptance-length loss, and first-rejection reweighting.
- **Net-New Formulation:**
  - `serve_zero_spec.py` currently maintains `ZeroStateCache` keyed by `(bi, p_idx)` (scaling VRAM as $O(K \cdot L_{\text{core}} \cdot T)$) and runs `BlockDiffusionDrafter` (`BD-DSpark`) serially. `kaggle_foundry_bddspark_hfinal_coact_20261220.json` verified `h_final` triples prefix acceptance (`0.562` vs `0.188`), yet `DFlash` forces serial drafter-verifier alternation (`10_diffusion_llms` §3.2).
  - **Hypothesis:** Unifying **MELT**'s single gated per-layer cache for `loop_core` GQA layers with **FlashLoop**'s token-sparse $p \ge 1$ GDN/KV residual compression and **D3D**'s asynchronous decoupled `BD-DSpark` drafter (trained via **SpecOPD** indexed GDN replay + **VAT** first-rejection loss) eliminates both $O(K)$ cache scaling and serial drafter-verifier stalls while preserving exact lossless parity via `CacheTransaction`.

### 2. Exact Mathematical Formulation & Equations
1. **MELT + FlashLoop Unified Loop-Core State (`ZeroStateCache-v2`):**
   For each physical layer $b \in [p_{\text{end}}, c_{\text{end}})$ and loop pass $k \in \{0, \dots, K-1\}$:
   - **GQA Layers (MELT Gated Single-KV):** Maintain one shared KV pair $(\bar{K}_b, \bar{V}_b)$ per token:
     $$\bar{K}_b^{(k)} = (1 - g_{b,k}) \bar{K}_b^{(k-1)} + g_{b,k} K_b^{(k)}, \qquad g_{b,k} = \sigma(w_{g,b}^\top h^{(k)} + b_{g,b})$$
     Pass-0 writes $\bar{K}_b^{(0)} = K_b^{(0)}$; passes $k \ge 1$ update only the active sparse token set $\mathcal{I}_k = \{i : \|h_i^{(k)} - h_i^{(k-1)}\|_2 > \tau_{\text{sparse}}\}$ (FlashLoop).
   - **GDN Layers (Residual State Delta):** Store base state $S_b^{(0)} \in \text{BF16}$ plus INT8-quantized inter-pass delta $\Delta S_b^{(k)} = \mathcal{Q}_8(S_b^{(k)} - S_b^{(k-1)})$ for $k \ge 1$, keeping $S_b^{(0)}$ unquantized to prevent `01_open_weight_models` §3.2 state collapse.

2. **Asynchronous D3D + ChainFlow Drafter Objective:**
   Let $B=8$ be the draft block size. While target verifier `AureliusZeroLM` verifies block $m$ (producing $h_{\text{final}}^{(m)}$), `BD-DSpark` asynchronously drafts block $m+1$ from its own 1-step latent flow state $z_{m+1} = z_m + v_\phi(z_m, x_{m+1}^{\text{prefix}}, \text{step})$ (ChainFlow/D3D decoupling) with auxiliary AR distillation + SpecOPD E2E-TV + VAT first-rejection weighting:
   $$\mathcal{L}_{\text{draft}} = \sum_{j=1}^{B} w_{\text{VAT}}(j)\, \text{TV}\!\left(p_{\text{target}}(\cdot \mid x_{<j}),\, q_\phi(\cdot \mid z_{m+1}, j)\right) + \lambda_{\text{AR}}\, \mathcal{L}_{\text{AR}}(q_\phi)$$
   where $w_{\text{VAT}}(j) = 1 + \kappa \cdot \mathbb{I}[j = j_{\text{reject}}]$ upweights the first rejected position $j_{\text{reject}}$.

3. **Lossless Rollback (`CacheTransaction-v2`):**
   Commit prefix of length $L_{\text{acc}} \le B$ by slicing $(\bar{K}_b, \bar{V}_b)$ to $L_{\text{acc}}$ and rolling back $S_b^{(0)}$ + $\Delta S_b^{(k)}$ via indexed GDN snapshot.

### 3. Complexity, Peak Memory & `sm_121` Hardware Fit
- **KV/State Memory:** Drops from $O(K \cdot L_{\text{core}} \cdot T)$ to $O(L_{\text{core}} \cdot T)$ for GQA KV + $1\times \text{BF16} + (K-1)\times \text{INT8}$ for GDN states—cutting loop-core cache VRAM by **$\sim 2.4\times$ at $K=3$** and **$\sim 4.2\times$ at $K=6$**.
- **GB10 `sm_121` Bandwidth Fit:** Because `AureliusZeroLM` activates only `~1B` params (`1.569` unique experts per `8` tokens, `1.012x` B8/B1 bandwidth ratio in `10_diffusion_llms` §4), verifying $B=8$ tokens asynchronously while `BD-DSpark` drafts on an overlapped CUDA stream amortizes the `273 GB/s` LPDDR5X weight-read across 8 tokens.

### 4. Failure Modes & Falsification / Kill Criteria
- **Failure Modes:** (1) MELT single-KV gating loses pass-specific attention routing if $g_{b,k}$ saturates to $0$ or $1$. (2) Decoupled D3D drafting without $h_{\text{final}}$ of block $m$ drops acceptance below `0.35` on complex code/math. (3) INT8 $\Delta S_b^{(k)}$ causes subtle logit drift breaking lossless greedy parity if applied to Pass-0.
- **Kill Criteria:**
  1. `lossless_parity` check in `serve_zero_spec.py --smoke` fails on any token.
  2. Mean prefix acceptance length of `BD-DSpark` ($B=8$) drops below `0.40` (compared to `0.562` `h_final`-coupled baseline) without a net wall-clock `tok/s` gain from async overlap.
  3. At $K=4$, MELT+FlashLoop perplexity degrades by `> 0.03` nats vs. full `(bi, p_idx)` cache.

### 5. Minimal Kaggle T4 / TPU v5e / GB10 Experimental Protocol
- **Stage A (CPU / Kaggle T4):** Train `BD-DSpark` (`block_size=8, n_steps=2`) with VAT + SpecOPD E2E-TV loss on `train_0025.bin` comparing: (1) serial `h_final` (`DFlash`), (2) async decoupled `D3D + ChainFlow` 1-step head. Measure acceptance length $\bar{\alpha}$ and simulated GB10 `optimal_gamma_moe_roofline` speedup.
- **Stage B (GB10 `sm_121`):** Benchmark `K=2, 4, 6` peak VRAM and end-to-end `tok/s` on `serve_zero_spec.py` with `MELT` gated KV + `FlashLoop` sparse $p \ge 1$ updates.

---

## Blueprint 3: `Fenchel-FwPKM-MuonOGD` (Non-Backprop Episodic Fast-Weight Memory with Spectral Forgetting Guard)

### 1. Novelty Classification vs. Prior Art
- **Established Prior Art:**
  - **Engram** (`arXiv:2601.07372`, `train_4b_a1b.py`): Static $O(1)$ hashed N-gram lookup table.
  - **FwPKM** (`arXiv:2601.00671`): Fast-weight Product Key Memory with sparse chunk-level GD updates generalizing $4\text{K} \to 128\text{K}$.
  - **Fenchel-PC** (`arXiv:2612.32214`): Fenchel saddle-point predictive coding decoupling forward prediction and backward error paths, using local Hebbian updates and cutting inference iterations $>10\times$.
  - **Muon-OGD** (`arXiv:2605.08949`): Spectral orthogonal gradient projection reducing catastrophic forgetting in continual learning.
  - **PAM** (`arXiv:2602.11322`): Dual-stream hippocampal/neocortical Complementary Learning Systems (CLS).
- **Net-New Formulation:**
  - *Titans Revisited* and *In-Place TTT* (`08_posttraining` §3.5) established that backprop-based TTT is fragile to chunking and misaligned with next-token prediction.
  - **Hypothesis:** Replacing backprop-based TTT with **Fenchel-PC local saddle-point updates** restricted to **FwPKM product-key-selected memory slots** (grafted onto `EngramMemory`), and projecting each slot's fast-weight update onto the orthogonal complement of its top-$r$ prior singular subspace via **Muon-OGD**, creates an online episodic memory that adapts at test time in $O(1)$ slot lookups with zero backbone backprop and bounded catastrophic forgetting.

### 2. Exact Mathematical Formulation & Equations
Let $M \in \mathbb{R}^{N_{\text{slots}} \times d_m}$ be a product-key memory bank ($N_{\text{slots}} = S^2$, e.g., $256^2 = 65{,}536$ slots) queried by two sub-keys $q_t = [q_t^{(1)}; q_t^{(2)}] \in \mathbb{R}^{d_k}$ returning top-$k$ ($k=8$) active slot indices $\mathcal{S}_t$ with normalized weights $w_{t,s}$.

1. **Forward Retrieval (Zero-Backprop Read):**
   $$m_t = \sum_{s \in \mathcal{S}_t} w_{t,s} M_s, \qquad h_t^{\text{out}} = h_t + \sigma(W_g h_t) \odot (W_{\text{out}} m_t)$$

2. **Fenchel-PC Local Saddle-Point Update (Chunked every $C=64$ tokens):**
   Instead of backpropagating token CE through $M$, define local predictive energy $\mathcal{E}(m_t, e_t)$ over the next-layer target state $z_t = W_{\text{proj}} h_t^{\text{next}}$ using Fenchel conjugate dual $e_t$:
   $$e_t^* = \arg\max_{e_t} \left\{ \langle e_t, z_t - W_{\text{out}} m_t \rangle - \frac{1}{2\gamma}\|e_t\|_2^2 \right\} = \gamma (z_t - W_{\text{out}} m_t)$$
   The local Hebbian-Fenchel gradient on active slot $s \in \mathcal{S}_t$ is purely local (one matvec, zero autograd graph):
   $$G_s = -\frac{1}{C} \sum_{t \in \text{chunk}, s \in \mathcal{S}_t} w_{t,s}\, W_{\text{out}}^\top e_t^*$$

3. **Muon-OGD Spectral Orthogonal Projection (Forgetting Guard):**
   Maintain a rank-$r$ ($r=4$) running orthonormal basis $U_s \in \mathbb{R}^{d_m \times r}$ of previously consolidated slot directions (updated via 1-step Oja/QR per chunk). Project $G_s$ orthogonal to $U_s$ and apply spectral-norm clipping:
   $$\tilde{G}_s = (I - U_s U_s^\top) G_s, \qquad M_s \leftarrow M_s - \eta_{\text{mem}} \frac{\tilde{G}_s}{\max(1, \|\tilde{G}_s\|_2)}$$

### 3. Complexity, Peak Memory & `sm_121` Hardware Fit
- **Compute & Latency:** Product-key lookup is $O(2\sqrt{N_{\text{slots}}} \cdot d_k + k d_m)$ (`512` key dot-products for `65,536` slots). Fenchel-PC update is strictly local over $k=8$ slots per token—zero backward graph through the `4.086B` backbone.
- **GB10 `128 GB` Unified Memory Fit:** Storing `65,536` slots of `d_m=512` in BF16 requires only `64 MiB` (or `1 GiB` for `1M` slots), fitting effortlessly in GB10's `128 GB` unified LPDDR5X with `O(1)` sparse gather (`8 * 1 KiB = 8 KiB` read per token).

### 4. Failure Modes & Falsification / Kill Criteria
- **Failure Modes:** (1) Product-key slot collapse where a few slots absorb all tokens, saturating $U_s$. (2) Fenchel local error $e_t^*$ diverges from global NLL if $W_{\text{out}}$ is poorly conditioned.
- **Kill Criteria:**
  1. Associative recall (`eval_associative_recall` at distances `256, 1024, 4096`) fails to beat static `EngramMemory` by `>= +10%` absolute accuracy.
  2. Continual-learning retention test (streaming 100K domain tokens followed by held-out `train_0025.bin` eval) regresses base `val_L512` by `> 0.02` nats (indicating Muon-OGD failed to prevent interference).

### 5. Minimal Kaggle T4 / TPU v5e / GB10 Experimental Protocol
- **Stage A (Kaggle T4, `peak_mem < 2 GiB`):** Attach `Fenchel-FwPKM-MuonOGD` (`N_slots=16384, d_m=256, k=8, r=4`) to a `150M` 3:1 GDN:GQA pilot on `eval_associative_recall` (`d=16, 64, 256, 1024`) comparing: (1) static `EngramMemory`, (2) FwPKM without Muon-OGD, (3) `Fenchel-FwPKM-MuonOGD`.
- **Stage B (GB10 `sm_121`):** Measure per-token slot gather + local Fenchel update latency overhead vs. `2,278 tok/s` Stage-2 baseline.

---

## Blueprint 4: `GTPO-GRIFT-MS` (Mechanistically Shaped Looped RLVR with Gradient-Fingerprint & AWE Gates)

### 1. Novelty Classification vs. Prior Art
- **Established Prior Art:**
  - **Sequential OPD-then-RL** (`arXiv:2609.04108`) + **OPDVR** (`arXiv:2608.24696`) + **CEPO** (`arXiv:2605.19436`) + **GSPO / CISPO** (`arXiv:2507.18071`, `2506.13585`).
  - **AIC** (`arXiv:2611.10822`) & **TAPS** (`arXiv:2609.36653`): Learned RL halting schedules and online loop step-size adaptation.
  - **AWE** (`arXiv:2612.20932`): Accept-Weighted Error $\text{AWE} = \mathbb{E}[v(1 - \hat{q})]$ catching RLVR verifier–truth drift.
  - **GRIFT** (`arXiv:2604.16242`): Prompt-conditioned CoT gradient fingerprints detecting reward hacking (`>25%` gain over text monitors).
  - **Mechanistic Shaping** (`arXiv:2611.07071`) + **Flat BatchTopK Transcoders / Linear Probes** (`arXiv:2412.06410`, `2501.17148`, `2612.19345`): Reliance/Expression shaping cutting RL exploits from `100%` to `~2%` without Matryoshka hierarchy misalignment.
- **Net-New Formulation:**
  - `kaggle_opd_branch_drgrpo_gspo_chain_20261224.json` confirmed `joint_opd_rl` collapses (`val_L256`: `6.99225` vs `sft_base 4.96434`) while `seq_opd_then_drgrpo` improves (`4.94587`). Meanwhile, `train_stage3_rlvr.py`'s `verify_python_syntax` has a wide verifier–truth gap (`14_interp` §4.2).
  - **Hypothesis:** Coupling **Sequential OPDVR+CEPO $\to$ GSPO/CISPO** with **AIC learned loop-depth halting** ($K \in \{1..4\}$), gated online by an **AWE probe** and **pass-indexed GRIFT gradient fingerprints**, and regularized by **Reliance Shaping** on flat BatchTopK / linear shortcut probes, prevents reward hacking and `pass@k` inversion in looped-core RLVR.

### 2. Exact Mathematical Formulation & Equations
For prompt $q$, rollout $y$ generated with learned halting depth $K(q) \sim \pi_\theta(K \mid h^{(0)})$, and binary/rule verifier score $v(q, y) \in [0, 1]$:

1. **AWE + GRIFT Reward Gate (Suppresses Verifier–Truth Drift):**
   Compute online Accept-Weighted Error $\text{AWE}_b = \frac{1}{|B|}\sum_{i \in B} v_i (1 - \hat{q}_i)$ using a frozen sparse-label linear probe $\hat{q}_i = \sigma(w_q^\top \bar{h}^{(K)}_i)$. For accepted rollouts ($v_i = 1$), compute the compressed prompt-conditioned gradient fingerprint $f_i = \Pi_{\text{JL}} \nabla_{\theta_{\text{core}}} \log \pi_\theta(y_i \mid q)$ (Johnson-Lindenstrauss projection to $d_f = 256$). The shaped reward is:
   $$R_{\text{safe}}(q, y_i) = v_i - \lambda_{\text{GRIFT}} \cdot \text{sim}_{\cos}(f_i, \bar{f}_{\text{hack}}) - \lambda_{\text{MS}} \sum_{m \in \mathcal{F}_{\text{shortcut}}} \text{ReLU}(z_m(y_i) - \tau_m) - \beta_K K(q)$$
   where $z_m(y_i)$ are activations of linear/BatchTopK shortcut probes (e.g., boilerplate-comment / empty-AST features) and $\beta_K$ is the AIC compute-budget penalty.

2. **Sequential Two-Stage Objective (OPDVR+CEPO $\to$ GSPO/CISPO):**
   - **Stage 3A (Support Expansion):** Optimize `OPDVR` ReLU-gated token KL (`arXiv:2608.24696`) + `CEPO` contrastive accepted/rejected weighting (`arXiv:2605.19436`) with `Purified OPSD` PMI subtraction (`arXiv:2607.02234`) when Pass-3 acts as self-teacher.
   - **Stage 3B (Sharpening inside Support):** Optimize `trust_gated_gspo_cispo_loss` with `Dr. GRPO` unnormalized advantages $A_i = R_{\text{safe}}(q, y_i) - \mu_G$.

### 3. Complexity, Peak Memory & `sm_121` Hardware Fit
- **Overhead:** Linear probe $\hat{q}_i$ and BatchTopK shortcut probes add `< 0.5%` FLOPs. `GRIFT` fingerprint $f_i$ reuses the RL backward pass gradients over `PassAwareLoRALinear` adapters ($O(r(m+n))$ per layer, `< 2%` extra memory).
- **GB10 `sm_121` Fit:** Keeping `PassAwareLoRALinear` rank $r=16$ in BF16 and base `4.086B` weights in BF16/FP8 fits comfortably in `128 GB` unified memory alongside `kimina-lean-server` or `azr_selfplay_loop.py` CPU workers.

### 4. Failure Modes & Falsification / Kill Criteria
- **Failure Modes:** (1) Over-penalizing $f_i$ or $z_m$ suppresses legitimate novel reasoning trajectories (*over-refusal* of valid proofs). (2) Matryoshka transcoders, if used instead of flat BatchTopK/linear probes, suffer hierarchy misalignment (`14_interp` §2.2).
- **Kill Criteria:**
  1. On a controlled `CATCH`-style coding-RL testbed with intentional `verify_python_syntax` loopholes, hack rate exceeds `10%` after 500 RLVR steps (vs. `~2%` target from Mechanistic Shaping).
  2. `pass@16` on held-out `DeepScaleR` / `LiveCodeBench` drops relative to Stage-3A OPD baseline (`pass@k` inversion).
  3. Online `AWE` fails to correlate ($r < 0.5$) with human/execution-audited false-positive rate.

### 5. Minimal Kaggle T4 / TPU v5e / GB10 Experimental Protocol
- **Stage A (CPU / Kaggle T4):** Audit `verify_math_boxed` and `verify_python_syntax` on `500` archived Stage-3 rollouts to fit the sparse-label `AWE` linear probe $\hat{q}$ and `GRIFT` $\bar{f}_{\text{hack}}$ centroid.
- **Stage B (GB10 `sm_121`):** Run a 4-arm `300`-step RLVR ablation on `azr_selfplay_loop.py` + `DeepScaleR` (`K=1..3`): (1) `seq_opd_then_drgrpo` (baseline), (2) `+ GSPO/CISPO`, (3) `+ AIC halting`, (4) `+ GTPO-GRIFT-MS`. Log `pass@1`, `pass@8`, `AWE`, and loophole-exploit rate.

---

## Blueprint 5: `SparseLoCo-CGAD-HyperballSWA` (Error-Feedback, Staleness-Gated, Spherical WAN DiLoCo)

### 1. Novelty Classification vs. Prior Art
- **Established Prior Art:**
  - **MuLoCo** (`arXiv:2505.23725`) & **SparseLoCo** (`arXiv:2508.15706`): Muon inner optimizer + 97–99% Top-$k$ sparsification + 2-bit quantization + persistent local error feedback $e_k$.
  - **Decoupled DiLoCo + CGAD** (`arXiv:2604.21428`): Async quorum merging with staleness-gated outer decay $\sigma(\tau) = \gamma(\tau) e^{-\alpha \tau}$.
  - **Hyperball (`MuonH`) / HyperTransfer** (`arXiv:2606.16899`, `2609.07017`) & **WSM** (`arXiv:2507.17634`): Fixed Frobenius-norm sphere retraction and checkpoint merging.
  - **LC-mHC / GDHC** (`arXiv:2612.29156`, `2610.06653`): Bounding common-mode residual norm across depth.
- **Net-New Formulation:**
  - Dec 24 Kaggle pilot (`kaggle_winner_diloco_h400_hyperball_swa_20261224.json`) showed `mochi_hyperball_swa` beat `single_branch` (`4.86566` vs `4.94028`) and `linear_swa` (`4.86577`), whereas `diloco_h400_snr_sparseloco20` **regressed severely** (`5.83206`, `cos=0.9197`, `eta_snr=0.9581`)! Why? `diloco_merge.py` (`06_kernels` §4.2) compresses deltas statelessly without persistent worker-side error feedback $e_k$ and without staleness gating across heterogeneous workers.
  - **Hypothesis:** Pairing **SparseLoCo persistent CPU error feedback $e_k$** (98% Top-$k$ + 2-bit optimal-scale quantization) with **CGAD staleness-gated async merging** and **Hyperball Frobenius-sphere retraction** (applied strictly to scale-invariant `LC-mHC`-bounded 2D weight matrices) recovers full DiLoCo convergence at `2%` WAN bandwidth while preventing norm collapse across heterogeneous Kaggle T4 / TPU v5e / GB10 workers.

### 2. Exact Mathematical Formulation & Equations
For worker $k \in \{1, \dots, K\}$ running $H=400$ inner `HybridMuonAdamW` steps from anchor $\theta^{(t)}$ to $\theta_k^{(t+H)}$:

1. **Persistent Error-Feedback Sparse Compression (`SparseLoCo`):**
   Form pseudo-gradient $\Delta_k^{(t)} = \theta^{(t)} - \theta_k^{(t+H)}$ and accumulate into persistent CPU residual buffer $e_k^{(t)}$:
   $$u_k^{(t)} = \Delta_k^{(t)} + e_k^{(t)}, \qquad \hat{\Delta}_k^{(t)} = \mathcal{Q}_{2\text{-bit}}\!\left(\text{TopK}_{p=0.02}(u_k^{(t)})\right), \qquad e_k^{(t+1)} = u_k^{(t)} - \hat{\Delta}_k^{(t)}$$

2. **CGAD Staleness-Gated Async Outer Merge:**
   When worker $k$ arrives at global step $t$ with staleness $\tau_k = t - t_{\text{anchor}, k} \le \tau_{\text{cut}}$ and token count $N_k$:
   $$w_k = \frac{\sqrt{N_k}\, \sigma(\tau_k)}{\sum_{j \in \text{quorum}} \sqrt{N_j}\, \sigma(\tau_j)}, \qquad \sigma(\tau_k) = \gamma(\tau_k) e^{-\alpha \tau_k}, \qquad \bar{\Delta}^{(t)} = \sum_{k \in \text{quorum}} w_k \hat{\Delta}_k^{(t)}$$

3. **Hyperball Frobenius-Sphere Outer Retraction:**
   For each 2D `core_2d` matrix $W \in \mathbb{R}^{m \times n}$ with initial radius $r_W = \|W^{(0)}\|_F$ (stabilized by `LC-mHC` common-mode control), update via outer Nesterov/Adam step $U_W^{(t)}$ and retract onto the Frobenius sphere:
   $$W^{(t+1)} = r_W \cdot \frac{W^{(t)} - \eta_{\text{out}} U_W^{(t)}}{\|W^{(t)} - \eta_{\text{out}} U_W^{(t)}\|_F}$$
   Non-2D norms/embeddings/routers use standard linear CGAD updates without spherical retraction.

### 3. Complexity, Peak Memory & `sm_121` Hardware Fit
- **WAN Bandwidth:** `2%` Top-$k$ + `2-bit` quantization + `FP16` indices reduces `4.086B` outer sync payload from `~8.17 GB` (BF16) to **`~41 MB` per worker per `H=400` leg** (`~200x` reduction, `< 2 s` over standard `200 Mbps` WAN).
- **Host RAM:** Persistent CPU residual $e_k$ in `BF16` uses `~8.17 GB` host RAM per worker (fits in GB10 `128 GB` unified RAM and Colab/TPU host RAM). Zero extra GPU VRAM during inner steps.

### 4. Failure Modes & Falsification / Kill Criteria
- **Failure Modes:** (1) `e_k` grows unboundedly if $\eta_{\text{out}}$ is too small or Top-$k$ (`2%`) drops slow-moving router/norm coordinates. (2) Hyperball retraction on non-scale-invariant layers (e.g., `a_proj` or `Engram` embeddings) distorts magnitudes (`05_optimizers` §3.2).
- **Kill Criteria:**
  1. At `H=400` on `train_0013.bin`, `SparseLoCo-CGAD-HyperballSWA` (`2%` density) fails to beat `diloco_h400_snr_sparseloco20` (`5.83206`) and fails to stay within `+0.03` nats of `mochi_hyperball_swa` (`4.86566`).
  2. Pseudo-gradient cosine similarity `cos` across workers drops below `0.85` under simulated staleness $\tau \in \{0, 1, 2\}$.
  3. Residual norm $\|e_k\|_F$ grows monotonically $> 3\times \|\Delta_k\|_F$ over 5 outer rounds.

### 5. Minimal Kaggle T4 / TPU v5e / GB10 Experimental Protocol
- **Stage A (Kaggle T4 / CPU, `< 15 min`, `peak_mem < 1.5 GiB`):** Re-run the `kaggle_winner_diloco_h400_hyperball_swa_20261224` benchmark on `train_0013.bin` (`H=400`, `4` workers) comparing: (1) `mochi_hyperball_swa` (`4.86566`), (2) stateless `diloco_h400_snr_sparseloco20` (`5.83206`), (3) `SparseLoCo-CGAD-HyperballSWA` ($\tau \in \{0, 1, 2\}$), (4) `SparseLoCo` without Hyperball retraction.
- **Stage B (TPU v5e-8 + GB10 Async Test):** Run `run_colab_diloco_direct.py` + `diloco_merge.py` with persistent `e_k` across `H=400` legs and verify `val_L256` parity and `< 50 MB` WAN payload.
