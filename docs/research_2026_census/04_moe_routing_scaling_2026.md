# Sparse Mixture-of-Experts, Routing, Balancing, and Expert Parallelism: 2026 Research Census

**Cutoff Date:** 2026-12-24  
**Scope:** December 2025 – December 24, 2026 (+ key 2024–2025 precursors)  
**Epistemic Tags:** `[VERIFIED]` (directly observed in arXiv API, web search, or Aurelius repo files), `[INFERRED]` (derived from verified mechanisms or equations), `[UNVERIFIED/OPEN]` (unconfirmed externally or open research gap).

---

## 1. Verified Timeline (Dec 2025 – Dec 2026 + Key Precursors)

### Key 2024–2025 Precursors
- **2024-01** `[VERIFIED]` **DeepSeekMoE** (`arXiv:2401.06066`): Introduced fine-grained expert segmentation and always-on shared experts to isolate common knowledge from routed specialization.
- **2024-02** `[VERIFIED]` **HyperMoE** (`arXiv:2402.12656`): Proposed hypernetwork-generated supplementary modules transferring knowledge from unselected experts without increasing active routing count.
- **2024-07** `[VERIFIED]` **PEER** (`arXiv:2407.04153`, Google DeepMind): Scaled MoE to over 1M tiny experts via product-key nearest-neighbor retrieval.
- **2024-08** `[VERIFIED]` **MoExtend** (`arXiv:2408.03511`, ACL): Modality/task extension by freezing the backbone and inserting new experts at high router-shift layers (~6x faster tuning).
- **2024-08 / 2024-12** `[VERIFIED]` **Aux-Loss-Free Load Balancing (ALF-LB)** (`arXiv:2408.15664`) & **DeepSeek-V3** (`arXiv:2412.19437`): Replaced auxiliary load-balancing loss with dynamic per-expert bias updates (`b_i <- b_i + u * sign(target - load_i)`), eliminating gradient interference.
- **2025-02** `[VERIFIED]` **Upcycling Scaling Laws** (`arXiv:2502.03009`, ICML 2025) & **Drop-Upcycling** (`arXiv:2502.19261`, ICLR 2025): Formalized dense-to-MoE upcycling limits and showed partial expert re-initialization accelerates long-horizon specialization.
- **2025-03 / 2025-07** `[VERIFIED]` **DeRS** (`arXiv:2503.01359`, CVPR 2025) & **Innovator** (`arXiv:2507.18671`): Decomposed upcycled experts into shared bases + sparse/low-rank deltas (DeRS) and fine-grained domain upcycling (Qwen2.5-7B -> 53.3B-A13.3B).
- **2025-05** `[VERIFIED]` **Qwen3 Technical Report** (`arXiv:2505.09388`): Adopted 128 fine-grained experts with top-8 routing (`Qwen3-30B-A3B`, `Qwen3-235B-A22B`) and *explicitly excluded* shared experts, relying on global-batch load-balancing loss.
- **2025-06** `[VERIFIED]` **Latent Prototype Routing** (`arXiv:2506.21328`): Formulated routing as latent-space prototype clustering for near-perfect balance.

### Dec 2025 – Dec 2026 Frontier
- **2025-12-03** `[VERIFIED]` **ALF-LB Theoretical Framework** (`arXiv:2512.03915`, Han & Zhong, NeurIPS 2025 MLxOR Workshop): Recast DeepSeek ALF-LB as a primal-dual assignment solver with a single-shot constant-time update and `O(log T)` expected regret bound.
- **2025-12-16** `[VERIFIED]` **DTop-p MoE** (`arXiv:2512.13996`, v3 updated `2026-06-01`, ICML 2026): Replaced fixed top-k with nucleus top-p routing governed by a Proportional-Integral (PI) controller and dynamic routing normalization to hold a global compute budget.
- **2025-12-16** `[VERIFIED]` **SonicMoE** (`arXiv:2512.14080`, v2 updated `2026-03-26`, Dao-AILab): Introduced IO-aware MoE kernels and tile-aware token rounding to eliminate tensor-core padding waste in fine-grained MoEs.
- **2026-01-26** `[VERIFIED]` **LatentMoE** (`arXiv:2601.18089`, NVIDIA): Computed router scores on full hidden dimension `d` while dispatching and executing experts in compressed latent space `l = d / alpha`, deployed in Nemotron-3 Super/Ultra.
- **2026-02-04** `[VERIFIED]` **Multi-Head LatentMoE & Head Parallel** (`arXiv:2602.04870`, ASU): Paired multi-head latent projection with deterministic Head Parallelism to cut Expert Parallel (EP) all-to-all scaling bottlenecks.
- **2026-02** `[VERIFIED]` **Quantile Balancing (QB)** (Jianlin Su, *MoE Tour*, `kexue.fm`): Formulated expert biases as congestion prices in an optimal assignment dual, computed from raw logit quantiles without auxiliary-loss hyperparameters.
- **2026-02-19** `[VERIFIED]` **Arcee Trinity Large & SMEBU** (`arXiv:2602.17004`, Arcee AI / Prime Intellect / DatologyAI): Released 400B-A13B (`Trinity Large`), 26B-A3B (`Mini`), and 6B-A1B (`Nano`); introduced **SMEBU** (Soft-clamped Momentum Expert Bias Updates) with Muon for zero-spike training up to 17T tokens.
- **2026-04** `[VERIFIED]` **Expert Upcycling** (`arXiv:2604.19835`): Formalized progressive MoE capacity expansion during continued pre-training via gradient-utility-weighted non-uniform expert duplication.
- **2026-05** `[VERIFIED]` **BEAM** (`arXiv:2605.14438`): Added a lightweight STE-trained binary mask router over top-k candidates, cutting MoE FLOPs by up to 85% and achieving up to 2.5x decoding speedup in vLLM.
- **2026-09** `[VERIFIED]` **Exact Quantile Balancing (EQB) & Load-Error Injection (LEI)** (`arXiv:2609.28053`, Aleph Alpha, *Bienenelfe 1* 78B-A3.5B): Computed exact global-batch BF16 quantiles across all ranks (fixing rank-local QB approximation) and injected microbatch load residuals into router gradients.
- **2026-09** `[VERIFIED]` **TopoEP** (`arXiv:2609.35481`): Replaced CPU-side EPLB with a deterministic GPU-native two-stage solver (inter-node then intra-node), boosting 32x H800 Megatron-LM throughput by 6.2%–11.4%.
- **2026-10** `[VERIFIED]` **Multi-View Latent MoE** (`arXiv:2610.40577`, Baidu ERNIE Team): Coupled multiple independently initialized sigmoid routers with `K` learned latent views, gaining +1.18 pts across 9 tasks on 10B-A1B (708B tokens) at identical active FLOPs/all-to-all volume.
- **2026-11-17** `[VERIFIED]` **Marin "Mochi" 535B-A23B** (Open Athena, 57 pre-training checkpoints on Hugging Face): Trained 535.3B total / 22.8B active Normalized LatentMoE over 18T tokens on GB200s using Top-k Quantile Balancing on raw logits.
- **2025–2026** `[VERIFIED]` **DeepEP V1 -> V2 & DeepGEMM** (DeepSeek): Refactored DeepEP from NVSHMEM (up to 24 SMs for dispatch/combine) to NCCL Gin + DeepJIT communication kernels, cutting SM overhead to 4–6 SMs.

---

## 2. Deep Mechanism Archaeology

### 2.1 Load-Balancing Dynamics: ALF-LB, SMEBU, Quantile Balancing & EQB/LEI
- **Primal-Dual View of ALF-LB** `[VERIFIED]`: `arXiv:2512.03915` proves that DeepSeek's bias rule (`b_i` updated by sign of load error) acts as dual gradient ascent on congestion prices for the token-to-expert assignment Lagrangian, yielding `O(log T)` online regret without polluting primary task gradients.
- **SMEBU (`arXiv:2602.17004` + Aurelius adaptation)** `[VERIFIED]`: Raw sign updates oscillate under high sparsity (e.g., 400B-A13B). SMEBU replaces sign steps with momentum-smoothed, `tanh`-soft-clamped relative error updates:
  - Velocity: `v_i <- beta * v_i + (1 - beta) * tanh(gamma * (p_target - load_i) / p_target)`
  - Bias update: `b_i <- clamp(b_i + eta * v_i, -B_max, B_max)` followed by zero-mean centering (`b <- b - mean(b)`).
- **Quantile Balancing (QB) & EQB (`arXiv:2609.28053`)** `[VERIFIED]`: Instead of iterative bias stepping, QB sets each expert's bias directly from the empirical quantile of routing margins/logits so global token counts match capacity in one step. Standard distributed QB averages rank-local quantiles, introducing skew; EQB computes exact global-batch BF16 quantiles across all ranks with negligible overhead. LEI pairs EQB with microbatch-level gradient injection to prevent intra-step stragglers.

### 2.2 Latent MoE, Multi-View Latent MoE, PEER & Hypernetworks
- **LatentMoE (`arXiv:2601.18089`)** `[VERIFIED]`: Projects hidden states `x in R^d` to `z = x W_down in R^l` (`l = d / alpha`) before EP all-to-all dispatch. Routing logits still use full `d` to preserve discrimination. Communication volume and expert weight HBM reads shrink by `alpha`, allowing higher `n_experts` and `top_k` at fixed hardware cost (deployed in Nemotron-3 Super/Ultra).
- **Multi-Head LatentMoE & Head Parallel (`arXiv:2602.04870`)** `[VERIFIED]`: Replaces standard EP all-to-all (whose communication grows linearly with active experts) with Head Parallelism over multi-head latent projections for deterministic, communication-efficient training.
- **Multi-View Latent MoE (`arXiv:2610.40577`)** `[VERIFIED]`: Addresses weak single-router alignment in middle/deep layers (where single-router scores correlate poorly with oracle expert utility). Multiple sigmoid routers `r_1..r_K` select experts and blend `K` latent views into one expert input `v_i`, executing *one* forward pass per selected expert (+1.18 pts across 9 tasks on 10B-A1B, 708B tokens).
- **PEER (`arXiv:2407.04153`)** `[VERIFIED]`: Overcomes `O(N)` router matrix scaling by factorizing expert keys as Cartesian product keys `(k_1, k_2)` of size `sqrt(N)`, enabling retrieval over 1M+ single-neuron-scale experts with `O(sqrt(N))` routing cost.
- **HyperMoE (`arXiv:2402.12656`) vs. BiHyperMoE (Aurelius)** `[VERIFIED]`: HyperMoE generates supplementary modules from unselected experts via a hypernetwork. In Aurelius (`aurelius_zero/failure_rescue_inventions_v5.py` L273–309), pure 4-layer HyperMoE suffered collapse; `BiHyperMoE` fixes this via orthonormal basis diversity regularization (`||normalize(B) normalize(B)^T - I||_F^2`) plus dual low-rank per-expert adapters (`W_e = sum_b c_{e,b} B_b + (u_e * sigma_e) @ v_e`).

### 2.3 Dynamic Routing, Upcycling & Z-Loss Interaction
- **DTop-p MoE (`arXiv:2512.13996`)** `[VERIFIED]`: Selects minimal experts whose cumulative normalized probability reaches threshold `p_t`. A PI controller adjusts `p_t` per batch to track target average active experts `k_target`, avoiding OOM/FLOP spikes of fixed `p`, paired with dynamic routing normalization across layers.
- **Router Z-Loss Conflict** `[VERIFIED]`: DTop-p ablations (`arXiv:2512.13996`) show that large router z-loss (`logsumexp(logits)^2`) flattens router probabilities, artificially inflating cumulative mass, driving `p_t` down, and harming expert specialization.
- **BEAM (`arXiv:2605.14438`)** `[VERIFIED]`: Decouples selection (primary router) from pruning (binary STE mask router over top-k candidates with sparsity regularization), cutting MoE FLOPs up to 85% and delivering 2.5x decoding / 1.4x throughput in vLLM while retaining >98% baseline accuracy.
- **MoExtend (`arXiv:2408.03511`) & Expert Upcycling (`arXiv:2604.19835`)** `[VERIFIED]`: MoExtend inserts new experts only at layers with high router distribution shift (~6x faster adaptation). `Drop-Upcycling` (`arXiv:2502.19261`) re-initializes a fraction of cloned weights to restore diversity, `DeRS` (`arXiv:2503.01359`) factorizes experts into shared base + low-rank deltas, and `Expert Upcycling` (`arXiv:2604.19835`) uses gradient importance scores for non-uniform duplication during continued pre-training.

### 2.4 EP All-to-All & Grouped GEMM Kernels
- **Tile-Aware Token Rounding (`SonicMoE`, `arXiv:2512.14080`)** `[VERIFIED]`: Fine-grained experts shrink per-expert token counts `M_e`, causing severe tensor-core tile underfill and padding waste. SonicMoE rounds token assignments to hardware tile boundaries and overlaps memory I/O with compute in forward and backward passes.
- **DeepEP V2 + TopoEP (`arXiv:2609.35481`)** `[VERIFIED]`: DeepEP V2 cuts communication SM occupancy from 24 SMs (NVSHMEM) to 4–6 SMs (NCCL Gin + DeepJIT) and pairs with DeepGEMM FP8/FP4 kernels. TopoEP eliminates CPU-host syncs in EPLB by computing deterministic inter-node/intra-node hot-expert replication plans directly on GPU, improving 32x H800 Megatron-LM throughput by 6.2%–11.4%.

### 2.5 Memory, FLOP & Ablation Profiles
- **LatentMoE vs. Standard MoE (`arXiv:2601.18089`)** `[VERIFIED]`: Compressing routed activations by factor `alpha` cuts both EP all-to-all bytes and expert HBM weight reads by `alpha`, shifting the accuracy-per-FLOP and accuracy-per-parameter Pareto frontier upward without increasing inference latency.
- **EQB + LEI Ablations (`arXiv:2609.28053`)** `[VERIFIED]`: On *Bienenelfe 1* (78B-A3.5B), EQB removes rank-local quantile estimation error with negligible all-gather overhead, while LEI restores microbatch-level load balance at quality parity with or better than GShard auxiliary loss.
- **Shared vs. No-Shared Experts (`arXiv:2401.06066` vs. `arXiv:2505.09388`)** `[VERIFIED]`: DeepSeekMoE/V3 isolate common representations in always-on shared experts; Qwen3-MoE (128 experts, top-8) removes shared experts entirely and relies on global-batch auxiliary loss, showing shared experts are a design trade-off rather than a universal requirement.
- **DTop-p PI Controller Ablations (`arXiv:2512.13996`)** `[VERIFIED]`: PI feedback on cumulative probability threshold `p_t` stabilizes global active expert count `k_target` across pre-training, whereas static `p` drifts into OOM or expert under-activation.
- **Multi-View Latent MoE Ablations (`arXiv:2610.40577`)** `[VERIFIED]`: Multi-Router alone yields +0.60 pts and +8.1% global rank correlation (~58% in worst middle/deep layers); adding Multi-View input mixing lifts total gain to +1.18 pts across 9 tasks at zero extra expert FLOPs or EP communication.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

- **Single-Router Misalignment in Deep Layers** `[VERIFIED]`: `arXiv:2610.40577` demonstrates that standard single-router score rankings correlate poorly with empirical expert utility in middle/deep transformer layers; Multi-Router alone improves rank correlation by 8.1% globally (~58% in worst layers).
- **Naive Top-p Pre-Training Instability** `[VERIFIED]`: Fixed-threshold Top-p routing causes wild active-parameter fluctuations, OOM failures, and extreme sensitivity to `p` (`arXiv:2512.13996`).
- **Global Balance != Microbatch Balance** `[VERIFIED]`: `arXiv:2609.28053` shows that global-step balance (ALF-LB / QB) still leaves microbatch-level skew that stalls EP ranks, motivating LEI.
- **Shared Experts Are Not Universally Optimal** `[VERIFIED]`: While DeepSeekMoE/V3 use shared experts, Qwen3-MoE (`arXiv:2505.09388`) explicitly removed them in favor of pure 128-expert top-8 routing.
- **Upcycling Long-Horizon Plateau** `[VERIFIED]`: Standard dense-to-MoE upcycling starts ahead of from-scratch MoE training but exhibits slower long-term scaling unless partial re-initialization (`Drop-Upcycling`, `arXiv:2502.19261`) or utility-guided expansion (`arXiv:2604.19835`) is used.
- **Aurelius Kaggle Dec 24 Empirical Falsifications** `[VERIFIED]` (`docs/research_2026_census/KAGGLE_DEC24_MARIN_MOCHI_RESULTS.md`):
  - `mochi_latent_quantile_moe` degraded validation loss vs `base_moe` (`val_L512`: `5.21121` vs `5.09805`) on `train_0013.bin` despite higher throughput (`21,043.8` vs `20,328.4 tok/s`).
  - `phantom_k2` degraded `val_L512` vs `full_k2` (`5.16732` vs `4.99841`) even though throughput rose (`78,978.9` vs `57,686.5 tok/s`).
- **Nomenclature Reality Check** `[VERIFIED]`: `"expert equinorm"` / `"EquiNorm"` and `"BiHyperMoE"` have *no* matching primary 2025–2026 arXiv papers under those exact names; `BiHyperMoE` is an Aurelius-internal architecture (`failure_rescue_inventions_v5.py`), and `EquiMoE` is a distinct OpenReview load-balancing-by-construction method.
- **Open Research Gaps** `[UNVERIFIED/OPEN]`:
  - Whether Quantile Balancing (`QB`/`EQB`) outperforms SMEBU under hierarchical parent-child split upcycling (`23 -> 28` experts) remains unbenchmarked at 4B-A1B scale.
  - Head Parallel (`arXiv:2602.04870`) vs. DeepEP V2 (`NCCL Gin`) crossover point on single-node GB10/GB200 NVLink topologies is unverified.
  - Long-horizon interaction between `BiHyperMoE` Gram diversity loss and Muon orthogonalization beyond short Kaggle runs remains open.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

### 4.1 `AuxFreeSparseMoE` (`aurelius_zero/train_4b_a1b.py` L833–1095)
- **Current State** `[VERIFIED]`: Implements DeepSeek-style ALF-LB (`router_bias`), optional `router_ss_aste` (capped `10*tanh(logits/10)` + sigmoid), `router_z_loss`, `moe_dynamic_top_p` PI-like threshold update (`dyn_p_thresh`, step `0.02`), `loop_sparse_moe_frac`, `skip_expert_tau`, and `F.grouped_mm` (SM >= 9.0) with a fallback Python expert loop (`L985–1002`).
- **Transfer Opportunities**:
  1. **Z-Loss Caution with `moe_dynamic_top_p`** `[INFERRED]`: Per `arXiv:2512.13996`, disable or aggressively down-weight `router_z_loss` when `moe_dynamic_top_p > 0.0` to prevent probability flattening from collapsing `dyn_p_thresh`.
  2. **Unified `F.grouped_mm` + Tile-Aware Padding** `[VERIFIED]` / `[INFERRED]`: Repo audits (`research/constrained_10x/scouts/scout_06_gb10_kernels_quant_mfu_optimization.md`) already flag the Python expert loop (`L985–1002`) as capping GB10 MFU at ~13.84% (`17.30 TFLOP/s`). Adopting SonicMoE-style tile-aligned padding (`arXiv:2512.14080`) in `F.grouped_mm` / `_scaled_grouped_mm` avoids tensor-core underfill on 28 fine-grained experts.
  3. **BEAM-Style Dynamic Pruning** `[INFERRED]`: Replacing or augmenting static `skip_expert_tau` (`L919–921`) with a lightweight STE binary mask (`BEAM`, `arXiv:2605.14438`) can yield token-adaptive FLOP savings during inference without retraining the primary router.

### 4.2 28 Experts / 23 Parent Hierarchical Split (`train_4b_a1b.py` L837–841, L926–938)
- **Current State** `[VERIFIED]`: Upcycles 23 Stage-1 parent experts to 28 Stage-2 experts (`n_extra = 5`, `top_k = 1` required) by splitting overloaded parent experts along `split_axis` at `split_cut` into `split_child`.
- **Transfer Opportunities**:
  1. **Capacity-Weighted Target Load** `[VERIFIED]`: Standard `1/n_parent` target over-penalizes split parents (which hold 2x capacity). `apply_leg2_wave_b_patch.py` (`L96–103`) already implements `cap` weighting (`cap[p_id] += 1` per child) and finite `split_cut` guards.
  2. **Drop-Upcycling / Expert Upcycling** `[INFERRED]`: When initializing `split_child` (`n_extra = 5`), partial weight re-initialization (`arXiv:2502.19261`) or gradient-importance selection (`arXiv:2604.19835`) can break parent-child symmetry faster than pure cloning.

### 4.3 SMEBU (`apply_leg2_wave_b_patch.py` L85–109)
- **Current State** `[VERIFIED]`: Wave-B patch upgrades `update_router_bias` from `sign((1/n_parent) - load)` to Capacity-Weighted Relative-Error Arcee SMEBU (`0.9 * vel + 0.1 * tanh(2 * rel_err)`, clamped to `[-1, 1]` and centered).
- **Transfer Opportunities**:
  1. **EQB Cross-Check** `[INFERRED]`: If distributed multi-node EP is added later, pair SMEBU with EQB (`arXiv:2609.28053`) exact global quantiles or LEI microbatch gradient injection to prevent rank-local skew.

### 4.4 `BiHyperMoE` (`failure_rescue_inventions_v5.py` L273–309 & Kaggle Dec 24)
- **Current State** `[VERIFIED]`: `BiHyperMoE` combines orthonormal shared bases (`b1`, `b2` with Gram diversity loss) and dual low-rank per-expert adapters (`u * sigma @ v`). On Kaggle Dec 24 (`KAGGLE_DEC24_MARIN_MOCHI_RESULTS.md`), `bihyper_lcmhc` beat `base_gdn_moe` on `train_0025.bin` (`val_L512`: `3.90673` vs `3.91399`; `tok_per_s`: `19,918.1` vs `11,544.3`).
- **Transfer Opportunities**:
  1. **Multi-View Router Conditioning** `[INFERRED]`: Integrating `Multi-View Latent MoE` (`arXiv:2610.40577`) sigmoid multi-routers to modulate `BiHyperMoE` basis coefficients `coef1/coef2` could improve deep-layer expert alignment without adding expert forward passes.
  2. **DeRS / Basis Compression** `[INFERRED]`: `BiHyperMoE`'s basis + low-rank adapter structure mirrors `DeRS` (`arXiv:2503.01359`), making it directly compatible with upcycled checkpoint compression.

---

## 5. Verified Source Table

| Work / Artifact | URL | Date | Type | License |
| :--- | :--- | :--- | :--- | :--- |
| DeepSeekMoE | https://arxiv.org/abs/2401.06066 | 2024-01 | Paper | arXiv non-exclusive |
| HyperMoE | https://arxiv.org/abs/2402.12656 | 2024-02 | Paper | arXiv non-exclusive |
| PEER | https://arxiv.org/abs/2407.04153 | 2024-07 | Paper | arXiv non-exclusive |
| MoExtend | https://arxiv.org/abs/2408.03511 | 2024-08 | Paper (ACL) | arXiv non-exclusive |
| Aux-Loss-Free LB | https://arxiv.org/abs/2408.15664 | 2024-08 | Paper | arXiv non-exclusive |
| DeepSeek-V3 | https://arxiv.org/abs/2412.19437 | 2024-12 | Tech Report + Model | MIT (code) / DeepSeek Model License (weights) |
| Upcycling Scaling Laws | https://arxiv.org/abs/2502.03009 | 2025-02 | Paper (ICML 2025) | arXiv non-exclusive |
| Drop-Upcycling | https://arxiv.org/abs/2502.19261 | 2025-02 | Paper (ICLR 2025) | arXiv non-exclusive |
| DeRS | https://arxiv.org/abs/2503.01359 | 2025-03 | Paper (CVPR 2025) | arXiv non-exclusive |
| Qwen3 Tech Report | https://arxiv.org/abs/2505.09388 | 2025-05 | Tech Report | arXiv non-exclusive |
| Latent Prototype Routing | https://arxiv.org/abs/2506.21328 | 2025-06 | Paper | arXiv non-exclusive |
| Innovator (MoE Upcycling) | https://arxiv.org/abs/2507.18671 | 2025-07 | Paper | arXiv non-exclusive |
| ALF-LB Theory (Han & Zhong) | https://arxiv.org/abs/2512.03915 | 2025-12 | Paper (NeurIPS WS) | arXiv non-exclusive |
| DTop-p MoE | https://arxiv.org/abs/2512.13996 | 2025-12 / 2026-06 | Paper (ICML 2026) | arXiv non-exclusive |
| SonicMoE | https://arxiv.org/abs/2512.14080 | 2025-12 / 2026-03 | Paper + Repo | Apache 2.0 (repo: `Dao-AILab/sonic-moe`) |
| DeepEP & DeepGEMM | https://github.com/deepseek-ai/DeepEP | 2025–2026 | Kernel Libraries | MIT |
| LatentMoE (NVIDIA) | https://arxiv.org/abs/2601.18089 | 2026-01 | Paper | arXiv non-exclusive |
| Multi-Head LatentMoE | https://arxiv.org/abs/2602.04870 | 2026-02 | Paper | arXiv non-exclusive |
| Quantile Balancing (J. Su) | https://kexue.fm | 2026-02 | Tech Blog Series | Blog / Open |
| Arcee Trinity Large (SMEBU) | https://arxiv.org/abs/2602.17004 | 2026-02 | Tech Report + Weights | Apache 2.0 (Preview/Thinking) / OpenMDW-1.1 (Base) |
| Expert Upcycling | https://arxiv.org/abs/2604.19835 | 2026-04 | Paper | arXiv non-exclusive |
| BEAM | https://arxiv.org/abs/2605.14438 | 2026-05 | Paper + CUDA Kernels | arXiv non-exclusive |
| EQB & LEI (Aleph Alpha) | https://arxiv.org/abs/2609.28053 | 2026-09 | Paper | arXiv non-exclusive |
| TopoEP | https://arxiv.org/abs/2609.35481 | 2026-09 | Paper | arXiv non-exclusive |
| Multi-View Latent MoE | https://arxiv.org/abs/2610.40577 | 2026-10 | Paper | arXiv non-exclusive |
| Marin "Mochi" 535B-A23B | https://openathena.ai | 2026-11-17 | Model + Checkpoints | OpenMDW 1.1 |
