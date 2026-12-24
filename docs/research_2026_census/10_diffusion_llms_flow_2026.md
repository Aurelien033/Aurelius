# 2026 Research Census: Diffusion Language Models, Block Diffusion & Discrete Flow Matching

**Scope:** Verified census from December 2025 through December 24, 2026, with key 2025 precursors.
**Epistemic Tags:** Every substantive claim carries `[VERIFIED]`, `[INFERRED]`, or `[UNVERIFIED/OPEN]`.

---

## 1. Verified Timeline (Dec 2025 – Dec 2026 + Key 2025 Precursors)

### Key 2025 Precursors (Foundational Baselines)
- **2024-07 / NeurIPS 2024** — **Discrete Flow Matching (DFM)** (`arXiv:2407.15595`, `facebookresearch/flow_matching`): Introduces continuous-time Markov chain (CTMC) discrete flows up to 1.7B parameters on HumanEval/MBPP `[VERIFIED]`.
- **2025-02** — **LLaDA-8B** (`arXiv:2502.09992`, `ML-GSAI/LLaDA`): Masked dLLM trained from scratch matches LLaMA-3 8B baselines and mitigates the reversal curse `[VERIFIED]`.
- **2025-03 / ICLR 2025 Oral** — **BD3-LMs (Block Diffusion)** (`arXiv:2503.09573`, `kuleshov-group/bd3lms`): Partition sequences into blocks with AR inter-block causality and intra-block discrete diffusion `[VERIFIED]`.
- **2025-04** — **d1 / diffu-GRPO** (`arXiv:2504.12216`, `dllm-reasoning/d1`): Masked SFT plus critic-free `diffu-GRPO` RLVR pipeline for LLaDA-8B on GSM8K, MATH500, Countdown, and Sudoku `[VERIFIED]`.
- **2025-05** — **Gemini Diffusion** (Google DeepMind, May 20, 2025): Experimental text diffusion demo exceeding 1,400 tok/s sampling speed with ~0.84 s initial overhead `[VERIFIED]`.
- **2025-05** — **LLaDA 1.5** (`arXiv:2505.19223`): Introduces Variance-Reduced Preference Optimization (VRPO) with antithetic sampling over ELBO approximations `[VERIFIED]`.
- **2025-05 to 2025-06** — **First-Wave dLLM KV Caches**: `dKV-Cache` (`arXiv:2505.15781`, 2x–10x speedup), `Fast-dLLM` (`arXiv:2505.22618`, up to 27.6x throughput on LLaDA/Dream), and `dLLM-Cache` (`arXiv:2506.06295`, up to 9.1x FLOPs reduction) `[VERIFIED]`.
- **2025-06** — **Inception Mercury** (`arXiv:2506.17298`): Commercial dLLM; Artificial Analysis measures 1,109 tok/s (Mini) and 737 tok/s (Small) on H100 `[VERIFIED]`.
- **2025-08** — **ByteDance Seed Diffusion Preview** (`arXiv:2508.02193`): Two-stage curriculum + constrained-order + on-policy diffusion reaches 2,146 tok/s on H20 GPUs (5.4x vs AR) for code `[VERIFIED]`.
- **2025-08** — **Dream-7B** (`arXiv:2508.15487`, `DreamLM/Dream`): AR-initialized 7B dLLM matching 7B–8B AR baselines with strong planning on Sudoku and Countdown `[VERIFIED]`.
- **2025-09** — **LLaDA-MoE-7B-A1B** (`arXiv:2509.24389`): MoE masked dLLM (~20T tokens, ~1.4B active) matching larger dense dLLMs `[VERIFIED]`.
- **2025-09** — **Fast-dLLM v2** (`arXiv:2509.26328`, NVlabs): Adapts Qwen2.5 into block diffusion in ~1B tokens (500x less than Dream) with hierarchical caching and up to 2.5x AR speedup `[VERIFIED]`.
- **2025-09** — **FS-DFM** (`arXiv:2509.20624`, `apple/ml-fs-dfm`, ICLR 2026): Step-budget-conditioned DFM achieves 1,024-step perplexity parity in 8 steps (128x speedup) `[VERIFIED]`.
- **2025-09 to 2025-10** — **RLVR & Hybrid Precursors**: `Dream-Coder 7B` (`arXiv:2509.01142`), `TraDo` (`arXiv:2509.06949`, TraceRL), `SDAR` (`arXiv:2510.06303`), `Elastic-Cache` (`arXiv:2510.14973`), `Rainbow Padding` (`arXiv:2510.03680`), and `dLLM-Var` (`arXiv:2510.24605`) `[VERIFIED]`.

### Verified Census Window (December 2025 – December 24, 2026)
- **2025-12** — **LLaDA2.0** (`arXiv:2512.15745`, `inclusionAI/LLaDA2.X`): Converts pretrained AR MoEs via a 3-phase block-level WSD scheme into **LLaDA2.0-mini (16B)** and **LLaDA2.0-flash (100B)** `[VERIFIED]`.
- **2026-02** — **DFlash** (`arXiv:2602.06036`, `z-lab/dflash`): Replaces AR speculative drafters with a target-conditioned block-diffusion drafter; delivers >6x lossless speedup and up to 2.5x over EAGLE-3, integrated in vLLM/SGLang `[VERIFIED]`.
- **2026-02** — **LLaDA2.1** (`arXiv:2602.08676`): Speeds up text diffusion via token-editing trajectories `[VERIFIED]`.
- **2026-Q1** — **Inception Mercury 2** (Early 2026): Commercial reasoning dLLM with 128K context, <300 ms TTFT, and >1,000 tok/s `[VERIFIED]`.
- **2026-04** — **LLaDA2.0-Uni** (`arXiv:2604.20796`): Integrates SigLIP-VQ discrete semantic tokens with a diffusion decoder for multimodal tasks `[VERIFIED]`.
- **2026-06** — **BiCache** (`arXiv:2606.07571`): Solves shared prefix KV caching under bidirectional attention `[VERIFIED]`.
- **2026-08** — **DiffusionGemma** (`arXiv:2608.00146`, Google DeepMind): Open-weight MoE discrete dLLM built on Gemma, refining token blocks at thousands of tok/s `[VERIFIED]`.
- **2026-10** — **Inception Mercury 3** (October 2026): Scaled >40x over initial releases, supporting 1.0M context while maintaining >1,000 tok/s `[VERIFIED]`.
- **2026-10** — **dLLM-KVQ** (`arXiv:2610.39853`): KV-cache quantization tailored to iterative masked decoding trajectories `[VERIFIED]`.
- **2026-11** — **D3D** (`arXiv:2611.06425`, `fudan-generative-vision/D3D`): Decoupled standalone diffusion drafter removes inter-round target hidden-state dependency for asynchronous speculative decoding, reaching 5.00x (Qwen3-8B) and 5.71x (Qwen3-32B) average speedup (7.48x on GSM8K) `[VERIFIED]`.

---

## 2. Deep Mechanism Archaeology

### 2.1 Absorbing-State Masked Diffusion & Discrete Flow Matching
1. **Absorbing-State ELBO:** Masked dLLMs (LLaDA, BD3-LMs, Dream) corrupt clean sequence $x_0 \in \mathcal{V}^L$ into $x_t$ by independently masking tokens with probability $\alpha_t \in [0,1]$ (`[MASK]` absorbing state) `[VERIFIED]`. The continuous-time ELBO reduces to a time-weighted cross-entropy over masked positions:
   $$\mathcal{L}_{\text{ELBO}} = -\int_0^1 w(t)\, \mathbb{E}_{q(x_t|x_0)}\!\left[\sum_{i : x_t^i = \text{[MASK]}} \log p_\theta(x_0^i \mid x_t)\right] dt$$
   where $w(t) = \frac{\alpha'_t}{1-\alpha_t}$ for standard continuous-time absorbing diffusion `[VERIFIED]`.
   - **Variance Reduction in BD3-LMs (`arXiv:2503.09573`):** Standard ELBO estimators suffer from high Monte Carlo variance across random mask ratios $t$. BD3-LMs introduce gradient variance estimators and data-driven noise schedules tailored to block-level masking `[VERIFIED]`.
2. **Discrete Flow Matching (CTMC):** DFM (`arXiv:2407.15595`) generalizes probability paths $p_t(x)$ via Continuous-Time Markov Chains with transition rate $u_t(x, z)$ `[VERIFIED]`.
   - **Few-Step Conditioning (`FS-DFM`, `arXiv:2509.20624`):** Conditions the rate network on the target step budget $N$ directly so 8-step trajectories match 1,024-step perplexity on 1,024-token generation (128x speedup) `[VERIFIED]`.
   - **Exact Guidance (`arXiv:2509.21912`):** Replaces noisy first-order approximations with the exact guided transition rate, requiring only one forward pass per sampling step `[VERIFIED]`.
   - **Two-Stage Curriculum & On-Policy Editing (`Seed Diffusion`, `arXiv:2508.02193`):** Combines Two-Stage Curriculum Learning (TSC, moving from mask filling to edit-based generation), Constrained-Order Training, and On-Policy Diffusion Learning to reach 2,146 tok/s on H20 GPUs `[VERIFIED]`.

### 2.2 Block-Causal Attention & AR-to-dLLM Conversion
Full-sequence bidirectional attention prevents standard KV caching and forces a fixed canvas length `[VERIFIED]`. **BD3-LMs** (`arXiv:2503.09573`), **SDAR** (`arXiv:2510.06303`), **Fast-dLLM v2** (`arXiv:2509.26328`), and **LLaDA2.0** (`arXiv:2512.15745`) partition sequences into contiguous blocks of size $B$:
- **Inter-block causal:** Tokens in block $b$ attend causally to clean tokens in blocks $< b$, preserving prefix KV cache reuse `[VERIFIED]`.
- **Intra-block bidirectional:** Tokens inside block $b$ use full bidirectional attention across the $B$ positions during $S$ iterative denoising steps `[VERIFIED]`.
- **AR Initialization Advantage:** Converting pretrained AR weights (Dream, Fast-dLLM v2, LLaDA2.0) cuts training cost drastically. `Fast-dLLM v2` (`arXiv:2509.26328`) converts Qwen2.5 in ~1B tokens (500x reduction vs full-attention dLLM training) `[VERIFIED]`. `LLaDA2.0` (`arXiv:2512.15745`) uses a 3-phase block-level Warmup-Stable-Decay (WSD) schedule to convert pretrained AR MoEs into **LLaDA2.0-mini (16B)** and **LLaDA2.0-flash (100B)** `[VERIFIED]`.
- **Any-Order & Token-Editing Trajectories:** `Dream-Coder 7B` (`arXiv:2509.01142`) uses continuous-time weighted cross-entropy to enable sketch-first, left-to-right, or interleaved code generation `[VERIFIED]`. `LLaDA2.1` (`arXiv:2602.08676`) extends pure unmasking with token-editing steps to accelerate decoding without sacrificing coherence `[VERIFIED]`.

### 2.3 KV-Cache Reuse Mechanisms
- **Delayed & Dual-Mode Caching (`dKV-Cache`, `arXiv:2505.15781`):** Exploits representation stability across denoising steps via `dKV-Cache-Decode` (near-lossless, improves long-sequence quality) and `dKV-Cache-Greedy` (aggressive caching for 2x–10x speedups) `[VERIFIED]`.
- **Adaptive V-Verify Caching (`dLLM-Cache`, `arXiv:2506.06295`):** Combines long-interval prompt caching with partial response updates guided by feature similarity (`V-verify`), cutting FLOPs by up to 9.1x `[VERIFIED]`.
- **Block-Wise Approximate Cache (`Fast-dLLM`, `arXiv:2505.22618`):** Pairs block-wise approximate KV caching with confidence-aware parallel decoding for up to 27.6x throughput on LLaDA and Dream `[VERIFIED]`.
- **Hierarchical Block + Sub-Block Cache (`Fast-dLLM v2`, `arXiv:2509.26328`):** Stores committed inter-block KVs permanently and reuses intra-block KVs across denoising steps `[VERIFIED]`.
- **Shared Prefix, Drift Tests & Quantization (`Elastic-Cache`, `BiCache`, `dLLM-KVQ`):** `Elastic-Cache` (`arXiv:2510.14973`) triggers layer-selective KV refresh via an attention-drift test on the most-attended token; `BiCache` (`arXiv:2606.07571`) isolates shared prefix KVs from bidirectional tail drift; `dLLM-KVQ` (`arXiv:2610.39853`) quantizes KV states while accounting for iterative masked-decoding cache-reuse errors `[VERIFIED]`.

### 2.4 RLVR Post-Training for Diffusion LMs
Autoregressive RLVR relies on exact token-level factorization $\log \pi_\theta(y|x) = \sum_t \log \pi_\theta(y_t | x, y_{<t})$, which is intractable for full-sequence dLLMs `[VERIFIED]`.
- **d1 / diffu-GRPO (`arXiv:2504.12216`):** Uses a two-stage pipeline (masked SFT plus critic-free `diffu-GRPO`) that estimates token log-probabilities across iterative unmasking steps `[VERIFIED]`.
- **VRPO (`arXiv:2505.19223`):** Reduces ELBO gradient variance via antithetic Monte Carlo sampling and optimal step-budget allocation `[VERIFIED]`.
- **TraceRL / TraDo (`arXiv:2509.06949`):** Optimizes over the actual denoising trajectory rather than independent random masks, pairing trajectory-aware RLVR with a diffusion value model and progressive block-size scaling `[VERIFIED]`.
- **Exact Guidance (`arXiv:2509.21912`) & TS-DFM:** Steer discrete flow trajectories via exact CTMC transition rates or energy-navigated distillation without multi-pass finite differences `[VERIFIED]`.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

### 3.1 Perplexity, Length & Planning Bottlenecks
- **Perplexity Gap vs AR:** Full-sequence MDLMs historically trail AR models of equal parameter count on token-level perplexity because conditional independence assumptions inside a single parallel step ignore intra-step token correlations `[VERIFIED]`. Block diffusion (`BD3-LMs`) narrows this gap as $B \to 1$, at the cost of losing parallel speedup `[VERIFIED]`.
- **EOS Overflow & Early Termination (`arXiv:2510.03680`):** Instruction-tuned dLLMs (LLaDA, Dream) exhibit *EOS overflow*: increasing `max_length` causes shorter outputs or infinite `[EOS]` tails because `[EOS]` acts as both semantic stop and spatial padding `[VERIFIED]`. Probability mass accumulates on `[EOS]` at trailing positions and propagates backward through bidirectional attention `[VERIFIED]`. Mitigated by **Rainbow Padding** (`arXiv:2510.03680`) or native variable-length decoding (`dLLM-Var`, `arXiv:2510.24605`) `[VERIFIED]`.
- **Planning vs Multi-Step Reasoning:** Full-sequence dLLMs excel at global constraint satisfaction (Sudoku, Countdown in Dream-7B) `[VERIFIED]`, yet lag AR models on sequential math/code without trajectory-aware RLVR (`d1`, `TraDo`) `[VERIFIED]`.

### 3.2 Hype-vs-Reality Discrepancies
- **Throughput Hype vs TTFT / Quality Tradeoff:** Commercial dLLMs report 1,000–2,146 tok/s burst decoding, yet Gemini Diffusion reports ~0.84 s initial overhead `[VERIFIED]` and Mercury 2 reports <300 ms TTFT `[VERIFIED]`. Aggressive parallel unmasking (fewer steps $S$) degrades multi-token coherence unless paired with token-editing (`LLaDA2.1`, `Seed Diffusion` TSC) or lossless AR verification (`DFlash`, `D3D`) `[VERIFIED]`.
- **Target-Conditioning Stall in Diffusion Drafters:** `DFlash` (`arXiv:2602.06036`) requires target-model hidden states for every new draft block, forcing strict serial alternation between drafter and verifier `[VERIFIED]`. `D3D` (`arXiv:2611.06425`) removes this dependency and applies acceptance-guided layer pruning (removing 5 of 36 layers retains >99% mean acceptance length) to unlock asynchronous overlap `[VERIFIED]`.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

### Existing Aurelius Baseline (`serve_zero_spec.py`)
Aurelius already implements `BlockDiffusionDrafter` (`BD-DSpark`, `block_size=8`, `n_steps=2`, `mask_emb`, `pos_emb`, `step_emb`, two SiLU residual projections) in [serve_zero_spec.py](file:///home/aurelien033/Aurelius/aurelius_zero/serve_zero_spec.py#L485-L533) `[VERIFIED]`.
- `bd_speculative_generate` ([serve_zero_spec.py](file:///home/aurelien033/Aurelius/aurelius_zero/serve_zero_spec.py#L737-L785)) performs lossless greedy verification against `AureliusZeroLM` `[VERIFIED]`.
- `cascade_pm_ssd_generate` ([serve_zero_spec.py](file:///home/aurelien033/Aurelius/aurelius_zero/serve_zero_spec.py#L561)) pairs `BlockDiffusionDrafter` with a Two-Stage POVD Cascade and `CacheTransaction` rollback `[VERIFIED]`.
- `optimal_gamma_moe_roofline` ([serve_zero_spec.py](file:///home/aurelien033/Aurelius/aurelius_zero/serve_zero_spec.py#L536-L557)) models GB10 `273 GB/s` LPDDR5X MoE bandwidth across `E=28` experts `[VERIFIED]`.
- `Tree-POVD` ([serve_zero_spec.py](file:///home/aurelien033/Aurelius/aurelius_zero/serve_zero_spec.py#L1115-L1183)) implements Mandate #5 Theorem 3 Strahler-1 spine verification with lossless greedy parity `[VERIFIED]`.
- `serve_zero_spec.py` `--smoke` test ([serve_zero_spec.py](file:///home/aurelien033/Aurelius/aurelius_zero/serve_zero_spec.py#L1470-L1512)) asserts `lossless_parity` for `BlockDiffusionDrafter` (`block_size=8, n_steps=2` and `block_size=6, n_steps=2`) `[VERIFIED]`.

### Concrete Transfer Priorities
1. **Fix Raw-Embedding Conditioning Bottleneck (`DFlash` Transfer):**
   - *Current gap:* Lines 589 and 753 of [serve_zero_spec.py](file:///home/aurelien033/Aurelius/aurelius_zero/serve_zero_spec.py#L589) pass raw token embeddings (`ctx_h = m.emb(...)`) to `BlockDiffusionDrafter`. Aurelius GPU checks (`kaggle_foundry_bddspark_hfinal_coact_20261220.json`) verified that `h_final`-conditioned `BD-DSpark` achieves `0.562` mean prefix acceptance of 8 vs `0.188` for raw embeddings (`3.0x` gain) `[VERIFIED]`.
   - *Action:* Wire the target verifier's final hidden state `h_final` directly into `draft_block_with_probs` (matching `DFlash` target-context conditioning, `arXiv:2602.06036`) `[VERIFIED]`.
2. **Asynchronous Decoupled Drafting (`D3D` Transfer):**
   - *Current gap:* `cascade_pm_ssd_generate` and `bd_speculative_generate` run drafting and target verification serially `[VERIFIED]`.
   - *Action:* Test a standalone `D3D`-style auxiliary-AR-supervised `BlockDiffusionDrafter` (`arXiv:2611.06425`) that drafts block $b+1$ asynchronously while `ZeroStateCache` verifies block $b$, exploiting Aurelius's `1.569` unique experts per 8 tokens (`1.012x` B8/B1 bandwidth ratio) `[INFERRED]`.
3. **Trajectory-Aware Distillation & Step Conditioning (`FS-DFM` + `TraDo`):**
   - *Action:* Train `BlockDiffusionDrafter` with step-budget conditioning (`step_emb` already present at line 496 of [serve_zero_spec.py](file:///home/aurelien033/Aurelius/aurelius_zero/serve_zero_spec.py#L496)) using verification-aware / `TraceRL` acceptance rewards rather than pure cross-entropy `[INFERRED]`.
4. **Do Not Replace Core AR+MoE Pretraining with Full-Sequence dLLM:**
   - Full-sequence dLLMs incur perplexity gaps and EOS-overflow risks `[VERIFIED]`. Keep `AureliusZeroLM` (`3:1` ChunkGDN:GQA, `28` experts) as the lossless AR verifier and capture 100% of diffusion's parallel speedup inside `BlockDiffusionDrafter` `[INFERRED]`.

### Open Verification Gaps for Aurelius
- **Real-Checkpoint `DFlash` Acceptance Rate:** Current `0.562` prefix acceptance of 8 (`h_final`-conditioned) was measured on a compact foundry probe (`kaggle_foundry_bddspark_hfinal_coact_20261220.json`); full Stage-2 `4.086B` checkpoint acceptance and end-to-end GB10 CUDA `tok/s` remain `[UNVERIFIED/OPEN]`.
- **Batch-Size Scaling (`B > 1`):** `optimal_gamma_moe_roofline` supports `B >= 1`, yet `bd_speculative_generate` and `cascade_pm_ssd_generate` currently assert `prompt_ids.shape[0] == 1` (`[VERIFIED]`). Batched block-diffusion verification remains `[UNVERIFIED/OPEN]`.
- **KV-Cache Quantization Under Speculative Rollback:** `dLLM-KVQ` (`arXiv:2610.39853`) targets iterative masked decoding; interaction between quantized `ZeroStateCache` and `CacheTransaction` rollback is `[UNVERIFIED/OPEN]`.

---

## 5. Verified Source Table

| Work / Model | Primary URL | Date | Type | License |
| :--- | :--- | :--- | :--- | :--- |
| **Discrete Flow Matching** | https://arxiv.org/abs/2407.15595 | 2024-07 | Paper + Code (`facebookresearch/flow_matching`) | MIT / Open (`[UNVERIFIED/OPEN]` exact file) |
| **LLaDA-8B** | https://arxiv.org/abs/2502.09992 | 2025-02 | Paper + Code (`ML-GSAI/LLaDA`) | Open-weights / MIT (`[UNVERIFIED/OPEN]` exact) |
| **BD3-LMs** | https://arxiv.org/abs/2503.09573 | 2025-03 | Paper + Code (`kuleshov-group/bd3lms`) | Apache 2.0 `[VERIFIED]` |
| **d1 / diffu-GRPO** | https://arxiv.org/abs/2504.12216 | 2025-04 | Paper + Code (`dllm-reasoning/d1`) | Open-source `[UNVERIFIED/OPEN]` |
| **LLaDA 1.5** | https://arxiv.org/abs/2505.19223 | 2025-05 | Paper + Weights (`GSAI-ML`) | Open-weights `[UNVERIFIED/OPEN]` |
| **dKV-Cache** | https://arxiv.org/abs/2505.15781 | 2025-05 | Paper (NeurIPS) | Academic / Open `[UNVERIFIED/OPEN]` |
| **Fast-dLLM** | https://arxiv.org/abs/2505.22618 | 2025-05 | Paper + Code | Open-source `[UNVERIFIED/OPEN]` |
| **Gemini Diffusion** | https://deepmind.google | 2025-05 | Commercial / Research Demo | Proprietary `[VERIFIED]` |
| **dLLM-Cache** | https://arxiv.org/abs/2506.06295 | 2025-06 | Paper (ICML) | Open-source `[UNVERIFIED/OPEN]` |
| **Inception Mercury** | https://arxiv.org/abs/2506.17298 | 2025-06 | Paper + Commercial API | Proprietary `[VERIFIED]` |
| **Seed Diffusion** | https://arxiv.org/abs/2508.02193 | 2025-08 | Paper + Demo (`seed.bytedance.com`) | Proprietary Preview `[VERIFIED]` |
| **Dream-7B** | https://arxiv.org/abs/2508.15487 | 2025-08 | Paper + Code (`DreamLM/Dream`) | Apache 2.0 `[VERIFIED]` |
| **Dream-Coder 7B** | https://arxiv.org/abs/2509.01142 | 2025-09 | Paper + Weights | Open-weights `[UNVERIFIED/OPEN]` |
| **TraDo** | https://arxiv.org/abs/2509.06949 | 2025-09 | Paper + Weights | Open-weights `[UNVERIFIED/OPEN]` |
| **FS-DFM** | https://arxiv.org/abs/2509.20624 | 2025-09 | Paper + Code (`apple/ml-fs-dfm`) | Apple Open License `[UNVERIFIED/OPEN]` |
| **Exact Guidance DFM** | https://arxiv.org/abs/2509.21912 | 2025-09 | Paper (ICLR 2026) | Academic `[UNVERIFIED/OPEN]` |
| **LLaDA-MoE** | https://arxiv.org/abs/2509.24389 | 2025-09 | Paper + Weights | Open-weights `[UNVERIFIED/OPEN]` |
| **Fast-dLLM v2** | https://arxiv.org/abs/2509.26328 | 2025-09 | Paper + Code (NVlabs) | Open-source `[UNVERIFIED/OPEN]` |
| **Rainbow Padding** | https://arxiv.org/abs/2510.03680 | 2025-10 | Paper | Academic `[UNVERIFIED/OPEN]` |
| **SDAR** | https://arxiv.org/abs/2510.06303 | 2025-10 | Paper | Academic `[UNVERIFIED/OPEN]` |
| **Elastic-Cache** | https://arxiv.org/abs/2510.14973 | 2025-10 | Paper | Academic `[UNVERIFIED/OPEN]` |
| **dLLM-Var** | https://arxiv.org/abs/2510.24605 | 2025-10 | Paper + Code | Open-source `[UNVERIFIED/OPEN]` |
| **LLaDA2.0** | https://arxiv.org/abs/2512.15745 | 2025-12 | Paper + Code (`inclusionAI/LLaDA2.X`) | Open-weights `[UNVERIFIED/OPEN]` |
| **DFlash** | https://arxiv.org/abs/2602.06036 | 2026-02 | Paper + Code (`z-lab/dflash`) | Open-source `[UNVERIFIED/OPEN]` |
| **LLaDA2.1** | https://arxiv.org/abs/2602.08676 | 2026-02 | Paper + Code (`inclusionAI/LLaDA2.X`) | Open-weights `[UNVERIFIED/OPEN]` |
| **Mercury 2 / 3** | https://www.inceptionlabs.ai | 2026-Q1 / 2026-10 | Commercial API Models | Proprietary `[VERIFIED]` |
| **LLaDA2.0-Uni** | https://arxiv.org/abs/2604.20796 | 2026-04 | Paper + Code (`inclusionAI`) | Open-weights `[UNVERIFIED/OPEN]` |
| **BiCache** | https://arxiv.org/abs/2606.07571 | 2026-06 | Paper | Academic `[UNVERIFIED/OPEN]` |
| **DiffusionGemma** | https://arxiv.org/abs/2608.00146 | 2026-08 | Technical Report + Open Weights | Gemma Terms `[UNVERIFIED/OPEN]` |
| **dLLM-KVQ** | https://arxiv.org/abs/2610.39853 | 2026-10 | Paper | Academic `[UNVERIFIED/OPEN]` |
| **D3D** | https://arxiv.org/abs/2611.06425 | 2026-11 | Paper + Code (`fudan-generative-vision/D3D`) | Open-source `[UNVERIFIED/OPEN]` |
