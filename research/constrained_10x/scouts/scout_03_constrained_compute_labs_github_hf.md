# Scout 03: Constrained-Compute AI Labs, GitHub Repos, Hugging Face Orgs & Speedruns (2024–Dec 2026)

**Mission:** Exhaustively sweep AI labs, GitHub repositories, Hugging Face organizations, and training speedruns for maximum intelligence per dollar and single-GPU training breakthroughs (2024–Dec 2026).

---

## 1. `KellerJordan/modded-nanogpt` Speedrun Breakthroughs

The **`KellerJordan/modded-nanogpt`** repository benchmarks training a 124M-parameter GPT-2 style language model to a target validation loss of **3.28 on FineWeb** using **8× NVIDIA H100 GPUs**. Starting from Andrej Karpathy's `llm.c` baseline (~45 minutes / 2,700 seconds), the community drove convergence down to **under 30 seconds**.

### Speedrun Trajectory (2024–2026)
- **Late 2024 – Early 2025:** Dropped from 45 minutes into the 2–3 minute range via architecture swaps and the introduction of the **Muon** optimizer.
- **Mid–Late 2025:** FP8 precision, custom attention patterns, and tensor parallelism pushed times sub-90 seconds.
- **August 2026:** Broke the sub-40-second barrier on 8×H100.
- **November 2026:** World record set by *Amund* at **29.90 seconds** on 8×H100, requiring **<330 million tokens** to reach target validation loss (down from the original 10 billion tokens).
- **Track 3 (Autonomous Agent Track):** Autonomous AI agent frameworks (e.g., Claude Code on Opus, Codex on GPT-5.5 via Prime Intellect) entered the ecosystem, running tens of thousands of automated experiments to discover optimal step-minimization schedules and occasionally beating human baselines on fixed-architecture optimization tracks.

### Optimizer & Initialization Breakthroughs
- **Muon (Momentum orthogonalized by Newton-Schulz):** Targets 2D weight matrices by applying matrix-sign orthogonalization via Newton-Schulz iterations instead of element-wise Adam scaling, dramatically improving data efficiency.
- **Polar Express Implementation:** Computes matrix-sign/orthogonalization via precomputed polynomial approximations for Newton-Schulz iterations, avoiding expensive full SVD computations.
- **NorMuon & Adaptive Muon:** Adaptive scaling extensions to handle stochastic noise across varying feature importances.
- **Cautious Weight Decay:** Ties weight decay schedules directly to the learning rate trajectory to prevent destructive updates during critical training phases.
- **muP-Like Initialization:** Initializes specific projection layers to zero or scales them carefully to maintain stable dynamics under aggressive learning rates.

### Architectural & Systems Co-Design
- **Modernized Transformer Core:** Rotary Position Embeddings (**RoPE**), **QK-Normalization** (preventing attention logit explosion), and **ReLU²** activations.
- **FP8 & Asymmetric Quantization:** FP8 precision for MLP forward/backward passes, QKV projections, and the LM head, paired with asymmetric logit rescaling and soft-capping.
- **Advanced Attention Schedulers:** FlashAttention-3 combined with long-short sliding window attention patterns (inspired by Gemma 2) and window-size warmup using YaRN.
- **U-Net Style Skip Connections & Extra Embeddings:** Structural shortcuts (skip connections from embeddings directly to blocks, or mixing extra embeddings into attention values) to ease gradient flow.
- **Extreme Kernel Fusion:** Custom PyTorch/CUDA kernel fusions and NCCL communication tuning to eliminate memory bandwidth and I/O bottlenecks.

---

## 2. Small Language Models (SLMs), Pruning & Logit Distillation

Open-weights labs shifted from brute-force pretraining to **logit distillation**, **structural pruning + recovery**, and **synthetic CoT curriculum engineering** to maximize intelligence per parameter:

| Lab / Model Family | Core Constrained-Compute Strategy | Key Mechanism & Takeaways |
| :--- | :--- | :--- |
| **NVIDIA Minitron** | Structural Pruning + Logit-Only Distillation | Prunes width/depth (e.g., Llama 3.1 8B → 4B) and recovers accuracy by minimizing **forward KL divergence** between unpruned teacher logits and pruned student logits using a fraction of original pretraining tokens. |
| **Google Gemma 2 / 3 / 4** | Frontier Logit & Representation Distillation | Distills knowledge from larger Gemini-class frontier teachers into dense local checkpoints, combining soft-target matching, representation-level training, SFT, and RLHF/RLMF for strong reasoning, coding, and multilingual performance. |
| **HuggingFace SmolLM2 / SmolLM3** | Edge-Optimized Hybrid Reasoning & Online/Offline Distillation | SmolLM3-3B focuses on edge-optimized architectures with hybrid reasoning and long-context capabilities, leveraging TRL-based distillation utilities and **Generalized Off-Policy Distillation (GOLD)** to inject reasoning trajectories from larger teachers. |
| **Ai2 OLMo-2 / OLMo-3** | Radical Openness + Open RLVR | Provides fully open data, code, and intermediate checkpoints; integrates open RL frameworks (**RLVR**) and serves as a base for community reasoning distillation (e.g., *Olmicro*, Qwen/DeepSeek trace distillation). |
| **Microsoft Phi-3 / Phi-4** | Data-Centric Synthetic CoT Curricula | Phi-4 (including Phi-4-mini and reasoning variants) prioritizes synthetic step-by-step Chain-of-Thought (CoT) trajectories and curriculum-based datasets over pure soft-logit matching, rivaling much larger open architectures. |

---

## 3. Small-Data High-Leverage Reasoning Distillation

Following DeepSeek-R1's demonstration that long-form reasoning traces from a frontier RL model can be distilled into smaller open-weights models (Qwen, Llama), two distinct paradigms emerged:

### A. Ultra-Small, High-Quality Curation ("Less Is More")
- **LIMO ("Less Is More for Reasoning"):** Demonstrated that fine-tuning on **~1,000 meticulously curated, high-complexity examples** is sufficient to elicit strong reasoning behavior without bloating training with repetitive synthetic data.
- **s1 (s1K / Simple Test-Time Scaling):** Combines small, ultra-high-quality datasets with **test-time scaling** (controlling CoT length and budgeting compute at inference) so small models punch above their weight class.
- **Sky-T1 (NovaSky):** Built high-performing open reasoning models (e.g., `Sky-T1-32B-Preview`) on a tight budget using targeted distillation datasets such as `Bespoke-Stratos-17k`.

### B. Large-Scale Open Synthetic Pipelines
- **OpenR1:** Community/Hugging Face initiative replicating DeepSeek-R1's training pipeline, evaluation framework, and data generation recipes (e.g., `OpenR1-Math-220k`).
- **OpenThoughts:** Systematic open data curation and ablation project yielding `OpenThoughts-114k` and larger iterations powering `OpenThinker`, testing filters, seed questions, and teacher models (QwQ, DeepSeek-R1) for robust generalization across math, coding, and science.

---

## 4. Zero-Human-Data Self-Play & Test-Time Training

To break free from static pretraining and human-curated datasets, 2025–2026 research converged on **autonomous self-play** and **test-time weight adaptation**:

- **Absolute Zero (Absolute Zero Reasoner / AZR):** A single model uses **reinforced self-play** to propose its own tasks (induction, deduction, abduction) and solve them, validating both via a programmatic code executor. Achieves SOTA coding and math reasoning with **zero external human data**.
- **R-Zero (ICLR):** Uses a **co-evolutionary loop** between two instances of a base model: a *Challenger* (rewarded for generating problems at the edge of the Solver's ability) and a *Solver* (rewarded for solving them), bootstrapping reasoning without seed data or human labels.
- **Dr. GRPO ("GRPO Done Right"):** Identified optimization biases in vanilla Group Relative Policy Optimization (GRPO) during R1-Zero-style training (e.g., in the *Oat* alignment framework) and introduced an algorithmic fix that improves token efficiency and stabilizes online RL reasoning training.
- **SEAL (Self-Adapting Large Language Models, MIT Improbable AI Lab):** Enables frozen LLMs to **persistently update their own weights** via RL (using ReST-EM). Given a new task or passage, the model generates a "self-edit" (synthetic training data, fine-tuning instructions, or hyperparameters) and reinforces edits that improve downstream performance.
- **TTT-E2E (End-to-End Test-Time Training, late 2025 / early 2026):** Formulates long-context modeling as continual learning rather than pure architecture design. Uses a standard Transformer with sliding-window attention; at test time, it **compresses incoming context directly into MLP weights** via next-token prediction gradient steps, meta-learned during training to achieve full-attention scaling with constant RNN-like inference latency.

---

## 5. Model Merging & Evolutionary Optimization (Zero-Backprop Compute)

Model merging combines weights of multiple pre-trained models **without additional training data or GPU backpropagation**:

- **Sakana AI (Evolutionary Merging):** Pioneered using evolutionary algorithms (e.g., CMA-ES) to automatically discover optimal layer-wise and parameter-wise merging recipes, producing novel cross-domain models (e.g., Japanese language + math reasoning).
- **MergeKit (Arcee AI):** The standard open-source toolkit implementing both evolutionary optimization loops (with custom evaluation harnesses) and core mathematical operators:
  - **SLERP (Spherical Linear Interpolation):** Smoothly blends two closely related models along a spherical trajectory in weight space.
  - **TIES (TrIm, Elect Sign, and Merge):** Trims redundant parameter changes, resolves sign disagreements across models, and averages agreeing parameters.
  - **DARE (Drop And REscale):** Randomly drops a subset of delta parameters and rescales the remainder to prevent interference when merging many models; often paired as **DARE-TIES**.
  - **DELLA:** Builds on DARE-style sparsification with refined magnitude-aware dropping and rescaling.
  - **Model Breadcrumbs:** Tracks and utilizes incremental directional vectors from parent models to guide how fine-tuned variations blend back into a base architecture.

---

## 6. Single-GPU Kernels, Low-Precision Training & Sub-Quadratic Architectures

The modern single-GPU (e.g., RTX 4090/5090) training stack layers custom kernels, native low-precision backends, and sub-quadratic attention:

- **Unsloth:** All-in-one LoRA/QLoRA orchestration framework reducing VRAM by **30%–80%** and accelerating training **2×–5×** via custom-fused Triton/CUDA kernels (RoPE, SwiGLU, CrossEntropy), memory-packing, and native QAT support.
- **Liger-Kernel (LinkedIn):** Drop-in collection of lightweight Triton kernels (fusing RMSNorm, SwiGLU, CrossEntropy + input chunking) for Hugging Face `Trainer`, delivering **~20% higher throughput** and **~60% memory reduction** without convergence loss.
- **TorchAO (PyTorch Architecture Optimization):** Native PyTorch toolkit providing tensor subclass abstractions for FP8/INT4/INT8 training, PTQ/QAT, and 2:4 sparsity, bridging single-GPU training directly to vLLM/ExecuTorch deployment.
- **FlashLinearAttention:** Brings attention sequence complexity down toward **$O(N)$**, drastically reducing activation memory so single GPUs can fine-tune or run RL on long-context windows without OOM crashes.
- **QuIP# / QTIP / BitNet:**
  - **QuIP# & QTIP:** Second-order-based extreme post-training quantization compressing models to **2-bit or 3-bit** per parameter with minimal perplexity degradation.
  - **BitNet (1.58-bit / Ternary):** Constrains weights to $\{-1, 0, 1\}$, enabling massive architectures to be trained or adapted on modest single-GPU hardware via ultra-efficient low-bit operations.
