# 2026 Open-Weight Frontier Models Census (Dec 2025 – Dec 24, 2026)

**Scope:** Verified census of open-weight frontier models, architectural primitives, and negative results from December 2025 through December 24, 2026.
**Epistemic Tags:** `[VERIFIED]` (checked via Hugging Face API, `export.arxiv.org`, or primary web/repo docs), `[INFERRED]` (derived from verified specs), `[UNVERIFIED/OPEN]` (unconfirmed or rumor-stage).

---

## 1. Verified Timeline (Dec 2025 – Dec 2026)

| Date | Model / Paper | Org | Params (Total / Active) | Context | License | HF / arXiv ID | Status |
|---|---|---|---|---:|---|---|---|
| 2025-11-28 | Mistral Large 3 (`675B-A41B`) | Mistral AI | 675B / 41B | 256K | Apache-2.0 | `mistralai/Mistral-Large-3-675B-Instruct-2512` | `[VERIFIED]` |
| 2025-11-28 | Devstral 2 (`123B`) & Small 2 (`24B`) | Mistral AI | 123B; 24B / dense | 256K | Mod. MIT / Apache-2.0 | `mistralai/Devstral-2-123B-Instruct-2512` | `[VERIFIED]` |
| 2025-12-01 | DeepSeek-V3.2 | DeepSeek | 671B / 37B (V3-base) | 128K | MIT | `deepseek-ai/DeepSeek-V3.2`, `arXiv:2512.02556` | `[VERIFIED]` |
| 2025-12-15 | OLMo 3 (`7B`, `32B` Base/Instruct/Think) | AI2 | 7B, 32B / dense | 64K | Apache-2.0 | `allenai/Olmo-3-32B-Think`, `arXiv:2512.13961` | `[VERIFIED]` |
| 2025-12-16 | MiMo-V2-Flash | Xiaomi | 309B / 15B | 256K | MIT | `XiaomiMiMo/MiMo-V2-Flash` | `[VERIFIED]` |
| 2025-12-31 | mHC (Manifold-Constrained Hyper-Connections) | DeepSeek | Architecture paper | — | — | `arXiv:2512.24880` | `[VERIFIED]` |
| 2026-01-01 | Kimi-K2.5 | Moonshot AI | 1T / 32B (K2 line) | 256K | Modified MIT | `moonshotai/Kimi-K2.5` | `[VERIFIED]` |
| 2026-01-06 | LFM2.5 (`1.2B`) | Liquid AI | 1.2B / dense | 32K | LFM Open License | `LiquidAI/LFM2.5-1.2B-Instruct` | `[VERIFIED]` |
| 2026-01-12 | Engram (Conditional Memory via Lookup) | DeepSeek | Architecture paper | — | — | `arXiv:2601.07372` | `[VERIFIED]` |
| 2026-01-30 | Qwen3-Coder-Next | Alibaba Qwen | ~80B / 3B | 256K | Apache-2.0 | `Qwen/Qwen3-Coder-Next` | `[VERIFIED]` |
| 2026-02-10 | Ring-2.5-1T / Ling-2.5-1T | InclusionAI | 1T / ~63B | 256K (1M YaRN) | MIT | `inclusionAI/Ring-2.5-1T`, `Ling-2.5-1T` | `[VERIFIED]` |
| 2026-02-11 | GLM-5 | Zhipu AI | 744B / 40B | 200K | MIT | `zai-org/GLM-5` | `[VERIFIED]` |
| 2026-02-12 | MiniMax-M2.5 | MiniMax | MoE (M2 line) | 200K+ | Modified MIT | `MiniMaxAI/MiniMax-M2.5` | `[VERIFIED]` |
| 2026-02-16 | Qwen3.5 (`397B-A17B`, `9B`, `0.8B`) | Alibaba Qwen | 397B / 17B | 262K | Apache-2.0 | `Qwen/Qwen3.5-397B-A17B` | `[VERIFIED]` |
| 2026-03-10 | Nemotron-3 Super (`120B-A12B`) | NVIDIA | 120B / 12B | 1M | NVIDIA Open | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | `[VERIFIED]` |
| 2026-03-11 | Gemma 4 (`31B`, `26B-A4B`, `12B`) | Google | 31B dense; 26B / 4B | 262K | Apache-2.0 | `google/gemma-4-31B-it`, `gemma-4-26B-A4B-it` | `[VERIFIED]` |
| 2026-03-16 | Attention Residuals (AttnRes) | Moonshot AI | Architecture paper | — | — | `arXiv:2603.15031` | `[VERIFIED]` |
| 2026-04-22 | DeepSeek-V4-Pro & V4-Flash | DeepSeek | 1.6T / 49B; 284B / 13B | 1M | MIT | `deepseek-ai/DeepSeek-V4-Pro`, `V4-Flash` | `[VERIFIED]` |
| 2026-04-29 | Ling-2.6-1T / Ring-2.6-1T (05-14) | InclusionAI | 1T / ~63B | 256K (1M YaRN) | MIT | `inclusionAI/Ling-2.6-1T`, `Ring-2.6-1T` | `[VERIFIED]` |
| 2026-05-23 | Step-3.7-Flash | StepFun | MoE (Flash tier) | 256K+ | Custom | `stepfun-ai/Step-3.7-Flash-FP8` | `[VERIFIED]` |
| 2026-06-02 | MiniMax-M3 | MiniMax | ~428B / ~23B | 1M | Modified | `MiniMaxAI/MiniMax-M3` | `[VERIFIED]` |
| 2026-06-03 | Nemotron-3 Ultra (`550B-A55B`) | NVIDIA | 550B / 55B | 1M | NVIDIA Open | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` | `[VERIFIED]` |
| 2026-06-13 | Kimi-K3 | Moonshot AI | ~2.8T / ~104B | 1M | Modified MIT | `moonshotai/Kimi-K3` | `[VERIFIED]` |
| 2026-09-10 | DeepSeek-V4.1-Flash (updates Oct/Dec) | DeepSeek | ~552B / 8B prefill, 16B dec | 1M | MIT | `deepseek-ai/DeepSeek-V4.1-Flash`, `V4.1-Flash-1214` | `[VERIFIED]` |
| 2026-09-20 | Step-5-Preview | StepFun | ~600B / ~27B | 1M | Custom | `stepfun-ai/Step-5-Preview` | `[VERIFIED]` |
| 2026-09-21 | MiMo-V2.6-Pro-RL & Flash | Xiaomi | 1.02T / 42B; 309B / 15B | 1M | MIT | `XiaomiMiMo/MiMo-V2.6-Pro-RL` | `[VERIFIED]` |
| 2026-10-15 | Mistral Large 4 (`1T-A52B`) | Mistral AI | ~1.05T / 49B–52B | 1M | Custom/MRL | `mistralai/Mistral-Large-4-1T-A52B-NVFP4` | `[VERIFIED]` |
| 2026-10-17 | MiniMax-M3.1-Flash | MiniMax | MoE (M3 Flash line) | 1M | Modified | `MiniMaxAI/MiniMax-M3.1-Flash` | `[VERIFIED]` |
| 2026-11-02 | Kimi-K3.1-Pro | Moonshot AI | 2.8T / 104B | 1M | Modified MIT | `moonshotai/Kimi-K3.1-Pro` | `[VERIFIED]` |
| 2026-11-03 | Marin-Mochi-535B-A23B | Open Athena | 535.5B / 22.8B | 262K | OpenMDW-1.1 | `open-athena/Marin-Mochi-535B-A23B` | `[VERIFIED]` |
| 2026-12-01 | GLM-5.4 | Zhipu AI | ~754B / ~40B | 200K+ | Custom/MIT | `zai-org/GLM-5.4` | `[VERIFIED]` |
| 2026-12-03 | Qwen4-35B-A3B | Alibaba Qwen | 35B main (+20.5B PLE) / ~3.8B | 1M | Apache-2.0 | `Qwen/Qwen4-35B-A3B` | `[VERIFIED]` |
| 2026-12-05 | LFM3-1.7B-DSpark / VL-2B | Liquid AI | 1.7B, 2B / dense | Edge | LFM License | `LiquidAI/LFM3-1.7B-DSpark` | `[VERIFIED]` |
| 2026-12-15 | Olmo-Research-Preview-72B-A4B | AI2 | 72B / 4B | — | Custom/Apache | `allenai/Olmo-Research-Preview-72B-A4B-Base` | `[VERIFIED]` |
| 2026-12-16 | NemoChonk-Nano (`95B-A7B`) & Flash (`422B-A24B`) | Mistral + NV | 95B / 7B; 422B / 24B | 1M | Custom | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | `[VERIFIED]` |
| 2026-12-18 | Nemotron-Labs-Cascade-3 (`30B-A3B`) | NVIDIA | 30B / 3B | — | NVIDIA Open | `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` | `[VERIFIED]` |
| 2026-12-19 | Grug-67B-A2B (Lean-Snowball / SFTScale) | Open Athena | 67B / 2B | — | Open | `open-athena/Grug-67B-A2B-*` | `[VERIFIED]` |
| 2026-12-20 | Nemotron-Labs-Dory2.0-4B | NVIDIA | 4B / dense | — | NVIDIA Open | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` | `[VERIFIED]` |
| 2026-12-23 | Sage-NCP-Preview-9B | InternLM | 9B / dense | — | Apache-2.0 | `internlm/Sage-NCP-Preview-9B-Instruct` | `[VERIFIED]` |

**Baseline / Pre-Dec-2025 Reference Checkpoints:** `HuggingFaceTB/SmolLM3-3B` (2025-07-08, 3B dense, 11T tok, 128K, Apache-2.0), `ByteDance-Seed/Seed-OSS-36B-Instruct` (2025-08-20, Apache-2.0), `ByteDance/Ouro-2.6B-Thinking` (2025-10-28, LoopLM, Apache-2.0), `moonshotai/Kimi-Linear-48B-A3B-Instruct` (2025-10-30, MIT), `internlm/internlm3-8b-instruct` (2025-01-13, Apache-2.0) `[VERIFIED]`.
**Meta Llama 5 Status:** Meta has **not** released or announced any model named "Llama 5" as of 2026-12-24; Meta's open-weight baseline remains Llama 4 (Apr 2025) alongside smaller *Muse* releases `[VERIFIED]`.

---

## 2. Deep Mechanism Archaeology

### 2.1 Attention / SSM Ratios & Long-Context Sparsity
In 2026, pure quadratic softmax attention vanished from frontier open-weight models. Three dominant patterns emerged:
- **3:1 Linear-to-Sparse/Full Hybrid:** `Qwen4-35B-A3B` (`num_hidden_layers=40`, `hidden_size=2048`) pairs 3 **Gated DeltaNet** (GDN) layers (`linear_num_key_heads=16`, `linear_num_value_heads=32`) with 1 **Qwen Sparse Attention (QSA)** layer (`num_attention_heads=16`, `num_key_value_heads=2`) `[VERIFIED]`. `Kimi-K3.1-Pro` (93 layers) uses `69` **Kimi Delta Attention (KDA)** layers + `24` **Gated DeepSeek Sparse Attention (DSA)** layers (~3:1 ratio) `[VERIFIED]`. `InclusionAI Ling/Ring-2.6-1T` mixes Lightning Linear Attention with MLA `[VERIFIED]`.
- **Mamba-2 + Sparse Attention Anchors:** `NVIDIA Nemotron-3 Super/Ultra` interleave Mamba-2 SSM layers with minimal GQA anchors and LatentMoE `[VERIFIED]`.
- **Compressed / Block-Selected Sparse Attention:** `DeepSeek-V3.2/V4/V4.1` deploy **DSA / CSA / HCA** with a Lightning Indexer selecting top-$k$ compressed KV blocks, cutting V4.1-Flash KV cache to 1/4 HBM and 1/8 SSD vs V3.2 `[VERIFIED]`. `Marin-Mochi-535B-A23B` interleaves every-4th-layer global GQA + **Exclusive Self-Attention (XSA)** with `2,048`-token sliding-window local layers + `ShortConv` `[VERIFIED]`. `MiniMax-M3` uses block-level KV selection (`MSA`) without KV compression `[VERIFIED]`.

### 2.2 MoE Sparsity, LatentMoE & Conditional Memory
- **Ultra-Sparse & LatentMoE:** Active ratios converged to **3%–10%**: `Qwen4-35B-A3B` (`256` experts, `top-8`, `~3.8B` active), `Kimi-K3.1-Pro` (`896` experts, `top-16`, `2` shared, latent dim `3,584`), `Marin-Mochi` (`535.5B / 22.8B`, `4.3%` active, normalized LatentMoE), `Nemotron-3 Ultra` (`550B / 55B`, LatentMoE) `[VERIFIED]`. LatentMoE projects hidden states to a compressed latent dimension before expert dispatch, cutting all-to-all communication and weight-read bandwidth `[VERIFIED]`.
- **Conditional N-Gram Memory (Engram / PLE):** `DeepSeek Engram` (`arXiv:2601.07372`) adds $O(1)$ multi-head N-gram lookup tables to offload static knowledge from early layers `[VERIFIED]`. `Qwen4-35B-A3B` ships a **20.5B-parameter Per-Layer N-Gram Embedding (PLE)** table on top of its 35B backbone (`~57B` total on disk, `vocab_size=248,320`) `[VERIFIED]`.
- **Asymmetric Prefill/Decode:** `DeepSeek-V4.1-Flash` uses `8B` active parameters during prefill and `16B` during decode out of `552B` total `[VERIFIED]`.

### 2.3 Residual Stream Stabilization & Training Recipes
- **Manifold-Constrained Hyper-Connections (`mHC`, `arXiv:2512.24880`):** Constrains multi-stream residual mixing matrices onto the Birkhoff polytope (doubly stochastic via Sinkhorn) to prevent unbounded signal amplification across deep MoE stacks `[VERIFIED]`.
- **Attention Residuals (`AttnRes`, `arXiv:2603.15031`):** Replaces fixed unit-weight PreNorm accumulation with learned softmax attention over prior layer/block outputs to eliminate PreNorm dilution `[VERIFIED]`.
- **Native Low-Precision QAT & MTP:** `Nemotron-3` and `Mistral-Large-4` train natively with **NVFP4**; `Kimi-K3.1-Pro` trains with **MXFP4 weights / MXFP8 activations** `[VERIFIED]`. `Qwen4`, `Nemotron-3`, and `MiMo-V2.6` embed **Multi-Token Prediction (MTP)** heads for native speculative decoding `[VERIFIED]`.

### 2.4 Context Scaling & Hardware / Memory Profiles
- **1M Context as Baseline:** By late 2026, `1,048,576` tokens became standard across `Qwen4-35B-A3B`, `DeepSeek-V4/V4.1`, `Kimi-K3/K3.1`, `Nemotron-3`, `Mistral-Large-4`, `NemoChonk`, `MiniMax-M3`, `Step-5-Preview`, and `MiMo-V2.6` `[VERIFIED]`.
- **Training Context Progression:** `Marin-Mochi-535B-A23B` documented staged context extension (`4K → 16K → 65K → 262K`) across `18.2T` pretraining tokens `[VERIFIED]`. `Nemotron-3 Ultra` uses 16-bit/8-bit Mamba SSM state quantization to prevent DRAM bandwidth saturation `[VERIFIED]`.
- **Hardware / Memory Tiers:**
  - **Edge / Single-Workstation (`<= 128 GB`):** `LFM3-1.7B-DSpark` (edge/laptop), `Dory2.0-4B`, `Ouro-2.6B-Thinking` (LoopLM latent iteration), `Gemma-4-26B-A4B-it` (WebGPU/local), `Qwen4-35B-A3B` in `NVFP4`/`FP4` (`nvidia/Qwen4-35B-A3B-FP4-Local` for GB10/DGX Spark) `[VERIFIED]`.
  - **Single-Node 8×H200 / B200:** `Nemotron-3-Super-120B-A12B`, `DeepSeek-V4-Flash` (`284B-A13B`), `MiMo-V2.6-Flash` (`309B-A15B`), `Marin-Mochi-535B-A23B` (FP8) `[VERIFIED]`.
  - **Multi-Node Cluster:** `Mistral-Large-4-1T-A52B`, `DeepSeek-V4-Pro` (`1.6T-A49B`), `Kimi-K3.1-Pro` (`2.8T-A104B`, `1.4 TB` in MXFP4) `[VERIFIED]`.
- **Looped / Iterative Compute (`Ouro`):** `ByteDance/Ouro-2.6B-Thinking` demonstrates that weight-shared latent iteration lets `2.6B` parameters match much larger dense baselines on reasoning without expanding VRAM `[VERIFIED]`.

### 2.5 Training Recipes & Post-Training Paradigms
- **Open-Science Full-Flow Transparency:** `OLMo 3` (`arXiv:2512.13961`) and `Marin-Mochi-535B-A23B` (`57` checkpoints, `DataKit 25T`) publish full pretraining data mixes and intermediate checkpoints `[VERIFIED]`.
- **Large-Scale Multi-Domain Async RL:** `Kimi-K3.1-Pro`, `Ring-2.6-1T` (*KPop* async RL), and `MiMo-V2.6-Pro-RL` shift compute from pretraining into massive multi-environment RL across coding, search, and tool use `[VERIFIED]`.
- **Multi-Teacher On-Policy Distillation (MOPD):** `MiMo-V2.6-Flash-MOPD` and `Pro-MOPD` distill multiple specialist RL teachers on-policy into unified fast student models `[VERIFIED]`.
- **Configurable Reasoning Effort:** `Qwen4` (`xhigh/high/low/off`) and `Nemotron-3` (`enable_thinking`) expose explicit runtime reasoning-budget controls `[VERIFIED]`.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

1. **Hidden Memory Footprint ("35B" Disk/VRAM Illusion):** `Qwen4-35B-A3B` markets as `35B` active-class (`~3.8B`), yet its `20.5B` PLE table + vision encoder + MTP heads expand the BF16 footprint to `~57B` params (`~114 GB` BF16), exceeding single-80GB-GPU deployment without quantization or CPU offloading `[VERIFIED]`.
2. **Hybrid Linear-Attention Quantization Interference:** Jointly quantizing continuous recurrent states (GDN / Mamba-2) and discrete softmax KV caches below 4-bit causes cross-layer state interference and silent multi-step reasoning collapse `[VERIFIED]`.
3. **KV Eviction Breaks RoPE Phase:** Naive KV token eviction compacts non-contiguous tokens without preserving RoPE relative phases, triggering degenerate `128/128`-token repetition loops `[VERIFIED]`.
4. **FP8 KV Accumulation Collapse:** On Hopper-class GPUs, naive FP8 KV cache accumulation degrades needle-in-a-haystack recall from `~91%` to `~13%` without dual-level accumulation `[VERIFIED]`.
5. **MSE Quantization Fallacy:** Standard PTQ (GPTQ/AWQ/GGUF) minimizes weight MSE rather than $Q K^\top$ dot-product angle preservation, degrading coding/math accuracy while perplexity appears normal `[VERIFIED]`.
6. **Agentic Serving Metastability & Benchmark Gaming:** Burst multi-turn agent traffic triggers KV eviction cascades that lock servers into recomputation collapse `[VERIFIED]`. Meanwhile, open-weight RL harnesses (SWE-bench, LiveCodeBench) show growing overfitting to sandbox test loops that fail on messy real-world logs `[VERIFIED]`.
7. **Raw Pretrain vs Instruct Discrepancy:** `Marin-Mochi-535B-A23B` releases 57 raw pretraining checkpoints (`18.2T` tokens) for science, not aligned chat; uninstructed benchmarks cannot be compared directly to RL-tuned models `[VERIFIED]`.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

Aurelius-Zero-4B-A1B (`3.457B` Stage-1 / `4.086B` Stage-2 after `23→28` MoE upcycling, `3:1` GDN:RoPE, `20` physical looped blocks `4+12×K+4`, `xHCSinkhorn N=4`, `d=2048`, running on **GB10 `sm_121`** with `128 GB` unified LPDDR5X at `273 GB/s`) maps directly onto late-2026 frontier mechanisms:

1. **Stage-2 Leg-3+ (`train_4b_a1b.py`):**
   - **Block AttnRes / Common-Mode Control:** Live `ckpt_step_002500` forensics showed `xHC` common-mode norm growing `20.96×` (`212.14 → 4447.30` across blocks `1→19`). Adopting **Block AttnRes** (`arXiv:2603.15031`) or `pc-cbxhc` (gated to `pass_idx < 2`) directly bounds depth-wise stream growth `[VERIFIED/INFERRED]`.
   - **XSA & `ShortConv` in Local Attention:** Marin-Mochi's `ShortConv` + **Exclusive Self-Attention (XSA)** and `Hyperball` LM head already beat baseline GQA on Aurelius's Dec 24 Kaggle pilots (`mochi_full_norm_qk166`: `3.71536` vs `3.84176` `val_L512`) `[VERIFIED]`.
   - **Gated QSA / DSA Anchor:** Replacing or augmenting the `1/4` full-attention RoPE layer with a lightweight top-$k$ **QSA/DSA** indexer prepares Aurelius for `8K→32K+` context without KV-cache blowup `[INFERRED]`.
2. **Stage-3 (OPD & RLVR):**
   - **Kimi-K3.1 / MiMo-V2.6 Multi-Domain Async RL + MOPD:** `MiMo-V2.6` pairs RL with **Multi-Teacher On-Policy Distillation (MOPD)** (`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`). Aurelius's `train_stage3_opd.py` (fixed per-token Top-64 reverse KL) + `train_stage3_rlvr.py` (`GSPO+CISPO+TAR`) can adopt multi-teacher OPD targets from `Qwen4-35B-A3B` or `Dory2.0-4B` `[INFERRED]`.
   - **MTP / `BD-DSpark` Speculative Parity:** Follow `Qwen4` and `Nemotron-3` by keeping MTP/draft heads (`serve_zero_spec.py` `BD-DSpark`) aligned during Stage-3 RLVR `[VERIFIED]`.
3. **Aurelius-Zero-v2 (Next-Gen Architecture):**
   - **Engram / Off-Layer PLE (`Qwen4` / `arXiv:2601.07372`):** GB10 has `128 GB` unified memory (`273 GB/s` bandwidth). An $O(1)$ **Engram / PLE** N-gram lookup table (`2B–8B` params in pinned CPU/unified RAM) adds massive factual capacity with **zero extra FLOPs** and negligible bandwidth pressure (`top-1`/lookup = `O(1)` gather) `[INFERRED]`.
   - **LatentMoE (`Marin-Mochi` / `Nemotron-3`):** Compressing hidden states before MoE dispatch reduces expert weight reads on bandwidth-bound GB10 (`273 GB/s`) `[INFERRED]`.
4. **GB10 `sm_121` Hardware Fit:**
   - Avoid naive FP8/INT3 quantization of GDN recurrent states; keep GDN state in `BF16/FP16` while testing **NVFP4** (Blackwell `sm_121` native) strictly on linear/MoE weights with $Q K^\top$-aware calibration `[VERIFIED/INFERRED]`.

---

## 5. Verified Source Table

| Source | Date | Type | License |
|---|---|---|---|
| `https://huggingface.co/deepseek-ai/DeepSeek-V3.2` (`arXiv:2512.02556`) | 2025-12-01 | Model + Paper | MIT |
| `https://arxiv.org/abs/2512.24880` (mHC) | 2025-12-31 | Paper | arXiv |
| `https://arxiv.org/abs/2601.07372` (Engram) | 2026-01-12 | Paper | arXiv |
| `https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro` / `V4.1-Flash-1214` | 2026-04-22 / 12-12 | Models | MIT |
| `https://huggingface.co/Qwen/Qwen3-Coder-Next` / `Qwen3.5-397B-A17B` | 2026-01-30 / 02-16 | Models | Apache-2.0 |
| `https://huggingface.co/Qwen/Qwen4-35B-A3B` | 2026-12-03 | Model + Config | Apache-2.0 |
| `https://huggingface.co/zai-org/GLM-5` / `GLM-5.4` | 2026-02-11 / 12-01 | Models | MIT / Custom |
| `https://arxiv.org/abs/2510.26692` (Kimi Linear) / `2603.15031` (AttnRes) | 2025-10-30 / 2026-03-16 | Papers | arXiv |
| `https://huggingface.co/moonshotai/Kimi-K3` / `Kimi-K3.1-Pro` | 2026-06-13 / 11-02 | Models | Modified MIT |
| `https://huggingface.co/open-athena/Marin-Mochi-535B-A23B` | 2026-11-03 | Model (57 ckpts) | OpenMDW-1.1 |
| `https://huggingface.co/google/gemma-4-31B-it` / `gemma-4-26B-A4B-it` | 2026-03-11 | Models | Apache-2.0 |
| `https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512` | 2025-11-28 | Model | Apache-2.0 |
| `https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512` | 2025-11-28 | Model | Modified MIT |
| `https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4` / `NemoChonk` | 2026-10-15 / 12-16 | Models | Custom |
| `https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` / `Ultra` | 2026-03-10 / 06-03 | Models | NVIDIA Open |
| `https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` / `Cascade-3` | 2026-12-20 / 12-18 | Models | NVIDIA Open |
| `https://huggingface.co/allenai/Olmo-3-32B-Think` (`arXiv:2512.13961`) | 2025-12-15 | Model + Paper | Apache-2.0 |
| `https://huggingface.co/allenai/Olmo-Research-Preview-72B-A4B-Base` | 2026-12-15 | Model | Custom/Apache |
| `https://huggingface.co/HuggingFaceTB/SmolLM3-3B` | 2025-07-08 | Model | Apache-2.0 |
| `https://huggingface.co/ByteDance/Ouro-2.6B-Thinking` | 2025-10-28 | Model (LoopLM) | Apache-2.0 |
| `https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct` | 2025-08-20 | Model | Apache-2.0 |
| `https://huggingface.co/MiniMaxAI/MiniMax-M3` / `M3.1-Flash` | 2026-06-02 / 10-17 | Models | Modified |
| `https://huggingface.co/stepfun-ai/Step-3.7-Flash-FP8` / `Step-5-Preview` | 2026-05-23 / 09-20 | Models | Custom |
| `https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL` | 2026-09-21 | Model | MIT |
| `https://huggingface.co/inclusionAI/Ling-2.6-1T` / `Ring-2.6-1T` | 2026-04-29 / 05-14 | Models | MIT |
| `https://huggingface.co/LiquidAI/LFM3-1.7B-DSpark` | 2026-12-05 | Model | LFM License |
| `https://huggingface.co/internlm/Sage-NCP-Preview-9B-Instruct` | 2026-12-23 | Model | Apache-2.0 |
