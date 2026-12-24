# Unified Multimodal Models, World Models, and Robotics VLA (Dec 2025 – Dec 2026)

**Date:** 2026-12-24  
**Scope:** Unified omni AR+diffusion multimodal models (`BAGEL`, `Janus-Pro`, `Qwen-Omni`, `UniAR`, `Show-o2`, `Emu3.5`, `Ming-Omni`, `GPT-4o`/`GPT-5`), World Models (`Genie 2/3`, `NVIDIA Cosmos`, `V-JEPA 2/2.1`, `Veo 3/3.1`, `Wan2.1/2.2`), and Robotics VLA (`pi0`/`pi0.5`/`pi*0.6`, `GR00T N1–N2`, `Gemini Robotics 1–2.5`, `Helix`/`Helix 02`, `OpenVLA-OFT`).  
**Epistemic Tags:** `[VERIFIED]` (observed in web search results), `[INFERRED]` (synthesized from verified facts), `[UNVERIFIED/OPEN]` (unconfirmed, proprietary, or open gap).

---

## 1. Verified Timeline (Dec 2025 – Dec 2026 + Key 2025 Precursors)

### 1.1 Key 2025 Precursors (Foundations)
- **2024-10 (`arXiv:2410.24164`):** Physical Intelligence introduces **$\pi_0$** `[VERIFIED]`.
  - Pairs PaliGemma 3B VLM with a continuous flow-matching action expert for `50 Hz` cross-embodiment dexterous control `[VERIFIED]`.
- **2024-12 (Google DeepMind):** DeepMind previews **Genie 2**, generating interactive 3D environments from a single image prompt for 10–20s (up to ~1 min) before visual drift `[VERIFIED]`.
- **2025-01 (`arXiv:2501.03575`):** NVIDIA launches **Cosmos 1.0** (diffusion and AR World Foundation Models, `Cosmos-Tokenizer`, and large-scale video curation) `[VERIFIED]`.
- **2025-01-27 (`arXiv:2501.17811`):** DeepSeek releases **Janus-Pro** (1B and 7B), decoupling SigLIP-L (384x384) understanding from VQ discrete generation over a DeepSeek-LLM backbone `[VERIFIED]`.
- **2025-02-20 (Figure AI):** Figure AI announces **Helix**, a dual-system VLA running onboard low-power GPUs for full upper-body humanoid control and multi-robot cooperation `[VERIFIED]`.
- **2025-02 (`arXiv:2502.19645`):** **OpenVLA-OFT** (RSS 2025) combines parallel decoding, action chunking, continuous representation, and L1 regression `[VERIFIED]`.
  - Raises LIBERO average success from `76.5%` to `97.1%` and boosts throughput `26x` `[VERIFIED]`.
- **2025-03 (`arXiv:2503.14734`, `2503.15558`):** NVIDIA releases **GR00T N1** (Eagle-2 VLM System 2 + DiT/flow-matching System 1) and **Cosmos-Reason1** (7B/56B physical common-sense VLMs) `[VERIFIED]`.
- **2025-03 (`arXiv:2503.20020`, `2503.20215`, `2503.20314`):** Google unveils **Gemini Robotics** (+ **Gemini Robotics-ER**) on Gemini 2.0; Alibaba releases **Qwen2.5-Omni** (Thinker-Talker + TMRoPE) and **Wan2.1** (1.3B/14B DiT + causal VAE) `[VERIFIED]`.
- **2025-04 (`arXiv:2504.16054`):** Physical Intelligence releases **$\pi_{0.5}$**, co-training on web data, multi-robot data, high-level semantic prediction, and low-level actions for unseen homes `[VERIFIED]`.
- **2025-05 (`arXiv:2505.14683`):** ByteDance Seed releases **BAGEL** (7B active / 14B total MoT) trained on trillions of interleaved text, image, video, and web tokens `[VERIFIED]`.
- **2025-05 (Google DeepMind):** Google unveils **Veo 3** with native synchronized audio and fluid/lighting physics; **Veo 3.1** follows in late 2025 with keyframe/I2V control `[VERIFIED]`.
- **2025-06 (`arXiv:2506.09344`, `2506.09985`, `2506.15564`):** Ant Group releases **Ming-Omni** (`Ling` MoE + audio/diffusion heads); Meta FAIR releases **V-JEPA 2** (>1M hours video + `V-JEPA 2-AC`); ShowLab releases **Show-o2** (AR + flow matching over 3D causal VAE) `[VERIFIED]`.
- **2025-Mid (Alibaba / NVIDIA):** Alibaba releases **Wan2.2** (MoE video diffusion, 720p/24fps TI2V); NVIDIA releases **GR00T N1.5** (`3B`) backed by `GR00T-Dreams` synthetic trajectories `[VERIFIED]`.
- **2025-08-05 (Google DeepMind):** DeepMind announces **Genie 3**, generating interactive text-to-3D worlds at `24 FPS` and `720p` for several minutes `[VERIFIED]`.
- **2025-09 (`arXiv:2509.17765`):** Alibaba releases **Qwen3-Omni** (MoE Thinker-Talker, multi-codebook causal ConvNet, `234 ms` theoretical first-packet latency, 119 text / 19 speech-in / 10 speech-out languages) `[VERIFIED]`.
- **2025-10 (`arXiv:2510.03342`, `2510.26583`):** DeepMind publishes **Gemini Robotics 1.5** (Motion Transfer + "thinking before acting"); BAAI publishes **Emu3.5** (10T+ interleaved tokens + DiDA parallel decoding) `[VERIFIED]`.
- **2025-11 (`arXiv:2511.00062`, `2511.14759`):** NVIDIA releases **Cosmos-Predict2.5** (flow-based, 200M clips) + **Cosmos-Transfer2.5**; Physical Intelligence publishes **$\pi^{*}_{0.6}$** with **RECAP** offline RL `[VERIFIED]`.
- **2024–2025 (OpenAI):** **GPT-4o** (~0.3s end-to-end audio/vision/text) and **GPT-5** (unified reasoning + native multimodality) set proprietary omni baselines `[VERIFIED]`; internal architectures remain closed `[UNVERIFIED/OPEN]`.

### 1.2 Dec 2025 – Dec 2026 Frontier Timeline
- **2026-01-27 (Figure AI):** Figure releases **Helix 02**, adding **System 0** whole-body neural control (trained on >1,000h human motion + sim-to-real RL) `[VERIFIED]`.
  - Replaces >100k lines of hand-engineered C++ and completes a ~4-minute unscripted dishwasher cycle `[VERIFIED]`.
- **2026-01-29 (Google Labs):** **Project Genie** launches publicly for Google AI Ultra subscribers in the US, exposing **Genie 3** and early Genie 4 previews `[VERIFIED]`.
- **2026-01 – 2026-06 (Evaluation Wave 1):** **WorldBench** (`arXiv:2601.21282`), **HalluWorld** (`arXiv:2605.19341`), **What-If World** (`arXiv:2605.27589`), and **MMBench2** (`arXiv:2606.27326`) formalize disentangled physics, counterfactual, and hallucination evaluation `[VERIFIED]`.
- **2026-03-15 (`arXiv:2603.14482`):** Meta FAIR releases **V-JEPA 2.1**, adding a Dense Predictive Loss, deep intermediate-layer self-supervision, and multimodal tokenizers `[VERIFIED]`.
- **2026-04 (`arXiv:2604.15804`):** Alibaba introduces **Qwen3.5-Omni** (256k context, Hybrid Attention MoE, ARIA alignment) as a hosted commercial API on Alibaba Cloud Model Studio `[VERIFIED]`.
- **2026-06-01 (`arXiv:2606.02800`):** NVIDIA releases **Cosmos 3**, a Mixture-of-Transformers omnimodal world model unifying text, image, video, audio, and numerical robot control actions under `OpenMDW-1.1` `[VERIFIED]`.
- **2026-06 (`arXiv:2606.18249`):** Fudan University and Qwen Team publish **UniAR** (ICML 2026), unifying understanding and generation via a single lookup-free bitwise-quantized visual tokenizer and a diffusion decoder `[VERIFIED]`.
- **2026-H1 – H2 (VLA Industrialization):**
  - NVIDIA ships **GR00T N1.7** with commercial licensing (including surgical `GR00T-H-N1.7`) and unveils **GR00T 2** at CoRL 2026 as a world-action model predicting future visual observations alongside actions `[VERIFIED]`.
  - DeepMind deploys **Gemini Robotics 2.5** and **ER 2** across multi-arm and humanoid trials (Apptronik Apollo, Mercedes-Benz factory lines) `[VERIFIED]`.
- **2026-10 (`arXiv:2610.08791`, `arXiv:2610.33565`, `VLALagBench`):** **World Models' Last Exam in Physics**, **WorldFailBench**, and **VLALagBench** expose physics-consistency, failure-boundary, and inference-latency gaps `[VERIFIED]`.
- **2026-12 (`arXiv:2612.06732`):** *Unified Continuous Diffusion for Multimodal Modeling* explores continuous diffusion for both text and images to eliminate AR-vs-diffusion optimization conflicts `[VERIFIED]`.

---

## 2. Deep Mechanism Archaeology

### 2.1 Mixture-of-Transformers (MoT) & AR+Diffusion Fusion
1. **Modality-Decoupled Parameters, Shared Attention (`MoT`):**
   - Naive dense transformers suffer gradient interference when mixing discrete text cross-entropy with continuous image diffusion losses `[VERIFIED]`.
   - Meta's **Mixture-of-Transformers (MoT)** (Liang et al.) decouples non-embedding weights (FFN, QKV projections, LayerNorm) by modality while preserving global self-attention over the unified token sequence `[VERIFIED]`.
   - In hybrid *Transfusion* setups (AR text + image diffusion), MoT matches dense baselines at ~1/3 FLOPs `[VERIFIED]`.
2. **Production Scale-Up (`BAGEL`, `Cosmos 3`, `Show-o2`, `Ming-Omni`):**
   - **BAGEL** (7B active / 14B total, Qwen2.5 + SigLIP-NaViT) routes understanding/reasoning and visual generation tokens through MoT experts `[VERIFIED]`.
   - **Show-o2** pairs AR text with flow-matching image/video paths over a 3D causal VAE via dual-path spatial-temporal fusion `[VERIFIED]`.
   - **Ming-Omni** routes text, image, audio, and video through its `Ling` MoE LLM with modality routers `[VERIFIED]`.
   - **Cosmos 3** extends MoT to bridge language, video, audio, and continuous action trajectories `[VERIFIED]`.
3. **Tokenizer Unification (`Janus-Pro` $\to$ `UniAR`, `Emu3.5`):**
   - **Janus-Pro** avoids understanding-vs-generation interference by splitting encoders (SigLIP-L vs. VQ) `[VERIFIED]`.
   - **UniAR** (`arXiv:2606.18249`) removes dual-encoder fragmentation using a single lookup-free bitwise-quantized visual tokenizer, parallel bitwise prediction to shorten sequences, and a diffusion visual decoder `[VERIFIED]`.
   - **Emu3.5** converts slow AR image sampling into bidirectional parallel generation via *Discrete Diffusion Adaptation (DiDA)* `[VERIFIED]`.
4. **Streaming Omni (`Qwen2.5-Omni` $\to$ `Qwen3-Omni` $\to$ `Qwen3.5-Omni`):**
   - Thinker-Talker separates LLM text reasoning (Thinker) from real-time speech synthesis (Talker) `[VERIFIED]`.
   - **Qwen2.5-Omni** uses **TMRoPE** for audio-video timestamp alignment and a sliding-window DiT `[VERIFIED]`.
   - **Qwen3-Omni** replaces block-wise DiT with a multi-codebook causal ConvNet (`234 ms` first-packet latency) `[VERIFIED]`.
   - **Qwen3.5-Omni** adds Hybrid Attention MoE and **ARIA** (Adaptive Rate Interleave Alignment) for stable prosody `[VERIFIED]`.

### 2.2 Latent Action & World Prediction
1. **Latent-Space Prediction (`V-JEPA 2`, `V-JEPA 2.1`):**
   - Instead of reconstructing unpredictable pixel textures, JEPA predicts masked spatio-temporal patches inside an abstract latent representation `[VERIFIED]`.
   - Pre-trained action-free on >1M hours of video, **V-JEPA 2-AC** post-trains on small robot trajectory sets (DROID) for zero-shot goal-image planning without reward engineering `[VERIFIED]`.
   - **V-JEPA 2.1** (`arXiv:2603.14482`) introduces a Dense Predictive Loss, intermediate-layer self-supervision, and multimodal tokenizers `[VERIFIED]`.
2. **Pixel/Flow World Simulation (`Cosmos-Predict2.5`, `Wan2.2`, `Genie 3`):**
   - **Cosmos-Predict2.5** (`arXiv:2511.00062`) replaces DDPM with scalable flow matching over 200M curated clips, paired with **Cosmos-Transfer2.5** for Sim2Real/Real2Real domain translation `[VERIFIED]`.
   - **Wan2.2** inserts MoE layers inside video diffusion to increase motion capacity at fixed inference compute `[VERIFIED]`.
   - **Genie 3** sustains interactive 24 FPS / 720p object permanence and physics for minutes `[VERIFIED]`.
3. **World-Action Convergence (`GR00T 2`, `Cosmos 3`):**
   - Late-2026 architectures unify future-state simulation and policy output: **GR00T 2** jointly predicts future visual observations and motor actions, enabling failure anticipation and self-correction `[VERIFIED]`.

### 2.3 Flow-Matching & RL-Aligned VLA Policies
1. **Dual-System & Flow-Matching Policies (`pi0`, `GR00T N1`, `Helix 02`):**
   - A slow VLM backbone (System 2: PaliGemma 3B, Eagle-2, Gemini) handles semantic grounding, while a fast continuous action expert (System 1: flow-matching DiT or continuous action chunking) outputs `50 Hz+` smooth motor trajectories `[VERIFIED]`.
   - **Helix 02** adds **System 0** for learned whole-body locomotion + manipulation, integrating palm cameras and tactile sensors `[VERIFIED]`.
2. **Parallel Chunking (`OpenVLA-OFT`):**
   - Replacing token-by-token AR action decoding with parallel decoding, action chunking, continuous representation, and L1 regression achieves `26x` throughput and `97.1%` on LIBERO `[VERIFIED]`.
3. **Experience-Driven RL (`pi*0.6` RECAP):**
   - **RECAP** (`arXiv:2511.14759`) trains a value model over offline human demos, autonomous on-policy rollouts (successes + failures), and online human corrections `[VERIFIED]`.
   - Conditioning the VLA on computed advantages roughly halves failure rates and more than doubles throughput on real-world long-horizon tasks `[VERIFIED]`.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

- **Visual Fluency $\neq$ Physical Validity (`arXiv:2610.08791`):** *World Models' Last Exam in Physics* evaluates 40 controlled tasks (mechanics, optics, fluids, thermal/phase-change, electromagnetism, surface tension); the best video world model scores only `~57.8/100` `[VERIFIED]`.
- **Intervention Insensitivity (`arXiv:2605.27589`, `2601.21282`):** *What-If World* shows counterfactual pairs differing by one physical variable often yield nearly identical rollouts; *WorldBench* isolates failures in friction and viscosity constants `[VERIFIED]`.
- **State-Tracking & Hallucination (`arXiv:2606.27326`, `2605.19341`):** *MMBench2* and *HalluWorld* confirm world-model hallucinations cluster in low-coverage state-action regions and multi-step forward simulation `[VERIFIED]`.
- **Failure-Boundary Blindness (`arXiv:2610.33565`):** *WorldFailBench* demonstrates that video world models struggle to simulate *how and why* robotic policies fail under scene perturbations `[VERIFIED]`.
- **Latency Cliff in Physical Control (`VLALagBench`):** `~100 ms` inference latency nearly halves task success rates on moving targets; explicit CoT worsens lag unless distilled into continuous latent space (*LaRA-VLA* cuts CoT latency up to `90%`) or decoupled asynchronously (*Real-Time EXPO-FT*) `[VERIFIED]`.
- **Success-Only BC Fragility & 2026 Mitigations:** Standard VLAs suffer compounding OOD drift and execution-magnitude errors `[VERIFIED]`. Mitigations include failure-conditioned negative guidance (*AFIL*), internal-layer probes (*VLA-Tug*, *VLA-FAIL*, *Visual Signal Deficit*), and training-free magnitude correction (*CorrectVLA*) `[VERIFIED]`.
- **Open-Weight vs. Proprietary Audit Gap:** `GPT-4o`/`GPT-5`, `Veo 3/3.1`, `Genie 3`, `Helix 02`, `Gemini Robotics 2.5`, and `Qwen3.5-Omni` are closed-weight or hosted APIs; long-horizon robotics demos lack independent reproducibility `[VERIFIED]` / `[INFERRED]`.

---

## 4. Strategic Lessons for Aurelius

1. **Adopt MoT Parameter Decoupling for Multimodal Expansion:** Route modality-specific FFN, QKV projections, and LayerNorm through **Mixture-of-Transformers (MoT)** experts while sharing global self-attention, preventing text degradation and saving ~2/3 FLOPs vs. dense fusion `[INFERRED]`.
2. **Use Unified Bitwise Tokenizers Over Dual Encoders:** Follow **UniAR** (`arXiv:2606.18249`) rather than **Janus-Pro**'s split SigLIP/VQ pipeline: a single lookup-free bitwise-quantized visual tokenizer with parallel bitwise prediction + lightweight diffusion decoder unifies understanding and generation cleanly `[INFERRED]`.
3. **Prefer Latent JEPA Heads Over Pixel Reconstruction on Constrained Hardware:** On single-node compute (e.g., GB10), **V-JEPA 2/2.1** masked latent prediction avoids wasting capacity on stochastic pixel textures while yielding dense spatial-temporal features for planning `[INFERRED]`.
4. **Decouple Slow Reasoning from Fast Control:** Never run explicit autoregressive CoT inside a `50 Hz` control loop `[INFERRED]`. Pair a VLM backbone with parallel continuous action chunking (`OpenVLA-OFT`) or flow matching (`pi0`/`Cosmos 3`), and compress multi-step reasoning into continuous latents (`LaRA-VLA`) `[INFERRED]`.
5. **Train on Failures and Advantage Signals Early:** Incorporate offline RL advantage conditioning (`RECAP` / $\pi^{*}_{0.6}$) and lightweight latent failure probes (`VLA-FAIL` / `AFIL`) from the start rather than relying on success-only behavioral cloning `[INFERRED]`.

---

## 5. Verified Source Table

### 5.1 Unified Multimodal Models
| Model / Paper | Date | Type | License | Primary URL / arXiv |
| :--- | :--- | :--- | :--- | :--- |
| **Janus-Pro** | 2025-01 | Paper / Weights | MIT (code) / DeepSeek | https://arxiv.org/abs/2501.17811 / https://github.com/deepseek-ai/Janus |
| **Qwen2.5-Omni** | 2025-03 | Paper / Weights | Apache-2.0 / Qwen | https://arxiv.org/abs/2503.20215 / https://github.com/QwenLM/Qwen2.5-Omni |
| **BAGEL** | 2025-05 | Paper / Weights | Apache-2.0 | https://arxiv.org/abs/2505.14683 / https://github.com/ByteDance-Seed/Bagel |
| **Ming-Omni / Flash** | 2025-06 / late 2025 | Paper / Weights | MIT | https://arxiv.org/abs/2506.09344 |
| **Show-o2** | 2025-06 | Paper / Code | Open Research | https://arxiv.org/abs/2506.15564 |
| **Qwen3-Omni** | 2025-09 | Paper / Weights | Apache-2.0 | https://arxiv.org/abs/2509.17765 / https://github.com/QwenLM/Qwen3-Omni |
| **Emu3.5** | 2025-10 | Paper / Code | Open Research | https://arxiv.org/abs/2510.26583 |
| **Qwen3.5-Omni** | 2026-04 | Paper / API | Proprietary (Hosted API) | https://arxiv.org/abs/2604.15804 |
| **UniAR** | 2026-06 | Paper / Weights | Apache-2.0 | https://arxiv.org/abs/2606.18249 |
| **Unified Continuous Diff.** | 2026-12 | Paper | Open Research | https://arxiv.org/abs/2612.06732 |

### 5.2 World Models & Failure Benchmarks
| Model / Paper | Date | Type | License | Primary URL / arXiv |
| :--- | :--- | :--- | :--- | :--- |
| **Cosmos 1.0** | 2025-01 | Paper / Code | Open Model / Apache-2.0 | https://arxiv.org/abs/2501.03575 / https://github.com/NVIDIA/Cosmos |
| **Cosmos-Reason1** | 2025-03 | Paper / Weights | NVIDIA Open Model | https://arxiv.org/abs/2503.15558 |
| **Wan2.1 / Wan2.2** | 2025-03 / mid-2025 | Paper / Weights | Apache-2.0 | https://arxiv.org/abs/2503.20314 / https://github.com/Wan-Video |
| **Veo 3 / 3.1** | 2025-05 / late 2025 | Product | Proprietary | https://deepmind.google |
| **V-JEPA 2** | 2025-06 | Paper / Weights | MIT | https://arxiv.org/abs/2506.09985 / https://github.com/facebookresearch/vjepa2 |
| **Genie 3 / Project Genie** | 2025-08 / 2026-01 | Product / Preview | Proprietary | https://labs.google |
| **Cosmos-Predict2.5** | 2025-11 | Paper / Weights | NVIDIA Open Model | https://arxiv.org/abs/2511.00062 |
| **V-JEPA 2.1** | 2026-03 | Paper / Weights | MIT (code) / CC-BY-NC-ND (paper) | https://arxiv.org/abs/2603.14482 / https://github.com/facebookresearch/vjepa2 |
| **Cosmos 3** | 2026-06 | Paper / Weights | OpenMDW-1.1 | https://arxiv.org/abs/2606.02800 |
| **Physics / Fail Benchmarks** | 2026-01 – 2026-10 | Papers | Open Research | `arXiv:2601.21282`, `2605.19341`, `2605.27589`, `2606.27326`, `2610.08791`, `2610.33565` |

### 5.3 Robotics VLA Models
| Model / Paper | Date | Type | License | Primary URL / arXiv |
| :--- | :--- | :--- | :--- | :--- |
| **$\pi_0$** | 2024-10 | Paper / Weights | Apache-2.0 (`openpi`) | https://arxiv.org/abs/2410.24164 / https://github.com/Physical-Intelligence/openpi |
| **OpenVLA-OFT** | 2025-02 | Paper / Code | MIT | https://arxiv.org/abs/2502.19645 / https://github.com/moojink/openvla-oft |
| **Helix / Helix 02** | 2025-02 / 2026-01 | Product / Blog | Proprietary | https://www.figure.ai |
| **GR00T N1 / N1.7 / 2** | 2025-03 / 2026 | Paper / Code | Apache-2.0 (code) / NVIDIA Open Model | https://arxiv.org/abs/2503.14734 / https://github.com/NVIDIA/Isaac-GR00T |
| **Gemini Robotics 1 / 1.5 / 2.5** | 2025-03 / 2025-10 / 2026 | Paper / Product | Proprietary | https://arxiv.org/abs/2503.20020 / https://arxiv.org/abs/2510.03342 |
| **$\pi_{0.5}$** | 2025-04 | Paper / Weights | Apache-2.0 (`openpi`) | https://arxiv.org/abs/2504.16054 |
| **$\pi^{*}_{0.6}$ (RECAP)** | 2025-11 | Paper | Open Research | https://arxiv.org/abs/2511.14759 |
