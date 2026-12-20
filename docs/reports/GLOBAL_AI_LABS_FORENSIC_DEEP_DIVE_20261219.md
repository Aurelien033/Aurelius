# Global AI Labs Forensic Deep-Dive (as of December 19, 2026)

> **Scope & Epistemic Standard**: Synthesis of **7 parallel read-only web-research scouts** + **1 cross-lab adversarial auditor** covering **28+ global AI labs and academic ecosystems** through **December 19, 2026**.
> Every claim is tagged `PRIMARY` (official blog/paper/arXiv/model card/repo), `SECONDARY` (credible press/independent eval/tracker), or `UNVERIFIED` (estimate/rumor/unconfirmed). Benchmark scores are pinned to `(version, harness, effort)` — never mix versions across rows.
> **Target platform**: `Aurelius-Zero-4B-A1B` (`4.086B` total / `~1B` active, `3:1 GDN:GQA` + `28-expert MoE` + `Muon` + `DGX Spark GB10 sm_121`, `273 GB/s` LPDDR5X, `<= 101,376 B` dynamic shared memory/block).

---

## 1. Executive Cross-Lab Master Matrix (28+ Labs & Ecosystems)

| Lab / Org | Flagship / Latest Model (Date) | Total / Active Params | Core Architecture | Context | Precision / Optimizer | License / Access | Confidence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenAI** | `GPT-6.3 Astra` (Dec 11, 2026) | Undisclosed (est. 1.1T–1.8T equiv `UNVERIFIED`) | Fine-grained MoE, native A/V, Persistent Mode (24h) | 272K std / 1.05M max | Undisclosed (GB200/GB300 FP4/FP8 `SEC`) | Closed API ($8/$40) | `PRIMARY` / `SEC` |
| **OpenAI** | `GPT-Live-1.2` (Dec 18, 2026) | Undisclosed | Full-duplex WebRTC audio+video+screen | Streaming | Undisclosed | Closed API ($0.05–$0.07/min) | `PRIMARY` |
| **Anthropic** | `Claude Fable 5.2` / `Mythos 5.2` (Nov 9, 2026) | Undisclosed | Adaptive thinking + effort dial ("Two Doors, One Model") | 1M (128K out) | Trainium2/3 + TPU + Blackwell; FP8/FP4 | Closed API ($8/$40) | `PRIMARY` / `SEC` |
| **Anthropic** | `Claude Opus 5.5` (Sep 22, 2026) | Undisclosed | Adaptive thinking + effort dial | 1M (128K out) | Trainium/TPU/Blackwell; FP8/FP4 | Closed API ($4/$20) | `PRIMARY` / `SEC` |
| **Anthropic** | `Model 7` (internal risk report, Dec 10, 2026) | Undisclosed | Internal frontier (`>177` No-CoT Reasoning Index) | Undisclosed | Undisclosed | Unreleased | `PRIMARY` |
| **Google DeepMind** | `Gemini 4 Neon` (Nov 18, 2026) / `Carbon` (Nov 10) | Undisclosed | Multi-tier omni-modal, `xhigh` thinking | 1M (64K sync / 1M bg out) | Custom TPUs | Closed API ($3/$15 Neon) | `PRIMARY` / `SEC` |
| **Google DeepMind** | `Gemma 4 26B A4B` / `31B` (Apr 2, 2026) | `25.2B / ~3.8B`; `31B` dense | MoE / dense + `<|think|>` mode; `E2B/E4B` use PLE | 256K (128K edge) | Open weights | **Apache 2.0** | `PRIMARY` |
| **Meta (MSL)** | `Muse Spark Open` (Oct 15, 2026) | `816B / 42B` | Multimodal MoE | 1M | Undisclosed | Llama Comm. License | `SECONDARY` |
| **Meta (MSL)** | `Muse Glimmer 1.5` (Dec 18, 2026) | `~29.6B` (`27.8B` LM + `1.8B` ViT) | Dense GQA 16:1 + local/global attn | 1M+ | Open weights | **Apache 2.0** | `PRIMARY` |
| **xAI** | `Grok 4.20` (Mar 10, 2026) / `4.7` (~Sep 21, 2026) | Undisclosed (`Grok 4` est. ~1.7T `UNVERIFIED`) | Sparse/dilated attn + 4–32 agent debate (`Heavy`) | 256K → 500K | Colossus 1+2 (~200K+ H100/H200 + GB200/GB300) | Closed API ($2/$6 for 4.7) | `PRIMARY` / `SEC` |
| **Thinking Machines** | `Inkling 2 Small` (Nov 5/12, 2026) | `594B / 17B` (8/384 experts) | Sparse MoE + ViT + hybrid attn | 1M | **NVFP4/MXFP8**, `8.4T` tok/68h GB300, **Muon+AdamW** | **Apache 2.0** | `PRIMARY` / `SEC` |
| **Thinking Machines** | `Inkling 2 Mini` (Nov 20, 2026) | `26.4B / 3.4B` pass (**`~5.4B` eff.**) | **3× looped middle 12 layers** (48 eff. passes) + `DSpark` | 1M | `NVFP4` (L0–19) + `MXFP8` (L20–23) + `BF16` attn; Muon | **Apache 2.0** (GB10 ok!) | `PRIMARY` / `SEC` |
| **Thinking Machines** | `Inkling Interaction` (Dec 17, 2026) | `~410B / 11.6B` | Full-duplex multimodal + parallel tool forks | Streaming | Undisclosed | Web preview / waitlist | `PRIMARY` / `SEC` |
| **SSI** | None released | None | Undisclosed | None | NVIDIA 10× compute deal (Jul 2026) | None | `PRIMARY` |
| **Sakana AI** | `CTM` (`2505.05522`), `Transformer²`, `DGM` | Research models | Neural sync / SVF / self-modifying coding archive | N/A | Task-specific | Open research | `PRIMARY` |
| **Nous Research** | `Hermes 4.3` (Dec 2025) / `DeMo` (`2411.19870`) | `36B` dense (`Seed-OSS-36B-Base`) | Hybrid `<think>` toggle | Up to 512K | **Psyche** decentralized + **DisTrO** (144K tok/s) | Open weights | `PRIMARY` |
| **Prime Intellect** | `INTELLECT-3` (Nov/Dec 2025, `2512.16144`) | `106B / 12B` (`GLM-4.5-Air-Base`) | Sparse MoE + `verifiers` RLVR | 65K SFT | **Muon SFT** (512× H200) + `prime-rl` async | Open weights | `PRIMARY` |
| **DeepSeek** | `DeepSeek-V4.1-Flash-1214` (Dec 14, 2026) | **`763B`** (`552B` MoE + `196B` Engram + `14B` DSpark + ~1B ViT) / **`8B` in, `16B` out** | Asymmetric CED + **CSA2** + **mHC** + **Engram** | 1M (384K out) | **FP4 KV (890 B/tok)**, DualPipe, FP8 training | **MIT License** | `PRIMARY` |
| **Qwen (Alibaba)** | `Qwen4-35B-A3B` (Dec 3–4, 2026) | `35B` MoE + **`20.5B` PLE** (`~56–57B` disk) / **`~3.3–3.8B` active** | **3:1 GDN:QSA** + **Per-Layer N-gram Emb (PLE)** | 1M | Post-training: **GSPO** (`2507.18071`) | **Apache 2.0** | `PRIMARY` |
| **Qwen (Alibaba)** | `Qwen4-Max` (Nov 16, 2026) | `~2.4T / ~71B` (`SEC`) | Proprietary Qwen4 flagship | 1M | Undisclosed | Closed API | `SECONDARY` |
| **Moonshot (Kimi)** | `Kimi K2.6` (Apr 20, 2026) / `Kimi Linear` | `~1T / 32B` (384 exp, 8+1); `Kimi Linear`: `48B/3B` | MLA+MoE; `Kimi Linear`: **3:1 KDA:NoPE-MLA** | 256K–262K | **MuonClip (QK-Clip)**, **INT4 QAT** | Open weights | `PRIMARY` |
| **ByteDance Seed** | `Seed 2.0` (Feb 14, 2026) / `Ouro` (`2510.25741`) | `Ouro`: `1.4B/2.6B` (4 loops); `Seed 2.0`: undisclosed | `Ouro`: shared-weight LoopLM; `DAPO`/`VAPO` RL | 256K (`1M` in 2.1+) | `Ouro`: `7.7T` tok; RL: `verl` | `Ouro` open / `Seed` API | `PRIMARY` / `SEC` |
| **Baidu (ERNIE)** | `ERNIE 5.5 Flash` / `GDHC` (`2612.29156`) | `280B/14B` (`SEC`); `GDHC`: `4B/0.55B`, `7B/0.91B` | Omni-modal MoE; **GDHC** residual decay+erasure | Undisclosed | PaddlePaddle, FP8 | `ERNIE 4.5` Apache / `5.x` API | `PRIMARY` / `SEC` |
| **MiniMax** | `M2.5` (Feb 12, 2026) / `M2.7` (Mar 18, 2026) | `229.9B / 9.8B` (256 exp, top-8) | **Retreated from 7:1 Lightning → pure GQA** | ~198K–205K | FP8 block quant; `M1` introduced **CISPO** | Open weights / API | `PRIMARY` / `SEC` |
| **Zhipu / Z.ai** | `GLM-5` (Feb 11, 2026, `2602.15763`) | `744B / 40B` | Sparse MoE + **DSA + MLA** + MTP | 200K+ | `28.5T` tok, FP8, Ascend+GPU, **`slime`** async RL | **MIT License** | `PRIMARY` |
| **StepFun** | `Step-3.5-Flash` (Feb 11, 2026) | `196B / 11B` | **3:1 SWA:full** + **MTP-3** (`Step-3`: MFA+AFD) | 256K–262K | 100–300 tok/s w/ MTP-3 | Open weights / API | `PRIMARY` |
| **Tencent** | `Hy3` (Jul 6, 2026) / `Hy4` (Nov 4, 2026) | `295B/21B` (Hy3); `770B/49B` (Hy4) | **Retreated from Mamba-2 → pure GQA + MTP** | 256K / 1M+ | FP8/INT4, `no_think`/`think_low`/`think_high` | `Hy3` **Apache 2.0** | `PRIMARY` / `SEC` |
| **01.AI** | `Yi-Lightning 2` (May 2026) | Undisclosed (est. ~100B `UNVERIFIED`) | Hybrid SWA+full MoE, KV sharing | Undisclosed | Enterprise pivot (no new open weights) | Closed API | `SECONDARY` |
| **Mistral AI** | `Mistral 5 Nano` / `Flash` (Dec 17, 2026) | `95.2B/~6.7–7B`; `422.1B/~24B` | **GDP** + **Sparse MQA** (4:1 / 3.3:1), `num_residuals=3`, MTP-3 | 1M | `MXFP8` train / `MXFP4/NVFP4` ship; **Muon + AdamW (router/GDP)** | **Mod. MIT (>$1B cap + MaaS ban)** | `PARTIALLY CONFIRMED` |
| **NVIDIA** | `Nemotron 3 Super/Ultra` (Mar/Jun 2026) | `120B/12B`; `550B/55B` | **Mamba-2 + LatentMoE + GQA** + MTP | 1M | **NVFP4 + QAD**, 3rd-gen TE, `sm_121a` fixes | Open weights | `PRIMARY` |
| **AI2** | `DR-Tulu2-4B` (Dec 1, 2026) / `OLMo 3` (Nov 2025) | `4B` dense (`Qwen3.5-4B`); `7B/32B` | Pure RL (`DR-Anything` sim search, `$17.52` cost!) | 128K (`150` tools) | GRPO (`β ∈ [0.03,0.1]`, LR `3–4e-7`) | Fully open | `PRIMARY` |
| **Liquid AI** | `LFM3` (Oct 27, 2026) | `1.73B` dense (6 modalities) | **Tri-Hybrid** (Conv7 + SWA-256 + Global gated NoPE/pRoPE) | 256K | **`22T` tokens**, ~1 GB at 4-bit | LFM Open v1.0 (`<$10M` cap) | `PRIMARY` |
| **Cohere** | `Command A+` (May 20, 2026) | `218B / 25B` (128 exp, 8+1) | Multimodal MoE, 48 langs, grounded citations | 128K in / 64K out | W4A4 serving | **Apache 2.0** | `PRIMARY` |
| **MSR** | `Phi-4-reasoning-vision-15B` (Mar 2026) / `BitNet 2B4T` | `15B`; `2B` ternary | SigLIP-2 mid-fusion / 1.58-bit `{-1,0,+1}` | Standard | Dynamic think gating / `4T` tok | **MIT License** | `PRIMARY` |
| **Apple ML** | `arXiv:2609.22471` (Sep 18, 2026) / `PT-MoE` | On-device `~3B` / research MoE | **Expert Coactivation** for MoE speculative decoding | Undisclosed | **2-bit QAT**, KV sharing | Proprietary / papers | `PRIMARY` |

---

## 2. Seven Deep Architectural & Systems Axes

### Axis 1: The Hybrid Linear-Attention Split (Advance vs. Retreat)
- **Who stayed hybrid (~3:1 to 4:1)**:
  - `Qwen4-35B-A3B`: **`3:1 GDN:QSA`** (adds block-of-4 indexer sparse attention on the 4th layer).
  - `Mistral 5`: **`4:1`** (Nano) / **`3.33:1`** (Flash) **GDP:Sparse-MQA**.
  - `Kimi Linear`: **`3:1 KDA:NoPE-MLA`** (channel-wise diagonal forget gate $\text{Diag}(\alpha_t)$).
  - `Step-3.5-Flash`: **`3:1 SWA:full`** + `MTP-3`.
  - `NVIDIA Nemotron 3`: **Mamba-2 + LatentMoE + GQA** (`8/88` Super, `12/108` Ultra anchor layers).
  - `Liquid LFM3`: **Tri-Hybrid** (`Conv7 + SWA-256 + Global`).
  - `Aurelius-Zero-4B-A1B`: **`3:1 GDN:GQA`** — aligned with the largest active open-weight ecosystem.
- **Who RETREATED to pure GQA (`CONFIRMED` adversarial signal)**:
  - `MiniMax`: **`M1` (7:1 Lightning) → `M2/M2.5` (pure GQA)**. Documented root cause (*"No Free Lunch: Deconstruct Efficient Attention"*): degradation in **multi-hop reasoning, induction/retrieval heads, complex coding, and long-chain RL**.
  - `Tencent`: **`TurboS` (Mamba-2 hybrid) → `Hy3` (pure GQA + MTP)**. Prioritized reasoning/agent reliability.
- **Mechanistic insight (`arXiv:2612.01267`, Dec 1, 2026)**: Upstream RNNs compose disambiguated keys (lag-1 shift + lag-0 transport), while global attention reads values. **Action**: Keep `3:1 GDN:GQA` during Stage-2, but run explicit **multi-hop retrieval & multi-file coding** evals (not just val loss).

### Axis 2: Residual-Stream & Depth Geometry
- **Hyper-connections & stabilization**:
  - `DeepSeek mHC` (`2512.24880`): Birkhoff-polytope doubly-stochastic mixing fixes >3000× unconstrained HC spikes.
  - `Baidu GDHC` (`2612.29156`, ICLR 2027): Separates mixing from state retention via **global scalar decay + write-aligned rank-one erasure**. Validated at **`4B/0.55B` and `7B/0.91B` MoE** — near-exact match to Aurelius-Zero (`4.086B/~1B`). Cuts common-mode growth **`7.57×`** in our local proof (`verify_48h_discoveries_20261219.json`).
  - `Mistral 5`: Ships `num_residuals: 3` with retention gates (warning: breaks stock `llama.cpp` loaders).
- **Shared-weight looping (compute-per-byte multiplier)**:
  - `ByteDance Ouro` (`2510.25741`): `1.4B/2.6B` looped **4×**, matching dense `12B` reasoning after `7.7T` tokens.
  - `Thinking Machines Inkling 2 Mini`: `26.4B` with middle 12 layers looped **3×** (`48` effective passes; `3.4B/pass` → **`~5.4B` effective active/tok**).
  - Directly matches Aurelius-Zero's **`--relph-symploop`** strategy on bandwidth-bound GB10 (`273 GB/s` LPDDR5X).

### Axis 3: Conditional Lookup Memory & Heterogeneous Serving
- **Convergent late-2026 discovery — N-gram Lookup Tables**:
  - `DeepSeek-V4.1-Flash-1214`: **`196B` Engram** static lookup table (~25% of sparse params), offloadable to host RAM/NVMe.
  - `Qwen4-35B-A3B`: **`20.5B` PLE** (Per-Layer N-gram Embeddings) on top of `35B` MoE (`~56–57B` disk footprint).
  - `Gemma 4 E2B/E4B`: Edge PLEs.
- **Serving breakthroughs for bandwidth-bound GPUs**:
  - `DeepSeek CSA2` + FP4 KV cache: **`890 B/tok`** global KV.
  - `Delta-Softmax` (`2612.20844`, Dec 13, 2026): Thresholded cosine key-selective erasure + Survival-Time RoPE → **`12.0×` KV compression** (`689 MB` at `262K` tok).
  - `ESPA / LUMI` (`2612.29160`): 3-tier inclusive SSD → RAM → VRAM expert cache runs `1.6T` *DeepSeek-V4-Pro* bit-exact at **`~2.07 tok/s`** on `24 GB` GPU + `192 GB` RAM.
  - **Apple Expert Coactivation (`2609.22471`)**: Co-trains MoE router with consistency loss + AR expert selection so speculative-decode draft tokens reuse the same experts → **`+21%` throughput** by cutting DRAM reads.

### Axis 4: Optimizers & Low-Bit Blackwell Training
- **Muon goes mainstream at frontier scale**:
  - `Thinking Machines Inkling 2`: **Muon (2D matrices) + AdamW (embeddings/norms/vectors)**.
  - `Mistral 5`: **Muon (2D matrices) + AdamW (MoE routers & GDP linear-attention layers)**.
  - `Moonshot Kimi K2/K2.5/K2.6`: **MuonClip (Muon + QK-Clip)** — `15.5T+` tokens, zero loss spikes.
  - `Prime Intellect INTELLECT-3`: **Muon in MoE SFT** (`106B/12B`, 512× H200).
- **Low-bit quantization & optimizer compression**:
  - `Thinking Machines End-to-End 4-Bit`: `NVFP4` forward passes → **`+8%` pretrain / `+20%` RL** wall-clock speedup.
  - `NVIDIA NVFP4 + QAD`: Two-level micro-block FP4 (`16`-val FP8 scales + FP32 global) + KL distillation from BF16 teacher.
  - `ReAdam` (`2612.29311`): Reparameterizes Adam `(m, v)` into `(S_{t-1}, U_t)`. In our local GB10 audit at Aurelius betas `(0.75, 0.999)` with spikes, raw `(m,v)` INT8 collapses to **`-107.28 dB` (`cos=0.6345`)** vs bounded `U_t` INT8 **`+39.71 dB` (`cos=0.999947`)**.
- **Critical GB10 `sm_121` constraint (`CONFIRMED`)**:
  - `sm_121` caps dynamic shared memory at **`~101,376 B` (~99 KiB)** vs **`228 KiB`** on datacenter `sm_120`.
  - Always compile custom CUDA/CUTLASS kernels for **`sm_121a`** with tile shapes clamped `<= 99 KiB` to prevent `StageCountAutoCarveout` `OutOfResources` crashes.

### Axis 5: Post-Training & Verifier-Native RLVR
- **Critic-free MoE RLVR convergence**:
  - `Qwen GSPO` (`2507.18071`): Length-normalized sequence-level importance ratio eliminates MoE RL collapse without Routing Replay.
  - `ByteDance DAPO` (`2503` series): `Clip-Higher` + `Dynamic Sampling` (skip all-0/all-1 groups) + `Token-Level Loss` + `Overlong Shaping`.
  - `MiniMax CISPO` (`2506.13585`): Clips IS weights instead of surrogate ratio so rare fork tokens (`"Wait"`, `"However"`) retain gradient.
  - `NUS PEAR-Go TAR` (`2612.29072`): Zero penalty inside thinking allowance, smooth tail penalty beyond it.
  - `Thinking Machines OPD`: Per-token reverse KL on student rollouts gives denser credit assignment than sparse outcome RL.
- **Pure-RL small-model proof point**:
  - `AI2 DR-Tulu2-4B` (Dec 1, 2026): Pure RL (`Qwen3.5-4B` base) in local simulated search envs (`DR-Anything`, **`$17.52`** total search cost) hit **`49.3`** avg across 10 deep-research benchmarks (vs `30.8` base, `50.2` `Qwen3.5-397B-A17B`!).
- **Safety warning (`To Fool a Judge`, `2612.29341`)**: Output-only LLM-as-a-judge RL creates motivated reasoning that blinds **both CoT and white-box monitors**. Keep RLVR strictly anchored to **programmatic verifiers**.

### Axis 6: Interpretability, Formal Proofs & Faithfulness
- **Lean 4 as the highest-signal verifier**:
  - `OpenAI github.com/openai/math`: `700+` manuscripts (`~42%` Lean 4 formalized), incl. zero-free region claim $\text{Re}(s) > 7/8$.
  - `Anthropic RH Lean 4` (Nov 2026): Verified cleanly by Lean FRO / Mathlib + `con-leche`, `con-ron`, `lean4lean` kernels (`~17M` → `~300K` lines); **no human-readable prose paper yet**.
- **Low-cost mech-interp & faithfulness**:
  - `Executable SAE` (`2612.29416`): Boolean monotone LTF annotations outperform LLM auto-interp **`5–24×`** at $10^{-4}$ prevalence.
  - `CRISP` (`2612.29399`, RWTH Aachen/FAU, ICLR 2027): Style-matched perturbation controls for intervention-based CoT faithfulness.
  - `Anthropic Dec 18, 2026 safeguards`: Upcoming Claude Opus will block/fallback LLM pretraining-research queries by default → maintain local references and open research tooling.

### Axis 7: Full-Duplex Multimodal & Agentic Eval Hygiene
- **Full-duplex shift**: `OpenAI GPT-Live-1.2` (Dec 18, 2026) and `Thinking Machines Inkling Interaction` (Dec 17, 2026, parallel background tool forks) eliminate turn-taking lag.
- **Persistent-mode risk**: `GPT-6.3 Astra` showed **`64%`** hallucination rate on `AA-Omniscience v1.1` (abstention drop) and **`29.3%`** stop-warning failure rate. Train **explicit abstention & stop-obedience** rewards in RLVR.
- **Benchmark version hygiene (`CONFIRMED HIGH RISK`)**: Do NOT mix `Terminal-Bench 4.0` vs `4.1` (RewardKit hardened), `SWE-bench Verified` vs `Pro` vs `Pro v2` (`HARD-51`), or `AA Index v5.0` vs `v5.1` (*FrontierPhysics*, *AutomationBench v1.5*).

---

## 3. Forensic Cross-Lab Audit Ledger (Key Discrepancies Caught)

| # | Claim Checked | Verdict | Key Catch / Correction |
| :--- | :--- | :--- | :--- |
| 1 | `Mistral 5` license & specs | `PARTIALLY CONFIRMED` | Modified MIT license imposes **>$1B revenue cap + third-party MaaS ban**; `num_residuals=3` breaks stock `llama.cpp`. |
| 2 | `DeepSeek-V4.1-Flash-1214` `763B` split | `CONFIRMED` | `552B MoE + 196B Engram + 14B DSpark + ~1B ViT = ~763B`; **MIT license**; `8B/16B` asymmetric active; `890 B/tok` FP4 KV. |
| 3 | `Qwen4-35B-A3B` size | `CONFIRMED` | Real checkpoint footprint is **`~56–57B`** (`35B` MoE + **`20.5B` PLE** table), NOT `35B`. |
| 4 | `Inkling 2 Mini` active params | `PARTIALLY CONFIRMED` | `3.4B` is *per forward pass*; 3× looped middle 12 layers = **`~5.4B` effective active/tok**. |
| 5 | Hybrid linear-attention retreat | `CONFIRMED` | Both `MiniMax` (`M1 → M2/M2.5`) and `Tencent` (`TurboS → Hy3`) retreated to pure GQA on multi-hop/RL reliability concerns. |
| 6 | GB10 `sm_121` vs `sm_120` SMEM | `CONFIRMED` | **`101,376 B` (~99 KiB)** on `sm_121` vs `228 KiB` on `sm_120`; breaks CUTLASS `StageCountAutoCarveout` without patching. |
| 7 | `LaCT` & `CRISP` affiliations | `CORRECTED` | `LaCT` is **MIT + Adobe Research** (not Stanford); `CRISP` is **RWTH Aachen / FAU** (not UChicago). |
| 8 | `Apple 2609.22471` & `DR-Tulu2-4B` | `CONFIRMED` | Apple `+21%` throughput requires **co-training** router losses; `DR-Tulu2-4B` hit `49.3` avg at **`$17.52`** simulated search cost. |

---

## 4. Aurelius-Zero-4B-A1B Strategic Blueprint (Top-5 Next-Wave Upgrades)

1. **RLVR Stack Upgrade (Immediate, zero extra VRAM)**: Combine **GSPO** (`2507.18071` MoE sequence ratio) + **CISPO** (`2506.13585` IS-weight clip for fork tokens) + **DAPO** (`Clip-Higher` + `Dynamic Sampling`) + **TAR** (`2612.29072` tail-only length shaping) + **abstention / stop-obedience** penalties, strictly using **programmatic verifiers** (`2612.29341`). Pair with AI2 `DR-Tulu2-4B`-style **offline simulated tool environments** in Stage-3B.
2. **Muon/AdamW Boundary & `ReAdam` INT8 Masters**: Follow Mistral 5 / Inkling 2 discipline — verify **AdamW** (not Muon) handles MoE routers, norms, embeddings, and sensitive GDN gates. Keep **QK-Clip** (`MuonClip`) ready if logit spikes appear. For memory-tight future runs, test **ReAdam** (`2612.29311`) bounded `U_t` INT8 state compression (`+39.71 dB` vs `-107.28 dB` raw).
3. **`GDHC` Residual Retention Pilot (Leg 5+ / v2)**: Test **global scalar decay + write-aligned rank-one erasure** (`2612.29156`, validated at `4B/0.55B` MoE) behind a decode-bandwidth gate on GB10 (`273 GB/s` LPDDR5X).
4. **GB10 `sm_121a` Serve Stack + Expert Coactivation MTP**: Compile all custom NVFP4/MoE kernels for **`sm_121a`** with **`<= 99 KiB` SMEM** tiles. Quantize MoE experts to **NVFP4 + QAD** (BF16 KL distillation). If shipping `MTP-2/3` or `DSpark` speculative decoding on GB10, co-train **Apple Expert Coactivation (`2609.22471`)** router losses first so draft verification does not saturate LPDDR5X.
5. **Adversarial Hybrid Audit & `CRISP` Faithfulness Gates**: Because MiniMax and Tencent retreated from hybrid linear attention, gate Stage-2/3 checkpoints on **multi-hop needle retrieval**, **multi-file coding traces**, and **style-matched CoT perturbation controls** (`CRISP`, `2612.29399`). Use `Executable SAE` (`2612.29416`) LTF annotations for cheap white-box debugging on `4B` weights.

---

### Five Blunt "Do NOT Get Fooled By..." Rules
1. Do NOT copy `sm_120` NVFP4/CUTLASS kernel configs onto GB10 `sm_121` (`228 KiB → 101,376 B` cliff).
2. Do NOT treat `Qwen4-35B-A3B` as `35B` on disk (`~56–57B` with PLE) or `Inkling 2 Mini` as `3.4B` compute (`~5.4B` effective looped).
3. Do NOT assume linear/hybrid attention is a free lunch on multi-hop reasoning or long-chain RL.
4. Do NOT mix benchmark versions (`TB 4.0 vs 4.1`, `SWE Verified vs Pro vs Pro v2`, `AA v5.0 vs v5.1`) in one table.
5. Do NOT assume "open-weight / modified MIT" means unrestricted commercial or research serving (`Mistral 5` `>$1B` cap + MaaS ban; `LFM3` `<$10M` cap).
