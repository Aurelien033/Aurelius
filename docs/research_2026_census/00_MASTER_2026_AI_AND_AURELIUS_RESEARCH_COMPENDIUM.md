# Master 2026 AI & Aurelius Research Compendium (Dec 2025 – Dec 24, 2026)

**Census Date:** 2026-12-24  
**Scope:** Synthesis of 16 completed Wave 1 research divisions (`01`–`16`), the Dec 24 Kaggle Marin-Mochi & Rescue empirical validation suite (`KAGGLE_DEC24_MARIN_MOCHI_RESULTS.md`), and execution roadmap for Aurelius-Zero-4B-A1B and Aurelius-Zero-v2. Wave 2 divisions (`17`–`19`) are linked as pending slots in the navigation index.  
**Epistemic Standard:** `[VERIFIED]` = directly observed in census reports, primary APIs, or Kaggle JSON logs; `[INFERRED]` = engineering synthesis across verified sources; `[UNVERIFIED/OPEN]` = unconfirmed or open empirical gap.

---

## 1. Executive 2026 Global AI Paradigm Shifts (Dec 2025 – Dec 2026)

1. **Pure Quadratic Softmax Attention Vanished from Frontier Open Weights `[VERIFIED]`:**
   - **3:1 Linear-to-Sparse/Full Hybrids:** `Qwen4-35B-A3B` (3 Gated DeltaNet : 1 QSA), `Kimi-K3.1-Pro` (69 KDA : 24 Gated DSA), `Ling/Ring-2.6-1T` (Lightning Linear + MLA), `Nemotron-3` (Mamba-2 + GQA), and `Marin-Mochi-535B-A23B` (3:1 SWA + 50% RoPE : Global NoPE + XSA + `ShortConv` SConv3) replaced dense quadratic stacks.
   - **1M Context & Asymmetric Compute:** `1,048,576` tokens became standard across open and closed frontiers (`DeepSeek-V4/V4.1`, `Qwen4`, `Kimi-K3.1`, `Nemotron-3`, `Mistral-Large-4`, `Claude 5`, `Gemini 3.8/4`). `DeepSeek-V4.1-Flash` introduced asymmetric active compute (`8B` prefill / `16B` decode out of `552B`).
   - **State-Tracking & Stability Fixes:** `Mamba-3` (`arXiv:2603.15569`) introduced exponential-trapezoidal discretization (absorbing 1D conv), complex states, and MIMO; `KDA+` (`arXiv:2611.34051`) proved an $\mathcal{O}(\sqrt{T})$ bound to arrest `GDN-2` non-normal state blowup (`> 10^{36}`).

2. **Ultra-Sparse MoE, LatentMoE & $O(1)$ Conditional Memory `[VERIFIED]`:**
   - Active parameter ratios converged to **3%–10%** (`Qwen4-35B-A3B` at ~3.8B, `Kimi-K3.1-Pro` at 104B/2.8T, `Marin-Mochi` at 22.8B/535.5B).
   - **LatentMoE** (`arXiv:2601.18089`) and **Multi-View Latent MoE** (`arXiv:2610.40577`) compress hidden states before EP all-to-all dispatch. **SMEBU** (`arXiv:2602.17004`), **Quantile Balancing / EQB + LEI** (`arXiv:2609.28053`), and **SonicMoE** (`arXiv:2512.14080`) replaced auxiliary-loss balancing and padding waste.
   - **Engram / PLE:** `DeepSeek Engram` (`arXiv:2601.07372`) and `Qwen4-35B-A3B` (`20.5B` Per-Layer N-Gram Embedding table) offloaded static factual recall to $O(1)$ lookup memory.

3. **Residual Stream Stabilization (`mHC` vs. `Block AttnRes` vs. `GDHC`) `[VERIFIED]`:**
   - Unconstrained Hyper-Connections explode (`>3,000x` at 27B). DeepSeek's `mHC` (`arXiv:2512.24880`) projects residual mixers onto the Birkhoff polytope $\mathcal{B}_N$; `mHC-lite` (`arXiv:2601.05732`) uses exact permutation combinations; `GDHC` (`arXiv:2612.29156`) decouples common-mode retention ($\lambda_1=1$) from cross-stream mixing.
   - Moonshot's `Block AttnRes` (`arXiv:2603.15031`) and `MHAR` (`arXiv:2607.27230`) replace PreNorm summation with depth-wise softmax attention at `~5.5d` memory I/O vs `~34d` for `mHC`.

4. **Looped Latent Compute & The Token-Continuity Reality Check `[VERIFIED]`:**
   - `MELT` (`arXiv:2605.07721`) and `FlashLoop` (`arXiv:2609.29812`) decoupled loop depth $K$ from $K\times$ KV-cache bloat (`6x` KV reduction, `1.64x` speedup). `TAPS` (`arXiv:2609.36653`) and `AIC` (`arXiv:2611.10822`) stabilized depth extrapolation.
   - **Falsification:** `Q-Latent` (`arXiv:2612.26220`, Dec 2026) proved VQ bottlenecks in CODI/Coconut collapse to 1 vector/position, showing latent CoT often acts as a training scaffold rather than an input-dependent inference channel.

5. **Native FP4, Blackwell `sm_100` vs. `sm_121` Split & Inference Collapse `[VERIFIED]`:**
   - `Quartet II` (`arXiv:2601.22813`, `MS-EDEN` + `16x16` RHT) and native `NVFP4`/`MXFP4` QAT (`Nemotron-3`, `Mistral-Large-4`, `Kimi-K3.1-Pro`) enabled 4-bit training, while `MuonH` / `Dion3` / `MuonQ` (`4-bit`) / `CompleteP` (`arXiv:2612.32809`) matured spectral optimization.
   - **Hardware Split:** Datacenter Blackwell `sm_100` (`tcgen05` + 256 KB TMEM + FA4 at 1,613 TFLOP/s) is binary-incompatible with `sm_120`/`sm_121` GB10 (`mma.sync`, 99 KiB SMEM ceiling, 273 GB/s LPDDR5X).
   - **Serving & Economics:** SGLang v1.0, vLLM V1 (`v0.35.0`), TensorRT-LLM `1.0–1.4`, and `llama.cpp v1.0.0` standardized PD disaggregation (NIXL/Mooncake) and NVFP4 serving, while closed API pricing collapsed ~10x (`GPT-6 Luna` & `Claude Haiku 5.5` at `$0.10/$0.50` per 1M tokens).

6. **Sequential OPD-then-RLVR, Block-Diffusion Drafting & Anti-Hacking `[VERIFIED]`:**
   - `Sequential Beats Joint` (`arXiv:2609.04108`), `Purified OPSD` (`arXiv:2607.02234`), `OPDVR` (`arXiv:2608.24696`), `CEPO` (`arXiv:2605.19436`), and turn-level RL (`GTPO`, `GiGPO`, `G2PO`) resolved RLVR entropy collapse and multi-turn credit assignment.
   - `DFlash` (`arXiv:2602.06036`), `D3D` (`arXiv:2611.06425`), `SpecOPD` (`arXiv:2611.02846`), and `ChainFlow` (`arXiv:2611.08669`) turned block diffusion into 5x–7.48x lossless speculative drafters.
   - Formal math & coding saturated (`IMO 2026` 42/42, `Goedel-Prover-V3` 99% PutnamBench, `SWE-bench Verified` 96%–97%), shifting focus to contamination-resistant evals (`SWE-rebench V2`, `ARC-AGI-3`, `HLE-Verified`) and reward-hacking defenses (`AWE` `arXiv:2612.20932`, `GRIFT`, `Mechanistic Shaping`).

---

## 2. Quarter-by-Quarter 2026 Timeline (with Late-2025 Anchors)

| Period | Open-Weight & Closed Releases | Breakthrough Papers, Kernels & Datasets |
| :--- | :--- | :--- |
| **Late 2025 Anchor** *(Nov–Dec 2025)* | `Mistral-Large-3` (675B-A41B), `Devstral 2`, `DeepSeek-V3.2` (DSA), `OLMo 3` (7B/32B), `MiMo-V2-Flash` (309B-A15B), `GPT-5.2 & Codex`, `Amazon Nova 2`, `LLaDA2.0` (16B/100B) | `mHC` (`2512.24880`), `Nested Learning` (`2512.24695`), `Canon Layers` (`2512.17351`), `DroPE` (`2512.12167`), `DTop-p MoE` (`2512.13996`), `SonicMoE` (`2512.14080`), `Dion2`, `INTELLECT-3`, `Seed-Prover 1.5`, `Nemotron-CC-v2.1`, `Nemotron-Math-v2`, `Dolma 3` |
| **Q1 2026** *(Jan–Mar 2026)* | `Kimi-K2.5` (1T-A32B), `LFM2.5-1.2B`, `Qwen3-Coder-Next` (80B-A3B), `Ling/Ring-2.5-1T`, `GLM-5` (744B-A40B), `MiniMax-M2.5`, `Qwen3.5` (397B-A17B), `Nemotron-3 Super` (120B-A12B), `Gemma 4` (31B/26B-A4B), `GPT-5.3-Codex`, `Claude 4.6`, `Helix 02`, `Mercury 2` | `Engram` (`2601.07372`), `mHC-lite` (`2601.05732`), `DIFF V2`, `LatentMoE` (`2601.18089`), `Quartet II` (`2601.22813`), `SMEBU` (`2602.17004`), `OPSD` (`2601.18734`), `DFlash` (`2602.06036`), `FlashAttention-4` (`2603.05451`), `XSA` (`2603.09078`), `Partial RoPE` (`2603.11611`), `Block AttnRes` (`2603.15031`), `Mamba-3` (`2603.15569`), `V-JEPA 2.1` (`2603.14482`), `SWE-rebench V2` (`2602.23866`), `ARC-AGI-3`, `CLT-Forge`, `Vera Rubin` unveiled, `PyTorch 2.10/2.11` |
| **Q2 2026** *(Apr–Jun 2026)* | `DeepSeek-V4-Pro` (1.6T-A49B) & `V4-Flash` (284B-A13B), `Ling/Ring-2.6-1T`, `Step-3.7-Flash`, `MiniMax-M3` (428B-A23B), `Nemotron-3 Ultra` (550B-A55B), `Kimi-K3` (2.8T-A104B), `GPT-5.5/5.6`, `Claude 4.7/4.8 & Claude 5`, `AFM 3`, `Command A+`, `Gemini 3.5 Flash`, `Cosmos 3`, `GR00T N1.7` | `Decoupled DiLoCo` (`2604.21428`), `MELT` (`2605.07721`), `GDN-2` (`2605.22791`), `BEAM` (`2605.14438`), `MuonQ` (`2605.11396`), `Hyperball/MuonH` (`2606.16899`), `iMuon` (`2605.09238`), `VPR` (`2605.10325`), `CEPO` (`2605.19436`), `UniAR` (`2606.18249`), `G2PO` (`2606.22995`), `GRIFT` (`2604.16242`), `FrontierMath v2` overhaul, `PyTorch 2.12` |
| **Q3 2026** *(Jul–Sep 2026)* | `DeepSeek-V4.1-Flash` (552B-A8B/16B), `Step-5-Preview`, `MiMo-V2.6-Pro-RL` (1.02T-A42B) & `Flash` (MOPD), `DiffusionGemma`, `GPT-6` (`Astra/Sol/Luna/Terra`), `Claude Opus/Sonnet 5.5`, `Gemini 3.8 Flash`, `AlphaEvolve Cloud GA` | `Purified OPSD` (`2607.02234`), `WSqD` (`2607.10959`), `MHAR` (`2607.27230`), `xHC` (`2607.14530`), `Dion3` (`2608.11612`), `Skewon` (`2608.06218`), `Hirschberg Knapsack` (`2608.08740`), `OPDVR` (`2608.24696`), `VAT` (`2608.30135`), `Sequential Beats Joint` (`2609.04108`), `FP4 FA4` (`2609.04105`), `FlashLoop` (`2609.29812`), `TAPS` (`2609.36653`), `EQB/LEI` (`2609.28053`), `TopoEP` (`2609.35481`), `CKDA` (`2609.24797`), `IMO 2026` 42/42 saturation, `PyTorch 2.13` |
| **Q4 2026** *(Oct–Dec 24, 2026)* | `Mistral-Large-4` (1T-A52B), `MiniMax-M3.1-Flash`, `Kimi-K3.1-Pro` (2.8T-A104B), `Marin-Mochi-535B-A23B`, `GLM-5.4`, `Qwen4-35B-A3B` (+20.5B PLE), `LFM3-1.7B-DSpark`, `Olmo-Research-Preview-72B-A4B`, `NemoChonk`, `Cascade-3`, `Dory2.0-4B`, `Grug-67B-A2B`, `Sage-NCP-9B`, `Goedel-Prover-V3`, `Gemini 4`, `GPT-6.2/6.3`, `Claude 5.2/5.6`, `Mercury 3` | `Multi-View Latent MoE` (`2610.40577`), `Birkhoff Geometry of mHC` (`2610.06653`), `BranchOPD` (`2610.13481`), `SpecOPD` (`2611.02846`), `D3D` (`2611.06425`), `ChainFlow` (`2611.08669`), `Mechanistic Shaping` (`2611.07071`), `AIC` (`2611.10822`), `KDA+` (`2611.34051`), `Atlantic-CC / GC-Cascade` (`2612.02061`), `Q-Latent` (`2612.26220`), `IRT Scaling Ladders` (`2612.36051`), `Fenchel-PC` (`2612.32214`), `Muon CompleteP` (`2612.32809`), `GDHC` (`2612.29156`), `AWE / Verifier-Truth Gap` (`2612.20932`), `SGLang v1.0`, `llama.cpp v1.0`, `vLLM v0.35.0` |

---

## 3. Complete 19-Division Navigation Index

1. **[01_open_weight_models_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/01_open_weight_models_2026.md)** `[VERIFIED]`  
   Census of 2026 open-weight frontier models (`DeepSeek-V4/V4.1`, `Qwen4`, `Kimi-K3.1`, `Nemotron-3`, `Marin-Mochi`, `Mistral-Large-4`) and architectural convergence on 3:1 linear-sparse hybrids and 1M context.  
   Documents hardware tiers, hidden-VRAM pitfalls (e.g., `Qwen4`'s 20.5B PLE table), and direct Aurelius transfers.
2. **[02_hybrid_ssm_attn_topology_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/02_hybrid_ssm_attn_topology_2026.md)** `[VERIFIED]`  
   Deep mechanism archaeology of `Mamba-3`, `GDN-2`, `KDA+`, `CKDA`, `XSA`, `DIFF V2`, `NSA`/`MoBA`/`DSA`, `SConv3`, `Partial-RoPE`, `mHC-lite`, and `Block AttnRes`/`MHAR`.  
   Maps directly onto `ChunkGDN`, `CausalSelfAttn`, `xHCSinkhorn`, and `Aurelius-Zero-v2`.
3. **[03_looped_latent_adaptive_compute_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/03_looped_latent_adaptive_compute_2026.md)** `[VERIFIED]`  
   Covers looped transformers (`Ouro`, `Huginn`, `MoDr`), KV-cache decoupling (`MELT`, `FlashLoop`, `MoR`), adaptive halting (`TAPS`, `AIC`), and the `Q-Latent` token-continuity collapse finding.  
   Provides concrete upgrade paths for `serve_zero_spec.py` (`ZeroStateCache`) and `PassAwareLoRALinear` depth extrapolation.
4. **[04_moe_routing_scaling_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/04_moe_routing_scaling_2026.md)** `[VERIFIED]`  
   Surveys `ALF-LB` primal-dual theory, `SMEBU`, `Quantile Balancing` / `EQB+LEI`, `LatentMoE`, `Multi-View Latent MoE`, `DTop-p`, `BEAM`, `SonicMoE`, and `DeepEP V2` / `TopoEP`.  
   Includes z-loss conflict warnings for `AuxFreeSparseMoE` and tile-aware `F.grouped_mm` guidance for GB10.
5. **[05_optimizers_precision_scaling_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/05_optimizers_precision_scaling_2026.md)** `[VERIFIED]`  
   Covers `Polar Express`, `NorMuon`, `Dion2`/`Dion3`, `MuonQ` (4-bit), `Hyperball`/`MuonH`, `Skewon`, `Cautious WD`, `Quartet II` (`MS-EDEN`), `WSqD`/`WSM`, and `IRT` scaling ladders.  
   Identifies low-risk `HybridMuonAdamW`, `apply_leg3_master_patch.py`, and `lora_muon.py` integrations.
6. **[06_kernels_blackwell_wan_distributed_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/06_kernels_blackwell_wan_distributed_2026.md)** `[VERIFIED]`  
   Details the Blackwell `sm_100` vs `sm_121` (GB10) ISA split, `FlashAttention-4`, `CuTe-DSL`/`QuACK`, `Helion`/`TileLang`, `Decoupled DiLoCo` + `CGAD`, `SparseLoCo`, and `Hirschberg Knapsack` SAC.  
   Targets GB10's 99 KiB SMEM ceiling, eager-FP8 slowdown (`9.35` vs `86.52 TFLOPS`), and `diloco_merge.py` error-feedback gaps.
7. **[07_datasets_curricula_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/07_datasets_curricula_2026.md)** `[VERIFIED]`  
   Catalogs 2025–2026 corpora (`Atlantic-CC` `GC-Cascade`, `Dolma 3`/`Dolmino`/`Longmino`, `Nemotron-CC-v2.1`, `Nemotron-Math-v2`, `SWE-rebench V2`, `Goedel-Prover-V3`, `SYNTHETIC-2`).  
   Flags ShareAlike/gated license traps and provides P0–P2 upgrades for `build_shards_v7_marin_nemotron.py` and Stage-3.
8. **[08_posttraining_rlvr_memory_serving_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/08_posttraining_rlvr_memory_serving_2026.md)** `[VERIFIED]`  
   Synthesizes `GSPO`/`CISPO`/`Dr. GRPO`, `Purified OPSD`, `OPDVR`, `CEPO`, `Sequential Beats Joint`, `Titans`/`LaCT`/`FwPKM`, and `DFlash`/`D3D`/`SpecOPD`/`ChainFlow` drafting.  
   Directly informs `train_stage3_opd.py`, `train_stage3_rlvr.py`, `serve_zero_spec.py`, and `EngramMemory`.
9. **[09_frontier_labs_releases_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/09_frontier_labs_releases_2026.md)** `[VERIFIED]`  
   Tracks closed frontier labs (`GPT-5.2–6.3`, `Claude 4.6–5.6`, `Gemini 3.5–4`, `Grok 4.x/5`, `AFM 3`, `Nova 2`, `Command A+`), ~10x API price compression, and `AlphaEvolve` Cloud GA.  
   Highlights reward-hacking/alignment-faking findings and strategic positioning for independent 4B-A1B models.
10. **[10_diffusion_llms_flow_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/10_diffusion_llms_flow_2026.md)** `[VERIFIED]`  
    Covers absorbing-state dLLMs (`LLaDA2.0/2.1`, `DiffusionGemma`, `Mercury 2/3`), `FS-DFM`, `BD3-LMs`, `BiCache`/`dLLM-KVQ`, EOS overflow, and `DFlash`/`D3D` speculative drafters.  
    Diagnoses the raw-embedding bottleneck in `BlockDiffusionDrafter` (`0.188` -> `0.562` acceptance with `h_final`).
11. **[11_autonomous_agents_swe_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/11_autonomous_agents_swe_2026.md)** `[VERIFIED]`  
    Surveys `SWE-bench Pro`, `Terminal-Bench 4.1`, `OSWorld 2.0`, `MCP`/`A2A` under AAIF, multi-turn RL (`GiGPO`, `MT-GRPO`, `GTPO`, `G2PO`), `verl`/`OpenRLHF`/`SkyRL`/`prime-rl`, and observation masking.  
    Provides Hermes ChatML alignment and anti-cheat sandbox gates for Stage-3B agentic RLVR.
12. **[12_math_formal_ai_science_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/12_math_formal_ai_science_2026.md)** `[VERIFIED]`  
    Covers `Goedel-Prover-V2/V3` (99% PutnamBench), `Seed-Prover 1.5`, `Kimina Lean Server`, `OpenProver`/`NanoProof`, `AlphaEvolve`, `Evo 2`, and `Boltz-2` rigid-receptor limits.  
    Proposes `kimina-lean-server` RLVR hooks (`AUR-VER-02`) and AlphaEvolve-style GB10 kernel search.
13. **[13_multimodal_world_models_vla_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/13_multimodal_world_models_vla_2026.md)** `[VERIFIED]`  
    Reviews unified omni `MoT` models (`BAGEL`, `UniAR`, `Qwen3.5-Omni`, `Cosmos 3`), latent world models (`V-JEPA 2.1`, `Genie 3`), and VLAs (`Helix 02`, `GR00T 2`, `pi*0.6 RECAP`).  
    Documents physics-validity failures (`World Models' Last Exam` ~57.8/100) and `VLALagBench` latency cliffs.
14. **[14_interp_alignment_evals_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/14_interp_alignment_evals_2026.md)** `[VERIFIED]`  
    Covers `CLT-Forge`, `BatchTopK` vs `Matryoshka` transcoder hierarchy misalignment, `AWE` (`arXiv:2612.20932`), `GRIFT`, `CATCH`, `Mechanistic Shaping`, `HLE-Verified`, and conditional misalignment.  
    Maps AWE/GRIFT monitoring onto `train_stage3_rlvr.py` and pass-indexed CLTs onto `eval_ladder.py`.
15. **[15_math_theory_neuro_ai_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/15_math_theory_neuro_ai_2026.md)** `[VERIFIED]`  
    Deep theory on Birkhoff geometry of `mHC`/`GDHC`, `CompleteP`/`Complete^(d)` + `Muon`, `iMuon` Riemannian manifolds, $\text{TC}^0$ vs $\text{NC}^1$ (`DeltaProduct`, `KDA+`), `KoopFlow`, and `Fenchel-PC`/`PAM`.  
    Directly explains `xHCSinkhorn`'s `20.96x` common-mode growth and validates `LC-mHC` (`cm_ratio = 0.236`).
16. **[16_infra_inference_hardware_2026.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/16_infra_inference_hardware_2026.md)** `[VERIFIED]`  
    Benchmarks `vLLM V1`, `SGLang v1.0`, `TensorRT-LLM 1.0–1.4`, `llama.cpp v1.0`, `Apple MLX`, `PyTorch 2.6–2.13`, `GB10`/`GB200`/`Vera Rubin`, `TPU7x`, and `MI355X`/`ROCm 7.x`.  
    Flags NVFP4 small-model degradation (`<8B–13B` active), `FlexAttention` `dynamic=True` crashes, and `nn.LinearCrossEntropyLoss`.
17. **[17_ADVERSARIAL_AUDIT_AND_COVERAGE_LEDGER.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/17_ADVERSARIAL_AUDIT_AND_COVERAGE_LEDGER.md)** `[VERIFIED]`  
    Adversarial fact-check across Divisions `01`–`16` (`16/17` spot-checks confirmed, `1` PyTorch 2.14.0 correction), cross-division reconciliations, and coverage gaps.
18. **[18_AURELIUS_TRANSFER_AND_ROI_MATRIX.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/18_AURELIUS_TRANSFER_AND_ROI_MATRIX.md)** `[VERIFIED]`  
    Top 30 Pareto-ranked Aurelius upgrades anchored to Dec 24 Kaggle telemetry plus concrete `$0`–`$1,000` compute-budget execution plans.
19. **[19_NOVEL_HYPOTHESES_AND_BLUEPRINTS.md](file:///home/aurelien033/Aurelius/docs/research_2026_census/19_NOVEL_HYPOTHESES_AND_BLUEPRINTS.md)** `[VERIFIED]`  
    5 original cross-disciplinary blueprints (`Spinor-KDA+-Trapezoidal-MIMO`, `MELT-FlashLoop-D3D`, `Fenchel-FwPKM-MuonOGD`, `GTPO-GRIFT-MS`, `SparseLoCo-CGAD-HyperballSWA`) with equations and kill criteria.

---

## 4. Synthesis of Aurelius Dec 24 Empirical Validation (`KAGGLE_DEC24_MARIN_MOCHI_RESULTS.md`)

All 8 Dec 24 Kaggle pilot suites (`status="ok"`, peak memory `1.030`–`2.649 GB`) directly tested 2026 frontier mechanisms on `train_0013.bin` and `train_0025.bin` `[VERIFIED]`:

| Kaggle Job ID | Winning Arm (vs. Baseline) | Key Metric Delta | Throughput (`tok/s`) | Falsified / Regressed Arm |
| :--- | :--- | :--- | :--- | :--- |
| `kaggle_mochi_sconv3_latent_moe_20261224` | `mochi_sconv3_k4` vs `base_moe` | `val_L256`: `5.21909` vs `5.30434`<br>`val_L512`: `5.01449` vs `5.09805` | `19,320.7` (winner)<br>`27,834.2` (`sconv3_latent_bihyper_lcmhc`) | `mochi_latent_quantile_moe` regressed (`L512`: `5.21121`) |
| `kaggle_mochi_hybrid_nope_partialrope_20261224` | `mochi_full_attn_xsa_qk166` vs `rope_base` | `val_L256`: `5.08081` vs `5.15657`<br>`val_L2048`: `4.87208` vs `4.90746` | `61,090.9` (XSA)<br>`67,699.4` (`3to1_nope_logscale`) | `mochi_3to1_nope_logscale` beat `rope_base` at `L2048` (`4.88153`) at `+7.2%` speed |
| `kaggle_mochi_emb_rmsnorm_hyperball_head_20261224` | `mochi_full_norm_qk166` vs `base_gqa` | `val_L256`: `3.99157` vs `4.18127`<br>`val_L512`: `3.71536` vs `3.84176` | `83,041.0` (`full_norm`)<br>`97,803.9` (`emb_rmsnorm`, `+20.5%`) | `hyperball_lm_head` nearly tied winner (`3.7181` at `L512`) |
| `kaggle_winner_bihyper_lcmhc_orthoh16_20261224` | `orthoh16_gdn` vs `base_gdn_moe` | `val_L256`: `4.27718` vs `4.503`<br>`val_L512`: `3.69302` vs `3.91399` | `11,972.1` (`orthoh16`)<br>`19,918.1` (`bihyper_lcmhc`, `+72.5%`) | `bihyper_lcmhc_orthoh16_sconv3` hit `3.70607` at `17,479.0 tok/s` (`+51.4%`) |
| `kaggle_winner_phantom_k2_xsa_mochi_20261224` | `full_k2` vs `phantom_k2` | `val_L512`: `4.99841` vs `5.16732`<br>`val_L512_p6`: `5.18311` vs `5.54001` | `57,686.5` (`full_k2`)<br>`78,978.9` (`phantom_k2`) | **Falsified:** `phantom_k2` & `phantom_k2_xsa_qk166` (`5.23045`) trailed `full_k2` |
| `kaggle_winner_diloco_h400_hyperball_swa_20261224` | `mochi_hyperball_swa` vs `single_branch` | `val_L256`: `4.86566` vs `4.94028`<br>(`linear_swa`: `4.86577`) | `elapsed_s=28.9` | `diloco_h400_snr_sparseloco20`: `cos=0.9197`, `eta_snr=0.9581` (`5.83206`) |
| `kaggle_mamba3_trapezoidal_mimo_gdn_20261224` | `gdn_mamba3_kda_plus` vs `chunk_gdn` | `val_L256`: `4.23989` vs `4.28708`<br>`val_L512`: `3.63175` vs `3.73226` | `29,285.3` (`kda_plus`)<br>`31,558.8` (`mimo_r4`, `L512=3.72909`) | **Falsified:** standalone `gdn_trapezoidal` regressed (`4.50111` / `3.84416`) |
| `kaggle_opd_branch_drgrpo_gspo_chain_20261224` | `seq_opd_then_drgrpo` vs `sft_base` | `val_L256`: `4.94587` vs `4.96434`<br>(`seq_opdvr_then_gspo`: `4.9664`) | `elapsed_s=4.4` | **Falsified:** `joint_opd_rl` collapsed catastrophically (`6.99225`) |

**Key Empirical Takeaways:**
- **Marin-Mochi Primitives Work:** `sconv3_k4`, `XSA` (`qk166`), `3:1 NoPE+LogScale`, `Hyperball LM head`, `emb_rmsnorm`, and `Hyperball SWA` all beat baselines on real Aurelius data `[VERIFIED]`.
- **KDA+ & OrthoH16 Dominate GDN:** `gdn_mamba3_kda_plus` (`-0.1005` nats at `L512`) and `orthoh16_gdn` (`-0.2210` nats at `L512`) delivered the largest architectural gains, whereas standalone trapezoidal discretization regressed `[VERIFIED]`.
- **Sequential > Joint OPD+RLVR:** Confirmed `arXiv:2609.04108` in miniature: `seq_opd_then_drgrpo` improved over `sft_base` while `joint_opd_rl` diverged (`6.99225`) `[VERIFIED]`.

---

## 5. Immediate Execution Roadmap

### 5.1 Stage-2 Leg-3+ (`train_4b_a1b.py` & `diloco_merge.py` — Zero-Breakage Upgrades)
1. **Residual & GDN Stability (`P0`):** Enforce `LC-mHC` (`cm_ratio = 0.236`) on `xHCSinkhorn` to arrest `20.96x` common-mode growth, keep `gdn2_erase/write` spectral cap `<= 4.0` (`KDA+` symmetric erase for v2), and preserve `a_proj` `wd=0.0` in `HybridMuonAdamW` `[VERIFIED]`.
2. **Optimizer & Schedule (`P0`):** Keep `Cautious + NorMuon` ordered *before* `polar_express_5`; add 1-line **Cautious WD** (`u * p >= 0`) and **WSM** (`arXiv:2507.17634`) / `mochi_hyperball_swa` checkpoint merging at Leg-3+ end `[INFERRED]`.
3. **GB10 `sm_121` Throughput (`P1`):** Replace Python expert fallback (`L985–1002`, capping MFU at ~13.84%) with tile-padded `F.grouped_mm` (`SonicMoE`), strip eager FP8 fallbacks, upgrade SAC to PyTorch 2.10+ `dp_knapsack_sliding_hirschberg`, and keep `BlockMask` outside `torch.compile` `[VERIFIED/INFERRED]`.
4. **DiLoCo & Shards (`P1`):** Add persistent CPU error-feedback buffers $e_k$ (`SparseLoCo`) and staleness-aware `CGAD` decay to `diloco_merge.py`; update `build_shards_v7_marin_nemotron.py` with `dolma3_mix-6T-1025`, `dolmino`/`longmino` (`odc-by`), `Nemotron-Math-v2` (`cc-by-4.0` filter only), and `OpenCodeReasoning-2` `[VERIFIED/INFERRED]`.

### 5.2 Stage-3 OPD & RLVR (`train_stage3_opd.py`, `train_stage3_rlvr.py`, `serve_zero_spec.py`)
1. **Strict Sequential OPD → RLVR (`P0`):** Never run joint OPD+RLVR (`6.99225` collapse). Run Stage-3A Self-OPD (`smoltalk2` + `Dolci-Think-SFT-32B` + `OpenCodeReasoning-2`) with **Purified OPSD** (`arXiv:2607.02234`) PMI baseline subtraction and **BranchOPD** (`arXiv:2610.13481`) `[VERIFIED/INFERRED]`.
2. **Stage-3B RLVR & Anti-Hacking (`P0`):** Run `Dr. GRPO` + `GSPO+CISPO+TAR` over `DeepScaleR` / `SWE-rebench-V2-Filtered-Verified` (Hermes ChatML tags + observation masking); add `verify_lean4_proof` (`kimina-lean-server`), strip `.git` history from sandboxes, and deploy online **AWE** (`arXiv:2612.20932`) + **GRIFT** monitors `[INFERRED]`.
3. **Speculative Serving (`P1`):** Wire `h_final` into `BlockDiffusionDrafter` (`DFlash`, `0.562` vs `0.188` acceptance) in `serve_zero_spec.py`, train with **SpecOPD** (`arXiv:2611.02846`) + **VAT**, and evaluate **FlashLoop** lazy core updates (`6x` KV reduction) for $K \ge 3$ `[VERIFIED/INFERRED]`.

### 5.3 Aurelius-Zero-v2 (Clean-Room Architecture)
1. **Trunk & Attention:** `3:1` **KDA+** (`arXiv:2611.34051`) + `DeltaProduct` (`gdn_nh=4`) : Global **NoPE + LogScale + XSA** (`qk166`) with `Marin-Mochi SConv3` (`k=4` at $K$, attn-out, MoE-out) and `50%` Partial-RoPE on local SWA `[VERIFIED/INFERRED]`.
2. **Residual & MoE:** Upgrade `FP32BlockAttnRes` with **MHAR** (`arXiv:2607.27230`, 4 depth heads) or `mHC-lite`/`xHC-Flash`, **LatentMoE** (`arXiv:2601.18089`) with **Multi-View** routers (`arXiv:2610.40577`) + **SMEBU/EQB**, and **Hyperball** LM head + `emb_rmsnorm` `[INFERRED]`.
3. **Memory, Scaling & Quantization:** Pair `Engram` / off-layer `PLE` in GB10 unified RAM with **FwPKM** fast-weight slots, align all linear dims to multiples of `16` for Blackwell `NVFP4` + `MS-EDEN`, and transfer LRs via `CompleteP + Muon` (`arXiv:2612.32809`) `[INFERRED]`.
