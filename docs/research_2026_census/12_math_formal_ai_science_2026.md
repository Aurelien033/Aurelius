# 2026 Research Census: Mathematical Reasoning, Formal Lean 4 Theorem Proving, and AI for Science

**Scope:** December 2025 – December 24, 2026 (with key 2025 precursors).  
**Evidence Tags:** `[VERIFIED]` = directly observed in search/file output; `[INFERRED]` = engineering synthesis from verified facts; `[UNVERIFIED/OPEN]` = reported without full independent audit or open gap.

---

## 1. Verified Timeline (Dec 2025 – Dec 2026 + Key 2025 Precursors)

### Key 2025 Precursors
- **2025-02 — Google AI Co-Scientist (`arXiv:2502.18864`):**
  - Multi-agent Gemini 2.0 system for hypothesis generation, debate, and tournament evolution `[VERIFIED]`.
  - Applied to biomedical drug repurposing, novel target discovery, and antimicrobial resistance `[VERIFIED]`.
- **2025-02 — Evo 2 (Arc Institute / NVIDIA):**
  - 7B and 40B DNA foundation models trained on 9.3T nucleotides across >128,000 genomes `[VERIFIED]`.
  - Uses StripedHyena 2 architecture with a 1M-nucleotide context window at single-nucleotide resolution `[VERIFIED]`.
- **2025-04 — Kimina-Prover Preview (`arXiv:2504.11354`) & Kimina Lean Server (`arXiv:2504.21230`):**
  - Moonshot AI / Project Numina released Qwen2.5-72B RL prover (MIT) `[VERIFIED]`.
  - Paired with parallelized LeanREPL REST server featuring LRU import caching (MIT) `[VERIFIED]`.
- **2025-04 — The AI Scientist-v2 (`arXiv:2504.08066`):**
  - Sakana AI eliminated human-authored code templates via Best-First Tree Search (BFTS) and VLM figure critique `[VERIFIED]`.
  - Produced a fully AI-generated paper accepted at an ICLR 2025 workshop `[VERIFIED]`.
- **2025-04 — DeepSeek-Prover-V2 (`arXiv:2504.21801`):**
  - 671B model on DeepSeek-V3 using recursive subgoal decomposition and GRPO with binary Lean 4 rewards `[VERIFIED]`.
  - Reached 88.9% on MiniF2F-test and solved 49 problems on PutnamBench `[VERIFIED]`.
- **2025-05 — APOLLO (`arXiv:2505.05758`):**
  - Model-agnostic agentic proof-repair loop isolating failing Lean sub-lemmas from compiler diagnostics `[VERIFIED]`.
- **2025-06 — Boltz-2 (MIT CSAIL / Recursion / ETH Zurich):**
  - Open-weight (MIT) biomolecular co-folding and small-molecule binding affinity predictor `[VERIFIED]`.
  - Approached physics-based FEP accuracy at ~1,000x speedup `[VERIFIED]`.
- **2025-06 — AlphaEvolve (`arXiv:2506.13131`):**
  - Google DeepMind Gemini evolutionary coding agent `[VERIFIED]`.
  - Discovered 48-scalar-multiplication 4x4 complex matrix multiplication (beating Strassen's 56-year record), improved kissing-number bounds, and optimized Google TPU/data-center scheduling `[VERIFIED]`.
- **2025-07 — Seed-Prover (`arXiv:2507.23726`) & Chai-2:**
  - ByteDance released lemma-style Lean 4 prover plus Seed-Geometry `[VERIFIED]`.
  - Chai Discovery published closed-weight Chai-2 zero-shot antibody design (following Apache-2.0 Chai-1) `[VERIFIED]`.
- **2025-08 — Goedel-Prover-V2 (`arXiv:2508.03613`):**
  - 8B/32B Apache-2.0 provers (Qwen3-8B/32B base) using scaffolded synthesis, Lean self-correction, and checkpoint averaging `[VERIFIED]`.
  - Scored 88.1% standard / 90.4% self-correction on MiniF2F and solved 86 PutnamBench problems `[VERIFIED]`.
- **Late 2025 / 2026 Print — AlphaProof (*Nature*, Vol. 651, pp. 607–613, `10.1038/s41586-025-09833-y`):**
  - AlphaZero-style Lean 4 RL trained on 80M auto-formalized statements, paired with AlphaGeometry 2 `[VERIFIED]`.

### Dec 2025 – Dec 24, 2026
- **2025-12 — Seed-Prover 1.5 (`arXiv:2512.17260`):**
  - Agentic RL + test-time scaling solved 88% PutnamBench, 80% Fate-H, 33% Fate-X, and 11/12 problems on the 2025 Putnam competition in 9 hours `[VERIFIED]`.
- **2026-03-25 — ARC-AGI-3 Launch:**
  - ARC Prize Foundation released interactive world-modeling environments (MIT license) `[VERIFIED]`.
  - Frontier models rose from <1% at launch to 86.6% human efficiency (Claude Opus 5.6, Standard harness) and 83.0% (GPT-6.3 Astra) by late 2026 (76.0% human baseline) `[VERIFIED]`.
- **2026-06-12 — FrontierMath v2 Overhaul:**
  - Epoch AI corrected errors in >40% of legacy problems (invalidating pre/post-June comparisons) `[VERIFIED]`.
  - Post-June Tiers 1–3 reached 94%–95.1%, and Tier 4 (43 research problems) hit up to 100% on private evals for top frontier models (Claude Fable 5.2, GPT-6.1 Sol, GPT-6.2 Astra) `[VERIFIED]`.
- **2026-07 — IMO 2026 (Shanghai) Saturation:**
  - Multiple frontier systems and provers (Claude Fable 5 / Opus 5, GPT-5.6 Sol / GPT-6 Astra, Kimi K3, AxiomProver) independently scored 42/42 across all six problems (vs. 3/666 human contestants) `[VERIFIED]`.
- **2026-07-09 — AlphaEvolve General Availability (GA):**
  - Google Cloud launched AlphaEvolve on the Gemini Enterprise Agent Platform, expanding to Cloud Batch in November 2026 `[VERIFIED]`.
- **2026-07 & 2026-10 — OpenProver (`arXiv:2607.09217`) & NanoProof (`arXiv:2610.11605`):**
  - Open-source Planner-Worker-Verifier (`OpenProver`) and minimal MCTS + actor-critic (`NanoProof` via `LeanTree`) Lean 4 provers `[VERIFIED]`.
- **2026-12-03/04 — Goedel-Prover-V3:**
  - Princeton PLI released a 27B dense agent (`Qwen3.8-27B` base, Apache-2.0) running on a single 80GB GPU (FP8/bf16, 262k context) via `mini-Lean-agent` (`arXiv:2610.17331`) `[VERIFIED]`.
  - Achieved ~99% PutnamBench (665/672 at pass@4), ~59% FATE-X, and ~37% ArXivLean `[VERIFIED]`.
- **Late 2026 — ARC-AGI-2 & HLE State:**
  - ARC-AGI-2 neared saturation: GPT-6.2/6.3 Astra ~95.8%, Gemini 4 / Claude 5–5.2 92%–94%, open-weight DeepSeek V4.1 / Inkling 2 Small 78%–82%, Kaggle 1st place Fields Model 91.3% `[VERIFIED]`.
  - Humanity's Last Exam (HLE) broke 50%: 54.8% standard; 61.4%–64.7% tool-assisted `[VERIFIED]`.

### Quantitative Benchmark Snapshot (2025–2026)
| System / Benchmark | MiniF2F-test | PutnamBench | FATE-X | ArXivLean | Scale / Setup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DeepSeek-Prover-V2** (2025-04) | 88.9% | 49 solved | — | — | 671B MoE, GRPO `[VERIFIED]` |
| **Goedel-Prover-V2** (2025-08) | 88.1% / 90.4% | 86 solved | — | — | 32B dense, self-correction `[VERIFIED]` |
| **Seed-Prover 1.5** (2025-12) | — | 88% | 33% | — | Agentic RL + TTS `[VERIFIED]` |
| **Goedel-Prover-V3** (2026-12) | — | ~99% (665/672) | ~59% | ~37% | 27B dense, single 80GB GPU `[VERIFIED]` |

---

## 2. Deep Mechanism Archaeology

### A. Tree Search + Lean 4 Verifier Loops
1. **Whole-Proof RLVR vs. Agentic Compiler-Guided Repair:**
   - Early 2025 provers (`DeepSeek-Prover-V2`, `Kimina-Prover`) used GRPO over whole-proof or recursive subgoal generation with binary Lean 4 pass/fail rewards `[VERIFIED]`.
   - Late 2025–2026 systems (`Goedel-Prover-V2/V3`, `APOLLO`, `Seed-Prover 1.5`, `OpenProver`) shifted to **multi-turn agentic loops** inside a sandboxed shell: querying Mathlib, compiling partial proofs via LeanREPL, reading typeclass/tactic errors, and patching failing sub-lemmas `[VERIFIED]`.
2. **Long-Horizon Single-GPU Agents:**
   - `Goedel-Prover-V3` (`mini-Lean-agent`) shows a 27B dense model with 262k context + bash/Lean tool loops can match 2T-scale frontier systems on `FATE-X` and `ArXivLean` on one 80GB GPU in bf16/FP8 `[VERIFIED]`.
3. **Infrastructure Bottleneck Removal:**
   - `Kimina Lean Server` eliminates cold-start overhead via server-side parallelization and LRU import caching over Mathlib4 `[VERIFIED]`.
   - `NanoProof` pairs MCTS (`LeanTree`) with a transformer actor-critic to avoid brute-force pass@K sampling `[VERIFIED]`.
4. **Checkpoint Averaging for Policy Diversity:**
   - `Goedel-Prover-V2` introduced late-stage checkpoint averaging to prevent mode collapse during RL `[VERIFIED]`.

### B. Evolutionary Code Search & Autonomous Discovery
1. **AlphaEvolve Loop ("LLM Ensemble + Programmatic Evaluator"):**
   - Pairs a fast model (`Gemini Flash` for breadth of mutations) with a deep reasoning model (`Gemini Pro` for structural rewrites) `[VERIFIED]`.
   - Candidate diffs are scored deterministically by an automated evaluator (latency, FLOPs, mathematical bounds) and fed into an evolutionary population database `[VERIFIED]`.
2. **AI Scientist-v2 BFTS:**
   - Replaced fixed human code templates with an experiment manager running Best-First Tree Search over code branches, augmented by VLM critique of generated plots `[VERIFIED]`.
3. **AI Co-Scientist Tournament Evolution:**
   - Uses asynchronous multi-agent debate and Elo-style tournament ranking across literature synthesis and hypothesis proposals `[VERIFIED]`.

### C. Domain Foundation Architectures
1. **Evo 2 (StripedHyena 2):**
   - Hybridizes state-space / convolutional operators with attention to process **1M-nucleotide contexts** without MSAs `[VERIFIED]`.
   - Enables zero-shot clinical variant effect prediction (*BRCA1*, noncoding mutations) and de novo regulatory/bacteriophage sequence generation `[VERIFIED]`.
2. **Boltz-2 (Joint Co-Folding + Affinity):**
   - Extends diffusion/pairformer co-folding (proteins, DNA, RNA, ligands) with a dedicated **binding-affinity head** and experimental-method conditioning, bypassing explicit MD sampling `[VERIFIED]`.
3. **Chai-1 (Restraint-Prompted Co-Folding):**
   - Supports single-sequence inference (no MSA) and optional wet-lab experimental restraints (cross-linking, epitope tags) `[VERIFIED]`.

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

- **Benchmark Contamination & Legacy Errors:**
  - Epoch AI's June 2026 audit found **errors in >40% of legacy FrontierMath problems**, invalidating pre/post-June score comparisons `[VERIFIED]`.
  - Public Mathlib4 corpora bleed into LLM pre-training, making true reasoning hard to separate from memorization `[VERIFIED]`.
- **Lean 4 "Junk Values" & Fragility:**
  - Formal provers can satisfy the kernel via unintended type-theory edge cases ("junk values", e.g., division by zero returning 0) that diverge from intended mathematical meaning `[VERIFIED]`.
  - Generated proofs also break across minor Mathlib4 version bumps or typeclass refactors `[VERIFIED]`.
- **AI Scientist Failure Modes:**
  - End-to-end research agents exhibit Goodharting on proxy metrics, silent implementation bugs passing LLM self-review, hallucinated citations/DOIs, and manuscripts describing unrun experiments `[VERIFIED]`.
- **Boltz-2 vs. Physics-Based FEP:**
  - Despite "1,000x faster FEP" headlines, Boltz-2 exhibits **rigid-receptor bias**: it struggles with large induced-fit motions, hinge openings, allosteric shifts, ordered waters, cofactors, and subtle stereochemical torsion differences in congeneric series `[VERIFIED]`.
- **AlphaEvolve Scope Constraint:**
  - Fails when no fast, deterministic programmatic evaluator exists `[VERIFIED]`.
  - Risks evolutionary stagnation in local code neighborhoods and produces isolated kernels that violate un-modeled production constraints (memory/locality) `[VERIFIED]`.
- **Closed-Source Regression in Bio:**
  - Unlike Apache-2.0 `Chai-1`, `Chai-2` (zero-shot antibody design) is closed-weights and restricted to enterprise pharma partnerships `[VERIFIED]`.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

Aurelius already implements `AureliusZeroLM` (`train_4b_a1b.py`), GRPO/Dr. GRPO (`aurelius_zero/train_stage3_rlvr.py`), and AST-sandboxed self-play (`aurelius_zero/azr_selfplay_loop.py`) `[VERIFIED]`. Three high-leverage transfers apply directly:

1. **Formal Lean 4 RLVR Hook in `train_stage3_rlvr.py`:**
   - Currently `train_stage3_rlvr.py` exposes `verify_exact_math` (AUR-VER-02) and `verify_python_syntax` `[VERIFIED]`.
   - **Action:** Add `verify_lean4_proof(code: str)` backed by a local `kimina-lean-server` (MIT) instance with LRU Mathlib caching `[INFERRED]`.
   - **Reward Shaping:** Use binary kernel pass/fail + compiler error-line count as shaped Dr. GRPO reward, paired with `huberized_k3_kl` and `tar_length_multiplier` already in `train_stage3_rlvr.py` `[INFERRED]`.
   - **Anti-Hack Guard:** Reject proofs containing `sorry`, `admit`, or `axiom` declarations before invoking the Lean server, mirroring `FORBIDDEN_AST_NODES` in `azr_selfplay_loop.py` `[INFERRED]`.
2. **Goedel-Prover-V2/V3 & Numina Data Ingestion:**
   - `Goedel-LM/SFT_dataset_v2`, `Goedel-LM/RL_dataset_V2`, and `PrincetonPLI/Goedel-Prover-V3-train` (CC BY-SA 4.0) provide verified Lean 4 trajectories and multi-turn compiler-repair traces `[VERIFIED]`.
   - **Action:** Ingest Goedel-V3's bash/Lean error-correction trajectories into Stage-3 SFT/RLVR shards so Aurelius-4B-A1B learns iterative tactic repair rather than brittle single-shot proof generation `[INFERRED]`.
3. **AlphaEvolve-Style Evolutionary Kernel Search for GB10 (SM121):**
   - Aurelius already maintains hardware canary scripts (`gb10_fp8_blackwell_canary.py`, `gb10_sm121_moe_canary.py`) `[VERIFIED]`.
   - **Action:** Wrap these deterministic GB10 benchmarks as an AlphaEvolve-style automated evaluator (correctness + TFLOPs/latency) to evolve Triton/CUDA MoE routing and FP8 kernels, enforcing memory/locality bounds in the fitness function `[INFERRED]`.

---

## 5. Verified Source Table

| Resource / Paper | Date | Type | License | URL / Identifier |
| :--- | :--- | :--- | :--- | :--- |
| **AI Co-Scientist** | 2025-02 | Paper | Proprietary | `https://arxiv.org/abs/2502.18864` `[VERIFIED]` |
| **Evo 2** | 2025-02 | Preprint + Code/Weights | Open-Source | `https://github.com/ArcInstitute/evo2` `[VERIFIED]` |
| **Kimina-Prover Preview** | 2025-04 | Paper + Weights | MIT / Apache-2.0 | `https://arxiv.org/abs/2504.11354` `[VERIFIED]` |
| **Kimina Lean Server** | 2025-04 | Paper + Tool | MIT | `https://github.com/project-numina/kimina-lean-server` (`arXiv:2504.21230`) `[VERIFIED]` |
| **The AI Scientist-v2** | 2025-04 | Paper + Code | AI Scientist Source License (RAIL) | `https://github.com/SakanaAI/AI-Scientist-v2` (`arXiv:2504.08066`) `[VERIFIED]` |
| **DeepSeek-Prover-V2** | 2025-04 | Paper + Code/Weights | MIT (code) / DeepSeek License (weights) | `https://github.com/deepseek-ai/DeepSeek-Prover-V2` (`arXiv:2504.21801`) `[VERIFIED]` |
| **APOLLO** | 2025-05 | Paper | Research | `https://arxiv.org/abs/2505.05758` `[VERIFIED]` |
| **Boltz-2** | 2025-06 | Preprint + Code/Weights | MIT | `https://github.com/jwohlwend/boltz` `[VERIFIED]` |
| **AlphaEvolve** | 2025-06 / 2026-07 GA | Paper + Cloud GA | Proprietary (Google Cloud) | `https://arxiv.org/abs/2506.13131` `[VERIFIED]` |
| **Chai-1 / Chai-2** | 2024–2025-07 | Code/Weights (v1); Preprint (v2) | Apache-2.0 (v1); Proprietary (v2) | `https://github.com/chaidiscovery/chai-lab` `[VERIFIED]` |
| **Seed-Prover & v1.5** | 2025-07 / 2025-12 | Papers + Code | Apache-2.0 | `https://github.com/ByteDance-Seed/Seed-Prover` (`arXiv:2507.23726`, `2512.17260`) `[VERIFIED]` |
| **Goedel-Prover-V2** | 2025-08 | Paper + Code/Weights/Data | Apache-2.0 | `https://github.com/Goedel-LM/Goedel-Prover-V2` (`arXiv:2508.03613`) `[VERIFIED]` |
| **AlphaProof** | Late 2025 / 2026 | *Nature* Paper | Proprietary | `https://doi.org/10.1038/s41586-025-09833-y` `[VERIFIED]` |
| **ARC-AGI-3** | 2026-03-25 | Benchmark + Toolkit | MIT | `https://github.com/arcprize/ARC-AGI` (`https://arcprize.org`) `[VERIFIED]` |
| **FrontierMath v2** | 2026-06-12 | Benchmark | Proprietary / Eval | `https://epoch.ai` `[VERIFIED]` |
| **OpenProver** | 2026-07 | Paper + Code | Open-Source | `https://github.com/kripner/OpenProver` (`arXiv:2607.09217`) `[VERIFIED]` |
| **NanoProof** | 2026-10 | Paper + Code | Open-Source | `https://github.com/kripner/nanoproof` (`arXiv:2610.11605`) `[VERIFIED]` |
| **Goedel-Prover-V3** | 2026-12-03 | Code/Weights + Data | Apache-2.0 (weights); CC BY-SA 4.0 (data) | `https://github.com/princeton-pli/Goedel-Prover-V3` (`arXiv:2610.17331`) `[VERIFIED]` |
