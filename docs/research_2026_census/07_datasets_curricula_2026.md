# 2026 Pretraining, Mid-Training, Synthetic, Reasoning, Code, SWE & Formal Proof Datasets Census (Dec 2025 – Dec 24, 2026)

> **Epistemic Tags:**
> - `[VERIFIED]`: Directly observed in Hugging Face API metadata, arXiv abstracts/papers, or local Aurelius files.
> - `[INFERRED]`: Derived from observed pipeline architecture, mix ratios, or license constraints.
> - `[UNVERIFIED/OPEN]`: Reported in secondary summaries without direct primary-file inspection.

---

## 1. Verified Timeline (Dec 2025 – Dec 24, 2026 + Key 2025 Precursors)

### 1.1 Key 2025 Precursors (Feb – Nov 2025)
- **2025-02-06:** `HuggingFaceTB/finemath` (`odc-by`) and `HuggingFaceTB/smoltalk` (`arXiv:2502.02737`) publish classifier-filtered step-by-step math and `distilabel` synthetic SFT (`Magpie-Ultra`, `Smol-Constraint`, `Smol-Rewrite`, `Smol-Summarization`). `[VERIFIED]`
- **2025-02-09:** `agentica-org/DeepScaleR-Preview-Dataset` (`mit`, ~40.3K AIME/AMC/Omni-MATH/Still pairs) introduces iterative RL context lengthening (8K → 16K → 24K). `[VERIFIED]`
- **2025-02-20:** `PrimeIntellect/SYNTHETIC-1` (`apache-2.0`, ~2M DeepSeek-R1 reasoning traces) demonstrates decentralized global compute data generation. `[VERIFIED]`
- **2025-03-05:** `HuggingFaceTB/dclm-edu` (`cc-by-4.0`) applies FineWeb-Edu 0–5 scoring (retaining >2) to `mlfoundations/dclm-baseline-1.0` (`arXiv:2406.11794`). `[VERIFIED]`
- **2025-03-30:** `IFM/MegaMath` (`odc-by`, 371B tokens, `arXiv:2504.02807`) combines math-aware HTML re-extraction, Stack-V2 math code, and synthetic QA/text-code blocks. `[VERIFIED]`
- **2025-04-01:** `nvidia/OpenCodeReasoning` (`cc-by-4.0`, ~735K Python samples, `arXiv:2504.01943`) distills DeepSeek-R1 competitive coding traces. `[VERIFIED]`
- **2025-04-22:** `nvidia/OpenMathReasoning` (`cc-by-4.0`, 3.2M CoT + 1.7M TIR + GenSelect from AoPS, `arXiv:2504.16891`) powers NVIDIA's AIMO-2 solution. `[VERIFIED]`
- **2025-04-29:** `SWE-bench/SWE-smith-trajectories` (`mit`, 52K+ synthetic Python bug-fix instances) launches programmatic bug injection for SWE agents. `[VERIFIED]`
- **2025-05-03:** `nvidia/OpenCodeReasoning-2` (`cc-by-4.0`, 2.5M Python/C++ question-solution-critique triples, `arXiv:2507.09075`) adds test-time self-critique. `[VERIFIED]`
- **2025-05-28:** `open-thoughts/OpenThoughts3-1.2M` (`apache-2.0`, 1.2M traces, `arXiv:2506.04178`) distills `QwQ-32B` across 1,000+ controlled ablations. `[VERIFIED]`
- **2025-06-02 / 2025-06-16:** `nvidia/AceReason-Math` and `nvidia/AceReason-1.1-SFT` (`cc-by-4.0`, `arXiv:2505.16400` / `2506.13284`) formalize math-then-code RL sequencing. `[VERIFIED]`
- **2025-06-25:** `HuggingFaceFW/fineweb-2` (`odc-by`, `arXiv:2506.20920`) scales adaptive filtering and deduplication to 1,000+ languages (~20TB, ~5B docs). `[VERIFIED]`
- **2025-07-10:** `PrimeIntellect/SYNTHETIC-2` (`apache-2.0`, ~4M `DeepSeek-R1-0528` traces with `TOPLOC` compute verification) and `HuggingFaceTB/smoltalk2` (Mid/SFT/Preference, `think`/`no_think`) release. `[VERIFIED]`
- **2025-07-14:** `Goedel-LM/Goedel-Prover-V2-32B` (`apache-2.0`, `arXiv:2508.03613`) introduces scaffolded Lean 4 synthesis and verifier self-correction. `[VERIFIED]`
- **2025-08-13 / 2025-08-14:** `nvidia/Nemotron-Post-Training-Dataset-v2` (`cc-by-4.0`, auto-gated), `nvidia/Nemotron-CC-v2` (manual-gated), and `nvidia/Nemotron-CC-Math-v1` (133B tokens, `arXiv:2508.15096`) release. `[VERIFIED]`
- **2025-10-23 / 2025-11-18:** AI2 releases `allenai/dolma3_mix-6T-1025`, `dolma3_dolmino_mix-100B-1125`, `dolma3_longmino_mix-100B-1125`, and `Dolci` SFT/RL suites (`odc-by` on core mixes). `[VERIFIED]`
- **2025-11-25:** `nvidia/Nemotron-Pretraining-Code-v2` (manual-gated, 377M new GitHub files up to Apr 15, 2025 + synthetic Q&A/code-review) publishes. `[VERIFIED]`

### 1.2 Target Window: Dec 2025 – Dec 24, 2026
- **2025-12-12:** `nvidia/Nemotron-CC-v2.1` (manual-gated, 2.5T new English web tokens: organic, translated, and synthetically rephrased) releases. `[VERIFIED]`
- **2025-12-15:** `nvidia/Nemotron-Math-v2` (`cc-by-4.0` / `cc-by-sa-4.0`, 7.09M rows / 7.5M traces up to 128K, `arXiv:2512.15489`) and OLMo 3 (`arXiv:2512.13961`) publish. `[VERIFIED]`
- **2025-12-23:** NVIDIA publishes the `Nemotron 3` whitepaper (`arXiv:2512.20856`) and `Nemotron 3 Nano` (`arXiv:2512.20848`) documenting v2/v2.1 pretraining mixes. `[VERIFIED]`
- **2026-01-05 to 2026-02-24:** AI2 updates `Dolci-Think-RL-32B`, `Dolci-Instruct-RL`, `dolma3_mix-6T-1025`, `dolmino`, and `longmino` on Hugging Face. `[VERIFIED]`
- **2026-02-04:** Nebius releases `nebius/SWE-rebench-V2` (`cc-by-4.0`, `arXiv:2602.23866`), scaling containerized SWE RL tasks to 32,079 instances across 20 languages. `[VERIFIED]`
- **2026-04-28:** `PrimeIntellect/SWE-rebench-V2-Filtered-Verified` (`cc-by-4.0`) releases a verified RL-ready subset of SWE-rebench V2. `[VERIFIED]`
- **2026-06-03:** NVIDIA releases `nvidia/Nemotron-Pretraining-Specialized-v1.2` (`cc-by-4.0`, `cc-by-2.0`) alongside `Nemotron 3 Super` (`arXiv:2604.12374`) and `Ultra` (`arXiv:2606.15007`). `[VERIFIED]`
- **2026-11-03 to 2026-12-04:** `marin-community/Atlantic-CC-Sample` previews the 17.1T-token **Atlantic-CC** corpus (`arXiv:2612.02061`), while Marin Datakit processes 25.25T Llama-3 tokens (18.71B raw docs). `[VERIFIED]`
- **2026-12-03:** `PrincetonPLI/Goedel-Prover-V3` (`apache-2.0`, 27B `Qwen3.8-27B` Lean 4 agent) releases, saturating PutnamBench (99%). `[VERIFIED]`
- **2026-12-07 to 2026-12-08:** NVIDIA updates `Nemotron-CC-v2`, `Nemotron-CC-v2.1`, `Nemotron-Pretraining-Code-v2`, and `Nemotron-Math-v2` on Hugging Face. `[VERIFIED]`

---

## 2. Deep Mechanism Archaeology

1. **Cascade Generative Curation (`GC-Cascade`, `arXiv:2612.02061`):**
   - Marin's Atlantic-CC (17.1T tokens across 249 Common Crawl snapshots) distills an 8B LLM curator into a 3-stage cascade: FastText → 26M transformer → 68M ModernBERT. `[VERIFIED]`
   - The cascade achieves 94.6% agreement with the 8B teacher on filtering decisions while enabling web-scale throughput without full-LLM inference on 249 crawls. `[VERIFIED]`
2. **Global Fuzzy Deduplication & Decontamination (Marin Datakit & FineWeb-2):**
   - Datakit ingests federated HF repos (18.71B raw docs / 25.25T Llama-3 tokens) without rehosting upstream mirrors, preserving upstream license opt-outs. `[VERIFIED]`
   - MinHash connected-component clustering strips ~2.13T duplicate tokens, followed by 13-gram benchmark decontamination. `[VERIFIED]`
   - FineWeb-2 (`arXiv:2506.20920`) replaces English-only thresholds with language-adaptive deduplication and quality-vs-duplication rebalancing across 1,000+ languages. `[VERIFIED]`
3. **Staged Curricula & Bucketed Long-Context Training (Dolma 3 & Nemotron-Math-v2):**
   - **Dolma 3 (`arXiv:2512.13961`):** Draws from a >9T-token pool (`olmOCR` PDFs, Stack-Edu, FineMath, Common Crawl) into Base (`dolma3_mix-6T-1025`, 5.9T–6T), Mid-Training (`dolmino`, 100B math/code/QA/thinking), and Long-Context (`longmino`, ~50B–100B), followed by `Dolci` SFT/RL. `[VERIFIED]`
   - **Nemotron-Math-v2 (`arXiv:2512.15489`):** Uses `gpt-oss-120b` to generate `high`/`medium`/`low` reasoning effort modes with and without Python TIR across 347K problems (7.5M trajectories), trained via sequential length-bucketed batching up to 128K context. `[VERIFIED]`
4. **Execution-Verified SWE & Formal Proof Loops:**
   - **SWE-rebench V2 (`arXiv:2602.23866`):** Harvests GitHub PRs into 32,079 Dockerized fail-to-pass tasks across 20 languages (plus 120K+ `SWE-rebench-V2-PRs`), using LLM-judge ensembles to discard unsound tests. `[VERIFIED]`
   - **SWE-smith:** Programmatically injects bugs into Python repos to yield 52K+ synthetic tasks (`SWE-smith-trajectories`) without waiting for real-world PRs. `[VERIFIED]`
   - **Goedel-Prover-V2 → V3:** V2 (`arXiv:2508.03613`) uses scaffolded difficulty synthesis, Lean 4 compiler error feedback, and late checkpoint averaging. V3 (`27B`) transitions to an interactive shell/Mathlib agent loop on a single 80GB GPU. `[VERIFIED]`
5. **Dual-Mode Reasoning & RL Sequencing (SmolTalk2 / OpenThoughts3 / AceReason):**
   - `SmolTalk2` separates `think` (Qwen3-32B traces) and `no_think` SFT splits across ~25 decontaminated datasets plus ~4.8M Mid-Training rows. `[VERIFIED]`
   - `OpenThoughts3-1.2M` validates QwQ-32B distillation across 1,000+ ablations without RL (`OpenThinker3-7B` / `1.5B`). `[VERIFIED]`
   - `AceReason` (`arXiv:2505.16400`, `2506.13284`) sequences math-only RL prior to code-only RL starting from R1-distilled bases. `[VERIFIED]`
6. **Data-Mix Ablation Principles (2025–2026 Consensus):**
   - **Pretraining vs. Mid-Training:** Base mixes (`dolma3_mix-6T-1025`, `Atlantic-CC`, `Nemotron-CC-v2.1`) prioritize diversity and recall; mid-training (`dolmino`, `stage2_v7_anneal`) concentrates math, code, and reasoning traces at 100B-token scale. `[VERIFIED]`
   - **Format & Extractor Sensitivity:** `Nemotron-CC-Math-v1` (`arXiv:2508.15096`) and `MegaMath` (`arXiv:2504.02807`) show that LaTeX/MathJax-preserving HTML extraction outperforms generic boilerplate strippers on math benchmarks. `[VERIFIED]`
   - **Length-Bucketed Batching:** `Nemotron-Math-v2` (`arXiv:2512.15489`) and `DeepScaleR` both confirm that progressive context lengthening (8K→16K→24K in RL; bucketed up to 128K in SFT) prevents compute waste on short-prompt padding. `[VERIFIED]`
7. **Distributed & Multimodal Extraction Verification (`SYNTHETIC-2`, `OpenMathReasoning`, `Dolma 3`):**
   - `PrimeIntellect/SYNTHETIC-2` verifies decentralized `DeepSeek-R1-0528` rollouts using `TOPLOC` computation-integrity checks across heterogeneous GPUs. `[VERIFIED]`
   - `nvidia/OpenMathReasoning` (`arXiv:2504.16891`) pairs 3.2M CoT and 1.7M TIR solutions with `GenSelect` candidate selection. `[VERIFIED]`
   - `Dolma 3` (`arXiv:2512.13961`) uses `olmOCR` to recover scientific PDFs into its >9T-token raw pool before `dolma3_mix-6T-1025` sampling. `[VERIFIED]`

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

1. **Generative HTML Extraction Hallucinations (`arXiv:2612.02061`):** Atlantic-CC Appendix J ablations prove that generative LLM HTML extractors introduce minor and major text hallucinations; deterministic rule-based HTML extractors paired with `GC-Cascade` filtering yield higher downstream accuracy and higher token retention. `[VERIFIED]`
2. **Synthetic Collapse & Optimal Blend Ratios:** Large-scale empirical sweeps (>1,000 LLMs) confirm that pure synthetic textbook pretraining degrades downstream loss and causes *knowledge collapse* (fluent but factually wrong outputs). Mixing natural web data with ~30% rephrased synthetic data yields 5–10× speedup without collapse; external verifiers (compilers, unit tests, strong-teacher anchors) are required to arrest recursive drift. `[VERIFIED]`
3. **Data Laundering & Preference Leakage:** Stylistic rephrasing ("data laundering") defeats $n$-gram decontamination, motivating inversion/confidence probes (`SDR`, `CoDeC`). LLM-as-a-judge data filtering exhibits *preference leakage* when generator and judge share model families. `[VERIFIED]`
4. **License Traps & Gated Access Hazards:**
   - **NVIDIA Training-Only Gating:** `Nemotron-CC-v2`, `v2.1`, `Nemotron-Pretraining-Code-v2`, and `Nemotron-CC-Code-v1` require manual HF acceptance under the **NVIDIA Data Agreement for Model Training** (restricted to model training, not `cc-by-4.0`). `[VERIFIED]`
   - **ShareAlike Contamination:** `nvidia/Nemotron-Math-v2` carries both `cc-by-4.0` and `cc-by-sa-4.0` tags; `Nemotron-CC-Code-v1` carries `cc-by-sa-4.0` and `gfdl` tags. Unfiltered ingestion into commercial-clean shards risks ShareAlike propagation. `[VERIFIED]`
   - **Empty HF API License Fields:** `HuggingFaceTB/smoltalk`, `smoltalk2`, `allenai/Dolci-Think-RL-32B`, and `Dolci-Instruct-RL` report `license=[]` in HF API `cardData`, requiring manual card inspection before commercial use. `[VERIFIED]`
   - **Auth-Blocked SWE Splits:** `SWE-bench/SWE-smith-instances` returns HTTP 401 Unauthorized, whereas `SWE-smith-trajectories` is public `mit`. `[VERIFIED]`

---

## 4. Direct Aurelius Transfer & Integration Opportunities

### 4.1 `build_shards_v7_marin_nemotron.py` (Stage-2 Pretraining & Mid-Training)
- **Current V7 Mixes (`aurelius_zero/build_shards_v7_marin_nemotron.py`):** `stage2_v7_stable` (`web_hq` 0.24, `code_systems` 0.22, `math_proofs` 0.20, `stem_specialized` 0.13, `cyber_security` 0.06, `sql_rag_structured` 0.06, `think_verified` 0.06, `multilingual_latin` 0.03), `stage2_v7_anneal` (`think_verified` 0.17, `math_proofs` 0.23), and `stage2_v7_longctx_ext` (`web_hq` 0.30, `code_systems` 0.30, `stem_specialized` 0.20, `math_proofs` 0.15, `think_verified` 0.05). `[VERIFIED]`
- **Upgrade `web_hq`:** Add `allenai/dolma3_mix-6T-1025` (`odc-by`, commercial-clean) alongside `Nemotron-CC-v2.1` and `dclm-baseline-1.0-parquet`; stage `marin-community/Atlantic-CC` once full shards publish beyond `Atlantic-CC-Sample`. `[VERIFIED]` / `[INFERRED]`
- **Upgrade `code_systems`:** Migrate `Nemotron-CC-Code-v1` → `nvidia/Nemotron-Pretraining-Code-v2` (377M new GitHub files) and add `nvidia/OpenCodeReasoning-2` (`cc-by-4.0`, Python/C++ self-critique). `[VERIFIED]`
- **Upgrade `math_proofs`:** Add `nvidia/Nemotron-Math-v2` (filter strictly for `cc-by-4.0` rows) and `Goedel-Prover-V2`/`V3` Lean 4 proof trajectories (`apache-2.0`). `[VERIFIED]`
- **Upgrade `think_verified` & `stage2_v7_longctx_ext`:** Add `allenai/dolma3_dolmino_mix-100B-1125` (`odc-by`) and `PrimeIntellect/SYNTHETIC-2` (`apache-2.0`) to annealing; add `allenai/dolma3_longmino_mix-100B-1125` (`odc-by`) and `Nemotron-Math-v2` 128K buckets to `stage2_v7_longctx_ext`. `[VERIFIED]` / `[INFERRED]`
- **License Guardrail Fix:** Update `SourceSpec` in `build_shards_v7_marin_nemotron.py` so `commercial_clean=True` excludes `cc-by-sa-4.0` and `gfdl` rows (`Nemotron-CC-Code-v1`, `Nemotron-Math-v2` SA subset). `[INFERRED]`
- **Held-Out Eval Decontamination:** `build_shards_v7_marin_nemotron.py` already blocks `HELD_OUT_EVAL_REPOS` (`livecodebench/*`, `zai-org/LongBench*`, `openai/mrcr`, `rbiswasfc/ruler`, `tonychenxyz/ruler-full`). Extend this blocklist with 13-gram / MinHash decontamination against `PutnamBench`, `MiniF2F`, `AIME-2025/2026`, and `SWE-bench-Verified` before building Stage-2 v8 shards. `[VERIFIED]` / `[INFERRED]`
- **Gated Mirror Fallback:** Because `Nemotron-CC-v2.1` and `Nemotron-Pretraining-Code-v2` use `gated=manual`, ensure Hugging Face tokens are pre-authenticated on shard-build nodes or fall back to `odc-by` (`dolma3_mix-6T-1025`, `MegaMath`, `stack-edu`). `[VERIFIED]` / `[INFERRED]`

### 4.2 Stage-3A OPD (`train_stage3_opd.py`, Dual-Teacher Self-OPD + Zamba2 Per-Pass LoRA)
- **Dual-Mode `think`/`no_think` Anchoring:** Feed `HuggingFaceTB/smoltalk2` (`SFT` split) and `allenai/Dolci-Think-SFT-32B` (`odc-by`) into Pass-1 vs. Pass-3 anchored Self-OPD (`p1_weight=0.50`, `--opd-reverse`) to prevent Pass-3 CE regression. `[VERIFIED]` / `[INFERRED]`
- **Critique & Tool-Use Distillation:** Incorporate `nvidia/OpenCodeReasoning-2` self-critique triples and `nvidia/Nemotron-Post-Training-Dataset-v2` (`cc-by-4.0`) for multi-pass revision. `[VERIFIED]`

### 4.3 Stage-3B RLVR (`train_stage3_rlvr.py` + `AZR-Lite` + `AUR-VER-02`)
- **Multi-Language SWE RLVR:** Use `PrimeIntellect/SWE-rebench-V2-Filtered-Verified` (`cc-by-4.0`) and `nebius/SWE-rebench-V2` Dockerized fail-to-pass tasks for executable RLVR, paired with `SWE-bench/SWE-smith-trajectories` (`mit`) for SFT warm-start. `[VERIFIED]`
- **Math & Lean 4 Formal RLVR:** Filter `agentica-org/DeepScaleR-Preview-Dataset` (`mit`, 40.3K) and `nvidia/AceReason-Math` (`cc-by-4.0`) into `AZR-Lite`'s $p \in [0.25, 0.50]$ learnability band; add Lean 4 compiler-in-the-loop verification modeled on `PrincetonPLI/Goedel-Prover-V3` (`apache-2.0`) under `AUR-VER-02`. `[VERIFIED]` / `[INFERRED]`

### 4.4 Priority Integration Roadmap for Aurelius
| Priority | Target Component | Recommended Dataset / Mechanism | Expected Impact |
| :--- | :--- | :--- | :--- |
| **P0** | `build_shards_v7_marin_nemotron.py` | Add `dolma3_mix-6T-1025`, `dolmino`, `longmino` (`odc-by`) + SA license guard | Commercial-clean mid/long-ctx scaling `[INFERRED]` |
| **P0** | `build_shards_v7_marin_nemotron.py` | Add `Nemotron-Math-v2` (`cc-by-4.0` filter) & `OpenCodeReasoning-2` | Stronger math TIR & C++/Py self-critique `[INFERRED]` |
| **P1** | Stage-3A OPD (`train_stage3_opd.py`) | `HuggingFaceTB/smoltalk2` + `allenai/Dolci-Think-SFT-32B` | Dual `think`/`no_think` Pass-1/Pass-3 alignment `[INFERRED]` |
| **P1** | Stage-3B RLVR (`train_stage3_rlvr.py`) | `PrimeIntellect/SWE-rebench-V2-Filtered-Verified` + `DeepScaleR` | Executable SWE + 8K→24K math RLVR `[INFERRED]` |
| **P2** | Stage-3B Formal (`AUR-VER-02`) | `PrincetonPLI/Goedel-Prover-V3` Lean 4 agent loop | Formal theorem-proving RLVR `[INFERRED]` |

---

## 5. Verified Source Table

| Dataset / Model | HF Repo ID | arXiv ID | Verified Scale | License (HF API / Card) | Created / Mod Date |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Atlantic-CC** | `marin-community/Atlantic-CC-Sample` | `2612.02061` | 17.1T tokens (full) | `other` | `2026-11-03` / `2026-12-04` |
| **Nemotron-CC-v2** | `nvidia/Nemotron-CC-v2` | `2508.14444` | Multi-T CC + synth `[UNVERIFIED/OPEN]` | `other` (NVIDIA Data Agmt, gated) | `2025-08-14` / `2026-12-07` |
| **Nemotron-CC-v2.1** | `nvidia/Nemotron-CC-v2.1` | `2512.20856` | 2.5T new EN tokens | `other` (NVIDIA Data Agmt, gated) | `2025-12-12` / `2026-12-07` |
| **Nemotron-Math-v2** | `nvidia/Nemotron-Math-v2` | `2512.15489` | 7.09M rows / 7.5M traces | `cc-by-4.0`, `cc-by-sa-4.0` | `2025-12-15` / `2026-12-08` |
| **Nemotron-Code-v2** | `nvidia/Nemotron-Pretraining-Code-v2` | `2512.20856` | 377M files + synth | `other` (NVIDIA Data Agmt, gated) | `2025-11-25` / `2026-12-07` |
| **Nemotron-Post-v2** | `nvidia/Nemotron-Post-Training-Dataset-v2` | — | Multi-domain SFT/RL | `cc-by-4.0` (auto-gated) | `2025-08-13` / `2025-08-21` |
| **Dolma 3 Mix** | `allenai/dolma3_mix-6T-1025` | `2512.13961` | ~5.9T–6T tokens | `odc-by` | `2025-10-23` / `2026-01-15` |
| **Dolma 3 Dolmino** | `allenai/dolma3_dolmino_mix-100B-1125` | `2512.13961` | 100B tokens | `odc-by` | `2025-11-18` / `2026-02-23` |
| **Dolma 3 Longmino** | `allenai/dolma3_longmino_mix-100B-1125` | `2512.13961` | ~50B–100B tokens | `odc-by` | `2025-11-18` / `2026-02-24` |
| **Dolci SFT** | `allenai/Dolci-Instruct-SFT` (`Think-SFT-32B`) | `2512.13961` | SFT instruction & think mixes | `odc-by` | `2025-11-17` / `2026-03-02` |
| **Dolci RL** | `allenai/Dolci-Instruct-RL` (`Think-RL-32B`) | `2512.13961` | RL prompt & verifier mixes | `[]` in HF API | `2025-11-19` / `2026-01-05` |
| **FineWeb-2** | `HuggingFaceFW/fineweb-2` | `2506.20920` | ~20TB / 5B docs (1000+ lang) | `odc-by` | `2024-12-05` / `2025-10-27` |
| **FineMath** | `HuggingFaceTB/finemath` | `2502.02737` | Tens of B tokens | `odc-by` | `2024-11-25` / `2025-02-06` |
| **MegaMath** | `IFM/MegaMath` | `2504.02807` | 371B tokens | `odc-by` | `2025-03-30` / `2025-04-09` |
| **DCLM Baseline** | `mlfoundations/dclm-baseline-1.0` | `2406.11794` | ~3.8T–4T tokens | `cc-by-4.0` | `2024-06-17` / `2024-07-22` |
| **DCLM-Edu** | `HuggingFaceTB/dclm-edu` | `2502.02737` | Edu-filtered DCLM (>2/5) | `cc-by-4.0` | `2025-03-05` / `2025-03-07` |
| **SmolTalk** | `HuggingFaceTB/smoltalk` | `2502.02737` | Curated + `distilabel` SFT | `[]` in HF API | `2024-11-17` / `2025-02-10` |
| **SmolTalk2** | `HuggingFaceTB/smoltalk2` | — | ~4.8M Mid + 25 SFT | `[]` in HF API | `2025-07-10` / `2025-10-31` |
| **OpenThoughts3** | `open-thoughts/OpenThoughts3-1.2M` | `2506.04178` | 1.2M traces | `apache-2.0` | `2025-05-28` / `2025-06-09` |
| **OpenMathReasoning** | `nvidia/OpenMathReasoning` | `2504.16891` | 3.2M CoT + 1.7M TIR | `cc-by-4.0` | `2025-04-22` / `2025-05-27` |
| **OpenCodeReasoning** | `nvidia/OpenCodeReasoning` | `2504.01943` | ~735K Python samples | `cc-by-4.0` | `2025-04-01` / `2025-05-04` |
| **OpenCodeReasoning-2** | `nvidia/OpenCodeReasoning-2` | `2507.09075` | 2.5M Py/C++ critique triples | `cc-by-4.0` | `2025-05-03` / `2025-05-17` |
| **SYNTHETIC-1** | `PrimeIntellect/SYNTHETIC-1` | — | ~2M R1 traces | `apache-2.0` | `2025-02-20` / `2025-02-21` |
| **SYNTHETIC-2** | `PrimeIntellect/SYNTHETIC-2` | — | ~4M TOPLOC-verified traces | `apache-2.0` | `2025-07-10` / `2025-07-10` |
| **SWE-smith** | `SWE-bench/SWE-smith-trajectories` | `2504.xxxxx` `[UNVERIFIED/OPEN]` | 52K+ instances | `mit` | `2025-04-29` / `2025-07-19` |
| **SWE-rebench V2** | `nebius/SWE-rebench-V2` | `2602.23866` | 32,079 tasks (20 lang) | `cc-by-4.0` (per-repo SPDX) | `2026-02-04` / `2026-11-05` |
| **SWE-rebench V2 Verified** | `PrimeIntellect/SWE-rebench-V2-Filtered-Verified` | `2602.23866` | RL-filtered subset | `cc-by-4.0` | `2026-04-28` / `2026-10-02` |
| **Goedel-Prover-V2** | `Goedel-LM/Goedel-Prover-V2-32B` | `2508.03613` | 8B / 32B Lean 4 prover | `apache-2.0` | `2025-07-14` / `2025-08-27` |
| **Goedel-Prover-V3** | `PrincetonPLI/Goedel-Prover-V3` | — | 27B Lean 4 agent | `apache-2.0` | `2026-12-03` / `2026-12-04` |
| **DeepScaleR** | `agentica-org/DeepScaleR-Preview-Dataset` | — (BAIR blog) | ~40.3K pairs | `mit` | `2025-02-09` / `2025-02-10` |
| **AceReason** | `nvidia/AceReason-1.1-SFT`, `AceReason-Math` | `2505.16400` / `2506.13284` | SFT + RL math/code | `cc-by-4.0` | `2025-06-02` / `2025-06-18` |
