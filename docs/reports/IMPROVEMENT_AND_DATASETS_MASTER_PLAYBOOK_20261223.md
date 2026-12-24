# Aurelius-Zero Improvement, Datasets & Teachers Master Playbook (2026-12-23)

## 1. Stage-2 Leg 1 Verification & Wave-B Leg-2 Transition
- **Loader Fix (`ckpt_config_utils.py`)**: Matched `train_4b_a1b.py` init order (`m.to(device)` + `_restore_fp32_router_buffers` BEFORE `load_state_dict`) and Stage-2 defaults (`doc_mask=True`, `skip_expert_tau=0.005`, `grouped_moe=True` on CUDA).
- **Clean Leg-1 Eval (`eval_stage2_leg1_3b.json`, `--max-seqs 16`)**:
  - `load_report`: `794/794` keys loaded cleanly (`n_experts=28, parent_experts=23`).
  - `pass_scaling`: `val_loss_p1 = 2.0199` (`ppl = 7.54`), `val_loss_p2 = 2.2048` (`ppl = 9.07`), `val_loss_p3 = 2.5706`, `val_loss_p4 = 3.0739`, `agree_p1_p2 = 0.75`.
  - `recall`: `recall_d16_acc = 0.50`, `recall_d64_acc = 0.25`, `recall_d128_acc = 0.25`; exact recall probe outputs `" ALPHA-9472-OMEGA."`.
- **Live GB10 `sm_121` NVFP4 MoE Canary (`gb10_sm121_moe_canary_live.json`)**:
  - All 5 `sm_121` tiles fit strictly under `99 KiB` SMEM (`74.0 KiB` prefill optimal, `38.0 KiB` decode W4A16).
  - Measured `bf16_gemm_ms = 0.5051`, `68.03` TFLOPS.
  - Triton grouped-MoE kernel spec: `overlap_epilogue=False` to preserve `>= 27 KiB` SMEM headroom.

---

## 2. Cloud Fleet Empirical Results (Wave-2 + Wave-3)
- **`kaggle_wave3_hypermoe_spectral_20261223.json`**: `hypermoe_B8_r16` achieved `val_loss = 5.1012` vs `indep_moe_base = 5.1614` (**`-0.0602` nats**) at **`1.78x` smaller MoE bytes** (`4.516 MB` vs `8.016 MB`). Ungated vs sparse top-16 Spectral10M memory showed negligible gain (`+0.0002` at `N=4096`).
- **`kaggle_wave3_ttt_fixed_hyperball_20261223.json`**: Fixed `TTTLoopFastWeight` `(k -> target v)` achieved **`+0.7446` cosine gain** at `L=64` (`0.7370` vs `-0.0076`), `+0.3474` at `L=256`, `+0.1892` at `L=512`. On `MiniLoopedLM`, `Hyperball MuonH` (`5.2302` P2) and `XSA` (`5.2393` P2) were slightly worse than `s8_base` (`5.2142` P2).
- **`kaggle_wave3_loramuon_s8_fast_20261223.json`**: `ts_loramuon_cusolver` and `ts_loramuon_pe_s8` both reached `val_loss = 4.1089` vs `adamw_base = 4.1868` (**`-0.0779` nats**), though `pe_s8` had `orth_err = 1.2246` (needs `fp32` step-1 normalization tuning).
- **`kaggle_wave3_diloco_h100_muloco_20261223.json`**: Short horizons `H=50` (`cos=0.9461`, `nsr=0.0569`) and `H=100` (`cos=0.9339`, `nsr=0.0707`) keep high branch alignment vs `400`-step 4B DiLoCo (`cos=0.05626`, `nsr=16.7746`). Linear merge (`4.96..5.93`) beat naive Hyperball merge (`7.28..8.01`).
- **Active Additive Pretraining Cloud Fleet**:
  - 4 Kaggle GPU pretraining suites dispatched (`run_pretrain_gdn_horizon_no_wd_20261223.py`, `run_pretrain_k1k2_stochk_mono_20261223.py`, `run_pretrain_hypermoe_xsa_muonh_20261223.py`, `run_pretrain_aux_router_engram_20261223.py`).
  - 4 Colab Paid GPU `H=100` DiLoCo 4.086B pretraining workers (`colab_gpu_diloco_leg2_h100_w1..w4`) queued; `w1` and `w2` running on `colab1` (`72.30 CU`) and `colab2` (`171.17 CU`).

---

## 3. Marin-Mochi-535B-A23B Forensics & Conflict Guardrails
Source: `https://huggingface.co/open-athena/Marin-Mochi-535B-A23B` (`535.5B / 22.8B`, `18.2T` tokens, `262K` context).
- **Adopt with Guardrails**:
  - `262K` global-layer query log scaling + `1.66` `qk_mult` at `4K -> 65K -> 262K` transitions (global GQA layers ONLY, never GDN).
  - Unweighted / Hyperball norm-rescaled SWA checkpoint averaging over final 5-10 checkpoints (with base-anchored `isfinite` `.split_cut` masking).
  - `Datakit` proxy-ladder bucket validation before scaling shards.
- **Do NOT blindly apply**:
  - `XSA` on GDN or Loop-2 pass-2 without gating (`+0.0251` worse on `MiniLoopedLM` P2).
  - `Hyperball` on `xHC` mixing matrices, `a_proj`, or norm gains (breaks learned scales; `+0.0160` worse on `MiniLoopedLM`).

---

## 4. Curated `v7` Pretraining, Reasoning, RLVR & Long-Context Datasets

### A. Stage-2 `v7` Pretraining & Mid-Training Mix (`build_shards_v7_marin_nemotron.py`)
All streamed into `uint16` shards on T7 Shield (`2.0 TB` free). Commercial-clean by default (`--include-nc` opt-in for `NC`/`NC-SA`).

| Bucket | `v7_stable` | `v7_anneal` | `v7_longctx_ext` | Verified HF Sources | License |
|---|---:|---:|---:|---|---|
| `web_hq` | 24% | 10% | 30% | `nvidia/Nemotron-CC-v2.1`, `mlfoundations/dclm-baseline-1.0-parquet`, `HuggingFaceTB/smollm-corpus` | NVIDIA / CC-BY-4.0 / ODC-By |
| `code_systems` | 22% | 22% | 30% | `nvidia/Nemotron-CC-Code-v1`, `HuggingFaceTB/stack-edu`, `nvidia/OpenCodeReasoning` (`split_0`) | NVIDIA / Stack-v2 / CC-BY-4.0 |
| `math_proofs` | 20% | 23% | 15% | `nvidia/Nemotron-CC-Math-v1` (`4plus`), `IFM/MegaMath`, `HuggingFaceTB/finemath` (`4plus`), `nvidia/OpenMathReasoning` (`cot`) | NVIDIA / ODC-By / CC-BY-4.0 |
| `stem_specialized` | 13% | 11% | 20% | `nvidia/Nemotron-Pretraining-Specialized-v1.2`, `common-pile/peS2o_filtered`, `common-pile/doab_filtered` (`+MegaScience` if `--include-nc`) | NVIDIA / ODC-By / CC-BY-4.0 |
| `cyber_security` | 6% | 10% | 0% | `sec-research/nist-cybersecurity-training`, `seclab/cvefixes`, `stackexchange/stackexchange_security` | Public / CC-BY |
| `sql_rag_structured` | 6% | 7% | 0% | `gretelai/synthetic_text_to_sql`, `ragbench/ragbench` | Apache-2.0 / CC-BY-4.0 |
| `think_verified` | 6% | 17% | 5% | `open-thoughts/OpenThoughts3-1.2M`, `alibaba-pai/OmniThought`, `AI-MO/NuminaMath-1.5` (`+AM-DeepSeek-R1-Distilled-1.4M` if `--include-nc`) | Apache-2.0 |
| `multilingual_latin` | 3% | 0% | 0% | `HuggingFaceFW/fineweb-2` (`fra_Latn`, `spa_Latn`) | ODC-By-1.0 |

### B. Stage-3A OPD & Stage-3B RLVR / AZR Datasets
- **Stage-3A OPD (Commercial-Clean)**: `open-thoughts/OpenThoughts3-1.2M` (Apache-2.0), `nvidia/OpenMathReasoning` (`cot`, CC-BY-4.0), `nvidia/OpenCodeReasoning` (`split_0`, CC-BY-4.0), `alibaba-pai/OmniThought` (Apache-2.0, difficulty-filtered).
- **Stage-3B Verifiable RLVR / AZR**: `agentica-org/DeepScaleR-Preview-Dataset` (MIT, ~40k math), `nvidia/OpenMathReasoning` (`problem_type == "has_answer_extracted"`), `AI-MO/NuminaMath-1.5` (Apache-2.0, filter out `"proof"`/`"notfound"`), `PrimeIntellect/SYNTHETIC-1` (Apache-2.0, `reward == 1`), `SWE-bench/SWE-smith-py` (MIT, Docker/sandboxed SWE), `PrincetonPLI/Goedel-Prover-V3-train` (Apache-2.0, Lean 4).
- **Strictly Held-Out Eval Only (Blocked in `build_shards_v7_marin_nemotron.py`)**: `livecodebench/code_generation*`, `zai-org/LongBench*`, `openai/mrcr`, `rbiswasfc/ruler`, `tonychenxyz/ruler-full`.

### C. Long-Context Extension Schedule (`2K -> 4K -> 8K -> 32K -> 128K`, Legs 5-8)
- **Leg 5 (`2K -> 4K`)**: `30%` long (`peS2o` + `the-stack-v2`) / `70%` short replay, RoPE `10K -> 50K`, `qk_mult=1.0`, monitor `gdn_alpha_med`.
- **Leg 6 (`4K -> 8K -> 16K`)**: `50%` long (`prolong-data-64K` + `Long-Data-Collections`) / `50%` short, RoPE `50K -> 250K`.
- **Leg 7 (`32K`)**: `60%` long / `40%` short, RoPE `500K -> 1M`, enable GQA log-scaling (`n_floor=8192`).
- **Leg 8 (`128K`)**: `65%` long (`prolong-data-512K` + `the-stack-v2`) + `30%` short + `5%` SFT (`THUDM/LongAlign-10k`, `nvidia/Nemotron-SFT-Long-Context-Transduction-v1`), RoPE `5M`, full GQA log-scaling.

---

## 5. Open-Weights Local GB10 Stage-3A Teachers (`128 GB` Unified Memory)
- **Recommended Local Teachers**:
  1. `Qwen3-30B-A3B` (`FP8`, `~29-32 GB`): Primary math/reasoning trajectory & repair teacher.
  2. `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` (`FP8`, `~30 GB`): Hybrid Mamba-2 + Attention + MoE; primary code/tool/agentic teacher.
  3. `allenai/Olmo-3.1-32B-Instruct` / `Think` (`FP8`, `~32 GB`): Fully open stack (`Dolma 3` + `Dolci`).
  4. `HuggingFaceTB/SmolLM3-3B` (`BF16`, `~6 GB`): Fast OPD smoke tests + YaRN/NoPE recipe reference (`wandb.ai/huggingface/SmolLM3-training-logs`).
- **Avoid**: `google/gemma-3-27b-it` (Gemma Terms distillation restriction); `235B-685B` models (exceed GB10 `95 GB` training envelope).
