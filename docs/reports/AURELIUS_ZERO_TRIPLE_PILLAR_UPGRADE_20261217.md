# Aurelius Zero — Triple-Pillar Upgrade Report (Data, Throughput & Progressive Scaling)

**Date:** 2026-12-17  
**Status:** All CPU verification gates **PASS**; live Stage-1 Leg 1F (`PID 1239724`) untouched.

---

## Pillar 1: Frontier High-Quality Data (`build_shards_stage2_v5_hq.py`)
- **Deficit-Based Token-Weighted Sampling**: Replaces per-doc sampling (which let long CoT docs hijack 50% of V4 tokens) with `argmax_b (target_weight[b] - actual_tokens[b] / total_tokens)`.
- **Round-Robin Source Interleaving**: Cycles across all verified ungated raw-text sources inside each bucket from shard 0.
- **6-Bucket `SOURCES_V5` (41 unique live-probed sources)**:
  - `web_hq`: `mlfoundations/dclm-baseline-1.0-parquet`, `HuggingFaceTB/smollm-corpus` (`fineweb-edu-dedup`)
  - `code_real`: `openbmb/UltraData-Code` (`L2` py/cpp/rust + `L3` py), `bigcode/starcoderdata` (`python`), `OpenCoder-LLM/opc-fineweb-code-corpus`, `common-pile/stackv2_edu_filtered`, `nvidia/Nemotron-Pretraining-Specialized-v1.1` (Code-Concepts & Algorithmic), `nvidia/OpenCodeReasoning`, `open-r1/verifiable-coding-problems-python`
  - `math_clean`: `nvidia/Nemotron-CC-Math-v1` (`4plus`, `4plus_MIND`), `IFM/MegaMath` (`megamath-web-pro`, `megamath-text-code-block`), `openbmb/UltraData-Math`, `nvidia/OpenMathReasoning` (`tir`, `cot`)
  - `stem_textbooks`: `HuggingFaceFW/finepdfs-edu` (`eng_Latn` + `full_doc_lid_score >= 0.8`), `MegaScience/MegaScience`, `Nemotron-Pretraining-Formal-Logic/Economics`, `common-pile/stackexchange_filtered`, `common-pile/oercommons`
  - `think_verified`: `nvidia/Nemotron-Post-Training-Dataset-v1` (`math`, `stem`), `nvidia/Llama-Nemotron-Post-Training-Dataset` (`code`, `science`), `PrimeIntellect/SYNTHETIC-1-SFT-Data`, `open-r1/Mixture-of-Thoughts`, `GeneralReasoning/GeneralThought-430K`, `OpenThoughts3-1.2M`
  - `long_context_8k_32k`: `common-pile/arxiv_papers_filtered`, `peS2o_filtered`, `pubmed_filtered`, `project_gutenberg_filtered`, `wikimedia/wikipedia`, `finepdfs-edu` (`min_chars >= 24,000`)

---

## Pillar 2: GB10 Throughput Optimizations & Bug Fixes (`train_4b_a1b.py`, `gb10_stage2_speed_canary.py`, `run_stage2_1b_leg.sh`)
- **Fixed B1 (Silent 4× Loss/Grad Bug) + Activated `fla.modules.FusedLinearCrossEntropyLoss`**: Uses `reduction="sum"` divided by `valid` / `mtp_valid`.
- **Fixed B2 (2× MoE Compute Bug in `moe_dynamic_top_p`)**: Gathers only `uncertain_bool` tokens before `F.grouped_mm`.
- **Fixed B3 (`gb10_stage2_speed_canary.py`)**: Passes explicit Stage-2 Lean/Full CLI flags (`flags_verified: 33`, `CANARY_DRY_RUN: PASS`).
- **Fixed B4 & B5**: Removed duplicate `CausalSelfAttn` `k`/RoPE recomputation under `_fla_forgetting_attn`; extended `polar_express_5` for `steps > 5`.
- **Eliminated Graph Breaks & Blocking Syncs**: Native `F.rms_norm`, cached `_cuda_cap_ge`, static-shape `scatter_add_` MoE counts, O(N) `inv_order`, GPU-vectorized `update_router_bias` (0 `.item()` syncs), out-of-place `xHC` pass-emb (`F.pad`, no 512 MiB `x.clone()`), `torch.compile(base_orth, dynamic=True)`, `torch._dynamo.mark_dynamic(cu_seqlens, 0)`, `torch.set_float32_matmul_precision("high")`, and `--act-ckpt-frac` Bresenham checkpointing.

---

## Pillar 3: Progressive Zero-Shock Scaling (`grow_aurelius_zero.py`)
- **Rung Ladder**: `3.46B (R0)` → `4.09B–4.31B (R1)` → `7.56B (R2B: L=24, E=44)` → `12.33B (R3A: L=28, E=64)` → `15.72B (R3B: d=2560, L=28, E=64, Eng=1M, K=3)`.
- **`--self-test` Verified (`GROW_SELF_TEST: PASS`)**:
  - Axis A1 (`tree` recursive 2-gen `6→8→10`): `0.0` diff
  - Axis A2 (`h_exp` `zero_pad` & `net2wider`): `0.0` diff
  - Axis B (`depth` `8→12` `core_end` LLaMA-Pro + sharp-identity `xHC` `diag=+20, off=-20`): `0.0` diff
  - Axis C (`width` `64→96` `zero_pad`: `3.54e-4`; `64→128` `hyperclone`: `0.0` diff)
  - Axis D (`passes` `2→3` & `engram` `64→256`): `0.0` diff
  - Full 4-axis composed growth + step-1 non-zero grad check: `3.75e-4` diff
