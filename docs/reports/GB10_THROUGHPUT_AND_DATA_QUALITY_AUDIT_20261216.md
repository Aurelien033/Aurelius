# GB10 Throughput (`tok/s`) & Data Quality (`v4_hq`) Engineering Audit

**Date:** 2026-12-16  
**Hardware:** NVIDIA DGX Spark GB10 (`sm_121`, `128 GiB` unified LPDDR5X, `273 GB/s` bandwidth, `~100 TFLOP/s` BF16 peak $\implies$ `366 FLOPs/byte` ridge point).

---

## 1. Throughput Bottleneck Fixes Applied in `train_4b_a1b.py`
1. **Eliminated 200+ CUDA-CPU Syncs/Step (`HybridMuonAdamW.step`):**
   - Added `muon_grad_finite` fast-path from single `clip_grad_norm_` call (eliminates per-tensor `torch.isfinite().all()` syncs).
   - Replaced `float((pf @ v).norm().item())` in `manifold_muon_core_cap` with sync-free `torch.where`.
   - Enabled `fused=True` on `torch.optim.AdamW` when all Adam parameters reside on CUDA.
2. **Eliminated Double LM-Head GEMMs + Raised `chunk_tokens` (`512 -> 2048`):**
   - Fused `aux_ce` + `self_kd` into the single chunked CE pass when `not use_liger` and `rho1_k >= 1.0`, halving `134 MB` LM-head reads.
   - Added `LigerFusedLinearCrossEntropyLoss` support for `mtp_weight` when `--liger-ce` is enabled.
3. **Non-Blocking `int32` H2D Transfers & Single-Sync Step Loss:**
   - Memmap slices transfer as `int32` (`2×` less H2D bandwidth) with `non_blocking=True`, and `loss_acc_t` accumulates on-device.

---

## 2. Lean vs. Full Stage-2 Profile (`STAGE2_PROFILE=lean|full`)
- **`full` (default):** All 30 flags verified by `audit_stage2_readiness.py`.
- **`lean` (`STAGE2_PROFILE=lean`):** Proven high-ROI core (`--normuon --polar-express --ssbr-eta 2e-3 --ssbr-every 10 --expert-equinorm-wd 0.05 --router-ss-aste --attn-diff-gate --gdn-gate-thermostat 1e-3 --router-z-loss 1e-3 --xhc-orth-weight 1e-3`) with `micro_bs=16, grad_accum=2` at `seq=2048` and auto `--liger-ce`.
- **Benchmark Canary:** [`gb10_stage2_speed_canary.py`](../../aurelius_zero/gb10_stage2_speed_canary.py) benchmarks `full_30flag_ace1`, `full_30flag_ace2`, `lean_ace2_mbs16`, and `lean_ace3_mbs16` on GB10 once Stage-1 finishes.

---

## 3. Data Quality Audit (`stage2_v3` -> `stage2_v4_hq`)
- **Gaps Found in `stage2_v3`:** `code` bucket used `cosmopedia-v2` (synthetic prose) + `codeforces-cots` instead of real production code; `finemath-4plus` and `OpenR1-Math-220k` overlapped across `math`/`stem`/`think`.
- **`build_shards_stage2_v4_hq.py` Blueprint:** Zero-overlap 5-bucket mix:
  - `web_hq`: `nvidia/ClimbMix` + `HuggingFaceFW/fineweb-edu` (`sample-10BT`)
  - `code_real`: `HuggingFaceTB/stack-edu` (`Python`, `Rust`) + `open-r1/codeforces-cots`
  - `math_clean`: `HuggingFaceTB/finemath` (`finemath-4plus`) + `nvidia/Nemotron-CC-Math`
  - `stem_textbooks`: `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) + `HuggingFaceTB/finemath` (`infiwebmath-4plus`)
  - `think_verified`: `open-thoughts/OpenThoughts3-1.2M` + `bespokelabs/Bespoke-Stratos-17k`

---

## 4. Post-Stage-1 Package Upgrade Roadmap (After `PID 1239724` Finishes)
1. Install `liger-kernel` (`0.8.7`, pure Python/Triton wheel) $\to$ activates `--liger-ce` automatically in `run_stage2_1b_leg.sh`.
2. Probe `torchao` (`0.18.0`) on `sm_121` for Selective-RHT `NVFP4-FPROP + SR-MXFP8-BWD` (`+36%–61%` speedup).
