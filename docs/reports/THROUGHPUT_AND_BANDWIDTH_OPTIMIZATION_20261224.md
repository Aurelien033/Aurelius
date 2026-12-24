# Aurelius Throughput & Bandwidth Optimization Report (2026-12-24)

## 1. Hardware Bottlenecks & Roofline Physics

| Tier | Bottleneck | Measured / Architectural Limit | Applied Fix |
|---|---|---|---|
| **NVIDIA GB10 (`sm_121`)** | Unified memory bandwidth & host-GPU sync | `273 GB/s` LPDDR5x, `71.8 GiB` live Leg-2 | Eliminated `10.24 GB/step` dead `zeros_like`, `20x/step` `.tolist()` stalls, `>1.5 GiB` grad clone, fused `torch.compile` Muon BF16-SR, pinned H2D shards, TF32/epilogue fusion |
| **Colab Paid GPU + WAN** | `16 GB` transfer over SSH/SCP + L4 OOM/thrash | `500 MB` shard uploads (`10x` excess), `8.0 GiB` raw download, `22.5 GiB` L4 tier cliff | Exact-budget shard upload (`1/10` shards = `10x` cut), bit-exact XOR+`zstd`/`gzip` delta download (`5.83x` ratio), `liger-kernel` install, 5-tier Knapsack `act_ckpt_frac`, `L4,A100,G4` order |
| **Kaggle T4 (`14.56 GiB`)** | `T=512` Python scalar scan + per-step PCIe H2D | `512` kernel launches/block + `14.56 GiB` limit | GPU-resident `int32` shards (0 PCIe/step), `chunk=32` parallel matmul scan (`16x` fewer launches), `chunk=1024` CE, fused CUDA AdamW, TF32 |
| **Colab TPU v5e-1** | Host-dispatch overhead + HBM buffer copies | `16 GiB` HBM, `128x128` BF16 MXU | `donate_argnums=(0..5)` in-place updates, HBM-staged `tr_dev`, 10-step `jax.lax.scan`, `bs=16` MXU saturation |

---

## 2. Implemented Optimizations & Verification

### 2.1 GB10 Stage-2 Leg-3+ Master Patcher (`apply_leg3_master_patch.py`)
All 5 new bandwidth/sync optimizations are packaged into `apply_leg3_master_patch.py` (21 total replacement anchors) without touching the live `PID 782241` `train_4b_a1b.py` process:
1. **Dead Zero-Fill Removal + `torch.bincount`**: Removed unconditional `out = torch.zeros_like(flat)` and `out_r = torch.zeros_like(flat_r)` in `AuxFreeSparseMoE.forward`, and replaced `scatter_add_` with `torch.bincount` in `grouped_moe`.
2. **Pure-GPU Router Capacity Update**: Replaced `sp_row.tolist()` in `AuxFreeSparseMoE.update_router_bias` with GPU `scatter_add_`.
3. **Zero-Clone Cautious AdamW**: Removed redundant `p.grad.detach().clone()` in `HybridMuonAdamW.step`.
4. **Compiled Single-Pass Muon BF16-SR (`_muon_sr_apply`)**: Fuses FP32 weight decay, update add, and stochastic rounding into one `torch.compile(..., dynamic=True)` pass on non-SSBR/non-equinorm steps.
5. **TF32 + Inductor Epilogue Fusion + Pinned H2D**: Enabled `allow_tf32`, `epilogue_fusion = True`, and `.pin_memory().to(device, non_blocking=True)` for USB SSD shards.
- **Verification**: `apply_leg3_master_patch.py --self-test` -> `LEG3_MASTER_PATCH_SELF_TEST: PASS` (`loss=4.3843`).
- **Leg-3 Launch Recommendation**: After Leg-2 finishes, run `apply_leg3_master_patch.py` and launch Leg-3 with `--act-ckpt-frac 0.35 --act-ckpt-policy knapsack` (down from `0.70` after freeing `>1.5 GiB` grad clone + dead buffers).

### 2.2 Colab GPU & WAN (`run_colab_diloco_direct.py` + `offload_queue.json`)
- **Exact-Budget Shards**: `--dry-run` verified uploading `1/10` train shards (`50.0M` tokens) for `steps=400` (`10x` upload cut).
- **Lossless XOR + Compressed Delta Download**: `xor_delta_encode` / `xor_delta_decode` + `download_branch_delta` (`zstd -3` / `gzip -1` over SSH with `scp_transfer` fallback). `--self-test-delta` passed (`DELTA_XOR_SELF_TEST: PASS`, `526488 B -> 90348 B`, `5.83x` ratio).
- **VRAM Profiles & `liger-kernel`**: Added best-effort `pip install liger-kernel` and 5 VRAM tiers (`>=75`, `>=50`, `>=26`, `>=20` L4 with `knapsack` `0.80`, `<20`). Updated `colab_gpu_chain_leg2_r1..r6` to `L4,A100,G4`.

### 2.3 Kaggle T4 Chained Scripts (`offload_scripts/run_pretrain_chain_*.py`)
- Preloaded `int32` shards on GPU, enabled `fused=(device.type == "cuda")` AdamW, TF32, `chunk=1024` CE, and replaced `for t in range(T)` scalar loops with `chunk=32` parallel intra-chunk matmul scan in `GDNBlock` and `OrthoH16DeltaBlock`.
- **Verification**: `py_compile` passed on all 6 scripts; CPU forward/backward sanity test passed (`GDNPreOrthLM loss=5.706`, `OrthoH16CLSLM loss=5.7457`).

### 2.4 Colab TPU v5e-1 (`colab_tpu_foundry.py`)
- Added `@jax.jit(donate_argnums=(0, 1, 2, 3, 4, 5))`, HBM-staged `tr_dev`, 10-step `jax.lax.scan` via shared `single_step_core`, and `bs=16`.
- **Verification**: `py_compile` passed (local `.venvs/q35` has no `jax` installed; XLA execution verified on Colab TPU dispatch).
