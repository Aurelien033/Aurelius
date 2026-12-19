# GB10 Blackwell FP8 Canary & Knapsack Checkpointing Profile (2026-12-18)

## Verdict
1. **Blackwell FP8 (`sm_121`)**: **`recommend_enable_fp8 = false`**. Do not enable standalone dynamic FP8 linear layers during training on GB10. Unified LPDDR5X bandwidth makes standalone dynamic BF16→FP8 quantization cancel the `1.71–1.73×` Tensor Core GEMM win (`0.77–0.78×` FWD+BWD vs BF16). Keep `--fp8` disabled.
2. **Knapsack-DP Activation Checkpointing**: **Integrated into [train_4b_a1b.py](file:///home/aurelien033/aurelius_zero/train_4b_a1b.py) and [run_stage2_1b_leg.sh](file:///home/aurelien033/aurelius_zero/run_stage2_1b_leg.sh)** behind `--act-ckpt-policy knapsack` (enabled by default for Legs 2–8; live Leg 1 `PID 3012716` untouched).

---

## 1. Blackwell `sm_121` FP8 / MXFP8 / NVFP4 Canary
Source: [gb10_fp8_blackwell_canary_20261218.json](file:///home/aurelien033/Aurelius/docs/reports/gb10_fp8_blackwell_canary_20261218.json) | Script: [gb10_fp8_blackwell_canary.py](file:///home/aurelien033/aurelius_zero/gb10_fp8_blackwell_canary.py) | Peak VRAM: **`0.7617 GiB`**.

### Interleaved A/B Linear Benchmarks
| Shape | Op | BF16 `F.linear` | Legacy Eager FP8 | `torch.compile` Rowwise FP8 | Triton FP8 (`fa=T`) | Raw `torch._scaled_mm` |
|---|---|---:|---:|---:|---:|---:|
| `(16384,2048)@(2048,2048)` | FWD | `1.588 ms` (`86.5 TF/s`) | `14.699 ms` (`0.11×`) | `1.437 ms` (`1.10×`) | `1.502 ms` (`1.06×`) | **`0.927 ms` (`148.3 TF/s`, `1.71×`)** |
| `(16384,2048)@(2048,2048)` | FWD+BWD | **`12.992 ms`** | `77.334 ms` (`0.17×`) | — | `16.695 ms` (`0.78×`) | — |
| `(16384,2048)@(2048,1024)` | FWD | `1.087 ms` (`63.2 TF/s`) | `14.773 ms` (`0.07×`) | `1.136 ms` (`0.96×`) | `1.190 ms` (`0.91×`) | **`0.627 ms` (`109.6 TF/s`, `1.73×`)** |
| `(16384,2048)@(2048,1024)` | FWD+BWD | **`6.441 ms`** | `52.071 ms` (`0.12×`) | — | `8.390 ms` (`0.77×`) | — |

- **Quantization bottleneck (`2048×2048`)**: `row_x = 0.492 ms`, `row_w = 0.073 ms`, `colt_w = 0.102 ms`, `colt_x = 0.901 ms`.
- **Parity**: `fwd_rel = 0.03749`, `fwd_cos = 0.999297`, `grad_x_cos = 0.999296`, `grad_w_cos = 0.999297`. 5-step AdamW toy loss parity: `final_loss_rel_diff = 0.0`.
- **MoE `torch._scaled_grouped_mm` (`28×2048×1024`, `M=8192`)**: Unsupported on `sm_121` in PyTorch 2.14 (`[9.0, 10.0]` only). BF16 `F.grouped_mm` runs at `3.487 ms`.
- **Blackwell `F.scaled_mm` Microscaling (`4096×2048×2048`, BF16 ref `0.5365 ms`)**:
  - `RowWise_FP8_fast_accum`: `0.3167 ms` (`108.5 TF/s`, **`1.69×`**)
  - `MXFP8_BlockWise1x32_SWIZZLE_32_4_4` (`float8_e8m0fnu`): `0.3251 ms` (`105.7 TF/s`, **`1.65×`**)
  - `NVFP4_BlockWise1x16_single_swz32` (`float4_e2m1fn_x2`): **`0.2287 ms` (`150.2 TF/s`, `2.35×`)**
  - `NVFP4_dual_BlockWise1x16_TensorWise_swz32`: **`0.2321 ms` (`148.1 TF/s`, `2.31×`)**
- **Next engineering path**: Do not use standalone dynamic FP8 layers in training. Fuse FP8/NVFP4 quantization into RMSNorm/SiLU epilogues (zero extra LPDDR5X round-trip) or use persistent **NVFP4 weights (`2.35×`)** for inference/serving.

---

## 2. Knapsack-DP Activation Checkpointing Profile
Source: [gb10_knapsack_ckpt_profile_20261218.json](file:///home/aurelien033/Aurelius/docs/reports/gb10_knapsack_ckpt_profile_20261218.json) | Script: [gb10_knapsack_ckpt_profiler.py](file:///home/aurelien033/aurelius_zero/gb10_knapsack_ckpt_profiler.py).

### Measured Per-Block Costs (BF16 Stage-2 Lean Block, Median of 4 Interleaved Trials)
| Regime | GDN `recompute_ms` | GDN `saved_mem_mb` | GDN `ms/GiB` | GQA `recompute_ms` | GQA `saved_mem_mb` | GQA `ms/GiB` | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `legs_1_4_seq2048` (`probe_mbs=2`) | `95.926` | `827.874` | **`118.65`** | `57.282` | `533.617` | `109.92` | `1.801` |
| `legs_5_6_seq4096` (`probe_mbs=1`) | `68.952` | `827.838` | `85.29` | `61.169` | `533.617` | **`117.38`** | `1.801` |
| `legs_7_8_seq8192` (`probe_mbs=1`) | `173.330` | `1655.627` | **`107.20`** | `79.734` | `1067.219` | `76.51` | `2.824` |

*(At target `32,768` tok/mb, retained activation memory scales identically to `6,623 MB/block` for GDN and `4,269 MB/block` for GQA.)*

### Exact 0/1 Knapsack DP vs Bresenham (Same VRAM Budget)
| Group | Naive `(u_gdn, u_gqa)` | Knapsack `(u_gdn, u_gqa)` | Budget (MB) | Used (MB) | Gain (`ms/mb`) | Projected Step Gain |
|---|---:|---:|---:|---:|---:|---:|
| `legs_1_4_seq2048` (`k=1, 20 blk`) | `(5, 1)` | `(5, 1)` | `37,383.9` | `37,383.9` | `+0.0` | `+0.00%` |
| `legs_5_6_seq4096` (`k=2, 32 blk`) | `(6, 1)` | `(2, 7)` | `44,005.2` | `43,128.0` | **`+729.7`** | **`+0.86%`** |
| `legs_7_8_seq8192` (`k=2, 32 blk`) | `(6, 1)` | `(6, 1)` | `44,003.9` | `44,003.9` | `+0.0` | `+0.00%` |

### Risk Flag Before Leg 5 (`seq_len >= 4096`)
- The synthetic `randn` parity check returned **`NaN` inside GDN** at `seq_len=4096` and `seq_len=8192` (matched identically `0.0 / 0.0` at `seq_len=2048`). GQA passed at all three sequence lengths. Audit GDN BF16/FP32 stability at `seq_len >= 4096` with a short real-shard canary before Leg 5 starts.

---

## 3. Integration & Verification Status
- **Integrated**: `_compute_knapsack_ckpt_mask`, `act_ckpt_policy`, cached mask lookup in `AureliusZeroLM.forward`, CLI `--act-ckpt-policy`, unit test in `run_test_resume()` in [train_4b_a1b.py](file:///home/aurelien033/aurelius_zero/train_4b_a1b.py), and `STAGE2_ACT_CKPT_POLICY=knapsack` default in [run_stage2_1b_leg.sh](file:///home/aurelien033/aurelius_zero/run_stage2_1b_leg.sh).
- **Live Stage-2 Leg 1 (`PID 3012716`)**: Untouched and healthy at step 29 (`1.90M` tokens, `peak_gib = 71.899 GiB`, `25 GiB` available RAM).
