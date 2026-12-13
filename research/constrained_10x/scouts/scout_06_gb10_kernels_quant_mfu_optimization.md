# Scout 06: Pushing NVIDIA GB10 (SM121) MFU from 13.84% to 35%–55%+

**Target Hardware:** NVIDIA GB10 Grace-Blackwell Superchip (`sm_121` / `sm_121a`), 128 GB LPDDR5X unified memory (~273 GB/s bandwidth), 99 KB shared memory per CTA.  
**Target Codebase:** `<WORKSPACE>/aurelius_zero/train_4b_a1b.py` (3:1 ChunkGDN : GQA Full-Attn hybrid MoE).

---

## Executive Summary: Why GB10 MFU Sits at 13.84%

On GB10, compute-to-bandwidth ratio is extreme: Tensor Cores can deliver hundreds of TFLOPS, but **LPDDR5X unified memory provides only ~273 GB/s** (vs. 3,350 GB/s on H100 or 8,000 GB/s on B200). Every un-fused memory round-trip, BF16 weight read, materialized logit tensor, or CPU-GPU sync stalls the Tensor Cores.

In `train_4b_a1b.py`, six specific bottlenecks cap MFU at ~13.84%:
1. **Materialized FP32 logits** in the chunked `F.cross_entropy` loop (`L867–905`).
2. **Python-loop MoE fallback** for `top_k > 1` and BF16 `F.grouped_mm` (`L536–566`).
3. **`torch.compile` graph breaks & missing `fullgraph=True`** (`L1711`, `.item()` syncs, `if not mask.any(): continue`).
4. **Per-tensor FP8** (`_FP8LinearFn`, `L98–151`) instead of **SM121 block-scaled MXFP8 / NVFP4**.
5. **Default FLA `ChunkGDN` Triton configs** exceeding or under-scheduling SM121's 99 KB shared memory ceiling.
6. **BF16/FP8 weight traffic** where **E8-QAT / QTIP** lattice quantization can cut bandwidth pressure by 2–4×.

---

## 1. Liger-Kernel Fused Chunked Cross-Entropy

### Current Bottleneck in `train_4b_a1b.py`
Lines `867–905` compute cross-entropy (plus MTP and P1 auxiliary/KD losses) in a Python loop over chunks, calling `self.head(flat_h[s:e]).float()` and passing the materialized FP32 `[chunk, vocab_size]` logits to `F.cross_entropy`.
- On 273 GB/s LPDDR5X, writing and reading `[B*T, V]` FP32 logits wastes massive memory bandwidth and caps batch size/sequence length.
- Line `869` (`valid = int((flat_t != -100).sum().item())`) also forces a **CPU-GPU synchronization** every step.

### Fix: `LigerFusedLinearCrossEntropyLoss`
- **Mechanism:** Fuses `lm_head` linear projection + online softmax + cross-entropy into a single Triton kernel, chunking along the vocabulary/token dimensions in SRAM so the full `[B*T, V]` logit tensor is **never materialized** in unified memory.
- **Expected Impact:** 60%–80% reduction in peak logit memory, ~20%–30% end-to-end step-time speedup on bandwidth-bound hardware, and larger micro-batches to feed Tensor Cores.
- **Integration:** Replace the `ce_sum` loop (L870–875) with `liger_kernel.transformers.LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="sum")` passing `(self.head.weight, flat_h, flat_t)`.

---

## 2. `F.grouped_mm` for MoE (`AuxFreeSparseMoE`)

### Current Bottleneck in `train_4b_a1b.py`
In `AuxFreeSparseMoE.forward` (`L536–566`):
```python
if self.grouped_moe and self.top_k == 1 and flat.is_cuda and hasattr(F, "grouped_mm") and torch.cuda.get_device_capability(flat.device) >= (9, 0):
```
1. **`top_k > 1` Fallback:** Any run with `top_k >= 2` skips `F.grouped_mm` and enters `for ei in range(self.n_experts):` (`L549`), which launches up to `n_experts` separate small GEMMs per layer.
2. **BF16 Casts:** `self.experts.w1.bfloat16()` (`L543–546`) casts weights on every forward pass.

### Fix: Unified `F.grouped_mm` for All `top_k >= 1`
- Flatten `(B*T, top_k)` routing indices and weights:
  - `ids = topk_idx.reshape(-1)`
  - `weights = topk_w.reshape(-1, 1)`
  - `tok_ids = torch.arange(flat.shape[0], device=flat.device).repeat_interleave(self.top_k)`
- Sort `ids` once (`order = torch.argsort(ids)`), gather `x_sorted = flat[tok_ids[order]]`, compute `offs = torch.bincount(ids, minlength=self.n_experts).cumsum(0).to(torch.int32)`, run `F.grouped_mm` for `w1`, `w3`, `w2`, and `index_add_` back to `out` using `tok_ids[order]`.
- Keep expert weights natively in BF16 (or FP8 via `torch._scaled_grouped_mm`) to eliminate per-step `.bfloat16()` casts.

---

## 3. `torch.compile` Fullgraph Fixes in `train_4b_a1b.py`

Currently `L1711` only does `m.blocks[i] = torch.compile(m.blocks[i])` without `fullgraph=True` or `dynamic=True`.

### Specific Graph Breaks to Fix
1. **MoE Python Loop (`L549–553`):** `if not mask.any(): continue` and `torch.where(mask)` cause data-dependent control flow and dynamic shapes. Replacing the loop with the unified `F.grouped_mm` path above eliminates this break.
2. **Device Capability Checks Inside `forward` (`L108`, `L536`, `L555`):** `torch.cuda.get_device_capability(...)` inside `forward()` should be hoisted to `__init__` as a boolean attribute (`self.is_sm90_plus`, `self.is_sm89_plus`).
3. **CPU-GPU Sync (`L869`):** `valid = int((flat_t != -100).sum().item())` forces a sync. Keep `valid` as a 0-D GPU tensor (`(flat_t != -100).sum().clamp(min=1)`) and divide in FP32 on GPU.
4. **Custom Autograd (`_FP8LinearFn`, `L113`):** Custom `torch.autograd.Function` breaks `fullgraph=True` unless registered via `torch.library.custom_op` or replaced with `torch._scaled_mm` / `torchao` float8 linear layers.
5. **Compile Flags:** Use `torch.compile(m.blocks[i], fullgraph=True, dynamic=True)` (after fixing the above) so Inductor fuses RMSNorm, RoPE, SwiGLU, and residual adds into minimal-bandwidth kernels.

---

## 4. MXFP8 / NVFP4 SM121 Tensor Core Kernels

### Hardware Reality on SM121 (GB10)
- **No `tcgen05` / `TMEM`:** Unlike datacenter Blackwell (`SM100`/`SM110`), `SM121` uses the `mma.sync.aligned` + TMA instruction lineage with a **99 KB shared-memory** limit per CTA.
- **Native Block-Scaled Formats:** `SM121` natively accelerates **MXFP8** (OCP Microscaling, block size 32, E8M0 scale) and **NVFP4** (block size 16, FP8 E4M3 micro-scale + FP32 tensor scale) when targeting `sm_121a` in CUTLASS / `torchao` / FlashInfer.

### Upgrade Path from `_FP8LinearFn`
- `train_4b_a1b.py` (`L98–102`) currently uses **per-tensor** FP8 (`_fp8_quantize` computes a single `amax` scalar), which suffers quantization outliers and misses SM121's block-scaled hardware path.
- **Action:** Migrate dense linears and MoE experts to **MXFP8** (training) via `torchao` block-scaled `Float8Linear` / `torch._scaled_mm` with 1x32 block scaling, and **NVFP4** for inference/QAT. This cuts activation/weight memory traffic in half vs. BF16 on the 273 GB/s LPDDR5X bus.

---

## 5. FLA Triton `ChunkGDN` Tuning for SM121

In `train_4b_a1b.py` (`L27, L360–380`), `ChunkGDN` calls `fla.ops.gated_delta_rule.chunk_gated_delta_rule`.

### SM121-Specific Tuning
- **99 KB Shared Memory Ceiling:** Default FLA Triton autotune configs tuned for Hopper/B200 (228 KB SRAM) often use `num_stages=3..4` and large `BLOCK_SIZE_M/N` (e.g., 128x128), causing SRAM allocation failures or register spilling on SM121.
- **Recommended Triton Configs:**
  - Constrain `BLOCK_SIZE_M` / `BLOCK_SIZE_N` to `32x64` or `64x64`.
  - Set `num_stages=2` (or `3` max) and `num_warps=4` or `8`.
  - Ensure `chunk_size=64` (already default in `ModelConfig`) and enforce `--linear-attn-backend triton` rather than datacenter-only `TMEM` plugins.
  - Keep `use_qk_l2norm_in_kernel=True` (already used at `L377/380` when not `use_kdam`/`gdn2_decoupled`) to avoid extra HBM round-trips.

---

## 6. E8 / QTIP Lattice Quantization

On a 273 GB/s unified-memory chip, **weight-read bandwidth** dominates both MoE expert routing and autoregressive decoding:
- **E8 Lattice Quantization (QuIP# / E8-QAT):** Uses the 8D $E_8$ lattice with Randomized Hadamard Transforms (RHT) for near-lossless 2-bit–4-bit weights. **E8-QAT** provides closed-form arithmetic projection without lookup tables, making it viable for **Quantization-Aware Training** in `train_4b_a1b.py` with Straight-Through Estimators (STE).
- **QTIP (Trellis Coded Quantization):** Scales beyond 8D to >100D using bitshift trellises, achieving superior 2-bit–3-bit perplexity with fast L1/shared-memory decoding. Best suited for **post-training compression / inference** on GB10, cutting weight-read traffic by 4–8× vs. BF16.

---

## Prioritized Roadmap to 35%–55%+ MFU

| Priority | Optimization | Target in `train_4b_a1b.py` | Expected MFU / Speedup Impact |
| :--- | :--- | :--- | :--- |
| **P0** | Liger-Kernel Fused Chunked Cross-Entropy | `L867–905` (`F.cross_entropy` loop) | -60%–80% logit memory, +20%–30% throughput |
| **P0** | Unified `F.grouped_mm` for `top_k >= 1` | `L536–566` (`AuxFreeSparseMoE`) | Eliminates Python expert loop & syncs |
| **P1** | `torch.compile(fullgraph=True, dynamic=True)` | `L1711`, `L869`, `L108`, `L549` | Fuses elementwise/norm ops, cuts LPDDR5X traffic |
| **P1** | FLA `ChunkGDN` Triton 99 KB SRAM tuning | `L360–380` (`_fla_chunk_gdn`) | Prevents SRAM spill/fallback on `sm_121` |
| **P2** | MXFP8 / NVFP4 block-scaled Tensor Cores | `L98–163` (`_FP8LinearFn`) | 2×–4× bandwidth reduction vs. BF16 |
| **P3** | E8-QAT (training) / QTIP (inference) | Model weights / QAT wrapper | 4×–8× weight bandwidth reduction |
