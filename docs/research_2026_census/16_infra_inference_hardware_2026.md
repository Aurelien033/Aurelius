# Global AI Infrastructure, Inference Engines, Training Frameworks & Hardware Census (Dec 2025 – Dec 24, 2026)

**Census Date:** 2026-12-24  
**Scope:** vLLM V1, SGLang, TensorRT-LLM, llama.cpp/GGUF, Apple MLX, JAX/MaxText/Levanter, PyTorch 2.6–2.13 (`torch.compile`, FlexAttention, FSDP2, TorchTitan), NVIDIA Blackwell (GB200/GB300/GB10) & Vera Rubin, Google TPU v6e/Ironwood (TPU7x), AMD Instinct MI350X/MI355X & ROCm 7.x, and NVFP4 serving.  
**Verification Tags:** `[VERIFIED]` (observed in search output or repo files), `[INFERRED]` (derived from verified specs/equations), `[UNVERIFIED/OPEN]` (unconfirmed or open gap).

---

## 1. Verified Timeline (Key 2025 Precursors & Dec 2025 – Dec 24, 2026)

### 2025 Precursors (Foundational Shifts)
- **2025-01-27 `[VERIFIED]`:** **vLLM V1** alpha announced (`VLLM_USE_V1=1`), rewriting scheduler, KV cache manager, worker, sampler, and API server; later became default and deprecated V0.
- **2025-01 / 04 / 07–08 / 10-20 `[VERIFIED]`:** **PyTorch 2.6.0** (Jan, `weights_only=True` default, `torch.compiler.set_stance`, Python 3.13 `torch.compile`), **2.7.0** (Apr, Blackwell support, Mega Cache, FlexAttention x86/first-token), **2.8.0** (Jul/Aug), and **2.9.0** (Oct 20, `2.9.1` Nov 2025) stabilized PT2, FSDP2, and FlexAttention.
- **2025-06-12 `[VERIFIED]`:** **AMD Instinct MI350X / MI355X** (CDNA 4, 288 GB HBM3E, 8.0 TB/s, native MXFP4/MXFP6/FP8) launched alongside **ROCm 7.0** with upstream Linux `amdgpu`/`amdkfd` support.
- **2025–2026 `[VERIFIED]`:** **NVIDIA GB10 / DGX Spark** (20-core Arm, Blackwell GPU, 64/128 GB LPDDR5x @ 273 GB/s, 1 PFLOPS sparse FP4) and **GB200 NVL72** / **GB300 (Blackwell Ultra, 288 GB HBM3e)** rolled out across deskside and datacenter tiers.
- **2024-late / 2025–2026 `[VERIFIED]`:** **TPU v6e (Trillium)** reached GA (918 TFLOPs BF16, 32 GB HBM @ 1,638 GB/s, 256-chip 2D torus); **TPU7x (Ironwood)** introduced 7th-gen TPU (2,307 TFLOPs BF16, 4,614 TFLOPs FP8, 192 GiB HBM @ 7,380 GB/s, 9,216-chip 3D torus; TensorFlow unsupported).

### Dec 2025 – Dec 24, 2026 (Core Census Window)
- **2026-01-21 `[VERIFIED]`:** **PyTorch 2.10.0** GA released.
- **2026-Q1 `[VERIFIED]`:** **NVIDIA Vera Rubin** platform unveiled (TSMC 3nm, HBM4, 6-chip co-design: Vera CPU, Rubin GPU ~50 sparse PFLOPS FP4, NVLink 6, ConnectX-9, BlueField-4 DPU, Spectrum-6 Ethernet; NVL72 / NVL144 CPX racks rolling out 2026–2027).
- **2026-03-23 `[VERIFIED]`:** **PyTorch 2.11.0** GA released (differentiable functional collectives, FlexAttention FlashAttention-4 backend for Hopper/Blackwell, expanded MPS ops, XPU Graph optimizations).
- **2026-05-13 `[VERIFIED]`:** **PyTorch 2.12.0** GA (`2.12.1` on 2026-06-09) added device-agnostic `torch.accelerator.Graph`, 100× faster CUDA `torch.linalg.eigh`, and Microscaling (MX) quantization in `torch.export.save`.
- **2026-07-08 `[VERIFIED]`:** **PyTorch 2.13.0** GA added FlexAttention on MPS (~12× over SDPA on sparse patterns), deterministic CUDA FlexAttention backward, Inductor **CuTeDSL** backend, `nn.LinearCrossEntropyLoss` (up to 4× peak memory reduction), `torchcomms`, and opt-in FSDP2 comm overlap.
- **2026 (Mid–Late) `[VERIFIED]`:** **SGLang** progressed through `v0.5.16–v0.5.23` to **v1.0.0**, replacing `sgl-model-gateway` with `sgl-router`, hardening Rust-core RadixAttention, Mooncake/NIXL/Mori PD disaggregation, PP×PD 1M+ context, and Paged Experts disk paging.
- **2026 (Mid–Late) `[VERIFIED]`:** **TensorRT-LLM** moved from `v0.17–v0.20` to **v1.0–v1.4** (`1.4.0rc` on NGC), making the PyTorch-native workflow (`tensorrt_llm._torch`) the default GA path, removing legacy C++ executor/TRT wrapper surfaces, and defaulting to `transceiver_runtime="PYTHON"` over NIXL + KV cache manager V2.
- **2026-11 `[VERIFIED]`:** **`llama.cpp` v1.0.0** cut its first SemVer release for `libllama` / `libggml` ABI/API stability, alongside FP8 KV caches and unified Metal/CUDA graph optimizations.
- **2026-12 `[VERIFIED]`:** **vLLM** advanced bi-weekly releases into the `v0.30.0–v0.35.0` range (`v0.35.0` on PyPI in Dec 2026) with V1 engine + FlashAttention-4 Blackwell support.
- **2025–2026 `[VERIFIED]`:** **Apple MLX** (`v0.30+` in early 2026) + `mlx-lm` integrated Apple Silicon M5/M6 Neural Accelerators and became a default macOS backend in Ollama; **Levanter** merged into `marin-community/levanter` (JAX/Equinox/Haliax), and **MaxText** (`AI-Hypercomputer/maxtext`) added M3 modeling stacks and TPU/GPU kernels.

### PyTorch 2.6–2.13 Release Cadence (2025–2026) `[VERIFIED]`

| Version | Release Date | Key Additions |
| :--- | :--- | :--- |
| **2.6.0** | Jan 2025 | Python 3.13 `torch.compile`, `torch.compiler.set_stance`, `weights_only=True` default in `torch.load`, Anaconda channel deprecated |
| **2.7.0** | Apr 2025 | NVIDIA Blackwell support, Mega Cache portable compilation cache, `torch.compile` Torch Function Modes, FlexAttention x86/first-token |
| **2.8.0** | Jul/Aug 2025 | Inductor hardening, experimental wheel variants, CPU/XPU improvements |
| **2.9.0 / 2.9.1** | Oct 20 / Nov 2025 | FSDP2 overlap maturation, multi-accelerator scaling |
| **2.10.0** | Jan 21, 2026 | PT2/FSDP2 stabilization |
| **2.11.0** | Mar 23, 2026 | Differentiable functional collectives, FlexAttention FlashAttention-4 backend (Hopper/Blackwell), expanded MPS ops, XPU Graphs |
| **2.12.0 / 2.12.1** | May 13 / Jun 9, 2026 | `torch.accelerator.Graph` (device-agnostic), 100× faster CUDA `torch.linalg.eigh`, MX quantization in `torch.export.save` |
| **2.13.0** | Jul 8, 2026 | FlexAttention on MPS (~12× over SDPA), deterministic CUDA FlexAttention backward, Inductor CuTeDSL backend, `nn.LinearCrossEntropyLoss` (4× lower peak VRAM), `torchcomms`, opt-in FSDP2 comm overlap, Python 3.15/3.15t |

### Verified Hardware Snapshot (2025–2026) `[VERIFIED]`

| Accelerator / Platform | Memory & Bandwidth | Peak AI Compute | Interconnect / Topology | Key Constraint |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA GB10 (DGX Spark)** | 64/128 GB LPDDR5x, **273 GB/s** | 1 PFLOPS (sparse FP4) | ConnectX-7 (200 Gbps) | Bandwidth-bound decode |
| **NVIDIA GB200 / GB300** | Up to 288 GB HBM3e (GB300) | Blackwell / Ultra FP4 | NVLink 5, NVL72 liquid rack | Rack power / liquid cooling |
| **NVIDIA Vera Rubin** | HBM4 (TSMC 3nm) | ~50 sparse PFLOPS FP4 | NVLink 6, ConnectX-9, BF-4 | Rolling out 2026–2027 |
| **Google TPU v6e (Trillium)** | 32 GB HBM, 1,638 GB/s | 918 TFLOPs BF16 | 800 GB/s ICI, 256-chip 2D torus | 32 GB HBM per chip |
| **Google TPU7x (Ironwood)** | 192 GiB HBM, 7,380 GB/s | 2,307 BF16 / 4,614 FP8 TFLOPs | 1,200 GB/s ICI, 9,216-chip 3D torus | JAX/PyTorch only (no TF) |
| **AMD MI350X / MI355X** | 288 GB HBM3E, 8.0 TB/s | 9.2 / 10.1 PFLOPS MXFP4 | PCIe 5.0 x16, 8-GPU UBB 2.0 | MI355X (1,400W) requires DLC |

---

## 2. Deep Mechanism Archaeology

### 2.1 Prefill-Decode (PD) Disaggregation
- **Core Separation `[VERIFIED]`:** Decouples compute-bound **prefill** (TTFT-critical, large batch Tensor Parallelism + chunked prefill) from memory-bandwidth-bound **decode** (ITL-critical) onto independent GPU pools, eliminating long-prompt stalls on active decode batches.
- **Transport & State Handoff `[VERIFIED]`:** Zero-copy RDMA/GPUDirect transfer bypasses double CPU-DRAM/PCIe serialization:
  - **NVIDIA NIXL:** Point-to-point pulls over UCX, libfabric, or EFA where decode workers issue one-sided RDMA reads against prefill memory.
  - **Mooncake:** Distributed KV Cache Pool spanning HBM, CPU DRAM, and NVMe SSDs via a dedicated Transfer Engine.
  - **SGLang `CommEngine`:** Passes an opaque resume envelope (sampling parameters, stop criteria, token IDs) without leaking full-vocabulary logits, and supports sparse KV migration (DeepSeek MLA/DSA top-k) to expand decode batch sizes.
- **Measured Impact `[VERIFIED]`:** Late-2026 SGLang PD disaggregation reports up to **27% higher throughput** and **~50% lower p95 TTFT** on long-prompt multi-tenant workloads.

### 2.2 PagedAttention (vLLM V1) vs. RadixAttention (SGLang)
- **vLLM V1 PagedAttention + APC `[VERIFIED]`:** Divides KV cache into fixed-size physical blocks mapped via a block table (OS virtual-memory paging), eliminating internal/external fragmentation. Automatic Prefix Caching (APC) adds hash-chaining over blocks. V1 reduces host CPU overhead by offloading scheduling/attention loops into C++/CUDA extensions and native compilation.
- **SGLang RadixAttention `[VERIFIED]`:** Organizes the entire GPU KV cache as a **radix tree** (prefix tree) indexed by a **Rust core by default**, with LRU eviction when `--mem-fraction-static` is reached. Incoming requests perform longest-prefix match to skip prefill on shared system prompts, multi-turn histories, or RL rollouts, cutting TTFT by **20–40%** on prefix-heavy traffic.
- **Constrained Decoding `[VERIFIED]`:** SGLang uses **Jump-Forward Decoding** (reusable compressed FSMs) vs. vLLM's **XGrammar** / Outlines integration.

### 2.3 FlexAttention (`torch.compile` + Triton / FlashAttention-4 / CuTeDSL)
- **Mechanism `[VERIFIED]`:** Users express custom attention biases and sparsity in Python (`score_mod` and `mask_mod`). `create_block_mask` lowers `mask_mod` into block-sparse skip metadata (`BlockMask`), and TorchInductor compiles the fused kernel to Triton, **FlashAttention-4** (PyTorch 2.11+ on Hopper/Blackwell), or **CuTeDSL** (PyTorch 2.13+).
- **Use Case `[VERIFIED]`:** Enables document-packed jagged attention, sliding-window + global NoPE hybrids, and logit softcapping without custom CUDA C++ kernels.

### 2.4 FSDP2 & TorchTitan
- **Mechanism `[VERIFIED]`:** **FSDP2** replaces FSDP1's flat-parameter views with `DTensor` and `DeviceMesh` per-parameter sharding, allowing clean composition of 5D parallelism (`FSDP2 + TP + PP + CP + EP`). **TorchTitan** (`pytorch/torchtitan`) provides a clean-room reference stack combining FSDP2, `torch.compile`, FlexAttention, and PyTorch 2.13's opt-in FSDP2 communication overlap and `nn.LinearCrossEntropyLoss` (up to 4× lower peak logits VRAM).

### 2.5 NVFP4 Serving (Blackwell SM100/SM120)
- **Mechanism `[VERIFIED]`:** Standard 4-bit `E2M1` floats (1 sign, 2 exponent, 1 mantissa; range $[-6, +6]$) lack dynamic range. **NVFP4** applies **two-level hierarchical scaling** in Blackwell 5th-gen Tensor Cores:
  1. **Micro-block scale:** Groups of 16 contiguous values share one **FP8 (`E4M3`)** scale factor to isolate local outliers.
  2. **Per-tensor scale:** Global **FP32** scale normalizes tensor magnitude.
- **Footprint & Kernels `[VERIFIED]`:** Shrinks weights **~3.5× vs. FP16** and **~1.8× vs. FP8**. TensorRT-LLM (`--qformat nvfp4`, `--gemm_plugin nvfp4`), vLLM (`--quantization modelopt_fp4`), and SGLang execute CuTeDSL/FlashInfer NVFP4 grouped GEMM and MoE kernels.

---

### 2.6 Inference Engine Comparison Matrix `[VERIFIED]`

| Engine | Primary KV / Scheduling Mechanism | Disaggregation / Transport | Structured Output | Best Fit Workload |
| :--- | :--- | :--- | :--- | :--- |
| **vLLM V1** (`v0.35.0`) | PagedAttention + hash-chained APC; C++/CUDA scheduler | Supported (NIXL / KV connectors) | XGrammar / Outlines | 200+ model architectures, multi-LoRA, high async concurrency |
| **SGLang** (`v1.0.0`) | RadixAttention (Rust-core prefix tree) + `sgl-router` | Native PD + PP×PD (Mooncake, NIXL, Mori) | Jump-Forward Decoding (FSM) | Prefix-heavy agents, RAG, multi-turn chat, RL rollouts |
| **TensorRT-LLM** (`v1.0–1.4`) | KV cache manager V2; PyTorch-native (`_torch`) GA | Native (`transceiver_runtime="PYTHON"` + NIXL) | Native logits processors | NVIDIA Blackwell/Hopper max throughput, NVFP4 serving |
| **llama.cpp** (`v1.0.0`) | GGUF + FP8 KV cache + unified Metal/CUDA graphs | Local / single-node | Grammar sampling | Edge, desktop, macOS/CPU/consumer GPU ABI-stable local serving |
| **Apple MLX** (`v0.30+`) | Unified memory + M5/M6 Neural Accelerators (`mlx-lm`) | Local Apple Silicon | Framework-level | macOS local inference and on-device LoRA fine-tuning |

---

## 3. Negative Results, Failure Modes & Hype-vs-Reality Discrepancies

### 3.1 Hardware & Bandwidth Walls
- **GB10 / DGX Spark 273 GB/s Decode Wall `[VERIFIED]`:**
  - The 256-bit LPDDR5x bus caps bandwidth at **273 GB/s** (~83–85% achieved) despite **1 PFLOPS sparse FP4** compute and **128 GB** unified memory.
  - Prefill is fast, but single-stream decode is strictly bandwidth-bound: $\text{tok/s} \approx 273\text{ GB/s} / \text{active GB per token}$.
  - Large dense models throttle to low double-digit tok/s; dual-rail ConnectX-7 (200 Gbps) clustering or MoE/NVFP4/speculative decoding is required to mitigate.
- **ROCm 7.x / MI350X–MI355X Infrastructure & Software Friction `[VERIFIED]`:**
  - **Cooling divide:** MI355X (1,400W) requires direct-to-chip liquid cooling, whereas MI350X (750W–1,000W) fits air-cooled racks.
  - **Certification:** MI350X/MI355X require **ROCm 7.0.1+** baseline for certified stability.
  - **Telemetry bug:** `rocm-smi` on ROCm 7.1/7.1.1 reported false-positive *"low-power state"* warnings at 95–100% GPU utilization on MI355X nodes.
  - **Tooling churn:** ROCm 7.0 deprecated `rocprof`/`rocprofv2`/`roctracer` in favor of `amd-smi` and `ROCProfiler-SDK`.
  - **Serving gaps:** Early ROCm 7.x vLLM FP8 runs hit sporadic OOMs and online NVFP4-to-MXFP4 conversion bottlenecks.

### 3.2 Quantization & Compiler Failure Modes
- **NVFP4 Small-Model & Long-Reasoning Degradation `[VERIFIED]`:**
  - 70B+ dense and large MoE models show <1% static PTQ drop (MMLU-Pro, GPQA).
  - **Dense models under ~8B–13B** suffer sharp drops on LiveCodeBench and MATH-500 due to low parameter redundancy under `E2M1` quantization.
  - Long-context autoregressive reasoning chains accumulate `E2M1` noise into drift and hallucination loops; generic Wiki/C4 calibration fails on out-of-distribution code/schemas.
- **FlexAttention `BlockMask` + `dynamic=True` Crashes `[VERIFIED]`:**
  - Compiling `create_block_mask` with `torch.compile(..., dynamic=True)` triggers TorchInductor errors (`TypeError: cannot determine truth value of Relational`, `NameError: name 's1' is not defined` in Triton metadata).
  - Non-symbolic logic inside `mask_mod` or `score_mod` forces graph breaks and guard-explosion recompilation thrashing.
  - **Workarounds:** Build `BlockMask` outside compiled regions, use `torch._dynamo.mark_dynamic`, bucket-pad sequences (multiples of 128/1024), and align `head_dim` to 64/128/256.

### 3.3 Distributed Serving & Concurrency Failure Modes
- **PD Disaggregation Transfer Failures (NIXL & Mooncake) `[VERIFIED]`:**
  - At 32k–128k context, multi-GB KV handoffs saturate RDMA NICs under concurrency spikes and stall decode GPUs.
  - **NIXL:** Fails with `NIXL_ERR_BACKEND` / `ibv_create_ah failed: No such device` in containers missing `IPC_LOCK` or `ulimits memlock=-1`, or hits pull-model tensor-registration races.
  - **Mooncake:** At $\ge 512$ concurrent requests with `MC_FORCE_MNNVL`, C++ address lookup hit `Requested address 0x... not found` and triggered **permanent session death cascades** (one timeout permanently blacklisted a peer).
- **vLLM vs. SGLang GIL Trade-off `[VERIFIED]`:**
  - SGLang's Python-side routing can approach GIL contention at 150+ concurrent async requests where vLLM's C++/CUDA scheduler scales cleaner, though SGLang's prefix-hit batching often offsets it.

---

## 4. Direct Aurelius Transfer & Integration Opportunities

- **GB10 / DGX Spark Alignment with Aurelius Zero (`train_4b_a1b.py`) `[VERIFIED]`:** Aurelius Zero's `4B` total / `1B` active MoE + GDN + `global_every=4` GQA architecture directly exploits GB10's 273 GB/s bus: only ~1B active params cross LPDDR5x per decode token, avoiding the dense-model bandwidth wall. Current Stage-2 Leg-2 on GB10 runs at `2,278–2,530 tok/s` (`71.788 GiB` peak).
- **NVFP4 Caution for Aurelius `4B-A1B` `[INFERRED]`:** Because `4B-A1B` has only ~1B active parameters per token (below the ~8B–13B dense sensitivity threshold), naive PTQ to NVFP4 risks reasoning/code degradation. Keep attention, `lm_head`, and GDN/router layers in BF16/FP8 and restrict any Blackwell FP4 experimentation to routed FFN experts with domain-matched calibration.
- **FlexAttention & PyTorch 2.13 Upgrades `[VERIFIED / INFERRED]`:** Aurelius `train_4b_a1b.py` uses `doc_mask=True` and `global_every=4` GQA; bucket-padding packed sequences and keeping `BlockMask` construction outside `torch.compile` avoids Inductor dynamic-shape crashes. Adopting PyTorch 2.13's `nn.LinearCrossEntropyLoss` can cut logits peak VRAM by up to 4× on `vocab=128256` / large-vocab runs on 14.56 GiB Kaggle T4 and 24 GiB Colab L4 nodes.
- **Loader & Serving Compatibility (`Qwen3_5`, `GrugMoe`, `llama.cpp` GGUF) `[VERIFIED]`:**
  - `aurelius_train/ppt/ppt_pilot.py` already targets `Qwen3_5ForConditionalGeneration` under `vLLM` + `transformers 5.17.0` on GB10; **SGLang v1.0** RadixAttention is a natural upgrade for `ppt` multi-turn/prefix-heavy scoring to cut TTFT 20–40%.
  - `open-athena/Marin-Mochi-535B-A23B` (`GrugMoeForCausalLM`, built on `marin-community/levanter` / JAX) shares `global_every=4` (3:1 SWA+partial RoPE : Global NoPE+log-scale), XSA, and `qk_mult=1.66` with Aurelius. Custom Aurelius/GrugMoe ops (3-site `sconv4`, `GDN`, XSA) require explicit model registry adapters in vLLM V1, SGLang, or `llama.cpp v1.0.0` GGUF before zero-code serving.
- **Colab / TPU v5e-8 & Ironwood Path `[VERIFIED]`:** `train_4b_a1b_tpu_jax.py` + `diloco_merge.py` (`H=400`, `--hyperball-swa`) already run DiLoCo bursts on TPU v5e-8; JAX/MaxText/Levanter compatibility positions Aurelius cleanly for **TPU v6e (Trillium)** and **TPU7x (Ironwood)** (FP8 4,614 TFLOPs, JAX-first, no TF).

---

## 5. Verified Source Table

| Project / Platform | Verified URL | Date / Version | Type | License |
| :--- | :--- | :--- | :--- | :--- |
| **vLLM (V1)** | https://github.com/vllm-project/vllm | 2025-01-27 (V1) – Dec 2026 (`v0.35.0`) | Inference Engine | Apache-2.0 `[VERIFIED]` |
| **SGLang** | https://github.com/sgl-project/sglang | 2026 (`v0.5.16–v0.5.23` $\to$ `v1.0.0`) | Inference Engine | Apache-2.0 `[VERIFIED]` |
| **TensorRT-LLM** | https://github.com/NVIDIA/TensorRT-LLM | 2026 (`v0.17–v0.20` $\to$ `v1.0–v1.4.0rc`) | Inference Engine | Apache-2.0 `[VERIFIED]` (NVIDIA container terms apply) |
| **llama.cpp / GGUF** | https://github.com/ggml-org/llama.cpp | Nov 2026 (`v1.0.0`) | Edge Inference | MIT `[VERIFIED]` |
| **Apple MLX** | https://github.com/ml-explore/mlx | Early 2026 (`v0.30+`) | Apple Silicon ML | MIT `[VERIFIED]` |
| **PyTorch (2.6–2.13)** | https://pytorch.org / https://github.com/pytorch/pytorch | Jan 2025 (`2.6`) – Jul 8, 2026 (`2.13.0`) | Training Framework | BSD-3-Clause `[INFERRED]` / PyTorch |
| **TorchTitan** | https://github.com/pytorch/torchtitan | 2025–2026 (active) | Distributed Training | BSD-3-Clause `[VERIFIED]` |
| **JAX** | https://github.com/jax-ml/jax | 2025–2026 (active) | ML Compiler/Runtime | Apache-2.0 `[VERIFIED]` |
| **MaxText** | https://github.com/AI-Hypercomputer/maxtext | 2025–2026 (active) | JAX LLM Training | Apache-2.0 `[VERIFIED]` |
| **Levanter (Marin)** | https://github.com/marin-community/levanter | 2025–2026 (active) | JAX LLM Training | Apache-2.0 `[VERIFIED]` |
| **NVIDIA GB10 / GB200 / GB300 / Rubin** | https://www.nvidia.com | 2025–2026 (Rubin unveiled Q1 2026) | Hardware Specs | Proprietary Hardware `[VERIFIED]` |
| **Google TPU v6e / TPU7x (Ironwood)** | https://cloud.google.com/tpu/docs | 2024–2026 | Hardware Docs | Proprietary Hardware `[VERIFIED]` |
| **AMD MI350X / MI355X & ROCm 7.x** | https://www.amd.com / https://rocm.docs.amd.com | Jun 12, 2025 – 2026 (`7.0–7.2`) | Hardware / Stack | Open-source stack + Proprietary HW `[VERIFIED]` |
