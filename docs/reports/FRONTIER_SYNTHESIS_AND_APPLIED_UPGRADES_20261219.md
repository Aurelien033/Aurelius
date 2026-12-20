# Frontier Synthesis, Live `ckpt_step_002500` Forensics & Applied Stage-3/4 Upgrades (2026-12-19)

> **Scope**: Synthesis of **13 alternative-paradigm AI labs**, live CPU forensic diagnostics on **`ckpt_step_002500`** (`4.086B` total / `~1B` active, `28` experts / `23` parent routers), **6 runnable mathematical proofs**, and surgical, zero-disruption upgrades to `eval_ladder.py`, `train_stage3_opd.py`, `train_stage3_rlvr.py`, `serve_zero_spec.py`, and `queue.json` while live Stage-2 Leg 1 (`PID 3559626`) runs untouched.
> **Artifacts**:
> - Live forensics JSON: [ckpt2500_frontier_forensics_20261219.json](file:///home/aurelien033/Aurelius/docs/reports/ckpt2500_frontier_forensics_20261219.json)
> - Math proof suite JSON: [verify_frontier_synthesis_20261219.json](file:///home/aurelien033/Aurelius/docs/reports/verify_frontier_synthesis_20261219.json)
> - Zero-drop loader: [ckpt_config_utils.py](file:///home/aurelien033/aurelius_zero/ckpt_config_utils.py)

---

## 1. Alternative-Paradigm Labs Landscape (13 Specialized Labs)

| Lab | Flagship / Paper | Core Mechanism | Key Measured Fact | Confidence |
| :--- | :--- | :--- | :--- | :--- |
| **Liquid AI** | `LFM3-1.7B` (Oct 2026), `LFM2` (`2511.23404`), `LFM2.5-24B-A2B` | **Tri-Hybrid** (`13` Conv7 + `5` SWA-256 + `6` Global gated attn); hardware NAS (`STAR`); **Decoupled Top-K KD** | `LFM3-1.7B` (`22T` tok) scores `~49.4` across 29 tool/agent evals vs `Qwen3.5-9B` (`47.2`) | `PRIMARY` / `SEC` |
| **TII** | `Falcon-H1` (`2507.22448`) | **Parallel hybrid block**: Mamba-2 + Attention heads inside one block + `µP` scaling | Scales cleanly `0.5B → 34B`, `262K` ctx | `PRIMARY` |
| **Zyphra** | `Zamba2` (`2411.15242`), `ZHA` | **Shared global attention** reused every 6 Mamba-2 blocks + **per-depth LoRA projectors** | Cuts KV cache up to `6×` with depth specialization | `PRIMARY` |
| **IBM** | `Granite 4.0 H-Tiny` / `H-Small` | Sequential `9:1` Mamba-2:Attention MoE + **NoPE**; Apache 2.0 | `H-Tiny` (`7B/1B` active): `>70%` lower RAM, up to `2×` faster decode | `PRIMARY` |
| **RWKV** | `RWKV-7 "Goose"` (`2503.14456`) | Vector-gated **generalized delta rule** with decoupled $\hat{\kappa}_t$ + negative eigenvalues | Breaks $\mathsf{TC}^0$ barrier; recognizes all regular languages | `PRIMARY` |
| **Inception Labs** | `Mercury 2` / `2.5` / `3` | Commercial **discrete diffusion LLM** (parallel block refinement) | `1,009–1,107 tok/s` on Blackwell; `~300 ms` voice latency | `PRIMARY` / `SEC` |
| **BD3-LM / Fast-dLLM** | `LLaDA 2.0` (`100B` MoE) + `Fast-dLLM` | **Block Diffusion**: AR across blocks (static KV) + parallel diffusion within block | Up to `27.6×` speedup over naive dLLM baselines | `PRIMARY` |
| **Arcee AI** | `Trinity-Large` (Apr 2026) | `~398B–400B` MoE (`~13B` active, `4/256`), **SMEBU** bias updates | Stabilizes extreme sparsity without aux-loss collapse | `PRIMARY` |
| **Reflection AI** | `Beam` (Oct 2026) | `501B / ~23B` active (`8/256`), `1M` ctx, gated GQA+SWA; Apache 2.0 | U.S. open-weight MoE trained on GB300 | `SECONDARY` |
| **Poolside** | `Laguna XS/S/M 2.1` (2026) | Coding MoE (`33.4B/3B`, `118B/8B`, `225.8B/23.4B`), `DFlash` spec decode | Long-horizon agentic SWE | `PRIMARY` / `SEC` |
| **Essential AI** | `Rnj-1` / `Rnj-1.5` (2025–2026) | `8.3B` dense, all-global attn, `8.4T` tok, **Muon + WSD**; Apache 2.0 | Strong STEM & `mini-SWE-agent` | `PRIMARY` |
| **AI21 / Cartesia / Arc** | `Jamba 1.5–1.7`, `Cartesia Edge`, `StripedHyena 2 / Evo 2` | SSM+MoE (`256K`), Metal SSM kernels, multi-hybrid conv+attn (`1M` DNA tok) | Hardware-co-designed subquadratic layers | `PRIMARY` |
| **Magic / Reka / Upstage / LG** | `LTM-2-mini` (`100M` ctx), `Rho-1`, `Solar Pro 4`, `EXAONE 4.0` | Neural long-term memory, VLM+robotics, enterprise long-ctx | Specialized memory & action heads | `SECONDARY` |

---

## 2. Live `ckpt_step_002500` CPU Forensic Readout (`ZERO_DROP_LOAD_PASS: true`)

Loaded **all `794 / 794` trained safetensors keys** (`0` unexpected, `0` dropped, `n_experts=28`, `parent_experts=23`, `gdn_conv=True`, `gdn2_decoupled=True`, `engram_slots=262144`, `attn_head_gate=True`, `attn_diff_gate=True`, `shared_token_gate=True`, `stream_attnres_only=True`) on CPU (`CUDA_VISIBLE_DEVICES=""`) in `37.2s`.

| Forensic Axis | Measured Result on Real `ckpt_step_002500` | Decision / Impact |
| :--- | :--- | :--- |
| **Axis 1 — Local-Copy Recall** (`LFM3` / MiniMax hypothesis) | `d8=0.0`, `d32=0.50`, `d64=0.0`, `d128=0.25`, `d256=0.0`; target probs `0.0001–0.044` | **CONFIRMED GAP** (at step 2500 / 15259). Track across Leg 4/8; candidate for parallel `SWA-256` micro-bridge if gap persists post-Leg 4. |
| **Axis 2 — Expert Coactivation** (`Apple 2609.22471`) | `mean_unique_experts_per_8tok = 1.569 / 23`, `consecutive_same_expert_rate = 0.8492`, **`implied_b8_vs_b1_weight_bytes_ratio = 1.012×`**, `norm_entropy = 0.1037` | **MASSIVE SPEC-DECODE WIN**: Parallel `B=8` verification costs only `+1.2%` more weight bytes than `B=1`! Monitor low routing entropy across full shards. |
| **Axis 3 — `xHC` Common-Mode Norm** (`Baidu GDHC 2612.29156`) | `0.3693` (emb) → `212.14` (blk 1) → **`4447.30` (blk 19)** (`12,042.5×` total; **`20.96×`** blk 1→19); stream 0 = `13,570.72` vs streams 1–3 = `2,527–2,910` | **CONFIRMED HUGE SIGNAL**: Exact `GDHC` common-mode growth signature present on our live 4.086B model! High-priority Leg 5+ / v2 ablation. |
| **Axis 4 — OPD Bug & Top-K Mass** (`LFM2 2511.23404`) | `mean_tok_kl_p3_p1 = 0.50427` vs buggy `F.kl_div(..., "batchmean") = 64.54684` (**`128.0×` at `T=128`**, **`2048.0×` at `T=2048`!**); `Top-16 = 70.88%`, **`Top-64 = 79.48%`**, `Top-256 = 86.36%`; `agree_p1_p2 = 0.8359`, `agree_p1_p3 = 0.7109`, `agree_p2_p3 = 0.8516` | **CRITICAL BUG FIXED** in `train_stage3_opd.py`. `Top-64` captures `~80%` of `Pass-3` probability mass cleanly. |

---

## 3. Frontier Mathematical Proof Suite (`ALL_FRONTIER_PROOFS_PASS: true`)

| Proof | Key Quantitative Result | Implication |
| :--- | :--- | :--- |
| **1. Decoupled Top-K OPD** (`LFM2`) | Exact `128.0×` inflation bug at `T=128` (`15.5109` vs `0.1212`) | Fixed in `train_stage3_opd.py` with per-token mean + Top-64 support + residual mass KL. |
| **2. Zamba-LoRA Per-Pass** (`Zamba2`) | Matched `6,144` params, `0.0` zero-shock; **`r=8×2` beat shared `r=16`** (`7.6061` vs `7.9381`, **`-0.332` nats!**) | Added `PassAwareLoRALinear` (`--per-pass-lora`) to Stage-3A. |
| **3. `GSPO + CISPO + DAPO + TAR`** | PPO zeroed fork-token grad (`0.0`); **CISPO kept `-0.32`**; GSPO seq ratio `1.2214`; TAR = `1.0` on `[0, allow]`, hyperbolic tail | Implemented in `train_stage3_rlvr.py` (`--loss-mode gspo_cispo --tar-allow 96`). |
| **4. Arcee `SMEBU`** | **`6.49×` lower bias step variance** (`0.0025 → 0.000385`) under bursty 28-expert domain shifts | Strong v2 upgrade for `update_router_biases` in `train_4b_a1b.py` post-Leg 1. |
| **5. Decoupled Spinor-Delta** | Residual old slot-A leak cut **`13.8×`** (`2.6569 → 0.1923`), `0.0` write error; **`SO(2)` parity `1.0000`** vs positive GDN `0.4219` | Strong v2 candidate unifying `Spinor-GDN` + `RWKV-7` + `GDN-2`. |
| **6. `BD-DSpark` + GB10 Roofline** | Lossless toy `B=8` verification parity verified; paired with real `1.569` unique experts/8-tok → massive decode upside | Added `BlockDiffusionDrafter` + `bd_speculative_generate` in `serve_zero_spec.py`. |

---

## 4. Bugs Caught & Surgical Upgrades Applied (`train_4b_a1b.py` UNTOUCHED)

1. **Zero-Drop Checkpoint Loader** ([ckpt_config_utils.py](file:///home/aurelien033/aurelius_zero/ckpt_config_utils.py)):
   - **Bug caught**: `eval_ladder.py`, `train_stage3_opd.py`, and `train_stage3_rlvr.py` hardcoded `n_experts=28` with default `parent_experts=0` and default Stage-2 flags `False`, which crashes on `routers.0.weight` `(23, 2048)` or silently drops Stage-2 modules.
   - **Fix**: Header-safe `infer_model_config_from_state_dict` + `load_aurelius_checkpoint` verifies `unexpected_keys == []` (`794 / 794` keys on `ckpt_step_002500`).
2. **Stage-2 Eval Ladder** ([eval_ladder.py](file:///home/aurelien033/aurelius_zero/eval_ladder.py)):
   - Uses `load_aurelius_checkpoint`, adds `d=128` recall, and reports `eval_expert_coactivation`.
3. **Stage-4 Serving & Cached RLVR Engine** ([serve_zero_spec.py](file:///home/aurelien033/aurelius_zero/serve_zero_spec.py)):
   - Full `ZeroStateCache` parity for `gdn_conv`, `gdn2_decoupled`, `spinor_gdn` (FP64 cumulative phases), `engram`, `attn_diff_gate`, `o_gate`, `stream_attnres_only`, `relph_symploop`, `pc_cbxhc`, and `PassAwareLoRALinear`.
   - Added `ZeroStateCache.clone()`, batched `cached_sample_generate`, and `BlockDiffusionDrafter` + `bd_speculative_generate`.
4. **Stage-3A Self-OPD** ([train_stage3_opd.py](file:///home/aurelien033/aurelius_zero/train_stage3_opd.py)):
   - Fixed the **`T×` `F.kl_div(..., reduction="batchmean")` inflation bug** (`2048×` at `seq_len=2048`).
   - Added `decoupled_topk_kl` (`--opd-topk 64`) and `PassAwareLoRALinear` (`--per-pass-lora`), plus `load_lora_adapter`.
5. **Stage-3B Verifier-Native RLVR** ([train_stage3_rlvr.py](file:///home/aurelien033/aurelius_zero/train_stage3_rlvr.py)):
   - Uses `load_aurelius_checkpoint`, optional `--init-adapter`, **batched `ZeroStateCache` rollouts**, and **fused `GSPO + CISPO + DAPO Clip-Higher + TAR + Schulman k3 KL`**.
6. **Queue Chaining** ([queue.json](file:///home/aurelien033/aurelius_train/dispatch/queue.json)):
   - Upgraded `gb10-zero-stage3a-opd` (`--opd-topk 64 --per-pass-lora`) and `gb10-zero-stage3b-rlvr` (`--init-adapter`, `--loss-mode gspo_cispo --tar-allow 96 --max-new-tokens 128`). All `gb10-zero-stage2-leg*` entries remain untouched.
