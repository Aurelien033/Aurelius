# Intellectual Ability & Pretraining Science

How to maximize reasoning, coding, and general intellectual capability across **Pretraining (Stage 1)**, **Mid-Training (Stage 2)**, **Post-Training (Stage 3)**, and **Test-Time Compute** — grounded in 2025–2026 frontier research and mapped directly to **Aurelius-Zero-4B-A1B**.

---

## 1. Pretraining Foundations (*Physics of Language Models*)
Pretraining sets the hard ceiling on a model's internal algorithms; RL cannot extract reasoning primitives that were never formed in pretraining:
- **Recursive Structure & Code-Execution Traces:** Exposure to formal grammars, control-flow, and execution traces builds internal dynamic-programming circuits before raw web text dominates.
- **Error-Correction Pretraining Pairs:** Injecting sequences where a flawed reasoning step is immediately followed by self-correction teaches autoregressive recovery rather than compounding mistakes.
- **Knowledge Reversal & Bidirectional Mapping:** Training on inverse queries (attribute $\to$ entity, not just entity $\to$ attribute) prevents the reversal curse.
- **Multi-Token Prediction (`--mtp-weight 0.15`):** Forcing the model to predict $t+2$ alongside $t+1$ prevents short-sighted token loops and improves planning.
- **Looped Latent CoT (`K=2/3` Shared Core):** Re-applying the `12`-layer core in continuous hidden space gives Zero internal deliberation depth without spending discrete output tokens.

---

## 2. Mid-Training Crystallization (Stage-2 — Highest ROI)
In Phi-4, Qwen3, SmolLM3, OLMo-2, and IBM PRISM, **mid-training** multiplies math/code reasoning by `3×–4×` more than post-training RL alone:
- **Synthetic Rephrasing (SwallowCode / SwallowMath):** Rewriting noisy web math/code into clean, self-contained, step-by-step derivations yields the highest capability per token.
- **Zero-Overlap High-Density Data ([`build_shards_stage2_v4_hq.py`](../../aurelius_zero/build_shards_stage2_v4_hq.py)):**
  - `web_hq`: `nvidia/ClimbMix` + `HuggingFaceFW/fineweb-edu`
  - `code_real`: `HuggingFaceTB/stack-edu` (`Python`, `Rust`) + `open-r1/codeforces-cots`
  - `math_clean`: `HuggingFaceTB/finemath` (`finemath-4plus`) + `nvidia/Nemotron-CC-Math`
  - `stem_textbooks`: `smollm-corpus` (`cosmopedia-v2`) + `infiwebmath-4plus`
  - `think_verified`: `OpenThoughts3-1.2M` + `Bespoke-Stratos-17k`
- **Selective Loss (`Rho-1`, `--rho1-keep-frac 0.65`):** Focuses Stage-2 anneal gradients on high-excess-loss reasoning tokens instead of wasting compute on predictable boilerplate.

---

## 3. Post-Training & Self-Play (Stage-3)
- **Co-Resident Dual-Teacher OPD (`Aurelius-9B` + Pass-3 Anchored Self-OPD):** On GB10's `128 GiB` unified memory, `Aurelius-9B` (`~5 GiB` INT4 / `~17 GiB` BF16) + `Aurelius-Zero-4B` (`7.61 GiB`) fit simultaneously (`29.11 GiB` BF16 total).
- **`BatchedLoRAExperts` (`train_stage3_opd.py`):** Wrapping `BatchedExperts` (`w1, w2, w3`) at `r=1` costs only **`5.16M` params (`9.84 MB` BF16)** and unlocks all **`3.52B` routed MoE parameters**.
- **Rank-1 GRPO RLVR (`train_stage3_rlvr.py` + `AZR-Lite`):** Using `G=8` rollouts in `AZR-Lite`'s learnability band ($p \in [0.25, 0.50]$) yields **`90.0%–99.2%`** usable gradient steps with `AUR-VER-02` anti-reward-hacking.

---

## 4. Test-Time Compute & Inference
- **Adaptive Leviathan Speculative Decoding (`serve_zero_spec.py`):** Dynamically chooses $\gamma^*(\alpha, c)$ (`1.541×` measured CUDA BF16 speedup at $\alpha=0.8621$, up to `2.02×` with prelude reuse).
- **TAPS Adaptive Halting:** Exits at Pass 1 on easy tokens and spends Pass 3 on hard reasoning tokens.

---

## 5. Exact Tokenizer Scaling Math (`32K` vs `64K` vs `128K`)
Expanding the tokenizer from `32,768` to `128,000` (`4×`) does **not** give `4×` throughput — it yields only **`~6–8%` fewer tokens** while hurting memory and breaking `uint16` shards:

| Vocab Size | Measured Bytes/Token (`vocab_decision_receipt.json`) | Compression Gain vs `32K` | LM-Head Size (BF16) | `uint16` Shards? |
|---:|---:|---:|---:|---|
| **`32,768`** | **`3.785`** | Baseline (`1.000×`) | `134.2 MB` | Yes |
| `49,152` | `3.8646` | `+2.1%` | `201.3 MB` | Yes |
| `65,536` | `3.904` | `+3.1%` | `268.4 MB` | Yes |
| `128,000` (Zipf est.) | `~4.05–4.10` | `~+6–8%` | `524.3 MB` (`4×`) | **No** (breaks `uint16`) |

*Note:* For a future **v2 from scratch**, **SuperBPE** (multi-word super-tokens) can improve compression by `~20–33%`, whereas for **Aurelius-Zero v1**, real `2×–3×` throughput gains come from **GB10 kernel/profile optimization** (`STAGE2_PROFILE=lean`, `--act-ckpt-every 2/3`, `liger-kernel`, and `NVFP4`).
