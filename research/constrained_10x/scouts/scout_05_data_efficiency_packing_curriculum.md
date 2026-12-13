# Scout 05: 5x–10x Data Efficiency, Packing & Curriculum out of 10B Tokens

**Target:** `<WORKSPACE>/aurelius_zero/research_2026-12-13_constrained_10x/scouts/scout_05_data_efficiency_packing_curriculum.md`  
**Context:** Aurelius Zero operates on a **10B nominal position budget** (Stage 1: 30,518 steps ≈ 2B; Stage 2: 122,072 steps × 65,536 positions = 8,000,110,592 positions). At ~2,000 positions/s, Stage 2 alone takes ~46.3 days. Achieving 5×–10× effective intelligence per token—without multiplying unmeasured heuristics—requires extracting maximum signal from every contributing target.

---

## 1. Best-Fit Decreasing (BFD) Packing vs. Sequential Truncation

### Local Baseline (`research_2026-12-13/TRAINING.md` & `data/README.md`)
* **Current v2/v3 pipeline:** Sequential concatenate-and-split into 2,049-token rows.
* **Measured fragmentation:** Across 799,929,600 raw tokens (425,785 EOS-delimited records), **68.45%** of tokens belong to documents >2,049 tokens, and **24.66%** belong to documents ≥16,384 tokens.
* **Intact record loss:** Only **228,103 / 425,785 (53.6%)** of records fit intact in sequential layout. For length 1,024–2,049, only **25,770 / 83,378 (30.9%)** fit intact. For records containing the special thought-closer token (`token 7`), only **310 / 18,322 (1.69%)** fit intact at 2,049 width.
* **BFD simulation:** Placing fitting records in decreasing length order into the tightest residual capacity per shard (and streaming >2,049-token records separately) yields **351,091 intact records (1.539× overall, 3.24× for 1,024–2,049-token records)** at identical row count (390,428 vs 390,400).

### External Evidence & Implementation
* **Ding et al. (ICML 2024), *"Fewer Truncations Improve Language Modeling"*:** Replacing concatenate-then-split with Best-Fit Decreasing (BFD) bin packing—plus clean segmentation of over-length documents—yielded **+4.7% reading comprehension**, **+16.8% context following**, **+9.2% program synthesis**, and **up to 58.3% reduction in closed-domain hallucinations**, with **zero training-time overhead**.
* **Aurelius Actionable Rule:**
  1. **Separate bins by training source** to preserve intended source shares.
  2. **Enforce document masking** (block attention and state/conv leakage across EOS boundaries—resolving the cross-document convolution/memory leakage noted in `architecture/README.md` first).
  3. **Track *contributing* targets** (post-EOS-mask) and **complete prompt–answer pairs**, not raw tokens.

---

## 2. RHO-1 Selective Language Modeling (Top-$k\%$ Excess-Loss Tokens)

### Mechanism
* **Lin et al. (2024), *"Rho-1: Not All Tokens Are What You Need"*:** Standard pretraining applies uniform cross-entropy loss to every token, wasting compute on trivial boilerplate, predictable syntax, and noisy web tokens.
* **Excess-Loss Scoring:** A small reference model $M_{\text{ref}}$ trained on high-quality target-domain data (e.g., FineMath 4+, verified code, textbooks) scores each token $x_t$ in the pretraining corpus. The excess loss is:
  $$\Delta \mathcal{L}(x_t) = \mathcal{L}_{\text{current}}(x_t) - \mathcal{L}_{\text{ref}}(x_t)$$
  (or offline reference-model loss / perplexity delta).
* **Selective Loss:** Backpropagate only on the **top-$k\%$** (typically $k \in [30\%, 60\%]$ for general pretraining, down to $\sim 3\%\text{–}30\%$ for specialized math/reasoning) highest excess-loss tokens per microbatch, masking the rest from the gradient.

### Expected Efficiency & Aurelius Fit
* **Measured literature gains:** Matched DeepSeekMath on MATH using **~3% of pretraining tokens**; +30% absolute few-shot accuracy on OpenWebMath (15B tokens); consistent general-domain gains on 80B tokens.
* **Aurelius 10B-budget fit:** Because Aurelius is compute- and throughput-bound (~2,000 pos/s), computing $M_{\text{ref}}$ logits **offline** during shard building (storing a 1-bit or uint8 excess-loss mask/weight alongside token IDs) adds **zero GPU step-time overhead** during Stage 2 while concentrating 100% of gradient updates on high-signal tokens (estimated **2×–4× effective token efficiency**).

---

## 3. Automated Domain Mixing: DoReMi, RegMix & Online Bandits

### Comparison
| Method | Mechanism | Compute Overhead | Key Finding for Aurelius |
|---|---|---|---|
| **DoReMi** (Xie et al., 2023) | Group DRO (minimax) with small proxy + reference model | High (adversarial proxy training) | Upweights domains where proxy has high excess loss over reference |
| **RegMix** (Liu et al., ICLR 2025 Spotlight) | Trains ~512 tiny proxy models (e.g., 1M–150M) on random mixtures; fits regression predictor to forecast optimal mix | **~10% of DoReMi**; embarrassingly parallel | Outperforms human-designed mixes up to 7B; uncovers non-linear domain interactions |
| **Online Bandit / Exp3** | Updates domain sampling weights online using per-domain validation loss reduction / gradient norm | Minimal (periodic eval) | Adapts dynamically as domains saturate during 8B Stage 2 |

### Aurelius Actionable Rule
* **Replace static heuristic mixes** (e.g., v3's 35→20% FineWeb-Edu, 20→25% FineMath, 20→23% Codeforces, 8→5% Cosmopedia) with **RegMix at 150M proxy scale** (consistent with AI2 DataDecide's ~80% pairwise ranking accuracy at 150M).
* **Fix the v3 builder's silent fallback bug:** `build_shards_stage2_v3.py` currently falls back silently on open failure (turning Code into Cosmopedia or Reasoning into web math) and lacks a finite unsuccessful-draw limit. Add strict provenance, per-source cursors, and explicit shortfall halts.

---

## 4. Synthetic Textbook & Revision/Supersession Generation

### Fixing Codex's Disallowed-Row Binding & Supply Ceilings
* **The "Textbooks Are All You Need" Paradigm (Phi-1, Cosmopedia, Nemotron-CC):** Phi-1 (1.3B) achieved 50.6% HumanEval pass@1 on just **7B tokens** (6B filtered web code + 1B synthetic textbooks/exercises). High-density pedagogical structure outperforms raw web scrapes by 3×–5× per token.
* **Addressing Aurelius's specific data failures (`data/README.md`):**
  1. **24/28 / 2,819-of-3,000 phase-leakage & family binding:** In `test_mix.py`, 2,819/3,000 anneal documents repeated from stable, and 5 validation records crossed into training in each direction because the split stopped reserving hash-selected families once the validation buffer filled. **Fix:** Maintain a **durable family-to-split table** across all phases/resumes; cluster related problems by canonical prompt/contest/repo family.
  2. **Code & Reasoning supply ceilings:** Codeforces-cots has only 47,780 solutions (~772M tokens at 3 chars/token, far below the 1.672B target without repeats), and rStar-Coder's `code` field was skipped. **Fix:** Generate **synthetic textbook & revision/supersession pairs**—(a) clean, self-contained pedagogical explanations + unit-tested code exercises (Phi-1 style), and (b) **revision/supersession chains** (draft → critique/bug → verified revision) that fit cleanly inside 1,024–2,049 tokens, directly replacing truncated long-CoT traces.

---

## 5. Staged Context Extension: 2K → 4K → 8K → 16K

### Why Staged Extension Beats Native Long-Context Pretraining
* **Compute savings:** Attention is $O(L^2)$ (and KV/activation memory scales linearly/quadratically). Training 8B tokens at 2K and extending via brief continual pretraining stages (e.g., 4K → 8K → 16K) saves **>70% of attention FLOPs** compared to training natively at 16K.
* **RoPE Scaling Mechanics:**
  * **ABF (Adjusted Base Frequency / NTK-Aware):** Increase RoPE base frequency $\theta$ (e.g., $10,000 \rightarrow 500,000 \text{ or } 1,000,000$) at each stage so low-frequency dimensions do not wrap around out-of-distribution while preserving high-frequency local resolution.
  * **YaRN (Peng et al., 2023):** Combines non-uniform (ramp-function) per-dimension frequency interpolation with attention temperature scaling ($mscale$), preventing entropy collapse over long contexts with minimal continual-pretraining tokens.
* **Aurelius Actionable Rule:**
  * Keep Stage 2 primary training at **2,048** with **BFD packing** and **document masking** (maximizing intact exercises).
  * Run a **dedicated, separately measured context-extension cooldown** (2K → 4K → 8K → 16K, ~5–10% of budget) using **ABF/YaRN** and naturally long, intact documents (e.g., the 24.66% of corpus ≥16K tokens, plus long-context reasoning), following OLMo/Olmicro's separation of context extension from mixture changes.
