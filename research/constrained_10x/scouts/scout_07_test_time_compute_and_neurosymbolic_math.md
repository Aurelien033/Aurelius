# Scout 07: Zero-Training & Low-Cost Test-Time Intelligence Multipliers

**Target Output**: `<WORKSPACE>/aurelius_zero/research_2026-12-13_constrained_10x/scouts/scout_07_test_time_compute_and_neurosymbolic_math.md`  
**Primary Local Reference**: `<WORKSPACE>/aurelius_zero/aurelius_think_engine.py`  
**Date**: 2026-12-13

---

## Executive Summary

Under strict compute/budget constraints, **zero-training and low-cost test-time intelligence multipliers** offer the highest ROI for boosting reasoning accuracy without touching base pre-training weights. By combining:
1. **Anderson Acceleration & damped fixed-point steering** on weight-tied looped cores,
2. **Codex's 112-byte ValueReadout + dual-pointer revision head + deterministic Python/symbolic verifiers** (prioritized over raw majority vote),
3. **3-Tier Cascading (4B -> 9B -> Inkling-2-Mini)** gated by token-level entropy/margin and symbolic verification, and
4. **Test-Time Training (TTT / Dynamic LoRA)** for on-the-fly instance-specific adaptation,

we can achieve frontier-grade reasoning reliability on small/medium open-weight models at a fraction of the inference cost.

---

## 1. Anderson Acceleration & Damped Fixed-Point Steering on Looped Cores

### Problem
Looped / recurrent-depth transformers decouple parameter depth from computational depth by iterating a weight-tied block $z_{k+1} = f_\theta(z_k, x)$. In `aurelius_think_engine.py`, `adaptive_depth_step` (lines 190–222) and `tah2_dynamic_depth_step` (lines 225–247) already implement per-row adaptive depth (1 → 2 → 3 → 4 passes) based on predictive entropy (`tau_ent`) and inter-pass KL divergence (`tau_kl`), plus `tah2_pass1_early_exit` (lines 537–541) for lossless Pass-1 early exit (`p >= 0.95`). However, naive fixed-point iteration ($z_{k+1} = f_\theta(z_k)$) can oscillate, drift, or converge slowly, wasting passes.

### Zero-Training Multiplier: Anderson Acceleration (AA) + Damped Steering
- **Anderson Acceleration (AA)** is a classic black-box fixed-point solver that requires **zero additional training**. Instead of using only the latest iterate $z_k$, AA maintains a small history window of the last $m$ iterates ($m \approx 3\text{–}5$) and residuals $g_k = f_\theta(z_k) - z_k$, solving a tiny $m \times m$ least-squares problem to compute optimal mixing weights $\alpha_i$ ($\sum \alpha_i = 1$) that extrapolate directly toward $z^* = f_\theta(z^*, x)$.
- **Damped Fixed-Point Steering**: When $f_\theta$ is non-contractive (e.g., high-entropy reasoning tokens), raw AA or undamped updates can overshoot. Mixing a damping factor $\beta \in (0, 1]$ ($z_{k+1} = (1-\beta)z_k + \beta \sum \alpha_i f_\theta(z_{k-i})$) stabilizes convergence and prevents rank collapse.
- **Integration with `aurelius_think_engine.py`**: AA can be dropped directly into the inner loop of `adaptive_depth_step` / `tah2_dynamic_depth_step` to reach the `tau_kl` convergence threshold in fewer passes (e.g., 2–3 passes instead of 4+), compounding with `tah2_pass1_early_exit` (~35% compute savings on easy tokens).

---

## 2. Codex's 112-Byte Value Readout + Dual-Pointer Revision Head + Deterministic Verifiers

### Existing Hooks in `aurelius_think_engine.py`
- **Codex 112-Byte Value Readout**: `load_codex_value_readout` (lines 306–312) and `apply_codex_value_readout` (lines 315–317) load `ValueReadout` from `research_2026-12-12/value_readout.py` and apply causal forecast-error logit steering on CPU (`readout.step(token_id, logits_1d, values_prefix)`). At 112 bytes, this adds negligible memory/latency overhead while calibrating token-level confidence.
- **Deterministic Python/Symbolic Verifiers**:
  - `safe_python_tir_eval` (lines 48–151): Strict AST-walking Python TIR math evaluator with **zero `eval`/`exec`/`import`/`open`**, bounded by `max_ops=5000` and `pow <= 1000`.
  - `retool_tir_step` (lines 154–164): Executes `<|code|>...<|/code|>` blocks and injects `<|output|>VALUE<|/output|>` inline.
  - `safe_math_check` (lines 167–177): Pure arithmetic AST evaluator (`+ - * / ** ()`).
- **Priority Over Majority Vote (`select_best_of_n`, lines 320–334)**:
  - Standard majority voting fails on small models due to **correlated hallucinations** (repeating the same wrong answer) and **vote fragmentation** (equivalent answers formatted differently).
  - `select_best_of_n` weights each candidate by `stability * fmt_bonus * ver_bonus`, where `stability = 1 / (1 + mean_kl)`, `fmt_bonus = 1.15` for `</think>`, and `ver_bonus = 1.5` for `verified=True`.
  - **Upgrade**: Enforce **strict symbolic filtering before voting** (Filter-then-Vote). If any candidate passes deterministic AST/TIR verification, prune all unverified candidates *before* clustering, rather than merely applying a 1.5x soft multiplier. Only fall back to stability-weighted majority vote if 0% of candidates pass verification.

### Dual-Pointer Revision Head
- A lightweight dual-pointer revision head tracks both the **current generation cursor** and a **retrospective error/verification pointer** (e.g., pointing back to the last `<|output|>ERROR:` or failed `safe_math_check` span). Combined with `budget_forced_generate` (lines 250–303)—which intercepts premature `</think>` (`id=7`) to inject `"Wait, let me double-check every step."`—the revision head lets the model target-patch faulty intermediate steps instead of regenerating from scratch.

---

## 3. 3-Tier Cascading: `4B -> 9B -> Inkling-2-Mini`

### Architecture
`aurelius_think_engine.py` already implements the 2-tier foundation via `speculative_4b_to_9b_escalate` (lines 493–507), which escalates from `Aurelius-Zero-4B` to `Aurelius-9B` only when token entropy exceeds `entropy_thresh=1.8` or top-2 probability margin falls below `margin_thresh=0.15`.

Extending this to a **3-Tier Cascade (`4B -> 9B -> Inkling-2-Mini`)**:
1. **Tier 1 (4B — Fast Drafter)**: Handles routine tokens, easy reasoning, and initial Best-of-$N$ drafts. Uses `tah2_pass1_early_exit` + `dflare_block_speculate` (lines 510–524) for parallel block drafting.
2. **Tier 2 (9B — Intermediate Arbiter)**: Invoked on high-entropy / low-margin tokens (`speculative_4b_to_9b_escalate`) or when Tier 1's Best-of-$N$ candidates fail deterministic verification.
3. **Tier 3 (Inkling-2-Mini — Deep Reasoning Escalation)**: Invoked *only* when Tier 2 fails symbolic verification (0% verified candidates) or when `effort_to_depth_and_budget` (lines 346–356) is set to `xhigh`/`max` with unresolved high KL/entropy.

This keeps >80% of tokens on the 4B tier while reserving 9B and Inkling-2-Mini strictly for verified-hard bottlenecks.

---

## 4. Test-Time Training (TTT / Dynamic LoRA)

### Mechanism
Static weights freeze after pre-training, causing small models (4B–9B) to fail on out-of-distribution (OOD) logical templates or long-horizon dependencies.
- **TTT Layers (TTT-Linear / TTT-MLP)**: Replace or augment the KV cache with "fast weights"—a small linear model or MLP updated via online self-supervised gradient steps on the test prompt itself. This compresses long-context history into $O(N)$ linear-complexity state updates.
- **Dynamic LoRA (LoRA-TTT)**: Instead of full backpropagation, apply low-rank adapter updates ($W + \Delta W = W + BA$) to attention/MLP projections on the fly for a specific problem instance or task stream.
- **Large Chunk Test-Time Training (LaCT)**: Batches online updates over large token chunks (thousands of tokens) to maximize hardware utilization without stalling autoregressive decoding.
- **Safety Guardrail**: When applying Dynamic LoRA at test time, use `preventative_subspace_project` (lines 367–373 in `aurelius_think_engine.py`) to project test-time gradients orthogonal to protected capability subspaces, and `assistant_axis_cap` (lines 359–364) to prevent activation drift.

---

## Actionable Recommendations

1. **Drop-in Anderson Acceleration**: Add a 3-to-5-step damped AA mixer inside `adaptive_depth_step` in `aurelius_think_engine.py` to cut looped-core passes on high-entropy tokens.
2. **Hard Filter-then-Vote**: Update `select_best_of_n` to strictly filter for `verified=True` candidates whenever at least one verified candidate exists, falling back to `1.5x` weighting only when none verify.
3. **Wire Tier-3 Escalation**: Extend `speculative_4b_to_9b_escalate` into a 3-tier router (`4B -> 9B -> Inkling-2-Mini`) triggered by symbolic verification failure.
4. **Guarded Dynamic LoRA**: Prototype a chunked LoRA-TTT loop for OOD math/code prompts, using `preventative_subspace_project` to preserve base model stability.
