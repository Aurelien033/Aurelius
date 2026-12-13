# Synthesis 01: Codex Reconciliation & Immediate Surgical Fixes

**Date:** 2026-12-13  
**Inputs:**
- [scout_01_codex_forensic_audit.md](file://<WORKSPACE>/aurelius_zero/research_2026-12-13_constrained_10x/scouts/scout_01_codex_forensic_audit.md)
- [calc_02_codex_anderson.json](file://<WORKSPACE>/aurelius_zero/research_2026-12-13_constrained_10x/compute/calc_02_codex_anderson.json)

---

## 1. Complete Verdict on Every Codex Finding vs. Our Own Measurements

### A. Discrepancy Resolved: `--swiglu-clamp 7.0` vs. `--loop-norm-anchor`
Codex reported (`research_2026-12-13/architecture/README.md`) that `--loop-norm-anchor` alone caused a massive NLL jump (`2.7788 -> 4.5810` on training windows; `3.1632 -> 5.7462` on passages) and `--swiglu-clamp 7.0` alone caused a smaller jump (`2.7788 -> 3.4237`).

Our isolated measurement on `ckpt_step_018000` ([calc_02_codex_anderson.json](file://<WORKSPACE>/aurelius_zero/research_2026-12-13_constrained_10x/compute/calc_02_codex_anderson.json), `elapsed_s: 315.1`) proves a **critical inversion** of the root cause:
- `baseline_ckpt_018000`: **`2.3745`**
- `plus_loop_norm_anchor_only`: **`2.3745`** (`+0.0000` shock)
- `plus_gqa_log_scaling_0_1_only`: **`2.3745`** (`+0.0000` shock)
- `plus_swiglu_clamp_7_only`: **`3.1223`** (`+0.7478` NLL shock)
- `plus_both_loop_norm_and_swiglu7`: **`3.1223`** (`+0.7478` NLL shock)

**Verdict:** **`--swiglu-clamp 7.0` is the sole driver of the warm-start NLL catastrophe (`+0.7478` NLL).** Both `--loop-norm-anchor` and `--gqa-log-scaling-alpha 0.1` are zero-shock (`0.0000`) on `ckpt_step_018000` and are safe to keep.

### B. Full Verdict Table Across All Codex Findings

| Codex Finding | Verdict | Action |
|---|---|---|
| **1. `--loop-norm-anchor` + `--swiglu-clamp 7.0` NLL shock** | **Partially Confirmed (Refined by `calc_02`)** — `--swiglu-clamp 7.0` causes `+0.7478` NLL shock (`2.3745 -> 3.1223`); `--loop-norm-anchor` and `--gqa-log-scaling-alpha 0.1` have `0.0000` shock. | **Remove `--swiglu-clamp 7.0`** from warm-started Stage-2 (`run_stage2_1b_leg.sh`). Keep `--loop-norm-anchor` and `--gqa-log-scaling-alpha 0.1`. |
| **2. `ckpt_final` (`15,259`) vs `ckpt_step_018000` (`18,000`) Alias Rollback Trap** | **Confirmed (Critical Live Landmine)** — `ckpt_final` points to step `15,259`, while `018000` is the true latest checkpoint. Launching `run_stage1_leg1f.sh` creates alias `022889 -> ckpt_final` and silently replays 2,741 updates. Stage-2 also prunes before validating. | **Fix immediately** in both `run_stage1_leg1f.sh` and `run_stage2_1b_leg.sh` before any launch. |
| **3. `68.45%` Long-Record Truncation & `93.5%` `</think>` Loss at `seq_len=2048`** | **Confirmed (High-Value)** — Sequential packing loses `93.5%` of `</think>` tags at `2048`; BFD packing yields `1.54×` more intact records per slot (`3.24×` for `1024–2049`). | **Enable BFD packing** in data prep / Stage-1f & Stage-2, and pair with longer-context or curriculum-weighted short-task RLVR. |
| **4. `4 / 26,417` Vocab ID Mismatch (`Aurelius-Zero` vs `Aurelius-9B`)** | **Confirmed (Mathematically Sound)** — Direct token-ID KL/logit distillation between 9B and Zero is invalid (`</think>` is `7` vs `248069`). | **Use text/verified-span distillation** (retokenized) from local `$0` frontier teachers (`Aurelius-9B`). |
| **5. `9B` Pilot Grader Reward Hacking (`1,000/1,000` False Accepts)** | **Confirmed (Critical Eval Bug)** — Searching full transcript for `\boxed{...}` credits wrong final answers and drops numeric `0`. | **Fix grader** to parse only the post-`</think>` final answer and use `is not None` instead of truthiness. |
| **6. `112-byte` Value Readout & Revision/Supersession Binding Failure** | **Confirmed (Mixed Utility)** — `112-byte` readout gives `-1.74%` PPL (`3.027086 -> 3.009572`) with zero 16 MiB key cache, though no free-running win yet; revision/supersession probe fails `87/96` times on invalidated rows. | **Adopt** `112-byte` value readout as a lightweight diagnostic/auxiliary head and **add revision/supersession binding** to the eval suite. |
| **7. Additional Landmines** (BF16 RMSNorm underflow at `1.0`, 4-stream lanes 2 & 3 bitwise identical, Cross-EOS leakage, QK clipping before RMSNorm, GDN-2 `2.351×` multiplier, Zero `1.5×` voting, `TaH2` depth `5.375×`, `v3` builder anneal leak + `CC BY-NC 4.0`) | **Confirmed (Valid Hygiene)** — All are real bugs/quirks in the current codebase/data. | **Track & patch** `v3` data builder leaks/licensing and QK/EOS/RMSNorm issues in the next architecture/data pass; do not block immediate `leg1f` / `stage2` hygiene fixes. |

---

## 2. Exact Surgical Fixes for `run_stage1_leg1f.sh` & `run_stage2_1b_leg.sh`

### Fix 1: Eliminate the `ckpt_final` Alias Rollback Trap (Both Scripts)
1. **Never** create a new numbered alias pointing to `ckpt_final` when `ckpt_step_018000` (or any higher-step physical checkpoint) exists.
2. **Explicitly resolve the highest-step physical checkpoint** (`ckpt_step_018000`, verifying `trainer_state.pt` step `== 18000` and `meta.json` presence) rather than relying on lexicographical alias sorting (`022889` > `018000`).
3. **In `run_stage2_1b_leg.sh`:** Validate that the resume/warm-start checkpoint exists and passes a step/SHA-256 sanity check **before** pruning any old periodic checkpoints.

### Fix 2: Remove `--swiglu-clamp 7.0` from Warm-Started Stage-2 (`run_stage2_1b_leg.sh`)
- **Remove** `--swiglu-clamp 7.0` from `run_stage2_1b_leg.sh` (eliminates the `+0.7478` NLL shock `2.3745 -> 3.1223`).
- **Keep** `--loop-norm-anchor` and `--gqa-log-scaling-alpha 0.1` (both verified `0.0000` NLL shock in `calc_02_codex_anderson.json`).

### Fix 3: Enable BFD Packing (`run_stage1_leg1f.sh` & `run_stage2_1b_leg.sh`)
- Switch data packing from sequential concatenation to **Best-Fit Decreasing (BFD)** packing to capture the verified **`1.54×`** increase in intact records per slot (`3.24×` for `1,024–2,049` token records) and reduce `</think>` truncation.

### Fix 4: Adopt Codex's `112-byte` Value Readout + Revision/Supersession Eval
- Integrate the **`112-byte` (28-coefficient) FP32 conditional value readout** (`cache.attn_kv[(19, 0)][1]`) into the evaluation/diagnostic harness (avoiding the 16 MiB separate key history).
- Add Codex's **revision/supersession binding test** (invalidated-row rejection) alongside standard PPL/reasoning evals so we directly measure whether Stage-2 training fixes the `87/96` stale-row failure mode.
