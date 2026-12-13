# Forensic Audit of Codex Research (`2026-12-12` to `2026-12-13_b`)

**Auditor:** Scout 01  
**Target Directories:**
- `<WORKSPACE>/aurelius_zero/research_2026-12-12/`
- `<WORKSPACE>/aurelius_zero/research_2026-12-13/`
- `<WORKSPACE>/aurelius_zero/research_2026-12-13_b/`

---

## 1. Executive Summary & Directory Inventory

Codex conducted a rigorous, read-only, CPU-based forensic audit of the live `Aurelius-Zero` training pipeline, `Aurelius-9B` pilot scripts, data manifests, and checkpoint states. Its work is backed by reproducible scripts, SHA-256 receipts, and exact numerical checks.

**Directory Status:**
1. **`research_2026-12-12/`**: Complete. Focuses on the `112-byte` (28-coefficient) and `58-coefficient` adaptive value-cache readouts (`value_readout.py`, `README.md`, `METHODS.md`), the 526,339-parameter dual-pointer evidence-selection prototype (`NEXT_EXPERIMENT.md`), and the Stage 1/Stage 2 training & conversion audit (`SYSTEMS.md`).
2. **`research_2026-12-13/`**: Complete. Expands into launch integrity (`architecture/launch.md`), transition & boundary tests (`architecture/README.md`), independent review of value probes (`architecture/independent_review.md`, `STATE.md`), data/packing/provenance audits (`data/README.md`, `TRAINING.md`), reasoning/grader/tokenizer audits (`reasoning/README.md`, `reasoning/GUIDE.md`), and a 7,528-record literature/repo index (`SOURCES.md`).
3. **`research_2026-12-13_b/`**: **Empty.** Contains three subdirectories (`continuity/`, `documents/`, `induction/`), all of which have zero files. No findings exist on disk in `research_2026-12-13_b/`.

---

## 2. Catalog of Verified Discoveries & Live Landmines

### Landmine 1: `--loop-norm-anchor` + `--swiglu-clamp 7.0` NLL Catastrophe
- **Source:** `research_2026-12-13/architecture/README.md`, `research_2026-12-13/README.md`
- **Verified Finding:** On the physical step-18,000, 23-expert checkpoint (CPU BF16, no gradients), enabling `--loop-norm-anchor` and `--swiglu-clamp 7.0` (configured in `run_stage2_1b_leg.sh`) caused NLL to jump from **`2.7788` → `3.8592`** on 8 training windows (`1,024` predictions, `KL = 1.1027`, `558/1024` top predictions changed) and from **`3.1632` → `4.1005`** on 12 original passages (`152/300` top predictions changed).
  - `--loop-norm-anchor` alone: `2.7788 → 4.5810` (training), `3.1632 → 5.7462` (passages).
  - `--swiglu-clamp 7.0` alone: `2.7788 → 3.4237` (training), `3.1632 → 3.7758` (passages).
  - Every single window and passage worsened.
- **Root Cause:** Stream-0 RMS grows naturally across passes (prelude `298` → core 1 `706` → core 2 `1414` → tail `2200` on training windows). Anchoring stream 0 back to prelude RMS destroys the learned scale, and clamping SwiGLU at `7.0` (imported from GPT-OSS) truncates active representations.

### Landmine 2: `ckpt_final` vs `ckpt_step_018000` Alias Rollback Trap
- **Source:** `research_2026-12-13/architecture/launch.md`, `research_2026-12-13/README.md`
- **Verified Finding:** At 16:42 UTC on Dec 13, `ckpt_final` held **step `15,259`** (shard 20, offset `590,112`, SHA-256 `bebed046bd0c440f`, no `meta.json`), while the latest physical numbered checkpoint held **step `18,000`** (shard 23, offset `30,325,200`, SHA-256 `4f8df83fe6261e3a`).
- **The Trap:** Four symlinks/aliases (`001526`, `004578`, `009156`, `015259`) point to the mutable `ckpt_final`. If `run_stage1_leg1f.sh` is launched prematurely, it creates alias `022889` pointing to `ckpt_final`. The trainer's selector then picks `022889` over `018000` by name, loads `trainer_state.pt` at step `15,259`, and **silently replays 2,741 updates (179,634,176 nominal positions)**, overwriting newer periodic checkpoints.
- **Stage 2 Risk:** `runs/stage1_merged_3b/model.safetensors` is absent, so `run_stage2_1b_leg.sh` would fall back to `15,259` and `v2` shards. Furthermore, Stage 2 prunes old periodic checkpoints *before* validating the resume candidate.

### Landmine 3: `68.45%` Long-Record Truncation & `93.5%` `</think>` Loss at `seq_len=2048`
- **Source:** `research_2026-12-13/TRAINING.md`, `research_2026-12-13/data/README.md`
- **Verified Finding:** A read-only CPU scan of 161 `v2` training files (`8,050,000,000` token IDs) showed:
  - **`68.45%`** of complete-record tokens reside in documents longer than one `2,049`-token packed row (`24.66%` in documents `≥ 16,384` tokens).
  - Across `18,322` sampled records containing token `7` (`</think>`), only `310` (`1.69%`) were intact in sequential packing, and even ideal bin-packing at `seq_len=2048` only fits `1,193` (**`6.5%`**, meaning **`93.5%` `</think>` loss**).
  - Simulated Best-Fit Decreasing (BFD) packing on 16 sampled shards (`799,929,600` raw tokens) increased intact records per slot by **`1.54×`** (`228,103 → 351,091` intact records; `3.24×` for lengths `1,024–2,049`).

### Landmine 4: `4 / 26,417` Vocab ID Mismatch (`Aurelius-Zero` vs `Aurelius-9B`)
- **Source:** `research_2026-12-13/reasoning/README.md`, `research_2026-12-13/README.md`
- **Verified Finding:** `Aurelius-9B` has `248,320` text logits (`248,070` tokenizer entries); `Aurelius-Zero` has `32,768` entries. Out of `26,417` shared vocabulary strings, **only `4` share the same token ID**. The `</think>` token is ID `7` in Zero and `248069` in 9B. Zero ID sequences matched across `6,144` synthetic prompts/answers.
- **Implication:** Direct token-index KL distillation or logit matching between 9B and Zero is mathematically invalid. Transfer must happen at the text/verified-span level and be retokenized.

### Landmine 5: `9B` Pilot Grader Reward Hacking (`1,000 / 1,000` False Accepts)
- **Source:** `research_2026-12-13/reasoning/README.md`, `research_2026-12-13/reasoning/GUIDE.md`
- **Verified Finding:** Both `hf_concise_9b_pilot.py` and `hf_eval_aurelius9b_budget.py` search the *entire* transcript for `\boxed{...}` before checking the final line.
  - On constructed stress tests (`10` formats × `1,000` integers `0–999`), both graders credited **`1,000/1,000`** cases where a correct boxed draft was followed by `</think>` and a **wrong unboxed integer**, and **`1,000/1,000`** cases with an empty final.
  - Both rejected `1,000/1,000` correct boxed nested fractions and `1,000/1,000` correct unboxed answers after a wrong boxed draft.
  - Truthiness fallbacks (`answer or solution` / `answer or ""`) also drop numeric `0`.

### Landmine 6: `112-byte` Value Readout & Revision/Supersession Binding Failure
- **Source:** `research_2026-12-12/README.md`, `METHODS.md`, `value_readout.py`; `research_2026-12-13/STATE.md`, `architecture/independent_review.md`
- **Verified Finding (Value Readout):** A 28-coefficient (`112-byte` FP32) conditional readout reusing block-19 attention values (`cache.attn_kv[(19, 0)][1]`) achieved **`-1.74%` perplexity** (`3.027086 → 3.009572` nats/token) on `65,536` new targets, with `+59` net correct predictions and **`+31` first-occurrence** predictions, eliminating the 16 MiB separate key history. However, it showed **no clear free-running generation win** (`14/32` first-token match across all variants, `0/32` full 32-token match) and **failed under cue shifts** (`=` → `is` dropped lookup from `41/48` to `6/48`).
- **Verified Finding (Revision/Supersession Binding):** A 1,024-feature external ridge classifier on pre-softmax Q·K scores got `190/256` both-right on generated tables (vs `13/256` restricted logits). However, when an explicit instruction invalidated a row containing `?`, the classifier **chose the disallowed row `24/28` times** (`3/28` correct) in the 28-item subset where the rule changed the answer, and **`87/96` times** (`9/96` correct) in the 96-trial rejection test. Meanwhile, a simple input-embedding cosine + rules baseline scored `96/96` exact, `90/96` related-word, and `96/96` invalidated.

### Additional Verified Findings & Landmines
1. **BF16 RMSNorm Update Loss (`research_2026-12-12/SYSTEMS.md`):** All `87,168` values across `66` RMSNorm tensors were **exactly `1.0`** at steps `14,000` through `15,500` because BF16 rounding swallows `lr=0.0003` AdamW updates (`0.000337 < 0.001953125` half-ULP).
2. **4-Stream Collapse (`research_2026-12-12/SYSTEMS.md`):** Lanes 2 and 3 of the 4-stream xHC residual were bitwise identical across **`7,104 / 7,104`** observed block outputs (`243,712` positions).
3. **Cross-EOS Leakage (`research_2026-12-13/architecture/README.md`):** Value convolutions precede recurrence resets and hash memory reads raw preceding tokens across EOS, leaking `0.010106` (conv lag `0.02`) and `0.002292` (random memory projection) into the next document.
4. **Ineffective QK Clipping & GDN-2 Instability (`research_2026-12-13/architecture/README.md`):** QK clipping rescales weights *before* RMSNorm (where positive scaling cancels: `189.694 → 189.693`). GDN-2 state multiplier can reach `2.351` (`α=0.9, β=0.95, ‖k′‖=1.95`).
5. **Zero Voting & TaH2 Depth Bugs (`research_2026-12-13/reasoning/README.md`):** Zero's `1.5×` verifier multiplier loses to 2 identical wrong answers. `TaH2` reports depth `2` while executing depths `1, 1, 2, 3` (`5.375×` block traversals).
6. **v3 Data Builder & Licensing Traps (`research_2026-12-13/data/README.md`):** `build_shards_stage2_v3.py` leaks `2,819/3,000` anneal docs from stable, drops `41/71` val docs on resume, and proposes `Nemotron-ClimbMix` (`CC BY-NC 4.0`, GPT-2 IDs) under a permissive-only policy.

---

## 3. Ruthless Evaluation: Where Codex is Right vs. Too Narrow

### Where Codex is Unambiguously Right
1. **Production & Training Hygiene:** Codex's forensic work on `ckpt_final` vs `018000`, `--loop-norm-anchor` + `--swiglu-clamp 7.0`, BF16 RMSNorm underflow, cross-EOS leakage, `9B` grader reward hacking, and `v3` data-builder bugs is **100% actionable and high-value**. Launching Stage 1f or Stage 2 without fixing these would have burned days of compute on corrupted/regressed runs.
2. **Debunking Inflated 10× Projections:** Codex rightly dismantled unsubstantiated multipliers in `research_2026-12-13_10x/compute/` (e.g., hardcoded `-0.17` cooling offsets, `0.97%` actual block savings from `0.70` early-exit vs claimed `37.5%`, and DiLoCo sims ignoring negative cosine divergence).
3. **Tokenizer & Grader Rigor:** Catching the `4/26,417` vocab ID overlap and the `1,000/1,000` boxed-draft reward hack prevents silent failure in distillation and RLVR.

### Where Codex's Scope Was Too Narrow
1. **Ignoring Local `$0` Frontier Teachers:** Codex treated `Aurelius-9B` and `Aurelius-Zero` as isolated systems, focusing on why token-level KL fails (`4/26,417` overlap) rather than designing a **text-level / verified-trace distillation pipeline** using local `$0` frontier teachers (e.g., `Aurelius-9B` or local open-weights models) to generate synthetic, verifier-checked reasoning traces, counterexamples, and revision-binding datasets.
2. **Ignoring Math-Based Compute Multipliers:** While Codex rightly rejected *fake* multipliers, it stopped at `1.54×` BFD packing and ignored legitimate **algorithmic/systems compute multipliers**—such as multi-token prediction (MTP) speculative decoding, FP8/INT8 quantized inference, or curriculum-weighted RLVR (GRPO/GSPO) on short, verifiable tasks where `seq_len=2048` doesn't truncate `93.5%` of `</think>` tags.
3. **Ignoring Parameter-Space Merging:** Codex noted `stage1_diloco_merges` and `premerge_verify_20261212.json` (which had negative pairwise cosine) only to warn against them, without investigating **structured parameter-space merging** (e.g., TIES, DARE, SLERP, or task-arithmetic) on *same-parent* specialized checkpoints or LoRA/adapter merges as a zero-training-cost way to combine capabilities.
4. **Over-Indexing on CPU-Only Readouts & Toy Probes:** Codex spent massive effort on a `112-byte` post-hoc logit readout (which failed to improve free-running generation) and a `1,024`-weight ridge probe on synthetic `A-M` / `11-54` tables, rather than testing GPU-scale interventions that actually move downstream reasoning benchmarks.
