# 4-Agent Cross-Audit & Unified Upgrade Synthesis (2026-12-12)
**Antigravity × Claude × Codex × Hermes — Complete Findings, Bug Registry, & Unified Action Plan**

---

## 1. 4-Agent Provenance & Coverage Matrix

| Agent | Session / Output Sources | Core Focus & Unique Contributions |
| :--- | :--- | :--- |
| **Antigravity** | 8 parallel scouts + `sim1`–`sim4` + [AURELIUS_10X_REVOLUTIONARY_MASTERPLAN_20261212.md](file:///home/aurelien033/aurelius_zero/AURELIUS_10X_REVOLUTIONARY_MASTERPLAN_20261212.md) | 156-pt live power-law fit ($R^2=0.99823$), roofline & unit economics (`$0.49/1B`–`$39.68/1B`), forensic DiLoCo `cos=0.0515` (`NSR=18.42×`) proof, MoE coupon-collector `LoopSpec` proof, live HF ablations (`JOB5`, `JOB7`). |
| **Claude** | `2e2d1473-...jsonl` + 12 subagent logs + `Claude-Team-Scan/` + `Claude-Lab-Scan/` | **Real checkpoint audit**: `a_proj`/`b_proj` on Muon (`9.21×` RMS blowup), missing `conv1d` in `ChunkGDN`, Stage-1 `muon_wd=0` (`7.6–9.2×` drift), 9B BF16 `rne` merge loss (`79%`/round), `Qwen3.8-Flash-Next`, `Phi-4-mini-reasoning`, `Nemotron-CC-Math` `phi-4` license caveat. |
| **Codex** | `research_2026-12-12/` + `research_2026-12-11/goal-all-labs/` + 4 rollouts | **6 code/eval bugs** in `aurelius_im3_trainer.py` & `aurelius_think_engine.py`, `mtp_weight` EOS leakage, `8.39M` unreachable `cp_dves` params, Stage-1↔Stage-2 `25.41%` 128-tok overlap, `PAR` norm-anchoring (`arXiv:2610.27628`), `112B` ValueReadout (`-1.74%` PPL). |
| **Hermes** | `~/.hermes/state.db` (`20261210_144544_0cc404` + 14 subagents) + `goal-all-labs/` | **`FLA #2074`** (silent GDN-2 bwd divergence in `0.6.1`), **`FLA #1077`** (`>65535` grid bug), FlashQLA `sm_121` exclusion (`#1094`), `rStar-Coder` `code`-field drop, SGLang `EntryClass` + FP32 GDN state (`222/256` vs `205/256` BF16). |

---

## 2. 14 Real Checkpoint- & Code-Verified Bugs Caught Across the 4 Sessions

| # | Agent | Exact Defect | Measured Impact | Fix Status |
| :---: | :---: | :--- | :--- | :--- |
| 1 | **Claude** | `a_proj` / `b_proj` (`16×2048` GDN gates) optimized by Muon instead of AdamW | `9.21×` RMS blowup (`0.2035`), binary `0/1` GDN decay saturation | **FIXED** in `train_4b_a1b.py` |
| 2 | **Claude** | Zero `conv1d` anywhere in `ChunkGDN` | Missing local shift/n-gram mixing vs Qwen3.5/KDA/GDN | **FIXED** (`--gdn-conv`, identity-init `k=4`) |
| 3 | **Claude** | Stage-1 `muon_wd=0` | `7.6–9.2×` weight RMS drift by step 16k | Mitigated (`--muon-wd 0.005` in Stage-2) |
| 4 | **Claude** | 9B P1/P3 BF16 `rne` merges + `presence_penalty=1.5` | `~79%` delta loss/round; math digit suppression | Documented for 9B v3 |
| 5 | **Codex** | `verify_math_answer` 18/36 False Positives | `TP=10, FP=18`; accepts `17 and 42`, `42 42`, leaks in `<\|think\|>` | **FIXED** in `aurelius_im3_trainer.py` |
| 6 | **Codex** | `d_loop_opd_loss` `O(n)` sequence-length scaling | `0.33` @ `n=1` → `168.2` @ `n=512` | **FIXED** (per-token masked mean) |
| 7 | **Codex** | `gspo_dapo_drgrpo_loss` un-detached `old_logprobs`/`advantages` | Gradient leaks into reference logprobs/rewards | **FIXED** (`.detach()` + GSPO `3e-4/4e-4`) |
| 8 | **Codex** | `expand_pass_embeddings` missing `moe.routers`/`router_bias` | `load_state_dict` fails on `K=2→4` | **FIXED** (clones last-pass routers/biases) |
| 9 | **Codex** | `budget_forced_generate` `max_new`/EOS overshoot + `adaptive_depth_step` batch coupling | `cap=1` emitted 13 tokens; batching couples `[peaked, uniform]` | **FIXED** in `aurelius_think_engine.py` |
| 10 | **Codex** | `mtp_weight` EOS cross-doc leakage + `8.39M` unreachable `cp_dves` Prelude/Coda params | Cross-doc target contamination + dead params | **FIXED** in `train_4b_a1b.py` |
| 11 | **Codex** | Stage-1↔Stage-2 v2 `25.41%` 128-tok overlap + step-16k `K=3,4` degradation (`1.794→2.081`) | Wasted Stage-2 tokens; unanchored `K=3,4` fails | **FIXED** (`--loop-norm-anchor` PAR) + permute shards |
| 12 | **Hermes** | `FLA #2074` (`0.6.1` bwd divergence w/ ckpt) + `FLA #1077` (`>65535` grid) + FlashQLA `sm_121` exclusion | Silent divergence if `0.6.1` installed; no FlashQLA on GB10 | Stay on `0.5.2` / `AURELIUS_DISABLE_FLA=1` on H200 |
| 13 | **Hermes** | `rStar-Coder` `code` field dropped in Stage-2 v2 shards | Code bucket tokenized CoT only | Fix before Stage-2 v3 shard gen |
| 14 | **Antigravity** | `JOB5` (`MTP+aux_ce+self_kd` `-0.0424/-0.0545`), `JOB7` (`--adam-master all` `-0.0341/-0.0571`), `sim4` `cos=0.0515` (`NSR=18.42×`) | Frozen BF16 RMSNorms + stale DiLoCo regression | **FIXED** (`--adam-master all`, `norm_equalized_sqrt`, `--min-cosine`) |

---

## 3. Resolved Disagreements & Calibrated Reality Checks

1. **Power-Law Realism:** Constant-LR Stage-1 fit gives `1.70–1.74` at `10B` tokens (Claude), while curated Stage-2 + WSD anneal + multiplier projects `1.49–1.58` (Antigravity). Token scaling (`2B → 10B`) dominates all single architectural tweaks.
2. **MTP vs True `XTE-MTP` `DraftCore`:** Current `mtp_proj + mtp_norm` is a training-loss auxiliary (`JOB5` `-0.0424/-0.0545`), NOT a vLLM/SGLang `nextn` block. Inference speedup (`2.52–2.62×`) requires `xte_mtp_draft.py`'s separate `19.93M` `DraftCore` + INT4 experts.
3. **Adaptive `K=2→4` Prerequisite:** Unanchored `K=3,4` degrades step-16k (`1.794 → 1.879 → 2.081`). `PAR` norm-anchoring (`--loop-norm-anchor`, `arXiv:2610.27628`) is required before `K=2→4` test-time scaling.
4. **Data & Eval Hygiene:** `Nemotron-CC-Math-v1` carries `phi-4` flow-down terms (use `MegaMath`, `SYNTH`, `Dolmino`, `FineMath-4plus`, `dclm-baseline-1.0`); verifier precision > harvest volume (`arXiv:2607.09709`); never majority-vote below `p=0.55` at `N=8`.
