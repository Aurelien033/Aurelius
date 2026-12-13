# Synth 03: Ruthless Red-Team, Falsification & Top-15 ROI Ranking

**Date:** 2026-12-13  
**Scope:** Brutal red-team of all claimed multipliers in `calc_01..05.json` and `scout_01..08.md`, audit of statistical power and leakage risks (incorporating Codex's paired-family discipline), explicit Kill List, and ranked **Top 15 Highest-ROI Interventions Per Dollar**.

---

## 1. Ruthless Red-Team of Every Claimed Multiplier

| Claimed Intervention / Multiplier | Source | Claimed / Projected Gain | Red-Team Verdict & Reality Check |
|---|---|---|---|
| **`--loop-norm-anchor` + `--swiglu-clamp 7.0`** | `calc_02_codex_anderson.json`, `scout_01` | Stability / NLL control | **FALSIFIED (CATASTROPHIC).** On `ckpt_018000`, `--swiglu-clamp 7.0` alone spikes NLL from `2.3745 → 3.1223` (`calc_02`); combined with `--loop-norm-anchor` in Codex's full pass, NLL jumps `2.7788 → 3.8592` (`KL=1.1027`, `558/1024` top-1 flips). **KILL.** |
| **Naive Cross-Vocab KL Distillation (`9B → Zero`)** | `calc_03_merge_ot.json`, `scout_01` | Direct logit transfer | **FALSIFIED.** Only `4 / 26,417` shared vocab strings share the same token ID (`</think>` is `7` in Zero vs `248069` in 9B). Direct token-index KL is mathematically invalid. **KILL.** |
| **1D Wasserstein ULD (`4.2 bits/tok`)** | `calc_03_merge_ot.json`, `scout_02` | Cross-vocab logit distill | **WEAK / UNPROVEN.** `4.2 bits/tok` vs `9.8 bits/tok` for verified text-trace retokenize + d-loop OPD. Sorting logits strips token identity; unverified on reasoning tasks. **DEMOTE / DO NOT RELY ON.** |
| **RHO-1 + BFD Combined `2.57×` (`1.54× × 1.67×`)** | `calc_04_data_lattice.json`, `scout_05` | `2.57×` effective tokens | **INFLATED (INDEPENDENCE ASSUMPTION).** (1) `calc_04` measured `bfd_vs_seq_intact_ratio: 1.0` on 3 shards (3,129 records) vs `1.54×` in Codex's 16-shard sim—because `68.45%` of tokens are in docs `>2,049` tokens, BFD cannot fix `>2K` truncation. (2) Multiplying `1.54×` by `1.67×` (60% RHO-1 focus) assumes independence and ignores the offline $M_{\text{ref}}$ scoring pass cost. Realistic combined gain: **~1.5×–1.8×**. |
| **GB10 MFU `13.84% → 36.5%` (`2.64×`)** | `calc_05_roofline_pareto.json`, `scout_06` | `2.64×` step-time speedup | **ANALYTICAL ROOFLINE ONLY (UNMEASURED).** `LigerFusedLinearCrossEntropyLoss` + unified `F.grouped_mm` + `torch.compile(fullgraph=True)` realistically yields **~1.8×–2.1×** (`~25–29%` MFU). Pushing to `36.5%` via `sm_121a` MXFP8/NVFP4 faces 99 KB shared-memory limits and `torchao`/CUTLASS kernel maturity risks. |
| **HTSR / RMT Spectral Audit (`α = 2.889`)** | `calc_01_rmt_htsr.json`, `scout_02` | `96.7%` healthy layers | **DIAGNOSTIC ONLY, NOT A MULTIPLIER.** Useful for spotting `block 1 o_proj` (`α = 1.72`, `mp_spike_frac = 0.1`) and `k_proj` (`α = 1.974`), but RMT itself delivers **0×** speedup unless paired with targeted weight decay / rank pruning. |
| **112-Byte Value Readout** | `scout_01`, `scout_07` | `-1.74%` PPL (`3.027 → 3.010`) | **FALSIFIED FOR GENERATION.** Fails free-running generation (`14/32` first-token, `0/32` full 32-token match) and collapses under cue shifts (`41/48 → 6/48`). **KILL for generation.** |
| **Dual-Pointer Revision Head (Ridge Probe)** | `scout_01`, `scout_07` | `190/256` table lookup | **FALSIFIED ON INVALIDATION.** Chose disallowed/invalidated rows `24/28` times (`3/28` correct) and `87/96` times (`9/96` correct) in rejection tests. **KILL.** |
| **Poincaré Ball MoE Routing** | `scout_02` | Hierarchical routing | **UNPROVEN / HIGH RISK.** `arccosh` and boundary norm collapse in FP16/BF16 with zero empirical LLM MoE win. **KILL.** |
| **E8 Lattice Quantization (`+1.5–2.1 dB`)** | `calc_04_data_lattice.json`, `scout_02`, `scout_06` | 2–3 bit weight compression | **INFERENCE-ONLY ON GB10.** SM121 has native hardware **MXFP8 / NVFP4** (`20.69 dB` SQNR at block-16), NOT native E8 hardware. Use NVFP4 for GB10 inference; defer E8-QAT. |

---

## 2. Audit of Statistical Power, Leakage & Pipeline Landmines

1. **Data Builder Leakage (`v3`):** `build_shards_stage2_v3.py` leaked **`2,819 / 3,000`** anneal documents from stable, crossed `5` validation records into training in each direction, dropped **`41 / 71`** validation docs on resume, and proposed `Nemotron-ClimbMix` (`CC BY-NC 4.0`) under a permissive-only policy.
   - **Codex Paired-Family Discipline:** All train/val/anneal splits MUST enforce a **durable family-to-split table** (clustering by canonical prompt, contest, or repo family) so zero variants leak across splits or resumes.
2. **Checkpoint Alias Rollback Trap:** `ckpt_final` (`step 15,259`) vs `ckpt_step_018000` (`step 18,000`). Launching `run_stage1_leg1f.sh` or `run_stage2_1b_leg.sh` without explicit step pinning silently replays **2,741 updates (179.6M positions)** and prunes newer checkpoints.
3. **Grader Reward Hacking (`9B` Pilot):** `hf_concise_9b_pilot.py` and `hf_eval_aurelius9b_budget.py` search the *entire* transcript for `\boxed{...}` before checking the final line, crediting **`1,000 / 1,000`** false accepts when a correct boxed draft is followed by `</think>` and a wrong unboxed integer.
4. **Cross-EOS & Residual Collapse:** Value convolutions precede recurrence resets (`0.010106` conv lag), hash memory reads raw preceding tokens across EOS (`0.002292`), and xHC lanes 2 & 3 are bitwise identical across **`7,104 / 7,104`** block outputs.
5. **BF16 RMSNorm Underflow:** All `87,168` values across `66` RMSNorm tensors were frozen at `1.0` (steps `14,000–15,500`) because BF16 rounding swallows `lr=0.0003` AdamW updates.

---

## 3. Explicit Kill List (Drop Immediately)

1. **`--loop-norm-anchor` & `--swiglu-clamp 7.0`** — Destroys NLL (`2.37 → 3.12+`).
2. **Naive Cross-Vocab KL (`9B → Zero`)** — `4 / 26,417` ID overlap; mathematically broken.
3. **112-Byte Value Readout for Generation** — `0/32` 32-token match, `6/48` cue-shift failure.
4. **External Ridge Probe for Revision Binding** — `87/96` failure on explicit invalidation.
5. **Poincaré Ball / Hyperbolic MoE Routing** — Unproven, numerically unstable.
6. **1D Wasserstein ULD as Primary Distillation** — Inferior to verified text-trace retokenization + OPD.
7. **`Nemotron-ClimbMix` in Permissive Pipeline** — `CC BY-NC 4.0` license violation.

---

## 4. Top 15 Highest-ROI Interventions Per Dollar

| Rank | Intervention | Cost | Realistic Verified Impact | Evidence / Source | Gate / Falsification Check |
|---|---|---|---|---|---|
| **1** | **Fix Live Landmines (`ckpt_018000` pin, kill `--loop-norm-anchor`/`--swiglu-clamp 7.0`, fix `9B` grader & `v3` family-split)** | `$0` | Prevents **100% wasted compute** & `1,000/1,000` false-accept RLVR | `scout_01`, `calc_02` | Verify `step=18000`, `0/1000` boxed-draft hacks, `0` cross-split family leaks |
| **2** | **Liger-Kernel Fused Chunked Cross-Entropy (`train_4b_a1b.py` L867–905)** | `$0` | **+20–30% throughput**, `-60–80%` logit memory, removes `.item()` sync | `scout_06`, `calc_05` | Benchmark step time & peak VRAM on GB10 (`1.24×–1.41×`) |
| **3** | **Unified `F.grouped_mm` for All `top_k >= 1` (`AuxFreeSparseMoE`)** | `$0` | **~1.41× speedup** (`13.8% → 19.5%` MFU), eliminates Python expert loop | `scout_06`, `calc_05` | Numerical parity check vs loop (`max_diff < 1e-3` BF16) |
| **4** | **`torch.compile(fullgraph=True, dynamic=True)` + Hoist Device Checks** | `$0` | **~1.24×–1.30×** on top of #2+#3 (`~29.5%` MFU) | `scout_06`, `calc_05` | `TORCH_LOGS=graph_breaks` must show `0` breaks in `blocks[i]` |
| **5** | **Strict Filter-then-Vote + Deterministic AST/TIR Verifiers (`aurelius_think_engine.py`)** | `$0` | Eliminates correlated hallucinations; **100% precision** on verifiable math/code | `scout_07` | Eval on `MATH-500` & `livecodebench` paired-family split |
| **6** | **Local `$0` Frontier Teacher Trace Gen (`Nemotron-30B-A3B`, `North-Mini-Code`, `Muse-Glimmer-30B`, `MiMo-9B`)** | `$0` | High-density verified CoT/code/cyber traces (`9.8 bits/tok` OPD) | `scout_04`, `calc_03` | Retain **only** traces passing deterministic verifier / unit tests |
| **7** | **`MiMo-V2.6-Distill-Qwen-9B × Aurelius-9B` (`della_linear` / `SLERP`)** | `$0` | Zero-backprop 9B capability blend (`760` shared keys, `96–99%` sign agreement) | `scout_08`, `calc_03` | Eval merged 9B vs parents on `MATH-500`, `HumanEval`, `GPQA` |
| **8** | **WSD/WSM Checkpoint Soup (`SWA` + `breadcrumbs_ties`) on `Aurelius-Zero`** | `$0` | Free OOD generalization & noise smoothing over final $K$ checkpoints | `scout_08` | Compare soup vs best single checkpoint on held-out val families |
| **9** | **BFD Packing + Document Masking + Cross-EOS Reset Fix** | `$0` | **1.54×** intact records (`3.24×` for `1K–2K`), eliminates cross-doc leakage | `scout_01`, `scout_05` | Verify `0.0` cross-EOS conv/hash leakage; track *contributing* tokens |
| **10** | **RHO-1 Offline Excess-Loss Token Masking (Top 60%)** | `$0` | **~1.5×–1.67×** effective token efficiency at `0` GPU step-time overhead | `scout_05`, `calc_04` | Ablate 150M proxy: masked vs unmasked loss on `MATH`/`Code` |
| **11** | **FLA `ChunkGDN` Triton `sm_121` Tuning (`32×64`/`64×64`, `num_stages=2`)** | `$0` | Prevents 99 KB SRAM spill/fallback on GB10 | `scout_06` | Profile kernel occupancy & zero SRAM spill warnings |
| **12** | **3-Tier Inference Cascade (`4B → 9B → Inkling-2-Mini`)** | `$0` | Keeps `>80%` tokens on 4B; escalates only on verified failure / high entropy | `scout_07` | Measure accuracy-per-FLOP vs always-9B / always-30B |
| **13** | **Staged Context Extension (`2K → 4K → 8K`, ABF/YaRN) in Cooldown** | `$0` | Saves **>70% attention FLOPs** vs native 8K/16K pretraining | `scout_05`, `calc_05` | Separate from mixture changes; eval needle/long-CoT at `8K` |
| **14** | **`$50` Spot Burst (`8×H100`, 4 hrs) for Stage 2 Acceleration** | `$50` | Compresses ~160 hrs of GB10 Stage 2 into **4 wall-clock hours** | `calc_05` | Only launch *after* #1–#4 & #9–#10 are verified locally |
| **15** | **`$200` Targeted Burst (`8×H100`, 16 hrs) for 10B Pretrain + Ext** | `$200` | Full Stage 2 + 8K extension burst, leaving GB10 free for RLVR/OPD | `calc_05` | Gate on `$50` burst MFU & loss curve extrapolation |
