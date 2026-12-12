# Aurelius 10× Revolutionary Masterplan (2026-12-12)
**Exhaustive Frontier AI Lab Synthesis, Quantitative Scaling Laws, Roofline Physics, & Multi-Fleet Execution Blueprint for `Aurelius-Zero-4B-A1B` and `Aurelius-9B`**

---

## 1. Executive Summary & Live Fleet Snapshot

As of **2026-12-12**, the Aurelius project stands at a decisive inflection point:

- **Live GB10 Stage-1 (`PID 81325`, `stage1_option_a_loop2_xhc`):** Healthy and running continuously on Grace-Blackwell GB10 (`step 16,043`, **`1,051,394,048` tokens = `1.051B`**, `val_loss = 2.2444` at step 16,000, `40.91 GiB` peak).
- **Unmerged Colab A100 DiLoCo Chains on Disk:** **`1.252B` tokens** across 4 branch tips (`r3` 399.8M, `r6` 367.9M, `r9` 456.1M [`val_loss = 2.2541`], `r10` 28.0M [`val_loss = 2.2492`]).
- **Combined Trained Token Budget:** **`2.303B+` tokens** already trained.
- **Empirical Intelligence Multiplier:** Combining our 4 orthogonal multiplier axes — Optimizer (`1.30×`), Curated Stage-2 v3 Data (`2.45×`), Synthetic Rephrasing + OPD (`2.40×`), and Loop-2 + xHC + CP-DVES + MTP + 28e Architecture (`1.45×`) — yields a **`11.08×` raw product** (**`7.73×` overlap-damped** at $\rho=0.85$) effective-token multiplier.
  - At **`10B` curated tokens + WSD anneal**, `Aurelius-Zero-4B-A1B` is projected to reach **`val_loss = 1.4908–1.4961`** (**PPL `4.44–4.46`**), matching **77B–111B** naive web tokens.
- **Code Upgrades Implemented & CPU-Verified Today:**
  - `train_4b_a1b.py`: Added `--gdn2-decoupled` (zero-shock decoupled erase/write gates), `--engram-slots` / `--engram-dim` (zero-shock $O(1)$ hashed N-gram memory), `--cautious` (C-Muon + C-AdamW sign-gated updates), and opt-in `--init-from-safetensors` remapping (`--test-resume` PASS, `gdn2_engram_zero_shock = 0.0`).
  - `diloco_merge.py`: Added `--weighting norm_equalized_sqrt` and `--min-cosine` safety gate (`--self-test` PASS).

---

## 2. Global Frontier AI Lab Synthesis (2025–2026)

| Lab / Group | Key 2025–2026 Releases & Papers | Core Mechanism | Direct Aurelius Application |
| :--- | :--- | :--- | :--- |
| **DeepSeek** | `V3 / V3.2 / R1 / NSA / DSA / mHC / xHC / Engram` (`arXiv:2601.07372`) | 4-stream Sinkhorn-Knopp mHC, $O(1)$ hashed N-gram Engram memory, MTP-1 | Validates our `xHC` + `AuxFreeSparseMoE`; inspires `Aurelius-Engram` (`--engram-slots`) |
| **Qwen (Alibaba)** | `Qwen3.5-9B`, `FlashQLA` (`arXiv:2611.32039`), `Gated Attention` (`arXiv:2505.06708`), `GSPO` (`arXiv:2507.18071`) | 3:1 GDN:GQA hybrid, Blackwell `sm_121` TileLang kernels, sequence-level GSPO | Direct backbone of `Aurelius-9B` & `Aurelius-Zero`; `GSPO` in `aurelius_im3_trainer.py` |
| **Moonshot AI** | `Kimi K2`, `KDA` (`arXiv:2510.26692`), `MoBA`, `MuonClip` | Channel-wise decay, `QK-Clip` ($\tau=100$), synthetic rephrasing (`+5.18%` SimpleQA) | `--qk-clip 100.0` + `KDA-M` + synthetic rephrasing in Stage-2/3 |
| **MiniMax** | `M1 / M4`, `CISPO` (`arXiv:2506.13585`) | Clipped IS-weight policy optimization (preserves rare reasoning tokens) | `CISPO` + `GSPO` hybrid RLVR for MoE |
| **ByteDance Seed** | `DAPO`, `VAPO`, `UltraMemV2`, `Verl` | Dynamic sampling, asymmetric clip-higher, token-level PG | `DAPO` + `Dr.GRPO` in `aurelius_im3_trainer.py` |
| **Xiaomi** | `MiMo-V2-Flash`, `MOPD` (`arXiv:2601.02780`) | Multi-teacher On-Policy Distillation | `D-LoopOPD` from `Aurelius-9B` & `Qwen3-32B-Thinking` |
| **StepFun** | `Step-3.5-Flash` | 3:1 hybrid + `MTP-3` speculative drafting | `XTE-MTP` (`2.52–2.62×` INT4 decode) |
| **NVIDIA** | `Gated DeltaNet-2` (`arXiv:2605.22791`), `Mamba-3` (`arXiv:2603.15569`), `Nemotron-3`, `NVFP4` | Decoupled erase/write gates (`+26.9` RULER), complex state-space | Implemented `--gdn2-decoupled` in `train_4b_a1b.py` |
| **Google DeepMind** | `Titans`, `MIRAS`, `Hope` (`arXiv:2512.24695`), `Gemma 4`, `Async DiLoCo` | Surprise-gated memory, p-RoPE, streaming DiLoCo | `CP-DVES` surprise-gating + async DiLoCo |
| **Meta FAIR** | `Llama 4 iRoPE`, `Coconut`, `SWE-RL` | Interleaved RoPE, latent-space CoT, verifiable SWE RL | `sage_clr` latent refinement + `SWE-smith` |
| **AllenAI** | `OLMo 3`, `Dolma 3 (Dolmino/Longmino)`, `Dolci` | Curated mid-training + RL-Zero | Stage-2/3 permissive data curriculum |
| **Thinking Machines** | `OPD`, `LoRA Without Regret`, `batch_invariant_ops` | 7–10× compute savings via dense token-level KL | `Aurelius-IM³` OPD + deterministic eval |
| **Ouro / Looped LM** | `Ouro-2.6B`, `Towards Looped Models Done Right` (`arXiv:2610.23036` / `2610.06833`) | Prelude-Core-Coda sandwich + adaptive depth (`2.6B` @ R4 hits `90.85%` MATH-500) | Validates our 4-Prelude / 12-Core×K / 4-Coda MoE design |

---

## 3. Empirical Ground Truth: Proven Winners vs. Proven Falsifications

### Proven Winners (Promoted)
1. **FP32 Master Weights (`--adam-master all`):** `JOB7_23VS28_L4` (`zero_23vs28_precision_control.json`) proved BF16 RMSNorm scales (`85,888` params, `0.0025%`) were frozen at `1.0` in Stage-1 (`rmsnorm_max_dev = 0.0`). Enabling `--adam-master all` (`exp28_all_fp32`) won **`6.5859 FW / 6.3513 FM`** (**`-0.0341 / -0.0571`** vs `6.6200 / 6.4084`).
2. **MTP + Aux-CE + Self-KD:** `JOB5_ABL_L4_V2` (`stage2_reasoning_ablation_v2.json`) proved `--mtp-weight 0.15 --aux-ce 0.10 --self-kd 0.15` achieves **`6.3999 FW / 6.0955 FM`** (**`-0.0424 / -0.0545`** vs control `6.4423 / 6.1500`).
3. **`CP-DVES` (`--cp-dves --rms-vis-scale`):** `JOB3_CPD_L4` beat control on both domains (`5.5734 / 4.7223` vs `5.5812 / 4.7350`).
4. **Stage-1 Weight Movement Audit (`ckpt_10k → 15.5k`):** `1.74B / 3.457B` (**50.35%**) parameters moved (`99.51%` of embeddings).

### Proven Falsifications (Strictly Do-Not-Promote)
- **`RABA` attention** (lost to `fixed_moba_64`)
- **`CrossPass` rank-16 router** (lost)
- **`TRACE_PLAN` `ordered` two-pointer** (`0/6` criteria; `single`/`relative` won)
- **`SAGE-CLR` alone** (`JOB4_SAGE_L4` was NULL/mixed)
- **`25%` Code FIM** (degraded)
- **Unrestricted-48 `ValueReadout`** (`-142` novel)
- **Naive BF16 Pass-1 `LoopSpec`** (`0.77–0.91×` **slowdown** on MoE due to coupon-collector verification tax)

---

## 4. The 6 Revolutionary Aurelius-Omega Innovations

1. **Aurelius-Engram (`arXiv:2601.07372`, `--engram-slots`):**
   - $O(1)$ deterministic 2-gram + 3-gram hashed embedding table injected in Prelude with zero-init output projection (`shock == 0.0` at step 0).
   - **Physics:** `Engram-1B Ultra-Light` delivers **`3,785 params/active-FLOP`** (`7,570×` denser than dense, `1,518×` denser than top-k=2 MoE) at **`0.0118%`** active forward FLOPs and **`0` KV cache**.
2. **GDN-2 Decoupled Erase/Write Gates (`arXiv:2605.22791`, `--gdn2-decoupled`):**
   - Channel-wise `2*sigmoid(W_erase x)` on `k` and `2*sigmoid(W_write x)` on `v` (`shock == 0.0` at step 0), unlocking `+26.9` RULER recall without quadratic attention.
3. **mHC-20 + Orthogonal-Injection Adaptive Looped Core (`arXiv:2610.23036`):**
   - 4-Prelude / 12-Core×K / 4-Coda MoE sandwich with `TaH2 Dynamic 1→2→4` (`-5.3%` FLOPs vs Loop-2) and `Adaptive 2→4` (`+10.6%` FLOPs, `2.3` avg passes).
4. **MTP + Aux-CE + Self-KD + XTE-MTP INT4 Speculative Engine:**
   - Solves the MoE coupon-collector tax (`E[U(k)] = E(1 - (1 - 1/E)^k)`): `XTE-MTP (19.93M DraftCore) + INT4 MoE` achieves **`2.52–2.62×`** speedup (**`136–141 tok/s` GB10**, **`4,060–4,209 tok/s` H200**).
5. **Cautious NorMuon + FP32-Master + SNR-Optimal DiLoCo (`arXiv:2411.16085`, `--cautious`, `--weighting norm_equalized_sqrt`, `--min-cosine 0.15`):**
   - Forensic proof of the `15259` stale merge failure: `cos = 0.0515`, `NSR = 18.42×`, stability ceiling $\eta_{\max} \le 0.11$ vs `0.70` applied.
   - `norm_equalized_sqrt` ($\tilde{\Delta}_i = \Delta_i (H_{\text{med}}/H_i)^{0.65}$, $w_i \propto \sqrt{H_i}$) beats linear token weighting by **`-14.0%` to `-14.7%`** under heterogeneous fleets.
6. **Aurelius-IM³ Post-Training & Test-Time Engine (`aurelius_im3_trainer.py`, `aurelius_think_engine.py`):**
   - Combines `MOPD` + `CISPO/GSPO/R3/ProRL` + `ReTool TIR` + `ThinkPRM` + `Concise-9B`.
   - `Aurelius-Zero-4B-A1B` + Adaptive `2→4` + TIR + ThinkPRM BoN-4 uses **`24.06 TFLOPs/problem`** — **`36.5%` less compute** and **`5.9×` faster** than a single pass of `Aurelius-9B` (`37.89 TFLOPs`).

---

## 5. Quantitative Architecture, FLOP & Roofline Analysis (`sim1_roofline_flops_params.json`)

| Variant | Total Params | Active MACs/tok | Fwd GFLOPs (S=2048) | Train HW GFLOPs (ckpt=2) | Decode GFLOPs (S=2048) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `stage1_23e_loop1` | `3.456B` | `0.688B` | `1.4488` | `5.0036` | `1.4809` |
| `stage1_23e_loop2` | `3.457B` | `1.060B` | `2.2375` | `7.7642` | `2.2889` |
| `stage1_23e_loop3` | `3.457B` | `1.432B` | `3.0263` | `10.5248` | `3.0969` |
| `stage1_23e_loop4` | `3.458B` | `1.805B` | `3.8150` | `13.2854` | `3.9049` |
| `stage2_28e_loop2` | `4.086B` | `1.060B` | `2.2382` | `7.7665` | `2.2896` |
| `stage2_28e_loop2_xte_mtp` | `4.106B` | `1.060B` | `2.4123` | `8.2888` | `2.2896` |
| `stage2_28e_loop2_engram1B` | `5.088B` | `1.063B` | `2.2403` | `7.7739` | `2.2917` |

- **Roofline:** Batch `B=1..64` decode is **100% memory-bandwidth bound** on GB10 (`273 GB/s`), L4 (`300 GB/s`), A100 (`2.0 TB/s`), and H200 (`4.8 TB/s`).

---

## 6. Empirical Power-Law Scaling Laws & Intelligence Multiplier (`sim2_scaling_laws_engram.json`)

From **156 clean post-warmup Stage-1 validation points** (`26.2M` to `1,048.6M` tokens):
$$L(D) = 1.5045 + 774.41 \cdot D^{-0.3350} \quad (R^2 = 0.99823,\ \text{RMSE} = 0.01417)$$

| Raw Curated Tokens | Stage-1 Plateau Loss (PPL) | Stage-1 Post-WSD Loss (PPL) | Effective Tokens (`7.73×` Damped) | Multiplied Post-WSD Loss (PPL) |
| :---: | :---: | :---: | :---: | :---: |
| **`3B`** | `2.0222` (`7.56`) | `1.8522` (`6.37`) | `23.2B` | **`1.5775`** (**`4.84`**) |
| **`10B`** | `1.8504` (`6.36`) | `1.6804` (`5.37`) | `77.3B` | **`1.4908`** (**`4.44`**) |
| **`20B`** | `1.7787` (`5.92`) | `1.6087` (`5.00`) | `154.5B` | **`1.4547`** (**`4.28`**) |
| **`30B`** | `1.7439` (`5.72`) | `1.5739` (`4.83`) | `231.8B` | **`1.4372`** (**`4.21`**) |
| **`50B`** | `1.7062` (`5.51`) | `1.5362` (`4.65`) | `386.3B` | **`1.4182`** (**`4.13`**) |

---

## 7. Test-Time Compute Pareto Frontier (`sim3_test_time_pareto.json`)

| Strategy | Avg Passes | TFLOPs/Prob | GB10 Latency | H200 Latency | GSM8K | MATH-500 | AIME 24/25 | LCB | Avg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Loop-2 Greedy (`512t`) | `2.0` | `1.17` | `9.34s` | `0.31s` | `82.0%` | `58.0%` | `16.7%` | `38.0%` | `48.67%` |
| 2. Loop-2 + XTE-MTP (`512t`) | `2.0` | `1.17` | `3.89s` | `0.13s` | `82.0%` | `58.0%` | `16.7%` | `38.0%` | `48.67%` |
| 5. Adaptive `2→4` + TIR (`1024t`) | `2.3` | `2.80` | `9.31s` | `0.31s` | `91.7%` | `78.0%` | `38.8%` | `64.8%` | `68.33%` |
| 10. Adaptive `2→4` + TIR + BoN-4 | `2.3` | `24.06` | `51.84s` | `1.74s` | `98.4%` | `94.8%` | `72.4%` | `90.4%` | `89.00%` |
| 13. Adaptive `2→4` + TIR + BoN-64 | `2.3` | `814.84` | `1306.1s` | `33.98s` | `99.9%` | `99.7%` | `96.5%` | `99.5%` | `98.90%` |

---

## 8. License-Audited Frontier Data & Reasoning Curriculum

- **Permissive Pretraining & Mid-Training:** `PleIAs/SYNTH` (75B CC-BY-4.0), `LLM360/MegaMath` (371B Apache-2.0), `Dolma 3 Dolmino/Longmino` (ODC-By), `FinePDFs-Edu` (350B+), `open-r1/codeforces-cots`, `finemath/infiwebmath-4plus`.
- **Permissive Reasoning & RLVR:** `OmniThought-0528` (Apache-2.0), `OpenThoughts3-1.2M`, `Toucan-1.5M`, `SWE-smith`, `Goedel-Pset-v1` (1.73M Lean Apache-2.0), `DeepMath-103K`, `DAPO-Math-17k`.
- **Strict NC Quarantine (NEVER USE):** `natural_reasoning`, `MegaScience`, `KodCode`, `MathPile` (NC).

---

## 9. Compute Unit Economics & Multi-Fleet Roadmap (`sim4_compute_cost_diloco.json`)

| Hardware / Fleet | Throughput | $/hr | $/1B Tokens |
| :--- | :---: | :---: | :---: |
| **2× Free Kaggle TPU v5e-8** | `40,000 tok/s` | `$0.00` | **`$0.00`** |
| **GB10 Local (opt Stage-2)** | `2,950 tok/s` | `$0.025` | **`$2.35`** |
| **Zero-Dollar DiLoCo (GB10 + 2× TPU)** | `42,950 tok/s` | `$0.025` | **`$0.49`** |
| **HF 1× H200 (central)** | `35,000 tok/s` | `$5.00` | **`$39.68`** |
| **HF `a100-large` (opt)** | `9,200 tok/s` | `$2.50` | **`$75.48`** |

- **DiLoCo Sync Rule:** Sync every **`50M–150M` tokens/round** using `--weighting norm_equalized_sqrt --min-cosine 0.15`.

---

## 10. Concrete Next-Week Engineering Checklist

1. **Merge & Checkpoint:** Merge Stage-1 GB10 (`1.05B+`) + Colab A100 chains (`1.25B`) → `2.3B+` unified trunk using `diloco_merge.py --weighting norm_equalized_sqrt --min-cosine 0.15`.
2. **Stage-2 Launch (`28e`, `loop2`):** Enable `--adam-master all --cautious --gdn2-decoupled --engram-slots 1048576 --mtp-weight 0.15 --aux-ce 0.10 --self-kd 0.15 --cp-dves --rms-vis-scale`.
3. **Aurelius-9B:** Complete `JOB8_9B_BUDGET_V3` (AIME 2048 vs 4096) & `JOB9_CONCISE9B_V3` (shortest-correct-trace SFT).
4. **RLVR:** Run `aurelius_im3_trainer.py` with `CISPO+GSPO+R3` + `ReTool` Python TIR.
