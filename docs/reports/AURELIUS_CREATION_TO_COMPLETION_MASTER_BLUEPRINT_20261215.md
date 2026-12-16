# Aurelius-Zero-4B-A1B: Point-of-Creation to Full-Completion Master Blueprint

**Date:** 2026-12-15  
**Scope:** Full-stack first-principles architecture, closed-form equations, quantitative roofline & capacity calculations, forensic checkpoint autopsy (`ckpt_step_024000`), and empirical GPU tournament verdicts (wins AND falsifications).

---

## Executive Summary

Aurelius-Zero-4B-A1B is a **4.086B-total / ~1.0B-active** looped hybrid **Gated DeltaNet + Full Attention + Aux-Free Sparse MoE + 4-Stream Sinkhorn xHC** foundation model trained on a single NVIDIA GB10 (`128 GiB` unified memory) and validated through rapid empirical GPU tournaments on free Kaggle GPUs.

Every design choice in this blueprint is grounded in:
1. **Forensic Mechanistic Autopsy** (`autopsy_ckpt_024000.json`) of live Stage-1 `ckpt_step_024000` (`1.57B` tokens).
2. **Quantitative Full-Stack Calculations** (`creation_to_completion_calcs_20261215.json`).
3. **Empirical GPU Tournament Verdicts** across `acct1` (`christienantonio`) and `acct2` (`aurelius32`), reporting every **win** and every **falsification** honestly.

---

## Level 0 — Creation, Tokenization & Data Curriculum

- **Tokenizer & Vocabulary:** `vocab_size = 32768`, `eos_id = 1`, verified clean across 217 Stage-2 shards (`0.833%` EOS in `stage2_v3_stable`, `0.329%` in `stage2_v3_anneal`).
- **Stage-1 Empirical Scaling Law (240 real val points, `RMSE = 0.0545`):**
  $$L_{\text{stable}}(D_B) = 1.740 + 0.5167 \cdot D_B^{-0.4415}$$
  - Projected at `2.0B` tokens: `2.1205` nats.
  - Projected at `10.0B` tokens: `1.9270` nats.
- **Data Selection & Schedule:** `Rho-1` excess-loss token weighting (`--rho1-keep-frac 0.65` in anneal) + `WSD` schedule (`20%` Stage-1 cooldown, `30%` Stage-2 cooldown) + `3-checkpoint Cooldown SWA`.
- **Frontier Extension (`Aurelius-HDC`):** Hybrid Dynamic Chunking (H-Net-inspired byte-to-concept boundary router) for future tokenization-free / byte-level upcycling.

---

## Level 1 — Hybrid Memory & Attention (`15 GDN + 5 Full-Attn` + `Engram`)

- **Memory Footprint:**
  - `15` GDN layers: `7.5 MB` BF16 recurrent state (`O(1)` in sequence length).
  - `5` Full-Attention layers (`16Q / 4KV`, `hd=128`): `10.0 KB / token` BF16 KV cache.
  - `EngramMemory` (`262,144` slots × `128` dim): `33,554,432` params (`64.0 MB` BF16), zero-init gate, expandable to `2M+` slots in GB10 `128 GiB` unified host-DRAM.
- **Proprietary Invention #2 — Data-Dependent Cumulative-Phase Unitary GDN (`DP-GDN`, `--gdn-data-phase`):**
  - **Problem:** Standard real-valued diagonal/rank-1 GDN cannot represent non-abelian / parity state tracking (`TC^0` limitation).
  - **Equation:** Factorized `phase_down(d -> 32)` + zero-init `phase_up(32 -> nh * (hd//2))` (`98,304` params/layer), cumulative phase $\Phi_t = \sum_{\tau \le t} \theta_\tau$ reset at `doc_ids`, applied as exact $2 \times 2$ Givens rotations on `q` and `k`.
  - **Verification:** Norm preservation `4.77e-7`, strict `0.00e+00` zero-shock, **100% compatible with FLA Triton `chunk_gdn`**.
  - **Empirical GPU Result (`kaggle_wizard_a2_20261215.json`):** Beat `gdn_baseline` on Mod-4 parity state-tracking (`1.3332` vs `1.3445`, `-0.0113` nats).
- **Proprietary Invention #4 — GDN Gate Saturation-Barrier Thermostat (`--gdn-gate-thermostat`):**
  - **Problem:** `autopsy_ckpt_024000.json` revealed binary gate saturation in `ChunkGDN`: Blocks `1–2` saturated to `alpha ≈ 0, beta ≈ 0` (dead), while 13 GDN blocks saturated to `alpha ≈ 1, beta ≈ 1`.
  - **Equation:** $\mathcal{L}_{\text{gate}} = \lambda_g \left(\mathbb{E}[\text{ReLU}(|a_{\text{raw}}| - 6)^2] + \mathbb{E}[\text{ReLU}(|b_{\text{raw}}| - 6)^2]\right)$ in both FLA and PyTorch fallback paths.
- **Proprietary Invention #5 — Zero-Shock Sibling-GQA Differential Cancellation (`ZS-SGDA`, `--attn-diff-gate`):**
  - **Equation:** For GQA group size $g = n_h / n_{kv} = 4$, compute leave-one-out sibling mean $\bar{y}_{\text{sib}} = \frac{1}{g-1}\sum_{j \neq i} y_j$ and subtract $\tanh(\alpha_{\text{diff}}) \cdot \sigma(W_{\text{diff}} x) \cdot \bar{y}_{\text{sib}}$ (`32,800` params/layer, zero-init `0.00e+00` shock).
  - **Empirical GPU Result (`kaggle_wizard_wave2_a2_20261215.json`):** Beat `control_wizard_a2` on `p2` (`1.4003` vs `1.4026`), `p3` (`1.4057` vs `1.4125`), and `p4` (`1.4313` vs `1.4381`) at `1,511.7 tok/s` (`+1.1%` throughput).

---

## Level 2 — MoE Capacity & Routing (`28 Experts`, `3.52B` Routed Params)

- **Forensic Discovery (`autopsy_ckpt_024000.json`):**
  - **90.1% of all routed MoE tokens were DEAD** (`med_tw = 0.0` on 19/20 blocks, `max|logit| = 43.0–71.6`, 12/20 blocks routing to only 1–2 experts). Softmax saturated at `1.0` on one expert while aux-free bias (`-0.958`) forced selection of experts with `1e-24` softmax probability, zeroing out **`3.17B` Stage-2 routed parameters**.
- **Proprietary Invention #1 — Softcapped Sigmoid + Additive Straight-Through Expert Routing (`SS-ASTE`, `--router-ss-aste`):**
  - **Equation:** $z' = 10 \tanh(z / 10)$, $s = \sigma(z' + b_{\text{aux}})$, and for `top_k = 1`: $w = 1.0 + (s - \text{sg}(s))$ (unit forward weight, bounded non-vanishing sigmoid gradient!).
  - **Impact:** Recovers all `3,174,417,039` (`90.1%`) dead routed parameters.
- **Combinatorial Capacity:** `28` experts `top_k=1` gives $28$ combinations; future fine-grained `64` experts `top_k=4` yields $\binom{64}{4} = 635,376$ combinations.

---

## Level 3 — Looped Depth & Residual Geometry (`4 + 12×2` + `4-Stream xHC`)

- **Forensic Discovery:** `cos(delta_p1, delta_p2) = +0.6709`, `||delta_p2|| / ||delta_p1|| = 1.746`, `h_rms` grew `54,000×` (`0.04 -> 2,185.3`), causing `K=3` (`4.405`) and `K=4` (`4.659`) overshoot.
- **Proprietary Invention #3 — Symplectic Nesterov-Restart + Orthogonal Steering Loop (`SNRL`, `--loop-snrl`):**
  - **Equation:** O'Donoghue–Candès adaptive restart $\text{ReLU}(\cos(\Delta_p, v_{p-1}))$ + orthogonal parallel-component subtraction (`3` scalar params, `0.00e+00` zero-shock).
- **Proprietary Invention #6 — Residual-Norm Thermostat (`RNT`, `--res-norm-thermostat`):**
  - **Empirical Verdict (`kaggle_wizard_wave2_a2_20261215.json`):** **LAGGED** (`p2 = 1.4363` vs `1.4026` control) — kept strictly **opt-in** (disabled in Stage-2).
- **xHC & TAPS:** `256.0 MB/layer` (`mbs=8, seq=2048`), `SSBR` cuts `core_mean_cond` `9.5×` (`2555.5 -> 268.8`), `TAPS` adaptive exit delivers `1.19×` speedup vs `K=2` and `1.571×` vs `K=3`.

---

## Level 4 — Optimization & Blackwell Numerics

- **Proven Champion (`kaggle_stage2_tier1_r3_20261215.json`):** `NorMuon + SSBR + EED-WD` (`p1=6.9735`, `p2=6.9283`, **`p3=6.9258 < p2` ZERO DRIFT**, `p4=6.9355`, `cond=849.5`, `moe_norm_cv=0.0051`, `+0.05%` time).
- **Cooldown SWA (`kaggle_gdn_horizon_r3_20261215.json`):** `arm3_swa3` won `-0.0544` nats free (`1.0778` vs `1.1322`).
- **GB10 Roofline:** `20.25 TFLOP/s` (`20.25%` MFU); Selective-RHT `NVFP4-FPROP + SR-MXFP8-BWD` gains `+0.80 dB` SQNR (`19.66 -> 20.46 dB`).

---

## Level 5 — Post-Training & Self-Play (`OPD + RLVR + AZR-Lite`)

- **Anchored Self-OPD (`kaggle_selfopd_anchored_20261215.json`):** `anchored_opd_r16` won all 3 passes (`p1: 1.3156 -> 1.1804`, `p2: 1.2040 -> 1.1413`, `p3: 1.1902 -> 1.1396`); **Rank-1 (`r=1`)** captured **`87.94%`** of the `r=16` gain!
- **Proprietary Invention #7 — `AZR-Lite` (`azr_selfplay_loop.py`):** Zero-data self-play curriculum (`deduction`, `abduction`, `induction`, `math_boxed` with `AUR-VER-02`), sandboxed Python execution, peaked learnability reward $R_{\text{propose}} = 1 - |2p - 1| = 1.0$ at $p=0.5$. Verified `AZR_SELFPLAY_SMOKE: PASS`.

---

## Level 6 — Inference & Serving

- **Single-Checkpoint Pass-1/Pass-3 Speculative Decoding:** `draft_agree_p1_p2 = 0.6367` (`eval_ckpt_022000.json`).
- **Fused Conditional-28 ValueReadout:** `112 bytes/layer` (`28 × 4` bytes).

---

## Complete GPU Tournament Leaderboard (Wins & Falsifications)

| Pilot Receipt | Winner / Finding | Falsified / Rejected |
| :--- | :--- | :--- |
| `kaggle_isolated_v2_20261215.json` | `ssbr_only` (`p2=6.9245`, `cond=288.0`), `eed_wd_only` (`p2=6.9227`) | `co_cpar_rmsnorm` (`p2=6.9428`, rejected) |
| `kaggle_stage2_tier1_r3_20261215.json` | `plus_normuon` (`p3=6.9258 < p2`, zero drift) | — |
| `kaggle_gdn_horizon_r3_20261215.json` | `arm3_swa3` (`1.0778`, `-0.0544` nats free) | `gdn_kda_neg_eigval` (`1.1322`, lagged -> removed) |
| `kaggle_selfopd_anchored_20261215.json` | `anchored_opd_r16` (`p1=1.1804`), `r=1` (`87.94%` capture) | Unanchored OPD (`p3` regressed `1.1902->1.2084`) |
| `kaggle_wizard_a2_20261215.json` | `dp_gdn` (`1.3332` vs `1.3445` Mod-4), `wizard_all_swa3` (`1.0846`) | — |
| `kaggle_wizard_wave2_a2_20261215.json` | `plus_zs_sgda` (`p2=1.4003`, `p3=1.4057`, `p4=1.4313`) | `plus_rnt_1e3` (`p2=1.4363`, lagged -> opt-in only) |
| `kaggle_wizard_a1_20261215.json` | `champ_plus_ss_aste` won all 4 passes (`p1=6.9563`, `p2=6.9229`, `p3=6.9277`, `p4=6.9422` vs `6.9808/6.9410/6.9380/6.9483`) | `dp_gdn` (`p2=6.9461`) & `snrl` (`p2=6.9438`) slightly behind on Stage-2 LM (kept opt-in) |
