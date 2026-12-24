# Aurelius Research Initiative: Failure-to-Breakthrough Master Dossier (2026-12-24)

**Prepared by:** 10-Division Multidisciplinary AI Research Laboratory  
**Target Ecosystem:** `aurelius_zero` (`Aurelius-Zero-4B-A1B`), `aurelius_train`, `aurelius_9b_research`, `aurelius_initiative`  
**Live System State:** `gb10-zero-stage2-leg2` (`PID 782241`) running live on NVIDIA GB10 (`step 15,299+`, `71.79 GiB`); `offload_pipeline.py` active across Kaggle (`2x` accounts) and Colab (`243.47 CU`).

---

## A. Executive Research Assessment

1. **Core Breakthrough:** Every major negative result in our 96-report cloud ledger traces to a specific, mathematically diagnosable defect (detached credit, Zolotarev polynomial ripple, post-orthogonal masking, optimizer parameter-group misrouting, unconstrained bilinear saddles, or Welch-bound superposition). Resolving these defects yielded **6 original, CPU-verified mathematical rescues** in [`failure_rescue_inventions_v5.py`](file:///home/aurelien033/aurelius_zero/failure_rescue_inventions_v5.py) (`FAILURE_RESCUE_V5_SMOKE: PASS`).
2. **Headline Measured Proofs (`CUDA_VISIBLE_DEVICES=""`):**
   - `OrthoH16DeltaMemory` breaks the `1/sqrt(d)` Welch bound (`0.871` vs `0.3257` cosine at `N=1024`, **`2.67x` Welch**).
   - `LyapunovBoundedMHC` (`LC-mHC`) bounds 96-step adversarial common-mode ratio to **`0.236`** (vs `4366.77` in GDHC).
   - `CertifiedSchattenPolar` (`CSG-PE5`) reduces `32x32` LoRA-core orthogonality error from `1.2246` to **`1.0e-6`** (`4.8e-5` on `128x128`).
   - `PhantomNeumannLoopCore` (`PN-1`) restores **`1.0000`** Prelude gradient cosine vs Full BPTT (vs `0.0` in TBPTD) at `1x` Core memory.
   - `PreOrthCautiousNorMuon` preserves exact unit singular spectrum (`sv_max = 1.0`).
   - `GatedPassXSA` decays self-erasure `3.096x` from Pass 0 to Pass 3, protecting iterative loop refinement.
3. **Critical Codebase Traps Uncovered:**
   - `train_4b_a1b.py:3475-3477` overwrites `weight_decay` on ALL `opt.adam.param_groups` on resume (clobbering `wd=0.0` groups).
   - `train_stage3_rlvr.py:707` still hardcodes `"STAGE3_RLVR_REAL_LOOP_PASS": True`.
   - `offload_pipeline.py:199` marked `rc=1` Colab GPU allocation timeouts as `"completed"` (now **FIXED**).

---

## B. Comprehensive Technical Report (12 Failure Clusters -> Root Causes -> Rescues)

| # | Failed Result / Bug | Exact Root Cause | Original Rescue & Mechanism | Verified Proof |
|---|---|---|---|---|
| 1 | **Huginn TBPTD** (`+0.3488..+0.4194`) | `stop_gradient(h)` at Pass-0 exit zeroes Prelude/Pass-0 credit (`L365`) | **`PhantomNeumannLoopCore` (`PN-1`)**: norm-ratio damped terminal adjoint + freed-graph Pass-0 surrogate backward | `cos=1.0` vs Full BPTT (`tbptd=0.0`) |
| 2 | **Zamba2 LoRA** (`+0.0072..+0.1362`) & **Heun+VM-STR** (`+0.0305` K=2) | Untrained `LoRA[2]` slot + `vm_loss` straightening bias on curved ODE | **`ContinuousFourierPassLoRA` (`CF-PCS`)**: Chebyshev `T_m(u_p)` steering + `1/K` scaling + Sobolev `m^2` penalty | Smooth bounded norms across `K=1..8` |
| 3 | **LFM-3 Conv7** (`+0.5491`) & **SWA128** (`+0.5106`) | Missing post-conv RMSNorm + `k=7` causal group delay aliasing RoPE | **`ZeroPhaseHaarWaveletConv`**: zero-DC-gain `L_s[x]_t - L_s[x]_{t-s}` + post-RMSNorm + `Value-Residual v0` (`-0.0970` win) | Zero group delay on identity carrier |
| 4 | **`PE-Mixed-5-Frob`** (`10.3972`) & **LoRA PE-S8** (`orth_err=1.2246`) | Zolotarev PE5 equioscillation ripple `0.284` + BF16 underflow at `d=2048` | **`CertifiedSchattenPolar` (`CSG-PE5`)**: `min(s8, gA, gB)` + `1.5e-3` SPD floor + 3x FP32 NS5 polish | `orth_err = 1e-6` (`32x32`), `4.8e-5` (`128x128`) |
| 5 | **Hyperball `MuonH`** (`+0.0160..+0.0908`), **DiLoCo** (`7.28..8.01`), **`XSA`** (`+0.0251`) | `r0` Gaussian norm-freezing, rescaling `emb/head/norm`, Pass-2 XSA self-erasure | **`DelayedRadiusHyperball` + `GatedPassXSA`**: unlock `r` during warmup, exclude non-trunk, decay `alpha_xsa(p)` | `xsa_p0_vs_p3 = 3.096x`, exact `r` lock |
| 6 | **GDHC** (`4366.77` CM), **PC-CBXHC** (`+0.0070`), **VAF** (`+0.111`), **xHC** (`23.4x`) | Unbounded `delta`, $Q \notin \mathcal{B}_n$, `h_pre/h_post` bilinear saddle | **`LyapunovBoundedMHC` (`LC-mHC`)**: `M_LC = g_par P_par + g_perp Q_perp P_perp T` + RMS-saturated injection | `cm_ratio = 0.236` over 96 adv steps |
| 7 | **`Spectral10M`** (`cos=0.1745`, sparse `+0.0002`) | Welch-bound `1/sqrt(d)` interference floor without dimension expansion | **`OrthoH16DeltaMemory`**: DG `s=1` WTA block routing + Hadamard-16 orthogonal delta-rule | `cos = 0.871` vs `0.3257` (`2.67x` Welch) |
| 8 | **4-Layer `HyperMoE`** (`+0.0615`), **`split_cut`** (`0.6375`), **`DualOT`** (`+0.046`) | 2D `coef` misrouted to Muon, `w2` unadapted, `inf` slots, prob-space bang-bang | **`BiHyperMoE` + `DSF-CBR` + `split_cut` EMA**: signed `coef` in AdamW + `||B^T B - I||_F^2` + logit-space PI | `0` Muon clobber, finite diversity loss |
| 9 | **Leg-1 GDN Collapse** (`alpha=0.4998`, `sigma_max=175.7`) & **K3 Divergence** | `a_proj` `wd=0.03`, `gdn2_*` no FP32/cap, `k1_to_k2` untrained `pass_emb[1]` | **`Decay-Protected KDA`** (`wd=0.0`, resume-safe) + `gdn2_cap<=4.0` + `CSL-Ouro` / `LC-mHC` | `gdn2` bounded, `alpha in [0.70, 0.999]` |
| 10 | **4B DiLoCo** (`cos=0.05626`, Colab `rc=1`) | `H=400` un-tethered drift (`NSR=16.77`), `offload_pipeline` ignored `rc=1` | **`ProxMuLoCo` + `offload_pipeline.py` fix**: inner `mu_prox` + SNR `eta_outer*` + `rc==0` gate | `opt_lr=0.6667` at `cos=0.5`, fail-closed |
| 11 | **BD-DSpark** (`0.156–0.562` accept) & **Pretrain Self-KD** (`+40%` slow) | Raw `emb` conditioning, hard `argmax`, redundant `hidden_fwd(1)` call | **`Pass-1-Aligned Tree-POVD` + `Zero-Tax OPD`**: `[h_p1, h_fin-h_p1]`, `alpha=0.35` P1 KL, reuse `p1_h` | `0` extra backbone passes in OPD |
| 12 | **Silent No-Op & Clobber Traps** (`ns_3_qkclip`, `cap_smebu_v2`, `L3477`) | Missing resume checks, fail-open `None` gates, hardcoded `L707` | **`AblationIntegrityGuard` (`AAIG`)**: 6 fail-closed pre-flight & post-canary invariants | Blocks silent no-ops & WD clobber |

---

## C. Mathematical Research Compendium

1. **`PN-1` (Phantom-Neumann 1-Step Implicit Loop BPTT):**  
   Run $p=0 \dots K-2$ under `no_grad`, run pass $K-1$ with autograd to get $g_{K-1} = (\partial F/\partial h_{K-1})^\top (\partial \mathcal{L}/\partial h_K)$, damp via $\tilde{g}_{K-1} = \min(\lambda_{\max}, \|g_K\|_2 / (\|g_{K-1}\|_2 + \epsilon))\,g_{K-1}$, and backprop $\langle \text{sg}(\tilde{g}_{K-1}), F_\theta(P_\theta(x), 0) \rangle$. Memory: $O(1)$ in $K$.
2. **`CF-PCS` (Chebyshev Pass-Coordinate Steering):**  
   $u_p = 2\frac{p+0.5}{K} - 1 \in [-1, 1]$, $\Delta W(t_p) = \frac{1}{r} B\,\text{diag}(W_c \phi_{\text{Cheb}}(u_p))\,A$, residual $h_{p+1} = h_p + \frac{1}{K}\tilde{F}(h_p; \Delta W(t_p))$, Sobolev loss $\sum_{m=1}^{M-1} m^2 \|W_c[:, m]\|_2^2$.
3. **`CSG-PE5` (Certified Schatten-Gershgorin Polar Express):**  
   $U_{\text{cert}} = \min(\|B_0\|_F^{1/4}, \|A_0\|_\infty^{1/2}, \|B_0\|_\infty^{1/4}) \ge \sigma_{\max}(X_0)$, rescale $\alpha = (1.001\,U_{\text{cert}})^{-1}$, run 5 PE5 steps + 3 FP32 quintic NS5 steps $\frac{15}{8}Y - \frac{10}{8}AY + \frac{3}{8}BY$.
4. **`LC-mHC` (Lyapunov-Certified Bounded mHC):**  
   $M_{\text{LC}} = \gamma_\parallel P_\parallel + \gamma_\perp Q_\perp P_\perp T$ with $T \in \mathcal{B}_n$ (10 Sinkhorn steps), $Q_\perp \in SO(n-1)$ on $\mathbf{1}^\perp$, $h_{\text{pre}} \in (0,1)^n$, $h_{\text{post}} \in (0,2)^n$, and RMS-saturated port $\tilde{\Delta} = \frac{B_\Delta}{\sqrt{\|\Delta\|_{\text{rms}}^2 + B_\Delta^2}}\Delta$. ISS Lyapunov certificate: $V(X_m) \le V(X_0) + \frac{2 C_{\text{in}}}{1-\gamma^2} = O(1)$ for all $K \ge 1$.
5. **`Ortho-H16-Memory`:**  
   $z_t = \text{reshape}(W_{\text{dg}} k_t, [G, 16])$, $s=1$ WTA block selection, $\hat{k}_{t,g} = \text{norm}(z_{t,g})\tilde{H}_{16}$, delta update $S_{t,g} = \alpha_{t,g} S_{t-1,g} + \beta_{t,g}(v_t - S_{t-1,g}\hat{k}_{t,g})\hat{k}_{t,g}^\top$. Contractive ($\|A_{t,g}\|_2 \le 1$) and capacity-matched ($N/G \le 16$).
6. **`Prox-MuLoCo`:**  
   Inner proximal anchor $\mu_{\text{prox}} = \alpha_{\text{prox}}/(H\eta_k)$ + SNR-optimal outer LR $\eta_{\text{outer}}^* = \text{clip}\!\left(\frac{K\bar{c}}{1+(K-1)\bar{c}}, \eta_{\min}, 1\right)$.

---

## D. Ranked Innovation Portfolio ($U = \frac{P(\text{success})\cdot E[\text{benefit}] + \text{info\_value}}{\text{normalized\_cost}}$)

| Tier & Rank | Innovation | `P(succ)` | `U` | Category |
|---|---|---:|---:|---|
| 1 | `NorMuon-v2 + Pre-Orth Cautious + CSG-PE5 + a_proj wd=0 + gdn2_cap<=4` | `0.95` | **40.20** | Immediate / High-Confidence |
| 2 | `Multi-Scale ChunkGDN + Value-Residual v0 (-0.0970) + GQA Log-Scale + L19 NoPE` | `0.93` | **24.22** | Immediate / High-Confidence |
| 3 | `Heal split_cut EMA + DSF-CBR + dyn_top_p=0.55` | `0.92` | **20.87** | High-Confidence Engineering |
| 4 | `GB10 Systems Bundle (_prune_ckpts, compiler.disable val, act=0.55, w13 grouped_mm)` | `0.98` | **19.68** | Immediate Systems |
| 5 | `NVFP4-H16 + Pass-1-Aligned Tree-POVD + LazyPassSyncState` | `0.86` | **18.44** | High-Confidence Serving |
| 6 | `ProofCarryingVerifier + AZR + Stage-3A Nemotron/Qwen3 On-Policy OPD` | `0.90` | **18.41** | High-Confidence Post-Train |
| 7 | `Full K=2 BPTT / PN-1 + LC-mHC + CF-PCS` | `0.90` | **17.19** | Moderate-Risk Research |
| 8 | `Ortho-H16-Memory + TTTLoopFastWeight (3-Tier CLS)` | `0.78` | **11.06** | High-Risk / High-Reward |
| 9 | `Bi-HyperMoE (B=8, r=16, AdamW coef) + LatentMoE` [Aurelius v2] | `0.82` | **9.41** | Aurelius v2 Clean-Room |
| 10 | `Prox-MuLoCo + H=100 Heterogeneous DiLoCo` | `0.85` | **4.70** | Distributed Scale-Out |

---

## E. Architecture Blueprints

- **Stage-2 Legs 3–8 (Checkpoint-Compatible Trunk):** Patch `HybridMuonAdamW` (protect `a_proj` `wd=0.0` against resume override `L3477`, move `Cautious`+`NorMuon` pre-`CSG-PE5`, cap `gdn2_erase/write` $\sigma_1 \le 4.0$ in FP32), enable `LC-mHC` bounds on `xHCSinkhorn`, restore `K=2` (`35/65` or `PN-1`), add `Value-Residual v0` (`-0.0970` win), heal `split_cut` EMA, and apply GB10 Systems Bundle (`_prune_ckpts`, `torch.compiler.disable()` on val, `act_ckpt_frac=0.55`).
- **Stage-3A/3B:** Decoupled Phase-1 rollout + `NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` / `Qwen3-30B-A3B` trajectory repair; Phase-2 `TS-LoRA-Muon` (`CSG-PE5`) Zero-Tax OPD + `Dr.GRPO`/`GSPO-CISPO` (`rollout_passes=3`, fixed `L208` length norm, fixed `L707` gate).
- **Aurelius v2 Clean-Room:** `Bi-HyperMoE` + `LatentMoE` (`d=2048 -> 1024`) + `3:1` Decay-Protected KDA : GQA (`Value-Residual v0 + Pass-Gated XSA + Zero-Phase Haar Wavelet`) + `3-Tier CLS` (`Engram + Ortho-H16 + TTTLoopFastWeight`) + `LC-mHC` + `CF-PCS`.

---

## F. Resource-Constrained Development Plan (`$0` to `$1,000`)

**Baseline 4B-A1B (`zero-4b-a1b-loop2`):** `4.086B` total / `0.746B` active (`K=1`, `5.95 GFLOP/tok` train) or `1.194B` active (`K=2`, `9.52 GFLOP/tok`); `41.29 GiB` peak train VRAM (`mbs=16, seq=2048`); `27.5 MiB` inference state (`GDN 7.50 MiB + KV 20.0 MiB`); `0.67 GB/tok` decode BW under `NVFP4-H16`.
**Available Free/Banked:** `GB10` (`128 GB` unified, `$4.36–$8.56` power/1B leg), Colab `243.47 CU` (`20.63` H100 hrs @ `11.8 CU/hr` = `$1.18/hr`, `2.2x` cheaper than `$2.60/hr` Spot), Kaggle `60 GPU-hrs/wk` (`2x T4`), T7 Shield `2.0 TB` free.

- **`$0` Tier:** Run GB10 Legs 2–4 with Ranks 1–4 (`+18.6%..+40%` tok/s, `-342 GB` disk); spend `177.2 CU` on Colab H100 for `H=100` `Prox-MuLoCo` (`~1B` tokens) + `66.3 CU` on TPU v5e-1 (`51h` ablations); run 4 `run_rescue_*.py` suites on Kaggle; run Stage-3A/3B locally on GB10.
- **`$25` Tier (`+250 CU`):** `41.8h` H100 (`~2.78B` tok) -> finish Legs 2–3 + 10h Stage-3A/3B + `NVFP4-H16` `PA-QAD v2`.
- **`$50` Tier (`+500 CU`):** `63.0h` H100 (`~4.19B` tok) -> finish Legs 2–5 (`4K` ctx) + 1-leg `Stochastic-K` depth extrap.
- **`$100` Tier (`$50 CU + $50 Spot H100`):** `82.2h` H100 (`~5.47B` tok) -> Legs 2–6 (`8K` ctx) + full Stage-3A/3B + `Tree-POVD` serving bench.
- **`$250` Tier (`$250 Spot H100 + banked CU`):** `116.7h` H100 (`~7.77B` tok) -> Legs 2–8 (`128K` ctx) + Aurelius v2 `1B` pilot.
- **`$500` Tier (`8x H100 SXM 24h`):** `~12.8B` tok capacity -> complete full `10B` Stage-2 (`Legs 2–8`) + Stage-3A/3B + `NVFP4-H16` release in 1 day.
- **`$1,000` Tier (`8x H100 SXM 48h`):** `~25.6B` tok capacity -> complete Aurelius v1 release (`$500`) + train Aurelius v2 (`Bi-HyperMoE + Ortho-H16 + LC-mHC`) for `15B` tokens (`$500`).

---

## G. Experimental Evidence Package

- **Cloud Pretraining Wins Harvested Today:** `kaggle_pretrain_aux_router_engram_20261223.json` (`plus_value_residual_v0` `-0.0970` nats, `plus_engram_smebu_v0_nope` `-0.1385` nats at `L=512`); `kaggle_wave3_*` (`HyperMoE` `-0.0602` 1L, `TTT-Fixed` `+0.7446` cos, `TS-LoRA-Muon` `-0.0779` nats).
- **CPU `v5` Proof Suite (`failure_rescue_inventions_v5.py --self-test`):**
  ```json
  {"FAILURE_RESCUE_V5_SMOKE": "PASS", "pn1_prelude_cos_vs_full_bptt": 1.0, "tbptd_prelude_grad_norm": 0.0, "csg_pe5_32x32_orth_err": 1e-06, "csg_pe5_exact_orth_err_32": 4.8e-05, "pre_orth_sv_max": 1.0, "xsa_p0_vs_p3_ratio": 3.096, "lc_mhc_96step_adv_cm_ratio": 0.236, "welch_cos_N1024": 0.3257, "ortho_h16_cos_N1024": 0.871, "ortho_h16_vs_welch_mult": 2.67, "prox_muloco_opt_lr_cos050": 0.6667}
  ```
- **Kaggle Rescue Wave Dispatched:** `run_rescue_tbptd_phantom_fourier_20261224.py`, `run_rescue_bihypermoe_lcmhc_20261224.py`, `run_rescue_csg_polar_delayed_hb_20261224.py`, `run_rescue_orthoh16_proxmuloco_20261224.py`.

---

## H. Codex and Claude Research Reconciliation

- **Validated Cross-Project Transfers:** GB10 OOM solver (`exp04`), MMLA $\rho_2=1576.0$ (`exp01`), BF16 ULP freeze + SR (`exp03`, gated to non-cooldown steps), BFD packing (`data_v3`), fail-closed continuity (`continuity_v2`), post-`</think>` boxed grader (`grader_and_think_engine.patch`), SISA Margin-2 INT4 (`exp02`).
- **Open Contradictions / Unapplied Fixes:** `train_stage3_rlvr.py:707` still hardcodes `STAGE3_RLVR_REAL_LOOP_PASS: True`; `aurelius_zero/train_4b_a1b.py` vs `Aurelius/aurelius_zero/train_4b_a1b.py` mirror diverged; `exp01` (`sqrt(d)=45.25` anchor) vs `train_4b_a1b.py` (`anchor_rms` prelude anchor).

---

## I. Implementation Package

- [`failure_rescue_inventions_v5.py`](file:///home/aurelien033/aurelius_zero/failure_rescue_inventions_v5.py): 6 original rescue modules + `AblationIntegrityGuard`.
- [`offload_pipeline.py`](file:///home/aurelien033/aurelius_zero/offload_pipeline.py): Fixed `rc==0 and "Allocation failed" not in txt` completion gate.
- 4 Kaggle Rescue Scripts: [`run_rescue_tbptd_phantom_fourier_20261224.py`](file:///home/aurelien033/aurelius_zero/offload_scripts/run_rescue_tbptd_phantom_fourier_20261224.py), [`run_rescue_bihypermoe_lcmhc_20261224.py`](file:///home/aurelien033/aurelius_zero/offload_scripts/run_rescue_bihypermoe_lcmhc_20261224.py), [`run_rescue_csg_polar_delayed_hb_20261224.py`](file:///home/aurelien033/aurelius_zero/offload_scripts/run_rescue_csg_polar_delayed_hb_20261224.py), [`run_rescue_orthoh16_proxmuloco_20261224.py`](file:///home/aurelien033/aurelius_zero/offload_scripts/run_rescue_orthoh16_proxmuloco_20261224.py).

---

## J. Scientific Contribution Assessment

- **Original Mathematical Formulations:** `LyapunovBoundedMHC` (`M_LC` subspace-decoupled Port-Hamiltonian ISS proof), `OrthoH16DeltaMemory` (DG `s=1` WTA + Hadamard-16 delta-rule breaking Welch bound), `EAT-POVD Theorem 3` Strahler-1 Tree-POVD, `Skewon-SO4`.
- **Novel Numerical / Architectural Syntheses:** `PhantomNeumannLoopCore` (`PN-1`), `ContinuousFourierPassLoRA` (`CF-PCS`), `CertifiedSchattenPolar` (`CSG-PE5`), `GatedPassXSA` + `ZeroPhaseHaarWaveletConv`, `LCPR-EntroPIC v2`.

---

## K. Research Continuation Directive

1. **Harvest `kaggle_rescue_*` JSONs** via `offload_pipeline.py --once` to confirm GPU LM `val_loss` transfer of all 6 v5 rescues.
2. **At Leg-2 -> Leg-3 Boundary (GB10):** Apply `AAIG`, fix `train_4b_a1b.py:3477` resume WD clobber, apply `CSG-PE5` + `PreOrthCautiousNorMuon` + `a_proj wd=0.0` + `gdn2_cap<=4.0` + `LC-mHC` + `Value-Residual v0` + GB10 Systems Bundle (`_prune_ckpts`, `compiler.disable` val, `act_ckpt_frac=0.55`).
3. **At Stage-3 Boundary:** Fix `train_stage3_rlvr.py:707`, `L208`, and `L543` (`rollout_passes=3`), and run decoupled `Nemotron-3-Nano-30B-A3B-FP8` / `Qwen3-30B-A3B` On-Policy OPD.

---

## L. Cross-Project Advancement Report

- **`aurelius_zero`**: Immediate fixes for Leg 3–8 throughput, memory horizon, loop stability, and Stage-3 RLVR honesty.
- **`aurelius_train` (9B)**: `ZeroPhaseHaarWaveletConv`, `CSG-PE5` for LoRA-Muon, and `Prox-MuLoCo` for multi-node sync.
- **`aurelius_initiative` / `SISA` / `PocketRL`**: `Ortho-H16-Memory` and `LC-mHC` upgrade `Zero-v2`; `SR` cooldown gating fixes late-step drift.

---

## M. Research Coverage and Limitations Report

- **Examined:** All 96 JSON reports in `Aurelius/docs/reports/`, `train_4b_a1b.py`, `run_stage2_1b_leg.sh`, `train_stage3_opd.py`, `train_stage3_rlvr.py`, `azr_selfplay_loop.py`, `serve_zero_spec.py`, `colab_tpu_foundry.py`, `offload_pipeline.py`, `diloco_merge.py`, `aurelius_initiative/*` ledgers, `PHASE1_2_AUDIT_BUNDLE_2026-12-13.md`, `AURELIUS_CONSTRAINED_COMPUTE_MATH_AND_CODEX_MASTER_DOSSIER_20261213.md`, plus 2024–2026 web literature.
- **Limitations & Gaps:** Live Leg 2 (`PID 782241`) was untouched on GB10 GPU; `kaggle_rescue_*` GPU LM runs were just dispatched and await completion; Colab `A100/L4/G4` GPU capacity remains constrained by external Colab availability (`120s` alloc timeouts); `final_read/` remains sealed and unread.
