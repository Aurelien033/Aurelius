# Aurelius-Zero Frontier Wave-2 Research Run Dossier (2026-12-23)

## Executive Result
Six parallel Wave-2 `cpu-scientist` mandates investigated unexplored 2026 frontier topics while all six cloud accelerators (`4` Kaggle GPUs + `2` Colab TPU v5e-1) executed in parallel. All six prototypes are implemented and smoke-tested in [frontier_concepts_v4.py](file:///home/aurelien033/aurelius_zero/frontier_concepts_v4.py). Live GB10 Stage-2 Leg 1 (`PID 3559626`) remained untouched.

---

## 1. Wave-2 Invention Matrix

| # | Invention | Key Measured Proof (CPU) | Honest Falsification / Limit |
|---:|---|---|---|
| **1** | **`TTTLoopFastWeight`** (`TTT-Muon-Norm` SwiGLU Fast-Weight Memory) | `future_leak = 0.0`, `Pass 0 -> Pass 1` carry lifts cosine recall **`+0.3626 -> +0.5870`** (`MSE 0.4648 -> 0.3648`). | `TTT-SGD lr=50.0` diverges; `TTT-Muon lr=5.0` overshoots norm (`MSE 0.5142`, `max_gn=5.54`). Safe regime: `lr=0.5..1.0, wd=0.05`. |
| **2** | **`LatentFlowLoop`** (Heun RK2 + Velocity Matching + Straightness) | `K=2 -> K=16` extrapolation has only **`+3.9%` MSE drift** (`0.02178 -> 0.02264`, norm ratio `1.01`) vs **`116x` blowup** for unconstrained loop. | Straightness-without-VM biases `K=16` worse (`0.05862` vs `0.05234`); stiff ODEs (`dt*L > 2`) overshoot without `max_vel_norm=4.0`. |
| **3** | **`HyperMoELoop`** (Cross-Layer Shared-Basis Compositional MoE) | 4B-A1B MoE params **`3.523B -> 284.0M` (`8.1%`)** at `B=32, r_adapt=16`. Ideal top-4 bytes **`1.007 -> 0.426 GB/tok` (`2.36x`)**. | Dense crossover at `B* = L*k = 80`. Sparse top-`m` routing saturates (`29.48/32` unique at `m=1`, coupon collector). Needs basis-outer-loop L2 scheduling. |
| **4** | **`ProofCarryingVerifier`** (AST + Fuzz + Metamorphic Verifier) | **`0/5 (0.0%)` exploit pass rate**, **`3/3 (100.0%)` honest pass rate** in `0.14s` on CPU. | All 5 baseline exploits caught at AST layer; add obfuscated arithmetic-table exploits to stress fuzz/metamorphic layers. |
| **5** | **`Spectral10MMemory`** (Block-QR ORF + Delta Erase GDN) | **`2.6x`** higher cosine than `ELU+1` at `N/m = 0.50` (`0.3537` vs `0.1381`), `O(1)` memory. | Un-gated fixed-rank 10M-token exact recall is **falsified by the Welch bound** (`N > m` interference); requires sparse write gating (`beta -> 0`) or external KV (`DG-Memory`). |
| **6** | **`SparsePolarMuLoCo`** (Top-1% EF + 2-bit + Polar-5 Outer Merge) | **`33.3x`** compression naive (`0.255 GB` vs `8.49 GB`), **`158.5x`** entropy-coded (`0.054 GB`). Beats `dense_nesterov` (`5.2595` vs `6.7607` val loss). | Dropping error feedback permanently discards low-magnitude coordinates (`sum c_delta != sum raw_delta`); keep EF enabled for long horizons. |

---

## 2. Combined Portfolio Summary (Wave-1 + Wave-2 = 14 Proprietary Concepts)
- **Wave-1 ([frontier_concepts_v3.py](file:///home/aurelien033/aurelius_zero/frontier_concepts_v3.py), [lora_muon.py](file:///home/aurelien033/aurelius_zero/lora_muon.py), [nvfp4_sim.py](file:///home/aurelien033/aurelius_zero/nvfp4_sim.py))**: `LP-GDN v3`, `ProcrustesStateBridge` + `VAF-Loop` + `CTM Sync`, `TS-LoRA-Muon v2` + `Skewon-SO4`, `LI-NVFP4` + `PA-QAD v2`, `EAT-POVD` Strahler-1 spine, `LCPR-EntroPIC v2` + `J-Clip-Cov`, `DG-Memory`, `Aurelius-Dial v2` + `CRISP-Loop v2` + `Executable SAE v2`.
- **Wave-2 ([frontier_concepts_v4.py](file:///home/aurelien033/aurelius_zero/frontier_concepts_v4.py))**: `TTTLoopFastWeight`, `LatentFlowLoop`, `HyperMoELoop`, `ProofCarryingVerifier`, `Spectral10MMemory`, `SparsePolarMuLoCo`.
- **Immediate post-Leg-1 GB10 integration order**:
  1. Run [phase2_canary_gate.py](file:///home/aurelien033/aurelius_zero/phase2_canary_gate.py) on Leg-2 20-step resume canary (`PHASE2_LEG2_READY.gate`).
  2. Ship confirmed overnight winners (`PE-Mixed-5-S8 + Cautious`, `Multi-Scale ChunkGDN + GQA Log-Scaling`, `Arcee SMEBU 2e-4`, keep Full `K=2` BPTT).
  3. Upgrade `diloco_merge.py` with `SparsePolarMuLoCo` to merge recovered `w1`/`w2` (`52.4M` tokens) and future A100/L4 branches.
  4. Run Stage-3 OPD + RLVR with `TS-LoRA-Muon v2`, `LCPR-EntroPIC v2`, and `ProofCarryingVerifier` on `azr_5k_episodes.jsonl`.
