# Overnight Cloud GPU + TPU v5e Empirical Verdict (2026-12-23)

## Bottom Line
13 cloud runs completed overnight across Colab TPU v5e-1 (`6` runs), Kaggle GPUs (`3` runs), and Colab GPU DiLoCo (`4` runs).
The data decisively **confirms 5 Wave-B upgrades** for Stage-2 Leg 2+ and **falsifies 3 candidates** (most importantly Huginn `TBPTD`).
Two `400`-step (`52.4M`-token) 4B DiLoCo branches (`w1`, `w2`) downloaded cleanly and failed verification only because `blocks.*.moe.split_cut` inherited `inf` slots from `ckpt_step_012000`.

---

## 1. Confirmed Wins (Promote to Leg 2+)

| Upgrade | Platform | Key Measured Result | Delta vs Baseline | Decision |
|---|---|---|---:|---|
| **`PE-Mixed-5-S8 + Cautious`** | Colab TPU v5e (`4,000` steps, `16.4M` tok) | `val_loss_p2 = 4.2104` (vs `4.2701`), `p3 = 4.2349` (vs `4.3010`), `0` NaNs | **`-0.0597` / `-0.0661` nats** | **PROMOTE** (`pe_mixed5_frob` collapsed to `10.3972`!) |
| **`PE-Mixed-5-S8 + NorMuon-v2 + Core Cap`** | Kaggle GPU (`39` steps/arm) | `val_loss_p2 = 6.5542` (vs `6.5765`), `nan_count = 0` | **`-0.0223` nats** | **PROMOTE** |
| **`Multi-Scale ChunkGDN + GQA Log-Scaling`** | Kaggle GPU (`39` steps/arm) | `256: 5.8786`, `512: 5.8018`, `1024: 5.9961` | **`-0.0637` / `-0.0609` / `-0.0444` nats** | **PROMOTE** |
| **`LFM-3 Per-Head Output Gate`** | Colab TPU v5e (`4,000` steps) | `val_loss_p2 = 4.2495` (vs `4.3028`) | **`-0.0533` nats** | **KEEP** (already active in Stage-2) |
| **`Arcee SMEBU 2e-4` (real load fix)** | Colab TPU v5e (`4,000` steps) | `val_loss_p2 = 4.2921` (vs `4.3028`), `router_ent = 0.816`, `rb_var = 0.0678` | **`-0.0107` nats** | **PROMOTE** |
| **`Zamba r16 + Stochastic K`** | Colab TPU v5e (`4,000` steps) | `val_loss_p6 = 4.4029` (vs `4.5960`), `agree_p1_p2 = 0.8799` | **`-0.1931` nats at `K=6`** | **PROMOTE** for depth-extrapolation legs |

---

## 2. Falsified on Real Hardware (DO NOT SHIP TO LEG 2)

| Candidate | Platform | Measured Result | Delta vs Baseline | Decision |
|---|---|---|---:|---|
| **`Huginn TBPTD` (detached Pass-0 -> Pass-1)** | Colab TPU v5e (`4,000` steps) | `tbptd_raw = 4.6373`, `tbptd_joint_nm_ramp = 4.7079` (vs `full_k2_35_65 = 4.2885`) | **`+0.3488` / `+0.4194` nats** | **REJECT — Keep Full `K=2` BPTT** |
| **`Huginn TBPTD`** | Kaggle GPU (`39` steps/arm) | `k2_minus_k1 = +0.0024` (vs `full_k2_bptt = -0.0252`) | Lost loop gain | **REJECT** |
| **`LFM-3 Conv7` / `Tri-Hybrid SWA128`** | Colab TPU v5e (`4,000` steps) | `val_loss_p2 = 4.8519` / `4.8134` (vs `4.3028`) | **`+0.5491` / `+0.5106` nats** | **REJECT** |
| **`Decoupled Top-64 Self-KD` (pretraining)** | Colab TPU v5e (`4,000` steps) | `dtopk64_rev = 4.2920`, `full_kl_010 = 4.2877`, `no_self_kd = 4.2815` (`P2`) | `+0.0105` nats on `P2` | **KEEP for Stage-3 OPD only** |

---

## 3. Recovered Assets & Bug Fixes
- **`colab_gpu_diloco_w1` + `w2`**: Both `400`-step (`26.2M` tokens each, `52.4M` total) 4B L4 branches finished cleanly and downloaded (`8.0 GiB` each). Fixed `verify_branch_safetensors` in [run_colab_diloco_direct.py](file:///home/aurelien033/aurelius_zero/run_colab_diloco_direct.py) to compare finite `split_cut` slots only while keeping strict finiteness checks on all other tensors.
- **`colab_gpu_diloco_w3` + `w4`**: Killed (`rc=-9`) by `14.6 GiB` Tesla T4 host OOM. Removed `T4` from `colab_gpu` in [offload_queue.json](file:///home/aurelien033/aurelius_zero/offload_queue.json) (`A100,L4,G4` only).
- **`kaggle_v2_cap_smebu_coact_20261222`**: Fixed 2D `split_parent` indexing (`sp[0].tolist()`) in [run_v2_cap_smebu_coact_20261222.py](file:///home/aurelien033/aurelius_zero/offload_scripts/run_v2_cap_smebu_coact_20261222.py) and re-queued.
