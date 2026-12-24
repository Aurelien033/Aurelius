# Marin-Mochi-535B-A23B Teardown, Cloud Verification, and Packed Fleet Report (2026-12-24)

## 1. Live Verification Summary
1. **GB10 Stage-2 Leg-2 (`PID 782241`)**: Running cleanly at `step 16,745` (`1,097,400,320` tokens seen, `loss=1.8600–2.7320`, `2,278–2,530 tok/s`, `71.788 GiB` peak).
2. **Colab Paid GPU Chain (`colab_gpu_chain_leg2_r1`)**: Completed `100` steps on `L4` (`rc=0`, `final_loss=2.324`, `max_param_delta=1.349609`, `merge_ready=True`). `colab_gpu_chain_leg2_r2` (`acct1`) and `colab_gpu_chain_leg2_r3` (`acct2`) are actively allocating/running.
3. **4 Kaggle Rescue Experiments (Harvested)**:
   - `rescue_bihypermoe_lcmhc`: `val_loss_p1=4.3526`, `p2=4.2134` vs `indep_moe_base` `4.4388`/`4.4365` (`-0.2231 nats` at Pass 2).
   - `rescue_pre_orth_csg_pe5` & `rescue_delayed_hb_pass_xsa`: reduced `mean_orth_err` from `19.85` to `13.91`.
   - `OrthoH16` (`ortho_h16_mem`): `3.40x` cosine retention at `N=4096` (`0.5811` vs `0.1710` Welch); DiLoCo `H=400` (`mu_prox=0.0`) reached `val_loss_merged=3.9707` vs `4.7667` base.
   - `rescue_phantom_neumann_k2`: `val_loss_p1=4.5639` vs `failed_tbptd_raw` `5.0922` (`-0.5283 nats` recovery).
4. **6 Kaggle FP16-AMP Chained Pretraining Runs (Harvested)**:
   - Zero OOMs across all 6 runs (`1.01–2.56 GiB` peak on `14.56 GiB` T4, up to `79,828 tok/s`).
   - `v0_pass_xsa_wavelet_engram`: `3.75683` vs `base_gqa` `3.78269` (`-0.02586 nats` at `L=512`).
   - `pre_orth_csg_pe5_nowd`: `4.24623` vs `leg1_wd003_post_cautious` `4.45178` (`-0.20555 nats` at `L=512`).
   - `ortho_h16_mem`: `4.79564` vs `chunk_gdn_base` `4.99729` (`-0.20165 nats` at `L=512`).
   - `multiscale_gdn_v0_logscale`: `3.81384` vs `rope_base` `3.85588` at `L=2048` (`-0.04204 nats`).
   - Fixed `offload_pipeline.py` to check `result.json` as fallback when `results.json` is absent.

---

## 2. `https://t.co/MmfZeQdB1V` -> `open-athena/Marin-Mochi-535B-A23B` Teardown

### 2.1 Verified Model Card & `config.json` Specifications
- **Model**: `GrugMoeForCausalLM` (`535.48B` total / `22.76B` active non-embedding parameters, `18.2T` tokens on Open Athena Datakit 25T, `57` open intermediate checkpoints `step-6000` to `step-393491`).
- **Architecture**: `48` layers, `d=6144`, `48` Q heads (`hd=128`), `384` routed SwiGLU experts (`top-8`, `latent_dim=3072`) + `2` shared experts (`3072`), `vocab=128256`.
- **Hybrid Attention**: `global_every=4` (`3:1` Local `2048`-token SWA with `12` KV heads + `50%` partial RoPE : Global full-causal with `6` KV heads + NoPE + global-query log scaling), **Exclusive Self-Attention (XSA)**, `qk_mult=1.66` on QK-RMSNorm.
- **Short Convolutions (`sconv`)**: `sconv_kernel=4` at `["k", "attn", "mlp"]`.
- **Normalizations & Checkpoint Merge**: Embedding RMSNorm, Hyperball-constrained `lm_head`, Top-k Quantile Balancing on raw logits, and `11`-checkpoint **Hyperball Norm-Rescaled SWA** (`main` / `merged` branch).

### 2.2 High-ROI Transferable Mechanisms for Aurelius
1. **3-Site `sconv4` (`k, attn, mlp`)**: Lightweight depthwise causal `k=4` convs complement `Canon-A` and `GDN` convs.
2. **Global-Layer NoPE + Query Log Scaling + `qk_mult=1.66`**: Directly matches our `gqa_log_scaling` and `global_every=4` GQA layers in `train_4b_a1b.py`.
3. **Hyperball Norm-Rescaled SWA**: Already integrated into `diloco_merge.py --hyperball-swa` and tested at `H=400` in our new Kaggle suite.
4. **Top-k Quantile Balancing + Embedding RMSNorm + Hyperball `lm_head`**: Queued for ablation against `SMEBU` and `BiHyperMoE`.

---

## 3. Packed Cloud Fleet Manifest (Dispatched)
- **Active Kaggle GPU Slots (4/4 packed)**:
  - `acct2`: `kaggle_mochi_sconv3_latent_moe_20261224`, `kaggle_mochi_hybrid_nope_partialrope_20261224`
  - `acct1`: `kaggle_mochi_emb_rmsnorm_hyperball_head_20261224`, `kaggle_winner_bihyper_lcmhc_orthoh16_20261224`
- **Queued Next on Kaggle GPU (4 scripts)**:
  - `kaggle_winner_phantom_k2_xsa_mochi_20261224`, `kaggle_winner_diloco_h400_hyperball_swa_20261224`, `kaggle_mamba3_trapezoidal_mimo_gdn_20261224`, `kaggle_opd_branch_drgrpo_gspo_chain_20261224`
- **Colab Paid GPU Chain**: `colab_gpu_chain_leg2_r2..r10` (`shards 50..140`, `L4,A100,G4`, `--chain-from` sequential handoff, `200` steps/round on `r7..r10`).
- **Colab TPU v5e-1**: Added `mochi_sconv_xsa_qk166_tpu` and `mochi_hyperball_smebu_beta085_tpu` to `colab_tpu_foundry.py`.
