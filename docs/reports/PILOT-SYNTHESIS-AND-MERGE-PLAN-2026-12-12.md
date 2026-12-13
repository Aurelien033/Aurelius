# Dec 12 Pilot Synthesis, Pre-Merge Verification & Hardware Readiness

> **Date:** 2026-12-12 (Evening) | **Source:** 18 completed Kaggle pilots/audits + CPU `premerge_verify_20261212.py` on real `Aurelius-Zero-4B-A1B` checkpoints + GB10 hardware/resume audits.

## 1. Completed Dec 12 Pilot Winners, Nulls & Rejections (18 Total)

### Adopted / Winners

| Pilot / Audit | Winner / Key Finding | Measured Metric | Action for Stage-2 / Merge |
|---|---|---|---|
| `aurelius-pilot-wsd-cooldown-muon-ns10-gdn` | **`ns4_then_ns10_cooldown`** (beat `ns4_all` & `ns10_all_mom80`) | `val_fw_full=5.5777` (vs `5.5881`/`5.5882`), `val_fm_full=4.7314` (vs `4.7403`/`4.7566`), `top1_agree=0.7499` | Use `ns4` main + `ns10` cooldown |
| `aurelius-pilot-adam-wd-router-decay-gdn` | **`wd_003`** (math) / **`wd_010`** (web) | `val_fm_full=4.7409` (`wd_003`, `top1_agree=0.7533`), `val_fw_full=5.5686` (`wd_010`) | Keep `adam_wd=0.03` |
| `aurelius-pilot-o-gate-sh-gate-lr-gdn` | **`gate_lr_10x`** | `val_fw_full=5.5788` (vs `5.5895`), `val_fm_full=4.7484` (vs `4.7467`), `top1_agree=0.7475` | Optional `10x` LR for `o_gate`/`sh_gate` |
| `aurelius-pilot-omega-gptoss-synergy-gdn` | **`arm4_omega_gptoss_full`** (`arm2_omega` main driver) | `val_fw=6.8438`, `val_fm=6.3594` (vs `6.8516`/`6.3750` base) | Keep Omega + GPT-OSS stack |
| `aurelius-pilot-outer-lr-diloco-sweep-gdn` | **`outer_lr=0.15`** (vs `0.3`, `0.5`, `0.7`) | `val_fw=13.5046`, `val_fm=15.9542` (monotonically worse at higher `outer_lr`) | Use `outer_lr=0.10–0.15` (capped by `recommended_max_outer_lr`) |
| `aurelius-pilot-stage2-math-code-mix-gdn` | **`mix_30_70`** (higher Math/Code share) | `val_fm_full=4.7292` (vs `4.7438`), `val_fw_full=5.5714` | Matches Stage-2 v3 `anneal` mix |
| `aurelius-pilot-topk1-vs-topk2-upcycle-gdn` | **`hiersplit_28exp_unfreeze100`** | `init_loss_shock=0.0` (vs `6.7166` flat upcycle), `final_val_fm=19.7196` | Use hierarchical split upcycle (`23 → 28` experts) |
| `aurelius-pilot-hiersplit-unfreeze-schedule-gdn` | **`hier_unfreeze200_lr02x`** | `init_loss_shock=0.0`, `final_val_fw=16.8556`, `final_val_fm=19.5448` | Unfreeze new experts at step `200` with `0.2x` LR |
| `aurelius-pilot-skip-nearzero-experts-gdn` | **`skip_tau_005`** | `val_fw_full=5.5713`, `val_fm_full=4.7339`, `top1_agree=0.735` | Safe routing-threshold skip |
| `aurelius-pilot-cp-dves-novel-gdn` | **`stream_attnres_only`** | `val_fw_full=5.5828`, `top1_agree=0.7617` | Keep stream attention-residual; skip full `cp_dves` |
| `aurelius-pilot-nid01-streamvar-gdn` | **`nid01_streamvar`** | `val_fw_full=5.5837`, `val_fm_full=4.7506` | Keep `streamvar` |
| `aurelius-cpu-mxfp4-gptq-sweep` | **`L=6.0` / `7.0` + `GPTQ-lite` (`clip=0.80–0.85`)** | `18.68 dB` (`L=6.0`), `18.19 dB` (`L=7.0`, `+1.27 dB` over naive) | Keep `--swiglu-clamp 7.0` + `GPTQ-lite` |

### Published Nulls, Rejections & Data Audits

| Pilot / Audit | Finding | Measured Metric | Decision |
|---|---|---|---|
| `aurelius-pilot-loop2-depth-dropout-gdn` | **Rejected** (`fixed_2pass` won) | `val_fm_full=4.7319` vs `4.7651` / `4.7581` (stochastic 1–3 pass) | Do NOT adopt depth dropout |
| `aurelius-pilot-openai-anthropic-stack-gdn` | **Zero-shock null at pilot scale** | `val_fw=6.8965` (vs `6.8926` base), `GPTQ-lite SQNR=19.04 dB` | Safe zero-shock opt-in; no small-scale loss claim |
| `aurelius-pilot-w2s-psr-im3-gdn` | **`alpha_max=0.0`** (soft-only) won | `val_ce=7.7188` (vs `7.8438`/`8.1250`), `psr_kl=0.072939` | Keep `alpha_max=0.0` in W2S |
| `aurelius-pilot-sage-clr-novel-gdn` | **Rejected** (`control_top1` won) | `4.7135` vs `4.7423` (`full_sage_clr`) | Do NOT adopt `sage_clr` |
| `aurelius-pilot-crosspass-router-gdn` | **Rejected** (`wider_mlp_ctrl` won) | `5.0691` vs `5.1946` (`crosspass_r16`) | Do NOT adopt `crosspass_r16` |
| `aurelius-cpu-stage2-mix-fertility-audit` | **`OpenThoughts-114k` `dup_frac=0.998`** (`n=500`) | `p50=8,435` tok (`p90=19,020`, `3.356` chars/tok) vs `0.000` `fineweb-edu` (`4.508` chars/tok), `0.008` `finemath`, `0.002` `OpenMathInstruct-2` (`p50=49` tok) | Dedup/filter `OpenThoughts-114k` before Stage-2 |

## 2. Real-Checkpoint Pre-Merge Verification (`ckpt_step_016500` + 4 Colab A100 Branches)

- **Keys & Integrity:** `538` keys verified, **`0` non-finite deltas** (`premerge_verify_20261212.json`).
- **Branch L2 Delta Norms:** `B0_gb10_16500 = 5429.92`, `B1_r3_a100 = 3230.60`, `B2_r6_colab2 = 4269.09`, `B3_r9_colab1 = 4913.77`, `B4_r10_colab1 = 1328.22`.
- **Pairwise Cosines (Major Branches `B0..B3`):** all positive (`0.0443` to `0.0889`); `mean_pairwise_cosine = 0.036402` → **`recommended_max_outer_lr = 0.0728`**.
- **Real Stage-1 4B MoE MXFP4 SQNR (`[16384, 1024]`):** **`19.41 dB`** (both naive and `GPTQ-lite`).

## 3. Trainer & Hardware Readiness Updates

- **Lossless Legacy Optimizer Migration (`train_4b_a1b.py`):** Moving `30` GDN `a_proj`/`b_proj` gate parameters from Muon (`245→215`) to AdamW (`273→303`) is now handled automatically on resume, preserving all `215` Muon momentum buffers and `273` Adam states (CPU `--test-resume` PASS + synthetic legacy migration PASS for both `adam_master="off"` and `"all"`).
- **GB10 `sm_121` NVFP4 Probe:** `torch_has_float4_e2m1fn_x2=true`, `transformer_engine=false`, `torchao=false`, `nvfp4_available=false`.
- **Stage-2 Memory Gate:** A 28-expert Stage-2 dry launch with `--adam-master all --act-ckpt-every 2` hit `torch.OutOfMemoryError` at `79.43 GiB` vs the `79.06 GiB` (`0.65`) GB10 allocator cap — memory flags/cap will be tuned before Stage-2 launch.
