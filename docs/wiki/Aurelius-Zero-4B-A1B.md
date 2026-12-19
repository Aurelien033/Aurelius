# Aurelius-Zero-4B-A1B

From-scratch pretraining campaign for a **4B-class looped hybrid MoE** (`3.457B` trainable weights, `~1.06B` active parameter uses per token across 2 passes).

## Locked Architecture

| Component | Specification |
|---|---|
| **Attention / Mixer** | `3:1` hybrid **Gated DeltaNet** (FLA Triton kernel) : **GQA + RoPE** (`theta = 500k`) |
| **Looped Structure** | `20` physical blocks (`4` prelude + `12` weight-shared core + `4` coda) → `32` logical layers (`K=2`), `44` logical layers (`K=3`) |
| **Residuals** | `xHCSinkhorn` (`N = 4` streams) with `--xhc-dynamic-mhc` & `--xhc-orth-weight` |
| **MoE** | Stage 1: `23` routed experts (`top-1`) + `1` shared expert; Stage 2: hierarchically upcycled `23 → 28` (`0` flips across `201.3M` BF16 logits) |
| **Vocabulary & Schedule** | `32,768` vocab, `WSD linear` (`20%` decay to `0.02×` floor), Hybrid Muon + AdamW (`--adam-master all`, `--grouped-moe`, `--decoupled-clip`) |

## Stage-1 Pretraining Learning Curve (GB10)

| Leg | Steps | Tokens Seen | Best `val_loss` | Throughput | Status |
|---|---:|---:|---:|---:|---|
| **Leg 1A** | `1 .. 1,526` | `100.0M` | `3.1263` (from `5.2878`) | `~2,120 tok/s` | Complete |
| **Leg 1B** | `1,526 .. 4,578` | `300.0M` | `2.7842` (step `2,800`) | `~1,835–2,150 tok/s` | Complete |
| **Leg 1C** | `4,578 .. 9,156` | `600.0M` | `2.4418` (step `8,100`) | `~2,024 tok/s` | Complete |
| **Leg 1D** | `9,156 .. 15,259` | `1,000,013,824` | — | `2,219.1 tok/s` (med) | Complete |
| **Leg 1E** | `15,259 .. 22,889` | `1,500,053,504` | `2.1691` (step `22,500`) | `~2,200 tok/s` | Complete |
| **Leg 1F** | `22,889 .. 30,518` | **`2,000,000,000`** | **`2.1422`** (step `26,100`, WSD cooldown) | **`2,385.6 tok/s`** | **Complete** |

## `ckpt_final` (`step 30,518`) Eval (`eval_ckpt_final_030518.json`)

- **Pass scaling**: `val_loss_p1 = 3.3664` (`ppl 28.97`), **`val_loss_p2 = 2.8329` (`ppl 16.99`)**, `val_loss_p3 = 2.9645` (`ppl 19.39`), `val_loss_p4 = 3.2029` (`ppl 24.60`).
- **Recall**: `recall_d16 = 0.75` (`prob 0.2111`), `recall_d64 = 0.25` (`prob 0.0531`), `recall_d256 = 0.25` (`prob 0.0063`).
- **Geometry**: `core_mean_cond = 38,331.02`, `core_mean_erank = 1,413.96`, `moe_mean_norm_cv = 0.3854`.
- **Probes** (`trigram_repeat_rate = 0.0` on all 4): exact recall `ALPHA-9472-OMEGA` passed; Python binary-search loop passed.

## Stage-2 Live Campaign (`4.086B`, `23 → 28` Upcycled, `2026-12-18`)

- **Model**: Upcycled checkpoint preserved at `stage1_upcycled_4b_28exp/model.safetensors` (`28` routed experts, `top-1`, `1` shared expert).
- **Stage-2 Leg 1 (`PID 3559626`, relaunched after EOS fix)**:
  - Pre-fix run reached step **`823 / 15,259`** (`53.94M` tokens, `2,461–2,604 tok/s`, `72.663 GiB` peak): step `200` parent-router unfreeze OK; step `250` `val_loss = 2.2141`; step `500` `val_loss = 2.3436` (`k1=2.5032, k3=2.8102`, warmup end `lr_scale=1.0`); step `750` recovered to **`val_loss = 2.2635`**.
  - **Step-824 Crash Root Cause & Permanent Fix**: `stage2_v3_stable/train_0001.bin` offset `3,999,648` contained `30,286` consecutive `EOS` tokens, producing `n_docs = 30,287` (`N*HV = 484,592 > 65,535` CUDA `gridY` limit in `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`). Fixed `_build_doc_metadata` to collapse consecutive `EOS` runs (only `EOS -> non-EOS` starts a new doc) + hard `<= 2048` `cu_seqlens` cap (`STEP824_CUDA_REPRO_PASS: n_docs=16, N*HV=256`). Lowered `--ckpt-every` from `2000` to `500`.
  - Pre-fix logs archived as `leg1_pre_eos_fix_step823.log` and `train_metrics_pre_eos_fix_step823.jsonl`; relaunched cleanly with `gb10_run.sh` + `--ckpt-every 500`.
- **Curriculum & Throughput**: `k1_to_k2` (`--train-loop-passes 1` Legs 1–4, `2` Legs 5–8; preserves structural 2-pass checkpoint shapes) + `aux_only_fast` (`mtp=0.0, aux_ce=0.10, self_kd=0.0`) + `act_ckpt_frac=0.70` (`2.10×` speedup vs `1,191 tok/s` baseline).
- **Knapsack Checkpointing (Legs 2–8)**: `--act-ckpt-policy knapsack` (`+729.7 ms/mb`, `+0.86%` projected at `seq_len=4096`).
- **Leg 5–8 Promotions (`STAGE2_LEG5_PROMOTIONS=1`)**:
  - `--gqa-log-scaling-alpha 0.0` (disabled globally after `kaggle_foundry_gdn_ctx_ext_20261218.json` showed `+0.053` nat regression at `256` and `+0.020` at `1024`).
  - `--pc-cbxhc` (gated to `pass_idx < 2` in `xHCSinkhorn.read/write`) + `--relph-symploop` (zero-shock relativistic momentum + Cauchy-midpoint brake) grafted safely via `--allow-optin-graft`.
- **GDN `seq_len=4096/8192` Stability Audit (`gdn_seq4096_stability_audit_20261218.json`)**: `all_finite = true` across CPU 2-layer real-shard (`2048, 4096`) and CUDA production-size single `ChunkGDN` (`d=2048, n_heads=16, gdn_conv=True, gdn2_decoupled=True, gdn_horizon_max=0.999`, `peak_gib = 1.371`) at `2048`, `4096`, and `8192` (`raw_randn`, `rmsnorm_randn_nodoc`, `rmsnorm_randn_real_cu_seqlens`).

## Stage-2 Readiness (`STAGE2_PROFILE=full|lean` + `v4_hq`)
- **Locked Winners:** `SS-ASTE` (`--router-ss-aste`, cures `90.1%` dead routed tokens from `autopsy_ckpt_024000.json`), `ZS-SGDA` (`--attn-diff-gate`), `GDN-Gate-Thermostat 1e-3`, `NorMuon + SSBR + EED-WD`, `--lr-muon 0.015`.
- **Throughput & Data:** `STAGE2_PROFILE=lean` + `gb10_stage2_speed_canary.py` + `build_shards_stage2_v4_hq.py` (`ClimbMix`, `stack-edu`, `finemath-4plus`, `Nemotron-CC-Math`, `OpenThoughts3`).

## `ckpt_step_022000` CPU Baseline Eval (`eval_ckpt_022000.json`)

Evaluated on CPU (`CUDA_VISIBLE_DEVICES=""`, 4 held-out validation sequences):
- `val_loss_p1 = 4.231` (`val_ppl_p1 = 68.78`)
- `val_loss_p2 = 3.7205` (`val_ppl_p2 = 41.28`)
- `draft_agree_p1_p2 = 0.6367`
- Tokenizer parity: `PASS`; exact recall probe (`ALPHA-9472-OMEGA`) and Python binary-search completion passed.

## Stage-2 v3 Shards (100% Built & Staged)

- **`stage2_v3_stable`**: `7.000B` tokens (`13` train shards + `val_0000.bin`).
- **`stage2_v3_anneal`**: `3.000B` tokens (`11` train shards + `val_0000.bin`, `2,097,152` bytes, SHA-256 `aa84c130aa3576754699e6c7a71042ede0a0ec2ad4858d2831d7c7fb4f136fab`).
