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

## Stage-2 Live Campaign (`4.086B`, `23 → 28` Upcycled, `2026-12-20`)

- **Model**: Upcycled checkpoint preserved at `stage1_upcycled_4b_28exp/model.safetensors` (`28` routed experts, `23` parent routers, `top-1`, `1` shared expert).
- **Stage-2 Leg 1 (`PID 3559626`, LIVE)**:
  - Passed step **`6,307 / 15,259`** (`413.34M` Stage-2 tok / **`2.413B`** active model tok, `2,178–2,355 tok/s`, `71.79 GiB` peak).
  - New record **`val_loss` progression**: `2.1716` (`1,750`) → `2.1552` (`2,500`) → `2.1515` (`5,250`) → `2.1437` (`6,000`, `k1=2.3253, k3=2.6313`) → **`2.1405` (`6,250`)**.
  - Checkpoints save every `500` steps (`ckpt_step_001000..006000` verified).
  - Pre-fix Step-824 Triton `gridY` overflow (`30,286` consecutive `EOS` tokens → `N*HV = 484,592 > 65,535`) fixed permanently in `_build_doc_metadata` (consecutive-EOS collapse + `<= 2048` cap, `STEP824_CUDA_REPRO_PASS: n_docs=16`).
- **Live `ckpt_step_002500` CPU Forensics (`ckpt2500_frontier_forensics_20261219.json`)**:
  - **Zero-drop load**: `ckpt_config_utils.py` loads **`794 / 794`** keys (`0` unexpected, `0` dropped).
  - **Expert coactivation (`Apple 2609.22471`)**: `1.569` unique experts/8-tok (`84.9%` consecutive same-expert rate) → **`1.012×` `B=8` vs `B=1` weight-bytes ratio** (parallel `BD-DSpark` verification is virtually free on GB10 `273 GB/s` LPDDR5X).
  - **`xHC` common-mode norm (`Baidu GDHC`)**: `0.3693` (emb) → `212.14` (blk 1) → **`4447.30` (blk 19)** (**`20.96×`** blk 1→19, stream 0 = `13,570.72` vs streams 1–3 = `2,527–2,910`).
  - **OPD `batchmean` bug caught**: `F.kl_div(..., reduction="batchmean")` inflated KL by **`T×`** (`128.0×` at `T=128`, **`2048×` at `seq=2048`**). Fixed in `train_stage3_opd.py` with per-token Decoupled Top-64 reverse KL (`Top-64` captures **`79.48%`** of Pass-3 mass).
  - **Local-copy recall gap**: `d8=0.0, d32=0.50, d64=0.0, d128=0.25, d256=0.0` (early Leg 1; re-measure at Leg 4 `6B` tok).
- **Stage-3/4 Verified Upgrades**: `train_stage3_opd.py` (`--opd-topk 64 --opd-reverse --per-pass-lora --seq-len 512 --bs 2 --grad-accum 4 --act-ckpt`), `train_stage3_rlvr.py` (`--lora-rank 16 --per-pass-lora`, `170/170` chained keys, `old_vs_cur_logp_diff = 9.5e-07`, batched `ZeroStateCache`, `GSPO+CISPO+TAR+k3 KL=0.20`), `serve_zero_spec.py` (full Stage-2/Leg-5 `ZeroStateCache` parity, `BlockDiffusionDrafter`, combined `--bench-cuda --bench-cache-cuda`).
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
