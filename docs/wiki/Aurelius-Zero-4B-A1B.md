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
| **Leg 1F** | `22,889 .. 30,518` | **`1,722,155,008+`** | **`2.1422`** (step `26,100`, WSD cooldown) | **`2,385.6 tok/s`** | **LIVE (`PID 1239724`)** |

**Live Mechanistic Telemetry (Step `26,100`)**: `lr_scale = 0.967`, `gdn_alpha_med = 0.4995`, `rb_std = 0.2521`, `xhc_s23_diff = 0.0` (`45.423 GiB` peak). `ckpt_step_025000` CPU eval improved `val_loss_p2` from `3.7205` (`22k`) to **`3.6975`**.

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
