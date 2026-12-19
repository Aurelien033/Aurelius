# Quick Start and Operations

## Bootstrap & Serving

```bash
git clone https://github.com/Aurelien033/Aurelius.git
cd Aurelius
bash scripts/bootstrap.sh         # full setup (Rust + Python + Node)
bash scripts/bootstrap.sh --fast  # skip Rust builds

aurelius                                  # interactive chat
aurelius chat --react --model-path <ckpt> # ReAct tool-use loop
aurelius serve --port 8080                # OpenAI-compatible API server
docker compose up                         # full stack
```

## Testing & CI

```bash
make test           # Python backend
make frontend-test  # Vitest
make middle-test    # Node BFF
make rust-test      # Rust crates
make ci             # lint + typecheck + security + all tests
```

## Aurelius-Zero CPU-Only Verification (`CUDA_VISIBLE_DEVICES=""`)

Always isolate CPU checks from live GB10 training:

```bash
CUDA_VISIBLE_DEVICES="" python3 aurelius_zero/train_4b_a1b.py --test-resume
CUDA_VISIBLE_DEVICES="" python3 aurelius_zero/upcycle_zero_to_4b.py --self-test
CUDA_VISIBLE_DEVICES="" python3 aurelius_zero/audit_stage2_readiness.py
CUDA_VISIBLE_DEVICES="" python3 aurelius_zero/eval_ladder.py --smoke
CUDA_VISIBLE_DEVICES="" python3 aurelius_zero/train_stage3_opd.py --smoke
CUDA_VISIBLE_DEVICES="" python3 aurelius_zero/train_stage3_rlvr.py --smoke
bash -n aurelius_zero/run_stage2_1b_leg.sh
bash -n aurelius_zero/run_stage1_to_stage2_gate.sh
```

## Stage-2 Orchestration (`2026-12-18`)

`aurelius_zero/run_stage2_1b_leg.sh <1..8>` runs `8 × 1B` token legs (`15,259` steps/leg) with:
- `STAGE2_PROFILE=lean`, `STAGE2_CURRICULUM=k1_to_k2` (`--train-loop-passes 1` Legs 1–4, `2` Legs 5–8).
- `STAGE2_MTP_WEIGHT=0.0`, `STAGE2_AUX_CE=0.10`, `STAGE2_SELF_KD=0.0` (`aux_only_fast`).
- `STAGE2_ACT_CKPT_POLICY=knapsack` (default for Legs 2–8; `act_ckpt_frac=0.70` at `seq=2048` on Legs 1–4).
- `--gqa-log-scaling-alpha 0.0` (disabled after Kaggle regression).
- `STAGE2_LEG5_PROMOTIONS=1`: Legs 5–8 append `--relph-symploop --allow-optin-graft` (isolated `p2` winner, `0` extra VRAM). `--ns-steps-cooldown 4` locked. Native `--spinor-gdn` (`0.1×` rotor LR group) available opt-in.
- End-to-end GB10 queue (`13` jobs in `queue.json`): `Leg 2..8 → Leg 4/Final Eval → Stage-3A OPD (p1w=0.5) → Stage-3B AZR-5K Gen → Stage-3B RLVR (k3, beta=0.20) → Stage-4 Spec Bench`. Dormant legacy Stage-1 `kaggle1`/`kaggle2` entries cleared.
- Legs 7–8 switch to `stage2_v4_hq_anneal` / `stage2_v3_anneal` + `--rho1-keep-frac 0.65`.
- Systemd services: `aurelius-dispatcher.service` (chains Legs 2–8), `aurelius-offload-feeder.timer` (5-min cloud offload loop).

## Cloud Offload Inventory (`2026-12-18`)

- **Kaggle Free GPU (`acct1` / `acct2`)**: **`20/20` foundry pilots complete** on `acct2` (including `spinor_gdn` and matched `ctm_sync_readout` falsification); `acct1` quota cooldown active.
- **Google Colab (`V5E1` TPU + GPU DiLoCo)**: TPU `offload_pipeline.py` pinned to entitled `V5E1` (obsolete Stage-1 linear-proxy `colab_tpu_lora_diloco_r1/r2` removed). Stale Stage-1 DiLoCo branches purged (`~52.5 GB` freed); Colab GPU DiLoCo reset to Stage-2 `4.086B` (28 experts, `H=400`, `--polar-cautious`, no standalone `--fp8`).
- **Hugging Face Jobs (`l4x1`)**: `hf_ablation_tm_wave1.py` staged and smoke-tested (`PASS`); requires prepaid Jobs credits.

## Syncing This Wiki

Edit pages in `docs/wiki/` on `main` and publish to GitHub Wiki with:

```bash
bash scripts/sync_github_wiki.sh
```

## Stage-2 Speed Canary, Speculative Serving & Stage-3B (2026-12-16)
```bash
# Stage-2 throughput canary (after Stage-1 finishes)
/home/aurelien033/.venvs/q35/bin/python /home/aurelien033/aurelius_zero/gb10_stage2_speed_canary.py

# Launch Stage-2 Leg 1 with Lean high-throughput profile
STAGE2_PROFILE=lean bash /home/aurelien033/aurelius_zero/run_stage2_1b_leg.sh 1

# Speculative decoding & Stage-3B RLVR (32K tokenizer)
CUDA_VISIBLE_DEVICES="" /home/aurelien033/.venvs/q35/bin/python /home/aurelien033/aurelius_zero/serve_zero_spec.py --smoke
CUDA_VISIBLE_DEVICES="" /home/aurelien033/.venvs/q35/bin/python /home/aurelien033/aurelius_zero/train_stage3_rlvr.py --smoke
```
