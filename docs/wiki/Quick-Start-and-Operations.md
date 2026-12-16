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

## Stage-2 Orchestration

`aurelius_zero/run_stage2_1b_leg.sh <1..8>` runs `8 × 1B` token legs (`15,259` steps/leg) with `V2_FLAGS` (Tier 0/1 + Wave-1 `CO-CPAR`, `SSBR`, `EED-WD`) and switches to `stage2_v3_anneal` + `--rho1-keep-frac 0.65` in Legs 7–8.

## Cloud Offload Inventory (`2026-12-15`)

- **Kaggle Free GPU (`acct1` / `acct2`)**: Used for matched `K=1..4` and `Self-OPD + LoRA` pilots (`kaggle_offload_20261215_a1`, `kaggle_offload_20261215_a2`).
- **Hugging Face Jobs (`l4x1`)**: `hf_ablation_tm_wave1.py` staged and smoke-tested (`PASS`); requires prepaid Jobs credits.
- **Google Colab (`colab1` / `colab2`)**: Currently `0.00` compute units.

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
