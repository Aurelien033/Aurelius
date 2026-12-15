# Aurelius — Hybrid Linear-Attention LLM Research Platform

[![CI](https://github.com/Aurelien033/Aurelius/actions/workflows/ci.yml/badge.svg)](https://github.com/Aurelien033/Aurelius/actions/workflows/ci.yml)
[![Nightly](https://github.com/Aurelien033/Aurelius/actions/workflows/nightly.yml/badge.svg)](https://github.com/Aurelien033/Aurelius/actions/workflows/nightly.yml)
[![Rust](https://github.com/Aurelien033/Aurelius/actions/workflows/rust.yml/badge.svg)](https://github.com/Aurelien033/Aurelius/actions/workflows/rust.yml)
[![CodeQL](https://github.com/Aurelien033/Aurelius/actions/workflows/dynamic/github-code-scanning/codeql/badge.svg)](https://github.com/Aurelien033/Aurelius/security/code-scanning)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Aurelius is an open-source platform and evidence-gated research program for hybrid
linear-attention LLMs (Gated DeltaNet / delta-rule plus full attention), post-training
(SFT → DPO → GRPO/RLVR), verifier-native inference, and mechanistic
interpretability. Falsification first: published results include the nulls.

## Contents

- [Overview](#overview)
- [Project Direction](#project-direction)
- [Current Status](#current-status)
- [Architecture and Platform](#architecture-and-platform)
- [Repository Layout](#repository-layout)
- [Quick Start](#quick-start)
- [Usage and API](#usage-and-api)
- [Testing and CI](#testing-and-ci)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## Overview

Aurelius separates two things that are often blended together: a research program
that tests which mechanisms actually help, and an engineering platform that makes
those mechanisms runnable. Every public result is tied to evidence; unverified
benchmark claims are not published here.

The flagship is [Aurelius-9B](https://huggingface.co/Aurelien33/Aurelius-9B), a
public, non-gated 9B-class hybrid model (Qwen3.5-9B; 24 GDN + 8 full-attention
layers, 3:1). The released artifact is merged bf16 under Apache-2.0. The public
card reports an observed-loss screen only — no accuracy-gain, general-capability,
or safety-certification claim.

## Project Direction

Three themes guide the work:

1. **Hybrid memory that earns its place.** Compare linear-attention state with
   full attention on equal footing. Keep the gains, publish the failures, and fix
   the measurement instruments when they disagree.
2. **Evidence-gated post-training.** SFT → DPO → GRPO/RLVR with live verifiers,
   decontamination, and pre-registered decisions. No checkpoint ships without its
   evidence; no score is claimed from an unmapped result.
3. **Verifier-native inference and interpretability.** Make tool use, long-context
   behavior, and failure modes measurable rather than asserted. Promote research
   prototypes into tested libraries only after their limits are written down.

Near-term work: consolidate the public 9B release evidence, turn research
prototypes into reproducible artifacts, and expand agentic tool-use evaluation.

## Current Status

*Snapshot: 2026-12-15. Full detail is in the [Dec 15 progress report](docs/reports/PROGRESS-2026-12-15.md), [Dec 15 frontier equations report](docs/reports/AURELIUS_ZERO_NEXT_EQUATIONS_20261215.md), [Dec 13 10× dossier](docs/reports/REVOLUTIONARY-10X-DOSSIER-2026-12-13.md), and [Dec 12 progress report](docs/reports/PROGRESS-2026-12-12.md).*
Anchor links in this section are stable across status-date updates.

### In flight

- **Aurelius-Zero-4B-A1B (primary campaign, from-scratch pretraining)** —
  Stage-1 Leg 1E completed at **1,500,053,504 tokens** (step `22,889`), and **Leg 1F**
  auto-started cleanly and is active past **step `22,900`** (**`1,500,774,400` tokens**,
  new all-time best `val_loss=2.1655`, **`2,386.3 tok/s`**, `45.42 GiB` peak).
  The looped hybrid MoE checkpoint has **3.457B trainable weights**, with
  approximately **1.06B active parameter uses per token** across both passes.
  Stage-2 v3 shards (`stable` **7.000B tokens** + `anneal` **3.000B tokens** + `val_0000.bin`)
  are 100% built and staged. Tier 0 + Tier 1 frontier equations (NorMuon, Polar Express,
  ValueNorm no-gamma, Ouro halting + pass-monotonicity loss, surprisal-gated workspace write,
  xHC orthogonality reg, router Z-loss, Rho-1 anneal token selection, fused AttnRes CUDA fast path)
  are implemented in `aurelius_zero/train_4b_a1b.py`, wired in `aurelius_zero/run_stage2_1b_leg.sh`,
  and CPU-verified (`--test-resume`, `upcycle_zero_to_4b.py --self-test`, zero-init checks).
  CPU baseline eval on `ckpt_step_022000` ([eval_ckpt_022000.json](docs/reports/eval_ckpt_022000.json)):
  `val_loss_p1=4.231` → `val_loss_p2=3.7205` (`draft_agree_p1_p2=0.6367`).
  Downstream evaluations are pending.
- **Aurelius-9B public state** — the merged BF16 checkpoint remains public and
  non-gated on Hugging Face under Apache-2.0. The published evidence covers
  the observed-loss screen.
- **Post-release training (secondary)** — distillation pilot v3 (length-balanced)
  eliminated v2's math truncation regression (`+0.77 pp` Mean4, `0` real drops).
  RLVR from-base (`n=840`) passed (`+4.77 pp` Mean4).
- **Papers** — the SISA paper is revised to include a passing pre-registered
  follow-up, replicated on two model families. Status: draft, not submitted.
- **Security backlog** — open Dependabot lockfile advisories were patched on
  `2026-12-02`; 148 open alerts remained on `main` at that snapshot.

### Measured results (published)

| Result | Finding |
|---|---|
| Tier 0/1 & Wave-1 equations, `ckpt_step_022000` eval & Self-OPD/LoRA pilot (2026-12-15) | Implemented opt-in NorMuon, Ouro halting + pass-monotonicity, surprisal-gated workspace, xHC orth reg, router Z-loss, fused AttnRes, `CO-CPAR`, `SSBR`, and `EED-WD` (`WAVE1_CPU_TESTS_PASS`: `zero_shock_diff=0.0`). `ckpt_step_022000` CPU baseline (`eval_ckpt_022000.json`): `val_loss_p1=4.231` → `val_loss_p2=3.7205` (`draft_agree=0.6367`). Kaggle `acct2` Self-OPD/LoRA pilot (`kaggle_selfopd_lora_20261215.json`): `self_opd_all_r16` cut `p1` `1.3156→1.1665` (`r=1`: `1.1751`). |
| 10× Dossier, real-ckpt audits & overnight pilots (2026-12-13) | Real `ckpt_step_017500` audits (`calc_02`/`calc_03`): Muon keeps MoE kurtosis at `2.438` (`19.606 dB` MXFP4, Hadamard *hurts* `-0.701 dB`); `K=1→2` improves NLL `4.8723→4.3845` while `K=3,4` drift without `PAR`. Overnight `combo_xhc2_selfkd_streamvar` won (`val_fm_full=4.7359` vs `4.7614`); `stage2_decon_audit` passed `0` dups / `0` GSM8K 13-gram hits across `900` docs. |
| 18-pilot sweep, 5-branch DiLoCo pre-merge & data audit (2026-12-12) | 18 Dec 12 Kaggle pilots/audits completed (`ns4_then_ns10_cooldown`, `wd_003`, `gate_lr_10x`, `arm4_omega_gptoss_full` won; `loop2-depth-dropout`, `sage_clr`, `crosspass_r16` rejected; `OpenThoughts-114k` flagged at `dup_frac=0.998`). 5-branch DiLoCo pre-merge verified `538` keys / `0` non-finite deltas (`recommended_max_outer_lr=0.0728`, real-ckpt MXFP4 SQNR **`19.41 dB`**). |
| Aurelius-Zero systems & precision audit (2026-12-12) | All `87,168` RMSNorm weights were frozen at `1.0` in BF16 across steps `14,000–15,500` (remediated via FP32 `--adam-master`); `xHC` lanes 2/3 collapsed bitwise (`7,104/7,104` outputs); block-15 exit `RMS ≈ 1,341` required `stopgrad(RMS(h))` scaling for BF16 visibility; hierarchical 23→28 upcycle passed `201.3M` BF16 logits with `0` flips; `ChunkGDN` remainder parity verified (`T=44`, `1.9e-6`). |
| 112-byte Value-Cache readout (2026-12-12) | Conditional-28 passed all 4 locked checks on `65,536` held-out targets (`−1.74%` PPL, `32/32` shards, `+59` correct / `+31` novel; `−2.06%` post-restart). Caveats: no clear 32-token rollout win, `−8` on digits, `3.56 ms/tok` CPU prototype. Unrestricted-48 rejected (`−142` novel). |
| Evidence-selection falsification `TRACE_PLAN` (2026-12-12) | **FALSIFIED (`0/6` criteria passed):** `ordered` two-pointer selector lost to `single` (`0.4444` vs `0.3611` `same`, `0.1944` vs `0.0347` `wording`) and `relative` (`0.2292` vs `0.1458` `keys`) across 4,032 prompts, saving ~9.5 GB10 hours. |
| Aurelius-Zero pretraining canaries (2026-12-09) | Atlantic-CC/FineWeb-Edu blending led the aggregate web-loss comparisons. The full hybrid control led the follow-up n-gram and feedback comparison. Details and trade-offs are in the [Dec. 9 report](docs/reports/PROGRESS-2026-12-09.md). |
| Aurelius-Zero-4B-A1B pretraining canaries (2026-12-06/07) | Small-scale canaries locked `WSD linear`, `32k` vocab, `RoPE 500k`, `muon_mom=0.90` / `lr=0.015`, `z_loss=5e-4`, `aux_ce=0.10 + self_kd=0.15` (`87.5%` drafter agree), and `15%` sentinel-tagged FIM. Published nulls/divergences: `muon_mom=0.97` (`NaN`), `z_loss >= 1e-3` stacked with `aux_draft=0.15 + softcap=30` (`NaN`), raw FIM without sentinels (regressed L2R & FIM). |
| Aurelius-9B P3 RLVR from-base (2026-12-05) | Pooled `n=840` **PASS / REAL**: **+4.77 pp** Mean4 (Code +10.00 pp, Science +5.00 pp, Cyber +2.00 pp, Math +2.08 pp). Earlier GRPO rollout audit found 15.4% multi-`\boxed{}` stuffing; `AUR-VER-02` passed 0/10 false accepts. |
| SISA follow-up (2026-11-25/29) | A pre-registered follow-up with a margin-based admission rule **passed** on Qwen (24 of 32 tests show a benefit, 0 show harm). It **replicated** on Mistral-7B (24 benefit, 0 harm). The earlier top-1 rule's failure stays published. |
| Thinking-budget study (2026-11-28) | Capping reasoning length on the public 9B caused **no accuracy loss** at either budget and used about 0.66× and 0.76× the tokens. One of three hypotheses (code gain) did **not replicate**. |
| BF16 merge audit (2026-11-28) | 81% of LoRA-adapted weights round back to bit-identical base values in a BF16 merge, because the change is below half a ulp. The effect on behavior is unknown. |
| Self-improvement pilot (2026-09) | Rejection-SFT stayed within noise: gated **+0.8pp**, committee **+1.2pp**, unfiltered **−2.0pp**; round 2 self-regressed **−7.2pp**. Swapping only the objective to RLVR (GRPO) produced the first movement on both axes: **+2.4pp pass@1 / +6.0pp pass@8**, with 60.6% of groups carrying zero reward variance. |
| Falsification series E1–E10 | The default α range capped GDN memory at ~2–3 tokens (0.5¹⁷ ≈ 7.6e-6). Fixed in model defaults: **100% vs 2.3% recall at delay 17**. |
| 9B hybrid code audit | 10 bugs found, fixed, and re-verified (chunked scan, RoPE/KV-cache positions, beta gate, OPD loop, real eval harness). 5/5 integration tests, 8/8 scan cases. |
| AIE v1 — Aurelius Improvement Engine | Evidence-gated closed-loop optimizer. Every number is labeled measured / derived / prior; unmapped data is reported as NULL, never zeroed. |
| Repository engineering (2026-09 snapshot) | Dependabot alerts 34 → 2; code-scanning findings 260 → 230; repo-wide simplification to −41.4% LOC (2026-09-16) with gates green. Current alert count is listed in "In flight". |

### Prior packages (provenance)

SISA (Self-Indexed Sparse Attention, training-free KV indexer), AEX-KV (bit-exact
KV compression codec), MoK (Mixture of Kittens), and the adoption matrix — all
from 2026-08. The canonical research record is the lab's private vault; public
summaries live in [docs/reports/](docs/reports/).

## Architecture and Platform

| Layer | Location | Role |
|---|---|---|
| Python core | `src/`, `agent/`, `gateway/`, `aurelius_cli/`, `server/` | Model, training, inference, alignment, serving, CLI |
| Aurelius-Zero | `aurelius_zero/` | Aurelius-Zero-4B-A1B looped hybrid MoE pretraining, Stage-2 orchestration, upcycling, and eval scripts |
| Rust engine | `crates/`, `rust_memory/` | Tokenization, search, vector similarity, sessions, data engine |
| Node BFF | `middle/` | Auth, rate limiting, WebSocket, SSE, cron |
| Frontend | `frontend/` | Mission Control dashboard (React 19 + TypeScript) |
| Research assets | `paper/`, `release/`, `verification/`, `training_data/`, `docs/` | Paper (LaTeX + claims ledger), release manifests, ring-gate verification scripts, data pipelines, runbooks |
| Ops | `scripts/`, `configs/`, `deployment/`, `.github/` | Bootstrap, benchmarks, exporters, ablation and model configs, Docker + compose, CI/CD |

Highlights: handwritten transformer/GDN core with GQA + RoPE, 8 hot-swappable
KV-cache strategies, GRPO/DPO/PPO/SimPO trainers, execution-verifier tooling,
OpenAI-compatible serving API, ReAct agent loop with sandboxed tool execution,
14-guardrail safety system, and production resilience primitives (circuit breaker,
bulkhead, retry, rate limiting).

## Repository Layout

```text
Aurelius/
├── aurelius_zero/  # Aurelius-Zero-4B-A1B pretraining, Stage-2 legs, upcycling, evals
├── src/            # Model + training + inference (Python core)
├── agent/          # ReAct agent loop, sandboxed tool execution
├── gateway/        # OpenAI-compatible API, WebSocket, metrics
├── aurelius_cli/   # CLI entry points
├── crates/         # Rust engine (tokenizer, search, vectors, sessions)
├── rust_memory/    # Rust memory subsystem (CI-covered)
├── middle/         # Node BFF (auth, rate limiting, SSE, cron)
├── frontend/       # Mission Control dashboard (React 19 + TS)
├── paper/          # LaTeX paper + CLAIMS_LEDGER.md evidence ledger
├── release/        # ARTIFACT_MANIFEST.md + release packaging scripts
├── verification/   # Ring-gate verification scripts
├── training_data/  # Data pipeline (arxiv_pipeline.py)
├── docs/           # Plans, reports, reproducibility, training runbooks
├── configs/        # Ablation + model configs (100M → 14B)
├── scripts/        # Bootstrap, benchmark, export, profile utilities
├── deployment/     # Docker + compose
└── tests/          # Pytest suite
```

## Quick Start

Prerequisites: Python 3.12+, Node 22+, Rust 1.81+, npm 10+.

```bash
git clone https://github.com/Aurelien033/Aurelius.git
cd Aurelius
bash scripts/bootstrap.sh         # full setup (Rust + Python + Node)
bash scripts/bootstrap.sh --fast  # skip Rust builds
```

## Usage and API

```bash
aurelius                                       # interactive chat
aurelius chat --react --model-path <ckpt>      # ReAct tool-use loop
aurelius serve --port 8080                     # OpenAI-compatible API server
docker compose up                              # full stack (Docker)
```

OpenAI-compatible endpoints: `POST /v1/chat/completions`, `GET /v1/models`,
`GET /health` (liveness), `GET /health/ready` (readiness), `GET /metrics`,
`WebSocket /ws`.

## Testing and CI

```bash
make test           # Python backend
make frontend-test  # Vitest
make middle-test    # Node BFF
make rust-test      # Rust crates
make ci             # lint + typecheck + security + all tests
```

CI gates: pytest focused suite (Python 3.12 + 3.13), ruff lint and format,
py_compile, bandit (baseline-gated), pip-audit, cargo audit, frontend and middle
typecheck/lint/test, plus CodeQL and DevSkim security scanning. Current gate status
is shown by the badges above and in the [Actions tab](https://github.com/Aurelien033/Aurelius/actions).

## Documentation

| Document | Description |
|---|---|
| [CHANGELOG.md](CHANGELOG.md) | Release history |
| **[Aurelius Wiki](https://github.com/Aurelien033/Aurelius/wiki)** ([in-repo](docs/wiki/Home.md)) | Full historical-to-present wiki (Cycle 139 through `2026-12-15`) |
| [docs/reports/PROGRESS-2026-12-15.md](docs/reports/PROGRESS-2026-12-15.md) | Master 2026-12-15 progress report (Leg 1E→1F, Tier 0/1 & Wave-1, `ckpt_022000`, Kaggle pilots) |
| [docs/reports/AURELIUS_ZERO_NEXT_EQUATIONS_20261215.md](docs/reports/AURELIUS_ZERO_NEXT_EQUATIONS_20261215.md) | Tier 0–3 frontier equations & empirical bottlenecks (2026-12-15) |
| [docs/reports/THINKING_MACHINES_SYNTHESIS_AND_NOVEL_IMPLS_20261215.md](docs/reports/THINKING_MACHINES_SYNTHESIS_AND_NOVEL_IMPLS_20261215.md) | Thinking Machines synthesis, `ckpt_022000` audits & Wave-1/2 roadmap (2026-12-15) |
| [docs/reports/eval_ckpt_022000.json](docs/reports/eval_ckpt_022000.json) | CPU baseline evaluation on `ckpt_step_022000` (2026-12-15) |
| [docs/reports/REVOLUTIONARY-10X-DOSSIER-2026-12-13.md](docs/reports/REVOLUTIONARY-10X-DOSSIER-2026-12-13.md) | 10× Frontier Dossier, real-checkpoint audits & overnight pilots (2026-12-13) |
| [docs/reports/PROGRESS-2026-12-12.md](docs/reports/PROGRESS-2026-12-12.md) | Aurelius-Zero >1.04B tokens, systems audits, 112B readout, `TRACE_PLAN` falsification |
| [docs/reports/PROGRESS-2026-12-09.md](docs/reports/PROGRESS-2026-12-09.md) | Zero Stage 1, proxy results, Stage-2 data, and DiLoCo validation |
| [docs/reports/PROGRESS-2026-12-02.md](docs/reports/PROGRESS-2026-12-02.md) | Public-safe progress since 2026-11-17 |
| [docs/reports/PROGRESS-2026-11-17.md](docs/reports/PROGRESS-2026-11-17.md) | Public-safe progress since 2026-10-08 |
| [paper/CLAIMS_LEDGER.md](paper/CLAIMS_LEDGER.md) | Evidence ledger backing the paper's claims |
| [release/ARTIFACT_MANIFEST.md](release/ARTIFACT_MANIFEST.md) | Release artifact manifest |
| [docs/training/LIGHTNING_RUNBOOK.md](docs/training/LIGHTNING_RUNBOOK.md) | Training runbook |
| [docs/reports/README.md](docs/reports/README.md) | Traceability, validation, and provenance reports |
| [SECURITY.md](SECURITY.md) | Security policy and vulnerability reporting |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Code style, testing, branch strategy |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for code style, testing, and branch strategy.
Research claims follow the evidence rules described above: measured results carry
their source, and null results are reported as nulls.

## License

[MIT License](LICENSE) — Copyright © 2025 Aurelius Systems, Inc.
