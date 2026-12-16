# Changelog

All notable changes to Aurelius are documented in this file.

## 2026-12-15

- **Tier 0 + Tier 1 Frontier Equations (`aurelius_zero/train_4b_a1b.py`, `aurelius_zero/run_stage2_1b_leg.sh`)**:
  - Added opt-in **NorMuon** (`--normuon`), **Ouro halting + pass-monotonicity loss** (`--ouro-halt-weight`, `--loop-mono-weight`), **surprisal-gated workspace write** (`--ws-surprisal-gate`, zero-init), **xHC orthogonality regularizer** (`--xhc-orth-weight`), **router Z-loss** (`--router-z-loss`), and **fused AttnRes** (`fla.ops.attnres.fused_attnres` CUDA fast path).
  - Enabled Tier 0/1 flags in `run_stage2_1b_leg.sh` (`--polar-express --use-value-norm-no-gamma --normuon --ouro-halt-weight 0.02 --loop-mono-weight 0.05 --ws-surprisal-gate --xhc-orth-weight 1e-3 --router-z-loss 1e-3`, plus `--rho1-keep-frac 0.65` for Legs 7–8).
- **Stage-2 v3 Shards & CPU Baseline Eval**:
  - Added [AURELIUS_ZERO_NEXT_EQUATIONS_20261215.md](docs/reports/AURELIUS_ZERO_NEXT_EQUATIONS_20261215.md) and [eval_ckpt_022000.json](docs/reports/eval_ckpt_022000.json) (`ckpt_step_022000` CPU baseline: `val_loss_p1=4.231`, `val_loss_p2=3.7205`, `draft_agree_p1_p2=0.6367`).
- **Thinking Machines Synthesis & Wave-1 Equations (`CO-CPAR`, `SSBR`, `EED-WD`)**:
  - Added [THINKING_MACHINES_SYNTHESIS_AND_NOVEL_IMPLS_20261215.md](docs/reports/THINKING_MACHINES_SYNTHESIS_AND_NOVEL_IMPLS_20261215.md) with `ckpt_step_022000` NVFP4/RHT/SR/spectral audits and Wave-2 roadmap.
  - Implemented opt-in zero-shock **CO-CPAR** (`--co-cpar --co-cpar-rank 64`), **SSBR** (`--ssbr-eta 2e-3 --ssbr-every 10`), and **EED-WD** (`--expert-equinorm-wd 0.05`) in `aurelius_zero/train_4b_a1b.py` and `aurelius_zero/run_stage2_1b_leg.sh`.
- **Master Progress Report & Kaggle Self-OPD/LoRA Pilot**:
  - Added [PROGRESS-2026-12-15.md](docs/reports/PROGRESS-2026-12-15.md) and [kaggle_selfopd_lora_20261215.json](docs/reports/kaggle_selfopd_lora_20261215.json) (`self_opd_all_r16` `p1: 1.3156→1.1665`, `r=1: 1.1751`), and recorded Stage-1 Leg 1E→1F transition (`val_loss=2.1655`, `2,386.3 tok/s`).
  - Recorded Kaggle `acct1` `CO-CPAR`/`SSBR` falsification ([kaggle_cocpar_taps_20261215.json](docs/reports/kaggle_cocpar_taps_20261215.json)): `SSBR` cut `core_mean_cond` `9.5×` (`2,555.51→268.76`); unnormalized `CO-CPAR` overflowed at `p4`, so `--co-cpar` was gated off in `run_stage2_1b_leg.sh` and `CrossPassAttnResCtrl` patched with RMSNorm.
- **Deep Audits, Readiness Gate & Security Fixes**:
  - Removed non-zero-shock `--use-value-norm-no-gamma` from `run_stage2_1b_leg.sh`, patched `stage2_v3_anneal/manifest.json` (`vocab_size=32768`, `eos_id=1`), and added `aurelius_zero/audit_stage2_readiness.py` (`STAGE2_READINESS_AUDIT: PASS`, `zero_shock_diff=0.0`) + `aurelius_zero/eval_ladder.py`.
  - Upgraded `serde_json` `1.0.151→1.0.157` in `Cargo.lock` (closed `RUSTSEC-2026-0659` & `RUSTSEC-2026-0650`; `cargo audit` exit `0`).
- **Kaggle Isolated v2 & Anchored Self-OPD Winners + SWA**:
  - Added [kaggle_isolated_v2_20261215.json](docs/reports/kaggle_isolated_v2_20261215.json) (`ssbr_only` `p2=6.9245, cond=288.0`; `eed_wd_only` `p2=6.9227`; `co_cpar_rmsnorm` finite but rejected at `6.9428`) and [kaggle_selfopd_anchored_20261215.json](docs/reports/kaggle_selfopd_anchored_20261215.json) (`anchored_opd_r16` `p1=1.1804, p3=1.1396`; `r=1` `p1=1.1967, p3=1.1492`).
  - Added `aurelius_zero/average_ckpts_swa.py` (`SWA_SELF_TEST: PASS`).
- **Stage-1→2 Gate & Stage-3A/3B Turnkey Trainers**:
  - Added `aurelius_zero/run_stage1_to_stage2_gate.sh` (SWA merge, `eval_ladder.py`, `--act-ckpt-every {1,2,3}` canary, fail-closed live-PID guard), `aurelius_zero/train_stage3_opd.py` (`STAGE3_OPD_SMOKE: PASS`, `zero_shock_diff=0.0`), and `aurelius_zero/train_stage3_rlvr.py` (`STAGE3_RLVR_SMOKE: PASS`, rank-1 GRPO + `AUR-VER-02`).

## 2026-12-13

- **10× Frontier Dossier & Real-Checkpoint Audits**: Added
  [REVOLUTIONARY-10X-DOSSIER-2026-12-13.md](docs/reports/REVOLUTIONARY-10X-DOSSIER-2026-12-13.md)
  (12-scout sweep + 5 CPU-only real-checkpoint/scaling calculations). Proved on
  `ckpt_step_017500` that Muon keeps MoE kurtosis sub-Gaussian (`2.438`,
  `19.606 dB` MXFP4 vs `18.905 dB` Hadamard) and `K=1→2` improves NLL
  `4.8723→4.3845` while `K=3,4` drift without `PAR`.
- **Stage-1 Leg 1E & Overnight Pilots**: Stage-1 Leg 1E passed **step `18,000`**
  (`1.180B` tokens, best `val_loss=2.2136` at step `17,900`). Overnight
  `combo_xhc2_selfkd_streamvar` won (`val_fm_full=4.7359`) and
  `stage2_decon_audit` passed with `0` hits across `900` docs.

## 2026-12-12

- **Pretraining (`Aurelius-Zero-4B-A1B`)**: Stage-1 Leg 1D completed at
  **1,000,013,824 tokens** (step `15,259`, `2,219.1 tok/s` median); Leg 1E
  reached **1,104,936,960 tokens** (step `16,860`, `val_loss=2.2247` at step
  `16,800`) pre-move and resumed cleanly from `ckpt_step_016500` with lossless
  `a_proj`/`b_proj` Muon→AdamW optimizer migration. See
  [PROGRESS-2026-12-12.md](docs/reports/PROGRESS-2026-12-12.md) and
  [PILOT-SYNTHESIS-AND-MERGE-PLAN-2026-12-12.md](docs/reports/PILOT-SYNTHESIS-AND-MERGE-PLAN-2026-12-12.md).
- **18-pilot synthesis, pre-merge & data audit**: Completed 18 Dec 12 Kaggle
  pilots/audits (winners `ns4_then_ns10_cooldown`, `wd_003`, `gate_lr_10x`,
  `arm4_omega_gptoss_full`; rejections `loop2-depth-dropout`, `sage_clr`,
  `crosspass_r16`; `OpenThoughts-114k` `dup_frac=0.998` audit), verified `538`
  keys / `0` non-finite deltas across 5 DiLoCo branches (`19.41 dB` real-ckpt
  MXFP4 SQNR), probed GB10 `sm_121` NVFP4 (`nvfp4_available=false`), logged
  Stage-2 `79.43 GiB` OOM memory gate, and indexed all 2026-12-12 reports in
  `docs/reports/README.md`.
- **Systems & precision audits**: Identified BF16 RMSNorm AdamW update freeze
  (`87,168/87,168` weights stuck at `1.0` across steps `14,000–15,500`,
  remediated via FP32 `--adam-master`), `xHC` lane 2/3 bitwise collapse
  (`7,104/7,104` outputs), block-15 `RMS ≈ 1,341` BF16 visibility scaling,
  and verified hierarchical 23→28 upcycling (`0` flips across `201.3M` BF16
  logits) plus `ChunkGDN` remainder parity (`T=44`, `1.9e-6` max diff).
- **Inference & falsification**: Conditional-28 `ValueReadout` (`112` bytes,
  `0` extra key cache) passed all 4 locked checks (`−1.74%` PPL on `65,536`
  targets, `−2.06%` post-restart). `TRACE_PLAN` falsified the `ordered`
  two-pointer selector (`0/6` criteria passed; `single`/`relative` won across
  4,032 prompts).

## 2026-12-09

- Removed the standalone trading package, generic utility examples, and
  unused frontend starter assets.
- Updated [Aurelius-Zero campaign status](docs/reports/PROGRESS-2026-12-09.md)
  through 540.9M Stage-1 tokens and documented the checkpoint parameter count.
- Recorded the Atlantic-CC mixture comparisons, architecture canary results,
  and the scope of the local DiLoCo validation.

## 2026-12-07

- **Documentation**: Refreshed README status to 2026-12-07 and added
  `docs/reports/PROGRESS-2026-12-07.md` (indexed in `docs/reports/README.md`).
- **Campaign (`Aurelius-Zero-4B-A1B`)**: Documented the from-scratch 4B-total /
  ~1B-active hybrid GDN+RoPE looped MoE pretraining campaign (Stage-1 Leg 1A
  100M tokens complete, Leg 1B active past 184.7M tokens) and the Dec 6–7
  canary matrix (including `NaN` divergence boundaries and raw-FIM nulls).
- **Post-release (`Aurelius-9B`)**: Recorded P1 v3 length-balanced KD closure
  (`+0.77 pp` Mean4) and P3 RLVR from-base pass (`+4.77 pp` Mean4, `n=840`).

## 2026-12-02

- **Documentation**: README status refreshed to 2026-12-02. Added
  `docs/reports/PROGRESS-2026-12-02.md` (compiled from the lab's Claude, Codex, and
  Gemini session records) and indexed it.
- **Research**: the SISA pre-registered follow-up passed on two model families; a
  thinking-budget study on the public 9B showed no accuracy loss at reduced token
  use; a BF16 merge audit found most low-magnitude LoRA updates round back to the
  base weights. The post-release distillation pilot is still under evaluation, and
  no claim is made for it.
- **Repository**: the open Dependabot backlog is now 148 alerts (was 125).
- **Tests**: stabilized two timing-flaky tests that failed scheduled CI on
  2026-11-27 and 2026-12-01. `test_run_count_increments` now polls with a 5 s
  deadline instead of a fixed 0.2 s sleep. The default limit for
  `test_massive_append_performance` is now 60 s (was 10 s), and
  `SDB_APPEND_MAX_SECONDS` still overrides it.

## 2026-11-17

- **Documentation**: README reorganized around project direction, stable status
  anchors, and a verified badge set (the broken CodeQL badge path is fixed).
  Added `docs/reports/PROGRESS-2026-11-17.md` and indexed it in the reports index.
- **Public model state**: [Aurelien33/Aurelius-9B](https://huggingface.co/Aurelien33/Aurelius-9B)
  is public and non-gated (merged bf16, Apache-2.0). The public card claims an
  observed-loss screen only. No accuracy-gain, general-capability, or
  safety-certification claim is made.

## 2026-10-10

- **Repository health — CI/CD pipelines restored**:
  - `deployment/Dockerfile`: COPY line listed 8 paths deleted by the 09-16 refactor (`optional-skills/`, `environments/`, six `scripts/*.py` files), breaking the CD + deploy docker builds since 2026-09-16 (`/scripts/aurelius_constants.py`: not found). Now copies only the 10 existing paths.
  - `deployment/frontend.Dockerfile`: added `python3 make g++` to the Alpine builder — `better-sqlite3` (middle workspace) compiles from source via node-gyp, which needs the toolchain that node:22-alpine lacks.
  - `middle/Dockerfile`: added `python3` alongside `build-base` (same node-gyp requirement).
  - `Cargo.lock`: rustls 0.23.40 → 0.23.45 + rustls-webpki 0.103.13 → 0.103.15 (RUSTSEC-2026-0285, TLS 1.3 handshake across encryption-level boundaries) — fixes the rust.yml security audit, red since 2026-10-01. Verified locally: cargo audit exits 0, zero vulnerabilities.
- **Repository organization**: `docs/reports/README.md` index for the 11 point-in-time research reports; pyproject description refreshed to the current 9B Qwen3.5-9B flagship.

## 2026-09-06

- **Repository hygiene**: username rename S3nna13 → Aurelien033 propagated to all references (README, CODEOWNERS, CONTRIBUTING, ROADMAP, notebooks, runbooks, env files); restores Dependabot assignee resolution.
- **Research status**: README updated to the Aurelius-9B release campaign (active flagship); prior 2026-08-04 frontier package kept for provenance.
- **ring1-tranche5**: PR #225 — gateway auth hardening, resilience/observability/training updates, code-review findings + retrospective, new tests.


### Added
- **Unified sampling processors**: centralized temperature, top-p, and repetition handling in `src/inference/logit_processors.py` and `src/model/logits_processor.py`. Eliminates duplicate logic across inference modules.
- **Dynamic MoE router** (`src/model/dynamic_moe.py`): learnable per-expert temperature + EMA load-balancing bias for improved expert utilisation during training.
- **Memory-mapped dataset** (`src/data/memory_mapped_dataset.py`): streaming token shards without full RAM load; integrates with DataLoader.
- **Production FastAPI inference server** (`gateway/aurelius_api.py`): OpenAI-compatible `/v1/chat/completions` endpoint, WebSocket `/ws`, Prometheus `/metrics`, and automatic engine loading via `gateway.engine_loader`. Suitable for cloud/container deployment.
- **Docker and release automation**: multi-stage `Dockerfile`, `docker-compose.yml` (GPU-enabled), and GitHub Actions workflow for PyPI trusted publishing.

### Changed
- Tokeniser vocabulary size aligned to 8 192 (was 128 000) to match training shards.
- Checkpoint loading prefers `model.safetensors` directories with legacy `.pt` fallback and deprecation warning.
- All CLI scripts (`scripts/*.py`) now use `argparse` with no hardcoded absolute paths.

### Fixed
- CPU‑device mismatch: `last_moe_aux_loss` buffer now registered correctly via `register_buffer` and device‑safe assignment.
- Missing imports/aliases in mosaic harness (ModelAdapter, JudgeLLM, etc.).
- Circular‑import risk in `tests/eval/test_semantic_entropy.py` — resolved.
- Multiple Ruff/lint issues (import ordering, line length) across touched modules.

## [Unreleased]
## [2026-05-13] — Hardening & Production Readiness

### Added
- **Gateway security hardening**: security headers (CSP, HSTS, X-Frame, X-Content-Type), host allow-listing (`AURELIUS_ALLOWED_HOSTS`), per-IP rate limiting (`AURELIUS_RATE_LIMIT`, `AURELIUS_RATE_WINDOW`), request size limits (1 MiB normal, 10 MiB streaming).
- **Request tracing**: `X-Request-ID` header injected by middleware for end-to-end correlation.
- **Robust error handling**: clean HTTP error responses without stack traces; explicit 413/429/400 handlers.

### Changed
- **Dynamic MoE routing** fully integrated into `MoERouter` (removed separate `DynamicMoERouter` wrapper). Supports learnable per-expert temperature and EMA load‑bias.
- **Centralized logit processing**: `UnifiedLogitsProcessor` consolidates temperature, top‑p, repetition penalty; migrated `speculative_rejection.py` to use unified API.
- Checkpoint loading prefers `safetensors` with automatic `.pt` fallback + deprecation warning.
- Tokenizer vocab default corrected to 8 192 across configuration and tests.

### Fixed
- `SparseMoELayer` now consumes `RouterOutput` correctly; backward‑compatible tuple unpacking restored.
- `TopKRouter` accepts legacy `capacity_factor` (ignored) and `load_balance_alpha` for compatibility with ReMoDE.
- Removed hardcoded absolute paths from all CLI data-generation scripts; full `argparse` CLI now available.
- CPU‑device bug in `last_moe_aux_loss` buffer handling (now safely `.copy_()` with `.to(device)`).



### Security
- **CRITICAL** Fix sandbox escape via `object.__subclasses__()` in three
  in-process execution modules (`sandbox_executor.py`, `code_execution.py`,
  `code_eval.py`).
- Add SSRF IP blocklist to `http_backend.py` (blocks private/reserved IPs).
- Change `DEFAULT_AUTH_MIDDLEWARE` to `require_auth=True` (fail-closed).
- Harden `shell_tool.py`: replace `shell=True` + denylist with `shell=False`
  + `shlex.split()` + explicit allow-list.

### Fixed
- CLI tokenizer bug: `_load_generate_fn` now attempts to load a real
  `AureliusTokenizer` before falling back to byte-tokenizer.
- Add `max_seq_len` guard to `generate()` and `generate_stream()` in
  `transformer.py` to prevent RoPE buffer OOB crashes.
- Fix `get_workstream(..., missing_ok=False)` to actually raise when missing.
- Add file-locking to `session_manager.py` JSON persistence.
- Save/load Muon optimizer state in training checkpoints.
- Map `use_zclip`, `zclip_z_threshold`, `zclip_ema_alpha` in
  `TrainConfig.from_yaml()`.

### CI/CD
- Rewrite GitHub Actions workflow: Python 3.12/3.13 matrix, full pytest run,
  ruff lint+format, Bandit security scan, pip-audit.
- Add `cycle/*`, `sec/*`, `feat/*`, `deploy/*` to CI trigger branches.

### Added
- `CONTRIBUTING.md`, `CHANGELOG.md`, `.dockerignore`.
- **Task Scheduler** (`agent/task_scheduler.py`): cron/interval/delayed job scheduling with thread-safe management.  
- **Pipeline Processor** (`aurelius_cli/pipeline_processor.py`): fluent ETL-style data transformation pipeline.  
- **Pipeline CLI** (`aurelius_cli/pipeline_commands.py`): `aurelius pipeline` command for streaming JSONL filter/map/sort/head/tail/dedup with expression language.  
- **SRE Metrics** (`src/monitoring/sre_metrics.py`): golden-signals metrics collector (latency, errors, traffic, saturation).  
- **CLI integration** (`aurelius_cli/scheduler_commands.py`): `aurelius schedule cron|interval|once -- <shell cmd>` commands.  
- **Metrics CLI** (`aurelius_cli/metrics_commands.py`): `aurelius metrics demo` synthetic workload reporter with `--requests`, `--error-rate`, `--latency-mean`, `--latency-std`, `--json` output options.  
- **Examples** (`examples/`): runnable scripts showcasing the new utilities (scheduler, pipeline, sre metrics).  
+ Examples: `sre_metrics_demo.py` added.  
- Tests added: 59 task_scheduler, 9 pipeline_processor, 10 sre_metrics, 5 scheduler_commands, 6 metrics_commands.  
- README updated with Developer Utilities section and CLI examples.

## Cycle 200 — 2026-04-25

- `abductive_reasoner.py` + `analogy_engine.py` (reasoning)
- `memory_retrieval_reranker.py` + `memory_fusion.py` (memory)
- Integration test fixes for `FeatureFlagRegistry` API

## Cycle 199 — 2026-04-24

- `tgi_backend_adapter.py` + `context_quality_scorer.py`
- `video_frame_sampler.py` + `query_intent_classifier.py`
- `accessibility_announcer.py`
- 157 new tests

## Cycle 139-sec — 2026-04-18

- Security gate: closed AUR-SEC-2026-0001 through 0027
- `weights_only=True` on all `torch.load()` calls
- Path-traversal hardening in `FileConversationStore`
- ReDoS-bounded regexes
- Canary pipeline, safe archive extractor, HMAC auth middleware
## Cycle 140-sec — 2026-05-03

- Fixed malformed f‑strings and missing quotes in `distributed.py`.
- Re‑indented `_require_auth` in `src/serving/aurelius_server.py`.
- Hardened checkpoint loading (`GradScaler` ctor) in `train_7b.py`.
- Fixed KV‑cache eviction shape mismatch.
- Updated all production `torch.load(..., weights_only=True)` calls, including `generate_jsonl.py`.
- Added pre‑commit hook to forbid `weights_only=False` outside tests.
- Added CI step to run pre‑commit checks.
- Added benchmark scripts for KV‑cache eviction and GradScaler performance.
