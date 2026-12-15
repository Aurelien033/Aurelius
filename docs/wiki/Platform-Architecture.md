# Platform Architecture

Aurelius separates the **research program** (testing which mechanisms actually help) from the **engineering platform** (making those mechanisms runnable, observable, and safe).

## Repository Layout

| Layer | Location | Role |
|---|---|---|
| **Aurelius-Zero** | `aurelius_zero/` | 4B-A1B looped hybrid MoE pretraining (`train_4b_a1b.py`), Stage-2 legs (`run_stage2_1b_leg.sh`), upcycling (`upcycle_zero_to_4b.py`), evals (`eval_zero_checkpoint.py`) |
| **Python Core** | `src/` | Model, training, inference, alignment (`GRPO`/`DPO`/`PPO`/`SimPO`), `UnifiedLogitsProcessor`, `MemoryMappedDataset` |
| **Agent** | `agent/` | ReAct agent loop, sandboxed tool execution, `task_scheduler.py` |
| **Gateway** | `gateway/` | OpenAI-compatible FastAPI server (`aurelius_api.py`), WebSocket, Prometheus metrics, `engine_loader` |
| **CLI** | `aurelius_cli/` | Interactive chat, pipeline ETL (`aurelius pipeline`), scheduler, SRE metrics |
| **Rust Engine** | `crates/`, `rust_memory/` | Tokenization, search, vector similarity, sessions, CI-covered memory subsystem |
| **Node BFF** | `middle/` | Auth, rate limiting, WebSocket, SSE, cron |
| **Frontend** | `frontend/` | Mission Control dashboard (React 19 + TypeScript) |
| **Research & Ops** | `paper/`, `release/`, `verification/`, `training_data/`, `docs/`, `configs/`, `scripts/`, `deployment/` | LaTeX paper + `CLAIMS_LEDGER.md`, release manifests, ring-gate scripts, Docker + compose, CI/CD |

## Serving & API Endpoints

- `POST /v1/chat/completions` (OpenAI-compatible)
- `GET /v1/models`
- `GET /health` (liveness) & `GET /health/ready` (readiness)
- `GET /metrics` (Prometheus)
- `WebSocket /ws`

## Security Hardening & Resilience

- **Auth & Network**: Fail-closed `DEFAULT_AUTH_MIDDLEWARE` (`require_auth=True`), host allow-listing (`AURELIUS_ALLOWED_HOSTS`), SSRF IP blocklist in `http_backend.py`, per-IP rate limiting, `X-Request-ID` tracing, `1 MiB` / `10 MiB` request size limits, security headers (CSP, HSTS, X-Frame).
- **Execution & Deserialization**: Sandbox escape fixes (`object.__subclasses__()` blocked), `shell=False` + `shlex.split()` + allow-list in `shell_tool.py`, `weights_only=True` enforced across all production `torch.load()` calls (pre-commit gated), `safetensors` preferred over `.pt`.
- **Resilience Primitives**: Circuit breaker, bulkhead, retry, rate limiting, and 14-guardrail safety system.

## CI/CD Gates

- **Python**: `pytest` (Python 3.12 + 3.13), `ruff` lint & format, `py_compile`, `bandit` (baseline-gated), `pip-audit`.
- **Rust**: `cargo test`, `cargo audit` (`rustls 0.23.45` / `RUSTSEC-2026-0285` clean).
- **Frontend & Node BFF**: Vitest, typecheck, lint.
- **Security**: CodeQL and DevSkim scanning.
