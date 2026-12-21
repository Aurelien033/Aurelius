# Timeline and History

Complete chronological record of the Aurelius platform and research program from April 2026 through `2026-12-20`.

## 2026-04 — Security Foundations & Reasoning/Memory Cycles
- **2026-04-18 (`Cycle 139-sec`)**: Closed security findings `AUR-SEC-2026-0001` through `0027`; enforced `weights_only=True` on `torch.load()`, path-traversal hardening in `FileConversationStore`, ReDoS-bounded regexes, safe archive extractor, and HMAC auth middleware.
- **2026-04-24 (`Cycle 199`)**: Added `tgi_backend_adapter.py`, `context_quality_scorer.py`, `video_frame_sampler.py`, `query_intent_classifier.py`, `accessibility_announcer.py`, and 157 new tests.
- **2026-04-25 (`Cycle 200`)**: Added `abductive_reasoner.py`, `analogy_engine.py`, `memory_retrieval_reranker.py`, `memory_fusion.py`, and `FeatureFlagRegistry` integration fixes.

## 2026-05 — Hardening, AMC & Memory Subsystems
- **2026-05-03 (`Cycle 140-sec`)**: Fixed `distributed.py` formatting, `_require_auth` in `aurelius_server.py`, `GradScaler` in `train_7b.py`, KV-cache eviction shape mismatch, and added pre-commit hook forbidding `weights_only=False` outside tests.
- **2026-05-13**: Production gateway hardening (CSP/HSTS/X-Frame headers, host allow-listing, per-IP rate limiting, `X-Request-ID`, `413/429/400` handlers), unified `MoERouter` + `UnifiedLogitsProcessor`, `safetensors` preference, and sandbox-escape / SSRF / `shell=False` security fixes.
- **2026-05-17 to 2026-05-27**: Attention-Memory Cache (**AMC**) 3-tier memory (`Mamba-2/SSM` Tier-1, `SDB` fail-closed Tier-2, constitutional Tier-3), **CascadeBank** & **DreamBank** traceability, and `6/6` adversarial security probes (`T29`).

## 2026-08 — Prior Frontier Packages (Provenance)
- **2026-08**: Developed **SISA** (Self-Indexed Sparse Attention), **AEX-KV** (bit-exact KV compression codec), **MoK** (Mixture of Kittens), and the adoption matrix.

## 2026-09 — Repo Simplification, E1–E10 & AIE v1
- **2026-09-06**: Username migration (`S3nna13 → Aurelien033`), `ring1-tranche5` (PR #225) gateway auth & resilience updates.
- **2026-09-16**: Repo-wide simplification (`-41.4%` LOC) with gates green; Dependabot alerts reduced `34 → 2`.
- **2026-09**: **E1–E10 falsification series** uncovered GDN `α` range capping memory at `2–3` tokens (`100% vs 2.3%` recall at delay 17 after fix); **9B hybrid code audit** fixed 10 bugs; **AIE v1** (evidence-gated closed-loop optimizer); **Self-improvement pilot** showed Rejection-SFT stayed within noise while **GRPO RLVR** yielded `+2.4pp pass@1 / +6.0pp pass@8`.

## 2026-10 — CI/CD Restoration & Release Engineering
- **2026-10-10**: Restored `deployment/Dockerfile`, `middle/Dockerfile`, `deployment/frontend.Dockerfile`, and `Cargo.lock` (`rustls 0.23.45`, `RUSTSEC-2026-0285` fixed); fixed Apache-2.0 release format (`bf16 safetensors` + optional `GGUF Q8_0` / LoRA).
- **2026-10-20**: Completed BF16 release build and serving load smoke.

## 2026-11 — Aurelius-9B Public Launch & SISA Replication
- **2026-11-08**: Released [Aurelien33/Aurelius-9B](https://huggingface.co/Aurelien33/Aurelius-9B) publicly (non-gated, Apache-2.0, observed-loss screen).
- **2026-11-16/17**: Assembled SISA arXiv package; drafted near-misses / instrument-fragility paper; reorganized `README.md`.
- **2026-11-25/29**: **SISA follow-up** with margin-based admission **passed** on Qwen (`24/32` benefit, `0` harm) and **replicated** on Mistral-7B (`24` benefit, `0` harm).
- **2026-11-28**: **Thinking-budget study** on 9B (`0.66×` and `0.76×` tokens with no accuracy loss); **BF16 merge audit** (`81%` of low-magnitude LoRA weights round back to base); weight-shared looped layer prototype.
- **2026-11-30**: Distillation pilot attempt 1 stopped (exposure bias / stop-token suppression).

## 2026-12 — Post-Training Closure & Aurelius-Zero-4B-A1B Pretraining
- **2026-12-02/05**: Distillation v3 (`+0.77 pp` Mean4, `0` real drops); **P3 RLVR from-base** passed (`+4.77 pp` Mean4, `n=840`); `AUR-VER-02` verifier (`0/10` false accepts).
- **2026-12-05/07**: Launched **Aurelius-Zero-4B-A1B** from-scratch pretraining on GB10 (`Leg 1A` `100M` tokens complete; `Leg 1B` active past `184.7M`); locked canary matrix (`WSD linear`, `32k` vocab, `RoPE 500k`, `muon_mom=0.90`, `15%` sentinel FIM).
- **2026-12-09**: `Leg 1B` completed (`300M`), `Leg 1C` reached `540.9M` tokens (`val_loss = 2.4418`).
- **2026-12-12**: `Leg 1D` completed (`1.000B` tokens, `2,219.1 tok/s`); `Leg 1E` active past `1.04B`; systems/precision audits (BF16 RMSNorm freeze, xHC collapse, block-15 `RMS ≈ 1,341`, `23→28` upcycle `0/201.3M` flips, `ChunkGDN` parity); 112-byte Conditional-28 ValueReadout (`-1.74% / -2.06%` PPL); `TRACE_PLAN` falsified (`0/6`); 18-pilot sweep + 5-branch DiLoCo pre-merge.
- **2026-12-13**: `10×` Frontier Dossier & real `ckpt_step_017500` audits (Muon kurtosis `2.438`, `K=1→2` NLL `4.8723→4.3845`); `Leg 1E` passed step `18,000` (`val_loss = 2.2136`).
- **2026-12-15**: Stage-2 v3 shards (`7B stable` + `3B anneal`) completed; Tier 0/1 equations + Thinking Machines Lab Wave-1 (`CO-CPAR`, `SSBR`, `EED-WD`) implemented and CPU-verified; `ckpt_step_022000` CPU eval & audits; Kaggle `acct2` Self-OPD/LoRA pilot (`p1: 1.3156→1.1665`); **Stage-1 Leg 1E** completed at `22,889` (`1.500B` tokens) and **Leg 1F** live past `22,900` (**`val_loss = 2.1655`**, **`2,386.3 tok/s`**).
- **2026-12-16**: `kaggle_stage2_combo_a1` locked `full_locked_stage2_combo` (`-0.0778` nats on `p2`); `muon_lr=0.015` swept all 4 passes; `serve_zero_spec.py` achieved `1.541×` CUDA BF16 speedup; `BatchedLoRAExperts` (`r=1`) and `AZR-Lite` ready.
- **2026-12-17/18**: **Stage-1 completed** at step `30,518` (`2.000B` tokens, `eval_ckpt_final_030518.json` `val_loss_p2 = 2.8329`); Stage-1 upcycled `23 → 28` experts (`4.086B`). Launched **Stage-2 Leg 1** (`2,461–2,604 tok/s`, step-750 `val_loss = 2.2635`), fixed Step-824 consecutive-EOS Triton `gridY` overflow (`_build_doc_metadata` + `--ckpt-every 500`), and relaunched Leg 1 (`PID 3559626`). Completed Blackwell `sm_121` FP8/NVFP4 canary (`recommend_enable_fp8=false`, raw `NVFP4 2.35×`), Knapsack-DP checkpointing (`+729.7 ms/mb` at `4096`), GDN `seq_len=2048/4096/8192` audit (`all_finite=true`), **19/20 Kaggle foundry pilots** (`spinor_gdn` `s3_word_acc = 0.3607 vs 0.2076`; `ctm_sync_matched` running on `acct2`), and Colab `V5E1` sweeps (`stochastic_k123` `-1.1513` nats at `p6`, `switch_0.50` won `p3..p6`). Promoted gated `--pc-cbxhc` (`pass_idx < 2`) + `--relph-symploop` + `--allow-optin-graft` for Legs 5–8; disabled `--gqa-log-scaling-alpha` (`0.0`); patched `train_stage3_rlvr.py` with non-negative Schulman `k3` KL.
- **2026-12-19**: Completed `/goal` 48-hour global frontier audit (`verify_48h_discoveries_20261219.json`), **7-scout + adversarial-audit deep-dive across 28+ global AI labs** (`GLOBAL_AI_LABS_FORENSIC_DEEP_DIVE_20261219.md`), and **13 alternative-paradigm lab synthesis** (`FRONTIER_SYNTHESIS_AND_APPLIED_UPGRADES_20261219.md`). Created zero-drop `ckpt_config_utils.py` (`794/794` keys on `ckpt_step_002500`), ran live CPU forensics (`xHC` `20.96×` blk 1→19 CM growth, `1.569` unique experts/8-tok = `1.012×` B8/B1 BW ratio, fixed **`128×/2048×`** OPD `batchmean` bug), upgraded `eval_ladder.py`, `serve_zero_spec.py` (full Stage-2/Leg-5 `ZeroStateCache` + `BlockDiffusionDrafter` + combined bench), `train_stage3_opd.py` (`Decoupled Top-64 KL + Zamba2 per-pass LoRA + act-ckpt`), and `train_stage3_rlvr.py` (`170/170` chained, `old_vs_cur_logp_diff = 9.5e-07`, batched `ZeroStateCache`, `GSPO+CISPO+TAR`). Added `6` new JAX `V5E1` TPU suites (`offload_queue.json`). Pushed **`d0508b4`**.
- **2026-12-20**: Stage-2 Leg 1 (`PID 3559626`) hit **new record `val_loss = 2.1405`** at step `6,250` (`6,307 / 15,259`, `413.34M` Stage-2 tok / `2.413B` active model tok, `71.79 GiB` peak). Added free Colab `T4`/`V5E1` dual-pool fallback in `offload_pipeline.py`; completed **`32/32` Kaggle GPU** and **`4/4` Colab free `T4`** runs. Confirmed **`Arcee SMEBU`** (`-0.0992` nats, `3.4×` lower variance), frozen-ref **`GSPO+CISPO+TAR`** (`-1.3561` nats vs GRPO, `+7.4%` reward), **`Zamba2` + Top-64 reverse KL** (`--opd-reverse` promoted to Stage-3A), **Apple hook coactivation** (`-0.0351` nats, `-7.1%` expert fetches), and **`h_final` `BD-DSpark`** (`0.562` prefix accepted/8, lossless parity). Pushed **`2194b29`**.
