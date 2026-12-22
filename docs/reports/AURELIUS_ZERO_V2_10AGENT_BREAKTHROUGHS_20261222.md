# Aurelius-Zero-4B-A1B: 10-Agent v2 Breakthroughs & Wave-A Deployment (2026-12-22)

**Result:** Ten read-only `cpu-scientist` subagents built upon and substantially improved every Phase-1 finding (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `< 250 MB` RAM). **Wave A** (all safe non-Leg-1 files: TPU foundry pre-launch fix, exact lossless Two-Stage Cascade speculative serving, Stage-3A/3B/AZR v2, `eval_ladder.py` v2, `ckpt_config_utils.py`, and atomic `flock` dispatcher) is applied and verified today without touching live GB10 Stage-2 Leg 1 (`PID 3559626`). **Wave B** (`train_4b_a1b.py` + `run_stage2_1b_leg.sh` + 6-gate 20-step resume canary) is fully specified for the Leg 1 -> Leg 2 transition (`PHASE2_LEG2_READY.gate`).

---

## 1. Cross-Agent Breakthroughs & Falsifications (Headline Summary)

| Subsystem | Prior v1 Proposal / Hypothesis | 10-Agent v2 Finding / Falsification | Measured CPU / Forensic Proof | Status |
|---|---|---|---|---|
| **Polar Express** (`3dc35026`) | Cached Power-Iter (`1.02*sigma_hat`) | **FALSIFIED** (`62` NaNs past `x0=1.0110` cliff). Replaced with **zero-state exact Schatten-8 `PE-Mixed-5-S8`** | `0` extra GEMMs, `0.0038%` FLOPs, `0` NaNs; `FrobErr 0.5028 -> 0.2873`, `<Q,Qe>/r 0.6911 -> 0.8832` | Wave B spec ready |
| **NorMuon + Splits** (`95e7b821`, `d95e63d6`) | Per-expert Frob + `0.995/0.005` EMA median | Uncovered **`ids == sp[r]` sibling starvation** (`39/100` Pass-0 dead), **`41/100` `sp=-1` slots**, IEEE-754 **`0.995*inf == inf`**, and **`37x-57x` 2D sparse-row crush**. Replaced with **`NorMuon-v2 (r_cap=2.0)` + Robbins-Monro Quantile `split_cut` + Parent Re-Anchoring** | Wakeup shock `16.6x` lower (`+0.0679 -> +0.0041`), `25/25` children alive, `blk13.v_proj` max row LR `64.93x -> 1.70x` (`38.2x` safer) | Wave B spec ready |
| **MoE Routing & Coact** (`d95e63d6`) | Uniform `1/23` `SMEBU` + external forward hook | Found **6-way split parents pinned at `router_bias=-0.956`** (`1/23` vs fair `6/28`) & hook defeating `act_ckpt` (`3x` pinned tensors). Replaced with **Capacity-Weighted Relative-Error `SMEBU` + In-Forward Doc-Masked Coactivation** | Load CV `-34.9%`, `sp/unsp` `0.158 -> 1.004` on 6-way, `16x-20x` lower bias variance, `0.00e+00` `act_ckpt` parity | Wave B spec ready |
| **Loop-Core & TBPTD** (`6fb5b6f0`) | Learned `gamma` TBPTD + raw `RelPH` | Found **`RelPH` 99.7% frozen at 4B scale** (`||v||=1.38` vs `500`), **`gamma=1.0` cancels Prelude grad**, **`pass_emb[1]` WD decay**, stale Stage-1 `routers[1]`. Replaced with **Joint-Frobenius Norm-Matched TBPTD (`35% K=1 + 65% TBPTD-K2`, linear `alpha` ramp) + Scale-Invariant `RelPH`** | Beats Full `K=2` on `K=1` (`2.6734` vs `2.6929`) & `K=2` (`2.6730` vs `2.6748`), `1.00x` vs `36.61x` `K=6` norm ratio, `1.65x` faster, `-48.5%` saved elements | Wave B spec ready |
| **Core Collapse (B3)** (`3dc35026`, `95e7b821`) | Unexplained `sigma_max` drop `21.7 -> 2.7` | Exact causal match `< 0.7%`: global `manifold_muon_core_cap=12.0` + `adaptive_ssbr` floor `0.25` + `muon_wd=0.005` + 2D `NorMuon` crush. Fixed with **Rank-1 Top-Mode Cap + Soft Floor `[5, 12]` + Deadzone Frob-Preserving SSBR (`0.55`) + `core_muon_wd_mult=0.25`** | `0.000%` bulk crush; restores `blk6` `s_max` cleanly toward `[5, 12]` | Wave B spec ready |
| **Long-Context Legs 5-8** (`1b3ce27b`) | Uniform `0.999` clamp + `--rho1-keep-frac 0.65` | Found `v1` write scale drops `d=64` recall `3.7x`, `gdn2` `u_t=1.95` inflates `||S||=21.55`, `rho1=0.65` allocates **`8.00 GiB`** FP32 logits. Fixed with **Damping-Aware Multi-Scale `ChunkGDN` + Zero-Shock Per-Head `GQA` + Liger `reduction="none"` Soft Excess Loss + `0.225` `1-sqrt(p)` WSD** | 2K MQAR `0.209 -> 0.984`, stress `max||S||` `21.55 -> 6.46`, `8.00 -> 0.25 GiB` head VRAM, `3.7x` lower final LR noise | Wave B spec ready |
| **Speculative Serving** (`8b679b71`) | Uncached greedy `BD-DSpark` + algebraic rollback | Proved `BoundedGDNJournal` explodes (`29,580.0` at `decay=0.01`) & naive Stage-1 reject is biased (`TV=0.216`). Built **Theorem 2 POVD Two-Stage Cascade + Single-Anchor `CacheTransaction`** + fixed 3 live parity bugs | Greedy `tok_equal=True`, `max_logit_diff=2.38e-7`; stochastic `T=0.8` `chi2 p=0.195/0.645`; `2.17x` INT4 `B=1` (`771.6 tok/s`) | **Deployed (Wave A)** |
| **Stage-3A / 3B / AZR** (`0cc3cabc`) | Phase-1 RLVR snapshot + 3 epochs | Caught **fatal `act_ckpt` + `PassAwareLoRALinear` `CheckpointError`**, **disconnected AZR `spec`**, **sandbox escapes**, **`19.1%` duplicates**, **`340x` TAR amplification**, **`k3` deadzone** | **`7.90x` RLVR VRAM cut**, `0.0000` post-EOS grad, `-0.0885` nats entropy-gated OPD, `0` dups / `6` exploits blocked on `5,000` AZR episodes | **Deployed (Wave A)** |
| **GB10 Throughput & Ckpt** (`2bcd4919`) | Step-5,334 `torch._dynamo` hypothesis | **FALSIFIED**: Dynamo fired at **step 250**. True Step-5,334 cause is **RDP NVENC + Firefox + CPU contention** (`r = -0.8191`, `429` `sar` windows). Real Dynamo bug is **`xHCSinkhorn.write` `einsum`**. Found **`204 GiB`** mid-leg ckpt leak | `torch.matmul` yields `0` steady-state recompiles; atomic `_recover_orphan_ckpt_dirs` + `_prune_step_ckpts` | `eval_ladder.py` v2 **Deployed (Wave A)**; rest Wave B |
| **TPU Pre-Launch Audit** (`28c1ee92`) | Tonight's 4 queued TPU jobs | Caught **CRITICAL `smebu_router_balancing` fake-load bug** (raw `emb`, `57.9x` too small -> `99.8%` no-op!), `opd` `540s` cutoff risk, `n_vb=4` high variance | Fixed with `has_aux=True` real `avg_loads`, `n_vb=32`, `budget_s=900`, plus added **`pe_mixed5_s8_vs_frob`** & **`huginn_tbptd_v2_vs_full_k2`** | **Deployed (Wave A)** |
| **Red-Team Audit** (`6d679219`) | Phase-1 integration | Confirmed `0` false positives on real `ckpt_step_011500` (`794/794` keys). Caught `ckpt_config_utils.py` `attn_sinks`/`val_res_branch` typos, non-atomic `queue.json`, missing `stage3b-rlvr` `depends_on` | All P0/P1 Wave-A items fixed + `flock` atomic queue updates + 6-gate canary spec | **Deployed (Wave A)** |

---

## 2. Wave-A Changes Applied & Verified Today (Zero Risk to Live Leg 1)

1. **`colab_tpu_foundry.py`**: Fixed `smebu_router_balancing` to update biases from real `block_fwd` `avg_loads` via `jax.value_and_grad(..., has_aux=True)` (logging `router_ent`, `router_max_skew`, `rb_var`); raised eval batches `n_vb: 4 -> 32` (`2.83x` lower SE); added zero-state `PE-Mixed-5-S8` (`s8_orth=True`) and `tbptd_joint_nm_ramp`; fixed JAX dict-key `qk_clip_cap` match (`"['q']" in ps`).
2. **`offload_queue.json`**: Set `budget_s: 900` on `colab_tpu_opd_topk_self_distill_pretrain`; appended next-wave TPU suites `colab_tpu_pe_mixed5_s8_vs_frob` and `colab_tpu_huginn_tbptd_v2_vs_full_k2`.
3. **`offload_pipeline.py`**: Fixed `parse_colab_usage` error return `(0.0, 1)` (prevents double-launch), added `ConnectionClosed`/`Runtime disconnected`/`broken pipe` transient requeues, and removed extra `+10.0s` cooldown that skipped every second 5-min probe tick.
4. **`serve_zero_spec.py`**: Fixed `act_ckpt` + `PassAwareLoRALinear` `CheckpointError` (`_set_pass_lora_ctx` inside `_run_blk`), ported missing `relph_symploop` into `forward_logits`, added `qk_l2_clip_threshold`, `gqa_log_scaling_alpha`, and `use_value_norm_no_gamma` into `_attn_step_cached`, matched CPU/CUDA `gdn2`/`spinor` order, implemented `CacheTransaction` (single-anchor replay), `forward_stage1_memo`/`forward_stage2_from_memo`, Theorem 2 POVD `cascade_pm_ssd_generate` (greedy + stochastic), `single_ckpt_pm_ssd_generate` (Mode 2), and `optimal_gamma_moe_roofline`.
5. **`azr_selfplay_loop.py`**: Persisted `spec` + `difficulty` on all rows; added `hidden_tests` for `induction`; built 3-layer defense-in-depth sandbox (`AST` guard + `RLIMIT_AS/FSIZE/NPROC/CPU` + exact-type external harness); added balanced-brace `verify_math_boxed`; deduplicated and round-robin interleaved all 4 families across 3 difficulty tiers (`0` duplicates across `5,000` episodes).
6. **`train_stage3_opd.py`**: Added log-space exact-partition `union_topk_skewed_kl` (`skewed_rkl`, `jsd`, `rkl`, `fkl`), `compute_opd_gate` (entropy-reduction + teacher-advantage gate), split Pass-3 -> Pass-1 backward, cosine LR warmup schedule, and metadata-tagged `save_lora_adapter` / `infer_lora_config_from_adapter`.
7. **`train_stage3_rlvr.py`**: Upgraded to `dr_grpo` advantages, C1-smooth `huberized_k3_kl`, `trust_gated_gspo_cispo_loss` (Dual-Clip + outer trust gate), exact EOS completion masking, per-rollout gradient accumulation (`7.90x` VRAM cut), DAPO dynamic sampling + EoC priority queue, inner-epoch KL early-stop (`target_kl=0.05`), strict 100% `--init-adapter` load + auto-config, `_restore_fp32_router_buffers` after `bfloat16()`, `m.eval()` during `ref_logps`, and fixed `.B`/`_B` smoke perturbation.
8. **`ckpt_config_utils.py`**: Fixed `_strip_orig_mod` leading prefix, `attn_sink`/`attn_value_residual` field typos, `topk1_ste=True` inference for `23/28` Stage-2 layout, and sibling `meta.json` `model_cfg` overlay.
9. **`eval_ladder.py`**: Fixed `eval_expert_coactivation` (post-mix `softmax + router_bias` forward hook), added `agree_p1_p2`/`p1_p3`/`p2_p3` and `kl_p3_p1`/`p3_p2`, added `eval_moe_router_health` (`split_cut` active frac + `routers[0]/[1]` cosine/rel L2), and added core `sigma_max` stats to `eval_geometry`.
10. **`dispatcher.sh` & `queue.json`**: Wrapped `pop()`/`requeue()` queue writes with `fcntl.flock` + atomic `tmp + os.replace`, and added `"depends_on": ".../stage3_opd/adapter_r16_e1.safetensors"` to `gb10-zero-stage3b-rlvr`.

---

## 3. Operational Note for Live Leg 1 Today (Zero Restart Required)

- Closing idle GPU-rendering Firefox tabs (`CanvasRenderer`) and disconnecting unattended GNOME RDP sessions (`NVENC`) removes the `r = -0.8191` SoC/LPDDR5x contention and restores live Leg-1 speed from `~1,700–2,366 tok/s` back to **`~2,554 tok/s`** (`+7.4%` to `+33%` immediate recovery).

---

## 4. Wave-B Phase-2 Transition Protocol (`train_4b_a1b.py` + `run_stage2_1b_leg.sh`)

Apply between Leg 1 completion (`step 15,259`) and Leg 2 start (gated by `PHASE2_LEG2_READY.gate`):
1. `NorMuon-v2` (`r_cap=2.0`, per-expert/matrix active mask before `orth_fn`/`muon_wd`/`equinorm`, `normuon_hits` bias correction) + `orig_parent == sp[r]` sibling fix + static-graph Robbins-Monro quantile `split_cut` (`persistent=False`) + `--repair-dead-splits` one-time resume re-anchoring.
2. `PE-Mixed-5-S8` (`--ns-steps 5 --ns-steps-cooldown 5`) + Rank-1 Top-Mode Cap (`12.0`, `retract=0.15`) + Soft Floor (`5.0`) + Deadzone Frob-Preserving SSBR (`0.55`, `5e-4`, `every=20`) + `core_muon_wd_mult=0.25`.
3. Joint-Frobenius Norm-Matched TBPTD (`35% K=1 + 65% TBPTD-K2`, linear `alpha` ramp `200` steps) + Scale-Invariant `RelPH-SympLoop` + `wd=0.0` for `pass_emb`/`pass_lora_`.
4. Capacity-Weighted Relative-Error `SMEBU` (`beta=0.9`, `rb_lr=5e-4`, `router_bias_vel` `persistent=False`) + In-Forward Doc-Masked Apple Coactivation (`lambda=0.01`, `500`-step ramp).
5. `xHCSinkhorn.write` contiguous `torch.matmul` + `eval` `_orig_mod` bypass + `cache_size_limit=64` + live atomic `_prune_step_ckpts` + `_recover_orphan_ckpt_dirs` + CPU `cu_seqlens` pinned H2D.
6. Legs 5–8 package: Damping-Aware Multi-Scale `ChunkGDN` (`H_long` up to `4096`), Zero-Shock Per-Head `GQA` Log-Scaling (`alpha=0.12`, `floor=2048`, dynamic RoPE `>=16K`), `--rho1-keep-frac 1.0 --self-latent-excess-lam 0.35`, and `--wsd-decay-frac 0.225 --wsd-curve sqrt --wsd-min-lr-scale 0.01`.

### Mandatory 6-Gate 20-Step GB10 Resume Canary (Before `touch PHASE2_LEG2_READY.gate`)
1. Zero-drop resume (`start_step == 15259`, `0` missing/unexpected keys, FP32 `router_bias`/`split_cut`).
2. Numerical stability (all 20 steps finite, `loss in [1.8, 3.0]`, `grad_norm` median `<= 2.0`, max `<= 6.0`).
3. `B1` cured (`100/100` Pass-0 `split_cut` finite, `eff_LR` ratio `in [0.99, 1.01]`, `>= 26/28` experts updated per block).
4. `B3` & TBPTD cured (`routers.1` delta `> 0`, Prelude/emb grad `> 0` on `TBPTD-K2`, `val_loss_k2 <= baseline + 0.02`).
5. Memory & speed (`peak_gib <= 82.0 GiB`, steady-state `>= 2,000 tok/s`, `0` Dynamo `recompile_limit` warnings).
6. Canary reload (`ckpt_config_utils.py` `unexpected_keys == []`) & CPU `--test-resume` PASS.
