# Aurelius Sentient-Omni-Ratchet Master Blueprint (2026-12-18)

**Synthesizing:**
- **Track A**: Independent Thinking & Lifetime Post-Deployment Self-Improvement (`4cd8e52d`)
- **Track B**: Real-Time Omni-Modal Senses & Digital Proprioception (`648e8f32`)
- **Track C**: Solo-Lab Monotonic Release Ratchet & 3-Tier Continual Engine (`7b8c95ef`)
- **Track D**: Deep Audit & Zero-Shock Architecture Upgrades (`train_4b_a1b.py`, `grow_aurelius_zero.py`, `diloco_merge.py`, `train_stage3_rlvr.py`)

---

## Track A: Independent Thinking & Lifetime Self-Improvement

1. **Active Inference + Global Workspace (`ws_state`)**:
   - `ws_state` (`8 × 256` slots, expandable to hierarchical `24+16+8 × 512`) serves as the conscious global workspace bottleneck broadcasting across `Core` passes.
   - Epistemic value (expected information gain) + pragmatic value (goal-directed verifier progress) drive autonomous latent pondering before emitting external actions.
2. **4-State Cognitive Scheduler**:
   - **WAKE**: Real-time user/environment interaction with `ZeroStateCache` + `TAPS` early-exit (`K=1..4`).
   - **MICRO-PONDER**: Idle-time background hypothesis generation (`K=3..4` + `AsyncReasoning` parallel thought stream) when no user turn is active.
   - **REM-DREAM**: Off-policy counterfactual replay & self-play variational synthesis (`SVS` / `LEH-AZR`) generating verified synthetic episodes.
   - **SWS-CONSOLIDATE**: Sleep-phase `OPD` / `LoRA` consolidation into `Engram` continual write-bank + `adaptive_ssbr` spectral healing, preventing catastrophic forgetting.
3. **Direct Mapping onto Aurelius-Zero**:
   - `xHC` 4-stream residual carries parallel thought/sensory/interoceptive channels; `GDN` maintains $O(1)$ fast-weight working memory; `Engram` stores $O(1)$ hashed episodic/semantic facts.

---

## Track B: Real-Time Omni-Modal Senses & Digital Proprioception

1. **Zero-Shock `MoExtend` Sensory Grafting**:
   - **Vision**: `SigLIP-2 SO400M` (`0.745 GiB` BF16) or `V-JEPA 2 ViT-L` (`0.566 GiB` BF16) → zero-init projector into `d=2048`.
   - **Full-Duplex Audio**: `Mimi` codec (`95M`, `0.177 GiB` BF16, `12.5 Hz × 8 RVQ = 100 tok/s`).
   - **Digital Proprioception (`<|intero|>`)**: `8M` telemetry encoder (`0.015 GiB` BF16) streaming OS/GPU/Net/Exec state (`VRAM`, `thermal`, `grad_norm`, `sandbox exit codes`).
   - **Sensory MoE Experts**: `+4` to `+12` dedicated sensory experts (`+0.234 GiB` per expert across 20 layers) → total `5.27B–6.28B` (`9.82–11.70 GiB` BF16 inference, `29.12–34.74 GiB` static training VRAM on `121 GiB` GB10).
2. **GDN Sensory-Saturation Guardrail**:
   - At `hd = 128`, 10 min of `V-JEPA 2` video (`307,200` tokens) = `2,400×` single-head rank. Sensory streams must be gated/chunked into `ws_state` & `GQA` layers (`3, 7, 11, 15, 19`) rather than flooding raw GDN fast-weight state.

---

## Track C: Solo-Lab Monotonic Release Ratchet & 3-Tier Continual Engine

1. **9-Axis Paired-Bootstrap Release Ratchet (`v0.1 → v1.0`)**:
   - Every candidate checkpoint/adapter must pass paired-bootstrap non-regression across held-out text, math, code, long-context, multi-pass `K=1..4` monotonicity, calibration, safety/anti-reward-hack, throughput, and memory before promotion.
2. **Immutable Trusted Computing Base (TCB)**:
   - Self-improvement loops have zero write access to `AUR-VER-02`, held-out OOD shards, `Foundry-Gate`, or `verify_parity`.

---

## Track D: Cross-Reference with Today's Deep Audit Fixes

All foundational prerequisites uncovered in our forensic audit are now fixed and verified:
- `--muon-sr` (BF16 stochastic rounding) in [train_4b_a1b.py](file:///home/aurelien033/aurelius_zero/train_4b_a1b.py)
- `--post-coda-aux` (post-Coda multi-pass supervision) in [train_4b_a1b.py](file:///home/aurelien033/aurelius_zero/train_4b_a1b.py)
- Bounded Huber GDN gate thermostat in [train_4b_a1b.py](file:///home/aurelien033/aurelius_zero/train_4b_a1b.py)
- `lean` Stage-2 profile default (no `+6.17` nat `router_ss_aste` shock) in [run_stage2_1b_leg.sh](file:///home/aurelien033/aurelius_zero/run_stage2_1b_leg.sh)
- `split_experts_finegrained` in [grow_aurelius_zero.py](file:///home/aurelien033/aurelius_zero/grow_aurelius_zero.py)
- Round-1 Nesterov fix in [diloco_merge.py](file:///home/aurelien033/aurelius_zero/diloco_merge.py)
- True frozen-reference KL in [train_stage3_rlvr.py](file:///home/aurelien033/aurelius_zero/train_stage3_rlvr.py)
