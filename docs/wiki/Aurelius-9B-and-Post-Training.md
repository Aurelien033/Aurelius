# Aurelius-9B and Post-Training

## Public Model: `Aurelien33/Aurelius-9B`

- **Base & Architecture**: Qwen3.5-9B (`24` Gated DeltaNet + `8` full-attention layers, `3:1` hybrid).
- **Artifact**: Merged BF16 `safetensors`, public and non-gated on Hugging Face ([Aurelien33/Aurelius-9B](https://huggingface.co/Aurelien33/Aurelius-9B)) under **Apache-2.0**.
- **Claim Scope**: Observed-loss screen only — no accuracy-gain, general-capability, or safety-certification claim is made on the public card.

## Foundational Fixes & Audits

1. **E1–E10 Memory-Horizon Falsification (`2026-09`)**:
   - Discovered the default `α` range capped GDN memory at `2–3` tokens (`0.5^17 ≈ 7.6e-6`).
   - Fixed in model defaults: **100% vs 2.3% recall at delay 17**.
2. **9B Hybrid Code Audit (`2026-09`)**:
   - Found, fixed, and re-verified 10 bugs (chunked scan, RoPE/KV-cache positions, beta gate, OPD loop, eval harness); `5/5` integration tests and `8/8` scan cases passed.
3. **Thinking-Budget Study (`2026-11-28`)**:
   - Capping reasoning length on the public 9B caused **no accuracy loss** at either tested budget and reduced token use to **`0.66×`** and **`0.76×`**. A code-specific gain did **not** replicate on the second seed set.
4. **BF16 Merge Audit (`2026-11-28`)**:
   - Checked `248` tensors on CPU: **`81%`** of low-magnitude LoRA-adapted weights round back to bit-identical base values in BF16 (below half a ulp). Post-release adapters are therefore evaluated both unmerged and merged.

## Post-Training Progression (SFT → Distillation → RLVR)

| Stage / Experiment | Result | Notes / Caveats |
|---|---|---|
| **Rejection-SFT (`2026-09`)** | Gated `+0.8pp`, committee `+1.2pp`, unfiltered `-2.0pp`, round-2 `-7.2pp` | Stayed within noise / self-regressed |
| **GRPO RLVR (`2026-09`)** | **`+2.4pp pass@1 / +6.0pp pass@8`** | `60.6%` of groups had zero reward variance |
| **Distillation v1 (`2026-11-30`)** | **Stopped (Failure)** | Exposure bias: looped and failed to close reasoning blocks |
| **Distillation v2 (`2026-12-01/02`)** | Failed B1 no-harm on math (`-8.33 pp`) | Length bloat caused `25` 65,536-token truncations (non-truncated beat base `80.9% → 83.3%`) |
| **Distillation v3 (`2026-12-05`)** | **PASS (`+0.77 pp` Mean4, `0` real drops)** | Length-balanced KD cut truncations `69%` (`36 → 11`) |
| **P3 RLVR from-base (`2026-12-05`)** | **PASS / REAL (`+4.77 pp` Mean4, `n=840`)** | Code `+10.00 pp`, Science `+5.00 pp`, Cyber `+2.00 pp`, Math `+2.08 pp` |
| **Verifier `AUR-VER-02` (`2026-12-05`)** | **`0/10` false accepts** | Replaced earlier GRPO reward-hacked rollouts (`15.4%` multi-`\boxed{}` stuffing, `41.8%` repeated `Wait,`) |
