# Aurelius Wiki

Welcome to the **Aurelius** research and engineering wiki — an open-source platform and evidence-gated research program for hybrid linear-attention LLMs (**Gated DeltaNet / delta-rule + full attention**), post-training (**SFT → DPO → GRPO/RLVR**), verifier-native inference, and mechanistic interpretability.

> **Falsification First:** Every empirical claim cites its measured artifact. Published results include nulls, divergences, and falsifications alongside wins.

## Live Snapshot (`2026-12-16`)

- **Primary Campaign ([Aurelius Zero 4B A1B](Aurelius-Zero-4B-A1B))**: From-scratch `3:1` GDN:RoPE looped hybrid MoE (`3.455B` Stage-1 / `4.084B` Stage-2, `~1.06B–1.09B` active/token).
  - **Stage-1 Leg 1F** (`PID 1239724`) is in **WSD cooldown** past step **`26,278 / 30,518`** (`1.722B / 2.000B` tokens, new best **`val_loss = 2.1422`**, `2,385 tok/s`, `45.42 GiB` peak).
  - **Stage-2 Locked Winners & Throughput**: `full_locked_stage2_combo` (`SS-ASTE + ZS-SGDA + GDN-Gate-Thermostat 1e-3 + NorMuon + SSBR + EED-WD`) beat `champ_plus_ss_aste` by `-0.0778` nats on `p2`; `muon_lr=0.015` swept all 4 passes; `STAGE2_PROFILE=lean|full` + sync-free `train_4b_a1b.py` + `build_shards_stage2_v4_hq.py` ready.
  - **Stage-3 & Serving**: `serve_zero_spec.py` (`1.541×` CUDA BF16 speedup), `BatchedLoRAExperts` (`9.84 MB` at `r=1`), `AZR-Lite` (`5,000` verified episodes), and `CI` 100% green (`49849295676`).
- **Public Model ([Aurelius 9B and Post Training](Aurelius-9B-and-Post-Training))**: [Aurelien33/Aurelius-9B](https://huggingface.co/Aurelien33/Aurelius-9B) (Qwen3.5-9B; `24` GDN + `8` full-attention layers, merged BF16, Apache-2.0, observed-loss screen).

## Wiki Contents

| Page | Description |
|---|---|
| [Timeline and History](Timeline-and-History) | Complete chronological history from Cycle 139 (`2026-04-18`) through `2026-12-15` |
| [Platform Architecture](Platform-Architecture) | Full-stack layout (Python, Rust, Node BFF, React 19), APIs, security hardening, CI gates |
| [Aurelius 9B and Post Training](Aurelius-9B-and-Post-Training) | Public 9B release, E1–E10 recall fix, Distillation v3 (`+0.77 pp`), P3 RLVR (`+4.77 pp`), `AUR-VER-02` |
| [Aurelius Zero 4B A1B](Aurelius-Zero-4B-A1B) | Locked architecture, Stage-1 learning curve (Legs 1A–1F), Stage-2 v3 shards, `ckpt_022000` eval |
| [Frontier Equations and Innovations](Frontier-Equations-and-Innovations) | Tier 0/1 equations, Thinking Machines Lab Wave-1, Wizard Inventions, `BatchedLoRAExperts`, Adaptive $\gamma^*$ |
| [Intellectual Ability and Pretraining Science](Intellectual-Ability-and-Pretraining-Science) | Maximizing reasoning across Pretraining, Mid-Training (`v4_hq`), Stage-3, and exact `32K->128K` tokenizer math |
| [Research Results and Falsifications](Research-Results-and-Falsifications) | SISA, AMC Claims Ledger, systems/precision audits, 112B ValueReadout, `TRACE_PLAN`, Kaggle pilots |
| [Quick Start and Operations](Quick-Start-and-Operations) | Bootstrap, serving, `make ci`, training runbook, CPU-only tests, cloud offload, wiki sync |

## Key Links

- **GitHub Repository**: [Aurelien033/Aurelius](https://github.com/Aurelien033/Aurelius)
- **Public Model**: [Aurelien33/Aurelius-9B](https://huggingface.co/Aurelien33/Aurelius-9B)
- **Changelog**: [CHANGELOG.md](https://github.com/Aurelien033/Aurelius/blob/main/CHANGELOG.md)
