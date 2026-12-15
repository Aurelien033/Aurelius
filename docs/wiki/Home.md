# Aurelius Wiki

Welcome to the **Aurelius** research and engineering wiki — an open-source platform and evidence-gated research program for hybrid linear-attention LLMs (**Gated DeltaNet / delta-rule + full attention**), post-training (**SFT → DPO → GRPO/RLVR**), verifier-native inference, and mechanistic interpretability.

> **Falsification First:** Every empirical claim cites its measured artifact. Published results include nulls, divergences, and falsifications alongside wins.

## Live Snapshot (`2026-12-15`)

- **Primary Campaign ([Aurelius Zero 4B A1B](Aurelius-Zero-4B-A1B))**: From-scratch `3:1` GDN:RoPE looped hybrid MoE (`3.457B` trainable weights, `~1.06B` active/token across 2 passes).
  - **Stage-1 Leg 1E** completed at step `22,889` (`1,500,053,504` tokens).
  - **Stage-1 Leg 1F** is live past step `22,900` (`1,500,774,400` tokens, new all-time best **`val_loss = 2.1655`**, **`2,386.3 tok/s`**, `45.42 GiB` peak).
  - **Stage-2 v3 Shards** (`7.000B` stable + `3.000B` anneal + `val_0000.bin`) are 100% built and staged.
- **Public Model ([Aurelius 9B and Post Training](Aurelius-9B-and-Post-Training))**: [Aurelien33/Aurelius-9B](https://huggingface.co/Aurelien33/Aurelius-9B) (Qwen3.5-9B; `24` GDN + `8` full-attention layers, merged BF16, Apache-2.0, observed-loss screen).

## Wiki Contents

| Page | Description |
|---|---|
| [Timeline and History](Timeline-and-History) | Complete chronological history from Cycle 139 (`2026-04-18`) through `2026-12-15` |
| [Platform Architecture](Platform-Architecture) | Full-stack layout (Python, Rust, Node BFF, React 19), APIs, security hardening, CI gates |
| [Aurelius 9B and Post Training](Aurelius-9B-and-Post-Training) | Public 9B release, E1–E10 recall fix, Distillation v3 (`+0.77 pp`), P3 RLVR (`+4.77 pp`), `AUR-VER-02` |
| [Aurelius Zero 4B A1B](Aurelius-Zero-4B-A1B) | Locked architecture, Stage-1 learning curve (Legs 1A–1F), Stage-2 v3 shards, `ckpt_022000` eval |
| [Frontier Equations and Innovations](Frontier-Equations-and-Innovations) | Tier 0/1 equations, Thinking Machines Lab Wave-1 (`CO-CPAR`, `SSBR`, `EED-WD`), `ckpt_022000` audits, Wave-2 |
| [Research Results and Falsifications](Research-Results-and-Falsifications) | SISA, AMC Claims Ledger, systems/precision audits, 112B ValueReadout, `TRACE_PLAN`, Kaggle pilots |
| [Quick Start and Operations](Quick-Start-and-Operations) | Bootstrap, serving, `make ci`, training runbook, CPU-only tests, cloud offload, wiki sync |

## Key Links

- **GitHub Repository**: [Aurelien033/Aurelius](https://github.com/Aurelien033/Aurelius)
- **Public Model**: [Aurelien33/Aurelius-9B](https://huggingface.co/Aurelien33/Aurelius-9B)
- **Changelog**: [CHANGELOG.md](https://github.com/Aurelien033/Aurelius/blob/main/CHANGELOG.md)
