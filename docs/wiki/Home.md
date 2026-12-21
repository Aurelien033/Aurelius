# Aurelius Wiki

Welcome to the **Aurelius** research and engineering wiki — an open-source platform and evidence-gated research program for hybrid linear-attention LLMs (**Gated DeltaNet / delta-rule + full attention**), post-training (**SFT → DPO → GRPO/RLVR**), verifier-native inference, and mechanistic interpretability.

> **Falsification First:** Every empirical claim cites its measured artifact. Published results include nulls, divergences, and falsifications alongside wins.

## Live Snapshot (`2026-12-20`)

- **Primary Campaign ([Aurelius Zero 4B A1B](Aurelius-Zero-4B-A1B))**: From-scratch `3:1` GDN:RoPE looped hybrid MoE (`3.457B` Stage-1 / `4.086B` Stage-2 after `23 → 28` upcycling, `~1.06B–1.09B` active/token).
  - **Stage-1 Complete**: Finished at step **`30,518`** (`2.000B` tokens; `eval_ckpt_final_030518.json`: `val_loss_p2 = 2.8329`, `val_ppl_p2 = 16.99`, `recall_d16 = 0.75`, `core_mean_cond = 38,331.02`, `core_mean_erank = 1,413.96`).
  - **Stage-2 Leg 1 LIVE (`PID 3559626`)**: Past step **`6,307 / 15,259`** (`413.34M` Stage-2 tok / **`2.413B`** active model tok, `2,178–2,355 tok/s`, `71.79 GiB` peak). New record **`val_loss = 2.1405`** at step `6,250` (`k1=2.3253`, `k3=2.6313` at step `6,000`).
  - **End-to-End Chained GB10 Pipeline (`13` queued jobs)**: `Leg 2..8 → Leg 4/Final Eval (zero-drop ckpt_config_utils.py) → Stage-3A OPD (Decoupled Top-64 reverse KL + Zamba2 per-pass LoRA + act-ckpt) → Stage-3B AZR-5K Gen → Stage-3B RLVR (100% chained r=16 per-pass + batched ZeroStateCache + GSPO+CISPO+TAR + k3 KL=0.20) → Stage-4 Spec Bench (BD-DSpark + combined CUDA/cache bench)`.
  - **Cross-Fleet Tournaments (`32/32` Kaggle GPU, `4/4` Colab free `T4`, `5/11` Colab `V5E1` TPU complete)**:
    - **`Arcee SMEBU` (`smebu_2e4`)**: Beat DeepSeek sign bias by **`-0.0992` nats** (`p2: 6.5522 vs 6.6514`) with **`3.4×` lower `bias_step_var`** (`8.686e-9 vs 2.967e-8`).
    - **Frozen-Ref `GSPO+CISPO+TAR`**: Beat frozen-ref `GRPO` by **`-1.3561` nats** (`val_loss_p2: 8.8496 vs 10.2057`), **`+7.4%` reward** (`0.0550 vs 0.0512`), and lower KL drift (`1.7136 vs 2.0365`).
    - **`Zamba2` Per-Pass LoRA + Decoupled Top-64 Reverse KL**: Won `p1=6.3012` and `p4=6.2995` (`88.38%` `p1/p3` agree) → **`--opd-reverse` promoted to Stage-3A**.
    - **Forward-Hook Apple Expert Coactivation (`hook_coact_001`)**: Cut `val_loss_p2` by **`-0.0351` nats** (`6.2632 vs 6.2983`) and unique experts/8-tok **`4.168 → 3.871` (`-7.1%`)**.
    - **`h_final`-Conditioned `BD-DSpark` (`B=8, S=2`)**: **`3.0×` better prefix acceptance** (`0.562 vs 0.188` raw-emb), `lossless_greedy_parity = true`.
    - **`Spinor-GDN` (`0.1×` rotor LR)**: Zero-shock native graft (`graft_loss_diff = 0.0`, `s3_word_acc = 0.3730 vs 0.2261`, LM `p2 = -0.0345` nats).
  - **2026-12-19 Forensic Reports**: [`GLOBAL_48H_FRONTIER_DISCOVERIES_20261219.md`](../reports/GLOBAL_48H_FRONTIER_DISCOVERIES_20261219.md), [`GLOBAL_AI_LABS_FORENSIC_DEEP_DIVE_20261219.md`](../reports/GLOBAL_AI_LABS_FORENSIC_DEEP_DIVE_20261219.md), [`FRONTIER_SYNTHESIS_AND_APPLIED_UPGRADES_20261219.md`](../reports/FRONTIER_SYNTHESIS_AND_APPLIED_UPGRADES_20261219.md).
  - **Stage-3 & Serving**: `ckpt_config_utils.py` fixes zero-drop loading (`794/794` keys on `ckpt_step_002500`); `train_stage3_opd.py` fixes the `T×` (`2048×` at `seq=2048`) `F.kl_div(..., "batchmean")` inflation bug; `train_stage3_rlvr.py` verifies `170/170` chained keys and `old_vs_cur_logp_diff = 9.5e-07`.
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
