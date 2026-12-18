# Aurelius Zero — Compute Grant Application Packet (Dec 18, 2026)

Open-Source Repository: `https://github.com/Aurelien033/Aurelius`

---

## 1. Master 1-Page Executive Proposal (Copy-Paste Core)

**Project Title:** Aurelius Zero: Open-Source Looped Hybrid (GDN + GQA + Birkhoff xHC + Sparse MoE) Foundation Model with Zero-Shock Progressive Growth & Polar-Cautious DiLoCo

**Abstract & Technical Differentiation:**
We are building **Aurelius Zero**, an open-source, compute-efficient foundation model (`3.46B` Stage-1 $\to$ `4.09B` Stage-2 $\to$ `7.56B` Stage-3 $\to$ `15.72B` Stage-5) designed to test whether a compact, weight-tied **looped hybrid architecture** (3:1 Gated DeltaNet : GQA, 4-stream Birkhoff-polytope `xHCSinkhorn` mixing, aux-loss-free sparse MoE, and $O(1)$ Engram memory) can match or exceed much larger static dense models via **test-time latent depth scaling ($K=1\dots 4$)** and **execution-verified RLVR**.

Unlike unverified scaling proposals, our public repository already includes:
1. **Production PyTorch + Native JAX/XLA TPU Trainer (`train_4b_a1b.py` & `train_4b_a1b_tpu_jax.py`)**: Key-for-key safetensors compatible, BF16-optimized, with 4-axis zero-shock progressive growth (`grow_aurelius_zero.py`).
2. **Verified Empirical Breakthroughs (Foundry-Gate Receipts in `docs/reports/`)**:
   - **`k1_to_k2` Iso-Time Curriculum**: **`-0.1287` nats (`p2`)** and **`-0.1446` nats (`p4`)** at identical wall-clock time (`+22.6%` tokens).
   - **`adaptive_ssbr` (Procrustes-Exact Spectral Conditioning)**: **`-0.0222` (`p2`)** and **`-0.0398` (`p4`)** at `-0.08%` overhead, unlocking monotonic test-time scaling (`p3 < p2`).
   - **`Polar-Cautious DiLoCo`**: **`-0.0282` (`p2`)** to **`-0.0710` (`p4`)** vs. Euclidean DiLoCo across distributed merges.
   - **`ZeroStateCache` + `ZSC-SpecTree`**: **`1.707×`** CUDA inference speedup with exact greedy parity (`86.21%` P1→P3 self-draft agreement).

**Deliverables & Open-Source Commitment:**
All checkpoints, JAX/PyTorch training kernels, evaluation harnesses, and negative/positive ablation receipts are published openly under `https://github.com/Aurelien033/Aurelius`.

---

## 2. Program-by-Program Application Blocks & Direct URLs

### 1. Google TPU Research Cloud (TRC) — **#1 Highest ROI**
- **Apply URL:** https://sites.research.google/trc/
- **Pair with GCP `$300` Free Trial (for GCS/VM):** https://cloud.google.com/free
- **Tailored Pitch:**
  > We have an operational, tested JAX/XLA trainer (`aurelius_zero/train_4b_a1b_tpu_jax.py` in `github.com/Aurelien033/Aurelius`) with exact safetensors compatibility to our PyTorch trunk. We request Cloud TPU v4 / v5e / v6e access to scale our Stage-2 `4.09B` (`10B` tokens) and Stage-3 `7.56B` looped hybrid GDN+GQA+MoE pretraining and publish open-weight checkpoints, JAX kernels, and multi-pass scaling laws.

### 2. NVIDIA Inception Program
- **Apply URL:** https://www.nvidia.com/en-us/startups/
- **Tailored Pitch:**
  > Independent AI research lab building **Aurelius Zero** natively on NVIDIA Blackwell (GB10) using custom Triton/FLA/FP8 kernels, `ZeroStateCache` speculative decoding (`1.707×` CUDA speedup), and `Polar-Cautious DiLoCo` distributed training. Seeking NVIDIA Inception membership for partner cloud GPU credit referrals, engineering support, and ecosystem distribution.

### 3. Prime Intellect Compute Grants
- **Apply URL:** https://www.primeintellect.ai/compute
- **Tailored Pitch:**
  > Aurelius Zero is an open-source distributed pretraining project using **Polar-Cautious DiLoCo** (empirically beating Euclidean DiLoCo by `-0.0710` nats at `K=4` test-time depth in `docs/reports/kaggle_foundry_diloco_a2_20261217.json`). We request distributed GPU compute credits to run multi-node Stage-2 (`4.09B`) and Stage-3 (`7.56B`) DiLoCo merges and publish open-source distributed training recipes.

### 4. Lambda Research Grants (Up to `$5,000` A100/H100 Credits)
- **Apply URL:** https://lambda.ai/research
- **Tailored Pitch:**
  > Tight, falsifiable scope: `$5,000` in A100/H100 credits to complete (1) `4.09B` Stage-2 10B-token `k1_to_k2 + adaptive_ssbr` pretraining, (2) `CFP-Loop` contractive fixed-point scaling (`K=1..6`), and (3) execution-verified `LEH-AZR` RLVR post-training. All code, receipts, and weights will be released openly on GitHub and Hugging Face.

### 5. Nebius Research Grants & AI Builder Program
- **Apply URLs:** https://nebius.com/research-grants | https://nebius.com/builder
- **Tailored Pitch:**
  > Open-source research grant request for H100/H200 hours to scale Aurelius Zero (`3.46B -> 7.56B` zero-shock growth) and benchmark sub-10B looped hybrid reasoning models against 100B+ static baselines.

---

## 3. Tier-2 Monthly Free Pools & Ecosystem Hosting
- **Modal (`$30/mo` free + Academic/Startup Credits):** https://modal.com/academics | https://modal.com/startups
- **Hugging Face Community GPU Grants (ZeroGPU / A10G / A100 Spaces):** https://huggingface.co/docs/hub/spaces-gpus | https://github.com/huggingface/huggingface-spaces/blob/main/guides/community-gpu-grants.md
- **Lightning AI (Free monthly Studio GPU credits):** https://lightning.ai/
