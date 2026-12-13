# Scout 08: $0 Parameter-Space Intelligence Amplification (Model Merging, WSD Soups, & Minitron Pruning)

**Objective:** Exhaustive mathematical & recipe sweep for zero-dollar ($0) parameter-space intelligence amplification, covering SLERP, TIES, DARE, DELLA, RegMean, Fisher Merging, Model Breadcrumbs, WSD/WSM checkpoint soups, SWA/EMA, NVIDIA Minitron pruning + KD, and exact multi-checkpoint merging recipes for `Aurelius-9B x MiMo-V2.6-Distill-Qwen-9B` and `Aurelius-Zero`.

---

## 1. Core Parameter-Space Merging Methods (Exact Math & Hyperparameters)

All task-vector methods build on **Task Arithmetic**, where a task vector $\tau_i$ is defined relative to a shared base model $W_{\text{base}}$:
$$\tau_i = W_{\text{ft}, i} - W_{\text{base}}$$

### 1.1 SLERP (Spherical Linear Interpolation)
- **Use Case:** Blending two models ($W_0, W_1$) along a hyperspherical arc to prevent norm shrinkage in high-dimensional weight spaces.
- **Formula:** For normalized flattened tensors $p_0, p_1$ and interpolation factor $t \in [0, 1]$:
  $$\cos \Omega = p_0 \cdot p_1$$
  $$\text{slerp}(p_0, p_1; t) = \frac{\sin((1 - t)\Omega)}{\sin \Omega} p_0 + \frac{\sin(t\Omega)}{\sin \Omega} p_1$$
  *(Degrades to LERP $(1-t)p_0 + t p_1$ as $\Omega \to 0$.)*
- **Key Hyperparameters (MergeKit):** `t` (can be a scalar or a layer-wise schedule, e.g., `[0, 0.5, 1, 0.5, 0]` for attention/MLP).
- **Cost:** $0 (CPU-only tensor math, ~1–2 min for 9B).

### 1.2 TIES-Merging (Trim, Elect Sign, & Merge)
- **Use Case:** Resolving parameter interference and destructive sign conflicts across 2+ fine-tuned models sharing a base.
- **3-Step Mechanics:**
  1. **Trim:** Keep top-$k\%$ parameters by $|\tau_i|$ (set others to $0$ based on `density`).
  2. **Elect Sign:** Compute consensus sign $\gamma_m = \text{sgn}\left(\sum_i \tau_i\right)$ per parameter; zero out elements where $\text{sgn}(\tau_i) \neq \gamma_m$.
  3. **Merge:** Average surviving sign-consistent vectors.
- **Key Hyperparameters:** `density` (typical: `0.5`–`0.7`), `weight` (per-model scaling), `int8_mask: true`.

### 1.3 DARE (Drop And REscale)
- **Use Case:** Aggressive sparsity-based interference reduction without magnitude bias.
- **Formula:** For drop probability $p$ (retention `density` $= 1 - p$) and Bernoulli mask $m \sim \text{Bernoulli}(1 - p)$:
  $$\tilde{\tau} = \frac{1}{1 - p} (m \odot \tau), \quad \mathbb{E}[\tilde{\tau}] = \tau$$
- **Variants:** `dare_linear` (DARE + Task Arithmetic) and `dare_ties` (DARE + TIES sign election).
- **Key Hyperparameters:** `density` (`0.1`–`0.9`; `0.5`–`0.7` recommended for 9B reasoning/distill merges), `weight`.

### 1.4 DELLA (Adaptive Magnitude-Based Sampling)
- **Use Case:** Evolution of DARE that preserves high-magnitude task-critical weights while dropping low-magnitude noise more aggressively.
- **Formula Mechanics:** Within each tensor row, keep probabilities are mapped linearly by magnitude rank from $\text{density} - \epsilon$ to $\text{density} + \epsilon$, followed by expectation-preserving rescaling.
- **Variants:** `della` (with TIES sign election) and `della_linear` (linear task arithmetic).
- **Key Hyperparameters:**
  - `density`: Target average retention (e.g., `0.7`).
  - `epsilon`: Half-width of probability range (must satisfy $0 < \text{density} - \epsilon$ and $\text{density} + \epsilon < 1$, e.g., `0.2`).
  - `lambda` ($\lambda$): Global scaling factor on the final merged task vector (e.g., `1.0`).

### 1.5 Model Breadcrumbs
- **Use Case:** Dual-end pruning—removes *both* small-magnitude noise ($\beta$) and extreme-magnitude outliers ($\gamma$) to isolate stable mid-range adaptations.
- **Formula:** $\text{density} = 1 - \gamma - \beta$, where top-$\gamma$ largest $|\tau_i|$ and smallest-$\beta$ $|\tau_i|$ are zeroed.
- **Variants:** `breadcrumbs` and `breadcrumbs_ties`.
- **Key Hyperparameters:** `density` (e.g., `0.9`), `gamma` (e.g., `0.01`).

### 1.6 RegMean (Regression Mean) & Fisher-Weighted Averaging
- **RegMean:** Treats merging as closed-form linear regression per linear layer using input activation covariance $X_t^\top X_t$ from a small calibration set:
  $$W_{\text{merged}} = \left(\sum_t X_t^\top X_t\right)^{-1} \sum_t X_t^\top X_t W_t$$
- **Fisher Merging:** Diagonal Fisher Information Matrix (FIM) $F_i$ weights each parameter inversely to its local uncertainty:
  $$\theta^* = \frac{\sum_i F_i \odot \theta_i}{\sum_i F_i}$$
- **Cost Note:** Unlike SLERP/TIES/DARE/DELLA/Breadcrumbs (purely $0 weight-only), RegMean and Fisher require a forward/backward calibration pass (~1k–2k sequences).

---

## 2. WSD Checkpoint Soups, SWA, EMA, & WSM

- **WSD (Warmup-Stable-Decay):** Decouples training horizon from LR schedule:
  1. *Warmup:* Linear $0 \to \eta_{\max}$.
  2. *Stable:* Constant $\eta_{\max}$ (traverses the "River Valley" loss landscape floor).
  3. *Decay:* Rapid cooldown over final 10–20% steps.
- **SWA (Stochastic Weight Averaging) / Checkpoint Soup:** Uniformly averaging checkpoints harvested from the stable or decay tail ($\theta_{\text{SWA}} = \frac{1}{K}\sum_{k=1}^K \theta_k$) smooths optimization noise and improves OOD generalization at $0 extra training cost.
- **EMA (Exponential Moving Average):** $\theta_{\text{EMA}}^{(t)} = \beta \theta_{\text{EMA}}^{(t-1)} + (1-\beta)\theta^{(t)}$ with $\beta \approx 1 - \frac{1}{N}$.
- **WSM (Warmup-Stable and Merge):** Mathematically emulates LR decay via post-hoc checkpoint merging of stable-phase checkpoints, eliminating the dedicated decay phase while matching or beating standard WSD on MATH, HumanEval, and MMLU-Pro.

---

## 3. NVIDIA Minitron Pruning + Knowledge Distillation (KD)

For compressing a 9B model into a smaller, faster student (e.g., 4B–6B) without training from scratch:
- **Width Pruning (Activation-Based, Forward-Pass Only):**
  - Calibration: 1,024–2,000 sequences, no gradients.
  - Score neurons/channels/heads via $L_2$-norm of activations across batch & sequence dimensions; drop lowest-scoring dimensions in one shot.
  - **Hardware Constraint:** Keep `target_hidden_size` and `target_ffn_hidden_size` as **multiples of 64** for Tensor Core / FlashAttention alignment.
- **Depth Pruning:**
  - Score Transformer blocks via **Block Influence** (cosine similarity across layer representations) or contiguous block ablation on validation (e.g., Winogrande).
- **KD Recovery:**
  - Use **KL-Divergence** logit matching between teacher and pruned student (intermediate hidden-state matching only needed for extreme depth pruning).
  - Token budget: **< 3%** of full pretraining tokens.

---

## 4. Exact MergeKit Recipes

### 4.1 `Aurelius-9B x MiMo-V2.6-Distill-Qwen-9B`

**Option A: `della_linear` (Recommended for preserving MiMo reasoning + Aurelius base)**
```yaml
merge_method: della_linear
base_model: /path/to/Qwen-9B-Base # Shared Qwen-9B base
models:
  - model: /path/to/Aurelius-9B
    parameters:
      weight: 0.55
      density: 0.70
  - model: /path/to/MiMo-V2.6-Distill-Qwen-9B
    parameters:
      weight: 0.45
      density: 0.70
parameters:
  epsilon: 0.20
  lambda: 1.0
dtype: bfloat16
```

**Option B: `slerp` (If no shared base or direct 2-model blend)**
```yaml
merge_method: slerp
slices:
  - sources:
      - model: /path/to/Aurelius-9B
        layer_range: [0, 36] # Adjust to exact layer count
      - model: /path/to/MiMo-V2.6-Distill-Qwen-9B
        layer_range: [0, 36]
parameters:
  t:
    - filter: self_attn
      value: [0.0, 0.3, 0.5, 0.3, 0.0]
    - filter: mlp
      value: [1.0, 0.7, 0.5, 0.7, 1.0]
    - value: 0.5
dtype: bfloat16
```

### 4.2 `Aurelius-Zero` (Multi-Checkpoint WSD/SWA Soup + Breadcrumbs-TIES)

**Stage 1: WSD/WSM Checkpoint Soup (Uniform SWA over final $K$ stable/decay checkpoints)**
```yaml
merge_method: linear
models:
  - model: /path/to/aurelius_zero_ckpt_step_N-2
    parameters:
      weight: 0.333
  - model: /path/to/aurelius_zero_ckpt_step_N-1
    parameters:
      weight: 0.333
  - model: /path/to/aurelius_zero_ckpt_step_N
    parameters:
      weight: 0.334
parameters:
  normalize: true
dtype: bfloat16
```

**Stage 2: Multi-Specialist `breadcrumbs_ties` (Combining SWA Soup + Domain Checkpoints)**
```yaml
merge_method: breadcrumbs_ties
base_model: /path/to/aurelius_zero_base
models:
  - model: /path/to/aurelius_zero_swa_soup
    parameters:
      weight: 0.60
      density: 0.90
      gamma: 0.01
  - model: /path/to/aurelius_zero_reasoning_ckpt
    parameters:
      weight: 0.40
      density: 0.85
      gamma: 0.01
parameters:
  int8_mask: true
dtype: bfloat16
```
