# Scout 02: Pure & Applied Mathematics for Constrained-Compute LLM Breakthroughs

**Date:** 2026-12-13  
**Scope:** Exhaustive survey of 6 branches of pure & applied mathematics for 10x–100x constrained-compute LLM breakthroughs, with exact equations, theorems, complexity bounds, and concrete Aurelius mappings.

---

## 1. Differential Geometry & Lie Groups

### 1.1 Stiefel / Grassmannian Manifolds & Cayley Retractions (Muon / Manifold Optimization)
* **Mathematical Objects:**
  * **Stiefel Manifold** $\text{St}(n, p) = \{W \in \mathbb{R}^{n \times p} : W^\top W = I_p\}$ (space of orthonormal $p$-frames in $\mathbb{R}^n$).
  * **Special Orthogonal Group** $SO(n) = \text{St}(n, n)$ with $\det(W) = 1$, Lie algebra $\mathfrak{so}(n) = \{A \in \mathbb{R}^{n \times n} : A^\top = -A\}$.
  * **Grassmannian Manifold** $\text{Gr}(n, p) = \text{St}(n, p) / O(p)$ (space of $p$-dimensional linear subspaces, invariant to basis rotation).
* **Exact Equations (Cayley Retraction & Muon Spectral Orthogonalization):**
  * **Cayley Transform Retraction** on $\text{St}(n,p)$: Given $W \in \text{St}(n,p)$ and tangent vector $\Xi \in T_W \text{St}(n,p)$ (satisfying $W^\top \Xi + \Xi^\top W = 0$), form skew-symmetric $A = \Xi W^\top - W \Xi^\top$ (or projected $A = P_W \Xi W^\top - W \Xi^\top P_W$). The retraction is:
    $$R_W(\eta \Xi) = \left(I - \frac{\eta}{2} A\right)^{-1} \left(I + \frac{\eta}{2} A\right) W$$
    This preserves $R_W(\eta \Xi)^\top R_W(\eta \Xi) = I_p$ **exactly** without SVD.
  * **Muon Optimizer (Spectral Steepest Descent):** Approximates the polar factor $\text{msign}(G) = U V^\top$ of momentum $G = U \Sigma V^\top$ via $K$-step Newton-Schulz (or Polar Express) iteration:
    $$X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k$$
    flattening singular values to $\approx 1$ in $O(K \cdot n p^2)$ FLOPs (pure matmuls, no SVD).
* **Complexity Bounds:**
  * Naive SVD retraction: $O(np^2)$ with poor GPU utilization.
  * Cayley retraction via Sherman-Morrison-Woodbury (rank-$2p$ update): $O(np^2)$ with only a $2p \times 2p$ matrix inverse, or $O(K np^2)$ for $K$-step Newton-Schulz.
* **Aurelius Mapping:**
  * Use **Muon** for all 2D hidden-layer weight matrices (QKV, MLP projections) to achieve spectral-norm steepest descent and prevent representation collapse.
  * Apply **Cayley-retracted Stiefel constraints** on MoE router projection matrices and LoRA $A/B$ factors to guarantee orthogonality and prevent routing collapse.

### 1.2 Hyperbolic / Poincaré Ball Embeddings for Hierarchical Reasoning & MoE Routing
* **Exact Equations:**
  * **Poincaré Ball Model** $\mathbb{D}_c^d = \{x \in \mathbb{R}^d : c \|x\|^2 < 1\}$ with constant negative curvature $-c < 0$.
  * **Riemannian Metric Tensor:** $g_x^c = \lambda_x^c{}^2 g^E$, where the conformal factor is $\lambda_x^c = \frac{2}{1 - c\|x\|^2}$.
  * **Poincaré Geodesic Distance:**
    $$d_{\mathbb{D}}^c(x, y) = \frac{1}{\sqrt{c}} \operatorname{arccosh}\left(1 + 2c \frac{\|x - y\|^2}{(1 - c\|x\|^2)(1 - c\|y\|^2)}\right)$$
  * **Möbius Addition** $\oplus_c$ and **Exponential Map** $\exp_x^c(v)$:
    $$\exp_x^c(v) = x \oplus_c \left(\tanh\left(\frac{\sqrt{c}\lambda_x^c \|v\|}{2}\right) \frac{v}{\sqrt{c}\|v\|}\right)$$
* **Theorems & Complexity:**
  * **Sarkar's Theorem:** Any finite tree $T$ can be embedded into $\mathbb{D}^2$ with arbitrarily low distortion $\epsilon > 0$ using $O(\log |T|)$ bits of precision, whereas Euclidean space $\mathbb{R}^d$ requires $d = \Omega(\log |T|)$ dimensions for constant distortion.
* **Aurelius Mapping:**
  * Replace Euclidean MoE router logits $W_r h$ with **Poincaré distance-based routing** $-d_{\mathbb{D}}^c(h_{\mathbb{D}}, e_i)$ where $e_i \in \mathbb{D}_c^d$ are expert prototypes arranged hierarchically (coarse domain near origin, fine specialization near boundary).

---

## 2. Random Matrix Theory (RMT) & Free Probability

### 2.1 Marchenko-Pastur (MP) Law & BBP Phase Transition
* **Exact Equations:**
  * For an $N \times M$ i.i.d. random matrix $X$ with variance $\sigma^2$ and aspect ratio $q = N/M \le 1$, the empirical spectral density (ESD) of $\frac{1}{M} X X^\top$ converges to the **Marchenko-Pastur law**:
    $$\rho_{\text{MP}}(\lambda) = \frac{1}{2\pi \sigma^2 q \lambda} \sqrt{(\lambda_+ - \lambda)(\lambda - \lambda_-)} \cdot \mathbf{1}_{[\lambda_-, \lambda_+]}, \quad \lambda_\pm = \sigma^2 (1 \pm \sqrt{q})^2$$
  * **BBP (Baik–Ben Arous–Péché) Phase Transition:** Given a spiked covariance/signal model $\Sigma = I + \theta u u^\top$, an outlier eigenvalue detaches from the MP bulk $\lambda_+$ if and only if:
    $$\theta > \sqrt{q}$$
    in which case the spike converges to $\lambda_{\text{spike}} = \sigma^2 (1 + \theta)(1 + q/\theta)$.
* **Complexity Bounds:**
  * Spectral diagnosis of a weight matrix $W \in \mathbb{R}^{N \times M}$: $O(\min(N,M)^2 \max(N,M))$ once per checkpoint (or $O(NM \log N)$ via randomized SVD).
* **Aurelius Mapping:**
  * **Optimal LoRA Rank & MoE Width:** Only allocate LoRA rank $r$ equal to the number of singular values exceeding the MP bulk edge $\lambda_+$ (or dynamically prune ranks with $\theta \le \sqrt{q}$).

### 2.2 Heavy-Tailed Self-Regularization (HTSR / WeightWatcher $\alpha$-Metric)
* **Exact Equations:**
  * Well-trained deep layers exhibit a power-law ESD tail $\rho(\lambda) \sim \lambda^{-\alpha}$ for $\lambda \ge \lambda_{\min}$, estimated via Maximum Likelihood (Clauset-Shalizi-Newman):
    $$\hat{\alpha} = 1 + n \left[\sum_{i=1}^n \ln \frac{\lambda_i}{\lambda_{\min}}\right]^{-1}$$
* **Diagnostic Regimes:**
  * $\alpha \gg 4$: Under-trained / random-like (MP bulk dominates).
  * $2 \le \alpha \le 4$ (ideal $\alpha \approx 2$): Optimal heavy-tailed self-regularization.
  * $\alpha < 2$: Overfitted / correlation trap / rank collapse.
* **Aurelius Mapping:**
  * **Zero-data layer-health diagnostics:** Monitor $\alpha$ per layer during Aurelius pre-training and LoRA fine-tuning; increase weight decay or lower LR on layers where $\alpha < 2$, and allocate higher LoRA rank/LR to under-trained layers ($\alpha > 4$).

---

## 3. Optimal Transport & Information Geometry

### 3.1 Entropic OT / Sinkhorn-Knopp & Universal Logit Distillation (ULD)
* **Exact Equations:**
  * **Entropic Optimal Transport:**
    $$\text{OT}_\varepsilon(\mu, \nu) = \min_{P \in \Pi(\mu, \nu)} \langle P, C \rangle - \varepsilon H(P), \quad H(P) = -\sum_{i,j} P_{ij} (\ln P_{ij} - 1)$$
  * **Sinkhorn-Knopp Iterations:** Factor $P^\star = \operatorname{diag}(u) K \operatorname{diag}(v)$ where $K = \exp(-C/\varepsilon)$, alternating:
    $$u^{(t+1)} = \frac{\mu}{K v^{(t)}}, \quad v^{(t+1)} = \frac{\nu}{K^\top u^{(t+1)}}$$
  * **1D / Sliced Wasserstein Distance (for Cross-Vocab ULD):** For sorted 1D distributions (or sorted logit probabilities $p_{(1)} \ge \dots \ge p_{(V)}$ padded to $\max(V_T, V_S)$):
    $$W_1(p_T, p_S) = \sum_{k=1}^{\max(V_T, V_S)} |p_{T,(k)} - p_{S,(k)}|$$
* **Complexity Bounds:**
  * Exact LP OT: $O(N^3 \log N)$.
  * Sinkhorn-Knopp: $O(N^2 / \varepsilon^2)$ (or $O(N^2)$ per iteration, converging linearly).
  * 1D Sorted Wasserstein (ULD): $O(V \log V)$ — enables **cross-vocabulary** distillation between arbitrary tokenizers without vocabulary alignment.
* **Aurelius Mapping:**
  * Use **1D Wasserstein ULD** to distill frontier teacher models (e.g., Qwen/Llama/DeepSeek) into Aurelius even when vocabularies differ.

### 3.2 Natural Gradient, K-FAC, SOAP & RegMean Model Merging
* **Exact Equations:**
  * **Natural Gradient Descent:** $\theta_{t+1} = \theta_t - \eta F(\theta_t)^{-1} \nabla \mathcal{L}(\theta_t)$, where $F = \mathbb{E}[\nabla \log p \nabla \log p^\top]$ is the Fisher Information Matrix (FIM).
  * **K-FAC:** Approximates layer-$l$ Fisher block as Kronecker product $F_l \approx \mathbb{E}[a_{l-1} a_{l-1}^\top] \otimes \mathbb{E}[g_l g_l^\top] = A_{l-1} \otimes G_l$, so $F_l^{-1} \nabla W_l \approx G_l^{-1} \nabla W_l A_{l-1}^{-1}$.
  * **SOAP:** Runs AdamW in the **eigenbasis** of Shampoo's preconditioner ($L_t = Q_L \Lambda_L Q_L^\top$, $R_t = Q_R \Lambda_R Q_R^\top$), rotating gradients $G' = Q_L^\top G Q_R$ before element-wise Adam moments.
  * **RegMean (Closed-Form Linear Regression Merging):** Given $K$ models with weights $W_k$ and input Gram matrices $X_k^\top X_k$:
    $$W_{\text{merged}} = \left(\sum_{k=1}^K X_k^\top X_k + \lambda I\right)^{-1} \sum_{k=1}^K (X_k^\top X_k) W_k$$
* **Aurelius Mapping:**
  * Use **SOAP** for 2x–3x faster wall-clock convergence on constrained runs, and **RegMean** to merge specialized Aurelius domain checkpoints (math, code, reasoning) without retraining.

---

## 4. Dynamical Systems, Contraction Theory & Numerical Analysis

### 4.1 Deep Equilibrium Models (DEQs) & Banach Fixed-Point Theorem
* **Exact Equations:**
  * **DEQ Fixed Point:** $z^\star = f_\theta(z^\star, x)$.
  * **Banach Fixed-Point Theorem:** If $\|f_\theta(z_1, x) - f_\theta(z_2, x)\| \le L \|z_1 - z_2\|$ with Lipschitz constant $L < 1$, then $z^\star$ is unique and Picard iteration $z_{k+1} = f_\theta(z_k, x)$ converges exponentially:
    $$\|z_k - z^\star\| \le \frac{L^k}{1 - L} \|z_1 - z_0\|$$
  * **Implicit Differentiation (IFT):**
    $$\frac{\partial \mathcal{L}}{\partial \theta} = \frac{\partial \mathcal{L}}{\partial z^\star} \left(I - \frac{\partial f_\theta(z^\star, x)}{\partial z^\star}\right)^{-1} \frac{\partial f_\theta(z^\star, x)}{\partial \theta}$$
    requiring **$O(1)$ memory** in depth.

### 4.2 Anderson Acceleration & Damped Relaxation for Looped Transformers
* **Exact Equations:**
  * **Damped Relaxation:** $z_{k+1} = (1 - \beta) z_k + \beta f_\theta(z_k, x)$ (stabilizes $L \ge 1$ systems).
  * **Anderson Acceleration (history window $m$):** Define residuals $g_k = f_\theta(z_k, x) - z_k$. Solve the small $m \times m$ least-squares problem:
    $$\alpha^{(k)} = \arg\min_{\sum_{j=0}^{m_k} \alpha_j = 1} \left\| \sum_{j=0}^{m_k} \alpha_j g_{k - m_k + j} \right\|_2^2$$
    and update $z_{k+1} = \sum_{j=0}^{m_k} \alpha_j^{(k)} f_\theta(z_{k - m_k + j}, x)$.
* **Complexity Bounds:**
  * Overhead per step: $O(m^2 d + m^3)$ with $m \in [3, 5]$, negligible compared to Transformer layer $O(d^2)$, while cutting loop iterations from 30–50 down to 5–10.
* **Aurelius Mapping:**
  * **Looped Transformer / Latent Reasoning:** Apply Anderson Acceleration + spectral-norm contraction ($L < 1$) to Aurelius recurrent-depth blocks for test-time compute scaling without parameter growth.

---

## 5. Coding Theory, Lattice Geometry & Signal Processing

### 5.1 Walsh-Hadamard Incoherence & Johnson-Lindenstrauss (JL)
* **Exact Equations:**
  * **Randomized Hadamard Transform (RHT):** $\tilde{W} = D_1 H_n D_2 W$, where $H_n$ is the $n \times n$ Walsh-Hadamard matrix ($H_n H_n^\top = n I_n$) and $D_1, D_2$ are random $\pm 1$ diagonal sign matrices.
  * **Johnson-Lindenstrauss Lemma:** For $N$ vectors in $\mathbb{R}^d$, a random projection $\Phi \in \mathbb{R}^{k \times d}$ with $k = O(\varepsilon^{-2} \ln N)$ preserves all pairwise distances within $(1 \pm \varepsilon)$ with high probability.
* **Complexity Bounds:**
  * Fast Walsh-Hadamard Transform (FWHT): $O(d \log d)$ vs $O(d^2)$ for dense orthogonal rotation.

### 5.2 $E_8$ Lattice Quantization (QuIP#) & Trellis Coding (QTIP)
* **Exact Equations:**
  * **$E_8$ Lattice:** $E_8 = \{x \in \mathbb{Z}^8 \cup (\mathbb{Z} + \frac{1}{2})^8 : \sum_{i=1}^8 x_i \equiv 0 \pmod 2\}$, achieving the densest sphere packing in $\mathbb{R}^8$ ($\Delta_8 = \frac{\pi^4}{384}$).
  * **QTIP (Trellis-Coded Quantization):** Uses a stateful trellis with $2^S$ states and bitshift transitions to quantize $d > 100$ dimensions with $O(1)$ codebook lookup memory (compute-based lookup-free codes), decoupling effective dimension from codebook size $2^{R \cdot d}$.
* **Aurelius Mapping:**
  * **2-bit Weights & $k_2v_2$ KV Cache:** Apply FWHT incoherence + $E_8$ lattice VQ (or QTIP bitshift trellis) to compress Aurelius weights and KV cache by 4x–8x with minimal perplexity loss.

---

## 6. Information Theory, MDL & Bandit Optimization

### 6.1 Minimum Description Length (MDL) & RHO-1 Excess-Loss Selective Training
* **Exact Equations:**
  * **Two-Part MDL:** $L(D, M) = L(M) + L(D \mid M)$, where $L(D \mid M) = -\sum_{t} \log_2 P_M(x_t \mid x_{<t})$ is the cross-entropy code length in bits.
  * **RHO-1 Excess Loss:** Given a reference model $M_{\text{ref}}$ (trained on high-quality target distribution) and current/baseline model $M_\theta$:
    $$\Delta \mathcal{L}(x_t) = \mathcal{L}_{M_\theta}(x_t) - \mathcal{L}_{M_{\text{ref}}}(x_t)$$
    Tokens with $\Delta \mathcal{L}(x_t)$ in the top-$k\%$ are trained; low-excess-loss (already learned or noisy/unlearnable) tokens are masked out.

### 6.2 Online Curriculum Mixing: EXP3, UCB & Thompson Sampling
* **Exact Equations:**
  * **UCB1:** Select domain/curriculum arm $a_t = \arg\max_a \left(\hat{\mu}_a(t) + \sqrt{\frac{2 \ln t}{N_a(t)}}\right)$, achieving $O(\sqrt{K T \ln T})$ regret.
  * **EXP3 (Adversarial Bandits):** Maintain weights $w_a(t)$, sample $p_a(t) = (1 - \gamma)\frac{w_a(t)}{\sum_b w_b(t)} + \frac{\gamma}{K}$, update $w_{a_t}(t+1) = w_{a_t}(t) \exp(\gamma \hat{r}_{a_t}(t) / K)$ with importance-weighted reward $\hat{r}_{a_t} = r_{a_t} / p_{a_t}(t)$. Regret bound: $O(\sqrt{T K \ln K})$.
  * **Thompson Sampling:** Sample $\theta_a \sim \text{Posterior}_a(t)$ (e.g., Beta/Gaussian), pick $\arg\max_a \theta_a$.
* **Aurelius Mapping:**
  * **10x Data Efficiency:** Combine **RHO-1 excess-loss token masking** with **EXP3/UCB online curriculum mixing** over domain mixtures (code, math, reasoning, web) to eliminate wasted gradient steps on redundant tokens.
