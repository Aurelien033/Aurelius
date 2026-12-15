# Aurelius-Zero-4B-A1B: Deep Model Analysis & Frontier Equations Blueprint (2026-12-15)

Grounded in live Stage-1 telemetry (`val_loss = 2.1738` at step `22,200`), [DIAG_20000_REPORT.md](file:///home/aurelien033/aurelius_initiative/arch_synthesis/DIAG_20000_REPORT.md), [CKPT_21000_DRIFT_AND_CALIB_EVAL.md](file:///home/aurelien033/aurelius_initiative/arch_synthesis/CKPT_21000_DRIFT_AND_CALIB_EVAL.md), [BENCH_UPGRADES_REPORT.md](file:///home/aurelien033/aurelius_initiative/arch_synthesis/BENCH_UPGRADES_REPORT.md), [ZERO_V3_SHOOTOUT_REPORT.md](file:///home/aurelien033/aurelius_initiative/arch_synthesis/ZERO_V3_SHOOTOUT_REPORT.md), and `fla 0.5.2` kernel availability.

---

## 1. Empirical Bottlenecks of Aurelius-Zero-4B-A1B Today

1. **xHC 4-Stream Symmetry Collapse (`40/40` modules) & `+38.5%` Core/Coda RMS Growth**
   - In `ckpt_step_020000` / `021000`, all 40 `xHCSinkhorn` modules have `erank = 4.0`, `diag_mean = 0.9999` ($M \approx I_4$), and streams 2 & 3 are identically collapsed (`rel_diff = 0.0`). Stream 0 carries `>10×` larger RMS norm (`2741.9` vs `183.4`), while Core (`+38.3%`) and Coda (`+38.7%`) weight RMS drift upward vs Prelude.
2. **GDN Bimodal Memory Horizon & Weak State-Tracking (`MEM_REV = 0.031`)**
   - `a_proj.bias` implies $\alpha \in [0.485, 0.515]$ everywhere, and data-dependent half-lives $\tau = \ln(2)/\operatorname{softplus}(a_{\text{proj}})$ are bimodal ($\le 0.04$ vs `693k`), missing the `10–2000` token reasoning/code band.
   - Standard $\beta_t \in (0, 1)$ restricts state transitions to positive eigenvalues, explaining weak negation/parity/state-tracking (`MEM_REV = 0.031` vs `0.291` for `rank2_deltaproduct_kda` in U3).
3. **Loop Core Under-Differentiation (`6.05%` Pass-0 → Pass-1 Switch; `K=3/4` Degrades)**
   - Only `6.05%` of tokens switch top-1 expert between Pass 0 and Pass 1, and in U5 `K=3` (`0.5076`) and `K=4` (`0.5197`) did not yet beat `K=2` (`0.4965`).
4. **Unactivated High-ROI Features Already Wired in `train_4b_a1b.py`**
   - `--polar-express` (`polar_express_5`), `--use-value-norm-no-gamma`, `--rho1-keep-frac`, and `--attn-logit-softcap` are already implemented in [train_4b_a1b.py](file:///home/aurelien033/aurelius_zero/train_4b_a1b.py) but not yet enabled in [run_stage2_1b_leg.sh](file:///home/aurelien033/aurelius_zero/run_stage2_1b_leg.sh).
5. **MoE Routing & 42-Day Stage-2 GB10 Wall-Clock Constraint**
   - `router_bias` drifted to `[+4.61, +5.74]` in Stage-1 (now fixed with zero-centering + `--router-bias-lr 2e-4` + cooldown freeze), and Stage-2's `122,072` steps (`8B` tokens) need both kernel speedups and high-density data/loss filtering (`--rho1-keep-frac`) to reach post-training weeks sooner.

---

## 2. Frontier Equations & Drop-In Upgrades (2025–2026)

### Eq. 1 — Rank-2 DeltaProduct & Complex/Signed-Eigenvalue KDA
*Solves: GDN state-tracking / negation (`MEM_REV 0.031 → 0.291+`) and finite-state LIFO stack tracking.*

$$S_t = \left(\prod_{j=1}^{n_h} (I - \beta_{t,j} k_{t,j} k_{t,j}^\top)\right)\operatorname{diag}(\alpha_t) S_{t-1} + \sum_{j=1}^{n_h} \beta_{t,j}\tilde{k}_{t,j} v_{t,j}^\top$$

- **Why it works**: Expanding $\beta_{t,j} \in (0, 2)$ allows negative eigenvalues (Householder reflections / sign flips), and $n_h = 2$ steps per token gives diagonal-plus-rank-2 transitions. Complex KDA ($\alpha_t = r_t e^{i\theta_t} \in \mathbb{C}$) adds 2D rotations for group-word/parity tracking.
- **Availability**: `fla 0.5.2` already provides `fla.ops.gated_delta_product.chunk_gated_delta_product(..., num_householder=2)` and `chunk_kda(..., allow_neg_eigval=True)` with `cu_seqlens`. (`--kda-neg-eigval` is now wired for Stage-2; `chunk_gated_delta_product` is the top clean-slate v3 upgrade.)

### Eq. 2 — Ouro Entropy-Regularized Adaptive Halting + Pass-Monotonicity Loss
*Solves: `K=3/4` degrading over `K=2` and aligns pre-training with adaptive vertical test-time compute.*

$$\pi_t^{(k)} = \sigma(w_{\text{halt}}^\top h_t^{(k)}) \prod_{j < k}(1 - \sigma(w_{\text{halt}}^\top h_t^{(j)})), \quad \mathcal{L}_{\text{loop}} = \sum_{k=1}^{R} \pi_t^{(k)}\mathcal{L}_{\text{CE}}^{(k)} - \lambda_H H(\pi_t) + \lambda_{\text{mono}}\sum_{k=1}^{R-1}\operatorname{ReLU}(\mathcal{L}_{\text{CE}}^{(k+1)} - \mathcal{L}_{\text{CE}}^{(k)} + \delta)$$

- **Why it works**: Directly penalizes any pass $k+1$ that has higher CE loss than pass $k$ ($\lambda_{\text{mono}}$) while entropy regularization $-\lambda_H H(\pi_t)$ prevents premature exit collapse.

### Eq. 3 — Titans Surprisal-Momentum Memory Gate
*Solves: Boilerplate tokens overwriting latent scratchpad (`workspace_slots`) and GDN state.*

$$e_t = S_{t-1}^\top k_t - v_t, \quad u_t = \theta_t u_{t-1} - \eta_t e_t k_t^\top, \quad S_t = (1 - \alpha_t) S_{t-1} + u_t$$

$$\gamma_t = \sigma\!\big(w_s^\top [h_t^{(k)} - h_t^{(k-1)}]\big)$$

- **Why it works**: Weighting `workspace_slots` writes by latent surprisal $\gamma_t$ ensures only tokens/steps with high representational change update the shared 8-slot scratchpad.

### Eq. 4 — Moonshot Block AttnRes (`fla.ops.attnres.fused_attnres`) + xHC Stream Orthogonality
*Solves: `+38.5%` Core/Coda RMS growth and `xHC` stream re-collapse.*

$$h_l = \sum_{i=0}^{B(l)} \alpha_{i \to l}\operatorname{RMSNorm}(b_i), \quad \mathcal{L}_{\text{orth-stream}} = \lambda_{\text{os}}\sum_{i < j} \cos^2(h_{:,i}, h_{:,j})$$

- **Why it works**: `fused_attnres` (already in `fla 0.5.2`) normalizes block outputs onto the unit-RMS hypersphere before depth-wise softmax aggregation, eliminating depth-wise magnitude inflation.

### Eq. 5 — NorMuon + Polar Express + Riemannian Hypersphere Retraction
*Solves: Non-uniform neuron-norm updates and BF16 Newton-Schulz sub-optimality.*

$$\hat{O}_t = \operatorname{PolarExpress}(M_t), \quad v_t = \beta_2 v_{t-1} + (1-\beta_2)\operatorname{mean}_{\text{col}}(\hat{O}_t^{\odot 2}), \quad \Delta W_t = -\eta \frac{\hat{O}_t}{\sqrt{v_t} + \epsilon}$$

- **Why it works**: `polar_express_5` is already in `train_4b_a1b.py` (`--polar-express`). Adding NorMuon's lightweight row-wise second-moment scaling $v_t$ equalizes neuron-level update norms on top of spectral orthogonalization.

### Eq. 6 — Router Z-Loss + Cooldown SWA/EMA + D-Loop OPD & Length-Shaped RLVR
*Solves: Router logit blow-up, cooldown variance, and post-training intelligence multiplication.*

$$\mathcal{L}_z = \lambda_z \frac{1}{N}\sum \Big(\log \sum_e e^{z_e}\Big)^2, \quad \mathcal{L}_{\text{D-Loop}} = \operatorname{KL}\!\big(p_\theta(\cdot \mid x, K{=}2) \,\|\, \operatorname{sg}(p_\theta(\cdot \mid x, K{=}4))\big)$$

---

## 3. Prioritized Implementation Roadmap

| Tier | Upgrade | Effort | Expected Impact |
| :--- | :--- | :--- | :--- |
| **Tier 0 (Free 1-flag wins)** | Enable `--polar-express --use-value-norm-no-gamma` in `run_stage2_1b_leg.sh`; enable `--rho1-keep-frac 0.65` in late Stage-2 | 1 line | Better BF16 spectral updates, cleaner GQA value norms, ~35% fewer wasted backward tokens late in Stage-2 |
| **Tier 1 (Before Stage-2)** | NorMuon row-wise scaling, `fused_attnres` Block AttnRes, Ouro halting + pass-monotonicity loss, surprise-gated `ws_write`, router Z-loss | Medium | Cures `+38.5%` RMS drift, forces `K=3/4 < K=2` loss, stabilizes MoE logits |
| **Tier 2 (Post-Training `IM³`)** | D-Loop OPD (`K=4 → K=2`), verifiable RLVR (`aurel_gym_gen.py`) with concise-thinking length shaping, `K=1 + MTP` self-speculative decoding | Medium | Largest benchmark jump on math/code + 2–3× faster inference |
| **Tier 3 (Aurelius-Zero-v3)** | Clean-slate `chunk_gated_delta_product` (`num_householder=2`) + Complex KDA | High | Full finite-state / parity / negation expressivity |
