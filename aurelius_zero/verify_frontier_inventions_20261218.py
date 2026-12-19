#!/usr/bin/env python3
"""CPU-only mathematical & PyTorch verification suite for the 6 Aurelius frontier inventions.

Writes exact numerical receipts to:
  /home/aurelien033/Aurelius/docs/reports/frontier_inventions_math_verify_20261218.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


OUT_JSON = Path("/home/aurelien033/Aurelius/docs/reports/frontier_inventions_math_verify_20261218.json")


def _apply_rot_2d(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = c * x0 - s * x1
    out[..., 1::2] = s * x0 + c * x1
    return out


def _rot_mat(theta: torch.Tensor) -> torch.Tensor:
    d = theta.shape[-1] * 2
    m = torch.zeros(d, d, dtype=theta.dtype)
    c, s = torch.cos(theta), torch.sin(theta)
    for j in range(d // 2):
        m[2 * j, 2 * j] = c[j]
        m[2 * j, 2 * j + 1] = -s[j]
        m[2 * j + 1, 2 * j] = s[j]
        m[2 * j + 1, 2 * j + 1] = c[j]
    return m


def _polar_express_5(X: torch.Tensor, steps: int = 5) -> torch.Tensor:
    coeffs = [
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    ]
    n = X.shape[1]
    Y = X / (X.norm() + 1e-8)
    eye_n = torch.eye(n, dtype=Y.dtype)
    for a, b, c in coeffs[:steps]:
        A = Y.T @ Y
        Y = Y @ (a * eye_n + b * A + c * (A @ A))
    return Y


def verify_spinor_gdn() -> dict:
    torch.manual_seed(42)
    T, D = 32, 16
    q = torch.randn(T, D, dtype=torch.float64)
    k = F.normalize(torch.randn(T, D, dtype=torch.float64), dim=-1)
    v = torch.randn(T, D, dtype=torch.float64)
    alpha = torch.sigmoid(torch.randn(T, dtype=torch.float64) + 2.0)
    beta = 2.0 * torch.sigmoid(torch.randn(T, dtype=torch.float64))
    Theta = torch.randn(T, D // 2, dtype=torch.float64) * 0.7
    Psi = torch.randn(T, D // 2, dtype=torch.float64) * 0.7

    # Explicit bilateral recurrence
    S = torch.zeros(D, D, dtype=torch.float64)
    I = torch.eye(D, dtype=torch.float64)
    y_direct = []
    for t in range(T):
        Rt = _rot_mat(Theta[t])
        Rp = _rot_mat(Psi[t])
        H = I - beta[t] * torch.outer(k[t], k[t])
        S = alpha[t] * (Rt @ S @ H @ Rp.T) + beta[t] * torch.outer(v[t], Rp @ k[t])
        y_direct.append(S @ q[t])
    y_direct = torch.stack(y_direct)

    # Gauge-transformed standard GDN recurrence (FP64 mod-2pi cumulative phase)
    two_pi = 2.0 * math.pi
    Phi = torch.remainder(torch.cumsum(Theta, dim=0), two_pi)
    Omega = torch.remainder(torch.cumsum(Psi, dim=0), two_pi)
    Omega_prev = torch.cat([torch.zeros(1, D // 2, dtype=torch.float64), Omega[:-1]], dim=0)

    k_tilde = _apply_rot_2d(-Omega_prev, k)
    v_tilde = _apply_rot_2d(-Phi, v)
    q_tilde = _apply_rot_2d(-Omega, q)

    St = torch.zeros(D, D, dtype=torch.float64)
    y_gauge = []
    for t in range(T):
        H_tilde = I - beta[t] * torch.outer(k_tilde[t], k_tilde[t])
        St = alpha[t] * (St @ H_tilde) + beta[t] * torch.outer(v_tilde[t], k_tilde[t])
        y_gauge.append(_apply_rot_2d(Phi[t], St @ q_tilde[t]))
    y_gauge = torch.stack(y_gauge)

    max_abs_err = float((y_direct - y_gauge).abs().max().item())
    assert max_abs_err < 1e-13, f"Spinor-GDN gauge equivalence failed: {max_abs_err}"

    # Zero-shock check when gamma_theta = gamma_psi = 0
    gamma_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    gamma_p = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    Phi0 = torch.remainder(torch.cumsum(torch.tanh(gamma_t) * Theta, dim=0), two_pi)
    Om0 = torch.remainder(torch.cumsum(torch.tanh(gamma_p) * Psi, dim=0), two_pi)
    Om0_prev = torch.cat([torch.zeros(1, D // 2, dtype=torch.float64), Om0[:-1]], dim=0)
    k0 = _apply_rot_2d(-Om0_prev, k)
    v0 = _apply_rot_2d(-Phi0, v)
    q0 = _apply_rot_2d(-Om0, q)
    S0 = torch.zeros(D, D, dtype=torch.float64)
    y0 = []
    for t in range(T):
        S0 = alpha[t] * (S0 @ (I - beta[t] * torch.outer(k0[t], k0[t]))) + beta[t] * torch.outer(v0[t], k0[t])
        y0.append(_apply_rot_2d(Phi0[t], S0 @ q0[t]))
    y0 = torch.stack(y0)
    S_std = torch.zeros(D, D, dtype=torch.float64)
    y_std = []
    for t in range(T):
        S_std = alpha[t] * (S_std @ (I - beta[t] * torch.outer(k[t], k[t]))) + beta[t] * torch.outer(v[t], k[t])
        y_std.append(S_std @ q[t])
    y_std = torch.stack(y_std)
    zero_shock_err = float((y0 - y_std).abs().max().item())
    assert zero_shock_err == 0.0, f"Spinor-GDN zero-shock failed: {zero_shock_err}"

    # Autograd finiteness through both rotor gates
    loss0 = (y0.pow(2).sum() + (y0 * torch.randn_like(y0)).sum())
    loss0.backward()
    assert gamma_t.grad is not None and torch.isfinite(gamma_t.grad).all()
    assert gamma_p.grad is not None and torch.isfinite(gamma_p.grad).all()

    # Transition matrix spectral & non-Abelian commutator check
    Rp0 = _rot_mat(Psi[0])
    H0 = I - beta[0] * torch.outer(k[0], k[0])
    M_right = H0 @ Rp0.T
    eigs = torch.linalg.eigvals(M_right)
    spectral_radius = float(eigs.abs().max().item())
    max_imag_eig = float(eigs.imag.abs().max().item())
    commutator_norm = float(torch.linalg.norm(H0 @ Rp0.T - Rp0.T @ H0).item())
    assert spectral_radius <= 1.0 + 1e-12

    # Exact non-Abelian S_3 group relations in 2D
    r_mat = _rot_mat(torch.tensor([2.0 * math.pi / 3.0], dtype=torch.float64))
    e2 = torch.tensor([0.0, 1.0], dtype=torch.float64)
    s_mat = torch.eye(2, dtype=torch.float64) - 2.0 * torch.outer(e2, e2)
    err_r3 = float((r_mat @ r_mat @ r_mat - torch.eye(2, dtype=torch.float64)).abs().max().item())
    err_s2 = float((s_mat @ s_mat - torch.eye(2, dtype=torch.float64)).abs().max().item())
    err_srs = float((s_mat @ r_mat @ s_mat - r_mat.T).abs().max().item())
    non_abelian_gap = float((s_mat @ r_mat - r_mat @ s_mat).abs().max().item())
    assert err_r3 < 1e-14 and err_s2 < 1e-14 and err_srs < 1e-14 and non_abelian_gap > 1.0

    return {
        "pass": True,
        "gauge_vs_explicit_max_abs_err": max_abs_err,
        "zero_shock_err": zero_shock_err,
        "autograd_finite": True,
        "spectral_radius": round(spectral_radius, 6),
        "max_imag_eig": round(max_imag_eig, 6),
        "commutator_fro_norm": round(commutator_norm, 6),
        "s3_err_r3": err_r3,
        "s3_err_s2": err_s2,
        "s3_err_srs_eq_rinv": err_srs,
        "s3_non_abelian_gap": round(non_abelian_gap, 6),
    }


def verify_relph_symploop() -> dict:
    torch.manual_seed(42)
    dim = 32
    eigs = torch.logspace(math.log10(0.01), math.log10(1.8), dim, dtype=torch.float64)
    Q_orth, _ = torch.linalg.qr(torch.randn(dim, dim, dtype=torch.float64))
    H_mat = Q_orth @ torch.diag(eigs) @ Q_orth.T

    # 1) Exact nonlinear Liouville determinant in conservative limit (gamma=1)
    def rel_symp_step(qp: torch.Tensor, eta: float = 0.5, beta: float = 0.5, c: float = 2.0) -> torch.Tensor:
        q, p = qp[:dim], qp[dim:]
        f = -(H_mat @ q + 0.1 * (q @ q) * q)
        p_next = p + eta * f
        v_next = p_next / torch.sqrt(1.0 + (p_next @ p_next) / (c * c))
        q_next = q + beta * v_next
        return torch.cat([q_next, p_next], dim=0)

    qp0 = torch.randn(2 * dim, dtype=torch.float64)
    J_rel = torch.autograd.functional.jacobian(rel_symp_step, qp0)
    det_liouville = float(torch.linalg.det(J_rel).item())
    assert abs(det_liouville - 1.0) < 1e-10, f"Liouville violation: {det_liouville}"

    # 2) Depth acceleration on ill-conditioned spectrum kappa = 180
    lmin, lmax = 0.01, 1.8
    kappa = lmax / lmin
    eta_opt = (2.0 / (math.sqrt(lmax) + math.sqrt(lmin))) ** 2
    gamma_opt = ((math.sqrt(lmax) - math.sqrt(lmin)) / (math.sqrt(lmax) + math.sqrt(lmin))) ** 2
    rho_euler_opt = (kappa - 1.0) / (kappa + 1.0)
    rho_symp_opt = (math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)
    steps_euler = math.ceil(math.log(1e-3) / math.log(rho_euler_opt))
    steps_symp = math.ceil(math.log(1e-3) / math.log(rho_symp_opt))
    depth_accel = math.log(rho_symp_opt) / math.log(rho_euler_opt)

    # 3) Explosive quartic potential: Euler & non-rel Heavy-Ball -> NaN;
    #    RelPH with partial damping (g_k=0.4*gamma) -> period-2 limit cycle (0.4787, align=-1.0);
    #    RelPH with Cauchy-midpoint brake (eta_brake=0.5*eta/(1+gamma)) -> monotonic laminar convergence!
    def run_quartic(mode: str, K: int = 64):
        torch.manual_seed(0)
        q = torch.randn(dim, dtype=torch.float64)
        p = torch.zeros(dim, dtype=torch.float64)
        c_val = 1.5
        hist = {}
        last_align = 0.0
        for k in range(1, K + 1):
            f = -(H_mat @ q + 0.1 * (q @ q) * q)
            if mode == "euler":
                q = q + (2.0 / (lmin + lmax)) * f
            elif mode == "heavy_ball":
                p = gamma_opt * p + eta_opt * f
                q = q + p
            elif mode == "relph_naive_brake":
                align = float(((p @ f) / (p.norm() * f.norm() + 1e-12)).item())
                last_align = align
                g_k = gamma_opt * (0.4 if align < 0 else 1.0)
                f_eff = f / math.sqrt(1.0 + float(f @ f) / (c_val * c_val * 4.0))
                p = g_k * p + eta_opt * f_eff
                v = p / math.sqrt(1.0 + float(p @ p) / (c_val * c_val))
                q = q + v
            elif mode == "relph_cauchy_brake":
                align = float(((p @ f) / (p.norm() * f.norm() + 1e-12)).item())
                last_align = align
                f_eff = f / math.sqrt(1.0 + float(f @ f) / (c_val * c_val * 4.0))
                if align < 0:
                    p = (0.5 * eta_opt / (1.0 + gamma_opt)) * f_eff
                else:
                    p = gamma_opt * p + eta_opt * f_eff
                v = p / math.sqrt(1.0 + float(p @ p) / (c_val * c_val))
                q = q + v
            if k in (4, 8, 16, 32, 64):
                val = float(q.norm().item())
                hist[str(k)] = "nan" if not math.isfinite(val) else round(val, 6)
        return hist, round(last_align, 4)

    h_eul, _ = run_quartic("euler", 16)
    h_hb, _ = run_quartic("heavy_ball", 16)
    h_naive, al_naive = run_quartic("relph_naive_brake", 64)
    h_cauchy, al_cauchy = run_quartic("relph_cauchy_brake", 64)

    assert h_eul["16"] == "nan" and h_hb["16"] == "nan"
    assert isinstance(h_cauchy["64"], float) and h_cauchy["64"] < 0.1
    assert al_cauchy > 0.90, f"Expected laminar align > 0.90, got {al_cauchy}"

    # 4) Zero-shock on 4-stream xHC when alpha_relph = 0
    x4 = torch.randn(2, 8, 4, 16)
    delta = torch.randn(2, 8, 16)
    alpha_z = torch.zeros(1)
    p_s0 = torch.zeros(2, 8, 16)
    p_next = torch.tanh(alpha_z) * p_s0 + delta
    y_zero = x4.clone()
    y_zero[:, :, 0, :] = x4[:, :, 0, :] + p_next
    y_base = x4.clone()
    y_base[:, :, 0, :] = x4[:, :, 0, :] + delta
    zs_err = float((y_zero - y_base).abs().max().item())
    assert zs_err == 0.0

    return {
        "pass": True,
        "liouville_det_j": round(det_liouville, 12),
        "kappa": kappa,
        "rho_euler_opt": round(rho_euler_opt, 5),
        "rho_symp_opt": round(rho_symp_opt, 5),
        "steps_to_1e3_euler": steps_euler,
        "steps_to_1e3_symp": steps_symp,
        "depth_accel_factor": round(depth_accel, 2),
        "quartic_euler": h_eul,
        "quartic_heavy_ball": h_hb,
        "quartic_naive_brake_limit_cycle": {"norms": h_naive, "final_align": al_naive},
        "quartic_cauchy_brake": {"norms": h_cauchy, "final_align": al_cauchy},
        "xhc_zero_shock_err": zs_err,
    }


def verify_twotier_q4_cs_engram() -> dict:
    np.random.seed(42)
    N_slots = 4096
    M_ngrams = int(round(N_slots * 7.63))
    D_eng = 32
    ranks = np.arange(1, M_ngrams + 1, dtype=np.float64)
    probs = ranks ** (-1.05)
    probs /= probs.sum()
    true_E = np.random.randn(M_ngrams, D_eng) / math.sqrt(D_eng)

    def snr_cos(gt, est):
        sig = np.mean(np.sum(gt ** 2, axis=-1))
        noi = np.mean(np.sum((est - gt) ** 2, axis=-1))
        cos = float(np.mean(np.sum(est * gt, axis=-1) / (np.linalg.norm(est, axis=-1) * np.linalg.norm(gt, axis=-1) + 1e-12)))
        return round(10.0 * math.log10(sig / max(noi, 1e-12)), 2), round(cos, 4)

    def q4_sim(mat):
        amax = np.maximum(np.max(np.abs(mat), axis=-1, keepdims=True), 1e-8)
        scale = amax / 7.0
        return np.round(mat / scale).clip(-7, 7) * scale

    # 1) Shannon falsification of naive H=3 split at same VRAM (pwr=0.0)
    h1 = np.random.randint(0, N_slots, size=M_ngrams)
    t1 = np.zeros((N_slots, D_eng))
    np.add.at(t1, h1, true_E)
    q_uni = np.random.choice(M_ngrams, size=4000, replace=False)
    snr_h1, cos_h1 = snr_cos(true_E[q_uni], t1[h1[q_uni]])

    N_per = N_slots // 3
    t3 = [np.zeros((N_per, D_eng)) for _ in range(3)]
    h3 = [np.random.randint(0, N_per, size=M_ngrams) for _ in range(3)]
    s3 = [np.random.choice([-1.0, 1.0], size=(M_ngrams, D_eng)) for _ in range(3)]
    for r in range(3):
        np.add.at(t3[r], h3[r], s3[r] * true_E)
    v3 = np.stack([s3[r][q_uni] * t3[r][h3[r][q_uni]] for r in range(3)], axis=1)
    snr_h3_mean, cos_h3_mean = snr_cos(true_E[q_uni], v3.mean(axis=1))
    assert abs(snr_h3_mean - snr_h1) < 0.5, "Expected Shannon conservation (~0 dB) for naive H-split"

    # 2) Same BF16 64MiB budget: TwoTier (25% exact heavy hitters + 75% signed CS tail)
    amp_bf16 = (probs / probs.mean()) ** 0.35
    Ew_bf16 = true_E * amp_bf16[:, None]
    q_zipf = np.random.choice(M_ngrams, size=10000, replace=True, p=probs)
    q_tail = np.random.choice(np.arange(1024, M_ngrams), size=5000, replace=False)
    tb = np.zeros((N_slots, D_eng))
    np.add.at(tb, h1, Ew_bf16)
    K_hh_b = int(N_slots * 0.25)
    N_tail_b = N_slots - K_hh_b
    h_tb = np.random.randint(0, N_tail_b, size=M_ngrams - K_hh_b)
    s_tb = np.random.choice([-1.0, 1.0], size=(M_ngrams - K_hh_b, D_eng))
    tab_tb = np.zeros((N_tail_b, D_eng))
    np.add.at(tab_tb, h_tb, s_tb * Ew_bf16[K_hh_b:])

    def eval_tt(q_idx, tab_hh, tab_tail, h_t, s_t, K_hh, Ew):
        return np.where(
            (q_idx < K_hh)[:, None],
            tab_hh[np.minimum(q_idx, K_hh - 1)],
            s_t[np.maximum(q_idx - K_hh, 0)] * tab_tail[h_t[np.maximum(q_idx - K_hh, 0)]],
        )

    bf16_base_z, bf16_base_zc = snr_cos(Ew_bf16[q_zipf], tb[h1[q_zipf]])
    bf16_tt_z, bf16_tt_zc = snr_cos(Ew_bf16[q_zipf], eval_tt(q_zipf, Ew_bf16[:K_hh_b], tab_tb, h_tb, s_tb, K_hh_b, Ew_bf16))

    # 3) Same byte budget via 4-bit per-row quantization (3.5x effective slots)
    q4_gains = {}
    for pwr in (0.25, 0.50):
        amp = (probs / probs.mean()) ** pwr
        Ew = true_E * amp[:, None]
        tb_q = np.zeros((N_slots, D_eng))
        np.add.at(tb_q, h1, Ew)
        N_eff = int(N_slots * 3.5)
        K_hh = int(N_eff * 0.25)
        N_tail = N_eff - K_hh
        hh_q = q4_sim(Ew[:K_hh])
        ht = np.random.randint(0, N_tail, size=M_ngrams - K_hh)
        st = np.random.choice([-1.0, 1.0], size=(M_ngrams - K_hh, D_eng))
        tt = np.zeros((N_tail, D_eng))
        np.add.at(tt, ht, st * Ew[K_hh:])
        tt_q = q4_sim(tt)
        sz_b, cz_b = snr_cos(Ew[q_zipf], tb_q[h1[q_zipf]])
        sz_p, cz_p = snr_cos(Ew[q_zipf], eval_tt(q_zipf, hh_q, tt_q, ht, st, K_hh, Ew))
        st_b, ct_b = snr_cos(Ew[q_tail], tb_q[h1[q_tail]])
        st_p, ct_p = snr_cos(Ew[q_tail], eval_tt(q_tail, hh_q, tt_q, ht, st, K_hh, Ew))
        q4_gains[f"pwr_{pwr}"] = {
            "zipf_base_db": sz_b, "zipf_q4_cs_db": sz_p, "zipf_gain_db": round(sz_p - sz_b, 2),
            "zipf_base_cos": cz_b, "zipf_q4_cs_cos": cz_p,
            "tail_base_db": st_b, "tail_q4_cs_db": st_p, "tail_gain_db": round(st_p - st_b, 2),
            "tail_base_cos": ct_b, "tail_q4_cs_cos": ct_p,
        }

    assert q4_gains["pwr_0.25"]["zipf_gain_db"] > 8.0
    assert q4_gains["pwr_0.5"]["tail_gain_db"] > 10.0

    return {
        "pass": True,
        "shannon_falsification_naive_h_split": {
            "h1_snr_db": snr_h1, "h1_cos": cos_h1,
            "h3_mean_snr_db": snr_h3_mean, "h3_mean_cos": cos_h3_mean,
            "delta_db": round(snr_h3_mean - snr_h1, 2),
        },
        "same_bf16_64mib_twotier_25pct": {
            "base_zipf_db": bf16_base_z, "twotier_zipf_db": bf16_tt_z,
            "gain_db": round(bf16_tt_z - bf16_base_z, 2),
            "base_cos": bf16_base_zc, "twotier_cos": bf16_tt_zc,
        },
        "same_byte_budget_q4_twotier_cs": q4_gains,
    }


def verify_adaptive_regpolar_muon() -> dict:
    torch.manual_seed(42)
    m, n = 128, 64

    def reg_pe5(X: torch.Tensor, tau: float) -> torch.Tensor:
        if tau <= 0.0:
            return _polar_express_5(X, steps=5)
        Z = torch.cat([X, tau * torch.eye(n, dtype=X.dtype)], dim=0)
        return _polar_express_5(Z, steps=5)[:m, :]

    rows = []
    for regime, rank, load_ratio, noise_std in [
        ("dense_load_1.0x", 48, 1.0, 0.03),
        ("moderate_moe_0.5x", 16, 0.5, 0.08),
        ("rare_tail_moe_0.2x", 8, 0.2, 0.15),
    ]:
        U_s, _ = torch.linalg.qr(torch.randn(m, rank, dtype=torch.float64))
        V_s, _ = torch.linalg.qr(torch.randn(n, rank, dtype=torch.float64))
        G_sig = U_s @ torch.diag(torch.linspace(1.5, 4.0, rank, dtype=torch.float64)) @ V_s.T
        U_true = U_s @ V_s.T
        G_noisy = G_sig + noise_std * torch.randn(m, n, dtype=torch.float64)
        tau_adapt = 0.0 if load_ratio >= 1.0 else (0.5 * (1.0 / math.sqrt(load_ratio) - 1.0) * (G_noisy.norm().item() / math.sqrt(n)))
        u_raw = _polar_express_5(G_noisy, steps=5)
        u_adp = reg_pe5(G_noisy, tau_adapt)
        U_g, S_g, Vh_g = torch.linalg.svd(G_noisy, full_matrices=False)
        u_svd = U_g @ torch.diag(S_g / torch.sqrt(S_g ** 2 + tau_adapt ** 2)) @ Vh_g

        def cos_t(U):
            return float((U * U_true).sum().item() / (U.norm().item() * U_true.norm().item() + 1e-12))

        def noise_e(U):
            proj = U_s @ (U_s.T @ U)
            return float((U - proj).norm().item() / (U.norm().item() + 1e-12))

        rows.append({
            "regime": regime,
            "tau_adapt": round(tau_adapt, 4),
            "raw_cos": round(cos_t(u_raw), 4),
            "regpolar_cos": round(cos_t(u_adp), 4),
            "svd_oracle_cos": round(cos_t(u_svd), 4),
            "cos_delta": round(cos_t(u_adp) - cos_t(u_raw), 4),
            "raw_noise_frac": round(noise_e(u_raw), 4),
            "regpolar_noise_frac": round(noise_e(u_adp), 4),
        })

    assert rows[0]["cos_delta"] == 0.0
    assert rows[2]["cos_delta"] > 0.04
    assert abs(rows[2]["regpolar_cos"] - rows[2]["svd_oracle_cos"]) < 0.02
    return {"pass": True, "regimes": rows}


def verify_dualot_moe() -> dict:
    np.random.seed(42)
    E, N = 28, 4096
    target = np.full(E, 1.0 / E)
    mu1 = np.random.randn(E) * 1.5
    mu2 = np.random.randn(E) * 2.5

    def sim(mode: str, lr: float, steps: int = 80):
        b = np.zeros(E)
        tvs, mls = [], []
        for s in range(steps):
            mu = mu1 if s < 25 else mu2
            logits = mu[None, :] + np.random.randn(N, E)
            el = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs = el / el.sum(axis=-1, keepdims=True)
            if mode == "bang_bang_prob":
                idx = np.argmax(probs + b[None, :], axis=-1)
                load = np.bincount(idx, minlength=E) / N
                b = b + lr * np.sign(target - load)
                b -= b.mean()
            else:
                scores = logits + b[None, :]
                es = np.exp(scores - scores.max(axis=-1, keepdims=True))
                ps = es / es.sum(axis=-1, keepdims=True)
                idx = np.argmax(scores, axis=-1)
                load = np.bincount(idx, minlength=E) / N
                soft_load = ps.mean(axis=0)
                eps = 0.05 / E
                b = b - lr * np.log((soft_load + eps) / (target + eps))
                b -= b.mean()
            tvs.append(0.5 * float(np.abs(load - target).sum()))
            mls.append(float(load.max() * E))
        return {
            "pre_tv": round(float(np.mean(tvs[15:25])), 4),
            "post_shift_5step_tv": round(tvs[30], 4),
            "post_shift_5step_maxload": round(mls[30], 2),
            "final_tv": round(float(np.mean(tvs[60:])), 4),
            "final_maxload": round(float(np.mean(mls[60:])), 2),
        }

    bb = sim("bang_bang_prob", 2e-4)
    ot = sim("dual_ot_soft", 0.8)
    assert ot["post_shift_5step_tv"] < 0.08 and ot["final_maxload"] < 1.35

    # Affinity vs balance Pareto sweep
    logits_p = mu1[None, :] + np.random.randn(N, E)
    oracle_aff = float(logits_p.max(axis=-1).mean())
    pareto = []
    for eta in (0.0, 0.05, 0.15, 0.30, 0.80):
        b = np.zeros(E)
        for _ in range(10):
            sc = logits_p + b[None, :]
            es = np.exp(sc - sc.max(axis=-1, keepdims=True))
            ps = es / es.sum(axis=-1, keepdims=True)
            b -= eta * np.log((ps.mean(axis=0) + 0.05 / E) / (target + 0.05 / E))
            b -= b.mean()
        idx = np.argmax(logits_p + b[None, :], axis=-1)
        load = np.bincount(idx, minlength=E) / N
        aff = float(logits_p[np.arange(N), idx].mean())
        pareto.append({
            "eta": eta,
            "tv": round(0.5 * float(np.abs(load - target).sum()), 4),
            "maxload": round(float(load.max() * E), 2),
            "affinity_retention": round(aff / oracle_aff, 4),
        })

    return {"pass": True, "bang_bang_2e4": bb, "dual_ot_soft_08": ot, "pareto_eta_sweep": pareto}


def verify_phantom_deq_and_fd_halt() -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    d_h = 32
    phantom_rows = []
    for rho in (0.30, 0.50, 0.70, 0.85):
        M = torch.randn(d_h, d_h, dtype=torch.float64)
        U, _, Vh = torch.linalg.svd(M)
        W0 = (U @ torch.diag(torch.linspace(0.2 * rho, rho, d_h, dtype=torch.float64)) @ Vh).detach()
        x = torch.randn(16, d_h, dtype=torch.float64)
        y_tgt = torch.randn(16, d_h, dtype=torch.float64)

        def get_grad(unroll: int, K: int = 6):
            W = W0.clone().requires_grad_(True)
            h = torch.zeros_like(x)
            with torch.no_grad():
                for _ in range(K - unroll):
                    h = torch.tanh(h @ W.T + x)
            h = h.detach()
            for _ in range(unroll):
                h = torch.tanh(h @ W.T + x)
            (0.5 * (h - y_tgt).pow(2).mean()).backward()
            return W.grad.clone()

        ge = get_grad(6)
        g1 = get_grad(1)
        g2 = get_grad(2)
        c1 = float((g1 * ge).sum().item() / (g1.norm().item() * ge.norm().item()))
        c2 = float((g2 * ge).sum().item() / (g2.norm().item() * ge.norm().item()))
        assert c1 > 0.90 and c2 > 0.98
        phantom_rows.append({"rho": rho, "phantom1_cos": round(c1, 4), "phantom2_cos": round(c2, 4)})

    # FD-Halt (Jensen-Shannon epistemic) vs Entropy halting
    V = 64
    def softmax(z):
        e = np.exp(z - z.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    def ent(p):
        return -np.sum(p * np.log(p + 1e-12), axis=-1)
    def js_div(p, q):
        m = 0.5 * (p + q)
        return 0.5 * (np.sum(p * np.log((p + 1e-12) / (m + 1e-12)), axis=-1) + np.sum(q * np.log((q + 1e-12) / (m + 1e-12)), axis=-1))

    l_e1 = np.random.randn(500, V) * 0.5; l_e1[:, 0] += 6.0
    l_e2 = l_e1 + np.random.randn(500, V) * 0.05
    l_a1 = np.full((250, V), -10.0); l_a1[:, :12] = np.random.randn(250, 12) * 0.2
    l_a2 = l_a1 + np.random.randn(250, V) * 0.05
    l_r1 = np.full((250, V), -10.0); l_r1[:, :12] = np.random.randn(250, 12) * 0.4
    l_r2 = l_r1.copy(); l_r2[:, 5] += 4.5
    p1 = np.vstack([softmax(l_e1), softmax(l_a1), softmax(l_r1)])
    p2 = np.vstack([softmax(l_e2), softmax(l_a2), softmax(l_r2)])
    ce = ent(p2) > 1.0
    cf = js_div(p2, p1) > 0.05
    assert cf[500:750].mean() == 0.0 and cf[750:].mean() == 1.0

    return {
        "pass": True,
        "phantom_deq_k6": phantom_rows,
        "entropy_halt_continue": {
            "easy": round(float(ce[:500].mean()), 4),
            "aleatoric_waste": round(float(ce[500:750].mean()), 4),
            "epistemic_need": round(float(ce[750:].mean()), 4),
        },
        "fd_halt_js_continue": {
            "easy": round(float(cf[:500].mean()), 4),
            "aleatoric_waste": round(float(cf[500:750].mean()), 4),
            "epistemic_need": round(float(cf[750:].mean()), 4),
        },
    }


def main() -> None:
    report = {
        "suite": "aurelius_frontier_inventions_math_verify_20261218",
        "device": "cpu_fp64",
        "inventions": {
            "spinor_gdn": verify_spinor_gdn(),
            "relph_symploop": verify_relph_symploop(),
            "twotier_q4_cs_engram": verify_twotier_q4_cs_engram(),
            "adaptive_regpolar_muon": verify_adaptive_regpolar_muon(),
            "dualot_moe": verify_dualot_moe(),
            "phantom_deq_and_fd_halt": verify_phantom_deq_and_fd_halt(),
        },
    }
    all_ok = all(v["pass"] for v in report["inventions"].values())
    report["ALL_FRONTIER_PROOFS_PASS"] = all_ok
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"ALL_FRONTIER_PROOFS_PASS": all_ok, "out": str(OUT_JSON)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
