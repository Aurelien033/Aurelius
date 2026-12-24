#!/usr/bin/env python3
"""Exact Tangent-Space LoRA-Muon v2 (TS-LoRA-Muon) and Hodge-Dual Skewon-SO4.

Implements:
  - LoRAMuon: O(r^2 * (m + n)) Riemannian tangent-space Muon optimizer for
    LoRALinear, PassAwareLoRALinear, and BatchedLoRAExperts.
  - hodge_skewon_msign_so4: Zero-matmul closed-form polar factor on so(4).
  - SkewonSO4: Closed-form SO(4) spectral steepest descent with Rodrigues
    geodesic exponential and Levi-Civita parallel transport.
"""
from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_msign_svd(K: torch.Tensor, gamma: float = 0.0, atol: float = 1e-12) -> torch.Tensor:
    """Compute (soft-)matrix sign via SVD with L_inf pre-normalization."""
    scale = K.abs().amax(dim=(-2, -1), keepdim=True)
    nz = scale > 1e-30
    Ks = torch.where(nz, K / scale.clamp_min(1e-30), torch.zeros_like(K))
    U, s, Vh = torch.linalg.svd(Ks, full_matrices=False)
    smax = s.max(dim=-1, keepdim=True).values
    if gamma > 0.0:
        reg = (gamma * smax).clamp_min(atol)
        phi = s / (s * s + reg * reg).sqrt()
    else:
        thresh = torch.maximum(smax * 1e-4, torch.full_like(smax, atol))
        phi = (s > thresh).to(U.dtype)
    return (U * (phi * nz.squeeze(-1).to(U.dtype)).unsqueeze(-2)) @ Vh


def _safe_ortho_basis(X: torch.Tensor, rtol: float = 1e-4, atol: float = 1e-8):
    """Scale-invariant thin QR + tiny SVD guarding against subnormal Householder QR NaNs."""
    scale = X.abs().amax(dim=(-2, -1), keepdim=True)
    nz = scale > 1e-30
    Xs = torch.where(nz, X / scale.clamp_min(1e-30), torch.zeros_like(X))
    Q, T = torch.linalg.qr(Xs, mode="reduced")
    u, s_rel, vh = torch.linalg.svd(T, full_matrices=False)
    s = s_rel * scale.squeeze(-1)
    smax = s.max(dim=-1, keepdim=True).values
    tau = torch.maximum(smax * rtol, torch.full_like(smax, atol))
    mask = ((s > tau) & nz.squeeze(-1)).to(X.dtype)
    return torch.bmm(Q, u) * mask.unsqueeze(-2), s * mask, vh, mask


class LoRAMuon:
    """Drop-in Exact Tangent-Space LoRA-Muon (TS-LoRA-Muon v2) for Stage-3A OPD & Stage-3B RLVR.

    Presets:
      - Stage-3A Self-OPD: lr=3e-2, momentum=0.9, gamma=0.0, max_spectral_norm=0.0, rank_norm_kl=False
      - Stage-3B RLVR (r=1): lr=2e-2, momentum=0.85, gamma=0.0, max_spectral_norm=0.25, rank_norm_kl=True
      - Stage-3B RLVR (r>1): lr=1e-2, momentum=0.5, gamma=0.15, max_spectral_norm=0.25, rank_norm_kl=True
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3e-2,
        momentum: float = 0.9,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        max_spectral_norm: float = 0.0,
        gamma: float = 0.0,
        pinv_rtol: float = 1e-2,
        rank_norm_kl: bool = False,
        project_normal_block: bool = True,
        use_csg_pe5: bool = False,
    ):
        from train_stage3_opd import BatchedLoRAExperts, LoRALinear, PassAwareLoRALinear

        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.weight_decay = float(weight_decay)
        self.max_spectral_norm = float(max_spectral_norm)
        self.gamma = float(gamma)
        self.pinv_rtol = float(pinv_rtol)
        self.project_normal_block = bool(project_normal_block)
        self.use_csg_pe5 = bool(use_csg_pe5)
        self.pairs: list[dict] = []
        seen: set[int] = set()

        for mod in model.modules():
            if isinstance(mod, (LoRALinear, PassAwareLoRALinear)):
                L, R = mod.B, mod.A
                if L.requires_grad and R.requires_grad and id(L) not in seen:
                    seen.add(id(L))
                    seen.add(id(R))
                    m, r = L.shape[-2], L.shape[-1]
                    n = R.shape[-1]
                    kL, kR = min(m, r), min(n, r)
                    is_3d = L.ndim == 3
                    K = L.shape[0] if is_3d else 1
                    aspect = math.sqrt(m / max(1, n)) / (
                        math.sqrt(max(1, min(m, n, r))) if rank_norm_kl else 1.0
                    )
                    self.pairs.append({
                        "L": L,
                        "R": R,
                        "alpha": float(mod.scale),
                        "is_3d": is_3d,
                        "aspect": aspect,
                        "U_M": torch.zeros(K, m, kL + kR, device=L.device, dtype=torch.float32),
                        "V_M": torch.zeros(K, n, kL + kR, device=R.device, dtype=torch.float32),
                    })
            elif isinstance(mod, BatchedLoRAExperts):
                for wn in ("w1", "w2", "w3"):
                    L, R = getattr(mod, f"{wn}_A"), getattr(mod, f"{wn}_B")
                    if L.requires_grad and R.requires_grad and id(L) not in seen:
                        seen.add(id(L))
                        seen.add(id(R))
                        K, m, r = L.shape
                        n = R.shape[-1]
                        kL, kR = min(m, r), min(n, r)
                        aspect = math.sqrt(n / max(1, m)) / (
                            math.sqrt(max(1, min(m, n, r))) if rank_norm_kl else 1.0
                        )
                        self.pairs.append({
                            "L": L,
                            "R": R,
                            "alpha": float(mod.scale),
                            "is_3d": True,
                            "aspect": aspect,
                            "U_M": torch.zeros(K, m, kL + kR, device=L.device, dtype=torch.float32),
                            "V_M": torch.zeros(K, n, kL + kR, device=R.device, dtype=torch.float32),
                        })

        fallback = [p for p in model.parameters() if p.requires_grad and id(p) not in seen]
        self.fallback_opt = (
            torch.optim.AdamW(fallback, lr=lr, weight_decay=weight_decay) if fallback else None
        )
        self.param_groups = [{"lr": float(lr)}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pair in self.pairs:
            if set_to_none:
                pair["L"].grad = None
                pair["R"].grad = None
            else:
                if pair["L"].grad is not None:
                    pair["L"].grad.zero_()
                if pair["R"].grad is not None:
                    pair["R"].grad.zero_()
        if self.fallback_opt is not None:
            self.fallback_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        lr = float(self.param_groups[0]["lr"])
        beta = self.momentum
        for pair in self.pairs:
            Lp, Rp = pair["L"], pair["R"]
            if Lp.grad is None and Rp.grad is None:
                continue
            is_3d = pair["is_3d"]
            L = Lp.float() if is_3d else Lp.float().unsqueeze(0)
            R = Rp.float() if is_3d else Rp.float().unsqueeze(0)
            gL = (
                torch.zeros_like(L)
                if Lp.grad is None
                else (Lp.grad.float() if is_3d else Lp.grad.float().unsqueeze(0))
            )
            gR = (
                torch.zeros_like(R)
                if Rp.grad is None
                else (Rp.grad.float() if is_3d else Rp.grad.float().unsqueeze(0))
            )
            if not (torch.isfinite(gL).all() and torch.isfinite(gR).all()):
                continue
            U_M, V_M = pair["U_M"], pair["V_M"]
            _, m, r = L.shape
            n = R.shape[-1]
            alpha = pair["alpha"]
            active_idx = torch.nonzero(
                (gL.flatten(1).norm(dim=1) + gR.flatten(1).norm(dim=1) > 1e-12)
                | (U_M.flatten(1).norm(dim=1) > 1e-12),
                as_tuple=False,
            ).squeeze(-1)
            if active_idx.numel() == 0:
                continue

            La = L.index_select(0, active_idx)
            Ra = R.index_select(0, active_idx)
            gLa = gL.index_select(0, active_idx)
            gRa = gR.index_select(0, active_idx)
            UMa = U_M.index_select(0, active_idx)
            VMa = V_M.index_select(0, active_idx)
            Ka = La.shape[0]

            Q_L, sL, vhL, mL = _safe_ortho_basis(La)
            Q_R, sR, vhR, mR = _safe_ortho_basis(Ra.transpose(-1, -2))
            kL, kR = Q_L.shape[-1], Q_R.shape[-1]
            lamL = torch.maximum(
                sL.max(dim=-1, keepdim=True).values * self.pinv_rtol,
                torch.full_like(sL[:, :1], 1e-6),
            )
            lamR = torch.maximum(
                sR.max(dim=-1, keepdim=True).values * self.pinv_rtol,
                torch.full_like(sR[:, :1], 1e-6),
            )
            Y_L = torch.bmm(gLa, vhR.transpose(-1, -2)) * (
                (sR / (sR * sR + lamR * lamR)) * mR / alpha
            ).unsqueeze(-2)
            Y_R = torch.bmm(gRa.transpose(-1, -2), vhL.transpose(-1, -2)) * (
                (sL / (sL * sL + lamL * lamL)) * mL / alpha
            ).unsqueeze(-2)

            if beta > 0.0:
                M_L = beta * torch.bmm(UMa, torch.bmm(VMa.transpose(-1, -2), Q_R)) + Y_L
                M_R = beta * torch.bmm(VMa, torch.bmm(UMa.transpose(-1, -2), Q_L)) + Y_R
                N_L, N_R = (Y_L + beta * M_L, Y_R + beta * M_R) if self.nesterov else (M_L, M_R)
                C00_ma = torch.bmm(Q_L.transpose(-1, -2), M_L)
                Vp_m = M_R - torch.bmm(Q_R, C00_ma.transpose(-1, -2))
                U_M.index_copy_(0, active_idx, torch.cat([M_L, Q_L], dim=-1))
                V_M.index_copy_(0, active_idx, torch.cat([Q_R, Vp_m], dim=-1))
            else:
                N_L, N_R = Y_L, Y_R

            C00_a = torch.bmm(Q_L.transpose(-1, -2), N_L)
            C00_b = torch.bmm(N_R.transpose(-1, -2), Q_R)
            C00 = 0.5 * (C00_a + C00_b)
            Up = N_L - torch.bmm(Q_L, C00_a)
            Vp = N_R - torch.bmm(Q_R, C00_b.transpose(-1, -2))
            Up = Up - torch.bmm(Q_L, torch.bmm(Q_L.transpose(-1, -2), Up))
            Vp = Vp - torch.bmm(Q_R, torch.bmm(Q_R.transpose(-1, -2), Vp))
            Q_Lp, sLp, vhLp, _ = _safe_ortho_basis(Up)
            Q_Rp, sRp, vhRp, _ = _safe_ortho_basis(Vp)
            pL, pR = Q_Lp.shape[-1], Q_Rp.shape[-1]
            QhL = torch.cat([Q_L, Q_Lp], dim=-1)
            QhR = torch.cat([Q_R, Q_Rp], dim=-1)
            Kmat = torch.zeros(Ka, kL + pL, kR + pR, device=La.device, dtype=torch.float32)
            Kmat[:, :kL, :kR] = C00
            Kmat[:, :kL, kR:] = (sRp.unsqueeze(-1) * vhRp).transpose(-1, -2)
            Kmat[:, kL:, :kR] = sLp.unsqueeze(-1) * vhLp
            if self.use_csg_pe5 and self.gamma == 0.0:
                from failure_rescue_inventions_v5 import certified_schatten_polar
                S = certified_schatten_polar(Kmat, steps=5)
            else:
                S = _soft_msign_svd(Kmat, gamma=self.gamma)
            if self.project_normal_block:
                S[:, kL:, kR:] = 0.0

            W0_core = alpha * torch.bmm(
                sL.unsqueeze(-1) * vhL, vhR.transpose(-1, -2) * sR.unsqueeze(-2)
            )
            if self.weight_decay > 0.0:
                W0_core = W0_core * (1.0 - lr * self.weight_decay)
            Z = -(lr * pair["aspect"]) * S
            Z[:, :kL, :kR] = Z[:, :kL, :kR] + W0_core
            zs = Z.abs().amax(dim=(-2, -1), keepdim=True)
            znz = zs > 1e-30
            Uz, szr, Vhz = torch.linalg.svd(
                torch.where(znz, Z / zs.clamp_min(1e-30), torch.zeros_like(Z)),
                full_matrices=False,
            )
            sz = szr * zs.squeeze(-1) * znz.squeeze(-1).to(Z.dtype)
            rk = min(r, sz.shape[-1])
            sr = sz[:, :rk].clamp_min(0.0)
            if self.max_spectral_norm > 0.0:
                sr = sr.clamp(max=self.max_spectral_norm)
            rs = (sr / alpha).sqrt()
            La_new = torch.bmm(QhL, Uz[:, :, :rk] * rs.unsqueeze(-2))
            Ra_new = torch.bmm(rs.unsqueeze(-1) * Vhz[:, :rk, :], QhR.transpose(-1, -2))
            if rk < r:
                Ln = torch.zeros(Ka, m, r, device=La.device, dtype=torch.float32)
                Rn = torch.zeros(Ka, r, n, device=La.device, dtype=torch.float32)
                Ln[:, :, :rk] = La_new
                Rn[:, :rk, :] = Ra_new
            else:
                Ln, Rn = La_new, Ra_new
            if is_3d:
                Lp.index_copy_(0, active_idx, Ln.to(Lp.dtype))
                Rp.index_copy_(0, active_idx, Rn.to(Rp.dtype))
            else:
                Lp.copy_(Ln[0].to(Lp.dtype))
                Rp.copy_(Rn[0].to(Rp.dtype))

        if self.fallback_opt is not None:
            for pg in self.fallback_opt.param_groups:
                pg["lr"] = lr
            self.fallback_opt.step()

    def state_dict(self) -> dict:
        return {
            "lr": self.param_groups[0]["lr"],
            "U_M": [p["U_M"].cpu() for p in self.pairs],
            "V_M": [p["V_M"].cpu() for p in self.pairs],
            "fallback": None if self.fallback_opt is None else self.fallback_opt.state_dict(),
        }

    def load_state_dict(self, sd: dict) -> None:
        self.param_groups[0]["lr"] = float(sd["lr"])
        for pair, um, vm in zip(self.pairs, sd["U_M"], sd["V_M"]):
            pair["U_M"].copy_(um.to(pair["U_M"].device))
            pair["V_M"].copy_(vm.to(pair["V_M"].device))
        if self.fallback_opt is not None and sd.get("fallback") is not None:
            self.fallback_opt.load_state_dict(sd["fallback"])


def hodge_skewon_msign_so4(W: torch.Tensor, rtol: float = 1e-6, eps: float = 1e-12) -> torch.Tensor:
    """Exact zero-matmul polar factor on so(4) via so(4) = so(3)_+ (+) so(3)_-."""
    W = 0.5 * (W - W.transpose(-1, -2))
    a, b, c = W[..., 0, 1], W[..., 0, 2], W[..., 0, 3]
    d, e, f = W[..., 1, 2], W[..., 1, 3], W[..., 2, 3]
    p1, p2, p3 = 0.5 * (a + f), 0.5 * (b - e), 0.5 * (c + d)
    m1, m2, m3 = 0.5 * (a - f), 0.5 * (b + e), 0.5 * (c - d)
    wp = (p1 * p1 + p2 * p2 + p3 * p3).sqrt()
    wm = (m1 * m1 + m2 * m2 + m3 * m3).sqrt()
    s1, diff = wp + wm, wp - wm

    def _build_sd(x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, sgn: float) -> torch.Tensor:
        M = torch.zeros_like(W)
        M[..., 0, 1] = x1
        M[..., 1, 0] = -x1
        M[..., 0, 2] = x2
        M[..., 2, 0] = -x2
        M[..., 0, 3] = x3
        M[..., 3, 0] = -x3
        M[..., 2, 3] = sgn * x1
        M[..., 3, 2] = -sgn * x1
        M[..., 1, 3] = -sgn * x2
        M[..., 3, 1] = sgn * x2
        M[..., 1, 2] = sgn * x3
        M[..., 2, 1] = -sgn * x3
        return M

    inv_wp = 1.0 / wp.clamp_min(eps)
    inv_wm = 1.0 / wm.clamp_min(eps)
    U_plus = _build_sd(p1 * inv_wp, p2 * inv_wp, p3 * inv_wp, +1.0)
    U_minus = _build_sd(m1 * inv_wm, m2 * inv_wm, m3 * inv_wm, -1.0)
    U_rank2 = W / s1.clamp_min(eps).unsqueeze(-1).unsqueeze(-1)
    out = torch.where(
        (diff > rtol * s1).unsqueeze(-1).unsqueeze(-1),
        U_plus,
        torch.where((-diff > rtol * s1).unsqueeze(-1).unsqueeze(-1), U_minus, U_rank2),
    )
    return torch.where((s1 > eps).unsqueeze(-1).unsqueeze(-1), out, torch.zeros_like(W))


class SkewonSO4:
    """Exact Closed-Form SO(4) Muon Optimizer with Rodrigues Exp & Levi-Civita Parallel Transport."""

    def __init__(
        self,
        params,
        lr: float = 0.03,
        momentum: float = 0.9,
        nesterov: bool = True,
        polish_every: int = 1,
    ):
        self.params = list(params)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.polish_every = int(polish_every)
        self.bufs = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self._step = 0
        self.param_groups = [{"lr": float(lr)}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self._step += 1
        lr = float(self.param_groups[0]["lr"])
        beta = self.momentum
        eye = None
        for p, buf in zip(self.params, self.bufs):
            if p.grad is None or not torch.isfinite(p.grad).all():
                continue
            Q, G = p.float(), p.grad.float()
            active = (G.flatten(-2).norm(dim=-1) > 1e-12) | (buf.flatten(-2).norm(dim=-1) > 1e-12)
            if not active.any():
                continue
            QtG = Q.transpose(-1, -2) @ G
            W = 0.5 * (QtG - QtG.transpose(-1, -2))
            if beta > 0.0:
                buf.mul_(beta).add_(W)
                W_eff = (W + beta * buf) if self.nesterov else buf
            else:
                W_eff = W
            Omega = torch.where(
                active.unsqueeze(-1).unsqueeze(-1),
                -hodge_skewon_msign_so4(W_eff),
                torch.zeros_like(W),
            )
            if eye is None or eye.device != Q.device:
                eye = torch.eye(4, device=Q.device, dtype=torch.float32)
            Om2 = Omega @ Omega
            Q_new = Q @ (eye + math.sin(lr) * Omega + (1.0 - math.cos(lr)) * Om2)
            if self.polish_every > 0 and (self._step % self.polish_every == 0):
                Q_new = 0.5 * Q_new @ (3.0 * eye - Q_new.transpose(-1, -2) @ Q_new)
            if beta > 0.0:
                R_half = eye + math.sin(0.5 * lr) * Omega + (1.0 - math.cos(0.5 * lr)) * Om2
                buf_tr = R_half.transpose(-1, -2) @ buf @ R_half
                buf.copy_(0.5 * (buf_tr - buf_tr.transpose(-1, -2)))
            p.copy_(torch.where(active.unsqueeze(-1).unsqueeze(-1), Q_new, Q).to(p.dtype))


def run_smoke() -> dict:
    from serve_zero_spec import forward_logits
    from train_4b_a1b import AureliusZeroLM, ModelConfig
    from train_stage3_opd import attach_all_linear_lora

    torch.manual_seed(0)
    cfg = ModelConfig(
        d=64,
        n_layers=6,
        n_heads=4,
        n_kv=2,
        n_experts=4,
        top_k=1,
        h_exp=32,
        vocab_size=256,
        seq_len=32,
        chunk_size=16,
        use_xhc=True,
        loop_prelude=1,
        loop_core=4,
        loop_passes=2,
        shared_expert=True,
        doc_mask=False,
    )
    m = AureliusZeroLM(cfg).train()
    attach_all_linear_lora(m, rank=12, expert_rank=1, per_pass_lora=True, n_passes=3)
    opt = LoRAMuon(m, lr=2e-2, momentum=0.5, gamma=0.15, max_spectral_norm=0.25, rank_norm_kl=True)
    idx = torch.randint(2, 256, (2, 16))
    tgt = torch.randint(2, 256, (2, 16))

    # Capture Pass-2 params before stepping (only passes 0 and 1 run)
    p2_snaps = [
        (pair["L"][2].detach().clone(), pair["R"][2].detach().clone())
        for pair in opt.pairs
        if pair["is_3d"] and pair["L"].shape[0] == 3
    ]
    assert len(p2_snaps) > 0, "Expected PassAwareLoRA 3-pass tensors"

    for _ in range(3):
        opt.zero_grad()
        lg = forward_logits(m, idx, n_passes=2).float()
        loss = F.cross_entropy(lg.reshape(-1, 256), tgt.reshape(-1))
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        loss.backward()
        opt.step()

    max_p2_drift = 0.0
    for pair, (l2_0, r2_0) in zip(
        (p for p in opt.pairs if p["is_3d"] and p["L"].shape[0] == 3), p2_snaps
    ):
        max_p2_drift = max(
            max_p2_drift,
            float((pair["L"][2] - l2_0).abs().max().item()),
            float((pair["R"][2] - r2_0).abs().max().item()),
        )
    assert max_p2_drift == 0.0, f"Inactive Pass-2 drifted: {max_p2_drift}"

    max_spec = 0.0
    for pair in opt.pairs:
        L, R = pair["L"].detach().float(), pair["R"].detach().float()
        assert torch.isfinite(L).all() and torch.isfinite(R).all(), "Non-finite LoRA factor!"
        dw = (L @ R) * pair["alpha"]
        if dw.ndim == 2:
            max_spec = max(max_spec, float(torch.linalg.svdvals(dw)[0].item()))
        else:
            for k in range(dw.shape[0]):
                max_spec = max(max_spec, float(torch.linalg.svdvals(dw[k])[0].item()))
    assert max_spec <= 0.2505, f"Spectral cap violated: {max_spec}"

    sd = opt.state_dict()
    opt.load_state_dict(sd)

    # Verify Hodge-Dual so(4) polar factor vs SVD on generic, neg-Pfaffian, rank-2, and zero
    rng = torch.Generator().manual_seed(7)
    def _skew(mat: torch.Tensor) -> torch.Tensor:
        return 0.5 * (mat - mat.T)

    M_gen = _skew(torch.randn(4, 4, generator=rng))
    M_neg = M_gen.clone()
    M_neg[0, 3], M_neg[3, 0] = -M_neg[0, 3], -M_neg[3, 0]
    u_vec = torch.tensor([1.0, 0.2, -0.3, 0.5])
    v_vec = torch.tensor([-0.4, 1.0, 0.6, -0.1])
    M_r2 = u_vec[:, None] * v_vec[None, :] - v_vec[:, None] * u_vec[None, :]
    M_zero = torch.zeros(4, 4)

    max_hodge_err = 0.0
    for mat in (M_gen, M_neg, M_r2, M_zero):
        got = hodge_skewon_msign_so4(mat)
        U, s, Vh = torch.linalg.svd(mat)
        ref = U @ torch.diag((s > 1e-6).float()) @ Vh
        max_hodge_err = max(max_hodge_err, float((got - ref).abs().max().item()))
    assert max_hodge_err < 1e-5, f"hodge_skewon_msign_so4 vs SVD mismatch: {max_hodge_err}"

    # Verify SkewonSO4 convergence on near-pi rotation
    def _rot2(th: float) -> torch.Tensor:
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)

    Q_tgt = torch.block_diag(_rot2(3.05), _rot2(2.95))
    Q_param = nn.Parameter(torch.eye(4, dtype=torch.float32))
    sopt = SkewonSO4([Q_param], lr=0.08, momentum=0.85, nesterov=True, polish_every=1)
    eye4 = torch.eye(4)
    max_orth_err, max_det_err = 0.0, 0.0
    for _ in range(120):
        sopt.zero_grad()
        sloss = 0.5 * (Q_param - Q_tgt).pow(2).sum()
        sloss.backward()
        sopt.step()
        max_orth_err = max(max_orth_err, float((Q_param.T @ Q_param - eye4).norm().item()))
        max_det_err = max(max_det_err, abs(float(torch.linalg.det(Q_param).item()) - 1.0))
    assert max_orth_err < 1e-5 and max_det_err < 1e-5, f"SO(4) drift: {max_orth_err}, {max_det_err}"
    assert float(sloss.item()) < 1e-2, f"SkewonSO4 did not converge near pi: {sloss.item()}"

    out = {
        "LORA_MUON_SMOKE": "PASS",
        "pairs": len(opt.pairs),
        "has_fallback": opt.fallback_opt is not None,
        "final_loss": round(float(loss.item()), 4),
        "pass2_max_drift": max_p2_drift,
        "max_spectral_norm": round(max_spec, 5),
        "hodge_vs_svd_err": round(max_hodge_err, 8),
        "skewon_final_loss": round(float(sloss.item()), 8),
        "skewon_max_orth_err": round(max_orth_err, 8),
        "skewon_max_det_err": round(max_det_err, 8),
    }
    print(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    print("Use --smoke to verify LoRAMuon and SkewonSO4.")


if __name__ == "__main__":
    main()
