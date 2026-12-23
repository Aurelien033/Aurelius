#!/usr/bin/env python3
"""Frontier Proprietary Prototypes v3 (Mandates #1, #2, #7, #8).

Contains runnable, CPU-verified PyTorch implementations of:
  - Mandate #1: LoopProductSurpriseGDN (LP-GDN v3) + chunk_gated_delta_product_cpu
  - Mandate #2: ProcrustesStateBridge, VAFLoopProximal, CTMCrossPassSyncHalter
  - Mandate #7: EpisodicEngramHash, DGMemoryCache (novelty-anchored multiplicative priority)
  - Mandate #8: ExecutableSAEv2 (Boolean Monotone LTF compiler)
"""
from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from fla.ops.gated_delta_product import chunk_gated_delta_product as _fla_chunk_gdp
except Exception:
    _fla_chunk_gdp = None
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn
except Exception:
    _fla_chunk_gdn = None


# ---------------------------------------------------------------------------
# Mandate #1: LP-GDN v3 (Anchored Anti-Collinear Loop-Product Surprise-GDN)
# ---------------------------------------------------------------------------

def _givens_rot2d(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Norm-preserving 2D Givens plane rotation. x: [B, T, H, hd], angles: [H, hd//2]."""
    c = torch.cos(angles).float().view(1, 1, *angles.shape)
    s = torch.sin(angles).float().view(1, 1, *angles.shape)
    xf = x.float()
    e, o = xf[..., 0::2], xf[..., 1::2]
    out = torch.empty_like(xf)
    out[..., 0::2] = e * c - o * s
    out[..., 1::2] = e * s + o * c
    return out.to(x.dtype)


def chunk_gated_delta_product_cpu(
    q: torch.Tensor,
    k_list: list[torch.Tensor],
    v_list: list[torch.Tensor],
    g: torch.Tensor,
    beta_list: list[torch.Tensor],
    chunk_size: int = 32,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 chunkwise WY solver matching fla.ops.gated_delta_product."""
    B, H, T, D = q.shape
    K = len(k_list)
    if K == 1:
        k_int, v_int, b_int, g_int, doc_int = k_list[0], v_list[0], beta_list[0], g, doc_ids
    else:
        k_int = torch.stack(k_list, dim=3).reshape(B, H, T * K, D)
        v_int = torch.stack(v_list, dim=3).reshape(B, H, T * K, D)
        b_int = torch.stack(beta_list, dim=3).reshape(B, H, T * K)
        g_int = q.new_zeros((B, H, T, K), dtype=torch.float32)
        g_int[..., 0] = g
        g_int = g_int.reshape(B, H, T * K)
        doc_int = doc_ids.repeat_interleave(K, dim=1) if doc_ids is not None else None

    c_size = max(K, (chunk_size // K) * K)
    T_int = T * K
    S = q.new_zeros((B, H, D, D), dtype=torch.float32)
    eye = torch.eye(c_size, device=q.device, dtype=torch.float32)
    tril_m = torch.tril(torch.ones(c_size, c_size, device=q.device, dtype=torch.bool))
    s_tril = torch.tril(torch.ones(c_size, c_size, device=q.device, dtype=torch.bool), diagonal=-1)

    outs, prev_doc_end = [], None
    for s in range(0, T_int, c_size):
        e = min(T_int, s + c_size)
        c_len, t_s, t_e = e - s, s // K, e // K
        K_c, V_c, g_c, b_c = k_int[:, :, s:e], v_int[:, :, s:e], g_int[:, :, s:e], b_int[:, :, s:e]

        g_cum = torch.cumsum(g_c, dim=-1)
        d_mat = torch.exp((g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)) * tril_m[:c_len, :c_len]
        keep_s = None
        if doc_int is not None:
            dc = doc_int[:, s:e]
            d_mat = d_mat * (dc.unsqueeze(-1) == dc.unsqueeze(-2)).unsqueeze(1)
            if prev_doc_end is not None:
                keep_s = (dc == prev_doc_end.unsqueeze(-1)).to(S.dtype).unsqueeze(1).unsqueeze(-1)
        M = (torch.matmul(K_c, K_c.transpose(-1, -2)) * d_mat * b_c.unsqueeze(-1)).masked_fill(
            ~s_tril[:c_len, :c_len], 0.0
        )
        rhs = torch.cat(
            [b_c.unsqueeze(-1) * V_c, b_c.unsqueeze(-1) * torch.exp(g_cum).unsqueeze(-1) * K_c],
            dim=-1,
        )
        sol = torch.linalg.solve_triangular(eye[:c_len, :c_len] + M, rhs, upper=False, unitriangular=True)
        rhs_s = torch.matmul(sol[..., D:], S)
        V_new = sol[..., :D] - (rhs_s * keep_s if keep_s is not None else rhs_s)

        Q_c = q[:, :, t_s:t_e]
        if K == 1:
            g_q, d_q, keep_q = g_cum, d_mat, keep_s
        else:
            slot_idx = torch.arange(K - 1, c_len, K, device=q.device)
            g_q, d_q = g_cum[:, :, slot_idx], d_mat[:, :, slot_idx, :]
            keep_q = keep_s[:, :, slot_idx, :] if keep_s is not None else None
        q_s = torch.matmul(Q_c * torch.exp(g_q).unsqueeze(-1), S)
        if keep_q is not None:
            q_s = q_s * keep_q
        outs.append(q_s + torch.matmul(torch.matmul(Q_c, K_c.transpose(-1, -2)) * d_q, V_new))

        g_end = g_cum[..., -1:]
        if doc_int is not None:
            dc = doc_int[:, s:e]
            end_doc = dc[:, -1:]
            same_end = (dc == end_doc).to(S.dtype).unsqueeze(1).unsqueeze(-1)
            carry_s = (
                (prev_doc_end == end_doc[:, 0]).to(S.dtype).view(B, 1, 1, 1)
                if prev_doc_end is not None
                else 1.0
            )
            S = (S * carry_s) * torch.exp(g_end).unsqueeze(-1) + torch.matmul(
                (K_c * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1) * same_end).transpose(-1, -2),
                V_new,
            )
            prev_doc_end = end_doc[:, 0]
        else:
            S = S * torch.exp(g_end).unsqueeze(-1) + torch.matmul(
                (K_c * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)).transpose(-1, -2),
                V_new,
            )
    return torch.cat(outs, dim=2)


class LoopProductSurpriseGDN(nn.Module):
    """LP-GDN v3: Anchored Anti-Collinear Loop-Product Surprise-GDN."""

    def __init__(
        self,
        d: int,
        n_heads: int,
        max_passes: int = 2,
        chunk_size: int = 32,
        pass_lora_rank: int = 8,
        use_conv: bool = True,
        use_surprise: bool = True,
        zero_shock_graft: bool = False,
    ):
        super().__init__()
        self.d, self.nh, self.hd = d, n_heads, d // n_heads
        self.max_passes = max(1, int(max_passes))
        self.chunk_size, self.use_conv, self.use_surprise = chunk_size, use_conv, use_surprise

        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.z_proj = nn.Linear(d, d, bias=False)
        self.a_proj = nn.Linear(d, n_heads, bias=True)
        self.b_proj = nn.Linear(d, n_heads, bias=True)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.gn = nn.RMSNorm(self.hd, eps=1e-6)

        with torch.no_grad():
            alphas = torch.exp(torch.linspace(math.log(0.85), math.log(0.995), n_heads))
            self.a_proj.bias.copy_(torch.log(torch.expm1(-torch.log(alphas)).clamp(min=1e-6)))
            # Split-head beta init avoids beta=1.0 projection/erasure singularity
            self.b_proj.bias.copy_(
                torch.cat([torch.full((n_heads // 2,), -1.5), torch.full((n_heads - n_heads // 2,), 1.5)])
            )

        if use_conv:
            self.conv_q = nn.Conv1d(d, d, 4, groups=d, bias=False)
            self.conv_k = nn.Conv1d(d, d, 4, groups=d, bias=False)
            self.conv_v = nn.Conv1d(d, d, 4, groups=d, bias=False)
            with torch.no_grad():
                for cv in (self.conv_q, self.conv_k, self.conv_v):
                    cv.weight.zero_()
                    cv.weight[:, 0, -1] = 1.0

        n_extra = max(0, self.max_passes - 1)
        self.pass_lora_rank = pass_lora_rank if n_extra > 0 else 0
        if n_extra > 0:
            self.lp_theta = nn.Parameter(
                torch.stack(
                    [
                        torch.full((n_heads, self.hd // 2), (p * math.pi) / self.max_passes)
                        for p in range(1, self.max_passes)
                    ],
                    dim=0,
                )
            )
            self.k_anchor_logit = nn.Parameter(torch.zeros(n_extra, n_heads))
            self.b_pass_bias = nn.Parameter(torch.zeros(n_extra, n_heads))
            self.lp_couple_logit = nn.Parameter(
                torch.full((n_extra, n_heads), -4.0 if zero_shock_graft else 0.0)
            )
            if self.pass_lora_rank > 0:
                self.k_lora_a = nn.ModuleList([nn.Linear(d, pass_lora_rank, bias=False) for _ in range(n_extra)])
                self.k_lora_b = nn.ModuleList([nn.Linear(pass_lora_rank, d, bias=False) for _ in range(n_extra)])
                self.v_lora_a = nn.ModuleList([nn.Linear(d, pass_lora_rank, bias=False) for _ in range(n_extra)])
                self.v_lora_b = nn.ModuleList([nn.Linear(pass_lora_rank, d, bias=False) for _ in range(n_extra)])
                if zero_shock_graft:
                    for lb in list(self.k_lora_b) + list(self.v_lora_b):
                        nn.init.zeros_(lb.weight)

        if use_surprise:
            self.surp_w = nn.Parameter(torch.ones(n_heads))
            self.surp_tau = nn.Parameter(torch.full((n_heads,), -0.5))
            self.surp_gamma_b = nn.Parameter(torch.zeros(n_heads))
            self.surp_gamma_a = nn.Parameter(torch.zeros(n_heads))

    @staticmethod
    def _causal_conv(conv: nn.Conv1d, x_btd: torch.Tensor, pos_ids=None) -> torch.Tensor:
        if pos_ids is not None:
            y = x_btd * conv.weight[:, 0, -1]
            for lag in range(1, min(conv.kernel_size[0], x_btd.shape[1])):
                prev = F.pad(x_btd[:, :-lag], (0, 0, lag, 0))
                y = y + prev.masked_fill((pos_ids < lag).unsqueeze(-1), 0) * conv.weight[:, 0, -1 - lag]
            return y
        return conv(F.pad(x_btd.transpose(1, 2), (3, 0))).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        pass_idx: int = 0,
        lp_cache: dict | None = None,
        cu_seqlens=None,
        doc_ids=None,
        pos_ids=None,
    ):
        B, T, D = x.shape
        if lp_cache is None or pass_idx == 0:
            lp_cache = {"k": [], "v": [], "b": [], "x0": x, "x_prev": None}

        slot = min(max(0, pass_idx - 1), max(0, self.max_passes - 2))
        q_lin, k_lin, v_lin = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        if pass_idx > 0 and self.max_passes > 1:
            lam = torch.sigmoid(self.k_anchor_logit[slot]).to(x.dtype).view(1, 1, self.nh, 1)
            k_lin = (
                lam * self.k_proj(lp_cache["x0"]).view(B, T, self.nh, self.hd)
                + (1.0 - lam) * k_lin.view(B, T, self.nh, self.hd)
            ).reshape(B, T, D)

        if self.use_conv:
            q_lin = self._causal_conv(self.conv_q, q_lin, pos_ids)
            k_lin = self._causal_conv(self.conv_k, k_lin, pos_ids)
            v_lin = self._causal_conv(self.conv_v, v_lin, pos_ids)

        if pass_idx > 0 and self.max_passes > 1:
            k_lin = _givens_rot2d(k_lin.view(B, T, self.nh, self.hd), self.lp_theta[slot]).reshape(B, T, D)
            if self.pass_lora_rank > 0:
                k_lin = k_lin + self.k_lora_b[slot](self.k_lora_a[slot](x))
                v_lin = v_lin + self.v_lora_b[slot](self.v_lora_a[slot](x))

        a_raw, b_raw = self.a_proj(x).float(), self.b_proj(x).float()
        if pass_idx > 0 and self.max_passes > 1:
            b_raw = b_raw + self.b_pass_bias[slot].float().view(1, 1, self.nh)

        if self.use_surprise and pass_idx > 0 and lp_cache["x_prev"] is not None:
            xp = lp_cache["x_prev"]
            log_r = torch.log(
                (x - xp).detach().float().norm(dim=-1, keepdim=True)
                / xp.detach().float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
                + 1e-4
            )
            zeta = torch.tanh(self.surp_w.view(1, 1, self.nh) * (log_r - self.surp_tau.view(1, 1, self.nh)))
            b_raw = b_raw + torch.tanh(self.surp_gamma_b).view(1, 1, self.nh) * zeta
            a_raw = a_raw - torch.tanh(self.surp_gamma_a).view(1, 1, self.nh) * F.relu(-zeta)

        g_bth = -F.softplus(a_raw)
        beta_bth = 2.0 * torch.sigmoid(b_raw)
        z_bhtd = self.z_proj(x).view(B, T, self.nh, self.hd).transpose(1, 2)

        q_bhtd = F.normalize(q_lin.view(B, T, self.nh, self.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
        k_bhtd = F.normalize(k_lin.view(B, T, self.nh, self.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
        v_bhtd = v_lin.view(B, T, self.nh, self.hd).transpose(1, 2).float()
        g_bht, beta_bht = g_bth.transpose(1, 2), beta_bth.transpose(1, 2)

        if pass_idx > 0 and self.max_passes > 1 and len(lp_cache["k"]) > 0:
            c_h = torch.sigmoid(self.lp_couple_logit[slot]).float().view(1, self.nh, 1)
            k_list = lp_cache["k"] + [k_bhtd]
            v_list = lp_cache["v"] + [v_bhtd]
            b_list = [b_prev * c_h for b_prev in lp_cache["b"]] + [beta_bht]
        else:
            k_list, v_list, b_list = [k_bhtd], [v_bhtd], [beta_bht]

        K_cur = len(k_list)
        if x.is_cuda and x.dtype != torch.float32 and (
            (K_cur == 1 and _fla_chunk_gdn is not None) or (K_cur > 1 and _fla_chunk_gdp is not None)
        ):
            q_f = q_bhtd.transpose(1, 2).to(x.dtype).contiguous()
            if K_cur == 1:
                k_f = k_list[0].transpose(1, 2).to(x.dtype).contiguous()
                v_f = v_list[0].transpose(1, 2).to(x.dtype).contiguous()
                b_f = b_list[0].transpose(1, 2).contiguous()
                g_f = g_bth.contiguous()
                if cu_seqlens is not None:
                    y_f, _ = _fla_chunk_gdn(
                        q_f.view(1, B * T, self.nh, self.hd),
                        k_f.view(1, B * T, self.nh, self.hd),
                        v_f.view(1, B * T, self.nh, self.hd),
                        g_f.view(1, B * T, self.nh),
                        b_f.view(1, B * T, self.nh),
                        scale=1.0,
                        use_qk_l2norm_in_kernel=False,
                        cu_seqlens=cu_seqlens,
                    )
                    y_bhtd = y_f.view(B, T, self.nh, self.hd).transpose(1, 2)
                else:
                    y_f, _ = _fla_chunk_gdn(q_f, k_f, v_f, g_f, b_f, scale=1.0, use_qk_l2norm_in_kernel=False)
                    y_bhtd = y_f.transpose(1, 2)
            else:
                k_f = torch.stack([t.transpose(1, 2) for t in k_list], dim=2).reshape(
                    B, T * K_cur, self.nh, self.hd
                ).to(x.dtype).contiguous()
                v_f = torch.stack([t.transpose(1, 2) for t in v_list], dim=2).reshape(
                    B, T * K_cur, self.nh, self.hd
                ).to(x.dtype).contiguous()
                b_f = torch.stack([t.transpose(1, 2) for t in b_list], dim=2).reshape(
                    B, T * K_cur, self.nh
                ).to(x.dtype).contiguous()
                g_f = g_bth.to(x.dtype).contiguous()
                if cu_seqlens is not None:
                    y_f, _ = _fla_chunk_gdp(
                        q_f.view(1, B * T, self.nh, self.hd),
                        k_f.view(1, B * T * K_cur, self.nh, self.hd),
                        v_f.view(1, B * T * K_cur, self.nh, self.hd),
                        g_f.view(1, B * T, self.nh),
                        b_f.view(1, B * T * K_cur, self.nh),
                        num_householder=K_cur,
                        scale=1.0,
                        use_qk_l2norm_in_kernel=False,
                        cu_seqlens=cu_seqlens,
                    )
                    y_bhtd = y_f.view(B, T, self.nh, self.hd).transpose(1, 2)
                else:
                    y_f, _ = _fla_chunk_gdp(
                        q_f, k_f, v_f, g_f, b_f,
                        num_householder=K_cur, scale=1.0, use_qk_l2norm_in_kernel=False,
                    )
                    y_bhtd = y_f.transpose(1, 2)
        else:
            y_bhtd = chunk_gated_delta_product_cpu(
                q_bhtd, k_list, v_list, g_bht, b_list, chunk_size=self.chunk_size, doc_ids=doc_ids
            )

        lp_cache["k"].append(k_bhtd)
        lp_cache["v"].append(v_bhtd)
        lp_cache["b"].append(beta_bht)
        lp_cache["x_prev"] = x

        y = self.gn(y_bhtd.to(x.dtype)) * F.silu(z_bhtd)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, D)), lp_cache


# ---------------------------------------------------------------------------
# Mandate #2: ProcrustesStateBridge, VAFLoopProximal, CTMCrossPassSyncHalter
# ---------------------------------------------------------------------------

class ProcrustesStateBridge(nn.Module):
    """Post-hoc zero-MoE, zero-FFN Pass-0 -> Pass-1 state bridge for Hybrid GDN+GQA ZeroStateCache."""

    def __init__(self, core_blocks: nn.ModuleList):
        super().__init__()
        self.gdn_Q = nn.ParameterDict()
        self.gdn_ks = nn.ParameterDict()
        self.gdn_Wv = nn.ParameterDict()
        self.gdn_dg = nn.ParameterDict()
        self.gdn_db = nn.ParameterDict()
        self.attn_Wk = nn.ParameterDict()
        self.attn_Wv = nn.ParameterDict()
        for bi, blk in enumerate(core_blocks):
            k = str(bi)
            if blk.is_attn:
                nkv, hd = blk.mix.nkv, blk.mix.hd
                eye = torch.zeros(nkv, hd + 1, hd)
                eye[:, :hd, :] = torch.eye(hd)
                self.attn_Wk[k] = nn.Parameter(eye.clone(), requires_grad=False)
                self.attn_Wv[k] = nn.Parameter(eye.clone(), requires_grad=False)
            else:
                nh, hd = blk.mix.nh, blk.mix.hd
                eye = torch.zeros(nh, hd + 1, hd)
                eye[:, :hd, :] = torch.eye(hd)
                self.gdn_Q[k] = nn.Parameter(torch.eye(hd).expand(nh, -1, -1).clone(), requires_grad=False)
                self.gdn_ks[k] = nn.Parameter(torch.ones(nh), requires_grad=False)
                self.gdn_Wv[k] = nn.Parameter(eye, requires_grad=False)
                self.gdn_dg[k] = nn.Parameter(torch.zeros(nh), requires_grad=False)
                self.gdn_db[k] = nn.Parameter(torch.zeros(nh), requires_grad=False)

    @staticmethod
    def _fit_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float = 0.1) -> torch.Tensor:
        Xa = torch.cat([X, X.new_ones((X.shape[0], 1))], dim=1)
        A = Xa.T @ Xa + lam * torch.eye(Xa.shape[1], device=X.device, dtype=X.dtype)
        A[-1, -1] -= lam
        return torch.linalg.solve(A, Xa.T @ Y)

    @torch.no_grad()
    def fit_gdn_from_pairs(
        self,
        bi: int,
        k0: torch.Tensor,
        k1: torch.Tensor,
        v0: torch.Tensor,
        v1: torch.Tensor,
        g0: torch.Tensor,
        g1: torch.Tensor,
        b0: torch.Tensor,
        b1: torch.Tensor,
        lam: float = 0.1,
    ) -> None:
        """Fit closed-form Orthogonal Procrustes (k) + Ridge (v) + scalar shifts (g, b).
        Shapes: k0,k1,v0,v1 in [N, nh, hd]; g0,g1,b0,b1 in [N, nh].
        """
        key = str(bi)
        nh = k0.shape[1]
        for h in range(nh):
            kh0, kh1 = k0[:, h, :].float(), k1[:, h, :].float()
            U, _, Vh = torch.linalg.svd(kh0.T @ kh1, full_matrices=False)
            Q = U @ Vh
            self.gdn_Q[key].data[h].copy_(Q)
            k_rot = kh0 @ Q
            denom = k_rot.pow(2).sum().clamp_min(1e-8)
            self.gdn_ks[key].data[h] = (k_rot * kh1).sum() / denom
            self.gdn_Wv[key].data[h].copy_(self._fit_ridge(v0[:, h, :].float(), v1[:, h, :].float(), lam=lam))
        self.gdn_dg[key].data.copy_((g1.float() - g0.float()).mean(dim=0))
        lb0 = torch.logit(b0.float().clamp(1e-5, 1.0 - 1e-5))
        lb1 = torch.logit(b1.float().clamp(1e-5, 1.0 - 1e-5))
        self.gdn_db[key].data.copy_((lb1 - lb0).mean(dim=0))

    @torch.no_grad()
    def bridge_gdn_step(
        self, bi: int, k0_ps: torch.Tensor, v0_ps: torch.Tensor, g0: torch.Tensor, b0: torch.Tensor
    ):
        key = str(bi)
        k_in, v_in = k0_ps[:, :, 0, :].float(), v0_ps[:, :, 0, :].float()
        k1 = torch.einsum("bhd,hde->bhe", k_in, self.gdn_Q[key]) * self.gdn_ks[key].view(1, -1, 1)
        v_aug = torch.cat([v_in, v_in.new_ones((*v_in.shape[:-1], 1))], dim=-1)
        v1 = torch.einsum("bhd,hde->bhe", v_aug, self.gdn_Wv[key])
        g1 = (g0.float() + self.gdn_dg[key].view(1, -1, 1)).clamp(max=0.0)
        b1 = torch.sigmoid(
            torch.logit(b0.float().clamp(1e-5, 1.0 - 1e-5)) + self.gdn_db[key].view(1, -1, 1)
        )
        # Exact GDN stability invariant: beta * ||k||^2 <= 1.95
        kn2 = k1.pow(2).sum(dim=-1, keepdim=True)
        k1 = k1 * (1.95 / (b1 * kn2).clamp_min(1e-6)).clamp(max=1.0).sqrt()
        return k1.unsqueeze(2), v1.unsqueeze(2), g1, b1

    @torch.no_grad()
    def bridge_attn_kv(self, bi: int, k0_pre: torch.Tensor, v0: torch.Tensor):
        key = str(bi)
        k_in, v_in = k0_pre[:, :, 0, :].float(), v0[:, :, 0, :].float()
        k_aug = torch.cat([k_in, k_in.new_ones((*k_in.shape[:-1], 1))], dim=-1)
        v_aug = torch.cat([v_in, v_in.new_ones((*v_in.shape[:-1], 1))], dim=-1)
        k1 = torch.einsum("bhd,hde->bhe", k_aug, self.attn_Wk[key]).unsqueeze(2).to(k0_pre.dtype)
        v1 = torch.einsum("bhd,hde->bhe", v_aug, self.attn_Wv[key]).unsqueeze(2).to(v0.dtype)
        return k1, v1


class VAFLoopProximal(nn.Module):
    """Zero-shock, fixed-point-safe Vocab-Anchored Superposition between Core Pass p and p+1."""

    def __init__(self, d: int, top_m: int = 8, zero_shock_graft: bool = True):
        super().__init__()
        self.top_m = int(top_m)
        self.log_tau = nn.Parameter(torch.zeros(1))
        self.gamma_prox = nn.Parameter(torch.zeros(1) if zero_shock_graft else torch.tensor([0.20]))
        self.gate_h = nn.Linear(d, 1, bias=True)
        nn.init.zeros_(self.gate_h.weight)
        # Non-zero inner bias prevents dead-grad stall when gamma_prox=0
        nn.init.constant_(self.gate_h.bias, 0.5)
        self.beta_ent = nn.Parameter(torch.tensor([0.5]))

    def forward(
        self,
        h: torch.Tensor,
        norm_mod: nn.Module,
        emb_weight: torch.Tensor,
        cached_logits: torch.Tensor | None = None,
    ):
        tau = F.softplus(self.log_tau + 0.5413).clamp(min=0.25, max=4.0)
        logits = (
            (cached_logits / tau)
            if cached_logits is not None
            else (F.linear(norm_mod(h), emb_weight) / tau)
        )
        M = min(self.top_m, emb_weight.shape[0])
        top_vals, top_idx = torch.topk(logits.float(), M, dim=-1)
        p_m = F.softmax(top_vals, dim=-1)
        h_voc = torch.einsum("btm,btmd->btd", p_m.to(emb_weight.dtype), emb_weight[top_idx])
        hf, hvf = h.float(), h_voc.float()
        rms_h = hf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6).detach()
        rms_v = hvf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        h_target = (hvf * (rms_h / rms_v)).to(h.dtype)
        ent_norm = -(p_m * p_m.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True) / max(1e-6, math.log(M))
        lam = torch.tanh(self.gamma_prox).to(h.dtype) * torch.sigmoid(
            self.gate_h(norm_mod(h)).float() + self.beta_ent.float() * ent_norm
        ).to(h.dtype)
        return h + lam * (h_target - h), logits


class CTMCrossPassSyncHalter(nn.Module):
    """Low-rank cross-pass neural synchronization halting head (r=16 -> 136 sync dims)."""

    def __init__(self, d: int, rank: int = 16):
        super().__init__()
        self.rank = rank
        self.proj = nn.Linear(d, rank, bias=False)
        n_triu = rank * (rank + 1) // 2
        self.head = nn.Linear(n_triu + 3, 1, bias=True)
        iu, ju = torch.triu_indices(rank, rank)
        self.register_buffer("_iu", iu, persistent=False)
        self.register_buffer("_ju", ju, persistent=False)

    def forward(self, h_prev: torch.Tensor, h_cur: torch.Tensor, logits_cur: torch.Tensor) -> torch.Tensor:
        u0 = F.normalize(self.proj(h_prev.float()), dim=-1)
        u1 = F.normalize(self.proj(h_cur.float()), dim=-1)
        S = 0.5 * (u0.unsqueeze(-1) * u1.unsqueeze(-2) + u1.unsqueeze(-1) * u0.unsqueeze(-2))
        sync_vec = S[..., self._iu, self._ju]
        p = F.softmax(logits_cur.float(), dim=-1)
        ent = -(p * p.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True)
        maxp = p.max(dim=-1, keepdim=True).values
        rel_l2 = (h_cur.float() - h_prev.float()).norm(dim=-1, keepdim=True) / h_prev.float().norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        feats = torch.cat([sync_vec, -ent, maxp, -rel_l2], dim=-1)
        return torch.sigmoid(self.head(feats)).squeeze(-1)


# ---------------------------------------------------------------------------
# Mandate #7: DG-Memory (Novelty-Anchored Multiplicative Priority + Engram)
# ---------------------------------------------------------------------------

class EpisodicEngramHash:
    """Bounded O(1) episodic hash store keeping evicted key-value anchors."""

    def __init__(self, capacity: int = 4096):
        self.capacity = int(capacity)
        self._store: dict[int, tuple[torch.Tensor, float]] = {}

    def put(self, bucket: int, value: torch.Tensor, ts: float) -> None:
        if len(self._store) >= self.capacity and bucket not in self._store:
            oldest = min(self._store.items(), key=lambda kv: kv[1][1])[0]
            self._store.pop(oldest, None)
        self._store[int(bucket)] = (value.detach().clone(), float(ts))

    def get(self, bucket: int) -> torch.Tensor | None:
        item = self._store.get(int(bucket))
        return None if item is None else item[0]


class DGMemoryCache:
    """GDN-Guided Delta-Softmax KV Memory with Novelty-Anchored Multiplicative Priority.

    Uses pre-RoPE cosine matching to overwrite/merge duplicate keys (0% stale leak)
    and evicts strictly by priority = novelty * (1 + alpha * horizon_surprise).
    """

    def __init__(self, max_slots: int = 256, overwrite_cos: float = 0.92, alpha_surp: float = 2.0):
        self.max_slots = int(max_slots)
        self.overwrite_cos = float(overwrite_cos)
        self.alpha_surp = float(alpha_surp)
        self.keys: list[torch.Tensor] = []
        self.vals: list[torch.Tensor] = []
        self.priorities: list[float] = []
        self.engram = EpisodicEngramHash(capacity=max(64, max_slots * 4))
        self._step = 0

    def _bucket(self, k: torch.Tensor) -> int:
        # Deterministic sign-hash bucket over first 16 dims
        bits = (k.float().flatten()[:16] >= 0).int().tolist()
        h = 0
        for b in bits:
            h = (h << 1) | b
        return h

    def write(self, key_pre_rope: torch.Tensor, value: torch.Tensor, gdn_surprise: float = 0.0) -> str:
        self._step += 1
        kn = F.normalize(key_pre_rope.detach().float().flatten(), dim=0, eps=1e-8)
        vd = value.detach().float().flatten()
        if self.keys:
            k_stack = torch.stack(self.keys, dim=0)
            sims = k_stack @ kn
            best_sim, best_idx = float(sims.max().item()), int(sims.argmax().item())
            novelty = max(0.0, 1.0 - max(0.0, best_sim))
            if best_sim >= self.overwrite_cos:
                # Dual-mode exact overwrite prevents stale value leaks on key updates
                self.keys[best_idx] = kn
                self.vals[best_idx] = vd
                self.priorities[best_idx] = max(
                    self.priorities[best_idx], (novelty + 0.1) * (1.0 + self.alpha_surp * float(gdn_surprise))
                )
                self.engram.put(self._bucket(kn), vd, float(self._step))
                return "overwrite"
        else:
            novelty = 1.0

        prio = novelty * (1.0 + self.alpha_surp * max(0.0, float(gdn_surprise)))
        self.engram.put(self._bucket(kn), vd, float(self._step))
        if len(self.keys) < self.max_slots:
            self.keys.append(kn)
            self.vals.append(vd)
            self.priorities.append(prio)
            return "insert"

        min_idx = min(range(len(self.priorities)), key=lambda i: self.priorities[i])
        if prio >= self.priorities[min_idx]:
            self.keys[min_idx] = kn
            self.vals[min_idx] = vd
            self.priorities[min_idx] = prio
            return "evict_replace"
        return "drop_to_engram"

    def query(self, q_pre_rope: torch.Tensor) -> torch.Tensor | None:
        if not self.keys:
            return None
        qn = F.normalize(q_pre_rope.detach().float().flatten(), dim=0, eps=1e-8)
        k_stack = torch.stack(self.keys, dim=0)
        sims = k_stack @ qn
        best_idx = int(sims.argmax().item())
        return self.vals[best_idx]


# ---------------------------------------------------------------------------
# Mandate #8: ExecutableSAEv2 (Boolean Monotone LTF Compiler)
# ---------------------------------------------------------------------------

class ExecutableSAEv2(nn.Module):
    """Sparse positive-weight Linear Threshold Function compiler over SAE latents."""

    def __init__(self, n_features: int):
        super().__init__()
        self.raw_w = nn.Parameter(torch.full((n_features,), -1.0))
        self.bias = nn.Parameter(torch.zeros(1))

    def weights(self) -> torch.Tensor:
        return F.softplus(self.raw_w)

    def fit(self, z_bin: torch.Tensor, y_bin: torch.Tensor, steps: int = 250, lr: float = 0.2, l1: float = 0.02):
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        zf, yf = z_bin.float(), y_bin.float()
        for _ in range(steps):
            opt.zero_grad()
            w = self.weights()
            logits = zf @ w + self.bias
            loss = F.binary_cross_entropy_with_logits(logits, yf) + l1 * w.sum()
            loss.backward()
            opt.step()
        return self

    @torch.no_grad()
    def predict(self, z_bin: torch.Tensor) -> torch.Tensor:
        return (z_bin.float() @ self.weights() + self.bias) >= 0.0

    @torch.no_grad()
    def f1_score(self, z_bin: torch.Tensor, y_bin: torch.Tensor) -> float:
        pred = self.predict(z_bin).float()
        yt = y_bin.float()
        tp = float((pred * yt).sum().item())
        fp = float((pred * (1.0 - yt)).sum().item())
        fn = float(((1.0 - pred) * yt).sum().item())
        return (2.0 * tp) / max(1e-8, 2.0 * tp + fp + fn)


def run_smoke() -> dict:
    from train_4b_a1b import AureliusZeroLM, ModelConfig

    torch.manual_seed(0)

    # 1. Mandate #1: LP-GDN v3 causality, WY vs recurrent, doc_ids isolation, finite grads
    lp = LoopProductSurpriseGDN(d=64, n_heads=4, max_passes=2, chunk_size=16, pass_lora_rank=4)
    x = torch.randn(2, 32, 64, requires_grad=True)
    y0, cache = lp(x, pass_idx=0)
    y1, _ = lp(x + 0.1 * y0, pass_idx=1, lp_cache=cache)
    (y0.pow(2).mean() + y1.pow(2).mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for n_p, p in lp.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad LP-GDN grad on {n_p}"

    # Causality check
    lp_eval = LoopProductSurpriseGDN(d=32, n_heads=2, max_passes=2, chunk_size=8, pass_lora_rank=2).eval()
    x1 = torch.randn(1, 16, 32)
    x2 = x1.clone()
    x2[:, 10:, :] += 5.0
    with torch.no_grad():
        o1_0, c1 = lp_eval(x1, pass_idx=0)
        o1_1, _ = lp_eval(x1 + 0.1 * o1_0, pass_idx=1, lp_cache=c1)
        o2_0, c2 = lp_eval(x2, pass_idx=0)
        o2_1, _ = lp_eval(x2 + 0.1 * o2_0, pass_idx=1, lp_cache=c2)
    caus_leak = float((o1_1[:, :10] - o2_1[:, :10]).abs().max().item())
    assert caus_leak == 0.0, f"LP-GDN causal leak: {caus_leak}"

    # Chunk WY vs step-by-step recurrence parity (K=2)
    q_t = F.normalize(torch.randn(1, 2, 16, 8), dim=-1)
    k0_t = F.normalize(torch.randn(1, 2, 16, 8), dim=-1)
    k1_t = F.normalize(torch.randn(1, 2, 16, 8), dim=-1)
    v0_t, v1_t = torch.randn(1, 2, 16, 8), torch.randn(1, 2, 16, 8)
    g_t = -torch.rand(1, 2, 16) * 0.2
    b0_t, b1_t = torch.rand(1, 2, 16) * 1.8, torch.rand(1, 2, 16) * 1.8
    wy_out = chunk_gated_delta_product_cpu(q_t, [k0_t, k1_t], [v0_t, v1_t], g_t, [b0_t, b1_t], chunk_size=8)
    S = torch.zeros(1, 2, 8, 8)
    rec_outs = []
    for t in range(16):
        S = S * torch.exp(g_t[:, :, t, None, None])
        for kt, vt, bt in ((k0_t[:, :, t], v0_t[:, :, t], b0_t[:, :, t, None]), (k1_t[:, :, t], v1_t[:, :, t], b1_t[:, :, t, None])):
            sk = torch.einsum("bhk,bhkv->bhv", kt, S)
            S = S + torch.einsum("bhk,bhv->bhkv", kt, bt * (vt - sk))
        rec_outs.append(torch.einsum("bhk,bhkv->bhv", q_t[:, :, t], S))
    wy_err = float((wy_out - torch.stack(rec_outs, dim=2)).abs().max().item())
    assert wy_err < 1e-5, f"WY vs recurrent mismatch: {wy_err}"

    # Packed doc_ids isolation check
    d_ids = torch.tensor([[0] * 8 + [1] * 8])
    v0_p = v0_t.clone()
    v0_p[:, :, :8, :] += 10.0
    doc_a = chunk_gated_delta_product_cpu(q_t, [k0_t, k1_t], [v0_t, v1_t], g_t, [b0_t, b1_t], chunk_size=8, doc_ids=d_ids)
    doc_b = chunk_gated_delta_product_cpu(q_t, [k0_t, k1_t], [v0_p, v1_t], g_t, [b0_t, b1_t], chunk_size=8, doc_ids=d_ids)
    doc_leak = float((doc_a[:, :, 8:] - doc_b[:, :, 8:]).abs().max().item())
    assert doc_leak < 1e-5, f"Packed doc_ids leak: {doc_leak}"

    # 2. Mandate #2: ProcrustesStateBridge, VAFLoopProximal, CTMCrossPassSyncHalter
    cfg = ModelConfig(
        d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=128, seq_len=32, chunk_size=16, use_xhc=False,
        loop_prelude=1, loop_core=2, loop_passes=2,
    )
    m = AureliusZeroLM(cfg)
    bridge = ProcrustesStateBridge(m.blocks[1:3])
    N = 128
    k0_s = F.normalize(torch.randn(N, 4, 16), dim=-1)
    # Random orthogonal rotation + small noise
    Q_true = torch.linalg.qr(torch.randn(16, 16))[0]
    k1_s = k0_s @ Q_true
    v0_s = torch.randn(N, 4, 16)
    v1_s = v0_s @ Q_true + 0.25
    g0_s = -torch.rand(N, 4) * 0.2
    g1_s = g0_s - 0.1
    b0_s = torch.rand(N, 4) * 0.8 + 0.1
    b1_s = torch.clamp(b0_s + 0.05, 0.05, 0.95)
    raw_err = float((k0_s - k1_s).norm().item())
    bridge.fit_gdn_from_pairs(0, k0_s, k1_s, v0_s, v1_s, g0_s, g1_s, b0_s, b1_s)
    bk, bv, bg, bb = bridge.bridge_gdn_step(0, k0_s[:4].unsqueeze(2), v0_s[:4].unsqueeze(2), g0_s[:4].unsqueeze(2), b0_s[:4].unsqueeze(2))
    br_err = float((bk.squeeze(2) - k1_s[:4]).norm().item())
    raw_err_4 = float((k0_s[:4] - k1_s[:4]).norm().item())
    assert br_err < 0.2 * raw_err_4, f"Procrustes bridge did not reduce error: {raw_err_4:.3f} -> {br_err:.3f}"
    max_eig_prod = float((bb.unsqueeze(-1) * bk.squeeze(2).pow(2).sum(-1, keepdim=True)).max().item())
    assert max_eig_prod <= 1.9501, f"GDN stability invariant violated: {max_eig_prod}"

    vaf = VAFLoopProximal(d=64, top_m=8, zero_shock_graft=True)
    h_in = torch.randn(2, 8, 64, requires_grad=True)
    h_out, _ = vaf(h_in, m.norm, m.emb.weight)
    vaf_diff = float((h_out - h_in).abs().max().item())
    assert vaf_diff == 0.0, f"VAF zero-shock failed: {vaf_diff}"
    (h_out * torch.randn_like(h_out)).sum().backward()
    assert vaf.gamma_prox.grad is not None and abs(float(vaf.gamma_prox.grad.item())) > 0.0, "VAF dead-grad stall!"

    ctm = CTMCrossPassSyncHalter(d=64, rank=16)
    hp, hc = torch.randn(2, 8, 64, requires_grad=True), torch.randn(2, 8, 64, requires_grad=True)
    hp_out = ctm(hp, hc, torch.randn(2, 8, 128))
    assert float(hp_out.min().item()) >= 0.0 and float(hp_out.max().item()) <= 1.0
    hp_out.mean().backward()
    assert hp.grad is not None and torch.isfinite(hp.grad).all()

    # 3. Mandate #7: DGMemoryCache overwrite freshness under capacity overload
    dgm = DGMemoryCache(max_slots=8, overwrite_cos=0.92, alpha_surp=2.0)
    k_target = torch.randn(32)
    v_old = torch.ones(16) * -1.0
    v_new = torch.ones(16) * 7.0
    dgm.write(k_target, v_old, gdn_surprise=5.0)
    for _ in range(20):
        dgm.write(torch.randn(32), torch.randn(16), gdn_surprise=0.2)
    act = dgm.write(k_target, v_new, gdn_surprise=5.0)
    retrieved = dgm.query(k_target)
    assert act == "overwrite" and retrieved is not None and float((retrieved - v_new).abs().max().item()) < 1e-5

    # 4. Mandate #8: ExecutableSAEv2 Boolean 2-of-3 rule compilation
    z_tr = (torch.rand(400, 12) > 0.6).float()
    y_tr = ((z_tr[:, 0] + z_tr[:, 1] + z_tr[:, 2]) >= 2.0).float()
    sae_ltf = ExecutableSAEv2(n_features=12).fit(z_tr, y_tr, steps=300, lr=0.2, l1=0.01)
    f1 = sae_ltf.f1_score(z_tr, y_tr)
    assert f1 >= 0.95, f"ExecutableSAEv2 F1 below 0.95: {f1:.4f}"

    out = {
        "FRONTIER_CONCEPTS_V3_SMOKE": "PASS",
        "lp_gdn_causal_leak": caus_leak,
        "lp_gdn_wy_vs_rec_err": round(wy_err, 8),
        "lp_gdn_doc_leak": round(doc_leak, 8),
        "procrustes_err_reduction_pct": round(100.0 * (1.0 - br_err / max(1e-8, raw_err_4)), 2),
        "procrustes_max_beta_k2": round(max_eig_prod, 4),
        "vaf_zero_shock_diff": vaf_diff,
        "vaf_gamma_grad": round(float(vaf.gamma_prox.grad.item()), 6),
        "dg_memory_overwrite_action": act,
        "executable_sae_v2_f1": round(f1, 4),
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
    print("Use --smoke to verify frontier_concepts_v3 prototypes.")


if __name__ == "__main__":
    main()
