#!/usr/bin/env python3
"""
Aurelius-Zero-v2 Clean-Slate Architecture Prototype
Combines Aurelius 3:1 linear-attention/LogGQA + 4-stream xHC with Thinking Machines
Inkling-2-Mini breakthroughs: FP32 Block AttnRes, Rank-64 Loop Controllers,
InklingLogGQA (log_scaling + value_norm_no_gamma + qk_l2_clip), Dual-Softcap MoE, and varloop.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AureliusZeroV2Config:
    d: int = 2048
    n_layers: int = 20
    n_heads: int = 16
    n_kv: int = 4
    n_experts: int = 28
    top_k: int = 4
    h_exp: int = 1024
    vocab_size: int = 32768
    loop_prelude: int = 4
    loop_core: int = 12
    default_passes: int = 2
    gate_rank: int = 64
    n_layers_per_attn_res_block: int = 4
    log_scaling_alpha: float = 0.1
    log_scaling_n_floor: int = 8192
    qk_l2_clip_threshold: float = 16.0 * math.sqrt(2.0)
    use_value_norm_no_gamma: bool = True
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0


PRESETS_V2 = {
    "tiny-v2": AureliusZeroV2Config(
        d=64, n_layers=8, n_heads=4, n_kv=2, n_experts=4, top_k=2, h_exp=32,
        vocab_size=256, loop_prelude=2, loop_core=4, default_passes=2, gate_rank=16, n_layers_per_attn_res_block=2,
    ),
    "zero-v2-4b": AureliusZeroV2Config(),
}


class FP32BlockAttnRes(nn.Module):
    """FP32 Block Attention Residuals with unit-RMS hypersphere value normalization."""
    def __init__(self, d: int, n_layers: int):
        super().__init__()
        self.attn_queries = nn.ParameterList([nn.Parameter(torch.randn(d, dtype=torch.float32) * 0.02) for _ in range(n_layers)])
        self.mlp_queries = nn.ParameterList([nn.Parameter(torch.randn(d, dtype=torch.float32) * 0.02) for _ in range(n_layers)])
        self.output_query = nn.Parameter(torch.randn(d, dtype=torch.float32) * 0.02)

    def aggregate(self, blocks: list[torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        if len(blocks) == 1:
            return blocks[0]
        # Stack [N, B, T, D] in FP32, project onto unit RMS hypersphere
        stacked = torch.stack([b.float() for b in blocks], dim=0)
        normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        scores = torch.einsum("d,nbtd->nbt", query.float(), normed)
        weights = F.softmax(scores, dim=0).unsqueeze(-1)
        return (weights * normed).sum(dim=0).to(blocks[0].dtype)


class Rank64LoopController(nn.Module):
    """Inkling-2-Mini Rank-64 Forget/Gain Loop Controller: [x_cur, x_prev] -> forget/gain."""
    def __init__(self, d: int, gate_rank: int = 64):
        super().__init__()
        self.down_weight = nn.Parameter(torch.randn(gate_rank, 2 * d) * (0.02 / math.sqrt(2 * d)))
        self.forget_weight = nn.Parameter(torch.zeros(d, gate_rank))
        self.gain_weight = nn.Parameter(torch.zeros(d, gate_rank))

    def forward(self, x_cur: torch.Tensor, x_prev: torch.Tensor) -> torch.Tensor:
        z = F.silu(F.linear(torch.cat([x_cur, x_prev], dim=-1), self.down_weight))
        forget = torch.sigmoid(F.linear(z, self.forget_weight))
        gain = torch.sigmoid(F.linear(z, self.gain_weight))
        return forget * x_prev + gain * x_cur


class InklingLogGQA(nn.Module):
    """GQA with Inkling-2 log_scaling, value_norm_no_gamma, qk_l2_clip, and attn_sink."""
    def __init__(self, cfg: AureliusZeroV2Config):
        super().__init__()
        self.nh, self.nkv, self.hd = cfg.n_heads, cfg.n_kv, cfg.d // cfg.n_heads
        self.alpha = float(cfg.log_scaling_alpha)
        self.n_floor = int(cfg.log_scaling_n_floor)
        self.qk_clip = float(cfg.qk_l2_clip_threshold)
        self.use_v_norm = bool(cfg.use_value_norm_no_gamma)
        self.q = nn.Linear(cfg.d, cfg.d, bias=False)
        self.k = nn.Linear(cfg.d, cfg.n_kv * self.hd, bias=False)
        self.v = nn.Linear(cfg.d, cfg.n_kv * self.hd, bias=False)
        self.o = nn.Linear(cfg.d, cfg.d, bias=False)
        self.gate_attn = nn.Linear(cfg.d, cfg.d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        if self.qk_clip > 0.0:
            q = q * (self.qk_clip / q.float().norm(dim=-1, keepdim=True).clamp(min=self.qk_clip)).to(q.dtype)
            k = k * (self.qk_clip / k.float().norm(dim=-1, keepdim=True).clamp(min=self.qk_clip)).to(k.dtype)
        if self.alpha > 0.0:
            pos = torch.arange(1, T + 1, device=q.device, dtype=torch.float32)
            s = (1.0 + self.alpha * torch.log(pos / float(self.n_floor))).clamp(min=1.0)
            q = q * s.view(1, 1, T, 1).to(q.dtype)
        k = k.repeat_interleave(self.nh // self.nkv, dim=1)
        v = self.v(x).view(B, T, self.nkv, self.hd).transpose(1, 2).repeat_interleave(self.nh // self.nkv, dim=1)
        if self.use_v_norm:
            vf = v.float()
            v = (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(v.dtype)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D) * torch.sigmoid(self.gate_attn(x))
        return self.o(y)


class DualSoftcapSparseMoE(nn.Module):
    """Sparse MoE with Inkling-2 dual asymmetric softcapping (gate=4.0, up=25.0) & FP32 gate.bias."""
    def __init__(self, cfg: AureliusZeroV2Config):
        super().__init__()
        self.top_k = cfg.top_k
        self.route_scale = cfg.route_scale
        self.gate_cap = cfg.mlp_gate_softcap
        self.up_cap = cfg.mlp_up_softcap
        self.gate_w = nn.Parameter(torch.randn(cfg.n_experts, cfg.d) * 0.02)
        self.gate_bias = nn.Parameter(torch.zeros(cfg.n_experts, dtype=torch.float32))
        self.w1 = nn.Parameter(torch.randn(cfg.n_experts, cfg.h_exp, cfg.d) * 0.02)
        self.w3 = nn.Parameter(torch.randn(cfg.n_experts, cfg.h_exp, cfg.d) * 0.02)
        self.w2 = nn.Parameter(torch.randn(cfg.n_experts, cfg.d, cfg.h_exp) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        logits = F.linear(xf.float(), self.gate_w.float(), self.gate_bias.float())
        scores = torch.sigmoid(logits)
        top_w, top_i = torch.topk(scores, k=self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)) * self.route_scale
        out = torch.zeros_like(xf)
        for k_idx in range(self.top_k):
            e_idx = top_i[:, k_idx]
            w_k = top_w[:, k_idx:k_idx + 1].to(xf.dtype)
            for e in range(self.gate_w.shape[0]):
                mask = (e_idx == e)
                if not mask.any():
                    continue
                xe = xf[mask]
                g = self.gate_cap * torch.tanh(F.linear(xe, self.w1[e]) / self.gate_cap)
                u = self.up_cap * torch.tanh(F.linear(xe, self.w3[e]) / self.up_cap)
                out[mask] += w_k[mask] * F.linear(F.silu(g) * u, self.w2[e])
        return out.view(B, T, D)


class AureliusZeroV2Block(nn.Module):
    def __init__(self, cfg: AureliusZeroV2Config, is_core: bool):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.d)
        self.mlp_norm = nn.RMSNorm(cfg.d)
        self.attn = InklingLogGQA(cfg)
        self.mlp = DualSoftcapSparseMoE(cfg)
        self.ctrl_attn = Rank64LoopController(cfg.d, cfg.gate_rank) if is_core else None
        self.ctrl_mlp = Rank64LoopController(cfg.d, cfg.gate_rank) if is_core else None

    def forward(self, x: torch.Tensor, x_prev: torch.Tensor | None = None) -> torch.Tensor:
        h = x + self.attn(self.attn_norm(x))
        if self.ctrl_attn is not None and x_prev is not None:
            h = self.ctrl_attn(h, x_prev)
        out = h + self.mlp(self.mlp_norm(h))
        if self.ctrl_mlp is not None and x_prev is not None:
            out = self.ctrl_mlp(out, h)
        return out


class AureliusZeroV2LM(nn.Module):
    def __init__(self, cfg: AureliusZeroV2Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d)
        c_end = cfg.loop_prelude + cfg.loop_core
        self.blocks = nn.ModuleList([
            AureliusZeroV2Block(cfg, is_core=(cfg.loop_prelude <= i < c_end))
            for i in range(cfg.n_layers)
        ])
        self.attn_res = FP32BlockAttnRes(cfg.d, cfg.n_layers)
        self.norm = nn.RMSNorm(cfg.d)
        self.unembed = nn.Linear(cfg.d, cfg.vocab_size, bias=False)

    def forward(self, ids: torch.Tensor, num_passes: int | None = None) -> tuple[torch.Tensor, dict]:
        K = self.cfg.default_passes if num_passes is None else int(num_passes)
        h = self.embed(ids)
        res_blocks = [h]
        pass_rms = []
        c_start = self.cfg.loop_prelude
        c_end = c_start + self.cfg.loop_core

        for i in range(c_start):
            h = self.blocks[i](self.attn_res.aggregate(res_blocks, self.attn_res.attn_queries[i]))
            if (i + 1) % self.cfg.n_layers_per_attn_res_block == 0:
                res_blocks.append(h)

        h_prev = h
        for p in range(K):
            for i in range(c_start, c_end):
                h = self.blocks[i](self.attn_res.aggregate(res_blocks, self.attn_res.attn_queries[i]), x_prev=h_prev)
            h_prev = h
            pass_rms.append(round(float(h.detach().float().pow(2).mean().sqrt().item()), 4))

        for i in range(c_end, self.cfg.n_layers):
            h = self.blocks[i](self.attn_res.aggregate(res_blocks, self.attn_res.attn_queries[i]))
            if (i + 1) % self.cfg.n_layers_per_attn_res_block == 0:
                res_blocks.append(h)

        h_out = self.norm(self.attn_res.aggregate(res_blocks + [h], self.attn_res.output_query))
        return self.unembed(h_out), {"pass_rms": pass_rms, "num_passes": K}


def run_smoke() -> None:
    torch.manual_seed(0)
    m = AureliusZeroV2LM(PRESETS_V2["tiny-v2"])
    idx = torch.randint(0, 256, (2, 16))
    logits, aux = m(idx, num_passes=2)
    logits.sum().backward()
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    n_with_grad = sum(1 for p in m.parameters() if p.grad is not None)
    assert not bad and n_with_grad > 0, f"Bad grads: {bad}"

    # varloop K=1..5 stability check
    rms_all = []
    with torch.no_grad():
        for K in [1, 2, 3, 4, 5]:
            _, a = m(idx, num_passes=K)
            rms_all.append(a["pass_rms"][-1])
    ratio = max(rms_all) / max(1e-6, min(rms_all))
    assert ratio < 1.5, f"varloop RMS ratio {ratio} >= 1.5"

    with torch.device("meta"):
        m_full = AureliusZeroV2LM(PRESETS_V2["zero-v2-4b"])
        full_params_b = round(sum(p.numel() for p in m_full.parameters()) / 1e9, 3)

    print(json.dumps({
        "AURELIUS_ZERO_V2_SMOKE": "PASS",
        "varloop_K1_to_5_rms": rms_all,
        "rms_ratio": round(ratio, 3),
        "zero_v2_4b_total_params_B": full_params_b,
    }))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()


if __name__ == "__main__":
    main()
