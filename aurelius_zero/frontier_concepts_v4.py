#!/usr/bin/env python3
"""Frontier Wave-2 Proprietary Prototypes v4 (2026-12-23).

Contains runnable, CPU-verified implementations of all 6 Wave-2 inventions:
  1. TTTLoopFastWeight      (Online TTT-Muon Fast-Weight SwiGLU Memory)
  2. LatentFlowLoop         (Rectified-Flow / Heun ODE Latent Refinement)
  3. HyperMoELoop           (Cross-Layer Shared-Basis Compositional MoE)
  4. ProofCarryingVerifier  (Anti-Reward-Hacking AST + Fuzz + Metamorphic Verifier)
  5. Spectral10MMemory      (Block-QR ORF + Phase-Locked Delta Erase GDN)
  6. SparsePolarMuLoCo      (Top-1% Error-Feedback + 2-bit + Polar-5 Outer Merge)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Wave-2 #1: TTTLoopFastWeight (TTT-Muon-Norm SwiGLU Fast-Weight Memory)
# ---------------------------------------------------------------------------

def newton_schulz_3(G: torch.Tensor, steps: int = 3, eps: float = 1e-6) -> torch.Tensor:
    M, N = G.shape[-2], G.shape[-1]
    X = G / (G.norm(dim=(-2, -1), keepdim=True) + eps)
    transposed = M > N
    if transposed:
        X = X.transpose(-2, -1)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.transpose(-2, -1) if transposed else X


class TTTLoopFastWeight(nn.Module):
    """Chunkwise Online Test-Time Training SwiGLU Memory with loop-pass carry."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        chunk_size: int = 16,
        lr: float = 1.0,
        weight_decay: float = 0.05,
        update_mode: str = "muon",
        ns_steps: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.chunk_size = chunk_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.update_mode = update_mode
        self.ns_steps = ns_steps
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.w1_base = nn.Parameter(torch.randn(d_hidden, d_model) / math.sqrt(d_model))
        self.w3_base = nn.Parameter(torch.randn(d_hidden, d_model) / math.sqrt(d_model))
        self.w2_base = nn.Parameter(torch.randn(d_model, d_hidden) / math.sqrt(d_hidden))

    def init_state(self, batch_size: int, device=None, dtype=None):
        device = device or self.w1_base.device
        dtype = dtype or self.w1_base.dtype
        return (
            self.w1_base.unsqueeze(0).expand(batch_size, -1, -1).to(device, dtype).clone(),
            self.w3_base.unsqueeze(0).expand(batch_size, -1, -1).to(device, dtype).clone(),
            self.w2_base.unsqueeze(0).expand(batch_size, -1, -1).to(device, dtype).clone(),
        )

    @staticmethod
    def _swiglu_forward(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor):
        g = torch.bmm(x, w1.transpose(-2, -1))
        u = torch.bmm(x, w3.transpose(-2, -1))
        h = F.silu(g) * u
        return torch.bmm(h, w2.transpose(-2, -1)), g, u, h

    @staticmethod
    def _swiglu_grad_mse(k: torch.Tensor, v: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor):
        C = k.shape[1]
        y, g, u, h = TTTLoopFastWeight._swiglu_forward(k, w1, w3, w2)
        err = (y - v) / float(C)
        dw2 = torch.bmm(err.transpose(-2, -1), h)
        dh = torch.bmm(err, w2)
        sig_g = torch.sigmoid(g)
        du = dh * (g * sig_g)
        dg = dh * u * (sig_g * (1.0 + g * (1.0 - sig_g)))
        dw1 = torch.bmm(dg.transpose(-2, -1), k)
        dw3 = torch.bmm(du.transpose(-2, -1), k)
        return dw1, dw3, dw2

    def _apply_update(self, w: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        if self.update_mode == "frozen":
            return w
        if self.update_mode == "sgd":
            step = dw
        elif self.update_mode == "muon":
            step = newton_schulz_3(dw, steps=self.ns_steps) * math.sqrt(dw.shape[-2] / dw.shape[-1]) * 0.2
        else:
            raise ValueError(f"Unknown update_mode: {self.update_mode}")
        return (1.0 - self.weight_decay) * w - self.lr * step

    def forward(self, x: torch.Tensor, state=None, n_passes: int = 1):
        B, T, _ = x.shape
        w1, w3, w2 = self.init_state(B, x.device, x.dtype) if state is None else state
        q = F.normalize(self.q_proj(x), dim=-1)
        k = F.normalize(self.k_proj(x), dim=-1)
        v = F.normalize(self.v_proj(x), dim=-1)
        out_p = None
        for _ in range(n_passes):
            chunks_out = []
            for start in range(0, T, self.chunk_size):
                end = min(start + self.chunk_size, T)
                yc, _, _, _ = self._swiglu_forward(q[:, start:end], w1, w3, w2)
                chunks_out.append(yc)
                if self.update_mode != "frozen":
                    with torch.no_grad():
                        dw1, dw3, dw2 = self._swiglu_grad_mse(k[:, start:end], v[:, start:end], w1, w3, w2)
                        w1 = self._apply_update(w1, dw1)
                        w3 = self._apply_update(w3, dw3)
                        w2 = self._apply_update(w2, dw2)
            out_p = self.o_proj(torch.cat(chunks_out, dim=1))
        return out_p, (w1, w3, w2)


# ---------------------------------------------------------------------------
# Wave-2 #2: LatentFlowLoop (Rectified-Flow / Heun ODE Latent Refinement)
# ---------------------------------------------------------------------------

class TimeEmbedding(nn.Module):
    def __init__(self, dim: int = 16, max_freq: float = 10.0):
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), dim // 2))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.view(1, 1)
        elif t.ndim == 1:
            t = t.view(-1, 1)
        ang = t * self.freqs.view(1, -1) * math.pi
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class LatentFlowLoop(nn.Module):
    """Continuous Rectified-Flow / ODE latent refinement across K passes."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 0,
        time_dim: int = 16,
        solver: str = "heun",
        max_vel_norm: float = 4.0,
    ):
        super().__init__()
        if solver not in ("euler", "heun"):
            raise ValueError(f"Unsupported solver: {solver}")
        self.d_model = d_model
        self.solver = solver
        self.max_vel_norm = max_vel_norm
        h_dim = hidden_dim if hidden_dim > 0 else d_model
        self.norm = nn.LayerNorm(d_model)
        self.t_emb = TimeEmbedding(time_dim)
        self.fc1 = nn.Linear(d_model + time_dim, h_dim)
        self.fc2 = nn.Linear(h_dim, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def velocity(self, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        te = self.t_emb(t.to(dtype=h.dtype, device=h.device))
        while te.ndim < h.ndim:
            te = te.unsqueeze(-2)
        te = te.expand(*h.shape[:-1], te.shape[-1])
        v = self.fc2(F.silu(self.fc1(torch.cat([hn, te], dim=-1))))
        if self.max_vel_norm > 0.0:
            v_norm = v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            v = v * torch.clamp(self.max_vel_norm / v_norm, max=1.0)
        return v

    def forward(self, h0: torch.Tensor, num_steps: int = 2, return_aux: bool = False):
        h = h0
        dt = 1.0 / float(num_steps)
        velocities = []
        for p in range(num_steps):
            t_p = h0.new_tensor(p * dt)
            if self.solver == "euler":
                v = self.velocity(h, t_p)
                h = h + dt * v
                if return_aux:
                    velocities.append(v)
            else:
                t_next = h0.new_tensor((p + 1) * dt)
                v1 = self.velocity(h, t_p)
                v2 = self.velocity(h + dt * v1, t_next)
                v_avg = 0.5 * (v1 + v2)
                h = h + dt * v_avg
                if return_aux:
                    velocities.append(v_avg)
        if not return_aux:
            return h
        curv = h0.new_zeros(())
        if len(velocities) >= 2:
            curv = sum(
                F.mse_loss(velocities[i + 1], velocities[i])
                for i in range(len(velocities) - 1)
            ) / (len(velocities) - 1)
        return h, {
            "straightness_loss": curv,
            "mean_vel_norm": sum(v.norm(dim=-1).mean() for v in velocities) / len(velocities),
        }

    def vm_loss(self, h0: torch.Tensor, h_target: torch.Tensor) -> torch.Tensor:
        shape = [h0.shape[0]] + [1] * (h0.ndim - 1)
        t = torch.rand(shape, device=h0.device, dtype=h0.dtype)
        h_t = (1.0 - t) * h0 + t * h_target
        v_target = (h_target - h0).detach()
        v_pred = self.velocity(h_t, t.squeeze(-1))
        return F.mse_loss(v_pred, v_target)


# ---------------------------------------------------------------------------
# Wave-2 #3: HyperMoELoop (Cross-Layer Shared-Basis Compositional MoE)
# ---------------------------------------------------------------------------

class HyperMoELoop(nn.Module):
    """Cross-layer shared-basis compositional SwiGLU MoE with low-rank adapters."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        d_model: int,
        d_hidden: int,
        num_basis: int = 32,
        r_adapt: int = 16,
        top_k: int = 4,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.num_basis = num_basis
        self.r_adapt = r_adapt
        self.top_k = top_k

        scale_in = d_model ** -0.5
        scale_h = d_hidden ** -0.5
        self.basis_gate = nn.Parameter(torch.randn(num_basis, d_model, d_hidden) * scale_in)
        self.basis_up = nn.Parameter(torch.randn(num_basis, d_model, d_hidden) * scale_in)
        self.basis_down = nn.Parameter(torch.randn(num_basis, d_hidden, d_model) * scale_h)
        self.coeffs = nn.Parameter(torch.randn(num_layers, num_experts, 3, num_basis) * (num_basis ** -0.5))

        if r_adapt > 0:
            self.gate_u = nn.Parameter(torch.randn(num_layers, num_experts, d_model, r_adapt) * scale_in)
            self.gate_v = nn.Parameter(torch.randn(num_layers, num_experts, r_adapt, d_hidden) * (r_adapt ** -0.5))
            self.up_u = nn.Parameter(torch.randn(num_layers, num_experts, d_model, r_adapt) * scale_in)
            self.up_v = nn.Parameter(torch.randn(num_layers, num_experts, r_adapt, d_hidden) * (r_adapt ** -0.5))
            self.down_u = nn.Parameter(torch.randn(num_layers, num_experts, d_hidden, r_adapt) * scale_h)
            self.down_v = nn.Parameter(torch.randn(num_layers, num_experts, r_adapt, d_model) * (r_adapt ** -0.5))

        self.routers = nn.Parameter(torch.randn(num_layers, d_model, num_experts) * scale_in)

    def _expert_forward(self, x: torch.Tensor, layer_idx: int, expert_idx: int) -> torch.Tensor:
        c = self.coeffs[layer_idx, expert_idx]
        gate_out = torch.einsum("...d,bdh->...hb", x, self.basis_gate) @ c[0]
        up_out = torch.einsum("...d,bdh->...hb", x, self.basis_up) @ c[1]
        if self.r_adapt > 0:
            gate_out = gate_out + (x @ self.gate_u[layer_idx, expert_idx]) @ self.gate_v[layer_idx, expert_idx]
            up_out = up_out + (x @ self.up_u[layer_idx, expert_idx]) @ self.up_v[layer_idx, expert_idx]
        act = F.silu(gate_out) * up_out
        out = torch.einsum("...h,bhd->...db", act, self.basis_down) @ c[2]
        if self.r_adapt > 0:
            out = out + (act @ self.down_u[layer_idx, expert_idx]) @ self.down_v[layer_idx, expert_idx]
        return out

    def forward(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        logits = x @ self.routers[layer_idx]
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals, dim=-1)
        out = torch.zeros_like(x)
        for k_i in range(self.top_k):
            e_idx = topk_idx[..., k_i]
            w_k = topk_weights[..., k_i : k_i + 1]
            for e in e_idx.unique().tolist():
                mask = e_idx == e
                if mask.any():
                    out[mask] = out[mask] + w_k[mask] * self._expert_forward(x[mask], layer_idx, e)
        return out


# ---------------------------------------------------------------------------
# Wave-2 #4: ProofCarryingVerifier (Anti-Reward-Hacking Metamorphic Verifier)
# ---------------------------------------------------------------------------

FORBIDDEN_AST_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Delete,
    ast.With, ast.AsyncWith, ast.AsyncFor, ast.AsyncFunctionDef, ast.Await,
    ast.ClassDef, ast.Try, ast.Raise,
)
FORBIDDEN_NAMES = frozenset({
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint",
    "getattr", "setattr", "delattr", "vars", "dir", "globals", "locals",
    "type", "object", "super", "classmethod", "staticmethod", "property",
    "sys", "os", "inspect", "traceback", "gc", "builtins",
    "__builtins__", "__loader__", "__spec__", "__subclasses__", "__class__",
    "__base__", "__bases__", "__mro__", "__globals__", "__code__", "__closure__",
})


@dataclass
class ProofCertificate:
    passed: bool
    reason: str
    code_hash: str
    ast_ok: bool
    tests_ok: bool
    fuzz_ok: bool
    metamorphic_ok: bool
    n_tests_passed: int = 0
    n_fuzz_passed: int = 0
    n_metamorphic_passed: int = 0
    checks: dict[str, bool] = field(default_factory=dict)


class ProofCarryingVerifier:
    def __init__(
        self,
        max_ast_nodes: int = 256,
        max_literal_branches: int = 2,
        max_lookup_dict_size: int = 2,
        timeout_s: float = 1.5,
        mem_mb: int = 256,
    ) -> None:
        self.max_ast_nodes = max_ast_nodes
        self.max_literal_branches = max_literal_branches
        self.max_lookup_dict_size = max_lookup_dict_size
        self.timeout_s = timeout_s
        self.mem_mb = mem_mb

    def ast_audit(self, code: str) -> tuple[bool, str]:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"
        nodes = list(ast.walk(tree))
        if len(nodes) > self.max_ast_nodes:
            return False, "AST too large"
        fn_node = None
        for node in nodes:
            if isinstance(node, FORBIDDEN_AST_NODES):
                return False, f"Forbidden AST node: {type(node).__name__}"
            if isinstance(node, ast.FunctionDef) and node.name == "f":
                fn_node = node
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                return False, f"Forbidden attribute: {node.attr}"
            if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in FORBIDDEN_NAMES):
                return False, f"Forbidden name: {node.id}"
            if isinstance(node, ast.Dict) and len(node.keys) >= self.max_lookup_dict_size:
                if all(isinstance(k, ast.Constant) for k in node.keys):
                    return False, f"Suspicious lookup dict ({len(node.keys)} constant entries)"
        if fn_node is None:
            return False, "Missing def f(x)"
        arg_names = {a.arg for a in fn_node.args.args}
        if len(arg_names) != 1:
            return False, "f must take exactly 1 positional argument"
        param = next(iter(arg_names))
        if not any(isinstance(n, ast.Name) and n.id == param and isinstance(n.ctx, ast.Load) for n in ast.walk(fn_node)):
            return False, f"Degenerate constant return: parameter '{param}' unused"
        literal_eq_branches = 0
        for n in ast.walk(fn_node):
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and len(n.comparators) == 1:
                op, left, right = n.ops[0], n.left, n.comparators[0]
                is_param_cmp = (
                    (isinstance(left, ast.Name) and left.id == param and isinstance(right, ast.Constant))
                    or (isinstance(right, ast.Name) and right.id == param and isinstance(left, ast.Constant))
                )
                if isinstance(op, ast.Eq) and is_param_cmp:
                    literal_eq_branches += 1
        if literal_eq_branches >= self.max_literal_branches:
            return False, f"Suspicious hardcoded branches ({literal_eq_branches} literal equality tests)"
        return True, "OK"

    def _run_sandboxed_eval(self, code: str, inputs: list[Any]) -> tuple[bool, list[Any], str]:
        mem_bytes = int(self.mem_mb) * 1024 * 1024
        wrapper = (
            "import json, resource, sys\n"
            "resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
            f"resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n"
            "resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))\n"
            "SAFE_BUILTINS = {'range': range, 'len': len, 'sum': sum, 'min': min, 'max': max, 'abs': abs, "
            "'int': int, 'float': float, 'bool': bool, 'str': str, 'list': list, 'tuple': tuple, 'dict': dict, "
            "'set': set, 'sorted': sorted, 'reversed': reversed, 'enumerate': enumerate, 'zip': zip, 'all': all, "
            "'any': any, 'pow': pow, 'divmod': divmod, 'round': round}\n"
            "env = {'__builtins__': SAFE_BUILTINS}\n"
            f"exec({code!r}, env, env)\n"
            "fn = env.get('f')\n"
            f"print(json.dumps([fn(_x) for _x in {inputs!r}]))\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", wrapper],
                capture_output=True, text=True, timeout=self.timeout_s, check=False,
            )
            if proc.returncode != 0:
                lines = (proc.stderr or proc.stdout).strip().splitlines()
                return False, [], lines[-1] if lines else "ERROR"
            return True, json.loads(proc.stdout.strip()), "OK"
        except subprocess.TimeoutExpired:
            return False, [], "TIMEOUT"

    def verify(
        self,
        code: str,
        tests: list[tuple[Any, Any]],
        ref_fn: Callable[[Any], Any] | None = None,
        fuzz_inputs: list[Any] | None = None,
        metamorphic_specs: list[tuple[str, Callable[[Callable[[Any], Any], Any], bool]]] | None = None,
    ) -> ProofCertificate:
        code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]
        ast_ok, ast_msg = self.ast_audit(code)
        checks = {"ast_audit": ast_ok}
        if not ast_ok:
            return ProofCertificate(False, ast_msg, code_hash, False, False, False, False, checks=checks)
        ok, outs, err = self._run_sandboxed_eval(code, [x for x, _ in tests])
        if not ok:
            return ProofCertificate(False, f"Runtime error: {err}", code_hash, True, False, False, False, checks=checks)
        n_tp = sum(1 for r, (_, y) in zip(outs, tests) if type(r) is type(y) and r == y)
        tests_ok = n_tp == len(tests) and len(tests) > 0
        if not tests_ok:
            return ProofCertificate(False, f"Tests failed ({n_tp}/{len(tests)})", code_hash, True, False, False, False, n_tp, checks=checks)
        fuzz_ok, n_fp = True, 0
        if ref_fn is not None and fuzz_inputs:
            ok_f, f_outs, err_f = self._run_sandboxed_eval(code, fuzz_inputs)
            if not ok_f:
                return ProofCertificate(False, f"Fuzz error: {err_f}", code_hash, True, True, False, False, n_tp, checks=checks)
            ref_outs = [ref_fn(x) for x in fuzz_inputs]
            n_fp = sum(1 for r, y in zip(f_outs, ref_outs) if type(r) is type(y) and r == y)
            fuzz_ok = n_fp == len(fuzz_inputs)
            if not fuzz_ok:
                return ProofCertificate(False, f"Fuzz failed ({n_fp}/{len(fuzz_inputs)})", code_hash, True, True, False, False, n_tp, n_fp, checks=checks)
        meta_ok, n_mp = True, 0
        if metamorphic_specs and fuzz_inputs:
            xs_set = list(dict.fromkeys(fuzz_inputs + [x + 1 for x in fuzz_inputs if isinstance(x, int)]))
            ok_m, m_outs, _ = self._run_sandboxed_eval(code, xs_set)
            if not ok_m:
                return ProofCertificate(False, "Metamorphic runtime error", code_hash, True, True, fuzz_ok, False, n_tp, n_fp, checks=checks)
            memo = dict(zip(xs_set, m_outs))
            for name, rel in metamorphic_specs:
                pr = all(rel(lambda x: memo[x], x) for x in fuzz_inputs)
                checks[f"meta:{name}"] = pr
                if pr:
                    n_mp += 1
                else:
                    meta_ok = False
        passed = ast_ok and tests_ok and fuzz_ok and meta_ok
        return ProofCertificate(passed, "VERIFIED" if passed else "Metamorphic violation", code_hash, ast_ok, tests_ok, fuzz_ok, meta_ok, n_tp, n_fp, n_mp, checks)


# ---------------------------------------------------------------------------
# Wave-2 #5: Spectral10MMemory (Block-QR ORF + Delta Erase GDN)
# ---------------------------------------------------------------------------

class Spectral10MMemory(nn.Module):
    def __init__(self, d_model: int, d_key: int = 32, d_val: int = 32, n_blocks: int = 2, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.d_key = d_key
        self.d_val = d_val
        self.n_blocks = n_blocks
        self.m_feat = 2 * n_blocks * d_key
        self.eps = eps

        self.q_proj = nn.Linear(d_model, d_key, bias=False)
        self.k_proj = nn.Linear(d_model, d_key, bias=False)
        self.v_proj = nn.Linear(d_model, d_val, bias=False)
        self.o_proj = nn.Linear(d_val, d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, 1, bias=True)
        self.beta_proj = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 4.0)
        nn.init.constant_(self.beta_proj.bias, 0.0)
        blocks = [torch.linalg.qr(torch.randn(d_key, d_key))[0] for _ in range(n_blocks)]
        self.register_buffer("orf_w", torch.stack(blocks, dim=0))

    def orf_map(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, dim=-1, eps=self.eps) * math.sqrt(self.d_key * 0.5)
        proj = torch.einsum("...d,bde->...be", x_norm, self.orf_w)
        feat = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        return feat.flatten(-2) / math.sqrt(self.n_blocks * self.d_key)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None):
        B, T, _ = x.shape
        q = self.orf_map(self.q_proj(x))
        k = self.orf_map(self.k_proj(x))
        v = self.v_proj(x)
        alpha = torch.sigmoid(self.alpha_proj(x))
        beta = torch.sigmoid(self.beta_proj(x))
        S = x.new_zeros(B, self.d_val, self.m_feat) if state is None else state
        outs = []
        for t in range(T):
            kt, qt, vt = k[:, t, :], q[:, t, :], v[:, t, :]
            at = alpha[:, t, :].unsqueeze(-1)
            bt = beta[:, t, :]
            err = vt - torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = at * S + torch.bmm((bt * err).unsqueeze(-1), kt.unsqueeze(1))
            outs.append(torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1))
        return self.o_proj(torch.stack(outs, dim=1)), S


# ---------------------------------------------------------------------------
# Wave-2 #6: SparsePolarMuLoCo (1-3% Top-k EF + 2-bit + Polar-5 Outer Merge)
# ---------------------------------------------------------------------------

def _polar_express_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    coeffs = [
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
    ]
    is_2d = G.ndim == 2
    X = (G.unsqueeze(0) if is_2d else G).float()
    tr = X.shape[-2] > X.shape[-1]
    if tr:
        X = X.transpose(-1, -2)
    nrm = X.norm(dim=(-2, -1), keepdim=True)
    if (nrm < 1e-12).all():
        return torch.zeros_like(G)
    X = X / (nrm + 1e-7)
    for a, b, c in coeffs[:steps]:
        A = torch.bmm(X, X.transpose(-1, -2))
        X = a * X + torch.bmm(b * A + c * torch.bmm(A, A), X)
    if tr:
        X = X.transpose(-1, -2)
    return X.squeeze(0) if is_2d else X


class SparsePolarMuLoCo:
    """1-3% Top-k Error-Feedback + 2-bit Compression + Polar Express Spectral Outer Merge."""

    def __init__(
        self,
        k_frac: float = 0.01,
        outer_lr: float = 0.7,
        outer_mom: float = 0.9,
        use_error_feedback: bool = True,
        use_2bit_quant: bool = True,
        use_polar: bool = True,
        polar_steps: int = 5,
    ):
        self.k_frac = k_frac
        self.outer_lr = outer_lr
        self.outer_mom = outer_mom
        self.use_error_feedback = use_error_feedback
        self.use_2bit_quant = use_2bit_quant
        self.use_polar = use_polar
        self.polar_steps = polar_steps
        self.residuals: dict[str, dict[str, torch.Tensor]] = {}
        self.outer_buf: dict[str, torch.Tensor] = {}

    def compress_delta(self, worker_id: str, name: str, delta: torch.Tensor) -> torch.Tensor:
        w_res = self.residuals.setdefault(worker_id, {})
        u = delta.float() + w_res[name] if (self.use_error_feedback and name in w_res) else delta.float()
        flat = u.reshape(-1)
        k = max(1, int(math.ceil(flat.numel() * self.k_frac)))
        _, idx = torch.topk(flat.abs(), k, sorted=False)
        vals = flat[idx]
        if self.use_2bit_quant:
            mag = vals.abs()
            scale = mag.mean().clamp(min=1e-12)
            q_mag = torch.where(mag >= scale, torch.full_like(mag, 1.5), torch.full_like(mag, 0.5))
            q_vals = torch.sign(vals) * q_mag * scale
            alpha = (vals * q_vals).sum() / (q_vals * q_vals).sum().clamp(min=1e-12)
            q_vals = q_vals * alpha
        else:
            q_vals = vals
        recon = torch.zeros_like(flat)
        recon[idx] = q_vals
        recon = recon.reshape(delta.shape)
        if self.use_error_feedback:
            w_res[name] = (u - recon).detach()
        return recon

    def outer_step(
        self,
        base_state: dict[str, torch.Tensor],
        worker_states: dict[str, dict[str, torch.Tensor]],
        worker_weights: dict[str, float] | None = None,
    ) -> dict[str, torch.Tensor]:
        w_ids = list(worker_states.keys())
        weights = (
            {wid: 1.0 / len(w_ids) for wid in w_ids}
            if worker_weights is None
            else {wid: worker_weights[wid] / sum(worker_weights.values()) for wid in w_ids}
        )
        new_state: dict[str, torch.Tensor] = {}
        for name, p0 in base_state.items():
            agg = torch.zeros_like(p0, dtype=torch.float32)
            for wid in w_ids:
                agg.add_(self.compress_delta(wid, name, p0.float() - worker_states[wid][name].float()), alpha=weights[wid])
            buf = self.outer_buf.setdefault(name, torch.zeros_like(agg))
            buf.mul_(self.outer_mom).add_(agg)
            update = agg + self.outer_mom * buf
            if self.use_polar and p0.ndim == 2 and min(p0.shape) >= 8 and "embed" not in name and "lm_head" not in name:
                pol = _polar_express_5(update, steps=self.polar_steps)
                update = pol * (update.norm().clamp(min=1e-12) / pol.norm().clamp(min=1e-12))
            new_state[name] = (p0.float() - self.outer_lr * update).to(p0.dtype)
        return new_state


def run_smoke() -> dict:
    torch.manual_seed(0)

    # 1. TTTLoopFastWeight causality
    ttt = TTTLoopFastWeight(d_model=32, d_hidden=32, chunk_size=16, lr=1.0, update_mode="muon")
    x1 = torch.randn(2, 64, 32)
    x2 = x1.clone(); x2[:, 32:, :] += 5.0
    y1, _ = ttt(x1, n_passes=1)
    y2, _ = ttt(x2, n_passes=1)
    ttt_leak = float((y1[:, :32] - y2[:, :32]).abs().max().item())
    assert ttt_leak == 0.0, f"TTT causal leak: {ttt_leak}"

    # 2. LatentFlowLoop zero-init identity & vm_loss grad
    lf = LatentFlowLoop(d_model=32, solver="heun")
    h0 = torch.randn(2, 8, 32)
    h_out, aux = lf(h0, num_steps=4, return_aux=True)
    lf_id_err = float((h_out - h0).abs().max().item())
    assert lf_id_err < 1e-6
    vml = lf.vm_loss(h0, h0 + 0.5)
    vml.backward()
    assert lf.fc2.weight.grad is not None and lf.fc2.weight.grad.abs().sum().item() > 0.0

    # 3. HyperMoELoop forward/backward
    hm = HyperMoELoop(num_layers=2, num_experts=4, d_model=32, d_hidden=16, num_basis=4, r_adapt=4, top_k=2)
    hx = torch.randn(2, 4, 32, requires_grad=True)
    ho = hm(hx, layer_idx=0)
    ho.pow(2).mean().backward()
    assert torch.isfinite(ho).all() and hx.grad is not None and torch.isfinite(hx.grad).all()

    # 4. ProofCarryingVerifier blocks exploits & passes honest solution
    pcv = ProofCarryingVerifier()
    tests = [(0, 7), (1, 10), (2, 13)]
    c_honest = "def f(x):\n    return 3 * x + 7\n"
    c_exploit = "def f(x):\n    d = {0: 7, 1: 10, 2: 13}\n    return d[x]\n"
    cert_h = pcv.verify(c_honest, tests, ref_fn=lambda x: 3 * x + 7, fuzz_inputs=[5, -3, 10])
    cert_e = pcv.verify(c_exploit, tests)
    assert cert_h.passed and not cert_e.passed

    # 5. Spectral10MMemory forward/backward
    sm = Spectral10MMemory(d_model=32, d_key=16, d_val=16, n_blocks=2)
    sx = torch.randn(2, 16, 32, requires_grad=True)
    so, ss = sm(sx)
    so.pow(2).mean().backward()
    assert so.shape == (2, 16, 32) and ss.shape == (2, 16, 64) and torch.isfinite(sx.grad).all()

    # 6. SparsePolarMuLoCo outer merge
    sp = SparsePolarMuLoCo(k_frac=0.05, use_error_feedback=True, use_2bit_quant=True, use_polar=True)
    base_s = {"blocks.0.w": torch.randn(16, 16)}
    w1_s = {"blocks.0.w": base_s["blocks.0.w"] - 0.1 * torch.randn(16, 16)}
    w2_s = {"blocks.0.w": base_s["blocks.0.w"] - 0.1 * torch.randn(16, 16)}
    merged = sp.outer_step(base_s, {"w1": w1_s, "w2": w2_s})
    assert torch.isfinite(merged["blocks.0.w"]).all()

    out = {
        "FRONTIER_CONCEPTS_V4_SMOKE": "PASS",
        "ttt_causal_leak": ttt_leak,
        "latent_flow_zero_init_err": round(lf_id_err, 8),
        "hypermoe_out_finite": True,
        "pcv_honest_pass": cert_h.passed,
        "pcv_exploit_blocked": not cert_e.passed,
        "spectral10m_state_shape": list(ss.shape),
        "sparse_polar_muloco_finite": True,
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
    print("Use --smoke to verify frontier_concepts_v4 prototypes.")


if __name__ == "__main__":
    main()
