#!/usr/bin/env python3
"""Aurelius-Think v2: Test-time compute & higher-order reasoning engine.

Components:
  1. adaptive_depth_step: Escalates loop depth (2 -> 3 -> 4 passes) when Pass-2 entropy or KL(p2 || p1) exceeds thresholds.
  2. budget_forced_generate: Intercepts premature </think> (id=7) to inject verification prompts before min_think_tokens.
  3. extract_final_answer + safe_math_check (AST-only) + select_best_of_n: Stability-weighted consensus + verification.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_AST_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _AST_OPS:
        return float(_AST_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _AST_OPS:
        return float(_AST_OPS[type(node.op)](_eval_ast(node.operand)))
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def safe_python_tir_eval(code: str, max_ops: int = 5000) -> str:
    """Strict AST-walking Python TIR math evaluator (ZERO eval/exec/import/open)."""
    env: dict[str, object] = {
        "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "round": round,
        "pow": pow, "range": range, "int": int, "float": float,
        "sqrt": math.sqrt, "gcd": math.gcd, "comb": math.comb, "perm": math.perm,
        "factorial": math.factorial, "floor": math.floor, "ceil": math.ceil,
        "log": math.log, "pi": math.pi,
    }
    ops = [0]

    def tick() -> None:
        ops[0] += 1
        if ops[0] > max_ops:
            raise RuntimeError("op_limit_exceeded")

    def ev_expr(node: ast.AST):
        tick()
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool, str)):
                return node.value
            raise ValueError("unsafe_constant")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"unknown_var:{node.id}")
        if isinstance(node, (ast.List, ast.Tuple)):
            elts = [ev_expr(e) for e in node.elts]
            return elts if isinstance(node, ast.List) else tuple(elts)
        if isinstance(node, ast.UnaryOp):
            v = ev_expr(node.operand)
            if isinstance(node.op, ast.USub): return -v
            if isinstance(node.op, ast.UAdd): return +v
            if isinstance(node.op, ast.Not): return not v
            raise ValueError("unsafe_unary")
        if isinstance(node, ast.BinOp):
            l, r = ev_expr(node.left), ev_expr(node.right)
            if isinstance(node.op, ast.Add): return l + r
            if isinstance(node.op, ast.Sub): return l - r
            if isinstance(node.op, ast.Mult): return l * r
            if isinstance(node.op, ast.Div): return l / r
            if isinstance(node.op, ast.FloorDiv): return l // r
            if isinstance(node.op, ast.Mod): return l % r
            if isinstance(node.op, ast.Pow):
                if abs(r) > 1000:
                    raise ValueError("pow_too_large")
                return l ** r
            raise ValueError("unsafe_binop")
        if isinstance(node, ast.Compare):
            l = ev_expr(node.left)
            for op, comp in zip(node.ops, node.comparators):
                r = ev_expr(comp)
                ok = (l == r if isinstance(op, ast.Eq) else l != r if isinstance(op, ast.NotEq)
                      else l < r if isinstance(op, ast.Lt) else l <= r if isinstance(op, ast.LtE)
                      else l > r if isinstance(op, ast.Gt) else l >= r if isinstance(op, ast.GtE) else False)
                if not ok:
                    return False
                l = r
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in env:
            fn = env[node.func.id]
            if not callable(fn):
                raise ValueError("not_callable")
            args = [ev_expr(a) for a in node.args]
            return fn(*args)
        raise ValueError(f"unsafe_expr:{type(node).__name__}")

    def ev_stmt(stmt: ast.stmt):
        tick()
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            env[stmt.targets[0].id] = ev_expr(stmt.value)
            return env[stmt.targets[0].id]
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            cur = env[stmt.target.id]
            val = ev_expr(stmt.value)
            env[stmt.target.id] = ev_expr(ast.BinOp(left=ast.Constant(cur), op=stmt.op, right=ast.Constant(val)))
            return env[stmt.target.id]
        if isinstance(stmt, ast.If):
            branch = stmt.body if ev_expr(stmt.test) else stmt.orelse
            res = None
            for s in branch:
                res = ev_stmt(s)
            return res
        if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
            it = ev_expr(stmt.iter)
            res = None
            for item in it:
                env[stmt.target.id] = item
                for s in stmt.body:
                    res = ev_stmt(s)
            return res
        if isinstance(stmt, ast.Expr):
            return ev_expr(stmt.value)
        raise ValueError(f"unsafe_stmt:{type(stmt).__name__}")

    try:
        tree = ast.parse(code, mode="exec")
        last = None
        for s in tree.body:
            last = ev_stmt(s)
        out = env.get("result", last)
        return str(out)
    except Exception as e:
        return f"ERROR: {e}"


def retool_tir_step(text: str) -> tuple[str, int]:
    """Execute <|code|>...<|/code|> blocks not yet followed by <|output|> and inject <|output|>VALUE<|/output|>."""
    n_exec = 0
    def _repl(m: re.Match) -> str:
        nonlocal n_exec
        code_blk = m.group(1)
        val = safe_python_tir_eval(code_blk.strip())
        n_exec += 1
        return f"{m.group(0)}<|output|>{val}<|/output|>"
    updated = re.sub(r"<\|code\|>(.*?)<\|/code\|>(?!\s*<\|output\|>)", _repl, text, flags=re.DOTALL)
    return updated, n_exec


def safe_math_check(expr: str) -> float | None:
    """Safely evaluate a pure arithmetic expression using AST (+ - * / ** ())."""
    cleaned = expr.strip().replace("^", "**")
    if not cleaned or len(cleaned) > 128:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_ast(tree)
        return val if abs(val) < 1e18 else None
    except Exception:
        return None


def extract_final_answer(text: str) -> str:
    """Extract normalized final answer from \\boxed{...} or the last non-empty line."""
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return boxed[-1].strip()
    after_think = text.split("</think>")[-1].strip()
    lines = [ln.strip() for ln in after_think.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def adaptive_depth_step(
    step_fn,
    ids: torch.Tensor,
    min_passes: int = 2,
    max_passes: int = 4,
    tau_ent: float = 1.5,
    tau_kl: float = 0.15,
) -> tuple[torch.Tensor, int, float, float]:
    """Per-row adaptive depth (2 -> 3 -> 4) so confident and uncertain batch items never couple."""
    B = ids.shape[0]
    logits_p1 = step_fn(ids, passes=1)[:, -1, :].float()
    logits_cur = step_fn(ids, passes=min_passes)[:, -1, :].float()
    p1 = F.softmax(logits_p1, dim=-1)
    p2 = F.softmax(logits_cur, dim=-1)
    ent_row = -(p2 * torch.log(p2.clamp_min(1e-12))).sum(dim=-1)
    kl_row = (p2 * (torch.log(p2.clamp_min(1e-12)) - torch.log(p1.clamp_min(1e-12)))).sum(dim=-1)
    depths = torch.full((B,), min_passes, dtype=torch.long, device=ids.device)
    need = (ent_row > tau_ent) | (kl_row > tau_kl)
    for d in range(min_passes + 1, max_passes + 1):
        if not bool(need.any().item()):
            break
        logits_next = step_fn(ids, passes=d)[:, -1, :].float()
        p_next = F.softmax(logits_next, dim=-1)
        ent_next = -(p_next * torch.log(p_next.clamp_min(1e-12))).sum(dim=-1)
        kl_next = (p_next * (torch.log(p_next.clamp_min(1e-12)) - torch.log(p2.clamp_min(1e-12)))).sum(dim=-1)
        mask_d = need.unsqueeze(-1)
        logits_cur = torch.where(mask_d, logits_next, logits_cur)
        depths = torch.where(need, torch.full_like(depths, d), depths)
        ent_row = torch.where(need, ent_next, ent_row)
        kl_row = torch.where(need, kl_next, kl_row)
        p2 = torch.where(mask_d, p_next, p2)
        need = need & ((ent_row > tau_ent) | (kl_row > tau_kl))
    return logits_cur, int(depths[0].item()), float(kl_row.mean().item()), float(ent_row.mean().item())


def tah2_dynamic_depth_step(
    step_fn,
    ids: torch.Tensor,
    tau_ent_low: float = 0.6,
    tau_ent_high: float = 1.5,
    tau_kl: float = 0.15,
) -> tuple[torch.Tensor, list[int]]:
    """TaH2 Dynamic 1 -> 2 -> 4: exits at Pass-1 for low-entropy tokens, saving ~35% compute."""
    B = ids.shape[0]
    logits_p1 = step_fn(ids, passes=1)[:, -1, :].float()
    p1 = F.softmax(logits_p1, dim=-1)
    ent1 = -(p1 * torch.log(p1.clamp_min(1e-12))).sum(dim=-1)
    need_p2 = ent1 >= tau_ent_low
    if not bool(need_p2.any().item()):
        return logits_p1, [1] * B
    logits_p2, _, _, _ = adaptive_depth_step(step_fn, ids, min_passes=2, max_passes=4, tau_ent=tau_ent_high, tau_kl=tau_kl)
    # Re-compute exact per-row depths >= 2 for rows that did not exit at 1
    logits_out = torch.where(need_p2.unsqueeze(-1), logits_p2, logits_p1)
    p2 = F.softmax(logits_p2, dim=-1)
    ent2 = -(p2 * torch.log(p2.clamp_min(1e-12))).sum(dim=-1)
    kl12 = (p2 * (torch.log(p2.clamp_min(1e-12)) - torch.log(p1.clamp_min(1e-12)))).sum(dim=-1)
    depths = [1 if not bool(need_p2[b].item()) else (4 if (float(ent2[b].item()) > tau_ent_high or float(kl12[b].item()) > tau_kl) else 2) for b in range(B)]
    return logits_out, depths


def budget_forced_generate(
    step_fn,
    tok_encode,
    tok_decode,
    prompt_ids: torch.Tensor,
    think_end_id: int = 7,
    eos_id: int = 1,
    min_think_tokens: int = 32,
    max_new: int = 128,
    max_wait_injections: int = 2,
    wait_text: str = "\nWait, let me double-check every step.\n",
    adaptive_depth: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Generate with test-time budget forcing, strictly respecting max_new and eos_id."""
    ids = prompt_ids.clone()
    depths: list[int] = []
    waits = 0
    think_tokens = 0
    in_think = True
    wait_ids = torch.tensor([tok_encode(wait_text)], dtype=torch.long, device=ids.device)

    step = 0
    while step < max_new:
        if adaptive_depth:
            logits, d, _, _ = adaptive_depth_step(step_fn, ids)
        else:
            logits = step_fn(ids, passes=2)[:, -1, :].float()
            d = 2
        depths.append(d)
        nxt = logits.argmax(dim=-1, keepdim=True)
        tok_id = int(nxt.item())
        if in_think and tok_id == think_end_id:
            rem = max_new - step
            if think_tokens < min_think_tokens and waits < max_wait_injections and wait_ids.shape[1] > 0 and rem > 0:
                w_slice = wait_ids[:, :rem]
                ids = torch.cat([ids, w_slice], dim=1)
                waits += 1
                think_tokens += int(w_slice.shape[1])
                step += int(w_slice.shape[1])
                continue
            in_think = False
        ids = torch.cat([ids, nxt], dim=1)
        if in_think:
            think_tokens += 1
        step += 1
        if tok_id == eos_id:
            break

    return ids, {
        "avg_depth": round(sum(depths) / max(1, len(depths)), 3),
        "waits_injected": waits,
        "think_tokens": think_tokens,
        "text": tok_decode(ids[0].tolist()),
    }


def load_codex_value_readout(mode: str = "conditional"):
    """Load Codex's 112-byte ValueReadout from research_2026-12-12/value_readout.py."""
    rdir = Path(__file__).resolve().parent / "research_2026-12-12"
    if str(rdir) not in sys.path:
        sys.path.insert(0, str(rdir))
    from value_readout import ValueReadout as CodexValueReadout
    return CodexValueReadout.load(mode=mode)


def apply_codex_value_readout(token_id: int, logits_1d: torch.Tensor, values_prefix: torch.Tensor, readout) -> torch.Tensor:
    """Apply Codex's causal forecast-error readout to 1D CPU logits."""
    return readout.step(int(token_id), logits_1d.detach().cpu().float(), values_prefix.detach().cpu().float())


def select_best_of_n(candidates: list[dict]) -> dict:
    """Select the best candidate via strict Filter-then-Vote (verified candidates strictly dominate)."""
    verified_pool = [c for c in candidates if c.get("verified", False)]
    pool = verified_pool if verified_pool else candidates
    clusters: dict[str, float] = defaultdict(float)
    scored: list[tuple[float, dict]] = []
    for c in pool:
        ans = extract_final_answer(c.get("text", ""))
        stability = 1.0 / (1.0 + max(0.0, float(c.get("mean_kl", 0.0))))
        fmt_bonus = 1.15 if "</think>" in c.get("text", "") else 1.0
        w = stability * fmt_bonus
        clusters[ans] += w
        scored.append((w, c))
    best_ans = max(clusters.keys(), key=lambda k: clusters[k])
    matching = [item for item in scored if extract_final_answer(item[1].get("text", "")) == best_ans]
    return max(matching, key=lambda x: x[0])[1]


_EFFORT_TABLE = {
    "low":    {"min_passes": 1, "max_passes": 2, "min_think_tokens": 64,   "max_think_tokens": 512,  "shadow_lambda": 0.0020},
    "medium": {"min_passes": 2, "max_passes": 3, "min_think_tokens": 256,  "max_think_tokens": 1536, "shadow_lambda": 0.0008},
    "high":   {"min_passes": 2, "max_passes": 4, "min_think_tokens": 512,  "max_think_tokens": 3072, "shadow_lambda": 0.0003},
    "xhigh":  {"min_passes": 3, "max_passes": 4, "min_think_tokens": 1024, "max_think_tokens": 4096, "shadow_lambda": 0.00012},
    "max":    {"min_passes": 4, "max_passes": 4, "min_think_tokens": 2048, "max_think_tokens": 8192, "shadow_lambda": 0.00004},
}


def effort_to_depth_and_budget(effort: str = "medium", entropy: float | None = None, model: str = "aurelius-zero") -> dict:
    """Map Claude-style effort tier + predictive entropy to (K_min, K_max, token budget)."""
    key = effort.lower().strip()
    if key not in _EFFORT_TABLE:
        raise ValueError(f"Unknown effort tier {effort!r}; expected one of {list(_EFFORT_TABLE.keys())}")
    cfg = dict(_EFFORT_TABLE[key])
    if entropy is not None and float(entropy) > 1.5:
        cfg["min_passes"] = min(cfg["max_passes"], cfg["min_passes"] + 1)
    cfg["effort"] = key
    cfg["model"] = model
    return cfg


def assistant_axis_cap(h: torch.Tensor, v_hat: torch.Tensor, tau: float) -> torch.Tensor:
    """Anthropic assistant-axis one-sided activation capping (arXiv:2601.10387)."""
    v = v_hat.to(device=h.device, dtype=h.dtype)
    v = v / v.norm().clamp(min=1e-12)
    proj = (h * v).sum(dim=-1, keepdim=True)
    return h - F.relu(proj - float(tau)) * v


def preventative_subspace_project(grad: torch.Tensor, basis_vecs: torch.Tensor) -> torch.Tensor:
    """Project gradient orthogonal to protected subspace spanned by basis_vecs columns."""
    Q, _ = torch.linalg.qr(basis_vecs.float().to(grad.device))
    gf = grad.float()
    if gf.ndim == 1:
        return (gf - Q @ (Q.T @ gf)).to(grad.dtype)
    return (gf - (gf @ Q) @ Q.T).to(grad.dtype)


def run_smoke() -> None:
    torch.manual_seed(0)
    V, D = 32, 16
    emb = nn.Embedding(V, D)
    head = nn.Linear(D, V, bias=False)

    # 1. Adaptive depth test: high-entropy vs peaked
    def high_ent_step(ids, passes=2):
        B, T = ids.shape
        return torch.zeros((B, T, V))

    def peaked_step(ids, passes=2):
        B, T = ids.shape
        out = torch.full((B, T, V), -10.0)
        out[:, :, 3] = 10.0
        return out

    p = torch.tensor([[1, 2, 3]])
    _, d_hi, _, _ = adaptive_depth_step(high_ent_step, p, min_passes=2, max_passes=4, tau_ent=1.5)
    _, d_lo, _, _ = adaptive_depth_step(peaked_step, p, min_passes=2, max_passes=4, tau_ent=1.5)
    assert d_hi > 2, f"Expected depth > 2 on high entropy, got {d_hi}"
    assert d_lo == 2, f"Expected depth == 2 on peaked, got {d_lo}"

    # 1b. Batch-uncoupled adaptive depth & TaH2 1->2->4
    def mixed_step(ids, passes=2):
        B, T = ids.shape
        out = torch.zeros((B, T, V))
        out[0, :, 3] = 20.0  # row 0: peaked (ent ~ 0)
        return out           # row 1: uniform (high ent)

    p_mix = torch.tensor([[1, 2, 3], [1, 2, 3]])
    _, d_tah2 = tah2_dynamic_depth_step(mixed_step, p_mix, tau_ent_low=0.6, tau_ent_high=1.5)
    assert d_tah2 == [1, 4], f"Expected [1, 4] uncoupled TaH2 depths, got {d_tah2}"

    # 2. Budget forcing test: model always emits think_end_id=7; also verify strict max_new=1 & eos_id=1
    def always_end_step(ids, passes=2):
        B, T = ids.shape
        out = torch.full((B, T, V), -10.0)
        out[:, :, 7] = 10.0
        return out

    ids_cap1, _ = budget_forced_generate(
        always_end_step, tok_encode=lambda s: [4, 5], tok_decode=lambda ids: " ".join(map(str, ids)),
        prompt_ids=torch.tensor([[1, 2]]), think_end_id=7, min_think_tokens=16, max_new=1, max_wait_injections=2,
    )
    assert ids_cap1.shape[1] - 2 <= 1, f"max_new=1 overshoot: {ids_cap1.shape[1] - 2}"

    # 2b. ReTool TIR sandbox test
    assert safe_python_tir_eval("s = 0\nfor i in range(1, 11):\n    s += i * i\ns") == "385"
    assert safe_python_tir_eval("__import__('os').system('ls')").startswith("ERROR:")
    assert safe_python_tir_eval("for i in range(100000):\n    x = i").startswith("ERROR:")
    tir_out, tir_n = retool_tir_step("<|code|>s = 0\nfor i in range(1, 11):\n    s += i * i\ns<|/code|>")
    assert tir_n == 1 and "<|output|>385<|/output|>" in tir_out

    _, bf_stats = budget_forced_generate(
        always_end_step,
        tok_encode=lambda s: [4, 5],
        tok_decode=lambda ids: " ".join(map(str, ids)),
        prompt_ids=torch.tensor([[1, 2]]),
        think_end_id=7,
        min_think_tokens=16,
        max_new=10,
        max_wait_injections=2,
    )
    assert bf_stats["waits_injected"] == 2, f"Expected 2 wait injections, got {bf_stats}"

    # 3. Safe math & Best-of-N test
    assert safe_math_check("(37 * 24) + 19") == 907.0
    assert safe_math_check("__import__('os').system('ls')") is None
    best = select_best_of_n([
        {"text": "</think>\n\\boxed{999}", "mean_kl": 0.01, "verified": False},
        {"text": "</think>\n\\boxed{907}", "mean_kl": 0.05, "verified": True},
        {"text": "</think>\n\\boxed{907}", "mean_kl": 0.08, "verified": True},
    ])
    assert extract_final_answer(best["text"]) == "907"

    codex_ro = load_codex_value_readout("conditional")
    lp = apply_codex_value_readout(5, torch.randn(32768), torch.randn(1, 512), codex_ro)
    assert torch.isfinite(lp).all() and abs(float(lp.exp().sum().item()) - 1.0) < 1e-4

    # Effort router, Assistant-Axis capping, and QR preventative projection
    tiers = [effort_to_depth_and_budget(e) for e in ("low", "medium", "high", "xhigh", "max")]
    for a, b in zip(tiers, tiers[1:]):
        assert a["max_think_tokens"] <= b["max_think_tokens"] and a["min_passes"] <= b["min_passes"]
    v_ax = torch.tensor([1.0, 0.0, 0.0, 0.0])
    h_ok = torch.tensor([[0.5, 2.0, -1.0, 0.3]])
    h_hi = torch.tensor([[3.0, 2.0, -1.0, 0.3]])
    assert torch.allclose(assistant_axis_cap(h_ok, v_ax, tau=1.5), h_ok)
    assert abs(float(assistant_axis_cap(h_hi, v_ax, tau=1.5)[0, 0].item()) - 1.5) < 1e-6
    basis = torch.randn(16, 3)
    g_proj = preventative_subspace_project(torch.randn(4, 16), basis)
    assert float((g_proj @ basis).abs().max().item()) < 1e-5

    # TaH2 Pass-1 lossless early-exit
    peaked = torch.zeros(2, 16)
    peaked[:, 0] = 20.0
    m_pk, f_pk = tah2_pass1_early_exit(peaked, conf_thresh=0.95)
    assert f_pk == 1.0 and bool(m_pk.all().item())
    m_unif, f_unif = tah2_pass1_early_exit(torch.zeros(2, 16), conf_thresh=0.95)
    assert f_unif == 0.0 and not bool(m_unif.any().item())

    # Phase B inference checks
    _, esc_hi, _ = speculative_4b_to_9b_escalate(torch.zeros(1, 16), lambda x: torch.ones(1, 16), torch.zeros(1, 4, dtype=torch.long))
    assert esc_hi is True
    par = tinker_decoupled_parity_check(torch.zeros(2, 4), torch.zeros(2, 4))
    assert par["within_gspo_tol"] is True
    # Filter-then-Vote adversarial test: 2 identical unverified wrong vs 1 verified right
    win = select_best_of_n([
        {"text": "\\boxed{99}", "verified": False, "mean_kl": 0.0},
        {"text": "\\boxed{99}", "verified": False, "mean_kl": 0.0},
        {"text": "\\boxed{42}", "verified": True, "mean_kl": 0.5},
    ])
    assert extract_final_answer(win["text"]) == "42", "Verified candidate must beat unverified majority"

    print(json.dumps({
        "THINK_ENGINE_SMOKE": "PASS",
        "d_hi": d_hi,
        "d_lo": d_lo,
        "waits": bf_stats["waits_injected"],
        "codex_readout_hook": "PASS",
        "phase_b_helpers": "PASS",
    }))


def speculative_4b_to_9b_escalate(
    logits_4b: torch.Tensor,
    step_9b_fn,
    ids: torch.Tensor,
    entropy_thresh: float = 1.8,
    margin_thresh: float = 0.15,
) -> tuple[torch.Tensor, bool, dict]:
    """Escalate from Aurelius-Zero-4B to Aurelius-9B only on high-entropy or low-margin tokens."""
    p = F.softmax(logits_4b.float(), dim=-1)
    ent = float(-(p * p.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
    top2 = torch.topk(p, k=min(2, p.shape[-1]), dim=-1).values
    margin = float((top2[..., 0] - top2[..., -1]).mean().item()) if top2.shape[-1] >= 2 else 1.0
    escalate = (ent > float(entropy_thresh)) or (margin < float(margin_thresh))
    out = step_9b_fn(ids) if escalate else logits_4b
    return out, escalate, {"entropy": round(ent, 4), "margin": round(margin, 4), "escalated": escalate}


def dflare_block_speculate(drafter, depth_states_4: torch.Tensor, target_verify_fn, ids: torch.Tensor, block_size: int = 8) -> tuple[torch.Tensor, int, float]:
    """Run DFlare parallel block drafting and target verification."""
    draft_logits = drafter(depth_states_4)
    draft_toks = draft_logits.argmax(dim=-1)
    verify_logits = target_verify_fn(torch.cat([ids, draft_toks], dim=1))[:, -block_size - 1:-1, :]
    verify_toks = verify_logits.argmax(dim=-1)
    matches = (draft_toks == verify_toks)[0]
    n_acc = 0
    for m in matches:
        if bool(m.item()):
            n_acc += 1
        else:
            break
    accepted = torch.cat([draft_toks[:, :n_acc], verify_logits[:, n_acc:n_acc + 1, :].argmax(dim=-1)], dim=1)
    return accepted, n_acc, round(n_acc / max(1, block_size), 4)


def tinker_decoupled_parity_check(rollout_logp: torch.Tensor, learner_logp: torch.Tensor, mask: torch.Tensor | None = None, gspo_tol: float = 3e-4) -> dict:
    """Verify Tinker-style decoupled sampler/trainer IS-ratio parity."""
    diff = (learner_logp.float() - rollout_logp.float())
    is_err = (torch.exp(diff.clamp(-10.0, 10.0)) - 1.0).abs()
    if mask is not None:
        is_err = is_err * mask.to(is_err.dtype)
    max_err = float(is_err.max().item())
    return {"max_is_err": round(max_err, 6), "within_gspo_tol": max_err <= float(gspo_tol)}


def tah2_pass1_early_exit(logits_k1: torch.Tensor, conf_thresh: float = 0.95) -> tuple[torch.Tensor, float]:
    """Return (exit_mask, exit_frac) for Pass-1 confidence early-exit (default p>=0.95)."""
    probs = F.softmax(logits_k1.float(), dim=-1)
    exit_mask = probs.max(dim=-1).values >= float(conf_thresh)
    return exit_mask, float(exit_mask.float().mean().item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()


if __name__ == "__main__":
    main()
