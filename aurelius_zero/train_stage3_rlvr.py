#!/usr/bin/env python3
"""Stage-3B: Rank-1 All-Linear + MoE Verifier-Native RLVR (GRPO + AUR-VER-02)."""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_4b_a1b import AureliusZeroLM, ModelConfig
from train_stage3_opd import attach_all_linear_lora


def verify_exact_math(text: str, gold: str) -> float:
    """AUR-VER-02 anti-reward-hack math verifier: rejects multi-distinct-boxed stuffing."""
    boxes = [b.strip() for b in re.findall(r"\\boxed\{([^{}]+)\}", text)]
    if len(set(boxes)) != 1:
        return 0.0
    norm = lambda s: re.sub(r"\s+", "", s).strip().lower()
    return 1.0 if norm(boxes[0]) == norm(gold) else 0.0


def verify_python_syntax(code: str) -> float:
    """AST syntax verifier for Python code completions."""
    cleaned = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip(), flags=re.MULTILINE)
    if not cleaned.strip():
        return 0.0
    try:
        tree = ast.parse(cleaned)
        return 1.0 if len(tree.body) > 0 else 0.0
    except SyntaxError:
        return 0.0


def grpo_group_advantages(rewards: list[float]) -> list[float] | None:
    """Returns normalized advantages, or None when group has zero reward variance."""
    t = torch.tensor(rewards, dtype=torch.float32)
    std = float(t.std(unbiased=False).item())
    if std < 1e-6:
        return None
    adv = (t - t.mean()) / std
    return [float(x) for x in adv.tolist()]


def run_smoke() -> None:
    assert verify_exact_math(r"Answer: \boxed{42}", "42") == 1.0
    assert verify_exact_math(r"\boxed{41} or \boxed{42}", "42") == 0.0, "Failed multi-boxed rejection"
    assert verify_python_syntax("```python\ndef f(x):\n    return x + 1\n```") == 1.0
    assert verify_python_syntax("def broken(:") == 0.0
    assert grpo_group_advantages([1.0, 1.0, 1.0, 1.0]) is None
    adv = grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert adv is not None and abs(sum(adv)) < 1e-5

    torch.manual_seed(0)
    cfg = ModelConfig(
        d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
    )
    m = AureliusZeroLM(cfg)
    n_wrapped = attach_all_linear_lora(m, rank=1)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    idx = torch.randint(2, 256, (4, 32))
    tgt = torch.randint(2, 256, (4, 32))
    adv_t = torch.tensor(adv, dtype=torch.float32)

    m.train()
    for _ in range(2):
        opt.zero_grad()
        # Surrogate: advantage-weighted per-sample NLL + KL anchor
        losses = torch.stack([m.forward_loss(idx[i : i + 1], tgt[i : i + 1]) for i in range(4)])
        pg_loss = (adv_t * losses).mean() + 0.02 * losses.mean()
        assert torch.isfinite(pg_loss)
        pg_loss.backward()
        opt.step()

    print(json.dumps({
        "STAGE3_RLVR_SMOKE": "PASS",
        "rank": 1,
        "wrapped_layers": n_wrapped,
        "pg_loss": round(float(pg_loss.item()), 4),
    }))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    raise SystemExit("Pass --smoke for CPU verification, or integrate with rollout generator for Stage-3B.")


if __name__ == "__main__":
    main()
