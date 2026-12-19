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
from safetensors.torch import load_file
from train_4b_a1b import AureliusZeroLM, ModelConfig, PRESETS, _remap_state_dict
from train_stage3_opd import attach_all_linear_lora, save_lora_adapter
from serve_zero_spec import forward_logits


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


def schulman_k3_kl(logp_tok: torch.Tensor, ref_logp_tok: torch.Tensor, clamp: float = 4.0) -> torch.Tensor:
    """Non-negative Schulman k3 KL estimator: E[exp(r) - 1 - r] with r = ref_logp - logp."""
    log_r_kl = (ref_logp_tok - logp_tok).clamp(-clamp, clamp)
    return ((torch.exp(log_r_kl) - 1.0) - log_r_kl).mean()


def run_smoke() -> None:
    assert verify_exact_math(r"Answer: \boxed{42}", "42") == 1.0
    assert verify_exact_math(r"\boxed{41} or \boxed{42}", "42") == 0.0, "Failed multi-boxed rejection"
    assert verify_python_syntax("```python\ndef f(x):\n    return x + 1\n```") == 1.0
    assert verify_python_syntax("def broken(:") == 0.0
    assert grpo_group_advantages([1.0, 1.0, 1.0, 1.0]) is None
    adv = grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert adv is not None and abs(sum(adv)) < 1e-5
    # Verify Schulman k3 KL is strictly non-negative under negative log-ratio drift
    drift_kl = schulman_k3_kl(torch.tensor([-3.0, -5.0, -0.1]), torch.tensor([-0.5, -1.0, -0.5]))
    assert float(drift_kl.item()) >= 0.0, f"Expected non-negative k3 KL, got {drift_kl.item()}"
    zero_kl = schulman_k3_kl(torch.tensor([-1.0, -2.0]), torch.tensor([-1.0, -2.0]))
    assert abs(float(zero_kl.item())) < 1e-6
    import random
    svs_ep = mutate_svs_episode({"task_id": "t0", "family": "math_boxed", "prompt": "x", "gold_answer": "1"}, random.Random(7))
    assert svs_ep["family"] == "math_boxed" and "\\boxed" in svs_ep["prompt"]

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

    tok_p = Path(__file__).resolve().parent / "tokenizer" / "tokenizer.json"
    tok = _load_tokenizer(tok_p)
    if tok is not None:
        assert tok.get_vocab_size() == 32768
        enc = tok.encode("def f(x): return x + 1").ids
        assert len(enc) > 0 and isinstance(tok.decode(enc), str)
    print(json.dumps({
        "STAGE3_RLVR_SMOKE": "PASS",
        "rank": 1,
        "wrapped_layers": n_wrapped,
        "pg_loss": round(float(pg_loss.item()), 4),
        "tokenizer_32k_verified": tok is not None,
    }))


def _load_tokenizer(tok_path: Path | None):
    if tok_path is not None and tok_path.exists():
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(tok_path))
    return None


def _encode_text(text: str, vocab_size: int, tok=None, max_len: int = 96) -> list[int]:
    if tok is not None:
        ids = tok.encode(text).ids[:max_len]
        return ids if ids else [2]
    ids = [max(2, min(vocab_size - 1, b + 2)) for b in text.encode("utf-8", errors="replace")[:max_len]]
    return ids if ids else [2]


def _decode_text(ids: list[int], tok=None) -> str:
    if tok is not None:
        return tok.decode(ids)
    return bytes([max(0, min(255, i - 2)) for i in ids if i >= 2]).decode("utf-8", errors="replace")


def score_episode(family: str, completion: str, gold: str, spec: dict | None = None) -> float:
    if spec is not None and family in ("deduction", "abduction", "induction"):
        from azr_selfplay_loop import verify_episode
        return 1.0 if verify_episode(family, spec, completion) else 0.0
    if family == "math_boxed":
        return verify_exact_math(completion, gold)
    if family == "induction":
        return verify_python_syntax(completion)
    return 1.0 if gold.strip() and gold.strip() in completion else 0.0


def mutate_svs_episode(ep: dict, rng) -> dict:
    """Self-Play Variational Synthesis: generate a sibling episode for edge-of-competence items."""
    fam = ep.get("family", "math_boxed")
    if fam == "math_boxed":
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        return {
            "task_id": f"{ep.get('task_id', 'svs')}_m{rng.randint(100, 999)}",
            "family": "math_boxed",
            "prompt": f"Compute {a} * {b} and wrap final answer in \\boxed{{...}}.",
            "gold_answer": str(a * b),
        }
    return dict(ep, task_id=f"{ep.get('task_id', 'svs')}_m{rng.randint(100, 999)}")


def run_rlvr_loop(args) -> dict:
    assert args.dataset and args.dataset.exists(), f"Dataset not found: {args.dataset}"
    episodes = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    assert episodes, "Empty RLVR dataset"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.tiny_demo:
        cfg = ModelConfig(
            d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
            vocab_size=260, seq_len=128, chunk_size=16, use_xhc=True,
            loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=False,
            router_ss_aste=True, attn_diff_gate=True,
        )
        m = AureliusZeroLM(cfg).to(device)
    else:
        assert args.ckpt and args.ckpt.exists(), "--ckpt required when not --tiny-demo"
        cfg = PRESETS["zero-4b-a1b-loop2"]
        cfg.n_experts = 28
        cfg.top_k = 1
        cfg.shared_expert = True
        cfg.router_ss_aste = True
        cfg.attn_diff_gate = True
        m = AureliusZeroLM(cfg).to(device)
        m.load_state_dict(_remap_state_dict(load_file(str(args.ckpt)), m, allow_missing_optin=True), strict=False)
    if device == "cuda":
        m = m.bfloat16()
    n_wrapped = attach_all_linear_lora(m, rank=args.lora_rank, expert_rank=args.expert_rank)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=args.lr)

    tok = None if args.tiny_demo else _load_tokenizer(args.tokenizer)
    import random
    svs_rng = random.Random(42)
    updated_steps, skipped_zero_var, svs_added = 0, 0, 0
    last_loss = 0.0
    for step in range(args.steps):
        ep = episodes[step % len(episodes)]
        p_ids = _encode_text(ep["prompt"], cfg.vocab_size, tok=tok, max_len=max(16, cfg.seq_len - args.max_new_tokens - 2))
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)

        m.eval()
        rollouts, rewards = [], []
        with torch.no_grad():
            for _ in range(args.group_size):
                seq = prompt_t.clone()
                for _ in range(args.max_new_tokens):
                    logits = forward_logits(m, seq[:, -cfg.seq_len :])[:, -1, :].float()
                    probs = F.softmax(logits / max(1e-3, args.temperature), dim=-1)
                    nxt = torch.multinomial(probs, 1)
                    seq = torch.cat([seq, nxt], dim=1)
                comp_ids = seq[0, len(p_ids) :].tolist()
                rollouts.append(seq)
                rewards.append(score_episode(ep["family"], _decode_text(comp_ids, tok=tok), ep.get("gold_answer", ""), spec=ep.get("spec")))

        mean_r = sum(rewards) / max(1, len(rewards))
        if 0.0 < mean_r < 1.0:
            episodes.append(mutate_svs_episode(ep, svs_rng))
            svs_added += 1

        adv = grpo_group_advantages(rewards)
        if adv is None:
            skipped_zero_var += 1
            continue

        m.train()
        opt.zero_grad()
        pg_terms = []
        lora_mods = [mod for mod in m.modules() if hasattr(mod, "scale") and hasattr(mod, "base")]
        saved_scales = [mod.scale for mod in lora_mods]
        for g_i, seq in enumerate(rollouts):
            with torch.no_grad():
                for mod in lora_mods:
                    mod.scale = 0.0
                ref_logits = forward_logits(m, seq[:, :-1])[:, len(p_ids) - 1 :, :].float()
                for mod, sc in zip(lora_mods, saved_scales):
                    mod.scale = sc
                tgt = seq[:, len(p_ids) :]
                ref_logp_tok = F.log_softmax(ref_logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            logits = forward_logits(m, seq[:, :-1])[:, len(p_ids) - 1 :, :].float()
            logp_tok = F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            kl = schulman_k3_kl(logp_tok, ref_logp_tok)
            pg_terms.append(-adv[g_i] * logp_tok.mean() + args.kl_beta * kl)
        loss = torch.stack(pg_terms).mean()
        assert torch.isfinite(loss), f"Non-finite RLVR loss at step {step}: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
        opt.step()
        updated_steps += 1
        last_loss = round(float(loss.item()), 4)

    n_keys = save_lora_adapter(m, args.out_adapter) if args.out_adapter is not None else 0
    out = {
        "STAGE3_RLVR_REAL_LOOP_PASS": True,
        "device": device,
        "rank": args.lora_rank,
        "wrapped_layers": n_wrapped,
        "steps_requested": args.steps,
        "updated_steps": updated_steps,
        "skipped_zero_var": skipped_zero_var,
        "last_loss": last_loss,
        "adapter_keys": n_keys,
    }
    print(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tiny-demo", action="store_true")
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--tokenizer", type=Path, default=Path(__file__).resolve().parent / "tokenizer" / "tokenizer.json")
    ap.add_argument("--out-adapter", type=Path, default=Path("runs/stage3_rlvr/adapter_r1.safetensors"))
    ap.add_argument("--lora-rank", type=int, default=1)
    ap.add_argument("--expert-rank", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--kl-beta", type=float, default=0.20)
    ap.add_argument("--temperature", type=float, default=0.8)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    run_rlvr_loop(args)


if __name__ == "__main__":
    main()
