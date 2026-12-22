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
from ckpt_config_utils import load_aurelius_checkpoint
from train_4b_a1b import AureliusZeroLM, ModelConfig
from train_stage3_opd import attach_all_linear_lora, load_lora_adapter, save_lora_adapter
from serve_zero_spec import cached_sample_generate, forward_logits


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


def tar_length_multiplier(length: int, allow: int = 96, scale: float = 128.0) -> float:
    """PEAR-Go (arXiv:2612.29072) TAR: exact 1.0 on [0, allow], smooth hyperbolic decay beyond."""
    if allow <= 0 or length <= allow:
        return 1.0
    return 1.0 / (1.0 + (float(length - allow) / max(1.0, float(scale))))


def gspo_cispo_loss(
    logp_tok: torch.Tensor,
    old_logp_tok: torch.Tensor,
    adv: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    alpha_gspo: float = 0.5,
) -> torch.Tensor:
    """Fused GSPO (arXiv:2507.18071) + CISPO (arXiv:2506.13585) + DAPO Clip-Higher surrogate.

    Uses detached clipped importance weights so low-probability reasoning fork tokens keep gradient.
    """
    log_r_tok = (logp_tok - old_logp_tok.detach()).clamp(-4.0, 4.0)
    w_cispo = torch.exp(log_r_tok).detach().clamp(1.0 - eps_low, 1.0 + eps_high)
    log_r_seq = log_r_tok.mean()
    w_gspo = torch.exp(log_r_seq).detach().clamp(1.0 - eps_low, 1.0 + eps_high)
    w_mix = alpha_gspo * w_gspo + (1.0 - alpha_gspo) * w_cispo
    return -(w_mix * float(adv) * logp_tok).mean()


def run_smoke() -> None:
    assert verify_exact_math(r"Answer: \boxed{42}", "42") == 1.0
    assert verify_exact_math(r"\boxed{41} or \boxed{42}", "42") == 0.0, "Failed multi-boxed rejection"
    assert verify_python_syntax("```python\ndef f(x):\n    return x + 1\n```") == 1.0
    assert verify_python_syntax("def broken(:") == 0.0
    assert grpo_group_advantages([1.0, 1.0, 1.0, 1.0]) is None
    adv = grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert adv is not None and abs(sum(adv)) < 1e-5
    assert tar_length_multiplier(32, allow=64) == 1.0
    assert 0.0 < tar_length_multiplier(192, allow=64, scale=128.0) < 1.0
    # Verify GSPO+CISPO keeps non-zero grad on fork tokens with ratio > 1 + eps_high
    lp_test = torch.tensor([-0.5, -1.0, -0.8], requires_grad=True)
    old_lp_test = torch.tensor([-1.1, -1.0, -0.8])
    gc_loss = gspo_cispo_loss(lp_test, old_lp_test, adv=1.0)
    gc_loss.backward()
    assert lp_test.grad is not None and abs(float(lp_test.grad[0].item())) > 0.1, "Fork token grad vanished!"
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
    # Verify cached_sample_generate old_logp == forward_logits logp (ratio == 1.0 at step 0)
    # and 100% PassAwareLoRALinear save/reload chaining
    import tempfile
    from safetensors.torch import load_file
    cfg_r = ModelConfig(
        d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=False,
    )
    mr = AureliusZeroLM(cfg_r).eval()
    attach_all_linear_lora(mr, rank=16, expert_rank=1, per_pass_lora=True, n_passes=3)
    pr_t = torch.randint(2, 256, (1, 10))
    with torch.no_grad():
        seq_s, old_lp = cached_sample_generate(mr, pr_t, max_new_tokens=6, temperature=0.8, n_passes=2)
        lg_full = forward_logits(mr, seq_s[:, :-1], n_passes=2)[:, 9:, :].float()
        cur_lp = F.log_softmax(lg_full, dim=-1).gather(-1, seq_s[:, 10:].unsqueeze(-1)).squeeze(-1)
    logp_diff = float((old_lp - cur_lp).abs().max().item())
    assert logp_diff < 1e-4, f"cached_sample_generate vs forward_logits logp mismatch: {logp_diff}"
    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / "chain_lora.safetensors"
        n_saved = save_lora_adapter(mr, ap)
        mr2 = AureliusZeroLM(cfg_r).eval()
        attach_all_linear_lora(mr2, rank=16, expert_rank=1, per_pass_lora=True, n_passes=3)
        n_loaded = load_lora_adapter(mr2, ap)
        assert n_loaded == n_saved and n_saved > 0, f"Partial adapter chain: {n_loaded}/{n_saved}"
    # Verify frozen init-adapter reference snapshot & multi-epoch off-policy ratio > 0
    m_ref_chk = AureliusZeroLM(cfg_r).train()
    attach_all_linear_lora(m_ref_chk, rank=4, expert_rank=1, per_pass_lora=True, n_passes=2)
    with torch.no_grad():
        for n_p, p_p in m_ref_chk.named_parameters():
            if p_p.requires_grad and "lora_b" in n_p:
                p_p.fill_(0.05)
    t_named = [(n_p, p_p) for n_p, p_p in m_ref_chk.named_parameters() if p_p.requires_grad]
    ref_snap = {n_p: p_p.detach().clone() for n_p, p_p in t_named}
    with torch.no_grad():
        lg_opd = forward_logits(m_ref_chk, pr_t, n_passes=2)[:, -4:, :].float()
        lp_opd = F.log_softmax(lg_opd, dim=-1).gather(-1, pr_t[:, -4:].unsqueeze(-1)).squeeze(-1)
        # Perturb current policy weights to simulate RLVR drift
        for _, p_p in t_named:
            p_p.add_(0.02)
        cur_bak = {n_p: p_p.detach().clone() for n_p, p_p in t_named}
        try:
            for n_p, p_p in t_named:
                p_p.data.copy_(ref_snap[n_p])
            lg_snap = forward_logits(m_ref_chk, pr_t, n_passes=2)[:, -4:, :].float()
            lp_snap = F.log_softmax(lg_snap, dim=-1).gather(-1, pr_t[:, -4:].unsqueeze(-1)).squeeze(-1)
        finally:
            for n_p, p_p in t_named:
                p_p.data.copy_(cur_bak[n_p])
    ref_snap_diff = float((lp_opd - lp_snap).abs().max().item())
    assert ref_snap_diff < 1e-5, f"Frozen OPD ref snapshot mismatch: {ref_snap_diff}"
    # Verify 2-epoch inner PPO update produces ratio != 1.0 on epoch 2
    opt_chk = torch.optim.AdamW([p_p for _, p_p in t_named], lr=1e-2)
    seq_chk = torch.randint(2, 256, (2, 10))
    tgt_chk = seq_chk[:, 6:]
    with torch.no_grad():
        old_lp_chk = F.log_softmax(forward_logits(m_ref_chk, seq_chk[:, :-1], n_passes=2)[:, 5:, :].float(), dim=-1).gather(-1, tgt_chk.unsqueeze(-1)).squeeze(-1)
    max_ep2_ratio_dev = 0.0
    for ep_i in range(2):
        opt_chk.zero_grad()
        cur_lp_chk = F.log_softmax(forward_logits(m_ref_chk, seq_chk[:, :-1], n_passes=2)[:, 5:, :].float(), dim=-1).gather(-1, tgt_chk.unsqueeze(-1)).squeeze(-1)
        if ep_i == 1:
            max_ep2_ratio_dev = float((torch.exp(cur_lp_chk - old_lp_chk) - 1.0).abs().max().item())
        l_chk = 0.5 * (
            gspo_cispo_loss(cur_lp_chk[0:1], old_lp_chk[0:1], 1.0)
            + gspo_cispo_loss(cur_lp_chk[1:2], old_lp_chk[1:2], -1.0)
        )
        l_chk.backward()
        opt_chk.step()
    assert max_ep2_ratio_dev > 1e-5, f"Epoch 2 ratio did not deviate from 1.0: {max_ep2_ratio_dev}"
    print(json.dumps({
        "STAGE3_RLVR_SMOKE": "PASS",
        "rank": 1,
        "wrapped_layers": n_wrapped,
        "pg_loss": round(float(pg_loss.item()), 4),
        "old_vs_cur_logp_diff": round(logp_diff, 8),
        "ref_snap_diff": round(ref_snap_diff, 8),
        "ep2_max_ratio_dev": round(max_ep2_ratio_dev, 6),
        "chain_adapter_keys": f"{n_loaded}/{n_saved}",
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
        m, cfg, load_report = load_aurelius_checkpoint(
            args.ckpt,
            device=device,
            dtype=(torch.bfloat16 if device == "cuda" else torch.float32),
        )
        print(json.dumps({"load_keys": load_report["loaded_keys"], "n_experts": cfg.n_experts, "parent_experts": cfg.parent_experts}), flush=True)
    cfg.doc_mask = False
    if device == "cuda":
        m = m.bfloat16()
    n_wrapped = attach_all_linear_lora(m, rank=args.lora_rank, expert_rank=args.expert_rank, per_pass_lora=args.per_pass_lora, n_passes=3)
    init_adapter_keys = 0
    if args.init_adapter is not None and args.init_adapter.exists():
        from safetensors import safe_open
        with safe_open(str(args.init_adapter), framework="pt", device="cpu") as f:
            init_adapter_total = len(list(f.keys()))
        init_adapter_keys = load_lora_adapter(m, args.init_adapter)
        assert init_adapter_keys > 0, f"Loaded 0 keys from --init-adapter {args.init_adapter}"
        print(json.dumps({"init_adapter": str(args.init_adapter), "init_adapter_loaded": init_adapter_keys, "init_adapter_total": init_adapter_total}), flush=True)
    trainable_named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in trainable_named]
    ref_lora_snapshot = {n: p.detach().clone() for n, p in trainable_named} if init_adapter_keys > 0 else None
    opt = torch.optim.AdamW(trainable_params, lr=args.lr)
    rollout_passes = min(2, max(1, cfg.loop_passes))
    ppo_epochs = max(1, int(getattr(args, "ppo_epochs", 3)))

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
        with torch.no_grad():
            batch_prompt = prompt_t.expand(args.group_size, -1).contiguous()
            seqs_b, old_logps_b = cached_sample_generate(
                m, batch_prompt, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, n_passes=rollout_passes,
            )
            rollouts = [seqs_b[g_i : g_i + 1] for g_i in range(args.group_size)]
            old_logps = [old_logps_b[g_i : g_i + 1] for g_i in range(args.group_size)]
            rewards = []
            for g_i in range(args.group_size):
                comp_ids = seqs_b[g_i, len(p_ids) :].tolist()
                base_r = score_episode(ep["family"], _decode_text(comp_ids, tok=tok), ep.get("gold_answer", ""), spec=ep.get("spec"))
                # TAR shaping: preserve full reward inside allowance, smooth hyperbolic decay beyond
                eff_len = len(comp_ids)
                if cfg.eos_id in comp_ids:
                    eff_len = comp_ids.index(cfg.eos_id) + 1
                if base_r > 0.0:
                    base_r = base_r * tar_length_multiplier(eff_len, allow=args.tar_allow, scale=args.tar_scale)
                rewards.append(base_r)

        mean_r = sum(rewards) / max(1, len(rewards))
        if 0.0 < mean_r < 1.0:
            episodes.append(mutate_svs_episode(ep, svs_rng))
            svs_added += 1

        adv = grpo_group_advantages(rewards)
        if adv is None:
            skipped_zero_var += 1
            continue

        m.train()
        lora_mods = [mod for mod in m.modules() if hasattr(mod, "scale") and hasattr(mod, "base")]
        saved_scales = [mod.scale for mod in lora_mods]
        ref_logps = []
        tgts = []
        with torch.no_grad():
            if ref_lora_snapshot is not None:
                cur_backup = {n: p.detach().clone() for n, p in trainable_named}
                try:
                    for n, p in trainable_named:
                        p.data.copy_(ref_lora_snapshot[n])
                    for seq in rollouts:
                        ref_logits = forward_logits(m, seq[:, :-1], n_passes=rollout_passes)[:, len(p_ids) - 1 :, :].float()
                        tgt = seq[:, len(p_ids) :]
                        tgts.append(tgt)
                        ref_logps.append(F.log_softmax(ref_logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1))
                finally:
                    for n, p in trainable_named:
                        p.data.copy_(cur_backup[n])
            else:
                try:
                    for mod in lora_mods:
                        mod.scale = 0.0
                    for seq in rollouts:
                        ref_logits = forward_logits(m, seq[:, :-1], n_passes=rollout_passes)[:, len(p_ids) - 1 :, :].float()
                        tgt = seq[:, len(p_ids) :]
                        tgts.append(tgt)
                        ref_logps.append(F.log_softmax(ref_logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1))
                finally:
                    for mod, sc in zip(lora_mods, saved_scales):
                        mod.scale = sc

        for _ppo_ep in range(ppo_epochs):
            opt.zero_grad()
            pg_terms = []
            for g_i, seq in enumerate(rollouts):
                logits = forward_logits(m, seq[:, :-1], n_passes=rollout_passes)[:, len(p_ids) - 1 :, :].float()
                logp_tok = F.log_softmax(logits, dim=-1).gather(-1, tgts[g_i].unsqueeze(-1)).squeeze(-1)
                kl = schulman_k3_kl(logp_tok, ref_logps[g_i])
                if args.loss_mode == "gspo_cispo":
                    pg_term = gspo_cispo_loss(logp_tok, old_logps[g_i], adv[g_i], eps_low=args.eps_low, eps_high=args.eps_high, alpha_gspo=args.alpha_gspo)
                else:
                    pg_term = -adv[g_i] * logp_tok.mean()
                pg_terms.append(pg_term + args.kl_beta * kl)
            loss = torch.stack(pg_terms).mean()
            assert torch.isfinite(loss), f"Non-finite RLVR loss at step {step}: {loss}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            last_loss = round(float(loss.item()), 4)
        updated_steps += 1

    n_keys = save_lora_adapter(m, args.out_adapter) if args.out_adapter is not None else 0
    out = {
        "STAGE3_RLVR_REAL_LOOP_PASS": True,
        "device": device,
        "loss_mode": args.loss_mode,
        "ppo_epochs": ppo_epochs,
        "ref_anchored_to_init_adapter": bool(ref_lora_snapshot is not None),
        "tar_allow": args.tar_allow,
        "init_adapter_keys": init_adapter_keys,
        "rank": args.lora_rank,
        "wrapped_layers": n_wrapped,
        "steps_requested": args.steps,
        "updated_steps": updated_steps,
        "skipped_zero_var": skipped_zero_var,
        "svs_added": svs_added,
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
    ap.add_argument("--init-adapter", type=Path, default=None)
    ap.add_argument("--per-pass-lora", action="store_true")
    ap.add_argument("--loss-mode", choices=("grpo", "gspo_cispo"), default="gspo_cispo")
    ap.add_argument("--eps-low", type=float, default=0.20)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--alpha-gspo", type=float, default=0.5)
    ap.add_argument("--tar-allow", type=int, default=96)
    ap.add_argument("--tar-scale", type=float, default=128.0)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    run_rlvr_loop(args)


if __name__ == "__main__":
    main()
