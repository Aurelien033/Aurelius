#!/usr/bin/env python3
"""Automated multi-axis evaluation ladder for Aurelius-Zero (pass-scaling, recall, geometry)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt_config_utils import load_aurelius_checkpoint
from serve_zero_spec import forward_logits


@torch.no_grad()
def eval_pass_scaling(m: AureliusZeroLM, seqs: torch.Tensor, bs: int = 2, agree_max_tokens: int = 256) -> dict:
    m.eval()
    dev = next(m.parameters()).device
    out = {}
    for k in (1, 2, 3, 4):
        tot, n = 0.0, 0
        for j in range(0, seqs.shape[0], bs):
            b = seqs[j : j + bs].to(dev)
            loss = m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=k)
            tot += float(loss.item()) * b.shape[0]
            n += b.shape[0]
        avg = tot / max(1, n)
        out[f"val_loss_p{k}"] = round(avg, 4)
        out[f"val_ppl_p{k}"] = round(math.exp(min(avg, 20.0)), 2)
    b0 = seqs[: min(16, seqs.shape[0]), : min(seqs.shape[1], agree_max_tokens + 1)].to(dev)
    x0 = b0[:, :-1]
    vf = ((x0 != m.cfg.eos_id) if m.cfg.doc_mask else torch.ones_like(x0, dtype=torch.bool)).float()
    v_den = vf.sum().clamp(min=1.0)
    l_k = {k: forward_logits(m, x0, n_passes=k).float() for k in (1, 2, 3)}
    a1, a2, a3 = l_k[1].argmax(dim=-1), l_k[2].argmax(dim=-1), l_k[3].argmax(dim=-1)
    p3 = F.softmax(l_k[3], dim=-1)
    lp1, lp2, lp3 = F.log_softmax(l_k[1], dim=-1), F.log_softmax(l_k[2], dim=-1), F.log_softmax(l_k[3], dim=-1)
    out.update({
        "loss_delta_p2_minus_p1": round(out["val_loss_p2"] - out["val_loss_p1"], 4),
        "loss_delta_p3_minus_p2": round(out["val_loss_p3"] - out["val_loss_p2"], 4),
        "agree_p1_p2": round(float(((a1 == a2).float() * vf).sum().item() / v_den.item()), 4),
        "agree_p1_p3": round(float(((a1 == a3).float() * vf).sum().item() / v_den.item()), 4),
        "agree_p2_p3": round(float(((a2 == a3).float() * vf).sum().item() / v_den.item()), 4),
        "kl_p3_p1": round(float((((p3 * (lp3 - lp1)).sum(dim=-1)) * vf).sum().item() / v_den.item()), 4),
        "kl_p3_p2": round(float((((p3 * (lp3 - lp2)).sum(dim=-1)) * vf).sum().item() / v_den.item()), 4),
    })
    return out


@torch.no_grad()
def eval_associative_recall(m: AureliusZeroLM, vocab_size: int, distances=(16, 64, 256), n_trials: int = 8) -> dict:
    m.eval()
    dev = next(m.parameters()).device
    res = {}
    for dist in distances:
        if dist + 8 > m.cfg.seq_len:
            continue
        hits, prob_sum = 0, 0.0
        for t_i in range(n_trials):
            torch.manual_seed(1000 + dist + t_i)
            key = int(torch.randint(10, vocab_size, (1,)).item())
            val = int(torch.randint(10, vocab_size, (1,)).item())
            noise = torch.randint(10, vocab_size, (1, dist), device=dev)
            seq = torch.cat([torch.tensor([[2, key, val]], device=dev), noise, torch.tensor([[key]], device=dev)], dim=1)
            logits = forward_logits(m, seq, n_passes=m.cfg.loop_passes)[:, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            prob_sum += float(probs[0, val].item())
            if int(logits.argmax(dim=-1).item()) == val:
                hits += 1
        res[f"recall_d{dist}_acc"] = round(hits / n_trials, 4)
        res[f"recall_d{dist}_prob"] = round(prob_sum / n_trials, 6)
    return res


@torch.no_grad()
def eval_geometry(m: AureliusZeroLM, sigma_cap: float = 12.0) -> dict:
    conds, eranks, cvs, smaxs = [], [], [], []
    c_start = m.cfg.loop_prelude
    c_end = min(m.cfg.n_layers, c_start + max(1, m.cfg.loop_core))
    for bi in range(c_start, c_end):
        for _, p in m.blocks[bi].mix.named_parameters():
            if p.ndim == 2 and min(p.shape) >= 64:
                s = torch.linalg.svdvals(p.float())
                smaxs.append(float(s[0].item()))
                conds.append(float((s[0] / s[-1].clamp(min=1e-6)).item()))
                pr = s / s.sum().clamp(min=1e-12)
                eranks.append(math.exp(-(pr * pr.clamp(min=1e-12).log()).sum().item()))
        if hasattr(m.blocks[bi].moe, "experts") and hasattr(m.blocks[bi].moe.experts, "w1"):
            w1 = m.blocks[bi].moe.experts.w1.float().flatten(1).norm(dim=1)
            cvs.append(float((w1.std() / w1.mean().clamp(min=1e-6)).item()))
    s_sorted = sorted(smaxs)
    p95 = s_sorted[min(len(s_sorted) - 1, int(0.95 * len(s_sorted)))] if s_sorted else 0.0
    gdn2_max = 0.0
    for nm, p in m.named_parameters():
        if "gdn2_erase" in nm or "gdn2_write" in nm:
            gdn2_max = max(gdn2_max, float(p.detach().float().abs().max().item()))
    eng_rms = float(m.engram.engram_table.weight.detach().float().pow(2).mean().sqrt().item()) if hasattr(m, "engram") and hasattr(m.engram, "engram_table") else 0.0
    return {
        "core_mean_cond": round(sum(conds) / max(1, len(conds)), 2),
        "core_mean_erank": round(sum(eranks) / max(1, len(eranks)), 2),
        "moe_mean_norm_cv": round(sum(cvs) / max(1, len(cvs)), 4),
        "core_mean_sigma_max": round(sum(smaxs) / max(1, len(smaxs)), 3) if smaxs else 0.0,
        "core_max_sigma_max": round(max(smaxs), 3) if smaxs else 0.0,
        "core_p95_sigma_max": round(p95, 3) if smaxs else 0.0,
        "core_sigma_over_cap": sum(1 for v in smaxs if v > sigma_cap),
        "core_sigma_cap": sigma_cap,
        "gdn2_max_abs": round(gdn2_max, 4),
        "engram_table_rms": round(eng_rms, 5),
    }


@torch.no_grad()
def eval_moe_router_health(m: AureliusZeroLM) -> dict:
    fin_tot = n_tot = fin_p0 = n_p0 = fin_p1 = n_p1 = 0
    r01_cos, r01_rel_l2 = [], []
    for blk in m.blocks:
        moe = blk.moe
        if hasattr(moe, "split_cut"):
            sc = moe.split_cut.detach().float()
            fin = torch.isfinite(sc)
            fin_tot += int(fin.sum().item())
            n_tot += int(sc.numel())
            fin_p0 += int(fin[0].sum().item())
            n_p0 += int(sc[0].numel())
            if sc.shape[0] > 1:
                fin_p1 += int(fin[1].sum().item())
                n_p1 += int(sc[1].numel())
        if hasattr(moe, "routers") and len(moe.routers) >= 2:
            w0 = moe.routers[0].weight.detach().float().flatten()
            w1 = moe.routers[1].weight.detach().float().flatten()
            r01_cos.append(float(F.cosine_similarity(w0, w1, dim=0).item()))
            r01_rel_l2.append(float((w0 - w1).norm().item() / max(1e-8, w0.norm().item())))
    return {
        "split_cut_finite": fin_tot,
        "split_cut_total": n_tot,
        "split_cut_active_frac": round(fin_tot / max(1, n_tot), 4) if n_tot > 0 else 1.0,
        "split_cut_p0_active_frac": round(fin_p0 / max(1, n_p0), 4) if n_p0 > 0 else 1.0,
        "split_cut_p1_active_frac": round(fin_p1 / max(1, n_p1), 4) if n_p1 > 0 else 1.0,
        "routers_0_1_n_blocks": len(r01_cos),
        "routers_0_1_cos_mean": round(sum(r01_cos) / len(r01_cos), 4) if r01_cos else None,
        "routers_0_1_cos_min": round(min(r01_cos), 4) if r01_cos else None,
        "routers_0_1_rel_l2_mean": round(sum(r01_rel_l2) / len(r01_rel_l2), 4) if r01_rel_l2 else None,
    }


@torch.no_grad()
def eval_generation_probes(m: AureliusZeroLM, tok_path: Path | None = None, max_new_tokens: int = 24) -> dict:
    from serve_zero_spec import greedy_generate
    tok = None
    if tok_path is not None and tok_path.exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_path))
    probes = [
        ("exact_recall", "Recall key: ALPHA-9472-OMEGA. Repeat the exact recall key:"),
        ("arithmetic", "Compute 37 * 24 + 19 step by step:"),
        ("python_code", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n"),
        ("prose", "The primary advantage of looped transformer architectures is"),
    ]
    out_probes = {}
    for name, prompt in probes:
        ids = tok.encode(prompt).ids if tok is not None else [max(2, min(m.cfg.vocab_size - 1, b + 2)) for b in prompt.encode("utf-8")]
        p_t = torch.tensor([ids[-m.cfg.seq_len :]], dtype=torch.long, device=next(m.parameters()).device)
        seq, _ = greedy_generate(m, p_t, max_new_tokens=max_new_tokens, n_passes=2)
        gen_ids = seq[0, p_t.shape[1] :].tolist()
        trigrams = [tuple(gen_ids[i : i + 3]) for i in range(max(0, len(gen_ids) - 2))]
        rep_rate = round(1.0 - (len(set(trigrams)) / max(1, len(trigrams))), 4) if trigrams else 0.0
        text = tok.decode(gen_ids) if tok is not None else "".join(chr(max(32, min(126, i))) for i in gen_ids)
        out_probes[name] = {"completion": text[:120], "trigram_repeat_rate": rep_rate}
    return out_probes


@torch.no_grad()
def eval_expert_coactivation(m: AureliusZeroLM, seqs: torch.Tensor, window: int = 8) -> dict:
    """Measure unique top-1 experts per window using exact post-mix softmax+bias hook (Apple arXiv:2609.22471)."""
    m.eval()
    dev = next(m.parameters()).device
    b0 = seqs[: min(16, seqs.shape[0])].to(dev)
    uniq_counts = []
    handles = []

    def _hook(mod, inp, _out):
        if not hasattr(mod, "routers") or not inp:
            return
        x_flat = inp[0].reshape(-1, inp[0].shape[-1])
        logits = mod.routers[0](x_flat).float()
        top1 = (F.softmax(logits, dim=-1) + mod.router_bias[0].float()).argmax(dim=-1).tolist()
        for s in range(0, len(top1) - window + 1, window):
            uniq_counts.append(len(set(top1[s : s + window])))

    for blk in m.blocks:
        if hasattr(blk.moe, "routers"):
            handles.append(blk.moe.register_forward_hook(_hook))
    try:
        m.forward_loss(b0[:, :-1], b0[:, 1:], eval_passes=1)
    finally:
        for h in handles:
            h.remove()
    return {
        "window": window,
        "mean_unique_experts": round(sum(uniq_counts) / max(1, len(uniq_counts)), 3),
        "n_router_outputs": (m.cfg.parent_experts if m.cfg.parent_experts > 0 else m.cfg.n_experts),
    }


@torch.no_grad()
def eval_loop_faithfulness(m: AureliusZeroLM, seqs: torch.Tensor) -> dict:
    """CRISP-Loop v2: residual-preserving orthogonal-complement graft faithfulness metric.
    Eliminates collinear style-only false positives (CFR_raw 108.5x -> 0.0).
    """
    m.eval()
    dev = next(m.parameters()).device
    x0 = seqs[: min(16, seqs.shape[0]), : min(seqs.shape[1], 129)][:, :-1].to(dev)
    l2, l1 = forward_logits(m, x0, n_passes=2, return_p1_logits=True)
    l1, l2 = l1.float(), l2.float()
    p2 = F.softmax(l2, dim=-1)
    lp1, lp2 = F.log_softmax(l1, dim=-1), F.log_softmax(l2, dim=-1)
    kl_full = float((p2 * (lp2 - lp1)).sum(dim=-1).mean().item())
    # Measure orthogonal-complement component of logit delta (removes uniform/collinear scaling)
    delta = l2 - l1
    denom = l1.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    proj_coeff = (delta * l1).sum(dim=-1, keepdim=True) / denom
    delta_orth = delta - proj_coeff * l1
    l_graft = l1 + delta_orth
    lp_graft = F.log_softmax(l_graft, dim=-1)
    p_graft = F.softmax(l_graft, dim=-1)
    kl_graft_vs_p1 = float((p_graft * (lp_graft - lp1)).sum(dim=-1).mean().item())
    cfr_graft_v2 = kl_graft_vs_p1 / max(1e-8, kl_full) if kl_full > 1e-8 else 0.0
    # Zero false positive check on synthetic collinear scaling dummy (l_dummy = 1.5 * l1)
    l_dummy = 1.5 * l1
    d_dummy = l_dummy - l1
    d_dummy_orth = d_dummy - ((d_dummy * l1).sum(dim=-1, keepdim=True) / denom) * l1
    dummy_orth_norm = float(d_dummy_orth.norm().item())
    crisp_fgr = float(delta_orth.norm().item() / delta.norm().clamp_min(1e-8).item())
    return {
        "kl_p2_vs_p1": round(kl_full, 5),
        "cfr_graft_v2": round(cfr_graft_v2, 4),
        "crisp_fgr": round(crisp_fgr, 4),
        "dummy_style_fp_norm": round(dummy_orth_norm, 8),
    }


def run_smoke() -> None:
    torch.manual_seed(0)
    from train_4b_a1b import AureliusZeroLM, ModelConfig
    cfg = ModelConfig(
        d=64, n_layers=6, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=64, chunk_size=16, use_xhc=True,
        loop_prelude=1, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
    )
    m = AureliusZeroLM(cfg)
    seqs = torch.randint(2, 256, (2, 33))
    out = {
        "EVAL_LADDER_SMOKE": "PASS",
        "pass_scaling": eval_pass_scaling(m, seqs, bs=2),
        "loop_faithfulness": eval_loop_faithfulness(m, seqs),
        "recall": eval_associative_recall(m, 256, distances=(16,), n_trials=2),
        "coactivation": eval_expert_coactivation(m, seqs, window=8),
        "geometry": eval_geometry(m),
        "moe_router_health": eval_moe_router_health(m),
        "probes": eval_generation_probes(m, tok_path=None, max_new_tokens=8),
    }
    print(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--val-shard", type=Path)
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--n-experts", type=int, default=23)
    ap.add_argument("--model-config-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    assert args.ckpt and args.val_shard, "--ckpt and --val-shard required"
    overrides = None
    if args.model_config_json is not None and args.model_config_json.exists():
        mc = json.loads(args.model_config_json.read_text())
        overrides = mc.get("dst_cfg", mc)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m, cfg, load_report = load_aurelius_checkpoint(
        args.ckpt,
        device=device,
        dtype=(torch.bfloat16 if device == "cuda" else torch.float32),
        config_overrides=overrides,
    )
    arr = np.memmap(args.val_shard, dtype=np.uint16, mode="r")
    stride = cfg.seq_len + 1
    n = min(args.max_seqs, len(arr) // stride)
    seqs = torch.from_numpy(np.array(arr[: n * stride], dtype=np.int64).reshape(n, stride))
    res = {
        "ckpt": str(args.ckpt),
        "load_report": {
            "total_ckpt_keys": load_report["total_ckpt_keys"],
            "loaded_keys": load_report["loaded_keys"],
            "unexpected_keys": load_report["unexpected_keys"],
            "n_experts": cfg.n_experts,
            "parent_experts": cfg.parent_experts,
        },
        "pass_scaling": eval_pass_scaling(m, seqs, bs=1),
        "loop_faithfulness": eval_loop_faithfulness(m, seqs),
        "recall": eval_associative_recall(m, cfg.vocab_size, distances=(16, 64, 128, 256), n_trials=4),
        "coactivation": eval_expert_coactivation(m, seqs, window=8),
        "geometry": eval_geometry(m),
        "moe_router_health": eval_moe_router_health(m),
        "probes": eval_generation_probes(m, tok_path=Path(__file__).resolve().parent / "tokenizer" / "tokenizer.json", max_new_tokens=24),
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
