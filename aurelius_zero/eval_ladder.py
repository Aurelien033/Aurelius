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
from train_4b_a1b import AureliusZeroLM, ModelConfig, PRESETS, _remap_state_dict


@torch.no_grad()
def eval_pass_scaling(m: AureliusZeroLM, seqs: torch.Tensor, bs: int = 2) -> dict:
    m.eval()
    dev = next(m.parameters()).device
    out = {}
    p1_preds, p2_preds, valid_mask = [], [], []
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
            # Run model forward up to logits via forward_loss? Use blocks directly for next-token prob
            h = m.emb(seq)
            if m.cfg.use_xhc:
                h = h.unsqueeze(2).repeat(1, 1, 4, 1)
                h[:, :, 1:, :] = 0
            pos_ids = torch.arange(seq.shape[1], device=dev).unsqueeze(0)
            for bi in range(m.cfg.n_layers):
                h, _ = m.blocks[bi](h, pass_idx=0, pos_ids=pos_ids)
            if m.cfg.use_xhc:
                h = h[:, :, 0, :]
            logits = m.head(m.norm(h[:, -1, :])).float()
            probs = F.softmax(logits, dim=-1)
            prob_sum += float(probs[0, val].item())
            if int(logits.argmax(dim=-1).item()) == val:
                hits += 1
        res[f"recall_d{dist}_acc"] = round(hits / n_trials, 4)
        res[f"recall_d{dist}_prob"] = round(prob_sum / n_trials, 6)
    return res


@torch.no_grad()
def eval_geometry(m: AureliusZeroLM) -> dict:
    conds, eranks, cvs = [], [], []
    c_start = m.cfg.loop_prelude
    c_end = min(m.cfg.n_layers, c_start + max(1, m.cfg.loop_core))
    for bi in range(c_start, c_end):
        for _, p in m.blocks[bi].mix.named_parameters():
            if p.ndim == 2 and min(p.shape) >= 64:
                s = torch.linalg.svdvals(p.float())
                conds.append(float((s[0] / s[-1].clamp(min=1e-6)).item()))
                pr = s / s.sum().clamp(min=1e-12)
                eranks.append(math.exp(-(pr * pr.clamp(min=1e-12).log()).sum().item()))
        if hasattr(m.blocks[bi].moe, "experts") and hasattr(m.blocks[bi].moe.experts, "w1"):
            w1 = m.blocks[bi].moe.experts.w1.float().flatten(1).norm(dim=1)
            cvs.append(float((w1.std() / w1.mean().clamp(min=1e-6)).item()))
    return {
        "core_mean_cond": round(sum(conds) / max(1, len(conds)), 2),
        "core_mean_erank": round(sum(eranks) / max(1, len(eranks)), 2),
        "moe_mean_norm_cv": round(sum(cvs) / max(1, len(cvs)), 4),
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


def run_smoke() -> None:
    torch.manual_seed(0)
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
        "recall": eval_associative_recall(m, 256, distances=(16,), n_trials=2),
        "geometry": eval_geometry(m),
        "probes": eval_generation_probes(m, tok_path=None, max_new_tokens=8),
    }
    print(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--val-shard", type=Path)
    ap.add_argument("--max-seqs", type=int, default=4)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    assert args.ckpt and args.val_shard, "--ckpt and --val-shard required"
    from safetensors.torch import load_file
    cfg = PRESETS["zero-4b-a1b-loop2"]
    cfg.n_experts = 23
    cfg.top_k = 1
    cfg.shared_expert = True
    m = AureliusZeroLM(cfg)
    sd = load_file(str(args.ckpt))
    m.load_state_dict(_remap_state_dict(sd, m, allow_missing_optin=True), strict=False)
    arr = np.memmap(args.val_shard, dtype=np.uint16, mode="r")
    stride = cfg.seq_len + 1
    n = min(args.max_seqs, len(arr) // stride)
    seqs = torch.from_numpy(np.array(arr[: n * stride], dtype=np.int64).reshape(n, stride))
    res = {
        "ckpt": str(args.ckpt),
        "pass_scaling": eval_pass_scaling(m, seqs, bs=1),
        "recall": eval_associative_recall(m, cfg.vocab_size, distances=(16, 64, 256), n_trials=4),
        "geometry": eval_geometry(m),
        "probes": eval_generation_probes(m, tok_path=Path(__file__).resolve().parent / "tokenizer" / "tokenizer.json", max_new_tokens=24),
    }
    if args.out_json:
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
