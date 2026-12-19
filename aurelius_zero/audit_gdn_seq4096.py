"""Audit ChunkGDN seq_len=2048/4096/8192 numerical stability on real shards and normalized inputs."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_4b_a1b as tz


def _find_val_bin() -> Path:
    for p in (
        Path("/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v4_hq_stable/val_0000.bin"),
        Path("/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_stable/val_0000.bin"),
        Path("/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v2/val_0000.bin"),
    ):
        if p.is_file():
            return p
    raise FileNotFoundError("No val_0000.bin found on T7 Shield")


def _load_real_tokens(val_path: Path, seq_len: int) -> torch.Tensor:
    arr = np.memmap(val_path, dtype=np.uint16, mode="r")
    assert len(arr) >= seq_len + 1, f"{val_path} too short: {len(arr)}"
    return torch.from_numpy(np.array(arr[: seq_len + 1], dtype=np.int64)).unsqueeze(0)


def _run_cpu_model_test(val_path: Path, seq_lens: tuple[int, ...]) -> list[dict]:
    results = []
    torch.manual_seed(42)
    cfg = tz.ModelConfig(
        d=128, n_layers=2, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=64,
        vocab_size=32768, seq_len=max(seq_lens), chunk_size=32,
        gdn_conv=True, gdn2_decoupled=True, gdn_horizon_max=0.999, doc_mask=True,
    )
    m = tz.AureliusZeroLM(cfg)
    m.train()
    for T in seq_lens:
        toks = _load_real_tokens(val_path, T)
        x, y = toks[:, :-1], toks[:, 1:]
        m.zero_grad(set_to_none=True)
        loss = m.forward_loss(x, y)
        loss_val = float(loss.item())
        loss_finite = bool(torch.isfinite(loss).item())
        max_gn = 0.0
        grads_finite = True
        if loss_finite:
            loss.backward()
            for p in m.parameters():
                if p.grad is not None:
                    if not bool(torch.isfinite(p.grad).all().item()):
                        grads_finite = False
                    gn = float(p.grad.float().norm().item())
                    if gn > max_gn:
                        max_gn = gn
        results.append({
            "test": "cpu_2layer_real_shard",
            "seq_len": T,
            "loss": round(loss_val, 6) if loss_finite else "nan/inf",
            "loss_finite": loss_finite,
            "grads_finite": grads_finite,
            "max_param_grad_norm": round(max_gn, 6) if grads_finite else "nan/inf",
        })
    return results


def _run_cuda_single_gdn_test(val_path: Path, seq_lens: tuple[int, ...]) -> dict:
    assert torch.cuda.is_available(), "CUDA not available"
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    cfg = tz.ModelConfig(
        d=2048, n_layers=1, n_heads=16, n_kv=4, n_experts=4, top_k=1, h_exp=1024,
        vocab_size=32768, seq_len=max(seq_lens), chunk_size=32,
        gdn_conv=True, gdn2_decoupled=True, gdn_horizon_max=0.999, doc_mask=True,
    )
    gdn = tz.ChunkGDN(cfg).cuda().bfloat16()
    norm = tz.RMSNorm(2048).cuda().bfloat16()
    gdn.train()

    cases = []
    for T in seq_lens:
        toks = _load_real_tokens(val_path, T)[:, :-1].cuda()
        _, _, cu_seqlens, doc_ids = tz._build_doc_metadata(toks, skip_attn_mask=True)
        for mode in ("raw_randn", "rmsnorm_randn_nodoc", "rmsnorm_randn_real_cu_seqlens"):
            gdn.zero_grad(set_to_none=True)
            norm.zero_grad(set_to_none=True)
            torch.manual_seed(123 + T)
            base_x = torch.randn(1, T, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            if mode == "raw_randn":
                x_in = base_x
                cu_arg, doc_arg = None, None
            elif mode == "rmsnorm_randn_nodoc":
                x_in = norm(base_x)
                cu_arg, doc_arg = None, None
            else:
                x_in = norm(base_x)
                cu_arg, doc_arg = cu_seqlens, doc_ids
            out, aux = gdn(x_in, cu_seqlens=cu_arg, doc_ids=doc_arg)
            out_finite = bool(torch.isfinite(out).all().item())
            out_max = float(out.float().abs().max().item()) if out_finite else float("nan")
            loss = out.float().pow(2).mean() + aux.float()
            loss_finite = bool(torch.isfinite(loss).item())
            grads_finite = False
            x_gn = float("nan")
            max_p_gn = 0.0
            if loss_finite:
                loss.backward()
                x_gn_ok = base_x.grad is not None and bool(torch.isfinite(base_x.grad).all().item())
                grads_finite = x_gn_ok
                if x_gn_ok:
                    x_gn = float(base_x.grad.float().norm().item())
                for p in gdn.parameters():
                    if p.grad is not None:
                        if not bool(torch.isfinite(p.grad).all().item()):
                            grads_finite = False
                        gn = float(p.grad.float().norm().item())
                        if gn > max_p_gn:
                            max_p_gn = gn
            cases.append({
                "mode": mode,
                "seq_len": T,
                "out_finite": out_finite,
                "out_abs_max": round(out_max, 6) if out_finite else "nan/inf",
                "loss_finite": loss_finite,
                "grads_finite": grads_finite,
                "x_grad_norm": round(x_gn, 6) if (loss_finite and not np.isnan(x_gn)) else "nan/inf",
                "max_param_grad_norm": round(max_p_gn, 6) if grads_finite else "nan/inf",
            })
            del base_x, x_in, out, aux, loss
            torch.cuda.empty_cache()

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
    return {
        "fla_chunk_gdn_active": tz._fla_chunk_gdn is not None,
        "peak_gib": peak_gib,
        "cases": cases,
    }


def main() -> None:
    mode = os.environ.get("GDN_AUDIT_MODE", "both")
    val_path = _find_val_bin()
    report: dict = {"val_bin": str(val_path), "mode": mode}
    if mode in ("both", "cpu"):
        report["cpu_results"] = _run_cpu_model_test(val_path, (2048, 4096))
    if mode in ("both", "cuda"):
        report["cuda_results"] = _run_cuda_single_gdn_test(val_path, (2048, 4096, 8192))
    out_path = Path("/home/aurelien033/Aurelius/docs/reports/gdn_seq4096_stability_audit_20261218.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
