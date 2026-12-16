#!/usr/bin/env python3
"""Stochastic Weight Averaging (SWA) for safetensors checkpoints in FP32."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def average_checkpoints(ckpts: list[Path], out_path: Path, weights: list[float] | None = None) -> dict:
    assert len(ckpts) >= 2, "Need at least 2 checkpoints for SWA"
    if weights is None:
        weights = [1.0 / len(ckpts)] * len(ckpts)
    else:
        assert len(weights) == len(ckpts), "weights length must match ckpts"
        s = sum(weights)
        assert s > 0.0, "weights sum must be positive"
        weights = [w / s for w in weights]

    base_sd = load_file(str(ckpts[0]))
    keys = sorted(base_sd.keys())
    acc = {}
    dtypes = {}
    for k in keys:
        t = base_sd[k]
        dtypes[k] = t.dtype
        if t.is_floating_point():
            acc[k] = t.float() * weights[0]
        else:
            acc[k] = t.clone()

    for p, w in zip(ckpts[1:], weights[1:]):
        sd = load_file(str(p))
        assert sorted(sd.keys()) == keys, f"Key mismatch in {p}"
        for k in keys:
            t = sd[k]
            assert t.shape == acc[k].shape, f"Shape mismatch for {k} in {p}"
            if t.is_floating_point():
                acc[k].add_(t.float(), alpha=w)

    out_sd = {}
    for k in keys:
        t = acc[k]
        if t.is_floating_point():
            assert torch.isfinite(t).all(), f"Non-finite values in {k}"
            out_sd[k] = t.to(dtypes[k])
        else:
            out_sd[k] = t

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".safetensors.tmp")
    save_file(out_sd, str(tmp))
    tmp.replace(out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {"out": str(out_path), "n_ckpts": len(ckpts), "n_tensors": len(keys), "sha256": sha}


def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        p1, p2, po = d / "c1.safetensors", d / "c2.safetensors", d / "swa.safetensors"
        save_file({"w": torch.full((4, 4), 2.0, dtype=torch.bfloat16), "step": torch.tensor([10])}, str(p1))
        save_file({"w": torch.full((4, 4), 4.0, dtype=torch.bfloat16), "step": torch.tensor([20])}, str(p2))
        info = average_checkpoints([p1, p2], po)
        sd = load_file(str(po))
        assert torch.allclose(sd["w"].float(), torch.full((4, 4), 3.0)), f"Bad avg: {sd['w']}"
        assert sd["w"].dtype == torch.bfloat16
        print(json.dumps({"SWA_SELF_TEST": "PASS", **info}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpts", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--weights", nargs="+", type=float)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    assert args.ckpts and args.out, "--ckpts and --out required"
    print(json.dumps(average_checkpoints(args.ckpts, args.out, args.weights), indent=2))


if __name__ == "__main__":
    main()
