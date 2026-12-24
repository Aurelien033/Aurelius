#!/usr/bin/env python3
"""Turnkey Wave-B patcher for Aurelius-Zero Stage-2 Leg 2 (zero touch while Leg 1 is live).

Applies the 3 cloud-proven winners (keeping Full K=2 BPTT and LFM-3 Head Gate untouched):
  1. PE-Mixed-5-S8 (zero-state exact Schatten-8 Polar Express in polar_express_5)
  2. Capacity-Weighted Relative-Error Arcee SMEBU + finite split_cut guard
  3. Multi-Scale ChunkGDN decay init (0.70 .. 0.999)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import py_compile
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_TARGET = Path("/home/aurelien033/aurelius_zero/train_4b_a1b.py")

OLD_PE = """def polar_express_5(G, steps=5):
    coeffs = [
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
    ]
    is_2d = G.ndim == 2
    X = (G.unsqueeze(0) if is_2d else G).bfloat16()
    tr = X.shape[-2] > X.shape[-1]
    if tr:
        X = X.transpose(-1, -2)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if steps > len(coeffs):
        coeffs = coeffs + [coeffs[-1]] * (steps - len(coeffs))
    for a, b, c in coeffs[:steps]:
        A = torch.bmm(X, X.transpose(-1, -2))
        X = a * X + torch.bmm(b * A + c * torch.bmm(A, A), X)
    if tr:
        X = X.transpose(-1, -2)
    return X.squeeze(0) if is_2d else X"""

NEW_PE = """def polar_express_5(G, steps=5):
    # Wave-B winner: Zero-state exact Schatten-8 Polar Express (PE-Mixed-5-S8)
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
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if steps > len(coeffs):
        coeffs = coeffs + [coeffs[-1]] * (steps - len(coeffs))
    for i, (a, b, c) in enumerate(coeffs[:steps]):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = torch.bmm(A, A)
        if i == 0:
            s8 = (B * B).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-30).pow(0.125)
            alpha = (1.0 / (1.01 * s8)).clamp(max=1e6)
            X = ((a * alpha) * X + torch.bmm((b * (alpha ** 3)) * A + (c * (alpha ** 5)) * B, X)).bfloat16()
        else:
            X = a * X + torch.bmm(b * A + c * B, X)
    if tr:
        X = X.transpose(-1, -2)
    return (X.squeeze(0) if is_2d else X).bfloat16()"""

OLD_RB = """            for p_idx in range(self.n_passes):
                tot = self._pending_counts[p_idx].sum()
                has_tot = tot > 0
                load = self._pending_counts[p_idx] / tot.clamp(min=1.0)
                upd = self.router_bias[p_idx] + lr * torch.sign((1.0 / self.n_parent) - load)
                upd = upd - upd.mean()
                self.router_bias[p_idx].copy_(torch.where(has_tot, upd, self.router_bias[p_idx]))
                self._pending_counts[p_idx].zero_()"""

NEW_RB = """            # Wave-B winner: Capacity-Weighted Relative-Error Arcee SMEBU + finite split_cut guard
            if hasattr(self, "split_cut"):
                sc = self.split_cut.data
                if not torch.isfinite(sc).all():
                    sc.copy_(torch.where(torch.isfinite(sc), sc, torch.zeros_like(sc)))
            if not hasattr(self, "_smebu_vel"):
                self._smebu_vel = torch.zeros_like(self.router_bias, dtype=torch.float32)
            for p_idx in range(self.n_passes):
                tot = self._pending_counts[p_idx].sum()
                has_tot = tot > 0
                load = self._pending_counts[p_idx] / tot.clamp(min=1.0)
                cap = torch.ones(self.n_parent, dtype=torch.float32, device=load.device)
                if hasattr(self, "split_parent"):
                    sp_row = self.split_parent[p_idx]
                    for p_id in sp_row.tolist():
                        if 0 <= int(p_id) < self.n_parent:
                            cap[int(p_id)] += 1.0
                tgt_p = cap / cap.sum().clamp(min=1.0)
                rel_err = (tgt_p - load) / tgt_p.clamp(min=1e-6)
                nv = 0.9 * self._smebu_vel[p_idx].to(load.device) + 0.1 * torch.tanh(rel_err * 2.0)
                self._smebu_vel[p_idx].copy_(torch.where(has_tot, nv, self._smebu_vel[p_idx].to(load.device)))
                upd = (self.router_bias[p_idx] + lr * nv).clamp(-1.0, 1.0)
                upd = upd - upd.mean()
                self.router_bias[p_idx].copy_(torch.where(has_tot, upd, self.router_bias[p_idx]))
                self._pending_counts[p_idx].zero_()"""

OLD_GDN = """                alphas = torch.exp(torch.linspace(math.log(0.50), math.log(0.995), cfg.n_heads))"""
NEW_GDN = """                alphas = torch.exp(torch.linspace(math.log(0.70), math.log(0.999), cfg.n_heads))"""


def _live_train_running() -> bool:
    import os
    r = subprocess.run(["pgrep", "-af", "train_4b_a1b\\.py"], capture_output=True, text=True)
    if r.returncode != 0:
        return False
    me = str(os.getpid())
    for ln in r.stdout.splitlines():
        parts = ln.strip().split(None, 1)
        if not parts or parts[0] == me:
            continue
        cmd = parts[1] if len(parts) > 1 else ""
        if "apply_leg2_wave_b_patch.py" in cmd or "run_post_leg1_transition.sh" in cmd:
            continue
        return True
    return False


def apply_patch(target: Path) -> dict:
    src = target.read_text()
    for label, old in (("polar_express_5", OLD_PE), ("update_router_bias", OLD_RB), ("gdn_multiscale", OLD_GDN)):
        if old not in src:
            raise RuntimeError(f"Anchor not found in {target}: {label}")
    out = src.replace(OLD_PE, NEW_PE, 1).replace(OLD_RB, NEW_RB, 1).replace(OLD_GDN, NEW_GDN, 1)
    target.write_text(out)
    py_compile.compile(str(target), doraise=True)
    return {"patched": str(target), "applied": ["polar_express_5_s8", "cap_smebu_v2", "multiscale_gdn_070_999"]}


def run_self_test() -> dict:
    import torch

    with tempfile.TemporaryDirectory() as td:
        tmp_py = Path(td) / "train_4b_a1b_patched.py"
        shutil.copy2(DEFAULT_TARGET, tmp_py)
        info = apply_patch(tmp_py)
        spec = importlib.util.spec_from_file_location("train_4b_a1b_patched", str(tmp_py))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        # Verify PE-Mixed-5-S8 output finiteness & conditioning
        g = torch.randn(32, 32)
        pe = mod.polar_express_5(g, steps=5)
        assert torch.isfinite(pe).all()

        # Verify 2-step tiny AureliusZeroLM + HybridMuonAdamW + SMEBU router_bias update
        torch.manual_seed(0)
        cfg = mod.ModelConfig(
            d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=6, parent_experts=4,
            top_k=1, topk1_ste=True, h_exp=32, vocab_size=128, seq_len=32, chunk_size=16,
            use_xhc=True, loop_prelude=1, loop_core=2, loop_passes=2,
            shared_expert=True, doc_mask=True, gdn_long_memory_init=True,
        )
        m = mod.AureliusZeroLM(cfg).train()
        opt = mod.HybridMuonAdamW(m, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True)
        idx = torch.randint(2, 128, (2, 16))
        tgt = torch.randint(2, 128, (2, 16))
        for _ in range(2):
            opt.zero_grad()
            loss = m.forward_loss(idx, tgt, eval_passes=2)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step(lr_scale=1.0)
            m.update_router_biases(lr=2e-4)
        rb_var = float(m.blocks[0].moe.router_bias.var().item())
        assert rb_var > 0.0, f"Expected non-zero router_bias variance, got {rb_var}"
        res = {"WAVE_B_PATCH_SELF_TEST": "PASS", **info, "loss": round(float(loss.item()), 4), "rb_var": round(rb_var, 10)}
        print(json.dumps(res))
        return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.target.resolve() == DEFAULT_TARGET.resolve() and _live_train_running():
        print("REFUSED: live train_4b_a1b.py process is running!", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(apply_patch(args.target), indent=2))


if __name__ == "__main__":
    main()
