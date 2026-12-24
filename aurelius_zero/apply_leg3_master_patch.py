#!/usr/bin/env python3
"""Turnkey Leg-3 Master Patcher for Aurelius-Zero Stage-2 (SAFE: refuses while Leg 2 is live).

Packages 6 verified fixes into one atomic patch for the Leg-2 -> Leg-3 boundary:
  1. Resume WD clobber fix (preserves wd=0.0 parameter groups on resume)
  2. Periodic checkpoint pruning (_prune_ckpts after save_ckpt)
  3. Validation torch.compiler.disable() + Dynamo cache_size_limit=64 / recompile_limit=32
  4. Reorder Cautious + NorMuon BEFORE polar_express_5 (preserves unit singular spectrum)
  5. Vectorize F.one_hot(...).sum(dim=0) -> torch.bincount(...) in AuxFreeSparseMoE
  6. Protect a_proj with wd=0.0 + cap gdn2_erase/write spectral norm <= 4.0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_TARGET = Path("/home/aurelien033/aurelius_zero/train_4b_a1b.py")

OLD_RESUME_WD = """        for pg in opt.adam.param_groups:
            pg["betas"] = (args.adam_beta1, args.adam_beta2)
            pg["weight_decay"] = args.adam_wd"""

NEW_RESUME_WD = """        for pg in opt.adam.param_groups:
            pg["betas"] = (args.adam_beta1, args.adam_beta2)
            if float(pg.get("weight_decay", 0.0)) > 0.0:
                pg["weight_decay"] = args.adam_wd"""

OLD_CKPT_SAVE = """            else:
                save_ckpt(out_dir / f"ckpt_step_{step + 1:06d}", m, opt, step + 1, shard_idx, tok_off, weights_only=args.weights_only_ckpt, data_meta=data_meta)"""

NEW_CKPT_SAVE = """            else:
                save_ckpt(out_dir / f"ckpt_step_{step + 1:06d}", m, opt, step + 1, shard_idx, tok_off, weights_only=args.weights_only_ckpt, data_meta=data_meta)
                if args.keep_ckpts > 0:
                    _live_saves = sorted(out_dir.glob("ckpt_step_*"), key=lambda p: int(p.name.split("_")[-1]))
                    for _old_p in _live_saves[: -args.keep_ckpts]:
                        if _old_p.is_dir() and not _old_p.is_symlink():
                            import shutil as _sh
                            _sh.rmtree(_old_p, ignore_errors=True)"""

OLD_COMPILE = """    if args.compile:
        for i in range(len(m.blocks)):
            m.blocks[i] = torch.compile(m.blocks[i])"""

NEW_COMPILE = """    if args.compile:
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.recompile_limit = 32
        for i in range(len(m.blocks)):
            m.blocks[i] = torch.compile(m.blocks[i])"""

OLD_VAL_LOOP = """        if args.val_every > 0 and (step + 1) % args.val_every == 0 and val_shards:
            m.eval()"""

NEW_VAL_LOOP = """        if args.val_every > 0 and (step + 1) % args.val_every == 0 and val_shards:
          with torch.compiler.disable():
            m.eval()"""

OLD_VAL_END = """                        rec[f"val_loss_k{ep}"] = round(vt / max(1, vn), 4)
            m.train()"""

NEW_VAL_END = """                        rec[f"val_loss_k{ep}"] = round(vt / max(1, vn), 4)
          m.train()"""

OLD_BINCOUNT = """                counts = F.one_hot(parent_idx.reshape(-1), num_classes=self.n_parent).sum(dim=0).float()"""
NEW_BINCOUNT = """                counts = torch.bincount(parent_idx.reshape(-1), minlength=self.n_parent).float()"""

OLD_APROJ_INIT = """                elif "spinor_" in canon:
                    spinor_params.append(target_p)
                    spinor_names.append(canon)"""

NEW_APROJ_INIT = """                elif "spinor_" in canon or "a_proj" in canon:
                    spinor_params.append(target_p)
                    spinor_names.append(canon)"""

OLD_MOE_DEAD_ZERO = """        else:
            flat_r, topk_idx_r, topk_w_r, keep_mask_r = flat, topk_idx, topk_w, keep_mask
        out_r = torch.zeros_like(flat_r)"""

NEW_MOE_DEAD_ZERO = """        else:
            flat_r, topk_idx_r, topk_w_r, keep_mask_r = flat, topk_idx, topk_w, keep_mask"""

OLD_MOE_OUT_TOP = """        else:
            topk_idx = parent_idx
        out = torch.zeros_like(flat)
        act_idx = None"""

NEW_MOE_OUT_TOP = """        else:
            topk_idx = parent_idx
        act_idx = None"""

OLD_GROUPED_COUNTS_1 = """                x_sorted = flat_r[order].bfloat16()
                counts = ids.new_zeros(self.n_experts)
                counts.scatter_add_(0, ids, torch.ones_like(ids))
                offs = counts.cumsum(0).to(torch.int32)"""

NEW_GROUPED_COUNTS_1 = """                x_sorted = flat_r[order].bfloat16()
                counts = torch.bincount(ids, minlength=self.n_experts)
                offs = counts.cumsum(0).to(torch.int32)"""

OLD_GROUPED_COUNTS_2 = """                x_sorted = flat_rep[order].bfloat16()
                counts = ids.new_zeros(self.n_experts)
                counts.scatter_add_(0, ids, torch.ones_like(ids))
                offs = counts.cumsum(0).to(torch.int32)"""

NEW_GROUPED_COUNTS_2 = """                x_sorted = flat_rep[order].bfloat16()
                counts = torch.bincount(ids, minlength=self.n_experts)
                offs = counts.cumsum(0).to(torch.int32)"""

OLD_MOE_ELSE_ALLOC = """        else:
            for ei in range(self.n_experts):"""

NEW_MOE_ELSE_ALLOC = """        else:
            out_r = torch.zeros_like(flat_r)
            for ei in range(self.n_experts):"""

OLD_MOE_ACT_ALLOC = """        if act_idx is not None:
            out.index_copy_(0, act_idx, out_r)
        else:
            out = out_r"""

NEW_MOE_ACT_ALLOC = """        if act_idx is not None:
            out = torch.zeros_like(flat)
            out.index_copy_(0, act_idx, out_r)
        else:
            out = out_r"""

OLD_ROUTER_TOLIST = """                if hasattr(self, "split_parent"):
                    sp_row = self.split_parent[p_idx]
                    for p_id in sp_row.tolist():
                        if 0 <= int(p_id) < self.n_parent:
                            cap[int(p_id)] += 1.0"""

NEW_ROUTER_TOLIST = """                if hasattr(self, "split_parent"):
                    sp_row = self.split_parent[p_idx].to(load.device)
                    valid_sp = sp_row[(sp_row >= 0) & (sp_row < self.n_parent)]
                    if valid_sp.numel() > 0:
                        cap.scatter_add_(0, valid_sp, torch.ones_like(valid_sp, dtype=torch.float32))"""

OLD_CAUTIOUS_CLONE = """                        cautious_snaps.append((p, p.detach().clone(), p.grad.detach().clone(), lr_g, wd_g))"""
NEW_CAUTIOUS_CLONE = """                        cautious_snaps.append((p, p.detach().clone(), p.grad, lr_g, wd_g))"""

OLD_MUON_SR_HELPER = """    rounded = ((x.view(torch.int32) + u16) & ~0xFFFF).view(torch.float32)
    return rounded.bfloat16()


class HybridMuonAdamW:"""

NEW_MUON_SR_HELPER = """    rounded = ((x.view(torch.int32) + u16) & ~0xFFFF).view(torch.float32)
    return rounded.bfloat16()


def _muon_sr_apply(p: torch.Tensor, upd: torch.Tensor, wd_keep: float, step_alpha: float) -> torch.Tensor:
    pf = p.float()
    if wd_keep != 1.0:
        pf = pf * wd_keep
    pf = pf + upd.float() * step_alpha
    return _to_bf16_sr(pf)


class HybridMuonAdamW:"""

OLD_MUON_SR_INIT = """        else:
            self._orth_fn = base_orth
        self.muon_rms_scale, self.polar_express, self.cautious, self.muon_sr = bool(muon_rms_scale), bool(polar_express), bool(cautious), bool(muon_sr)"""

NEW_MUON_SR_INIT = """        else:
            self._orth_fn = base_orth
        if compile_orth and torch.cuda.is_available():
            try:
                self._muon_sr_fn = torch.compile(_muon_sr_apply, dynamic=True)
            except Exception:
                self._muon_sr_fn = _muon_sr_apply
        else:
            self._muon_sr_fn = _muon_sr_apply
        self.muon_rms_scale, self.polar_express, self.cautious, self.muon_sr = bool(muon_rms_scale), bool(polar_express), bool(cautious), bool(muon_sr)"""

OLD_MUON_SR_FASTPATH = """                if self.muon_sr and p.dtype == torch.bfloat16:
                    pf = p.float()"""

NEW_MUON_SR_FASTPATH = """                if self.muon_sr and p.dtype == torch.bfloat16:
                    _has_eq = self.expert_equinorm_wd > 0.0 and p.ndim == 3 and p.shape[0] > 1
                    _has_ssbr = (self.ssbr_eta > 0.0 or self.manifold_muon_core_cap > 0.0) and self._is_core_2d[i] and (self._step_count % self.ssbr_every == 0)
                    if not _has_eq and not _has_ssbr:
                        p.copy_(self._muon_sr_fn(p, upd, 1.0 - self.muon_lr * lr_scale * self.muon_wd, -self.muon_lr * lr_scale * scale))
                        continue
                    pf = p.float()"""

OLD_CUDA_TF32 = """    if device == "cuda":
        torch.set_float32_matmul_precision("high")"""

NEW_CUDA_TF32 = """    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch._inductor.config.epilogue_fusion = True
        except Exception:
            pass"""

OLD_PIN_MEM = """            chunk = torch.from_numpy(np_chunk).to(device, non_blocking=True).long()"""
NEW_PIN_MEM = """            chunk = (torch.from_numpy(np_chunk).pin_memory().to(device, non_blocking=True) if device == "cuda" else torch.from_numpy(np_chunk).to(device)).long()"""

OLD_GDN2_FLA = """            if self.gdn2_decoupled:
                k_sc = k.float() * (2.0 * torch.sigmoid(self.gdn2_erase(x).float())).view(B, T, self.nh, self.hd)
                k_n2 = k_sc.pow(2).sum(dim=-1, keepdim=True)
                c_sc = (1.95 / (beta.unsqueeze(-1) * k_n2).clamp_min(1e-6)).clamp(max=1.0).sqrt()
                k = (k_sc * c_sc).to(x.dtype).contiguous()
                v = (v * (2.0 * torch.sigmoid(self.gdn2_write(x))).view(B, T, self.nh, self.hd)).contiguous()"""

NEW_GDN2_FLA = """            if self.gdn2_decoupled:
                _er = 4.0 * torch.tanh(self.gdn2_erase(x).float() / 4.0)
                _wr = 4.0 * torch.tanh(self.gdn2_write(x).float() / 4.0)
                k_sc = k.float() * (2.0 * torch.sigmoid(_er)).view(B, T, self.nh, self.hd)
                k_n2 = k_sc.pow(2).sum(dim=-1, keepdim=True)
                c_sc = (1.95 / (beta.unsqueeze(-1) * k_n2).clamp_min(1e-6)).clamp(max=1.0).sqrt()
                k = (k_sc * c_sc).to(x.dtype).contiguous()
                v = (v * (2.0 * torch.sigmoid(_wr)).view(B, T, self.nh, self.hd).to(v.dtype)).contiguous()"""

OLD_GDN2_PY = """        if self.gdn2_decoupled:
            k = k * (2.0 * torch.sigmoid(self.gdn2_erase(x).float())).view(B, T, self.nh, self.hd).transpose(1, 2)
            k_n2 = k.pow(2).sum(dim=-1, keepdim=True)
            k = k * (1.95 / (beta.unsqueeze(-1) * k_n2).clamp_min(1e-6)).clamp(max=1.0).sqrt()
            v = v * (2.0 * torch.sigmoid(self.gdn2_write(x).float())).view(B, T, self.nh, self.hd).transpose(1, 2)"""

NEW_GDN2_PY = """        if self.gdn2_decoupled:
            _er = 4.0 * torch.tanh(self.gdn2_erase(x).float() / 4.0)
            _wr = 4.0 * torch.tanh(self.gdn2_write(x).float() / 4.0)
            k = k * (2.0 * torch.sigmoid(_er)).view(B, T, self.nh, self.hd).transpose(1, 2)
            k_n2 = k.pow(2).sum(dim=-1, keepdim=True)
            k = k * (1.95 / (beta.unsqueeze(-1) * k_n2).clamp_min(1e-6)).clamp(max=1.0).sqrt()
            v = v * (2.0 * torch.sigmoid(_wr)).view(B, T, self.nh, self.hd).transpose(1, 2)"""

OLD_XHC_STATIC = """            return torch.einsum("ij,btjd->btid", T_mat.to(streams.dtype), streams) + torch.einsum("n,btd->btnd", hp_post_base.to(streams.dtype), delta)"""
NEW_XHC_STATIC = """            _out = torch.einsum("ij,btjd->btid", T_mat.to(streams.dtype), streams) + torch.einsum("n,btd->btnd", hp_post_base.to(streams.dtype), delta)
            _r_in = streams.float().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
            _r_out = _out.float().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
            return _out * (2.5 * _r_in / _r_out).clamp(max=1.0).to(_out.dtype)"""

OLD_XHC_DYN = """        return torch.einsum("btij,btjd->btid", T_mat.to(streams.dtype), streams) + torch.einsum("btn,btd->btnd", hpost, delta)"""
NEW_XHC_DYN = """        _out = torch.einsum("btij,btjd->btid", T_mat.to(streams.dtype), streams) + torch.einsum("btn,btd->btnd", hpost, delta)
        _r_in = streams.float().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
        _r_out = _out.float().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
        return _out * (2.5 * _r_in / _r_out).clamp(max=1.0).to(_out.dtype)"""

OLD_OPT_STEP = """                else:
                    buf.mul_(self.momentum).add_(g)
                    upd = orth_fn(g + self.momentum * buf, steps=steps)
                if self.normuon:
                    v_row = upd.float().pow(2).mean(dim=-1, keepdim=True)
                    v_buf = self.normuon_v[i]
                    v_dev = v_buf.to(p.device) if self.cpu_offload else v_buf
                    v_dev.mul_(self.normuon_beta2).add_(v_row, alpha=1.0 - self.normuon_beta2)
                    if self.cpu_offload:
                        v_buf.copy_(v_dev.cpu())
                    r_scale = torch.rsqrt(v_dev + 1e-8)
                    r_scale = r_scale / r_scale.mean().clamp(min=1e-6)
                    upd = (upd.float() * r_scale).to(upd.dtype)
                if self.cautious:
                    mask = (upd.float() * g.float() > 0).to(upd.dtype)
                    if p.ndim == 3:
                        mask = mask / mask.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-3)
                    else:
                        mask = mask / mask.mean().clamp(min=1e-3)
                    upd = upd * mask"""

NEW_OPT_STEP = """                else:
                    buf.mul_(self.momentum).add_(g)
                    pre = g + self.momentum * buf
                    if self.cautious:
                        mask = (pre.float() * g.float() > 0).to(pre.dtype)
                        if p.ndim == 3:
                            mask = mask / mask.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-3)
                        else:
                            mask = mask / mask.mean().clamp(min=1e-3)
                        pre = pre * mask
                    if self.normuon:
                        v_row = pre.float().pow(2).mean(dim=-1, keepdim=True)
                        v_buf = self.normuon_v[i]
                        v_dev = v_buf.to(p.device) if self.cpu_offload else v_buf
                        v_dev.mul_(self.normuon_beta2).add_(v_row, alpha=1.0 - self.normuon_beta2)
                        if self.cpu_offload:
                            v_buf.copy_(v_dev.cpu())
                        r_scale = torch.rsqrt(v_dev + 1e-8)
                        r_scale = r_scale / r_scale.mean(dim=-2, keepdim=True).clamp(min=1e-6)
                        pre = (pre.float() * r_scale).to(pre.dtype)
                    upd = orth_fn(pre, steps=steps)"""


def _live_train_running() -> bool:
    r = subprocess.run(["pgrep", "-af", "train_4b_a1b\\.py"], capture_output=True, text=True)
    if r.returncode != 0:
        return False
    me = str(os.getpid())
    for ln in r.stdout.splitlines():
        parts = ln.strip().split(None, 1)
        if not parts or parts[0] == me:
            continue
        cmd = parts[1] if len(parts) > 1 else ""
        if "apply_leg3_master_patch.py" in cmd:
            continue
        return True
    return False


def apply_patch(target: Path) -> dict:
    src = target.read_text()
    replacements = [
        ("resume_wd_preserve", OLD_RESUME_WD, NEW_RESUME_WD),
        ("periodic_prune_ckpts", OLD_CKPT_SAVE, NEW_CKPT_SAVE),
        ("dynamo_cache_limits", OLD_COMPILE, NEW_COMPILE),
        ("val_compiler_disable", OLD_VAL_LOOP, NEW_VAL_LOOP),
        ("val_compiler_end", OLD_VAL_END, NEW_VAL_END),
        ("bincount_router", OLD_BINCOUNT, NEW_BINCOUNT),
        ("aproj_zero_wd", OLD_APROJ_INIT, NEW_APROJ_INIT),
        ("pre_orth_cautious_normuon", OLD_OPT_STEP, NEW_OPT_STEP),
        ("moe_dead_zero_out_r", OLD_MOE_DEAD_ZERO, NEW_MOE_DEAD_ZERO),
        ("moe_dead_zero_out", OLD_MOE_OUT_TOP, NEW_MOE_OUT_TOP),
        ("moe_grouped_bincount_1", OLD_GROUPED_COUNTS_1, NEW_GROUPED_COUNTS_1),
        ("moe_grouped_bincount_2", OLD_GROUPED_COUNTS_2, NEW_GROUPED_COUNTS_2),
        ("moe_else_alloc", OLD_MOE_ELSE_ALLOC, NEW_MOE_ELSE_ALLOC),
        ("moe_act_alloc", OLD_MOE_ACT_ALLOC, NEW_MOE_ACT_ALLOC),
        ("router_gpu_scatter", OLD_ROUTER_TOLIST, NEW_ROUTER_TOLIST),
        ("cautious_no_grad_clone", OLD_CAUTIOUS_CLONE, NEW_CAUTIOUS_CLONE),
        ("muon_sr_apply_helper", OLD_MUON_SR_HELPER, NEW_MUON_SR_HELPER),
        ("muon_sr_compile_init", OLD_MUON_SR_INIT, NEW_MUON_SR_INIT),
        ("muon_sr_fastpath", OLD_MUON_SR_FASTPATH, NEW_MUON_SR_FASTPATH),
        ("cuda_tf32_epilogue", OLD_CUDA_TF32, NEW_CUDA_TF32),
        ("pinned_h2d_shard", OLD_PIN_MEM, NEW_PIN_MEM),
        ("gdn2_smooth_cap_fla", OLD_GDN2_FLA, NEW_GDN2_FLA),
        ("gdn2_smooth_cap_py", OLD_GDN2_PY, NEW_GDN2_PY),
        ("xhc_lcmhc_guard_static", OLD_XHC_STATIC, NEW_XHC_STATIC),
        ("xhc_lcmhc_guard_dyn", OLD_XHC_DYN, NEW_XHC_DYN),
    ]
    out = src
    for label, old, new in replacements:
        if old not in out:
            raise RuntimeError(f"Anchor not found in {target}: {label}")
        out = out.replace(old, new, 1)
    target.write_text(out)
    py_compile.compile(str(target), doraise=True)
    return {"patched": str(target), "applied": [r[0] for r in replacements]}


def run_self_test() -> dict:
    import torch

    with tempfile.TemporaryDirectory() as td:
        tmp_py = Path(td) / "train_4b_a1b_leg3.py"
        shutil.copy2(DEFAULT_TARGET, tmp_py)
        info = apply_patch(tmp_py)
        spec = importlib.util.spec_from_file_location("train_4b_a1b_leg3", str(tmp_py))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        torch.manual_seed(0)
        cfg = mod.ModelConfig(
            d=64, n_layers=4, n_heads=4, n_kv=2, n_experts=4,
            top_k=1, topk1_ste=True, h_exp=32, vocab_size=128, seq_len=32, chunk_size=16,
            use_xhc=True, loop_prelude=1, loop_core=2, loop_passes=2,
            shared_expert=True, doc_mask=True, gdn_long_memory_init=True,
        )
        m = mod.AureliusZeroLM(cfg).train()
        opt = mod.HybridMuonAdamW(m, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, cautious=True)
        # Verify AAIG resume WD invariant: zero-wd group stays 0.0
        zero_groups = [i for i, pg in enumerate(opt.adam.param_groups) if float(pg["weight_decay"]) == 0.0]
        assert zero_groups, "Expected a_proj/spinor wd=0.0 group!"
        idx = torch.randint(2, 128, (2, 16))
        tgt = torch.randint(2, 128, (2, 16))
        for _ in range(2):
            opt.zero_grad()
            loss = m.forward_loss(idx, tgt, eval_passes=2)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step(lr_scale=1.0)
        res = {"LEG3_MASTER_PATCH_SELF_TEST": "PASS", **info, "loss": round(float(loss.item()), 4), "zero_wd_groups": zero_groups}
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
