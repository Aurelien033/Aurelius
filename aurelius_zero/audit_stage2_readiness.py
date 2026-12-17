#!/usr/bin/env python3
"""CPU-only Stage-2 readiness regression gate: CLI flags, zero-shock, BF16 grads, SS-ASTE, manifests."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_4b_a1b as t


def main() -> None:
    root = Path(__file__).resolve().parent
    sh_text = (root / "run_stage2_1b_leg.sh").read_text()
    v2_line = re.search(r'V2_FLAGS="([^"]+)"', sh_text).group(1)
    ss_line = re.search(r'SHARD_SWITCH_FLAG="([^"]+)"', sh_text).group(1)
    flags = sorted(set(re.findall(r"--[a-z0-9-]+", v2_line + " " + ss_line)))

    help_out = subprocess.check_output(
        [sys.executable, str(root / "train_4b_a1b.py"), "--help"],
        env={"CUDA_VISIBLE_DEVICES": ""},
        text=True,
    )
    unknown = [f for f in flags if f not in help_out]
    assert not unknown, f"Unknown CLI flags in run_stage2_1b_leg.sh: {unknown}"

    torch.manual_seed(0)
    cfg_base = t.ModelConfig(
        d=64, n_layers=8, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
    )
    cfg_s2_zs = t.ModelConfig(
        d=64, n_layers=8, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
        kda_channel_decay=True, xhc_dynamic_mhc=True,
        moe_dynamic_top_p=0.45, moe_target_avg_k=1.15, loop_stochastic_k=True,
        loop_max_passes=3, loop_mmla_rho2=1576.0, loop_h0_anchor=True, workspace_slots=8,
        moe_thought_router=True, gdn_swa_window=256, mlp_pass_adapter=True,
        loop_token_recycle_gate=True,
        ouro_halt_weight=0.02, loop_mono_weight=0.05, ws_surprisal_gate=True,
        xhc_orth_weight=1e-3, router_z_loss=1e-3,
        gdn_data_phase=True, loop_snrl=True, attn_diff_gate=True,
        gdn_gate_thermostat=1e-3, res_norm_thermostat=1e-3,
        attn_value_residual=True, canon_a=True,
    )
    m_base = t.AureliusZeroLM(cfg_base)
    sd_base = {k: v.clone() for k, v in m_base.state_dict().items()}
    m_zs = t.AureliusZeroLM(cfg_s2_zs)
    m_zs.load_state_dict(t._remap_state_dict(sd_base, m_zs, allow_missing_optin=True), strict=False)

    idx = torch.randint(2, 256, (2, 32))
    tgt = torch.randint(2, 256, (2, 32))
    m_base.eval()
    m_zs.eval()
    with torch.no_grad():
        l_base = float(m_base.forward_loss(idx, tgt, eval_passes=2).item())
        l_zs = float(m_zs.forward_loss(idx, tgt, eval_passes=2).item())
    diff = abs(l_zs - l_base)
    assert diff < 1e-6, f"Stage-2 zero-shock flags broke parity: diff={diff}"

    cfg_s2_full = t.ModelConfig(
        d=64, n_layers=8, n_heads=4, n_kv=2, n_experts=4, top_k=1, h_exp=32,
        vocab_size=256, seq_len=32, chunk_size=16, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
        kda_channel_decay=True, xhc_dynamic_mhc=True,
        moe_dynamic_top_p=0.45, moe_target_avg_k=1.15, loop_stochastic_k=True,
        loop_max_passes=3, loop_mmla_rho2=1576.0, loop_h0_anchor=True, workspace_slots=8,
        moe_thought_router=True, gdn_swa_window=256, mlp_pass_adapter=True,
        loop_token_recycle_gate=True,
        ouro_halt_weight=0.02, loop_mono_weight=0.05, ws_surprisal_gate=True,
        xhc_orth_weight=1e-3, router_z_loss=1e-3,
        router_ss_aste=True, gdn_data_phase=True, loop_snrl=True,
        attn_diff_gate=True, gdn_gate_thermostat=1e-3,
        attn_value_residual=True, canon_a=True,
    )
    m_bf = t.AureliusZeroLM(cfg_s2_full).bfloat16()
    with torch.no_grad():
        for b in m_bf.blocks:
            b.moe.routers[0].weight.mul_(20.0)
    opt = t.HybridMuonAdamW(
        m_bf, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
        polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=1,
        expert_equinorm_wd=0.05, core_block_range=(2, 6),
    )
    m_bf.train()
    opt.zero_grad()
    loss_bf = m_bf.forward_loss(idx, tgt)
    assert torch.isfinite(loss_bf), f"Non-finite BF16 loss: {loss_bf}"
    loss_bf.backward()
    bad_grads = [n for n, p in m_bf.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad_grads, f"Non-finite BF16 grads: {bad_grads[:5]}"
    r_grad = float(m_bf.blocks[0].moe.routers[0].weight.grad.norm().item())
    assert r_grad > 0.0, f"SS-ASTE failed to cure dead router grad on saturated logits: {r_grad}"
    opt.step()

    for m_name in ("aurelius_zero_shards_stage2_v3_stable", "aurelius_zero_shards_stage2_v3_anneal"):
        mp = Path("/media/aurelien033/T7 Shield") / m_name / "manifest.json"
        if mp.exists():
            mj = json.loads(mp.read_text())
            assert mj.get("vocab_size") == 32768, f"{m_name} missing vocab_size=32768"
            assert mj.get("eos_id") == 1, f"{m_name} missing eos_id=1"
            assert any(s.get("file") == "val_0000.bin" for s in mj.get("shards", [])), f"{m_name} missing val_0000.bin"

    print(json.dumps({
        "STAGE2_READINESS_AUDIT": "PASS",
        "flags_verified": len(flags),
        "zero_shock_diff": round(diff, 9),
        "bf16_loss": round(float(loss_bf.item()), 4),
        "ss_aste_saturated_grad_norm": round(r_grad, 4),
    }))


if __name__ == "__main__":
    main()
