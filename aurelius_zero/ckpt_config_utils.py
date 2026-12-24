#!/usr/bin/env python3
"""Zero-drop ModelConfig inference & checkpoint loader for Aurelius-Zero safetensors."""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_4b_a1b import (
    AureliusZeroLM,
    ModelConfig,
    PRESETS,
    _remap_state_dict,
    _restore_fp32_router_buffers,
)


def _strip_orig_mod(key: str) -> str:
    return re.sub(r"^_orig_mod\.", "", key).replace("._orig_mod.", ".")


def infer_model_config_from_shapes(
    shapes: dict[str, tuple[int, ...]],
    base_preset: str = "zero-4b-a1b-loop2",
) -> ModelConfig:
    """Infer exact ModelConfig flags & dims from safetensors tensor keys/shapes."""
    cfg = copy.deepcopy(PRESETS[base_preset])
    clean = {_strip_orig_mod(k): tuple(v) for k, v in shapes.items()}

    if "emb.weight" in clean:
        cfg.vocab_size, cfg.d = int(clean["emb.weight"][0]), int(clean["emb.weight"][1])

    block_ids = sorted(
        {int(m.group(1)) for k in clean if (m := re.match(r"^blocks\.(\d+)\.", k))}
    )
    if block_ids:
        cfg.n_layers = max(block_ids) + 1

    # Loop topology from pass_emb.weight
    loop_blocks = sorted(
        {int(m.group(1)) for k in clean if (m := re.match(r"^blocks\.(\d+)\.pass_emb\.weight$", k))}
    )
    if loop_blocks:
        cfg.loop_prelude = loop_blocks[0]
        cfg.loop_core = loop_blocks[-1] - loop_blocks[0] + 1
        cfg.loop_passes = int(clean[f"blocks.{loop_blocks[0]}.pass_emb.weight"][0])

    # Attention head / KV dims
    for k, sh in clean.items():
        if re.match(r"^blocks\.\d+\.mix\.qn\.w$", k):
            hd = int(sh[0])
            cfg.n_heads = cfg.d // hd
            break
    for k, sh in clean.items():
        if re.match(r"^blocks\.\d+\.mix\.k\.weight$", k):
            hd = cfg.d // cfg.n_heads
            cfg.n_kv = int(sh[0]) // hd
            break

    # MoE / hierarchical split experts
    for k, sh in clean.items():
        if re.match(r"^blocks\.\d+\.moe\.experts\.w1$", k):
            cfg.n_experts = int(sh[0])
            cfg.h_exp = int(sh[2])
            break
    for k, sh in clean.items():
        if re.match(r"^blocks\.\d+\.moe\.routers\.0\.weight$", k):
            router_out = int(sh[0])
            cfg.parent_experts = router_out if router_out < cfg.n_experts else 0
            break

    keys = set(clean.keys())
    cfg.shared_expert = any(k.endswith(".moe.sw1.weight") for k in keys)
    cfg.shared_token_gate = any(k.endswith(".moe.sh_gate.weight") for k in keys)
    cfg.use_xhc = any(".xhc1.h_pre" in k for k in keys)
    cfg.xhc_dynamic_mhc = any(".xhc1.mhc_pre.weight" in k for k in keys)
    cfg.pc_cbxhc = any(".xhc1.cbxhc_alpha_rot" in k for k in keys)

    cfg.gdn_conv = any(k.endswith(".mix.conv_q.weight") for k in keys)
    cfg.gdn2_decoupled = any(k.endswith(".mix.gdn2_erase.weight") for k in keys)
    cfg.kda_channel_decay = any(k.endswith(".mix.g_kda_down.weight") for k in keys)
    cfg.spinor_gdn = any(k.endswith(".mix.spinor_theta_up.weight") for k in keys)
    cfg.attn_head_gate = any(k.endswith(".mix.o_gate.weight") for k in keys)
    cfg.attn_diff_gate = any(k.endswith(".mix.diff_gate_proj.weight") for k in keys)
    cfg.attn_sink = any(k.endswith(".mix.sinks") for k in keys)
    cfg.attn_value_residual = any(k.endswith(".mix.val_res_alpha") for k in keys)
    cfg.stream_attnres_only = "w_attnres" in keys
    cfg.relph_symploop = ("relph_gamma" in keys) or any(k.endswith(".relph_gamma") for k in keys)
    cfg.loop_h0_anchor = "h0_anchor_gate" in keys
    cfg.loop_token_recycle_gate = "recycle_alpha" in keys
    cfg.loop_snrl = "snrl_logit_mu" in keys
    cfg.moe_thought_router = any(k.endswith(".moe.thought_proj.weight") for k in keys)
    cfg.mlp_pass_adapter = any(k.endswith(".moe.pass_mlp_gain") for k in keys)
    cfg.gdn_swa_window = 256 if any(k.endswith(".mix.swa_q.weight") for k in keys) else 0
    cfg.workspace_slots = int(clean["ws_init"][0]) if "ws_init" in clean else 0
    cfg.engram_slots = int(clean["engram.engram_table.weight"][0]) if "engram.engram_table.weight" in clean else 0
    cfg.engram_dim = int(clean["engram.engram_table.weight"][1]) if "engram.engram_table.weight" in clean else 128

    # Keep top_k=1 when using Aurelius Stage-2 23/28 expert layout
    if cfg.parent_experts > 0 or cfg.n_experts >= 23:
        cfg.top_k = 1
        cfg.topk1_ste = True
        cfg.doc_mask = True
        cfg.skip_expert_tau = 0.005
        cfg.grouped_moe = True
    if cfg.stream_attnres_only:
        cfg.rms_vis_scale = True
    return cfg


def infer_model_config_from_state_dict(
    sd: dict[str, torch.Tensor],
    base_preset: str = "zero-4b-a1b-loop2",
) -> ModelConfig:
    return infer_model_config_from_shapes(
        {k: tuple(v.shape) for k, v in sd.items()},
        base_preset=base_preset,
    )


def _overlay_sibling_meta_cfg(cfg: ModelConfig, ckpt_path: Path) -> None:
    meta_p = ckpt_path.parent / "meta.json"
    if not meta_p.is_file():
        return
    try:
        meta = json.loads(meta_p.read_text())
        mcfg = meta.get("model_cfg")
        if isinstance(mcfg, dict):
            for k in ("topk1_ste", "skip_expert_tau", "gqa_log_scaling_alpha", "gqa_log_scaling_n_floor", "gdn_horizon_max", "seq_len"):
                if k in mcfg and hasattr(cfg, k):
                    setattr(cfg, k, mcfg[k])
    except Exception:
        pass


def infer_model_config_from_ckpt(
    ckpt_path: Path | str,
    base_preset: str = "zero-4b-a1b-loop2",
) -> tuple[ModelConfig, int]:
    """Read only safetensors header metadata (zero tensor allocation) to infer ModelConfig."""
    p = Path(ckpt_path)
    with safe_open(str(p), framework="pt", device="cpu") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    cfg = infer_model_config_from_shapes(shapes, base_preset=base_preset)
    _overlay_sibling_meta_cfg(cfg, p)
    return cfg, len(shapes)


def load_aurelius_checkpoint(
    ckpt_path: Path | str,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
    base_preset: str = "zero-4b-a1b-loop2",
    strict_trained_keys: bool = True,
    allow_missing_optin: bool = True,
    config_overrides: dict[str, Any] | None = None,
) -> tuple[AureliusZeroLM, ModelConfig, dict[str, Any]]:
    """Load safetensors checkpoint with automatic zero-drop config inference."""
    p = Path(ckpt_path)
    assert p.is_file(), f"Checkpoint not found: {p}"
    sd = load_file(str(p), device="cpu")
    cfg = infer_model_config_from_state_dict(sd, base_preset=base_preset)
    _overlay_sibling_meta_cfg(cfg, p)
    if config_overrides:
        for k, v in config_overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    target_dtype = dtype if dtype is not None else (torch.bfloat16 if device == "cuda" else torch.float32)
    if device != "cuda":
        cfg.grouped_moe = False
    m = AureliusZeroLM(cfg).to(device=device, dtype=target_dtype)
    _restore_fp32_router_buffers(m)
    remapped = _remap_state_dict(sd, m, allow_missing_optin=allow_missing_optin)
    incompatible = m.load_state_dict(remapped, strict=False)
    m.head.weight = m.emb.weight
    model_canon_keys = {_strip_orig_mod(k) for k in m.state_dict().keys()}
    raw_unexpected = [
        k for k in sd.keys()
        if _strip_orig_mod(k) not in model_canon_keys
        and _strip_orig_mod(k) != "head.weight"
        and not k.endswith(("._cos", "._sin"))
    ]
    unexpected = sorted(set(incompatible.unexpected_keys) | set(raw_unexpected))
    missing = [k for k in incompatible.missing_keys if k != "head.weight"]
    if strict_trained_keys and unexpected:
        raise RuntimeError(f"Checkpoint had {len(unexpected)} unexpected/dropped trained keys: {unexpected[:10]}")
    report = {
        "ckpt": str(p),
        "total_ckpt_keys": len(sd),
        "loaded_keys": len(remapped),
        "unexpected_keys": unexpected,
        "missing_non_tied_keys": missing,
        "n_experts": cfg.n_experts,
        "parent_experts": cfg.parent_experts,
        "h_exp": cfg.h_exp,
        "loop_passes": cfg.loop_passes,
        "features": {
            "gdn_conv": cfg.gdn_conv,
            "gdn2_decoupled": cfg.gdn2_decoupled,
            "engram_slots": cfg.engram_slots,
            "attn_head_gate": cfg.attn_head_gate,
            "attn_diff_gate": cfg.attn_diff_gate,
            "shared_token_gate": cfg.shared_token_gate,
            "stream_attnres_only": cfg.stream_attnres_only,
            "relph_symploop": cfg.relph_symploop,
            "spinor_gdn": cfg.spinor_gdn,
            "pc_cbxhc": cfg.pc_cbxhc,
        },
    }
    return m, cfg, report


def _verify_ckpt(ckpt_path: Path) -> None:
    m, cfg, report = load_aurelius_checkpoint(ckpt_path, device="cpu", dtype=torch.bfloat16)
    m.eval()
    idx = torch.randint(2, min(256, cfg.vocab_size), (1, 16), dtype=torch.long)
    with torch.no_grad():
        loss = m.forward_loss(idx[:, :-1], idx[:, 1:], eval_passes=1)
    assert torch.isfinite(loss), f"Non-finite forward loss: {loss}"
    report["verify_forward_loss_p1"] = round(float(loss.item()), 4)
    report["ZERO_DROP_LOAD_PASS"] = (len(report["unexpected_keys"]) == 0)
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-ckpt", type=Path, required=True)
    args = ap.parse_args()
    _verify_ckpt(args.verify_ckpt)


if __name__ == "__main__":
    main()
