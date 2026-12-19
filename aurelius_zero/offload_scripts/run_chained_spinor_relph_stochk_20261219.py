"""Single-session chained Kaggle GPU suite:
Stage A: RelPH-SympLoop + stochastic_k123 synergy on k1_to_k2 (relph_only, stochk123_only, relph_plus_stochk123)
Stage B: Native Spinor-GDN (0.1x rotor LR group) zero-shock Stage-2 graft test vs base_continue
Saves progressive results.json after each stage.
"""
import gc, json, os, sys, time, urllib.request
from pathlib import Path
import numpy as np
import torch

os.environ["AURELIUS_DISABLE_FLA"] = "1"
urllib.request.urlretrieve(
    "https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero/train_4b_a1b.py",
    "train_4b_a1b.py",
)
sys.path.insert(0, os.getcwd())
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig, _remap_state_dict


def save_progress(out: dict):
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)


def run_stage_a_relph_stochk(tr, val, out: dict):
    arms = [
        ("relph_only", True, False),
        ("stochk123_only", False, True),
        ("relph_plus_stochk123", True, True),
    ]
    t_budget = 240.0
    rows = []
    for name, use_relph, use_stoch in arms:
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
            vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
            relph_symploop=use_relph, loop_stochastic_k=False,
            loop_max_passes=3 if use_stoch else 2,
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        opt = HybridMuonAdamW(
            m, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
            polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10,
            adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
        )
        m.train(); t0 = time.time(); step = 0
        while (time.time() - t0) < t_budget:
            frac = (time.time() - t0) / t_budget
            lr_scale = 1.0 if frac < 0.75 else max(0.05, 1.0 - 0.95 * (frac - 0.75) / 0.25)
            if frac < 0.50:
                m.cfg.train_loop_passes = 1
                m.cfg.loop_stochastic_k = False
            else:
                m.cfg.train_loop_passes = 0 if use_stoch else 2
                m.cfg.loop_stochastic_k = use_stoch
            i = (step * 16) % max(1, len(tr) - 16)
            b = tr[i : i + 16].cuda()
            opt.zero_grad()
            m.forward_loss(b[:, :-1], b[:, 1:]).backward()
            for pg in opt.adam.param_groups:
                pg["lr"] = 3e-4 * lr_scale
            opt.step(lr_scale=lr_scale)
            step += 1
        dt = time.time() - t0
        m.eval()
        row = {
            "name": name, "steps_done": step, "elapsed_s": round(dt, 2),
            "tok_per_s": round(step * 16 * 256 / dt, 1),
            "peak_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4),
        }
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3, 4, 5, 6):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
        print("STAGE_A:", json.dumps(row), flush=True)
        rows.append(row)
        del m, opt; gc.collect(); torch.cuda.empty_cache()
    out["stage_a_relph_stochk_synergy"] = rows
    save_progress(out)


def run_stage_b_spinor_graft(tr, val, out: dict):
    torch.manual_seed(42)
    base_cfg = ModelConfig(
        d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
        vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
        aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
        spinor_gdn=False,
    )
    m0 = AureliusZeroLM(base_cfg).cuda().bfloat16()
    opt0 = HybridMuonAdamW(
        m0, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
        polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10,
        adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
    )
    m0.train(); t0 = time.time(); s0 = 0
    while (time.time() - t0) < 180.0:
        i = (s0 * 16) % max(1, len(tr) - 16)
        b = tr[i : i + 16].cuda()
        opt0.zero_grad(); m0.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2).backward(); opt0.step(); s0 += 1
    m0.eval()
    with torch.no_grad():
        vb = val[:16].cuda()
        base_p2 = float(m0.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=2).item())
    base_sd = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
    del m0, opt0; gc.collect(); torch.cuda.empty_cache()

    rows = []
    for name, use_spinor in [("base_continue", False), ("spinor_gdn_native_graft", True)]:
        torch.manual_seed(43)
        cfg = ModelConfig(**{**base_cfg.__dict__, "spinor_gdn": use_spinor})
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        m.load_state_dict(_remap_state_dict(base_sd, m, allow_missing_optin=True), strict=False)
        m.head.weight = m.emb.weight
        m.eval()
        with torch.no_grad():
            vb = val[:16].cuda()
            graft_diff = abs(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=2).item()) - base_p2)
        opt = HybridMuonAdamW(
            m, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
            polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10,
            adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
        )
        m.train(); tb = time.time(); step = 0
        while (time.time() - tb) < 240.0:
            frac = (time.time() - tb) / 240.0
            lr_scale = 1.0 if frac < 0.75 else max(0.05, 1.0 - 0.95 * (frac - 0.75) / 0.25)
            i = ((s0 + step) * 16) % max(1, len(tr) - 16)
            b = tr[i : i + 16].cuda()
            opt.zero_grad(); m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2).backward()
            for pg in opt.adam.param_groups:
                mult = float(pg.get("lr_mult", 1.0))
                pg["lr"] = 3e-4 * mult * lr_scale
            opt.step(lr_scale=lr_scale); step += 1
        dt = time.time() - tb; m.eval()
        row = {
            "name": name, "steps_done": step, "elapsed_s": round(dt, 2),
            "tok_per_s": round(step * 16 * 256 / dt, 1),
            "graft_loss_diff": round(graft_diff, 8),
        }
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3, 4):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
        print("STAGE_B:", json.dumps(row), flush=True)
        rows.append(row)
        del m, opt; gc.collect(); torch.cuda.empty_cache()
    out["stage_b_spinor_stage2_graft"] = rows
    out["base_p2_loss"] = round(base_p2, 4)
    save_progress(out)


def main():
    bins = sorted(Path("/kaggle/input").rglob("*.bin"))
    tr_arr = np.memmap([b for b in bins if "val" not in b.name.lower()][0], dtype=np.uint16, mode="r")
    n_tr = min(len(tr_arr) // 257, 12000)
    all_t = torch.from_numpy(np.array(tr_arr[: n_tr * 257], dtype=np.int64).reshape(n_tr, 257))
    tr, val = all_t[:-64], all_t[-64:]
    out = {"experiment": "foundry_spinor_relph_stochk"}
    run_stage_a_relph_stochk(tr, val, out)
    run_stage_b_spinor_graft(tr, val, out)


if __name__ == "__main__":
    main()
