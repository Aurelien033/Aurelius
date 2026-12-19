"""Single-session chained Kaggle GPU mega-suite (Session A):
Stage A: Leg 5 isolation (5 arms, k1_to_k2: base, pc_cbxhc, relph, stochk123, pc_cbxhc+stochk123)
Stage B: Conservative off-policy GRPO + Schulman k3 KL sweep (kl_beta = 0.05, 0.10, 0.20)
Stage C: WSD cooldown ns_steps_cooldown ablation (4, 8, 10)
Writes progressive results.json after each stage.
"""
import gc, json, os, sys, time, urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

os.environ["AURELIUS_DISABLE_FLA"] = "1"
urllib.request.urlretrieve(
    "https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero/train_4b_a1b.py",
    "train_4b_a1b.py",
)
sys.path.insert(0, os.getcwd())
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig


def save_progress(out: dict):
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)


def forward_logits(model, idx, n_passes: int = 2):
    h = model.emb(idx)
    if model.cfg.use_xhc:
        B, T, D = h.shape
        st = h.new_zeros((B, T, 4, D))
        st[:, :, 0, :] = h
        h = st
    p_end = model.cfg.loop_prelude
    c_end = p_end + model.cfg.loop_core
    for i in range(p_end):
        h, _ = model.blocks[i](h, pass_idx=0)
    for k in range(n_passes):
        for i in range(p_end, c_end):
            h, _ = model.blocks[i](h, pass_idx=k)
    for i in range(c_end, model.cfg.n_layers):
        h, _ = model.blocks[i](h, pass_idx=0)
    h_out = h[:, :, 0, :] if model.cfg.use_xhc else h
    return model.head(model.norm(h_out))


def schulman_k3_kl(logp: torch.Tensor, ref_logp: torch.Tensor, clamp: float = 4.0) -> torch.Tensor:
    log_r = (ref_logp - logp).clamp(-clamp, clamp)
    return ((torch.exp(log_r) - 1.0) - log_r).mean()


def run_stage_a_leg5_isolation(tr, val, out: dict):
    arms = [
        ("base", False, False, False),
        ("pc_cbxhc_only", True, False, False),
        ("relph_only", False, True, False),
        ("stochk123_only", False, False, True),
        ("pccbxhc_plus_stochk123", True, False, True),
    ]
    t_budget = 240.0
    rows = []
    for name, use_pc, use_relph, use_stoch in arms:
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
            vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
            pc_cbxhc=use_pc, relph_symploop=use_relph,
            loop_stochastic_k=False, loop_max_passes=3 if use_stoch else 2,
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
    out["stage_a_leg5_isolation"] = rows
    save_progress(out)


def run_stage_b_rlvr_kl_sweep(tr, val, out: dict):
    torch.manual_seed(42)
    cfg = ModelConfig(
        d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
        vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
    )
    m0 = AureliusZeroLM(cfg).cuda().bfloat16()
    opt0 = HybridMuonAdamW(m0, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, core_block_range=(2, 6))
    m0.train(); t0 = time.time(); s0 = 0
    while (time.time() - t0) < 120.0:
        i = (s0 * 16) % max(1, len(tr) - 16)
        b = tr[i : i + 16].cuda()
        opt0.zero_grad(); m0.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2).backward(); opt0.step(); s0 += 1
    base_sd = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
    ref_m = AureliusZeroLM(cfg).cuda().bfloat16()
    ref_m.load_state_dict(base_sd, strict=True); ref_m.head.weight = ref_m.emb.weight; ref_m.eval()
    for p in ref_m.parameters():
        p.requires_grad_(False)
    del m0, opt0; gc.collect(); torch.cuda.empty_cache()

    rows = []
    for kl_beta in (0.05, 0.10, 0.20):
        torch.manual_seed(43)
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        m.load_state_dict(base_sd, strict=True); m.head.weight = m.emb.weight
        opt = HybridMuonAdamW(m, muon_lr=0.002, adam_lr=5e-5, adam_master="all", polar_express=True, normuon=True, core_block_range=(2, 6))
        m.train(); tb = time.time(); step = 0; ri = 0; last_rew = 0.0; last_kl = 0.0; gns = []
        while (time.time() - tb) < 180.0:
            i = (ri * 8) % max(1, len(tr) - 8)
            b = tr[i : i + 8].cuda()
            x, y = b[:, :-1], b[:, 1:]
            with torch.no_grad():
                old_lg = forward_logits(m, x, n_passes=2).float()
                old_lp = F.log_softmax(old_lg, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
                ref_lg = forward_logits(ref_m, x, n_passes=2).float()
                ref_lp = F.log_softmax(ref_lg, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
                rew = (-F.cross_entropy(old_lg.reshape(-1, old_lg.size(-1)), y.reshape(-1), reduction="none").reshape_as(y)).clamp(-10.0, 0.0)
                adv = rew - rew.mean(dim=0, keepdim=True)
            for _ in range(2):
                opt.zero_grad()
                lg = forward_logits(m, x, n_passes=2).float()
                lp = F.log_softmax(lg, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((lp - old_lp.detach()).clamp(-4.0, 4.0))
                pg_obj = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                kl = schulman_k3_kl(lp, ref_lp)
                (pg_obj + kl_beta * kl).backward()
                gns.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item()))
                opt.step(); step += 1; last_kl = float(kl.item())
            last_rew = float(rew.mean().item()); ri += 1
        dt = time.time() - tb; m.eval()
        row = {
            "name": f"grpo_k3_beta{kl_beta}", "kl_beta": kl_beta, "steps_done": step,
            "elapsed_s": round(dt, 2), "mean_reward": round(last_rew, 4),
            "kl_div": round(last_kl, 4), "grad_norm_std": round(float(np.std(gns)), 4) if gns else 0.0,
        }
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3, 4):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
        print("STAGE_B:", json.dumps(row), flush=True)
        rows.append(row)
        del m, opt; gc.collect(); torch.cuda.empty_cache()
    del ref_m; gc.collect(); torch.cuda.empty_cache()
    out["stage_b_rlvr_kl_lr_sweep"] = rows
    save_progress(out)


def run_stage_c_cooldown_ns(tr, val, out: dict):
    rows = []
    for ns_cd in (4, 8, 10):
        torch.manual_seed(42)
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
            vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        opt = HybridMuonAdamW(
            m, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
            polar_express=True, normuon=True, ns_steps=4, ssbr_eta=2e-3, ssbr_every=10,
            adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
        )
        m.train(); t0 = time.time(); step = 0
        while (time.time() - t0) < 180.0:
            frac = (time.time() - t0) / 180.0
            in_cd = frac >= 0.70
            lr_scale = 1.0 if not in_cd else max(0.05, 1.0 - 0.95 * (frac - 0.70) / 0.30)
            i = (step * 16) % max(1, len(tr) - 16)
            b = tr[i : i + 16].cuda()
            opt.zero_grad(); m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2).backward()
            for pg in opt.adam.param_groups:
                pg["lr"] = 3e-4 * lr_scale
            opt.step(lr_scale=lr_scale, ns_steps=ns_cd if in_cd else 4)
            step += 1
        dt = time.time() - t0; m.eval()
        row = {"name": f"ns_cd_{ns_cd}", "ns_steps_cooldown": ns_cd, "steps_done": step, "elapsed_s": round(dt, 2), "tok_per_s": round(step * 16 * 256 / dt, 1)}
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3, 4):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
        print("STAGE_C:", json.dumps(row), flush=True)
        rows.append(row)
        del m, opt; gc.collect(); torch.cuda.empty_cache()
    out["stage_c_cooldown_ns_steps"] = rows
    save_progress(out)


def main():
    bins = sorted(Path("/kaggle/input").rglob("*.bin"))
    tr_arr = np.memmap([b for b in bins if "val" not in b.name.lower()][0], dtype=np.uint16, mode="r")
    n_tr = min(len(tr_arr) // 257, 12000)
    all_t = torch.from_numpy(np.array(tr_arr[: n_tr * 257], dtype=np.int64).reshape(n_tr, 257))
    tr, val = all_t[:-64], all_t[-64:]
    out = {"experiment": "foundry_chained_leg5_suite"}
    run_stage_a_leg5_isolation(tr, val, out)
    run_stage_b_rlvr_kl_sweep(tr, val, out)
    run_stage_c_cooldown_ns(tr, val, out)


if __name__ == "__main__":
    main()
