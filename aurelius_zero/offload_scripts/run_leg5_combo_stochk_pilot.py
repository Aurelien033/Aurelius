"""Kaggle GPU pilot: Leg 5 combined promotions (gated PC-CBxHC + RelPH-SympLoop) + stochastic_k123."""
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
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig

bins = sorted(Path("/kaggle/input").rglob("*.bin"))
tr_arr = np.memmap([b for b in bins if "val" not in b.name.lower()][0], dtype=np.uint16, mode="r")
stride = 257
n_tr = min(len(tr_arr) // stride, 12000)
all_t = torch.from_numpy(np.array(tr_arr[: n_tr * stride], dtype=np.int64).reshape(n_tr, stride))
tr, val = all_t[:-64], all_t[-64:]


def main():
    arms = [
        ("base_k1_to_k2", False, False, False),
        ("leg5_pccbxhc_relph", True, True, False),
        ("leg5_plus_stochk123", True, True, True),
    ]
    t_budget = 300.0
    results = []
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
            loss = m.forward_loss(b[:, :-1], b[:, 1:])
            loss.backward()
            for pg in opt.adam.param_groups:
                pg["lr"] = 3e-4 * lr_scale
            opt.step(lr_scale=lr_scale)
            step += 1
        dt = time.time() - t0
        peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
        m.eval()
        row = {
            "name": name,
            "steps_done": step,
            "elapsed_s": round(dt, 2),
            "tok_per_s": round(step * 16 * 256 / dt, 1),
            "peak_gib": peak_gib,
        }
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3, 4, 5, 6):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
        print(json.dumps(row), flush=True)
        results.append(row)
        del m, opt
        gc.collect()
        torch.cuda.empty_cache()

    with open("results.json", "w") as f:
        json.dump({"experiment": "foundry_leg5_combo_stochk", "arms": results}, f, indent=2)


if __name__ == "__main__":
    main()
