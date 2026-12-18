import gc, json, os, sys, time, urllib.request
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

os.environ["AURELIUS_DISABLE_FLA"] = "1"
urllib.request.urlretrieve("https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero/train_4b_a1b.py", "train_4b_a1b.py")
sys.path.insert(0, os.getcwd())
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig

bins = sorted(Path("/kaggle/input").rglob("*.bin"))
tr_arr = np.memmap([b for b in bins if "val" not in b.name.lower()][0], dtype=np.uint16, mode="r")
stride = 257
n_tr = min(len(tr_arr) // stride, 12000)
all_t = torch.from_numpy(np.array(tr_arr[: n_tr * stride], dtype=np.int64).reshape(n_tr, stride))
tr, val = all_t[:-64], all_t[-64:]

arms = [
    ("k1k2_adaptive_ssbr_base", False, False),
    ("k1k23_adaptive_ssbr_stoch", True, False),
    ("k1k23_adaptive_ssbr_cfp", True, True),
]

t_budget = 650.0
results = []
for name, use_k3, use_cfp in arms:
    torch.manual_seed(42)
    cfg = ModelConfig(
        d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
        vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
        router_ss_aste=True, router_z_loss=1e-3, attn_diff_gate=True, gdn_gate_thermostat=1e-3,
        aux_ce_weight=0.2,
    )
    m = AureliusZeroLM(cfg).cuda().bfloat16()
    opt = HybridMuonAdamW(
        m, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
        polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10,
        adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
    )

    core_states = []
    def hook_fn(_mod, _inp, out):
        h_out = out[0] if isinstance(out, tuple) else out
        core_states.append(h_out[:, :, 0, :] if cfg.use_xhc else h_out)

    handle = m.blocks[cfg.loop_prelude + cfg.loop_core - 1].register_forward_hook(hook_fn)
    m.train(); t0 = time.time(); step = 0
    while (time.time() - t0) < t_budget:
        el = time.time() - t0
        if el < (0.5 * t_budget):
            p = 1
        elif use_k3 and (step % 2 == 1):
            p = 3
        else:
            p = 2
        i = (step * 16) % max(1, len(tr) - 16)
        b = tr[i : i + 16].cuda()
        core_states.clear()
        opt.zero_grad()
        loss = m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=p)
        if use_cfp and p == 3 and len(core_states) >= 3:
            d12 = core_states[1] - core_states[0]
            d23 = core_states[2] - core_states[1]
            ratio = d23.float().norm(dim=-1) / (d12.detach().float().norm(dim=-1) + 1e-5)
            loss = loss + 0.05 * F.relu(ratio - 0.75).pow(2).mean()
        loss.backward(); opt.step()
        step += 1

    handle.remove()
    dt = time.time() - t0; m.eval()
    row = {"name": name, "steps_done": step, "elapsed_s": round(dt, 2)}
    with torch.no_grad():
        vb = val[:16].cuda()
        for p in (1, 2, 3, 4, 5, 6):
            row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
    print(json.dumps(row), flush=True); results.append(row)
    del m, opt; gc.collect(); torch.cuda.empty_cache()

with open("results.json", "w") as f:
    json.dump({"experiment": "foundry_cfp_loop", "arms": results}, f, indent=2)
