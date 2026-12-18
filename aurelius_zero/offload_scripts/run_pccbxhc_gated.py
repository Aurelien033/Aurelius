import gc, json, os, sys, time, urllib.request
from pathlib import Path
import numpy as np, torch

os.environ["AURELIUS_DISABLE_FLA"] = "1"
urllib.request.urlretrieve("https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero/train_4b_a1b.py", "train_4b_a1b.py")
sys.path.insert(0, os.getcwd())
import train_4b_a1b as tz
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig

bins = sorted(Path("/kaggle/input").rglob("*.bin"))
tr_arr = np.memmap([b for b in bins if "val" not in b.name.lower()][0], dtype=np.uint16, mode="r")
stride = 257
n_tr = min(len(tr_arr) // stride, 12000)
all_t = torch.from_numpy(np.array(tr_arr[: n_tr * stride], dtype=np.int64).reshape(n_tr, stride))
tr, val = all_t[:-64], all_t[-64:]

# Patch xHC read/write at runtime if needed: gate pc_cbxhc off when pass_idx >= 2 (K_train)
orig_xhc_fwd = tz.xHyperConn.forward
def gated_xhc_fwd(self, x, pass_idx: int = 0, delta_z=None):
    if getattr(self, "pc_cbxhc", False) and pass_idx >= 2:
        old = self.pc_cbxhc
        self.pc_cbxhc = False
        try:
            return orig_xhc_fwd(self, x, pass_idx=pass_idx, delta_z=delta_z)
        finally:
            self.pc_cbxhc = old
    return orig_xhc_fwd(self, x, pass_idx=pass_idx, delta_z=delta_z)
tz.xHyperConn.forward = gated_xhc_fwd

arms = [
    ("k1k2_adaptive_ssbr", False),
    ("k1k2_adaptive_ssbr_pccbxhc_gated", True),
]
t_budget = 900.0
results = []
for name, pc_cb in arms:
    torch.manual_seed(42)
    cfg = ModelConfig(
        d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
        vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
        router_ss_aste=True, router_z_loss=1e-3, attn_diff_gate=True, gdn_gate_thermostat=1e-3,
        aux_ce_weight=0.2, pc_cbxhc=pc_cb,
    )
    m = AureliusZeroLM(cfg).cuda().bfloat16()
    opt = HybridMuonAdamW(m, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10, adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6))
    m.train(); t0 = time.time(); step = 0
    while (time.time() - t0) < t_budget:
        p = 1 if (time.time() - t0) < (0.5 * t_budget) else 2
        i = (step * 16) % max(1, len(tr) - 16)
        b = tr[i : i + 16].cuda()
        opt.zero_grad(); loss = m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=p); loss.backward(); opt.step()
        step += 1
    dt = time.time() - t0; m.eval()
    row = {"name": name, "steps_done": step, "elapsed_s": round(dt, 2)}
    with torch.no_grad():
        vb = val[:16].cuda()
        for p in (1, 2, 3, 4):
            row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
    print(json.dumps(row), flush=True); results.append(row)
    del m, opt; gc.collect(); torch.cuda.empty_cache()

with open("results.json", "w") as f:
    json.dump({"experiment": "foundry_pccbxhc_gated", "arms": results}, f, indent=2)
