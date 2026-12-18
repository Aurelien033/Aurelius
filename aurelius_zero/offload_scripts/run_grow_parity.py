import copy, gc, json, os, sys, time, urllib.request
from pathlib import Path
import numpy as np, torch

os.environ["AURELIUS_DISABLE_FLA"] = "1"
urllib.request.urlretrieve("https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero/train_4b_a1b.py", "train_4b_a1b.py")
urllib.request.urlretrieve("https://raw.githubusercontent.com/Aurelien033/Aurelius/main/aurelius_zero/grow_aurelius_zero.py", "grow_aurelius_zero.py")
sys.path.insert(0, os.getcwd())
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig, _remap_state_dict
from grow_aurelius_zero import grow_experts, grow_depth

bins = sorted(Path("/kaggle/input").rglob("*.bin"))
tr_arr = np.memmap([b for b in bins if "val" not in b.name.lower()][0], dtype=np.uint16, mode="r")
stride = 257
n_tr = min(len(tr_arr) // stride, 8000)
all_t = torch.from_numpy(np.array(tr_arr[: n_tr * stride], dtype=np.int64).reshape(n_tr, stride))
tr, val = all_t[:-64], all_t[-64:]

torch.manual_seed(42)
cfg0 = ModelConfig(
    d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=6, top_k=1, h_exp=192,
    vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
    loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
    router_ss_aste=True, router_z_loss=1e-3, attn_diff_gate=True, gdn_gate_thermostat=1e-3,
)
m0 = AureliusZeroLM(cfg0).cuda().bfloat16()
opt0 = HybridMuonAdamW(m0, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10, expert_equinorm_wd=0.05, core_block_range=(2, 6))
m0.train()
for step in range(250):
    b = tr[(step * 16) % (len(tr) - 16) : (step * 16) % (len(tr) - 16) + 16].cuda()
    opt0.zero_grad(); loss = m0.forward_loss(b[:, :-1], b[:, 1:]); loss.backward(); opt0.step()
sd0 = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
del m0, opt0; gc.collect(); torch.cuda.empty_cache()

def eval_arm(m, name, extra=None):
    m.eval()
    row = {"name": name}
    if extra:
        row.update(extra)
    with torch.no_grad():
        vb = val[:16].cuda()
        for p in (1, 2, 3, 4):
            row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
    print(json.dumps(row), flush=True)
    return row

# Arm A: Continue ungrown base
m_a = AureliusZeroLM(cfg0).cuda().bfloat16()
m_a.load_state_dict(sd0, strict=False)
opt_a = HybridMuonAdamW(m_a, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10, expert_equinorm_wd=0.05, core_block_range=(2, 6))
m_a.train()
for step in range(250, 500):
    b = tr[(step * 16) % (len(tr) - 16) : (step * 16) % (len(tr) - 16) + 16].cuda()
    opt_a.zero_grad(); loss = m_a.forward_loss(b[:, :-1], b[:, 1:]); loss.backward(); opt_a.step()
res_a = eval_arm(m_a, "ungrown_E6_L8")
del m_a, opt_a; gc.collect(); torch.cuda.empty_cache()

# Arm B: Zero-shock grow E=6->10, L=8->12
sd_g, cfg_g = grow_experts(sd0, cfg0, 10, mode="tree")
sd_g, cfg_g = grow_depth(sd_g, cfg_g, 12, insert="core_end", init_mode="llama_pro")
m_b = AureliusZeroLM(cfg_g).cuda().bfloat16()
m_b.load_state_dict(_remap_state_dict(sd_g, m_b, allow_missing_optin=True), strict=False)

# Verify CUDA zero-shock
m_ref = AureliusZeroLM(cfg0).cuda().bfloat16()
m_ref.load_state_dict(sd0, strict=False); m_ref.eval(); m_b.eval()
with torch.no_grad():
    vb = val[:16].cuda()
    zs_diff = abs(float(m_b.forward_loss(vb[:, :-1], vb[:, 1:]).item()) - float(m_ref.forward_loss(vb[:, :-1], vb[:, 1:]).item()))
del m_ref; gc.collect(); torch.cuda.empty_cache()
assert zs_diff < 1e-3, f"CUDA zero_shock_diff={zs_diff}"

opt_b = HybridMuonAdamW(m_b, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10, expert_equinorm_wd=0.05, core_block_range=(2, 10))
m_b.train()
for step in range(250, 500):
    b = tr[(step * 16) % (len(tr) - 16) : (step * 16) % (len(tr) - 16) + 16].cuda()
    opt_b.zero_grad(); loss = m_b.forward_loss(b[:, :-1], b[:, 1:]); loss.backward(); opt_b.step()
res_b = eval_arm(m_b, "grown_E10_L12", {"cuda_zero_shock_diff": round(zs_diff, 6)})

with open("results.json", "w") as f:
    json.dump({"experiment": "foundry_grow_parity_a1", "arms": [res_a, res_b]}, f, indent=2)
