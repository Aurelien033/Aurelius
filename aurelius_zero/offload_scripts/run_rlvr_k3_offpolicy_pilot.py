"""Kaggle GPU pilot: Stage-3B RLVR off-policy pi_old separation + non-negative Schulman k3 KL."""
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

bins = sorted(Path("/kaggle/input").rglob("*.bin"))
tr_arr = np.memmap([b for b in bins if "val" not in b.name.lower()][0], dtype=np.uint16, mode="r")
n_tr = min(len(tr_arr) // 257, 12000)
all_t = torch.from_numpy(np.array(tr_arr[: n_tr * 257], dtype=np.int64).reshape(n_tr, 257))
tr, val = all_t[:-64], all_t[-64:]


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


def compute_rlvr_loss(logp, old_logp, ref_logp, adv, pg_mode: str, kl_beta: float):
    log_ratio = (logp - old_logp.detach()).clamp(-4.0, 4.0)
    if pg_mode == "grpo":
        ratio = torch.exp(log_ratio)
        surr1 = ratio * adv
        surr2 = ratio.clamp(0.8, 1.2) * adv
        pg_obj = -torch.minimum(surr1, surr2).mean()
        alive_frac = float(((ratio <= 1.2) | (adv < 0)).float().mean().item())
    else:
        # Proper off-policy HT-GS-CISPO: trim token log-ratio wrt pi_old before sequence geometric mean
        seq_lr = log_ratio.clamp(-0.4, 0.4).mean(dim=-1, keepdim=True)
        w_is = torch.exp(seq_lr).clamp(0.8, 1.28).detach()
        pg_obj = -(w_is * adv * logp).mean()
        alive_frac = 1.0
    kl = schulman_k3_kl(logp, ref_logp)
    return pg_obj + kl_beta * kl, float(kl.item()), alive_frac


def main():
    torch.manual_seed(42)
    cfg = ModelConfig(
        d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
        vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
    )
    m0 = AureliusZeroLM(cfg).cuda().bfloat16()
    opt0 = HybridMuonAdamW(m0, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, core_block_range=(2, 6))
    m0.train(); t0 = time.time(); s0 = 0
    while (time.time() - t0) < 150.0:
        i = (s0 * 16) % max(1, len(tr) - 16)
        b = tr[i : i + 16].cuda()
        opt0.zero_grad(); m0.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2).backward(); opt0.step(); s0 += 1
    base_sd = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
    ref_m = AureliusZeroLM(cfg).cuda().bfloat16()
    ref_m.load_state_dict(base_sd, strict=True); ref_m.head.weight = ref_m.emb.weight; ref_m.eval()
    for p in ref_m.parameters():
        p.requires_grad_(False)
    del m0, opt0; gc.collect(); torch.cuda.empty_cache()

    arms = [
        ("grpo_k3_beta002", "grpo", 0.02),
        ("grpo_k3_beta005", "grpo", 0.05),
        ("ht_gscispo_piold_k3_beta005", "ht_gscispo", 0.05),
    ]
    results = []
    for name, pg_mode, kl_beta in arms:
        torch.manual_seed(43)
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        m.load_state_dict(base_sd, strict=True); m.head.weight = m.emb.weight
        opt = HybridMuonAdamW(m, muon_lr=0.005, adam_lr=1e-4, adam_master="all", polar_express=True, normuon=True, core_block_range=(2, 6))
        m.train(); tb = time.time(); step = 0; rollout_i = 0
        last_rew = 0.0; last_kl = 0.0; gn_hist = []; alive_hist = []
        while (time.time() - tb) < 240.0:
            i = (rollout_i * 8) % max(1, len(tr) - 8)
            b = tr[i : i + 8].cuda()
            x, y = b[:, :-1], b[:, 1:]
            # Snapshot pi_old and ref log-probs once per rollout batch
            with torch.no_grad():
                old_logits = forward_logits(m, x, n_passes=2).float()
                old_logp = F.log_softmax(old_logits, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
                ref_logits = forward_logits(ref_m, x, n_passes=2).float()
                ref_logp = F.log_softmax(ref_logits, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
                rew = (-F.cross_entropy(old_logits.reshape(-1, old_logits.size(-1)), y.reshape(-1), reduction="none").reshape_as(y)).clamp(-10.0, 0.0)
                adv = rew - rew.mean(dim=0, keepdim=True)
            # Two off-policy inner PPO epochs reusing pi_old
            for _ in range(2):
                opt.zero_grad()
                logits = forward_logits(m, x, n_passes=2).float()
                logp = F.log_softmax(logits, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
                loss, kl_v, alive_v = compute_rlvr_loss(logp, old_logp, ref_logp, adv, pg_mode, kl_beta)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
                gn_hist.append(gn); alive_hist.append(alive_v)
                opt.step(); step += 1; last_kl = kl_v
            last_rew = float(rew.mean().item())
            rollout_i += 1
        dt = time.time() - tb; m.eval()
        row = {
            "name": name,
            "steps_done": step,
            "rollouts": rollout_i,
            "elapsed_s": round(dt, 2),
            "mean_reward": round(last_rew, 4),
            "kl_div": round(last_kl, 4),
            "grad_norm_std": round(float(np.std(gn_hist)), 4) if gn_hist else 0.0,
            "mean_tok_alive_frac": round(float(np.mean(alive_hist)), 4) if alive_hist else 0.0,
        }
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3, 4):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
        print(json.dumps(row), flush=True)
        results.append(row)
        del m, opt
        gc.collect()
        torch.cuda.empty_cache()

    with open("results.json", "w") as f:
        json.dump({"experiment": "foundry_rlvr_k3_offpolicy", "arms": results}, f, indent=2)


if __name__ == "__main__":
    main()
