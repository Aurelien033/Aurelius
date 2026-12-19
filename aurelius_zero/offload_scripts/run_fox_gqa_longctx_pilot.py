"""Kaggle GPU pilot: Long-context FoX-GQA with gentle retention bias init (train=512, eval=512/1024/2048)."""
import gc, json, math, os, sys, time, urllib.request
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
import train_4b_a1b as tz
from train_4b_a1b import AureliusZeroLM, HybridMuonAdamW, ModelConfig

bins = sorted(Path("/kaggle/input").rglob("*.bin"))
tr_arr = np.memmap([b for b in bins if "val" not in b.name.lower()][0], dtype=np.uint16, mode="r")
stride = 513
n_tr = min(len(tr_arr) // stride, 6000)
all_t = torch.from_numpy(np.array(tr_arr[: n_tr * stride], dtype=np.int64).reshape(n_tr, stride))
tr, val_512 = all_t[:-32], all_t[-32:]
val_1024 = torch.from_numpy(np.array(tr_arr[: 4 * 1025], dtype=np.int64).reshape(4, 1025))
val_2048 = torch.from_numpy(np.array(tr_arr[: 2 * 2049], dtype=np.int64).reshape(2, 2049))

_orig_attn_fwd = tz.CausalSelfAttn.forward


def _fox_attn_fwd(self, x, pos_ids=None, attn_mask=None, cu_seqlens=None, v0=None, return_v=False):
    if not getattr(self, "_fox_enabled", False):
        return _orig_attn_fwd(self, x, pos_ids=pos_ids, attn_mask=attn_mask, cu_seqlens=cu_seqlens, v0=v0, return_v=return_v)
    B, T, _ = x.shape
    q = self.qn(self.q(x).view(B, T, self.nh, self.hd)).transpose(1, 2)
    k = self.kn(self.k(x).view(B, T, self.nkv, self.hd)).transpose(1, 2)
    v_raw = self.v(x).view(B, T, self.nkv, self.hd)
    if pos_ids is not None:
        cos = self._rope_cos[0, 0, pos_ids].unsqueeze(1).to(q.dtype)
        sin = self._rope_sin[0, 0, pos_ids].unsqueeze(1).to(q.dtype)
    else:
        cos, sin = self._rope_cos[:, :, :T, :].to(q.dtype), self._rope_sin[:, :, :T, :].to(q.dtype)
    q = tz.apply_rotary_emb(q, cos, sin)
    k = tz.apply_rotary_emb(k, cos, sin)
    k = k.repeat_interleave(self.nh // self.nkv, dim=1)
    v = v_raw.transpose(1, 2).repeat_interleave(self.nh // self.nkv, dim=1)
    g_raw = -torch.tanh(self.fox_gamma).float().pow(2).view(1, 1, self.nh) * F.softplus(self.fox_proj(x).float())
    g_cum = torch.cumsum(g_raw, dim=1).transpose(1, 2)
    scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(self.hd)
    fox_bias = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
    allowed = attn_mask if attn_mask is not None else torch.tril(torch.ones((1, 1, T, T), device=q.device, dtype=torch.bool))
    scores = (scores + fox_bias).masked_fill(~allowed, float("-inf"))
    y = (F.softmax(scores, dim=-1).to(v.dtype)) @ v
    if self.attn_diff_gate:
        y = self._apply_diff_gate(y, x)
    if self.o_gate is not None:
        y = y * (2.0 * torch.sigmoid(self.o_gate(x)).transpose(1, 2).unsqueeze(-1))
    out = self.o(y.transpose(1, 2).contiguous().view(B, T, -1))
    return (out, v_raw) if return_v else out


tz.CausalSelfAttn.forward = _fox_attn_fwd


def attach_fox_gqa_gentle(model: AureliusZeroLM, device: str, dtype: torch.dtype):
    for blk in model.blocks:
        if blk.is_attn:
            attn = blk.mix
            attn._fox_enabled = True
            attn.fox_proj = torch.nn.Linear(model.cfg.d, attn.nh, bias=True).to(device=device, dtype=dtype)
            torch.nn.init.constant_(attn.fox_proj.bias, -2.0)
            attn.fox_gamma = torch.nn.Parameter(torch.zeros(attn.nh, device=device, dtype=dtype))


def main():
    arms = [("baseline_gqa", False), ("fox_gqa_gentle", True)]
    t_budget = 360.0
    results = []
    for name, use_fox in arms:
        torch.manual_seed(42)
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
            vocab_size=32768, seq_len=512, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True, gdn_horizon_max=0.999,
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        if use_fox:
            attach_fox_gqa_gentle(m, "cuda", torch.bfloat16)
        opt = HybridMuonAdamW(
            m, muon_lr=0.015, adam_lr=3e-4, adam_master="all",
            polar_express=True, normuon=True, ssbr_eta=2e-3, ssbr_every=10,
            adaptive_ssbr=True, expert_equinorm_wd=0.05, core_block_range=(2, 6),
        )
        m.train(); t0 = time.time(); step = 0
        while (time.time() - t0) < t_budget:
            frac = (time.time() - t0) / t_budget
            lr_scale = 1.0 if frac < 0.75 else max(0.05, 1.0 - 0.95 * (frac - 0.75) / 0.25)
            m.cfg.train_loop_passes = 1 if frac < 0.50 else 2
            i = (step * 8) % max(1, len(tr) - 8)
            b = tr[i : i + 8].cuda()
            opt.zero_grad()
            loss = m.forward_loss(b[:, :-1], b[:, 1:])
            loss.backward()
            for pg in opt.adam.param_groups:
                pg["lr"] = 3e-4 * lr_scale
            opt.step(lr_scale=lr_scale)
            step += 1
        dt = time.time() - t0; m.eval()
        row = {
            "name": name,
            "steps_done": step,
            "elapsed_s": round(dt, 2),
            "tok_per_s": round(step * 8 * 512 / dt, 1),
        }
        with torch.no_grad():
            row["val_loss_512_p2"] = round(float(m.forward_loss(val_512[:8, :-1].cuda(), val_512[:8, 1:].cuda(), eval_passes=2).item()), 4)
            row["val_loss_1024_p2"] = round(float(m.forward_loss(val_1024[:, :-1].cuda(), val_1024[:, 1:].cuda(), eval_passes=2).item()), 4)
            row["val_loss_2048_p2"] = round(float(m.forward_loss(val_2048[:, :-1].cuda(), val_2048[:, 1:].cuda(), eval_passes=2).item()), 4)
        print(json.dumps(row), flush=True)
        results.append(row)
        del m, opt
        gc.collect()
        torch.cuda.empty_cache()

    with open("results.json", "w") as f:
        json.dump({"experiment": "foundry_fox_gqa_longctx", "arms": results}, f, indent=2)


if __name__ == "__main__":
    main()
