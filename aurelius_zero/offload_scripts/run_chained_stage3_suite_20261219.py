"""Single-session chained Kaggle GPU mega-suite (Session B):
Stage A: Anchored Self-OPD p1_weight sweep (0.25, 0.50, 0.75) + p1_p3_top1_agree (speculative proxy)
Stage B: Spinor-GDN 0.1x rotor LR vs std_gdn on Z_3 + S_3 formal state tracking (400 steps) + LM parity
Writes progressive results.json after each stage.
"""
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


def run_stage_a_opd_anchor_sweep(tr, val, out: dict):
    torch.manual_seed(42)
    cfg = ModelConfig(
        d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
        vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
        loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
        aux_ce_weight=0.10, attn_diff_gate=True,
    )
    m0 = AureliusZeroLM(cfg).cuda().bfloat16()
    opt0 = HybridMuonAdamW(m0, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, core_block_range=(2, 6))
    m0.train(); t0 = time.time(); s0 = 0
    while (time.time() - t0) < 180.0:
        i = (s0 * 16) % max(1, len(tr) - 16)
        b = tr[i : i + 16].cuda()
        opt0.zero_grad(); m0.forward_loss(b[:, :-1], b[:, 1:], eval_passes=3).backward(); opt0.step(); s0 += 1
    base_sd = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
    del m0, opt0; gc.collect(); torch.cuda.empty_cache()

    rows = []
    for p1_w in (0.25, 0.50, 0.75):
        torch.manual_seed(43)
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        m.load_state_dict(base_sd, strict=True); m.head.weight = m.emb.weight
        opt = HybridMuonAdamW(m, muon_lr=0.008, adam_lr=1.5e-4, adam_master="all", polar_express=True, normuon=True, core_block_range=(2, 6))
        m.train(); tb = time.time(); step = 0
        while (time.time() - tb) < 240.0:
            i = (step * 8) % max(1, len(tr) - 8)
            b = tr[i : i + 8].cuda()
            x, y = b[:, :-1], b[:, 1:]
            opt.zero_grad()
            l3 = forward_logits(m, x, n_passes=3).float()
            l1 = forward_logits(m, x, n_passes=1).float()
            ce3 = F.cross_entropy(l3.reshape(-1, cfg.vocab_size), y.reshape(-1))
            ce1 = F.cross_entropy(l1.reshape(-1, cfg.vocab_size), y.reshape(-1))
            kl_13 = F.kl_div(F.log_softmax(l1, dim=-1), F.softmax(l3.detach(), dim=-1), reduction="batchmean")
            loss = ce3 + p1_w * ce1 + 0.10 * kl_13
            loss.backward(); opt.step(); step += 1
        dt = time.time() - tb; m.eval()
        row = {"name": f"opd_p1w_{p1_w}", "p1_weight": p1_w, "steps_done": step, "elapsed_s": round(dt, 2)}
        with torch.no_grad():
            vb = val[:16].cuda()
            x_v, y_v = vb[:, :-1], vb[:, 1:]
            lg1 = forward_logits(m, x_v, n_passes=1).float()
            lg2 = forward_logits(m, x_v, n_passes=2).float()
            lg3 = forward_logits(m, x_v, n_passes=3).float()
            row["val_loss_p1"] = round(float(F.cross_entropy(lg1.reshape(-1, cfg.vocab_size), y_v.reshape(-1)).item()), 4)
            row["val_loss_p2"] = round(float(F.cross_entropy(lg2.reshape(-1, cfg.vocab_size), y_v.reshape(-1)).item()), 4)
            row["val_loss_p3"] = round(float(F.cross_entropy(lg3.reshape(-1, cfg.vocab_size), y_v.reshape(-1)).item()), 4)
            row["p1_p3_top1_agree"] = round(float((lg1.argmax(dim=-1) == lg3.argmax(dim=-1)).float().mean().item()), 4)
        print("STAGE_A:", json.dumps(row), flush=True)
        rows.append(row)
        del m, opt; gc.collect(); torch.cuda.empty_cache()
    out["stage_a_opd_anchor_sweep"] = rows
    save_progress(out)


def _apply_rot_2d(angle: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    xf = x.float()
    e, o = xf[..., 0::2], xf[..., 1::2]
    y = torch.empty_like(xf)
    y[..., 0::2] = e * c - o * s
    y[..., 1::2] = e * s + o * c
    return y.to(x.dtype)


_orig_gdn_fwd = tz.ChunkGDN.forward


def _spinor_gdn_fwd(self, x, cu_seqlens=None, doc_ids=None, pos_ids=None):
    if not getattr(self, "_spinor_enabled", False):
        return _orig_gdn_fwd(self, x, cu_seqlens=cu_seqlens, doc_ids=doc_ids, pos_ids=pos_ids)
    B, T, D = x.shape
    q_lin, k_lin, v_lin = self.q_proj(x), self.k_proj(x), self.v_proj(x)
    q = F.normalize(q_lin.view(B, T, self.nh, self.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
    k = F.normalize(k_lin.view(B, T, self.nh, self.hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
    v = v_lin.view(B, T, self.nh, self.hd).transpose(1, 2).float()
    z = self.z_proj(x).view(B, T, self.nh, self.hd).transpose(1, 2)
    g = -F.softplus(self.a_proj(x).float()).transpose(1, 2)
    beta = 2.0 * torch.sigmoid(self.b_proj(x).float()).transpose(1, 2)
    feat = F.silu(self.spinor_down(x))
    theta = math.pi * torch.tanh(self.spinor_gamma_t).float() * torch.tanh(self.spinor_theta_up(feat).float())
    psi = math.pi * torch.tanh(self.spinor_gamma_p).float() * torch.tanh(self.spinor_psi_up(feat).float())
    theta = theta.view(B, T, self.nh, self.hd // 2).transpose(1, 2).double()
    psi = psi.view(B, T, self.nh, self.hd // 2).transpose(1, 2).double()
    two_pi = 2.0 * math.pi
    phi = torch.remainder(torch.cumsum(theta, dim=2), two_pi).float()
    omega = torch.remainder(torch.cumsum(psi, dim=2), two_pi).float()
    omega_prev = F.pad(omega[:, :, :-1, :], (0, 0, 1, 0), value=0.0)
    k = _apply_rot_2d(-omega_prev, k)
    v = _apply_rot_2d(-phi, v)
    q = _apply_rot_2d(-omega, q)
    S = q.new_zeros((B, self.nh, self.hd, self.hd), dtype=torch.float32)
    outs = []
    eye = torch.eye(self.c_size, device=q.device, dtype=torch.float32)
    tril_m = torch.tril(torch.ones(self.c_size, self.c_size, device=q.device, dtype=torch.bool))
    s_tril = torch.tril(torch.ones(self.c_size, self.c_size, device=q.device, dtype=torch.bool), diagonal=-1)
    for ci in range((T + self.c_size - 1) // self.c_size):
        s, e = ci * self.c_size, min(T, (ci + 1) * self.c_size)
        c_len = e - s
        Q_c, K_c, V_c, g_c, b_c = q[:, :, s:e, :], k[:, :, s:e, :], v[:, :, s:e, :], g[:, :, s:e], beta[:, :, s:e]
        g_cum = torch.cumsum(g_c, dim=-1)
        d_mat = torch.exp((g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)) * tril_m[:c_len, :c_len]
        M = (torch.matmul(K_c, K_c.transpose(-1, -2)) * d_mat * b_c.unsqueeze(-1)).masked_fill(~s_tril[:c_len, :c_len], 0.0)
        rhs = torch.cat([b_c.unsqueeze(-1) * V_c, b_c.unsqueeze(-1) * torch.exp(g_cum).unsqueeze(-1) * K_c], dim=-1)
        sol = torch.linalg.solve_triangular(eye[:c_len, :c_len] + M, rhs, upper=False, unitriangular=True)
        V_new = sol[..., : self.hd] - torch.matmul(sol[..., self.hd :], S)
        q_s = torch.matmul(Q_c * torch.exp(g_cum).unsqueeze(-1), S)
        outs.append(q_s + torch.matmul(torch.matmul(Q_c, K_c.transpose(-1, -2)) * d_mat, V_new))
        exp_end = torch.exp(g_cum[..., -1:])
        S = exp_end.unsqueeze(-1) * S + torch.matmul(
            (K_c * torch.exp((g_cum[..., -1:] - g_cum).clamp(max=0.0)).unsqueeze(-1)).transpose(-1, -2),
            V_new,
        )
    y = _apply_rot_2d(phi, torch.cat(outs, dim=2))
    y = self.gn(y.transpose(1, 2).to(x.dtype)) * F.silu(z.transpose(1, 2))
    return self.o_proj(y.reshape(B, T, D)), x.new_zeros((), dtype=torch.float32)


def attach_spinor(model: AureliusZeroLM, device="cuda", dtype=torch.bfloat16):
    for blk in model.blocks:
        if not blk.is_attn:
            gdn = blk.mix
            gdn._spinor_enabled = True
            gdn.spinor_down = torch.nn.Linear(model.cfg.d, 32, bias=False).to(device=device, dtype=dtype)
            gdn.spinor_theta_up = torch.nn.Linear(32, gdn.nh * (gdn.hd // 2), bias=False).to(device=device, dtype=dtype)
            gdn.spinor_psi_up = torch.nn.Linear(32, gdn.nh * (gdn.hd // 2), bias=False).to(device=device, dtype=dtype)
            torch.nn.init.zeros_(gdn.spinor_theta_up.weight)
            torch.nn.init.zeros_(gdn.spinor_psi_up.weight)
            gdn.spinor_gamma_t = torch.nn.Parameter(torch.zeros(1, device=device, dtype=dtype))
            gdn.spinor_gamma_p = torch.nn.Parameter(torch.zeros(1, device=device, dtype=dtype))


def _s3_mul(a: int, b: int) -> int:
    # S_3 as (r, s) with id=0, r=1, r^2=2, s=3, rs=4, r^2s=5
    r1, f1 = a % 3, a // 3
    r2, f2 = b % 3, b // 3
    if f1 == 0:
        return ((r1 + r2) % 3) + 3 * f2
    return ((r1 - r2) % 3) + 3 * (1 - f2)


def eval_formal(use_spinor: bool, steps: int = 400, seq_len: int = 64) -> dict:
    res = {}
    for task in ("z3_mod3", "s3_word"):
        torch.manual_seed(7)
        n_cls = 3 if task == "z3_mod3" else 6
        cfg = ModelConfig(d=64, n_layers=2, n_heads=4, n_kv=2, n_experts=2, top_k=1, h_exp=32, vocab_size=3, seq_len=seq_len, chunk_size=16, use_xhc=False)
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        if use_spinor:
            attach_spinor(m)
        cls_head = torch.nn.Linear(64, n_cls).cuda().bfloat16()
        opt = torch.optim.AdamW(list(m.parameters()) + list(cls_head.parameters()), lr=2e-3)
        for _ in range(steps):
            inp = torch.randint(0, 3, (16, seq_len), device="cuda")
            tgt = torch.zeros_like(inp)
            if task == "z3_mod3":
                tgt = torch.cumsum(inp, dim=1) % 3
            else:
                inp_np = inp.cpu().numpy()
                tgt_np = np.zeros_like(inp_np)
                for bi in range(16):
                    st = 0
                    for ti in range(seq_len):
                        tok = int(inp_np[bi, ti])
                        op = 0 if tok == 0 else (1 if tok == 1 else 3)
                        st = _s3_mul(st, op)
                        tgt_np[bi, ti] = st
                tgt = torch.from_numpy(tgt_np).cuda()
            opt.zero_grad()
            h = m.emb(inp)
            for blk in m.blocks:
                h, _ = blk(h, pass_idx=0)
            loss = F.cross_entropy(cls_head(m.norm(h)).float().reshape(-1, n_cls), tgt.reshape(-1))
            loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            inp = torch.randint(0, 3, (32, seq_len), device="cuda")
            if task == "z3_mod3":
                tgt = torch.cumsum(inp, dim=1) % 3
            else:
                inp_np = inp.cpu().numpy()
                tgt_np = np.zeros_like(inp_np)
                for bi in range(32):
                    st = 0
                    for ti in range(seq_len):
                        tok = int(inp_np[bi, ti])
                        op = 0 if tok == 0 else (1 if tok == 1 else 3)
                        st = _s3_mul(st, op)
                        tgt_np[bi, ti] = st
                tgt = torch.from_numpy(tgt_np).cuda()
            h = m.emb(inp)
            for blk in m.blocks:
                h, _ = blk(h, pass_idx=0)
            acc = float((cls_head(m.norm(h)).argmax(dim=-1) == tgt).float().mean().item())
        res[f"{task}_acc"] = round(acc, 4)
        del m, cls_head, opt; gc.collect(); torch.cuda.empty_cache()
    return res


def run_stage_b_spinor_lr_scale(tr, val, out: dict):
    tz.ChunkGDN.forward = _spinor_gdn_fwd
    rows = []
    for name, use_spinor in [("std_gdn", False), ("spinor_gdn_01x_lr", True)]:
        formal = eval_formal(use_spinor=use_spinor, steps=400, seq_len=64)
        torch.manual_seed(42)
        cfg = ModelConfig(
            d=384, n_layers=8, n_heads=6, n_kv=2, n_experts=8, top_k=1, h_exp=192,
            vocab_size=32768, seq_len=256, chunk_size=32, use_xhc=True,
            loop_prelude=2, loop_core=4, loop_passes=2, shared_expert=True, doc_mask=True,
            aux_ce_weight=0.10, attn_diff_gate=True,
        )
        m = AureliusZeroLM(cfg).cuda().bfloat16()
        if use_spinor:
            attach_spinor(m)
        opt = HybridMuonAdamW(m, muon_lr=0.015, adam_lr=3e-4, adam_master="all", polar_express=True, normuon=True, core_block_range=(2, 6))
        if use_spinor:
            # Apply 0.1x rotor LR on spinor parameters
            spinor_ids = {id(p) for n, p in m.named_parameters() if "spinor_" in n}
            for pg in opt.adam.param_groups:
                keep_p, sp_p = [], []
                for p in pg["params"]:
                    (sp_p if id(p) in spinor_ids else keep_p).append(p)
                if sp_p:
                    pg["params"] = keep_p
                    opt.adam.add_param_group({"params": sp_p, "lr": pg["lr"] * 0.1, "weight_decay": 0.0})
        m.train(); t0 = time.time(); step = 0
        while (time.time() - t0) < 240.0:
            i = (step * 16) % max(1, len(tr) - 16)
            b = tr[i : i + 16].cuda()
            opt.zero_grad(); m.forward_loss(b[:, :-1], b[:, 1:], eval_passes=2).backward(); opt.step(); step += 1
        dt = time.time() - t0; m.eval()
        row = {"name": name, "steps_done": step, "elapsed_s": round(dt, 2), **formal}
        with torch.no_grad():
            vb = val[:16].cuda()
            for p in (1, 2, 3, 4):
                row[f"val_loss_p{p}"] = round(float(m.forward_loss(vb[:, :-1], vb[:, 1:], eval_passes=p).item()), 4)
        print("STAGE_B:", json.dumps(row), flush=True)
        rows.append(row)
        del m, opt; gc.collect(); torch.cuda.empty_cache()
    out["stage_b_spinor_lr_scale"] = rows
    save_progress(out)


def main():
    bins = sorted(Path("/kaggle/input").rglob("*.bin"))
    tr_arr = np.memmap([b for b in bins if "val" not in b.name.lower()][0], dtype=np.uint16, mode="r")
    n_tr = min(len(tr_arr) // 257, 12000)
    all_t = torch.from_numpy(np.array(tr_arr[: n_tr * 257], dtype=np.int64).reshape(n_tr, 257))
    tr, val = all_t[:-64], all_t[-64:]
    out = {"experiment": "foundry_chained_stage3_suite"}
    run_stage_a_opd_anchor_sweep(tr, val, out)
    run_stage_b_spinor_lr_scale(tr, val, out)


if __name__ == "__main__":
    main()
