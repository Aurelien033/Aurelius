#!/usr/bin/env python3
"""Direct Colab DiLoCo R1 runner using SSH/SCP over colab ssh --proxy-mode.
Supports 500M-token (10-shard) chained legs, VRAM-aware G4/A100/L4 profiles,
detached remote execution with 60s heartbeat polling, and incremental leg pulls."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

RUN_DIR = Path("/home/aurelien033/aurelius_zero/runs/stage2_v2_10b_loop2_xhc")
SHARDS_DIR = Path("/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3_stable")
TRAIN_PY = Path("/home/aurelien033/aurelius_zero/train_4b_a1b.py")
SSH_ID_PRIV = "/home/aurelien033/.ssh/id_ed25519"
SSH_ID_PUB = "/home/aurelien033/.ssh/id_ed25519.pub"

REMOTE_DRIVER = r'''import json, os, subprocess, sys, time
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import importlib.util
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 64
torch._dynamo.config.recompile_limit = 32

t0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "safetensors", "flash-linear-attention"], check=True)
cap = torch.cuda.get_device_capability(0)
vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
use_fp8 = False
if vram_gib >= 75.0:
    mbs, ga, use_act_ckpt, use_compile, use_offload, use_fp8_muon = "16", "2", False, True, False, False
elif vram_gib >= 50.0:
    mbs, ga, use_act_ckpt, use_compile, use_offload, use_fp8_muon = "8", "4", False, True, False, False
elif vram_gib >= 26.0:
    mbs, ga, use_act_ckpt, use_compile, use_offload, use_fp8_muon = "4", "8", True, True, False, True
else:
    mbs, ga, use_act_ckpt, use_compile, use_offload, use_fp8_muon = "1", "32", True, False, True, True
print(
    f"[diloco_remote] GPU={torch.cuda.get_device_name(0)} vram={vram_gib:.1f}GiB cap={cap} "
    f"fp8={use_fp8} act_ckpt={use_act_ckpt} compile={use_compile} cpu_offload={use_offload} mbs={mbs} ga={ga}",
    flush=True,
)
cmd = [
    sys.executable, "-u", "/content/train_4b_a1b.py",
    "--preset", "zero-4b-a1b-loop2",
    "--n-experts", "28", "--parent-experts", "23", "--top-k", "1", "--h-exp", "1024", "--shared-expert",
    "--micro-bs", mbs, "--grad-accum", ga,
    "--topk1-ste", "--grouped-moe", "--skip-expert-tau", "0.005",
    "--adam-master", "selective", "--doc-mask", "--decoupled-clip",
    "--qk-l2-clip-threshold", "23.7", "--gqa-log-scaling-alpha", "0.0", "--gqa-log-scaling-n-floor", "2048",
    "--manifold-muon-core-cap", "12.0", "--manifold-muon-retract-rate", "0.05",
    "--attn-head-gate", "--shared-token-gate", "--gate-lr-mult", "10.0", "--stream-attnres-only",
    "--mtp-weight", "0.0", "--aux-ce", "0.10", "--self-kd", "0.0",
    "--gdn-conv", "--gdn2-decoupled", "--engram-slots", "262144", "--engram-dim", "128",
    "--cautious", "--rms-vis-scale", "--xhc-break-sym",
    "--normuon", "--polar-express", "--muon-sr",
    "--ssbr-eta", "2e-3", "--ssbr-every", "10", "--adaptive-ssbr",
    "--expert-equinorm-wd", "0.05", "--attn-diff-gate", "--gdn-gate-thermostat", "1e-3",
    "--train-loop-passes", "1",
    "--lr-muon", "0.015", "--muon-momentum", "0.75", "--adam-beta1", "0.75", "--adam-beta2", "0.999",
    "--muon-wd", "0.005", "--adam-wd", "0.03", "--ns-steps", "__NS_STEPS__", "--router-bias-lr", "2e-4",
    "--shards-dir", "/content/shards",
    "--out-dir", "/content/diloco_out",
    "--init-from-safetensors", "/content/model.safetensors",
    "--steps", "__STEPS__", "--total-steps", "122072",
    "--lr-schedule", "wsd", "--warmup-steps", "25",
    "--val-every", "__VAL_EVERY__", "--ckpt-every", "__CKPT_EVERY__",
    "--rolling-ckpt", "--weights-only-ckpt",
]
if use_act_ckpt:
    cmd.append("--act-ckpt")
if use_compile:
    cmd.append("--compile")
if use_offload:
    cmd.append("--cpu-opt-offload")
if use_fp8_muon:
    cmd.append("--fp8-muon-state")
if use_fp8:
    cmd.append("--fp8")
if importlib.util.find_spec("liger_kernel") is not None:
    cmd.append("--liger-ce")
rc = subprocess.run(cmd).returncode
with open("/content/diloco_remote.done", "w") as f:
    json.dump({"rc": rc, "elapsed_s": round(time.time() - t0, 1)}, f)
print(f"[diloco_remote] DONE rc={rc} in {time.time() - t0:.1f}s", flush=True)
sys.exit(rc)
'''


def latest_ckpt():
    st = RUN_DIR / "ckpt_final" / "model.safetensors"
    if st.exists():
        return st
    ckpts = sorted(RUN_DIR.glob("ckpt_step_*"), key=lambda p: int(p.name.split("_")[-1]))
    for p in reversed(ckpts):
        st = p / "model.safetensors"
        if st.exists():
            return st
    up_st = RUN_DIR / "stage1_upcycled_4b_28exp" / "model.safetensors"
    assert up_st.exists(), f"No Stage-2 model.safetensors found in {RUN_DIR}"
    return up_st


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_branch_safetensors(base_path: Path, branch_path: Path):
    import torch
    from safetensors import safe_open

    max_delta = 0.0
    with safe_open(str(base_path), framework="pt", device="cpu") as fb, safe_open(str(branch_path), framework="pt", device="cpu") as fr:
        b_map = {k.replace("._orig_mod.", "."): k for k in fb.keys()}
        r_map = {k.replace("._orig_mod.", "."): k for k in fr.keys()}
        kb, kr = set(b_map.keys()), set(r_map.keys())
        assert kb == kr, f"Key mismatch: missing={len(kb - kr)} extra={len(kr - kb)}"
        for ck in sorted(kb):
            tb, tr = fb.get_tensor(b_map[ck]), fr.get_tensor(r_map[ck])
            assert tb.shape == tr.shape, f"Shape mismatch on {ck}: {tb.shape} vs {tr.shape}"
            if tr.is_floating_point():
                if ck.endswith(".split_cut"):
                    fin_b = torch.isfinite(tb)
                    assert torch.isfinite(tr[fin_b]).all(), f"Non-finite split_cut slot in branch where base was finite: {ck}"
                    fin_both = torch.isfinite(tr) & fin_b
                    d = float((tr[fin_both].float() - tb[fin_both].float()).abs().max().item()) if fin_both.any() else 0.0
                else:
                    assert torch.isfinite(tr).all(), f"Non-finite tensor in branch: {ck}"
                    d = float((tr.float() - tb.float()).abs().max().item())
                if d > max_delta:
                    max_delta = d
    assert max_delta > 0.0, "Branch checkpoint has zero delta vs base"
    return max_delta


def run_cli(cli_bin, args, check=True, timeout=None):
    cmd = [cli_bin, *args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r


def scp_transfer(cli_bin, sess, src, dst, timeout=3600, retries=2):
    proxy = f"{cli_bin} ssh -i {SSH_ID_PUB} --proxy-mode -s {sess}"
    cmd = [
        "scp", "-q",
        "-i", SSH_ID_PRIV,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "BatchMode=yes",
        "-o", f"ProxyCommand={proxy}",
        src, dst,
    ]
    last_err = None
    for attempt in range(1, retries + 2):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode == 0:
            return
        last_err = f"scp attempt {attempt} failed ({r.returncode}): {r.stdout}\n{r.stderr}"
        print(f"[diloco] {last_err.strip()[:300]}", flush=True)
        time.sleep(5)
    raise RuntimeError(last_err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accts", default="2,1")
    ap.add_argument("--gpus", default="G4,A100")
    ap.add_argument("--max-rounds", type=int, default=12)
    ap.add_argument("--sleep-s", type=int, default=180)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--ns-steps", type=int, default=4)
    ap.add_argument("--poll-s", type=int, default=60)
    ap.add_argument("--shard-range", default="20:30")
    ap.add_argument("--shards", default=None)
    ap.add_argument("--out-dir", default="/home/aurelien033/aurelius_zero/diloco_branches/r1_colab")
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    accts = [a.strip() for a in args.accts.split(",") if a.strip()]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip() and g.strip().upper() != "H100"]
    if args.shards:
        shard_names = [s.strip() for s in args.shards.split(",") if s.strip()]
    else:
        lo, hi = [int(x) for x in args.shard_range.split(":")]
        shard_names = [f"train_{i:04d}.bin" for i in range(lo, hi)]
    for a in accts:
        cli = os.path.expanduser(f"~/.local/bin/colab{a}")
        assert os.path.exists(cli), f"Missing {cli}"

    assert os.path.exists(SSH_ID_PRIV), f"Missing {SSH_ID_PRIV}"
    assert os.path.exists(SSH_ID_PUB), f"Missing {SSH_ID_PUB}"
    ckpt_st = Path(args.init_ckpt) if args.init_ckpt else latest_ckpt()
    shards = [SHARDS_DIR / s for s in shard_names] + [SHARDS_DIR / "val_0000.bin"]
    for sp in shards:
        assert sp.exists(), f"Missing {sp}"
    assert TRAIN_PY.exists(), f"Missing {TRAIN_PY}"

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "transport": "ssh_scp_proxy",
            "accts": accts,
            "gpus": gpus,
            "ckpt_st": str(ckpt_st),
            "shards": [s.name for s in shards],
            "steps": args.steps,
            "ckpt_every": args.ckpt_every,
            "val_every": args.val_every,
            "ns_steps": args.ns_steps,
            "poll_s": args.poll_s,
            "out_dir": args.out_dir,
        }, indent=2))
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_full = json.loads((SHARDS_DIR / "manifest.json").read_text())
    keep = {s.name for s in shards}
    slim_manifest = dict(manifest_full)
    slim_manifest["shards"] = [s for s in manifest_full["shards"] if s["file"] in keep]

    sess = cli_bin = acct_used = gpu_used = None
    try:
        for rnd in range(1, args.max_rounds + 1):
            for acct in accts:
                cand_cli = os.path.expanduser(f"~/.local/bin/colab{acct}")
                for gpu in gpus:
                    cand_sess = f"aur-diloco-r1-a{acct}-{gpu.lower()}-{int(time.time())}"
                    print(f"[diloco] Round {rnd}/{args.max_rounds}: trying colab{acct} new --gpu {gpu} -s {cand_sess}...", flush=True)
                    try:
                        r = run_cli(cand_cli, ["new", "--gpu", gpu, "-s", cand_sess], check=False, timeout=180)
                    except subprocess.TimeoutExpired:
                        print(f"[diloco] colab{acct} {gpu} alloc timed out after 120s; cleaning up...", flush=True)
                        run_cli(cand_cli, ["stop", "-s", cand_sess], check=False, timeout=60)
                        continue
                    if r.returncode == 0:
                        sess, cli_bin, acct_used, gpu_used = cand_sess, cand_cli, acct, gpu
                        break
                    print(f"[diloco] colab{acct} {gpu} alloc failed: {(r.stdout + r.stderr).strip()[:250]}", flush=True)
                    run_cli(cand_cli, ["stop", "-s", cand_sess], check=False, timeout=30)
                if gpu_used:
                    break
            if gpu_used:
                break
            if rnd < args.max_rounds:
                print(f"[diloco] {gpus} unavailable on accts {accts}; sleeping {args.sleep_s}s before retry...", flush=True)
                time.sleep(args.sleep_s)
        if not gpu_used:
            raise RuntimeError(f"Allocation failed for {gpus} on accts {accts} across {args.max_rounds} rounds")

        print(f"[diloco] Allocated colab{acct_used} {gpu_used} session {sess}; preparing /content/shards via SSH...", flush=True)
        run_cli(cli_bin, ["ssh", "-i", SSH_ID_PUB, "-s", sess, "--", "mkdir -p /content/shards"], timeout=120)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            man_p = td_p / "manifest.json"
            man_p.write_text(json.dumps(slim_manifest, indent=2))
            drv_p = td_p / "run_diloco_remote.py"
            drv_txt = (
                REMOTE_DRIVER
                .replace("__STEPS__", str(args.steps))
                .replace("__CKPT_EVERY__", str(args.ckpt_every))
                .replace("__VAL_EVERY__", str(args.val_every))
                .replace("__NS_STEPS__", str(args.ns_steps))
            )
            drv_p.write_text(drv_txt)

            uploads = [
                (TRAIN_PY, "/content/train_4b_a1b.py"),
                (drv_p, "/content/run_diloco_remote.py"),
                (man_p, "/content/shards/manifest.json"),
            ] + [(sp, f"/content/shards/{sp.name}") for sp in shards] + [(ckpt_st, "/content/model.safetensors")]
            for lp, rp in uploads:
                print(f"[diloco] SCP upload {lp.name} ({lp.stat().st_size / 1e6:.1f} MB) -> {rp}", flush=True)
                scp_transfer(cli_bin, sess, str(lp), f"root@colab:{rp}", timeout=3600)

        print("[diloco] Launching detached remote training via SSH...", flush=True)
        t0 = time.time()
        run_cli(
            cli_bin,
            ["ssh", "-i", SSH_ID_PUB, "-s", sess, "--", "nohup python3 -u /content/run_diloco_remote.py > /content/diloco_train.log 2>&1 < /dev/null & echo $! > /content/diloco.pid"],
            timeout=120,
        )

        branch_st = out_dir / "model.safetensors"
        metrics_p = out_dir / "train_metrics.jsonl"
        last_pulled_step = 0
        blips = 0
        done_rc = None

        while True:
            time.sleep(args.poll_s)
            poll_cmd = (
                "cat /content/diloco_remote.done 2>/dev/null || echo ''; "
                "echo '---META---'; cat /content/diloco_out/ckpt_latest/meta.json 2>/dev/null || echo ''; "
                "echo '---TAIL---'; tail -n 1 /content/diloco_out/train_metrics.jsonl 2>/dev/null || tail -n 3 /content/diloco_train.log 2>/dev/null || echo ''"
            )
            try:
                rp = run_cli(cli_bin, ["ssh", "-i", SSH_ID_PUB, "-s", sess, "--", poll_cmd], check=True, timeout=60)
                blips = 0
            except Exception as e:
                blips += 1
                print(f"[diloco] Poll blip {blips}/5: {str(e)[:180]}", flush=True)
                if blips >= 5:
                    if last_pulled_step > 0 and branch_st.exists():
                        print(f"[diloco] Session lost after saving step {last_pulled_step}; finalizing partial receipt.", flush=True)
                        break
                    raise RuntimeError("Lost Colab session before any rolling checkpoint was saved")
                continue

            out_s = rp.stdout
            done_part, rest = out_s.split("---META---", 1)
            meta_part, tail_part = rest.split("---TAIL---", 1)
            if tail_part.strip():
                print(f"[diloco] {tail_part.strip().splitlines()[-1]}", flush=True)

            if meta_part.strip().startswith("{"):
                try:
                    meta = json.loads(meta_part.strip())
                    st_step = int(meta.get("step", 0))
                    if st_step > last_pulled_step:
                        print(f"[diloco] Pulling rolling checkpoint step {st_step}...", flush=True)
                        tmp_st = out_dir / "model.safetensors.tmp"
                        scp_transfer(cli_bin, sess, "root@colab:/content/diloco_out/ckpt_latest/model.safetensors", str(tmp_st), timeout=3600)
                        os.replace(tmp_st, branch_st)
                        scp_transfer(cli_bin, sess, "root@colab:/content/diloco_out/train_metrics.jsonl", str(metrics_p), timeout=120)
                        last_pulled_step = st_step
                except Exception as pe:
                    print(f"[diloco] Rolling pull warning: {pe}", flush=True)

            if done_part.strip().startswith("{"):
                done_rc = json.loads(done_part.strip()).get("rc", 0)
                break

        if done_rc == 0:
            print("[diloco] Training finished cleanly; SCP downloading ckpt_final & metrics...", flush=True)
            tmp_st = out_dir / "model.safetensors.tmp"
            scp_transfer(cli_bin, sess, "root@colab:/content/diloco_out/ckpt_final/model.safetensors", str(tmp_st), timeout=3600)
            os.replace(tmp_st, branch_st)
            scp_transfer(cli_bin, sess, "root@colab:/content/diloco_out/train_metrics.jsonl", str(metrics_p), timeout=120)
        elif done_rc is not None:
            raise RuntimeError(f"Remote training exited with rc={done_rc}")

        base_sha = sha256_file(ckpt_st)
        branch_sha = sha256_file(branch_st)
        max_delta = verify_branch_safetensors(ckpt_st, branch_st)
        rows = [json.loads(l) for l in metrics_p.read_text().splitlines() if l.strip()] if metrics_p.exists() else []
        rec = {
            "complete": done_rc == 0,
            "partial_leg": done_rc is None,
            "acct": acct_used,
            "gpu": gpu_used,
            "base_ckpt": str(ckpt_st),
            "base_sha256": base_sha,
            "branch_ckpt": str(branch_st),
            "branch_sha256": branch_sha,
            "max_param_delta": round(max_delta, 6),
            "merge_ready": True,
            "steps": len(rows),
            "final_loss": rows[-1].get("loss") if rows else None,
            "val_losses": [x["val_loss"] for x in rows if x.get("val_loss") is not None],
            "elapsed_s": round(time.time() - t0, 2),
        }
        (out_dir / "diloco_r1_receipt.json").write_text(json.dumps(rec, indent=2))
        print("[diloco] COMPLETE:", json.dumps(rec), flush=True)
    finally:
        if sess and cli_bin:
            print(f"[diloco] Stopping session {sess}...", flush=True)
            run_cli(cli_bin, ["stop", "-s", sess], check=False, timeout=120)


if __name__ == "__main__":
    main()
