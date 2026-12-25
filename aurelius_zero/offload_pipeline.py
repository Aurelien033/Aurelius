#!/usr/bin/env python3
"""24/7 Multi-Fleet Offload & Credit-Aware Colab GPU Feeder Pipeline."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASE_DIR = Path("/home/aurelien033/aurelius_zero")
QUEUE_PATH = BASE_DIR / "offload_queue.json"
RUNS_DIR = BASE_DIR / "runs" / "offload_pipeline"
STATE_PATH = RUNS_DIR / "state.json"
LOGS_DIR = RUNS_DIR / "logs"
REPORTS_DIR = Path("/home/aurelien033/Aurelius/docs/reports")
LOCK_PATH = Path("/tmp/aurelius_offload_pipeline.lock")

KAGGLE_BIN = "/home/aurelien033/.venvs/q35/bin/kaggle"
PY_BIN = "/home/aurelien033/.venvs/q35/bin/python"
HF_TOKEN_PATH = Path("/home/aurelien033/.cache/huggingface/token")

KAGGLE_ACCTS = {
    "acct2": {
        "user": "aurelius32",
        "token_path": Path("/home/aurelien033/.kaggle_aurelius32/access_token"),
        "dataset": "aurelius32/aurelius-zero-shards-500m",
    },
    "acct1": {
        "user": "christienantonio",
        "token_path": Path("/home/aurelien033/.kaggle/access_token"),
        "dataset": "christienantonio/aurelius-zero-shards-350m-a1",
    },
}

COLAB_ACCTS = {
    "1": {"bin": "/home/aurelien033/.local/bin/colab1"},
    "2": {"bin": "/home/aurelien033/.local/bin/colab2"},
}


def load_json(path: Path, default: dict) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return default


def save_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kaggle_env(acct_key: str) -> dict[str, str]:
    tok = KAGGLE_ACCTS[acct_key]["token_path"].read_text().strip()
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = tok
    return env


def parse_colab_usage(acct_key: str) -> tuple[float, int]:
    try:
        r = subprocess.run([COLAB_ACCTS[acct_key]["bin"], "usage"], capture_output=True, text=True, timeout=15)
        txt = r.stdout + "\n" + r.stderr
        m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", txt)
        m_asg = re.search(r"Active assignments:\s*([0-9]+)", txt)
        bal = float(m_bal.group(1)) if m_bal else 0.0
        asg = int(m_asg.group(1)) if m_asg else 0
        return bal, asg
    except Exception:
        return 0.0, 1


def reconcile_kaggle(queue: dict, state: dict, dry_run: bool) -> None:
    now = time.time()
    cfg = queue["config"]
    k_jobs = state.setdefault("kaggle_jobs", {})
    k_accts = state.setdefault("kaggle_accts", {})

    # 1. Poll running Kaggle jobs
    for jid, jinfo in list(k_jobs.items()):
        if jinfo.get("status") != "running":
            continue
        acct = jinfo["acct"]
        kref = jinfo["ref"]
        try:
            r = subprocess.run([KAGGLE_BIN, "kernels", "status", kref], env=kaggle_env(acct), capture_output=True, text=True, timeout=30)
            out = r.stdout + "\n" + r.stderr
        except Exception as e:
            out = f"STATUS_POLL_ERR: {e}"
        if "COMPLETE" in out:
            out_dir = Path(f"/tmp/{jid}_out")
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.run([KAGGLE_BIN, "kernels", "output", kref, "-p", str(out_dir)], env=kaggle_env(acct), capture_output=True, text=True, timeout=60)
            except Exception:
                pass
            res_f = out_dir / "results.json"
            if not res_f.exists():
                res_f = out_dir / "result.json"
            if res_f.exists():
                REPORTS_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy2(res_f, REPORTS_DIR / f"{jid}.json")
            jinfo["status"] = "completed"
            jinfo["finished_at"] = now
        elif "ERROR" in out or "CANCEL_ACKNOWLEDGED" in out:
            out_dir = Path(f"/tmp/{jid}_out")
            out_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run([KAGGLE_BIN, "kernels", "output", kref, "-p", str(out_dir)], env=kaggle_env(acct), capture_output=True, text=True, timeout=60)
            logs = sorted(out_dir.glob("*.log"))
            tail = logs[0].read_text(errors="replace").splitlines()[-20:] if logs else [out.strip()]
            k_retries = state.setdefault("kaggle_retries", {})
            n_try = int(k_retries.get(jid, 0)) + 1
            max_k_retries = int(cfg.get("kaggle_max_retries", 2))
            if n_try <= max_k_retries:
                k_retries[jid] = n_try
                state.setdefault("kaggle_retry_after", {})[jid] = now + 600
                state.setdefault("kaggle_last_error", {})[jid] = tail
                del k_jobs[jid]
            else:
                jinfo["status"] = "failed"
                jinfo["finished_at"] = now
                jinfo["error_tail"] = tail

    # 2. Dispatch pending Kaggle jobs (balance by fewest active/completed jobs)
    acct_order = sorted(
        ("acct1", "acct2"),
        key=lambda a: sum(1 for j in k_jobs.values() if j.get("acct") == a and j.get("status") in ("running", "completed")),
    )
    for acct in acct_order:
        ainfo = k_accts.setdefault(acct, {})
        if now < float(ainfo.get("quota_exhausted_until", 0.0)):
            continue
        active = sum(1 for j in k_jobs.values() if j.get("status") == "running" and j.get("acct") == acct)
        while active < int(cfg["kaggle_max_concurrent_per_acct"]):
            k_ra = state.get("kaggle_retry_after", {})
            pending = [j for j in queue["kaggle_gpu"] if j["id"] not in k_jobs and now >= float(k_ra.get(j["id"], 0.0))]
            if not pending:
                break
            job = pending[0]
            jid = job["id"]
            if dry_run:
                print(f"[dry-run] Would push Kaggle {jid} to {acct}")
                break
            user = KAGGLE_ACCTS[acct]["user"]
            kref = f"{user}/{job['slug']}"
            with tempfile.TemporaryDirectory(prefix=f"kpush_{jid}_") as td:
                td_p = Path(td)
                src_py = Path(job["script"])
                shutil.copy2(src_py, td_p / src_py.name)
                meta = {
                    "id": kref,
                    "title": job["slug"],
                    "code_file": src_py.name,
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_tpu": False,
                    "enable_internet": True,
                    "dataset_sources": [KAGGLE_ACCTS[acct]["dataset"]],
                    "competition_sources": [],
                    "kernel_sources": [],
                    "model_sources": [],
                }
                (td_p / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
                try:
                    pr = subprocess.run([KAGGLE_BIN, "kernels", "push", "-p", str(td_p)], env=kaggle_env(acct), capture_output=True, text=True, timeout=60)
                    pout = pr.stdout + "\n" + pr.stderr
                    prc = pr.returncode
                except Exception as e:
                    pout = f"PUSH_ERR: {e}"
                    prc = 1
                if "Maximum weekly GPU quota" in pout or "quota" in pout.lower():
                    ainfo["quota_exhausted_until"] = now + float(cfg["kaggle_quota_cooldown_s"])
                    break
                if prc != 0:
                    k_jobs[jid] = {"status": "failed", "acct": acct, "ref": kref, "error_tail": pout.splitlines()[-10:]}
                    break
                k_jobs[jid] = {"status": "running", "acct": acct, "ref": kref, "started_at": now}
                active += 1


def reconcile_colab(queue: dict, state: dict, dry_run: bool) -> None:
    now = time.time()
    cfg = queue["config"]
    c_jobs = state.setdefault("colab_jobs", {})
    c_accts = state.setdefault("colab_accts", {})

    # 1. Reconcile running Colab jobs
    for jid, jinfo in list(c_jobs.items()):
        if jinfo.get("status") != "running":
            continue
        if pid_alive(jinfo.get("pid")):
            continue
        log_p = Path(jinfo["log_path"])
        txt = log_p.read_text(errors="replace") if log_p.exists() else ""
        res_line = [ln for ln in txt.splitlines() if ln.startswith("RESULT_JSON:")]
        payload = json.loads(res_line[-1].split("RESULT_JSON:", 1)[1]) if res_line else None
        if payload is not None and int(payload.get("rc", 0)) == 0 and "Allocation failed" not in txt:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            (REPORTS_DIR / f"{jid}.json").write_text(json.dumps(payload, indent=2) + "\n")
            jinfo["status"] = "completed"
            jinfo["finished_at"] = now
            if jinfo.get("mode") == "gpu":
                c_accts.setdefault(jinfo["acct"], {})["gpu_fail_streak"] = 0
                c_accts[jinfo["acct"]]["gpu_backoff_until"] = 0.0
        elif any(k in txt for k in ("HTTP 503", "capacity", "Backend rejected", "timed out", "TimeoutError", "ConnectionClosed", "Runtime disconnected", "broken pipe", "Allocation failed")) and not any(oom in txt for oom in ("OutOfMemoryError", "CUDA out of memory")):
            c_accts_acct = c_accts.setdefault(jinfo["acct"], {})
            t_fails = state.setdefault("colab_transient_failures", {})
            t_fails[jid] = int(t_fails.get(jid, 0)) + 1
            if jinfo.get("mode") == "tpu":
                has_t4 = any(j["id"] not in c_jobs for j in queue.get("colab_free_t4", []))
                if has_t4:
                    c_accts_acct["prefer_t4_until"] = now + 1800.0
                    c_accts_acct["cooldown_until"] = now
                else:
                    c_accts_acct["prefer_t4_until"] = 0.0
                    c_accts_acct["cooldown_until"] = now + float(cfg.get("colab_503_cooldown_s", 300))
                c_accts_acct["next_tpu"] = "V5E1"
            else:
                c_accts_acct["prefer_t4_until"] = 0.0
                c_accts_acct["cooldown_until"] = now + float(cfg["colab_503_cooldown_s"])
                if jinfo.get("mode") == "gpu":
                    streak = int(c_accts_acct.get("gpu_fail_streak", 0)) + 1
                    c_accts_acct["gpu_fail_streak"] = streak
                    if streak >= 2:
                        gpu_bo = min(7200.0, 900.0 * (2 ** (streak - 2)))
                        c_accts_acct["gpu_backoff_until"] = now + gpu_bo
            del c_jobs[jid]  # Re-queue as pending with transient counter tracked
        else:
            c_retries = state.setdefault("colab_retries", {})
            n_try = int(c_retries.get(jid, 0)) + 1
            max_retries = int(cfg.get("max_retries", 3))
            backoffs = cfg.get("retry_backoff_s", [300, 900, 1800])
            if n_try <= max_retries:
                c_retries[jid] = n_try
                bo = float(backoffs[min(n_try - 1, len(backoffs) - 1)])
                state.setdefault("colab_retry_after", {})[jid] = now + bo
                state.setdefault("colab_last_error", {})[jid] = txt.splitlines()[-15:]
                del c_jobs[jid]
            else:
                jinfo["status"] = "failed"
                jinfo["finished_at"] = now
                jinfo["error_tail"] = txt.splitlines()[-15:]

    # 2. Query usage & dispatch
    hf_tok = HF_TOKEN_PATH.read_text().strip() if HF_TOKEN_PATH.exists() else ""
    for acct in ("1", "2"):
        bal, asg = parse_colab_usage(acct)
        ainfo = c_accts.setdefault(acct, {})
        ainfo["balance_cu"] = bal
        ainfo["active_assignments"] = asg
        ainfo["checked_at"] = now

        if asg > 0 or now < float(ainfo.get("cooldown_until", 0.0)):
            continue
        if any(j.get("status") == "running" and j.get("acct") == acct for j in c_jobs.values()):
            continue

        # Credit-aware upgrade: GPU training when balance >= min_gpu_cu and GPU circuit breaker is closed
        if bal >= float(cfg["min_gpu_cu"]) and now >= float(ainfo.get("gpu_backoff_until", 0.0)):
            pending_gpu = [
                j for j in queue["colab_gpu"]
                if j["id"] not in c_jobs
                and (not j.get("chain_from") or c_jobs.get(j["chain_from"], {}).get("status") == "completed")
            ]
            if pending_gpu:
                job = pending_gpu[0]
                jid = job["id"]
                if dry_run:
                    print(f"[dry-run] Would launch Colab GPU {jid} on colab{acct} (bal={bal})")
                    continue
                LOGS_DIR.mkdir(parents=True, exist_ok=True)
                log_p = LOGS_DIR / f"{jid}.log"
                cmd = [
                    PY_BIN, "-u", str(BASE_DIR / "run_colab_gpu_train.py"),
                    "--job-id", jid, "--acct", acct, "--gpus", job["gpus"],
                    "--shard-start", str(job["shard_start"]), "--shard-end", str(job["shard_end"]),
                    "--steps", str(job.get("steps", 400)),
                ] + (["--chain-from", job["chain_from"]] if job.get("chain_from") else [])
                with open(log_p, "w") as lf:
                    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                c_jobs[jid] = {"status": "running", "mode": "gpu", "acct": acct, "pid": proc.pid, "log_path": str(log_p), "started_at": now}
                continue

        # Free-tier dual-pool fallback: if V5E1 hit 503 recently, try free T4 PyTorch GPU job
        c_ra = state.get("colab_retry_after", {})
        if now < float(ainfo.get("prefer_t4_until", 0.0)):
            pending_t4 = [j for j in queue.get("colab_free_t4", []) if j["id"] not in c_jobs and now >= float(c_ra.get(j["id"], 0.0))]
            pref_t4 = [j for j in pending_t4 if j.get("preferred_acct") == acct]
            t4_job = pref_t4[0] if pref_t4 else (pending_t4[0] if pending_t4 else None)
            if t4_job:
                jid = t4_job["id"]
                if dry_run:
                    print(f"[dry-run] Would launch Colab free T4 {jid} on colab{acct}")
                    continue
                LOGS_DIR.mkdir(parents=True, exist_ok=True)
                log_p = LOGS_DIR / f"{jid}.log"
                cmd = [COLAB_ACCTS[acct]["bin"], "run", "--gpu", "T4", "--timeout", "3600"]
                if hf_tok:
                    cmd.extend(["--env", f"HF_TOKEN={hf_tok}"])
                cmd.append(t4_job["script"])
                with open(log_p, "w") as lf:
                    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                c_jobs[jid] = {"status": "running", "mode": "t4", "acct": acct, "pid": proc.pid, "log_path": str(log_p), "started_at": now}
                continue

        # Free-tier TPU v5e-1 backlog
        pending_tpu = [j for j in queue["colab_tpu"] if j["id"] not in c_jobs and now >= float(c_ra.get(j["id"], 0.0))]
        # Prefer matching preferred_acct first if available
        pref = [j for j in pending_tpu if j.get("preferred_acct") == acct]
        job = pref[0] if pref else (pending_tpu[0] if pending_tpu else None)
        if job:
            jid = job["id"]
            if dry_run:
                print(f"[dry-run] Would launch Colab TPU {jid} on colab{acct}")
                continue
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            log_p = LOGS_DIR / f"{jid}.log"
            tpu_variant = c_accts.setdefault(acct, {}).get("next_tpu", "V5E1")
            if not tpu_variant or tpu_variant == "V6E1":
                tpu_variant = "V5E1"
                c_accts[acct]["next_tpu"] = "V5E1"
            cmd = [
                COLAB_ACCTS[acct]["bin"], "run", "--tpu", tpu_variant, "--timeout", "3600",
            ]
            if hf_tok:
                cmd.extend(["--env", f"HF_TOKEN={hf_tok}"])
            if job.get("script") == "colab_tpu_lora_diloco.py":
                cmd.extend([
                    str(BASE_DIR / "colab_tpu_lora_diloco.py"),
                    "--job-id", jid,
                    "--shard-start", str(job.get("shard_start", 0)),
                    "--shard-end", str(job.get("shard_end", 4)),
                ])
            else:
                cmd.extend([
                    str(BASE_DIR / "colab_tpu_foundry.py"),
                    "--suite", job["suite"], "--job-id", jid, "--budget-s", str(job.get("budget_s", 540)),
                ])
                if job.get("max_steps") is not None:
                    cmd.extend(["--max-steps", str(job["max_steps"])])
            with open(log_p, "w") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            c_jobs[jid] = {"status": "running", "mode": "tpu", "acct": acct, "tpu": tpu_variant, "pid": proc.pid, "log_path": str(log_p), "started_at": now}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    queue = load_json(QUEUE_PATH, {})
    state = load_json(STATE_PATH, {})
    if args.status:
        print(json.dumps({"state": state, "queue_counts": {k: len(queue.get(k, [])) for k in ("kaggle_gpu", "colab_tpu", "colab_gpu")}}, indent=2))
        return

    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reconcile_kaggle(queue, state, args.dry_run)
        reconcile_colab(queue, state, args.dry_run)
        if not args.dry_run:
            save_json_atomic(STATE_PATH, state)


if __name__ == "__main__":
    main()
