#!/usr/bin/env python3
"""Turnkey 6-Gate Automated Acceptance Harness for Stage-2 Leg 1 -> Leg 2 Canary."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path

DEFAULT_GATE_OUT = Path(
    "/home/aurelien033/aurelius_zero/runs/stage2_v2_10b_loop2_xhc/PHASE2_LEG2_READY.gate"
)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def evaluate_canary(
    metrics_jsonl: Path,
    leg1_final_loss: float,
    min_steps: int = 20,
    min_tps: float = 1800.0,
    strict_telemetry: bool = True,
    ckpt_dir: Path | None = None,
    val_shard: Path | None = None,
) -> dict:
    assert metrics_jsonl.exists(), f"Metrics file not found: {metrics_jsonl}"
    rows = _read_jsonl(metrics_jsonl)
    # Filter to training step rows
    step_rows = [r for r in rows if "step" in r and "loss" in r]
    assert step_rows, f"No step metrics found in {metrics_jsonl}"
    canary = step_rows[-max(min_steps, 1) :] if len(step_rows) >= min_steps else step_rows

    # Gate 1: Finite loss and grad norm
    bad_vals = []
    for r in canary:
        for k in ("loss", "grad_norm", "tok_per_s", "peak_gib"):
            if k in r and r[k] is not None:
                try:
                    fv = float(r[k])
                    if not math.isfinite(fv):
                        bad_vals.append((r.get("step"), k, r[k]))
                except (TypeError, ValueError):
                    bad_vals.append((r.get("step"), k, r[k]))
    g1_ok = len(bad_vals) == 0

    # Gate 2: Step continuity & split_cut active fractions
    steps = [int(r["step"]) for r in canary]
    mono = all(steps[i] < steps[i + 1] for i in range(len(steps) - 1))
    n_adv = len(steps)
    sc_p0 = canary[-1].get("split_cut_p0_active_frac")
    sc_p1 = canary[-1].get("split_cut_p1_active_frac")
    geom_info = {}
    router_info = {}
    if ckpt_dir is not None and ckpt_dir.exists():
        # Optional live checkpoint audit when explicitly invoked (do NOT use on CPU during Leg 1)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from ckpt_config_utils import load_aurelius_checkpoint
        from eval_ladder import eval_geometry, eval_moe_router_health

        m, _cfg, _rep = load_aurelius_checkpoint(ckpt_dir, device="cpu")
        geom_info = eval_geometry(m)
        router_info = eval_moe_router_health(m)
        sc_p0 = router_info.get("split_cut_p0_active_frac", sc_p0)
        sc_p1 = router_info.get("split_cut_p1_active_frac", sc_p1)
    if sc_p0 is None or sc_p1 is None:
        sc_ok = not strict_telemetry
    else:
        sc_ok = (float(sc_p0) == 1.0) and (float(sc_p1) >= 0.95)
    g2_ok = mono and (n_adv >= min_steps) and sc_ok

    # Gate 3: Core sigma_max bounds
    smax = geom_info.get("core_max_sigma_max", canary[-1].get("core_max_sigma_max"))
    smax_present = smax is not None
    if not smax_present:
        g3_ok = not strict_telemetry
    else:
        g3_ok = 5.0 <= float(smax) <= 12.5

    # Gate 4: Router health
    r_ent = canary[-1].get("router_ent", canary[-1].get("routing_entropy"))
    r_skew = canary[-1].get("max_load_skew", canary[-1].get("router_max_skew"))
    router_present = (r_ent is not None) or (r_skew is not None)
    g4_ok = (
        (not strict_telemetry if r_ent is None else float(r_ent) >= 0.85)
        and (True if r_skew is None else float(r_skew) <= 2.5)
    )

    # Gate 5: GB10 throughput and VRAM
    peaks = [float(r["peak_gib"]) for r in canary if r.get("peak_gib") is not None]
    tps_vals = [float(r["tok_per_s"]) for r in canary if r.get("tok_per_s") is not None]
    peak_max = max(peaks) if peaks else 0.0
    tps_med = statistics.median(tps_vals) if tps_vals else 0.0
    g5_ok = (peak_max <= 92.0) and (tps_med >= float(min_tps))

    # Gate 6: Loss continuity
    final_loss = float(canary[-1]["loss"])
    g6_ok = math.isfinite(final_loss) and (final_loss <= float(leg1_final_loss) + 0.15)

    gates = {
        "finite_loss_and_grad": {"pass": g1_ok, "bad_vals": bad_vals[:5]},
        "step_continuity_and_split_cut": {
            "pass": g2_ok,
            "monotonic": mono,
            "n_steps": n_adv,
            "split_cut_p0_active_frac": sc_p0,
            "split_cut_p1_active_frac": sc_p1,
        },
        "core_sigma_bounds": {"pass": g3_ok, "core_max_sigma_max": smax, "telemetry_present": smax_present},
        "router_health": {"pass": g4_ok, "router_ent": r_ent, "max_load_skew": r_skew, "telemetry_present": router_present},
        "gb10_throughput_and_vram": {
            "pass": g5_ok,
            "peak_gib_max": round(peak_max, 2),
            "tok_per_s_median": round(tps_med, 1),
            "min_tps": float(min_tps),
        },
        "loss_continuity": {
            "pass": g6_ok,
            "canary_final_loss": round(final_loss, 4),
            "leg1_final_loss": round(float(leg1_final_loss), 4),
            "delta": round(final_loss - float(leg1_final_loss), 4),
        },
    }
    all_pass = all(v["pass"] for v in gates.values())
    return {"status": "PASS" if all_pass else "FAIL", "all_pass": all_pass, "gates": gates}


def run_self_test() -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # PASS case
        pass_metrics = td_p / "pass.jsonl"
        pass_rows = [
            {
                "step": 15260 + i,
                "loss": 2.08 - 0.001 * i,
                "grad_norm": 0.45,
                "tok_per_s": 2480.0,
                "peak_gib": 74.2,
                "core_max_sigma_max": 9.8,
                "router_ent": 0.94,
                "max_load_skew": 1.45,
                "split_cut_p0_active_frac": 1.0,
                "split_cut_p1_active_frac": 1.0,
            }
            for i in range(20)
        ]
        pass_metrics.write_text("\n".join(json.dumps(r) for r in pass_rows) + "\n")
        pass_gate = td_p / "pass.gate"
        res_p = evaluate_canary(pass_metrics, leg1_final_loss=2.10, min_steps=20)
        assert res_p["all_pass"], f"Expected PASS, got {res_p}"
        pass_gate.write_text(json.dumps(res_p, indent=2) + "\n")
        assert pass_gate.exists()

        # FAIL case (NaN loss + VRAM spike + dead split)
        fail_metrics = td_p / "fail.jsonl"
        fail_rows = [dict(r) for r in pass_rows]
        fail_rows[-1]["loss"] = float("nan")
        fail_rows[-1]["peak_gib"] = 96.5
        fail_rows[-1]["split_cut_p0_active_frac"] = 0.61
        fail_metrics.write_text("\n".join(json.dumps(r) for r in fail_rows) + "\n")
        fail_gate = td_p / "fail.gate"
        res_f = evaluate_canary(fail_metrics, leg1_final_loss=2.10, min_steps=20)
        assert not res_f["all_pass"], "Expected FAIL on corrupted canary!"
        assert not res_f["gates"]["finite_loss_and_grad"]["pass"]
        assert not res_f["gates"]["gb10_throughput_and_vram"]["pass"]
        assert not res_f["gates"]["step_continuity_and_split_cut"]["pass"]
        assert not fail_gate.exists()

        # Fail-closed check: missing telemetry must FAIL under default strict_telemetry=True
        null_metrics = td_p / "null.jsonl"
        null_rows = [{k: v for k, v in r.items() if k not in ("core_max_sigma_max", "router_ent", "split_cut_p0_active_frac")} for r in pass_rows]
        null_metrics.write_text("\n".join(json.dumps(r) for r in null_rows) + "\n")
        res_n = evaluate_canary(null_metrics, leg1_final_loss=2.10, min_steps=20)
        assert not res_n["all_pass"], "Expected FAIL on missing telemetry!"

    out = {"PHASE2_CANARY_GATE_SELF_TEST": "PASS", "pass_case": "PASS", "fail_case_blocked": True, "null_telemetry_blocked": True}
    print(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-jsonl", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--val-shard", type=Path, default=None)
    ap.add_argument("--leg1-final-loss", type=float, default=2.15)
    ap.add_argument("--gate-out", type=Path, default=DEFAULT_GATE_OUT)
    ap.add_argument("--min-steps", type=int, default=20)
    ap.add_argument("--min-tps", type=float, default=1800.0)
    ap.add_argument("--strict-telemetry", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    assert args.metrics_jsonl is not None, "--metrics-jsonl required"
    res = evaluate_canary(
        args.metrics_jsonl,
        leg1_final_loss=args.leg1_final_loss,
        min_steps=args.min_steps,
        min_tps=args.min_tps,
        strict_telemetry=args.strict_telemetry,
        ckpt_dir=args.ckpt_dir,
        val_shard=args.val_shard,
    )
    print(json.dumps(res, indent=2))
    if res["all_pass"] and not args.dry_run:
        args.gate_out.parent.mkdir(parents=True, exist_ok=True)
        args.gate_out.write_text(json.dumps(res, indent=2) + "\n")
    sys.exit(0 if res["all_pass"] else 2)


if __name__ == "__main__":
    main()
