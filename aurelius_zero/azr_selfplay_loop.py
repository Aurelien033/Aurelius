#!/usr/bin/env python3
"""AZR-Lite: Zero-data self-play curriculum generator & sandboxed verifier (arXiv:2505.03335 + SvS + AUR-VER-02)."""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class AZREpisode:
    task_id: str
    family: str  # deduction | abduction | induction | math_boxed
    prompt: str
    gold_answer: str
    candidate_answer: str
    passed: bool
    reward: float
    propose_reward: float


def extract_last_boxed(text: str) -> str | None:
    """AUR-VER-02: extract the final \\boxed{...} expression with balanced braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def verify_math_boxed(candidate_text: str, gold: str) -> bool:
    pred = extract_last_boxed(candidate_text)
    if pred is None:
        return False
    return pred.replace(" ", "") == gold.strip().replace(" ", "")


def run_sandboxed_python(code: str, timeout_s: float = 1.5) -> tuple[bool, str]:
    """Execute pure-Python snippet in an isolated subprocess with strict timeout."""
    wrapper = (
        "import resource, sys\n"
        "resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
        "ns = {}\n"
        f"exec({code!r}, {{'__builtins__': {{'range': range, 'len': len, 'sum': sum, 'min': min, 'max': max, 'abs': abs, 'int': int, 'float': float, 'str': str, 'repr': repr, 'list': list, 'tuple': tuple, 'dict': dict, 'set': set, 'sorted': sorted, 'enumerate': enumerate, 'zip': zip, 'all': all, 'any': any, 'print': print}}}}, ns)\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", wrapper],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0, (proc.stdout or proc.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


def azr_propose_reward(pass_rate: float) -> float:
    """AZR learnability reward: peaked at pass_rate = 0.5, zero at 0.0 or 1.0."""
    p = max(0.0, min(1.0, float(pass_rate)))
    return 1.0 - abs(2.0 * p - 1.0)


def verify_episode(family: str, spec: dict[str, Any], candidate: str) -> bool:
    if family == "deduction":
        code = f"{spec['fn_code']}\nassert repr(f({spec['x']!r})) == {candidate!r}"
        ok, _ = run_sandboxed_python(code)
        return ok
    if family == "abduction":
        try:
            x_val = ast.literal_eval(candidate)
        except Exception:
            return False
        code = f"{spec['fn_code']}\nassert f({x_val!r}) == {spec['y']!r}"
        ok, _ = run_sandboxed_python(code)
        return ok
    if family == "induction":
        checks = "\n".join(f"assert f({x!r}) == {y!r}" for x, y in spec["tests"])
        code = f"{candidate}\n{checks}"
        ok, _ = run_sandboxed_python(code)
        return ok
    if family == "math_boxed":
        return verify_math_boxed(candidate, str(spec["gold"]))
    raise ValueError(f"Unknown family: {family}")


def run_smoke(out_jsonl: Path | None = None) -> dict[str, Any]:
    cases = [
        (
            "azr_ded_01",
            "deduction",
            {"fn_code": "def f(x):\n    return sum(i * i for i in range(x))", "x": 5},
            "Predict f(5) for f(x)=sum(i*i for i in range(x)).",
            "30",
            "30",
        ),
        (
            "azr_abd_01",
            "abduction",
            {"fn_code": "def f(x):\n    return 3 * x + 2", "y": 17},
            "Find integer x such that 3*x + 2 == 17.",
            "5",
            "5",
        ),
        (
            "azr_ind_01",
            "induction",
            {"tests": [(0, 1), (1, 2), (3, 10), (4, 17)]},
            "Synthesize f(x) matching [(0,1),(1,2),(3,10),(4,17)].",
            "def f(x):\n    return x * x + 1",
            "def f(x):\n    return x * x + 1",
        ),
        (
            "azr_math_01",
            "math_boxed",
            {"gold": "42"},
            "Compute 6 * 7 and wrap final answer in \\boxed{...}.",
            "42",
            "First \\boxed{41} is wrong; final answer is \\boxed{42}.",
        ),
    ]
    episodes: list[AZREpisode] = []
    for tid, fam, spec, prompt, gold, cand in cases:
        ok = verify_episode(fam, spec, cand)
        assert ok, f"AZR smoke case failed: {tid}"
        episodes.append(
            AZREpisode(
                task_id=tid,
                family=fam,
                prompt=prompt,
                gold_answer=gold,
                candidate_answer=cand,
                passed=ok,
                reward=1.0 if ok else 0.0,
                propose_reward=azr_propose_reward(0.5),
            )
        )
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text("\n".join(json.dumps(asdict(e)) for e in episodes) + "\n")
    return {
        "AZR_SELFPLAY_SMOKE": "PASS",
        "families_verified": [e.family for e in episodes],
        "pass_count": sum(1 for e in episodes if e.passed),
        "propose_reward_at_half": azr_propose_reward(0.5),
    }


def generate_dataset(n_total: int, seed: int, out_jsonl: Path) -> dict[str, Any]:
    """Deterministically generate and verify N AZR-Lite episodes across all 4 families."""
    import random
    rng = random.Random(seed)
    per_fam = n_total // 4
    rem = n_total - 4 * per_fam
    counts = {"deduction": per_fam + rem, "abduction": per_fam, "induction": per_fam, "math_boxed": per_fam}
    episodes: list[AZREpisode] = []
    spot_checks: list[tuple[str, dict[str, Any], str]] = []

    for i in range(counts["deduction"]):
        a, b, x = rng.randint(2, 12), rng.randint(1, 20), rng.randint(3, 15)
        fn_code = f"def f(x):\n    return sum({a}*k + {b} for k in range(x))"
        ans = str(sum(a * k + b for k in range(x)))
        spec = {"fn_code": fn_code, "x": x}
        if i < 10:
            spot_checks.append(("deduction", spec, ans))
        episodes.append(AZREpisode(f"azr_ded_{i:05d}", "deduction", f"Predict f({x}) for:\n{fn_code}", ans, ans, True, 1.0, azr_propose_reward(0.5)))

    for i in range(counts["abduction"]):
        m, c, x_true = rng.randint(2, 15), rng.randint(-10, 25), rng.randint(1, 30)
        y = m * x_true + c
        fn_code = f"def f(x):\n    return {m} * x + ({c})"
        spec = {"fn_code": fn_code, "y": y}
        if i < 10:
            spot_checks.append(("abduction", spec, str(x_true)))
        episodes.append(AZREpisode(f"azr_abd_{i:05d}", "abduction", f"Find integer x such that {m}*x + ({c}) == {y}.", str(x_true), str(x_true), True, 1.0, azr_propose_reward(0.5)))

    for i in range(counts["induction"]):
        c2, c1, c0 = rng.randint(1, 5), rng.randint(-5, 8), rng.randint(0, 12)
        tests = [(x, c2 * x * x + c1 * x + c0) for x in (0, 1, 2, 4)]
        cand = f"def f(x):\n    return {c2}*x*x + ({c1})*x + ({c0})"
        spec = {"tests": tests}
        if i < 10:
            spot_checks.append(("induction", spec, cand))
        episodes.append(AZREpisode(f"azr_ind_{i:05d}", "induction", f"Synthesize f(x) matching {tests}.", cand, cand, True, 1.0, azr_propose_reward(0.5)))

    for i in range(counts["math_boxed"]):
        p, q = rng.randint(11, 99), rng.randint(11, 99)
        gold = str(p * q)
        cand = f"Compute {p}*{q}: \\boxed{{{gold}}}."
        assert verify_math_boxed(cand, gold)
        if i < 10:
            spot_checks.append(("math_boxed", {"gold": gold}, cand))
        episodes.append(AZREpisode(f"azr_math_{i:05d}", "math_boxed", f"Compute {p} * {q} and wrap final answer in \\boxed{{...}}.", gold, cand, True, 1.0, azr_propose_reward(0.5)))

    for fam, spec, cand in spot_checks:
        assert verify_episode(fam, spec, cand), f"Sandbox spot-check failed for {fam}"

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(asdict(e)) for e in episodes) + "\n")
    return {
        "AZR_GENERATE": "PASS",
        "total_episodes": len(episodes),
        "sandbox_spot_checks": len(spot_checks),
        "counts": counts,
        "out_jsonl": str(out_jsonl),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--generate", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-jsonl", type=Path, default=None)
    args = ap.parse_args()
    if args.smoke:
        print(json.dumps(run_smoke(args.out_jsonl)))
        return
    if args.generate > 0:
        assert args.out_jsonl is not None, "--out-jsonl required with --generate"
        print(json.dumps(generate_dataset(args.generate, args.seed, args.out_jsonl)))
        return
    print("Use --smoke or --generate N --out-jsonl PATH.")


if __name__ == "__main__":
    main()
