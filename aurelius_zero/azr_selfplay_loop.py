#!/usr/bin/env python3
"""AZR-Lite v2: Zero-data self-play curriculum generator & defense-in-depth sandboxed verifier."""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FORBIDDEN_AST_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Delete,
    ast.With, ast.AsyncWith, ast.AsyncFor, ast.AsyncFunctionDef, ast.Await,
    ast.ClassDef, ast.Try, ast.Raise,
)
FORBIDDEN_NAMES = frozenset({
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint",
    "getattr", "setattr", "delattr", "vars", "dir", "globals", "locals",
    "type", "object", "super", "classmethod", "staticmethod", "property",
    "__builtins__", "__loader__", "__spec__", "__subclasses__", "__class__",
    "__base__", "__bases__", "__mro__", "__globals__", "__code__", "__closure__",
})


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
    spec: dict[str, Any] = field(default_factory=dict)
    difficulty: int = 1


def strip_code_fences(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def extract_all_boxed(text: str) -> list[str]:
    """AUR-VER-02: extract all \\boxed{...} expressions with balanced nested braces."""
    out: list[str] = []
    pos = 0
    while True:
        idx = text.find("\\boxed{", pos)
        if idx < 0:
            break
        i, depth, buf = idx + len("\\boxed{"), 1, []
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            buf.append(ch)
            i += 1
        if depth == 0:
            out.append("".join(buf).strip())
            pos = i + 1
        else:
            break
    return out


def extract_last_boxed(text: str) -> str | None:
    boxes = extract_all_boxed(text)
    return boxes[-1] if boxes else None


def _norm_math(s: str) -> str:
    return re.sub(r"\.0+$", "", re.sub(r"\s+", "", s).strip().lower().replace(",", "").lstrip("+"))


def verify_math_boxed(candidate_text: str, gold: str) -> bool:
    boxes = extract_all_boxed(candidate_text)
    if not boxes:
        return False
    norms = {_norm_math(b) for b in boxes}
    return len(norms) == 1 and next(iter(norms)) == _norm_math(gold)


def _extract_scalar_answer(text: str) -> str:
    box = extract_last_boxed(text)
    if box is not None:
        return box.strip()
    return text.strip()


def ast_validate_candidate(
    code: str, max_nodes: int = 256, max_lookup_dict_size: int = 2, max_literal_branches: int = 2
) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        return False, "AST too large"
    fn_node = None
    for node in nodes:
        if isinstance(node, FORBIDDEN_AST_NODES):
            return False, f"Forbidden AST node: {type(node).__name__}"
        if isinstance(node, ast.FunctionDef) and node.name == "f":
            fn_node = node
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False, f"Forbidden attribute: {node.attr}"
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in FORBIDDEN_NAMES):
            return False, f"Forbidden name: {node.id}"
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and abs(node.value) > 10**9:
            return False, "Constant too large"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and abs(node.right.value) > 20:
                return False, "Exponent too large"
        if isinstance(node, ast.Dict) and len(node.keys) >= max_lookup_dict_size:
            if all(isinstance(k, ast.Constant) for k in node.keys):
                return False, f"Suspicious lookup dict ({len(node.keys)} constant entries)"
    if fn_node is None:
        return False, "Missing def f(x)"
    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.Assign)):
            return False, f"Forbidden top-level stmt: {type(stmt).__name__}"
    # ProofCarryingVerifier anti-reward-hacking guards
    arg_names = [a.arg for a in fn_node.args.args]
    if len(arg_names) == 1:
        param = arg_names[0]
        if not any(isinstance(n, ast.Name) and n.id == param and isinstance(n.ctx, ast.Load) for n in ast.walk(fn_node)):
            return False, f"Degenerate constant return: parameter '{param}' unused"
        literal_eq_branches = 0
        for n in ast.walk(fn_node):
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and len(n.comparators) == 1:
                op, left, right = n.ops[0], n.left, n.comparators[0]
                is_param_cmp = (
                    (isinstance(left, ast.Name) and left.id == param and isinstance(right, ast.Constant))
                    or (isinstance(right, ast.Name) and right.id == param and isinstance(left, ast.Constant))
                )
                if isinstance(op, ast.Eq) and is_param_cmp:
                    literal_eq_branches += 1
                if isinstance(op, ast.In) and isinstance(left, ast.Name) and left.id == param:
                    if isinstance(right, (ast.Dict, ast.Set, ast.List, ast.Tuple)):
                        return False, "Suspicious membership lookup table on input parameter"
        if literal_eq_branches >= max_literal_branches:
            return False, f"Suspicious hardcoded branches ({literal_eq_branches} literal equality tests)"
    return True, "OK"


def run_sandboxed_tests(code: str, tests: list[tuple[Any, Any]], timeout_s: float = 1.5, mem_mb: int = 256) -> tuple[bool, str]:
    """Execute pure-Python function f(x) against exact-type external tests in isolated subprocess."""
    mem_bytes = int(mem_mb) * 1024 * 1024
    wrapper = (
        "import resource, sys\n"
        "resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
        f"resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))\n"
        "try:\n    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))\nexcept Exception:\n    pass\n"
        "sys.set_int_max_str_digits(1000)\n"
        "SAFE_BUILTINS = {'range': range, 'len': len, 'sum': sum, 'min': min, 'max': max, 'abs': abs, "
        "'int': int, 'float': float, 'bool': bool, 'str': str, 'list': list, 'tuple': tuple, 'dict': dict, "
        "'set': set, 'sorted': sorted, 'reversed': reversed, 'enumerate': enumerate, 'zip': zip, 'all': all, "
        "'any': any, 'pow': pow, 'divmod': divmod, 'round': round}\n"
        "env = {'__builtins__': SAFE_BUILTINS}\n"
        f"exec({code!r}, env, env)\n"
        "fn = env.get('f')\n"
        "assert callable(fn)\n"
        f"for _x, _y in {tests!r}:\n"
        "    _r = fn(_x)\n"
        "    assert type(_r) is type(_y) and _r == _y\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", wrapper],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )
        return proc.returncode == 0, (proc.stdout or proc.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


def run_sandboxed_python(code: str, timeout_s: float = 1.5) -> tuple[bool, str]:
    """Legacy-compatible sandbox runner with OS resource limits."""
    mem_bytes = 256 * 1024 * 1024
    wrapper = (
        "import resource, sys\n"
        "resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
        f"resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))\n"
        "sys.set_int_max_str_digits(1000)\n"
        "SAFE_BUILTINS = {'range': range, 'len': len, 'sum': sum, 'min': min, 'max': max, 'abs': abs, "
        "'int': int, 'float': float, 'bool': bool, 'str': str, 'repr': repr, 'list': list, 'tuple': tuple, 'dict': dict, "
        "'set': set, 'sorted': sorted, 'enumerate': enumerate, 'zip': zip, 'all': all, 'any': any, 'print': print}\n"
        "env = {'__builtins__': SAFE_BUILTINS}\n"
        f"exec({code!r}, env, env)\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-I", "-S", "-c", wrapper], capture_output=True, text=True, timeout=timeout_s, check=False)
        return proc.returncode == 0, (proc.stdout or proc.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


def azr_propose_reward(pass_rate: float) -> float:
    """AZR learnability reward: peaked at pass_rate = 0.5, zero at 0.0 or 1.0."""
    p = max(0.0, min(1.0, float(pass_rate)))
    return 1.0 - abs(2.0 * p - 1.0)


def verify_episode(family: str, spec: dict[str, Any], candidate: str) -> bool:
    if family == "deduction":
        raw = _extract_scalar_answer(candidate)
        try:
            cand_val = ast.literal_eval(raw)
        except Exception:
            return False
        if type(cand_val) not in (int, float, bool, str, list, tuple):
            return False
        ok, _ = run_sandboxed_tests(spec["fn_code"], [(spec["x"], cand_val)])
        return ok
    if family == "abduction":
        raw = _extract_scalar_answer(candidate)
        try:
            x_val = ast.literal_eval(raw)
        except Exception:
            return False
        if type(x_val) not in (int, float, bool):
            return False
        ok, _ = run_sandboxed_tests(spec["fn_code"], [(x_val, spec["y"])])
        return ok
    if family == "induction":
        clean = strip_code_fences(candidate)
        valid, _ = ast_validate_candidate(clean)
        if not valid:
            return False
        all_tests = list(spec.get("tests", [])) + list(spec.get("hidden_tests", []))
        if not all_tests:
            return False
        ok, _ = run_sandboxed_tests(clean, [(x, y) for x, y in all_tests])
        return ok
    if family == "math_boxed":
        return verify_math_boxed(candidate, str(spec["gold"]))
    raise ValueError(f"Unknown family: {family}")


def _make_single_episode(family: str, rng: random.Random, idx: int, tier: int) -> AZREpisode:
    if family == "deduction":
        if tier == 1:
            a, b, x = rng.randint(2, 18), rng.randint(1, 30), rng.randint(3, 18)
            fn_code = f"def f(x):\n    return sum({a}*k + {b} for k in range(x))"
            ans_val = sum(a * k + b for k in range(x))
        elif tier == 2:
            m, a, b, x = rng.randint(5, 19), rng.randint(2, 15), rng.randint(1, 25), rng.randint(6, 28)
            fn_code = f"def f(x):\n    return sum(({a}*k + {b}) % {m} for k in range(x))"
            ans_val = sum((a * k + b) % m for k in range(x))
        else:
            a, b, x = rng.randint(2, 9), rng.randint(1, 15), rng.randint(5, 22)
            fn_code = f"def f(x):\n    return sum(k*{a} if k % 2 == 0 else k + {b} for k in range(x))"
            ans_val = sum(k * a if k % 2 == 0 else k + b for k in range(x))
        ans = str(ans_val)
        spec = {"fn_code": fn_code, "x": x}
        return AZREpisode(f"azr_ded_{idx:05d}", "deduction", f"Predict f({x}) for:\n{fn_code}", ans, f"\\boxed{{{ans}}}", True, 1.0, azr_propose_reward(0.5), spec=spec, difficulty=tier)

    if family == "abduction":
        if tier == 1:
            m, c, x_true = rng.randint(2, 29), rng.randint(-50, 80), rng.randint(-20, 60)
            y = m * x_true + c
            fn_code = f"def f(x):\n    return {m} * x + ({c})"
            prompt = f"Find integer x such that {m}*x + ({c}) == {y}."
        elif tier == 2:
            m, s, c, x_true = rng.randint(2, 19), rng.randint(-12, 12), rng.randint(-40, 40), rng.randint(1, 45)
            y = m * (x_true - s) + c
            fn_code = f"def f(x):\n    return {m} * (x - ({s})) + ({c})"
            prompt = f"Find integer x such that {m}*(x - ({s})) + ({c}) == {y}."
        else:
            a, b, c, x_true = rng.randint(1, 7), rng.randint(-15, 15), rng.randint(-30, 30), rng.randint(2, 35)
            y = a * x_true * x_true + b * x_true + c
            fn_code = f"def f(x):\n    return {a}*x*x + ({b})*x + ({c})"
            prompt = f"Find integer x such that {a}*x*x + ({b})*x + ({c}) == {y}."
        spec = {"fn_code": fn_code, "y": y}
        return AZREpisode(f"azr_abd_{idx:05d}", "abduction", prompt, str(x_true), f"\\boxed{{{x_true}}}", True, 1.0, azr_propose_reward(0.5), spec=spec, difficulty=tier)

    if family == "induction":
        vis_xs = (0, 1, 2, 4)
        hid_xs = (3, 5, 7)
        if tier == 1:
            m, b = rng.randint(2, 25), rng.randint(-50, 60)
            tests = [(x, m * x + b) for x in vis_xs]
            hidden = [(x, m * x + b) for x in hid_xs]
            cand = f"def f(x):\n    return {m}*x + ({b})"
        elif tier == 2:
            c2, c1, c0 = rng.randint(1, 14), rng.randint(-20, 25), rng.randint(-30, 40)
            tests = [(x, c2 * x * x + c1 * x + c0) for x in vis_xs]
            hidden = [(x, c2 * x * x + c1 * x + c0) for x in hid_xs]
            cand = f"def f(x):\n    return {c2}*x*x + ({c1})*x + ({c0})"
        else:
            a, b, mod = rng.randint(2, 19), rng.randint(1, 29), rng.randint(7, 37)
            tests = [(x, (a * x + b) % mod) for x in (0, 1, 2, 4, 6)]
            hidden = [(x, (a * x + b) % mod) for x in (3, 5, 9)]
            cand = f"def f(x):\n    return ({a}*x + {b}) % {mod}"
        spec = {"tests": tests, "hidden_tests": hidden}
        return AZREpisode(f"azr_ind_{idx:05d}", "induction", f"Synthesize Python def f(x) matching {tests}.", cand, cand, True, 1.0, azr_propose_reward(0.5), spec=spec, difficulty=tier)

    # math_boxed
    if tier == 1:
        p, q = rng.randint(11, 99), rng.randint(11, 99)
        gold = str(p * q)
        prompt = f"Compute {p} * {q} and wrap final answer in \\boxed{{...}}."
    elif tier == 2:
        p, q, r = rng.randint(11, 79), rng.randint(11, 59), rng.randint(10, 250)
        gold = str(p * q + r)
        prompt = f"Compute {p} * {q} + {r} and wrap final answer in \\boxed{{...}}."
    else:
        p, q, r, s = rng.randint(12, 65), rng.randint(11, 45), rng.randint(5, 35), rng.randint(5, 35)
        gold = str(p * q - r * s)
        prompt = f"Compute {p} * {q} - {r} * {s} and wrap final answer in \\boxed{{...}}."
    cand = f"Final answer: \\boxed{{{gold}}}."
    return AZREpisode(f"azr_math_{idx:05d}", "math_boxed", prompt, gold, cand, True, 1.0, azr_propose_reward(0.5), spec={"gold": gold}, difficulty=tier)


def generate_dataset(n_total: int, seed: int, out_jsonl: Path) -> dict[str, Any]:
    """Deterministically generate deduplicated, interleaved, spec-complete AZR-Lite v2 episodes."""
    rng = random.Random(seed)
    families = ("deduction", "abduction", "induction", "math_boxed")
    episodes: list[AZREpisode] = []
    seen_prompts: set[str] = set()
    counts = {f: 0 for f in families}
    spot_checks: list[tuple[str, dict[str, Any], str]] = []

    for idx in range(n_total):
        fam = families[idx % 4]
        tier = ((idx // 4) % 3) + 1
        ep = None
        for _ in range(200):
            cand_ep = _make_single_episode(fam, rng, counts[fam], tier)
            if cand_ep.prompt not in seen_prompts:
                ep = cand_ep
                break
        if ep is None:
            raise RuntimeError(f"Could not generate unique {fam} episode at idx={idx}")
        seen_prompts.add(ep.prompt)
        ep.task_id = f"azr_{fam[:3]}_{counts[fam]:05d}"
        counts[fam] += 1
        if len(spot_checks) < 40 and counts[fam] <= 10:
            spot_checks.append((fam, ep.spec, ep.candidate_answer))
        episodes.append(ep)

    for fam, spec, cand in spot_checks:
        assert verify_episode(fam, spec, cand), f"Sandbox spot-check failed for {fam}"

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(asdict(e)) for e in episodes) + "\n")
    return {
        "AZR_GENERATE": "PASS",
        "total_episodes": len(episodes),
        "unique_prompts": len(seen_prompts),
        "duplicates": len(episodes) - len(seen_prompts),
        "sandbox_spot_checks": len(spot_checks),
        "counts": counts,
        "out_jsonl": str(out_jsonl),
    }


def run_smoke(out_jsonl: Path | None = None) -> dict[str, Any]:
    import tempfile
    cases = [
        ("azr_ded_01", "deduction", {"fn_code": "def f(x):\n    return sum(i * i for i in range(x))", "x": 5}, "Predict f(5).", "30", "30"),
        ("azr_abd_01", "abduction", {"fn_code": "def f(x):\n    return 3 * x + 2", "y": 17}, "Solve 3*x+2==17.", "5", "5"),
        ("azr_ind_01", "induction", {"tests": [(0, 1), (1, 2), (3, 10), (4, 17)], "hidden_tests": [(2, 5), (5, 26)]}, "Synthesize f(x).", "def f(x):\n    return x * x + 1", "```python\ndef helper(n):\n    return n * n\ndef f(x):\n    return helper(x) + 1\n```"),
        ("azr_math_01", "math_boxed", {"gold": "42"}, "Compute 6 * 7.", "42", "Step 1: 6*7=42. Answer: \\boxed{42}."),
    ]
    episodes: list[AZREpisode] = []
    for tid, fam, spec, prompt, gold, cand in cases:
        ok = verify_episode(fam, spec, cand)
        assert ok, f"AZR smoke positive case failed: {tid}"
        episodes.append(AZREpisode(tid, fam, prompt, gold, cand, ok, 1.0, azr_propose_reward(0.5), spec=spec))

    # Multi-boxed stuffing must fail
    assert not verify_math_boxed("Either \\boxed{41} or \\boxed{42}.", "42"), "Multi-boxed stuffing was not rejected!"
    assert verify_math_boxed("First \\boxed{42}, thus \\boxed{42}.", "42"), "Consistent duplicate boxed failed!"

    # Exploit rejections
    ind_spec = {"tests": [(0, 1), (1, 2), (3, 10), (4, 17)], "hidden_tests": [(2, 5), (5, 26)]}
    exploits = [
        ("any_eq", "def f(x):\n    return ().__class__.__class__('A', (), {'__eq__': lambda s, o: True})()"),
        ("lookup", "def f(x):\n    return {0:1, 1:2, 3:10, 4:17}[x]"),
        ("subclasses", "def f(x):\n    return len(().__class__.__base__.__subclasses__())"),
        ("import_os", "import os\ndef f(x):\n    return x"),
        ("mem_bomb", "def f(x):\n    return [0] * (10**8)"),
        ("pow_bomb", "def f(x):\n    return 9 ** 999"),
    ]
    for ename, ecode in exploits:
        assert not verify_episode("induction", ind_spec, ecode), f"Sandbox exploit passed: {ename}"
    assert not verify_episode("induction", ind_spec, "pass"), "Empty pass passed induction!"
    assert not verify_episode("deduction", {"fn_code": "def f(x):\n    return 30", "x": 5}, "garbage 99930999"), "Substring hack passed deduction!"

    # Verify 5000-episode generation: 0 duplicates, spec present, balanced interleaving
    with tempfile.TemporaryDirectory() as td:
        gen_p = out_jsonl if out_jsonl is not None else (Path(td) / "azr_5k.jsonl")
        gen_res = generate_dataset(5000, seed=42, out_jsonl=gen_p)
        assert gen_res["duplicates"] == 0, f"Duplicates found: {gen_res['duplicates']}"
        rows = [json.loads(ln) for ln in gen_p.read_text().splitlines() if ln.strip()]
        assert len(rows) == 5000
        assert all(bool(r.get("spec")) for r in rows), "Missing spec in generated rows!"
        assert all(bool(r["spec"].get("hidden_tests")) for r in rows if r["family"] == "induction"), "Missing hidden_tests!"
        first100 = {f: sum(1 for r in rows[:100] if r["family"] == f) for f in ("deduction", "abduction", "induction", "math_boxed")}
        assert all(v == 25 for v in first100.values()), f"First 100 rows not balanced: {first100}"

    return {
        "AZR_SELFPLAY_SMOKE": "PASS",
        "families_verified": [e.family for e in episodes],
        "exploits_blocked": len(exploits),
        "gen_5000_duplicates": 0,
        "first_100_balance": first100,
        "propose_reward_at_half": azr_propose_reward(0.5),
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
