#!/usr/bin/env python3
"""Stage-2 V4 High-Quality Shard Builder: zero source overlap, Stack-Edu real code, ClimbMix, Nemotron-CC-Math."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PHASE_WEIGHTS_V4 = {
    "stable": {"web_hq": 0.25, "code_real": 0.25, "math_clean": 0.22, "stem_textbooks": 0.18, "think_verified": 0.10},
    "anneal": {"web_hq": 0.15, "code_real": 0.25, "math_clean": 0.25, "stem_textbooks": 0.15, "think_verified": 0.20},
}

SOURCES_V4 = {
    "web_hq": [
        {"ds": "nvidia/ClimbMix", "cfg": "default", "split": "train"},
        {"ds": "HuggingFaceFW/fineweb-edu", "cfg": "sample-10BT", "split": "train"},
    ],
    "code_real": [
        {"ds": "HuggingFaceTB/stack-edu", "cfg": "Python", "split": "train"},
        {"ds": "HuggingFaceTB/stack-edu", "cfg": "Rust", "split": "train"},
        {"ds": "open-r1/codeforces-cots", "cfg": "solutions", "split": "train"},
    ],
    "math_clean": [
        {"ds": "HuggingFaceTB/finemath", "cfg": "finemath-4plus", "split": "train"},
        {"ds": "nvidia/Nemotron-CC-Math", "cfg": "default", "split": "train"},
    ],
    "stem_textbooks": [
        {"ds": "HuggingFaceTB/smollm-corpus", "cfg": "cosmopedia-v2", "split": "train"},
        {"ds": "HuggingFaceTB/finemath", "cfg": "infiwebmath-4plus", "split": "train"},
    ],
    "think_verified": [
        {"ds": "open-thoughts/OpenThoughts3-1.2M", "cfg": "default", "split": "train"},
        {"ds": "bespokelabs/Bespoke-Stratos-17k", "cfg": "default", "split": "train"},
    ],
}

BENCHMARK_CANARIES = (
    "aime 2024", "aime 2025", "gpqa diamond", "livecodebench", "humaneval", "math-500", "gsm8k test", "swe-bench",
)


def is_clean(text: str) -> bool:
    low = text.lower()
    return not any(c in low for c in BENCHMARK_CANARIES)


def run_smoke() -> dict:
    for phase, w in PHASE_WEIGHTS_V4.items():
        assert abs(sum(w.values()) - 1.0) < 1e-6, f"Weights for {phase} do not sum to 1.0"
        assert set(w.keys()) == set(SOURCES_V4.keys())
    seen = set()
    for bucket, entries in SOURCES_V4.items():
        for e in entries:
            key = (e["ds"], e["cfg"])
            assert key not in seen, f"Duplicate source {key} in {bucket}"
            seen.add(key)
    assert not is_clean("Solve AIME 2025 problem 1"), "Canary filter failed"
    assert is_clean("def quicksort(xs): return xs"), "Clean code rejected"
    manifest = {
        "vocab_size": 32768,
        "eos_id": 1,
        "phase": "stable",
        "weights": PHASE_WEIGHTS_V4["stable"],
        "sources": SOURCES_V4,
        "sha256": hashlib.sha256(json.dumps(SOURCES_V4, sort_keys=True).encode()).hexdigest(),
    }
    out = {"STAGE2_V4_HQ_SMOKE": "PASS", "buckets": len(SOURCES_V4), "unique_sources": len(seen), "manifest_sha256": manifest["sha256"][:16]}
    print(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    print("Use --smoke for offline verification, or --phase stable|anneal when streaming shards.")


if __name__ == "__main__":
    main()
