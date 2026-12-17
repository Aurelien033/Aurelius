#!/usr/bin/env python3
"""Stage-2 V4 HQ Shard Builder: zero source overlap, error-correction & knowledge-reversal transforms."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tempfile
from pathlib import Path

import numpy as np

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


class BloomDedup:
    def __init__(self, n_bytes: int = 1 << 24):
        self.mask = (n_bytes * 8) - 1
        self.buf = bytearray(n_bytes)

    def seen_or_add(self, text: str) -> bool:
        h = int(hashlib.blake2b(text[:256].encode("utf-8", errors="ignore"), digest_size=8).hexdigest(), 16)
        b0 = h & self.mask
        b1 = ((h >> 21) ^ (h * 0x9E3779B97F4A7C15)) & self.mask
        hit = True
        for b in (b0, b1):
            idx, bit = b >> 3, 1 << (b & 7)
            if not (self.buf[idx] & bit):
                hit = False
                self.buf[idx] |= bit
        return hit


def is_clean(text: str) -> bool:
    low = text.lower()
    return not any(c in low for c in BENCHMARK_CANARIES)


def synthesize_error_correction(rng: random.Random) -> str:
    """Physics of Language Models: mistake -> self-correction -> exact answer."""
    a, b, c = rng.randint(12, 49), rng.randint(11, 39), rng.randint(5, 25)
    wrong = a * b + c + rng.choice([-10, 10, -2, 3])
    right = a * b + c
    return (
        f"Problem: Compute {a} * {b} + {c}.\n"
        f"Draft: {a} * {b} + {c} = {wrong}. Wait, let me verify that step by step.\n"
        f"Check: {a} * {b} = {a * b}, and {a * b} + {c} = {right}. Corrected answer: {right}."
    )


def synthesize_knowledge_reversal(text: str) -> str:
    """Defeat the reversal curse by appending a bidirectional definition query."""
    m = re.match(r"^\s*([A-Z][A-Za-z0-9_\- ]{2,40})\s+(?:is|are|:)\s+([^.\n]{8,120})", text)
    if not m:
        return text
    subj, pred = m.group(1).strip(), m.group(2).strip()
    return f"{text.rstrip()}\nReverse check — What corresponds to {pred}? {subj}."


def run_smoke() -> dict:
    for phase, w in PHASE_WEIGHTS_V4.items():
        assert abs(sum(w.values()) - 1.0) < 1e-6
        assert set(w.keys()) == set(SOURCES_V4.keys())
    seen = set()
    for bucket, entries in SOURCES_V4.items():
        for e in entries:
            key = (e["ds"], e["cfg"])
            assert key not in seen, f"Duplicate source {key} in {bucket}"
            seen.add(key)
    assert not is_clean("Solve AIME 2025 problem 1")
    assert is_clean("def quicksort(xs): return xs")

    rng = random.Random(42)
    ec = synthesize_error_correction(rng)
    assert "Wait, let me verify" in ec and "Corrected answer:" in ec
    rev = synthesize_knowledge_reversal("Gated DeltaNet is a linear-time delta-rule sequence mixer.")
    assert "Reverse check" in rev and "Gated DeltaNet" in rev

    dedup = BloomDedup(n_bytes=1 << 16)
    assert not dedup.seen_or_add(ec)
    assert dedup.seen_or_add(ec)

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        arr = np.array([2, 10, 20, 30, 1], dtype=np.uint16)
        shard_p = tp / "train_0000.bin"
        arr.tofile(shard_p)
        sha = hashlib.sha256(shard_p.read_bytes()).hexdigest()
        manifest = {
            "vocab_size": 32768,
            "eos_id": 1,
            "phase": "stable",
            "weights": PHASE_WEIGHTS_V4["stable"],
            "shards": [{"file": "train_0000.bin", "tokens": int(arr.size), "sha256": sha}],
        }
        (tp / "manifest.json").write_text(json.dumps(manifest, indent=2))
        assert json.loads((tp / "manifest.json").read_text())["vocab_size"] == 32768

    out = {"STAGE2_V4_HQ_SMOKE": "PASS", "buckets": len(SOURCES_V4), "unique_sources": len(seen), "error_corr_ok": True, "reversal_ok": True}
    print(json.dumps(out))
    return out


def stream_v4_shards(args) -> dict:
    from datasets import load_dataset
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    eos_id = 1
    rng = random.Random(42)
    dedup = BloomDedup()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = PHASE_WEIGHTS_V4[args.phase]
    tok_buf: list[int] = []
    docs_written = 0

    for bucket, frac in weights.items():
        budget = int(args.target_tokens * frac)
        bucket_toks = 0
        for src in SOURCES_V4[bucket]:
            if bucket_toks >= budget:
                break
            try:
                ds = load_dataset(src["ds"], src["cfg"], split=src["split"], streaming=True)
            except Exception as exc:
                print(f"[v4_hq] skipping {src['ds']}/{src['cfg']}: {exc}", flush=True)
                continue
            for row in ds:
                txt = row.get("text") or row.get("content") or row.get("problem") or ""
                if not txt or not is_clean(txt) or dedup.seen_or_add(txt):
                    continue
                if rng.random() < args.reversal_frac:
                    txt = synthesize_knowledge_reversal(txt)
                ids = tok.encode(txt).ids + [eos_id]
                tok_buf.extend(ids)
                bucket_toks += len(ids)
                docs_written += 1
                if rng.random() < args.error_corr_frac:
                    ec_ids = tok.encode(synthesize_error_correction(rng)).ids + [eos_id]
                    tok_buf.extend(ec_ids)
                    bucket_toks += len(ec_ids)
                if bucket_toks >= budget:
                    break

    arr = np.asarray(tok_buf, dtype=np.uint16)
    val_n = min(1048576, max(4096, arr.size // 20))
    val_arr, tr_arr = arr[:val_n], arr[val_n:]
    (out_dir / "val_0000.bin").write_bytes(val_arr.tobytes())
    (out_dir / "train_0000.bin").write_bytes(tr_arr.tobytes())
    manifest = {
        "vocab_size": 32768,
        "eos_id": eos_id,
        "phase": args.phase,
        "weights": weights,
        "shards": [
            {"file": "val_0000.bin", "tokens": int(val_arr.size), "sha256": hashlib.sha256(val_arr.tobytes()).hexdigest()},
            {"file": "train_0000.bin", "tokens": int(tr_arr.size), "sha256": hashlib.sha256(tr_arr.tobytes()).hexdigest()},
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    out = {"STAGE2_V4_HQ_STREAM": "PASS", "docs_written": docs_written, "total_tokens": int(arr.size), "out_dir": str(out_dir)}
    print(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--phase", choices=("stable", "anneal"), default="stable")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/v4_hq_stream_test"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/home/aurelien033/aurelius_zero/tokenizer/tokenizer.json"))
    ap.add_argument("--target-tokens", type=int, default=200_000)
    ap.add_argument("--error-corr-frac", type=float, default=0.05)
    ap.add_argument("--reversal-frac", type=float, default=0.05)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    if args.stream:
        stream_v4_shards(args)
        return
    print(f"Configured V4 HQ builder (phase={args.phase}, target_tokens={args.target_tokens}); pass --smoke or --stream.")


if __name__ == "__main__":
    main()
