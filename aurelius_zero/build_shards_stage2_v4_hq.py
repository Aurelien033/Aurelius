#!/usr/bin/env python3
"""Stage-2 V4 HQ Shard Builder: zero source overlap, error-correction & knowledge-reversal transforms."""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

PHASE_WEIGHTS_V4 = {
    "stable": {"web_hq": 0.25, "code_real": 0.25, "math_clean": 0.22, "stem_textbooks": 0.18, "think_verified": 0.10},
    "anneal": {"web_hq": 0.15, "code_real": 0.25, "math_clean": 0.25, "stem_textbooks": 0.15, "think_verified": 0.20},
}

SOURCES_V4 = {
    "web_hq": [
        {"ds": "HuggingFaceFW/fineweb-edu", "cfg": "sample-10BT", "split": "train", "skip": 300000},
        {"ds": "HuggingFaceFW/fineweb-edu", "cfg": "sample-100BT", "split": "train", "skip": 50000},
    ],
    "code_real": [
        {"ds": "open-r1/codeforces-cots", "cfg": "solutions", "split": "train"},
        {"ds": "ajibawa-2023/Code-290k-ShareGPT", "cfg": "default", "split": "train"},
    ],
    "math_clean": [
        {"ds": "HuggingFaceTB/finemath", "cfg": "finemath-4plus", "split": "train", "skip": 80000},
        {"ds": "open-r1/OpenR1-Math-220k", "cfg": "default", "split": "train"},
    ],
    "stem_textbooks": [
        {"ds": "HuggingFaceTB/smollm-corpus", "cfg": "cosmopedia-v2", "split": "train", "skip": 200000},
        {"ds": "HuggingFaceTB/finemath", "cfg": "infiwebmath-4plus", "split": "train", "skip": 50000},
    ],
    "think_verified": [
        {"ds": "open-thoughts/OpenThoughts3-1.2M", "cfg": "default", "split": "train", "skip": 50000},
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


def _extract_text(row: dict) -> str:
    for key in ("conversations", "messages"):
        seq = row.get(key)
        if isinstance(seq, list) and seq:
            parts = []
            for turn in seq:
                if isinstance(turn, dict):
                    role = turn.get("from") or turn.get("role") or ""
                    val = turn.get("value") or turn.get("content") or ""
                    if val:
                        parts.append(f"{role}: {val}" if role else str(val))
            if parts:
                return "\n".join(parts)
    prob = row.get("problem")
    sol = row.get("solution") or row.get("generation")
    if prob and sol:
        return f"Problem: {prob}\nSolution: {sol}"
    prompt = row.get("prompt") or row.get("description")
    gen = row.get("generation")
    if prompt and gen:
        return f"{prompt}\n{gen}"
    return row.get("text") or row.get("content") or row.get("code") or (str(prob) if prob else "")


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
    buckets = list(weights.keys())
    bucket_probs = [weights[b] for b in buckets]

    src_iters = {}
    for b in buckets:
        def _bucket_gen(bucket_name: str):
            for src in SOURCES_V4[bucket_name]:
                try:
                    ds = load_dataset(src["ds"], src["cfg"], split=src["split"], streaming=True)
                    if src.get("skip", 0) > 0:
                        ds = ds.skip(src["skip"])
                    empty_streak = 0
                    for row in ds:
                        txt = _extract_text(row)
                        if not txt:
                            empty_streak += 1
                            if empty_streak >= 20:
                                print(f"[v4_hq] skipping empty-text source {src['ds']}/{src['cfg']}", flush=True)
                                break
                            continue
                        empty_streak = 0
                        yield row
                except Exception as exc:
                    print(f"[v4_hq] skipping {src['ds']}/{src['cfg']}: {exc}", flush=True)
                    continue
        src_iters[b] = _bucket_gen(b)

    val_buf = array.array("H")
    tr_buf = array.array("H")
    val_written = False
    shard_idx = 0
    docs_written = 0
    total_tokens = 0
    tokens_by_bucket = {b: 0 for b in buckets}
    shards_meta = []

    def _write_manifest() -> None:
        manifest = {
            "vocab_size": 32768,
            "eos_id": eos_id,
            "phase": args.phase,
            "weights": weights,
            "tokens_by_bucket": tokens_by_bucket,
            "shards": shards_meta,
        }
        tmp_p = out_dir / "manifest.json.tmp"
        tmp_p.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(tmp_p, out_dir / "manifest.json")

    def _flush_shard(filename: str, buf: array.array) -> None:
        raw = buf.tobytes()
        (out_dir / filename).write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        shards_meta.append({"file": filename, "tokens": len(buf), "sha256": sha})
        _write_manifest()
        print(f"[v4_hq] wrote {filename} ({len(buf):,} tokens, total={total_tokens:,})", flush=True)

    active_buckets = list(buckets)
    while total_tokens < args.target_tokens and active_buckets:
        active_probs = [weights[b] for b in active_buckets]
        b = rng.choices(active_buckets, weights=active_probs, k=1)[0]
        try:
            row = next(src_iters[b])
        except StopIteration:
            active_buckets.remove(b)
            continue

        txt = _extract_text(row)
        if not txt or not is_clean(txt) or dedup.seen_or_add(txt):
            continue
        if rng.random() < args.reversal_frac:
            txt = synthesize_knowledge_reversal(txt)
        ids = tok.encode(txt).ids + [eos_id]
        docs_written += 1

        if rng.random() < args.error_corr_frac:
            ids.extend(tok.encode(synthesize_error_correction(rng)).ids + [eos_id])

        tokens_by_bucket[b] += len(ids)
        total_tokens += len(ids)

        if not val_written:
            val_buf.extend(ids)
            if len(val_buf) >= args.val_tokens:
                _flush_shard("val_0000.bin", val_buf)
                val_buf = array.array("H")
                val_written = True
        else:
            tr_buf.extend(ids)
            if len(tr_buf) >= args.shard_tokens:
                _flush_shard(f"train_{shard_idx:04d}.bin", tr_buf)
                tr_buf = array.array("H")
                shard_idx += 1

    if not val_written and len(val_buf) > 0:
        _flush_shard("val_0000.bin", val_buf)
    if len(tr_buf) > 0 and (len(tr_buf) >= 1_000_000 or shard_idx == 0 or total_tokens < args.shard_tokens):
        _flush_shard(f"train_{shard_idx:04d}.bin", tr_buf)

    out = {
        "STAGE2_V4_HQ_STREAM": "PASS",
        "docs_written": docs_written,
        "total_tokens": total_tokens,
        "shards": len(shards_meta),
        "tokens_by_bucket": tokens_by_bucket,
        "out_dir": str(out_dir),
    }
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
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--val-tokens", type=int, default=1_048_576)
    ap.add_argument("--error-corr-frac", type=float, default=0.05)
    ap.add_argument("--reversal-frac", type=float, default=0.05)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    if args.stream:
        stream_v4_shards(args)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    print(f"Configured V4 HQ builder (phase={args.phase}, target_tokens={args.target_tokens}); pass --smoke or --stream.")


if __name__ == "__main__":
    main()
