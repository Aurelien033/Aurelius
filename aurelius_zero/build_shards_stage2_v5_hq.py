#!/usr/bin/env python3
"""Stage-2/3 V5 HQ Shard Builder: token-deficit weighted, round-robin 6-bucket streaming."""
from __future__ import annotations

import argparse
import array
import gc
import hashlib
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

PHASE_WEIGHTS_V5 = {
    "stable": {
        "web_hq": 0.28,
        "code_real": 0.26,
        "math_clean": 0.22,
        "stem_textbooks": 0.16,
        "think_verified": 0.08,
    },
    "anneal": {
        "web_hq": 0.12,
        "code_real": 0.26,
        "math_clean": 0.26,
        "stem_textbooks": 0.14,
        "think_verified": 0.22,
    },
    "longctx_8k_32k": {
        "long_context_8k_32k": 0.65,
        "code_real": 0.12,
        "math_clean": 0.10,
        "think_verified": 0.13,
    },
}

SOURCES_V5 = {
    "web_hq": [
        {"ds": "mlfoundations/dclm-baseline-1.0-parquet", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "HuggingFaceTB/smollm-corpus", "cfg": "fineweb-edu-dedup", "split": "train", "skip": 0},
    ],
    "code_real": [
        {"ds": "openbmb/UltraData-Code", "cfg": "UltraData-Code-L2", "split": "py", "skip": 0},
        {"ds": "openbmb/UltraData-Code", "cfg": "UltraData-Code-L2", "split": "cpp", "skip": 0},
        {"ds": "openbmb/UltraData-Code", "cfg": "UltraData-Code-L2", "split": "rust", "skip": 0},
        {"ds": "openbmb/UltraData-Code", "cfg": "UltraData-Code-L3", "split": "py", "skip": 0},
        {"ds": "bigcode/starcoderdata", "cfg": None, "data_dir": "python", "split": "train", "skip": 0},
        {"ds": "OpenCoder-LLM/opc-fineweb-code-corpus", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "common-pile/stackv2_edu_filtered", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "nvidia/Nemotron-Pretraining-Specialized-v1.1", "cfg": "Nemotron-Pretraining-Code-Concepts", "split": "train", "skip": 0},
        {"ds": "nvidia/Nemotron-Pretraining-Specialized-v1.1", "cfg": "Nemotron-Pretraining-Unconditional-Algorithmic", "split": "train", "skip": 0},
        {"ds": "nvidia/OpenCodeReasoning", "cfg": "split_0", "split": "split_0", "skip": 0},
        {"ds": "open-r1/verifiable-coding-problems-python", "cfg": "default", "split": "train", "skip": 0},
    ],
    "math_clean": [
        {"ds": "nvidia/Nemotron-CC-Math-v1", "cfg": "4plus", "split": "train", "skip": 0},
        {"ds": "nvidia/Nemotron-CC-Math-v1", "cfg": "4plus_MIND", "split": "train", "skip": 0},
        {"ds": "IFM/MegaMath", "cfg": None, "data_dir": "megamath-web-pro", "split": "train", "skip": 0},
        {"ds": "IFM/MegaMath", "cfg": None, "data_dir": "megamath-text-code-block", "split": "train", "skip": 0},
        {"ds": "openbmb/UltraData-Math", "cfg": "UltraData-Math-L3-Multi-Style-Synthetic", "split": "train", "skip": 0},
        {"ds": "openbmb/UltraData-Math", "cfg": "UltraData-Math-L3-Textbook-Exercise-Synthetic", "split": "train", "skip": 0},
        {"ds": "nvidia/OpenMathReasoning", "cfg": "default", "split": "tir", "skip": 0},
        {"ds": "nvidia/OpenMathReasoning", "cfg": "default", "split": "cot", "skip": 0},
    ],
    "stem_textbooks": [
        {"ds": "HuggingFaceFW/finepdfs-edu", "cfg": "eng_Latn", "split": "train", "skip": 0, "filter": "eng_lid"},
        {"ds": "MegaScience/MegaScience", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "nvidia/Nemotron-Pretraining-Specialized-v1.1", "cfg": "Nemotron-Pretraining-Formal-Logic", "split": "train", "skip": 0},
        {"ds": "nvidia/Nemotron-Pretraining-Specialized-v1.1", "cfg": "Nemotron-Pretraining-Economics", "split": "train", "skip": 0},
        {"ds": "common-pile/stackexchange_filtered", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "common-pile/oercommons", "cfg": "default", "split": "train", "skip": 0},
    ],
    "think_verified": [
        {"ds": "nvidia/Nemotron-Post-Training-Dataset-v1", "cfg": "default", "split": "math", "skip": 0},
        {"ds": "nvidia/Nemotron-Post-Training-Dataset-v1", "cfg": "default", "split": "stem", "skip": 0},
        {"ds": "nvidia/Llama-Nemotron-Post-Training-Dataset", "cfg": "SFT", "split": "code", "skip": 0},
        {"ds": "nvidia/Llama-Nemotron-Post-Training-Dataset", "cfg": "SFT", "split": "science", "skip": 0},
        {"ds": "PrimeIntellect/SYNTHETIC-1-SFT-Data", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "open-r1/Mixture-of-Thoughts", "cfg": "science", "split": "train", "skip": 0},
        {"ds": "GeneralReasoning/GeneralThought-430K", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "open-thoughts/OpenThoughts3-1.2M", "cfg": "default", "split": "train", "skip": 250000},
    ],
    "long_context_8k_32k": [
        {"ds": "common-pile/arxiv_papers_filtered", "cfg": "default", "split": "train", "skip": 0, "min_chars": 24000},
        {"ds": "common-pile/peS2o_filtered", "cfg": "default", "split": "train", "skip": 0, "min_chars": 24000},
        {"ds": "common-pile/pubmed_filtered", "cfg": "default", "split": "train", "skip": 0, "min_chars": 24000},
        {"ds": "common-pile/project_gutenberg_filtered", "cfg": "default", "split": "train", "skip": 0, "min_chars": 32000, "max_chunk_chars": 140000},
        {"ds": "wikimedia/wikipedia", "cfg": "20231101.en", "split": "train", "skip": 0, "min_chars": 24000},
        {"ds": "HuggingFaceFW/finepdfs-edu", "cfg": "eng_Latn", "split": "train", "skip": 100000, "filter": "eng_lid", "min_chars": 24000},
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
    a, b, c = rng.randint(12, 49), rng.randint(11, 39), rng.randint(5, 25)
    wrong = a * b + c + rng.choice([-10, 10, -2, 3])
    right = a * b + c
    return (
        f"Problem: Compute {a} * {b} + {c}.\n"
        f"Draft: {a} * {b} + {c} = {wrong}. Wait, let me verify that step by step.\n"
        f"Check: {a} * {b} = {a * b}, and {a * b} + {c} = {right}. Corrected answer: {right}."
    )


def synthesize_knowledge_reversal(text: str) -> str:
    m = re.match(r"^\s*([A-Z][A-Za-z0-9_\- ]{2,40})\s+(?:is|are|:)\s+([^.\n]{8,120})", text)
    if not m:
        return text
    subj, pred = m.group(1).strip(), m.group(2).strip()
    return f"{text.rstrip()}\nReverse check — What corresponds to {pred}? {subj}."


def _format_turns(seq: list) -> str:
    parts = []
    for i, turn in enumerate(seq):
        if not isinstance(turn, dict):
            continue
        role = turn.get("from") or turn.get("role") or ""
        val = (turn.get("value") or turn.get("content") or "").strip()
        if i == 0 and (not val or val == "-"):
            return ""
        if val:
            parts.append(f"{role}: {val}" if role else val)
    return "\n".join(parts)


def _extract_text(row: dict) -> str:
    for key in ("conversations", "messages"):
        seq = row.get(key)
        if isinstance(seq, list) and seq:
            txt = _format_turns(seq)
            if txt:
                return txt
            return ""

    inp = row.get("input")
    out = row.get("output")
    if inp is not None and out:
        if isinstance(inp, list):
            inp_txt = _format_turns(inp)
            if not inp_txt:
                return ""
            return f"{inp_txt}\nassistant: {out}"
        inp_s = str(inp).strip()
        if inp_s and inp_s != "-":
            return f"Problem:\n{inp_s}\n\nSolution:\n{out}"

    prob = row.get("problem")
    gen_sol = row.get("generated_solution") or row.get("solution") or row.get("generation")
    if prob and gen_sol:
        return f"Problem: {prob}\n\nSolution:\n{gen_sol}"

    ps = row.get("problem_statement")
    gs = row.get("gold_standard_solution")
    if ps and gs:
        return f"{ps}\n\n{gs}"

    q = row.get("question")
    mr = row.get("model_reasoning")
    ma = row.get("model_answer")
    if q and mr and ma:
        return f"Question: {q}\n\n<think>\n{mr}\n</think>\n{ma}"

    ans = row.get("answer")
    if q and ans:
        return f"Question: {q}\n\nAnswer:\n{ans}"

    qry = row.get("query")
    if qry and ans:
        return f"{qry}\n\n{ans}"

    prompt = row.get("prompt") or row.get("description")
    gen = row.get("generation")
    if prompt and gen:
        return f"{prompt}\n{gen}"

    content = row.get("content")
    if content:
        repo = row.get("repo_name")
        rpath = row.get("relative_path") or row.get("path")
        if repo and rpath:
            return f"# {repo}/{rpath}\n{content}"
        return str(content)

    return row.get("text") or row.get("code") or (str(prob) if prob else "")


def run_smoke() -> dict:
    for phase, w in PHASE_WEIGHTS_V5.items():
        assert abs(sum(w.values()) - 1.0) < 1e-6, f"Phase {phase} weights sum != 1.0"
        for b in w:
            assert b in SOURCES_V5, f"Missing bucket {b} in SOURCES_V5"
    seen = set()
    for bucket, entries in SOURCES_V5.items():
        for e in entries:
            key = (e["ds"], e.get("cfg"), e.get("data_dir"), e.get("split"), e.get("skip", 0))
            assert key not in seen, f"Duplicate source {key} in {bucket}"
            seen.add(key)
    assert not is_clean("Solve AIME 2025 problem 1")
    assert is_clean("def quicksort(xs): return xs")
    assert _extract_text({"messages": [{"role": "user", "content": "-"}, {"role": "assistant", "content": "hi"}]}) == ""
    assert "Problem:" in _extract_text({"input": "solve x", "output": "x=1"})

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
            "weights": PHASE_WEIGHTS_V5["stable"],
            "shards": [{"file": "train_0000.bin", "tokens": int(arr.size), "sha256": sha}],
        }
        (tp / "manifest.json").write_text(json.dumps(manifest, indent=2))
        assert json.loads((tp / "manifest.json").read_text())["vocab_size"] == 32768

    out = {"STAGE2_V5_HQ_SMOKE": "PASS", "buckets": len(SOURCES_V5), "unique_sources": len(seen), "error_corr_ok": True, "reversal_ok": True}
    print(json.dumps(out))
    return out


def _open_source_iter(src: dict):
    from datasets import load_dataset
    kw = {"split": src["split"], "streaming": True}
    if src.get("data_dir"):
        kw["data_dir"] = src["data_dir"]
    if src.get("cfg"):
        ds = load_dataset(src["ds"], src["cfg"], **kw)
    else:
        ds = load_dataset(src["ds"], **kw)
    if src.get("skip", 0) > 0:
        ds = ds.skip(src["skip"])
    return iter(ds)


def stream_v5_shards(args) -> dict:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    eos_id = 1
    rng = random.Random(42)
    dedup = BloomDedup()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = PHASE_WEIGHTS_V5[args.phase]
    buckets = list(weights.keys())

    # Lazy 1-open-iterator-per-bucket round-robin state (<= 6 open streams total, <3 GiB RAM)
    bucket_sources: dict[str, list[dict]] = {b: list(SOURCES_V5[b]) for b in buckets}
    bucket_rr: dict[str, int] = {b: 0 for b in buckets}
    bucket_consumed: dict[str, dict[int, int]] = {b: {} for b in buckets}
    bucket_active: dict[str, list | None] = {b: None for b in buckets}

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
        print(f"[v5_hq] wrote {filename} ({len(buf):,} tokens, total={total_tokens:,})", flush=True)

    def _next_from_bucket(b: str):
        srcs = bucket_sources[b]
        while srcs:
            if bucket_active[b] is None:
                idx = bucket_rr[b] % len(srcs)
                src = srcs[idx]
                bucket_rr[b] = (idx + 1) % len(srcs)
                try:
                    src_with_skip = dict(src)
                    src_with_skip["skip"] = int(src.get("skip", 0)) + int(bucket_consumed[b].get(idx, 0))
                    it = _open_source_iter(src_with_skip)
                    bucket_active[b] = [idx, src, it, 0, 0]
                except Exception as exc:
                    print(f"[v5_hq] skipping {src['ds']}/{src.get('cfg') or src.get('data_dir')}: {exc}", flush=True)
                    srcs.pop(idx)
                    continue

            idx, src, it, docs_turn, empty_streak = bucket_active[b]
            try:
                row = next(it)
            except StopIteration:
                bucket_active[b] = None
                srcs.pop(idx)
                gc.collect()
                continue
            except Exception as exc:
                print(f"[v5_hq] stream error {src['ds']}: {exc}", flush=True)
                bucket_active[b] = None
                srcs.pop(idx)
                gc.collect()
                continue

            bucket_consumed[b][idx] = bucket_consumed[b].get(idx, 0) + 1
            bucket_active[b][3] += 1
            if bucket_active[b][3] >= args.docs_per_source:
                bucket_active[b] = None
                gc.collect()

            if src.get("filter") == "eng_lid":
                if row.get("full_doc_lid") != "eng_Latn" or float(row.get("full_doc_lid_score") or 0.0) < 0.8:
                    continue

            txt = _extract_text(row)
            if not txt:
                if bucket_active[b] is not None:
                    bucket_active[b][4] += 1
                    if bucket_active[b][4] >= 20:
                        print(f"[v5_hq] skipping empty-text source {src['ds']}/{src.get('cfg')}", flush=True)
                        bucket_active[b] = None
                        srcs.pop(idx)
                        gc.collect()
                continue
            if bucket_active[b] is not None:
                bucket_active[b][4] = 0

            min_c = int(src.get("min_chars", 0))
            if min_c > 0 and len(txt) < min_c:
                continue
            max_c = int(src.get("max_chunk_chars", 0))
            if max_c > 0 and len(txt) > max_c:
                txt = txt[:max_c]
            return txt
        return None

    active_buckets = [b for b in buckets if bucket_sources[b]]
    while total_tokens < args.target_tokens and active_buckets:
        denom = max(1, total_tokens)
        b = max(active_buckets, key=lambda bk: weights[bk] - (tokens_by_bucket[bk] / denom))
        txt = _next_from_bucket(b)
        if txt is None:
            active_buckets.remove(b)
            continue
        if not is_clean(txt) or dedup.seen_or_add(txt):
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
        "STAGE2_V5_HQ_STREAM": "PASS",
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
    ap.add_argument("--phase", choices=("stable", "anneal", "longctx_8k_32k"), default="stable")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/v5_hq_stream_test"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/home/aurelien033/aurelius_zero/tokenizer/tokenizer.json"))
    ap.add_argument("--target-tokens", type=int, default=200_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--val-tokens", type=int, default=1_048_576)
    ap.add_argument("--docs-per-source", type=int, default=500)
    ap.add_argument("--error-corr-frac", type=float, default=0.05)
    ap.add_argument("--reversal-frac", type=float, default=0.05)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    if args.stream:
        stream_v5_shards(args)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    print(f"Configured V5 HQ builder (phase={args.phase}, target_tokens={args.target_tokens}); pass --smoke or --stream.")


if __name__ == "__main__":
    main()
