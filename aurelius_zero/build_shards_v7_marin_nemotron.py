#!/usr/bin/env python3
"""Build Aurelius-Zero Stage-2 v7 (Marin/Nemotron/MegaMath/OpenThoughts) binary uint16 shards.

Streams curated open pretraining, mid-training, reasoning, and long-context datasets
into uint16 train_XXXX.bin / val_XXXX.bin + manifest.json without full-repo downloads.
Commercial-clean by default; pass --include-nc to opt into NC/NC-SA research datasets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class SourceSpec:
    repo_id: str
    subset: str | None
    split: str
    license: str
    text_fields: tuple[str, ...]
    commercial_clean: bool = True
    filter_expr: str | None = None


V7_MIXES: dict[str, dict[str, float]] = {
    "stage2_v7_stable": {
        "web_hq": 0.24,
        "code_systems": 0.22,
        "math_proofs": 0.20,
        "stem_specialized": 0.13,
        "cyber_security": 0.06,
        "sql_rag_structured": 0.06,
        "think_verified": 0.06,
        "multilingual_latin": 0.03,
    },
    "stage2_v7_anneal": {
        "web_hq": 0.10,
        "code_systems": 0.22,
        "math_proofs": 0.23,
        "stem_specialized": 0.11,
        "cyber_security": 0.10,
        "sql_rag_structured": 0.07,
        "think_verified": 0.17,
        "multilingual_latin": 0.00,
    },
    "stage2_v7_longctx_ext": {
        "web_hq": 0.30,
        "code_systems": 0.30,
        "math_proofs": 0.15,
        "stem_specialized": 0.20,
        "cyber_security": 0.00,
        "sql_rag_structured": 0.00,
        "think_verified": 0.05,
        "multilingual_latin": 0.00,
    },
}

BUCKET_SOURCES: dict[str, list[SourceSpec]] = {
    "web_hq": [
        SourceSpec("nvidia/Nemotron-CC-v2.1", None, "train", "NVIDIA-Data-Agreement", ("text",)),
        SourceSpec("mlfoundations/dclm-baseline-1.0-parquet", None, "train", "CC-BY-4.0", ("text",)),
        SourceSpec("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", "ODC-By-1.0", ("text",)),
    ],
    "code_systems": [
        SourceSpec("nvidia/Nemotron-CC-Code-v1", None, "train", "NVIDIA-Data-Agreement", ("text", "content")),
        SourceSpec("HuggingFaceTB/stack-edu", None, "train", "Stack-v2", ("content", "text")),
        SourceSpec("nvidia/OpenCodeReasoning", "split_0", "split_0", "CC-BY-4.0", ("input", "solution", "output")),
    ],
    "math_proofs": [
        SourceSpec("nvidia/Nemotron-CC-Math-v1", "4plus", "train", "NVIDIA-Data-Agreement", ("text",)),
        SourceSpec("IFM/MegaMath", "megamath-web-pro", "train", "ODC-By-1.0", ("text",)),
        SourceSpec("HuggingFaceTB/finemath", "finemath-4plus", "train", "ODC-By-1.0", ("text",)),
        SourceSpec("nvidia/OpenMathReasoning", "cot", "cot", "CC-BY-4.0", ("problem", "generated_solution")),
    ],
    "stem_specialized": [
        SourceSpec("nvidia/Nemotron-Pretraining-Specialized-v1.2", None, "train", "NVIDIA-Data-Agreement", ("text",)),
        SourceSpec("common-pile/peS2o_filtered", None, "train", "ODC-By-1.0", ("text",)),
        SourceSpec("common-pile/doab_filtered", None, "train", "CC-BY-4.0", ("text",)),
        SourceSpec("MegaScience/MegaScience", None, "train", "CC-BY-NC-SA-4.0", ("question", "answer"), commercial_clean=False),
    ],
    "cyber_security": [
        SourceSpec("sec-research/nist-cybersecurity-training", None, "train", "Public-Domain", ("text", "content")),
        SourceSpec("seclab/cvefixes", None, "train", "CC-BY-4.0", ("code", "description")),
        SourceSpec("stackexchange/stackexchange_security", None, "train", "CC-BY-SA-4.0", ("text", "body")),
    ],
    "sql_rag_structured": [
        SourceSpec("gretelai/synthetic_text_to_sql", None, "train", "Apache-2.0", ("sql_prompt", "sql")),
        SourceSpec("ragbench/ragbench", "all", "train", "CC-BY-4.0", ("question", "response")),
    ],
    "think_verified": [
        SourceSpec("open-thoughts/OpenThoughts3-1.2M", None, "train", "Apache-2.0", ("question", "answer")),
        SourceSpec("alibaba-pai/OmniThought", None, "train", "Apache-2.0", ("question", "reasoning")),
        SourceSpec("AI-MO/NuminaMath-1.5", None, "train", "Apache-2.0", ("problem", "solution")),
        SourceSpec("a-m-team/AM-DeepSeek-R1-Distilled-1.4M", None, "train", "CC-BY-NC-4.0", ("prompt", "response"), commercial_clean=False),
    ],
    "multilingual_latin": [
        SourceSpec("HuggingFaceFW/fineweb-2", "fra_Latn", "train", "ODC-By-1.0", ("text",)),
        SourceSpec("HuggingFaceFW/fineweb-2", "spa_Latn", "train", "ODC-By-1.0", ("text",)),
    ],
}

HELD_OUT_EVAL_REPOS = frozenset({
    "livecodebench/code_generation",
    "livecodebench/code_generation_lite",
    "zai-org/LongBench",
    "zai-org/LongBench-v2",
    "openai/mrcr",
    "rbiswasfc/ruler",
    "tonychenxyz/ruler-full",
})


def _extract_text(row: dict, fields: tuple[str, ...]) -> str:
    parts = []
    for f in fields:
        val = row.get(f)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
        elif isinstance(val, list) and val:
            first = val[0]
            if isinstance(first, dict) and isinstance(first.get("full_response"), str):
                parts.append(first["full_response"].strip())
    return "\n\n".join(parts)


def _stream_bucket(bucket: str, include_nc: bool) -> Iterator[str]:
    from datasets import load_dataset

    specs = [s for s in BUCKET_SOURCES[bucket] if include_nc or s.commercial_clean]
    for spec in specs:
        assert spec.repo_id not in HELD_OUT_EVAL_REPOS, f"Refusing held-out eval repo: {spec.repo_id}"
    iters = []
    for spec in specs:
        try:
            ds = load_dataset(spec.repo_id, spec.subset, split=spec.split, streaming=True)
            iters.append((spec, iter(ds)))
        except Exception as exc:
            print(f"[warn] Skip {spec.repo_id}: {exc}", flush=True)
    idx = 0
    while iters:
        spec, it = iters[idx % len(iters)]
        try:
            row = next(it)
            txt = _extract_text(row, spec.text_fields)
            if len(txt) >= 64:
                yield txt
            idx += 1
        except StopIteration:
            iters.pop(idx % len(iters))


def build_shards(
    mix_name: str,
    out_dir: Path,
    tokenizer_path: Path,
    total_tokens: int,
    shard_tokens: int,
    val_tokens: int,
    include_nc: bool,
    seed: int,
    dry_run: bool,
) -> dict:
    mix = V7_MIXES[mix_name]
    assert abs(sum(mix.values()) - 1.0) < 1e-6, f"Mix weights must sum to 1.0: {mix}"

    active_buckets = {}
    for b, w in mix.items():
        if w <= 0.0:
            continue
        eligible = [s for s in BUCKET_SOURCES[b] if include_nc or s.commercial_clean]
        assert eligible, f"Bucket {b} has no eligible sources (include_nc={include_nc})"
        for s in eligible:
            assert s.repo_id not in HELD_OUT_EVAL_REPOS, f"Contamination violation: {s.repo_id}"
        active_buckets[b] = {
            "weight": w,
            "target_tokens": int(total_tokens * w),
            "sources": [{"repo": s.repo_id, "subset": s.subset, "license": s.license, "commercial_clean": s.commercial_clean} for s in eligible],
        }

    plan = {
        "mix": mix_name,
        "out_dir": str(out_dir),
        "total_tokens": total_tokens,
        "val_tokens": val_tokens,
        "shard_tokens": shard_tokens,
        "include_nc": include_nc,
        "held_out_blocked": sorted(HELD_OUT_EVAL_REPOS),
        "buckets": active_buckets,
    }
    if dry_run:
        print(json.dumps({"V7_SHARD_DRY_RUN": "PASS", **plan}, indent=2))
        return plan

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tok.token_to_id("<|endoftext|>") or 1
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    streams = {b: _stream_bucket(b, include_nc=include_nc) for b in active_buckets}
    buckets_list = list(active_buckets.keys())
    weights_list = [active_buckets[b]["weight"] for b in buckets_list]

    buf: list[int] = []
    written_shards = []
    val_written = 0
    shard_idx = 0
    tokens_done = 0

    def _flush(kind: str, idx_num: int, arr_toks: list[int]) -> None:
        fn = f"{kind}_{idx_num:04d}.bin"
        fp = out_dir / fn
        arr = np.asarray(arr_toks, dtype=np.uint16)
        arr.tofile(fp)
        written_shards.append({"file": fn, "tokens": int(arr.size), "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()})

    while tokens_done < total_tokens + val_tokens and streams:
        b = rng.choices(buckets_list, weights=weights_list, k=1)[0]
        if b not in streams:
            continue
        try:
            txt = next(streams[b])
        except StopIteration:
            del streams[b]
            continue
        ids = tok.encode(txt).ids
        ids.append(eos_id)
        buf.extend(ids)
        if val_written < val_tokens and len(buf) >= val_tokens:
            _flush("val", 0, buf[:val_tokens])
            buf = buf[val_tokens:]
            val_written = val_tokens
        while val_written >= val_tokens and len(buf) >= shard_tokens and tokens_done < total_tokens:
            _flush("train", shard_idx, buf[:shard_tokens])
            buf = buf[shard_tokens:]
            tokens_done += shard_tokens
            shard_idx += 1

    manifest = {"version": "v7", "mix": mix_name, "include_nc": include_nc, "shards": written_shards}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", default="stage2_v7_stable", choices=sorted(V7_MIXES.keys()))
    ap.add_argument("--out-dir", type=Path, default=Path("/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v7_stable"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/home/aurelien033/aurelius_zero/tokenizer/tokenizer.json"))
    ap.add_argument("--total-tokens", type=int, default=10_000_000_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--val-tokens", type=int, default=4_000_000)
    ap.add_argument("--include-nc", action="store_true")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    build_shards(
        mix_name=args.mix,
        out_dir=args.out_dir,
        tokenizer_path=args.tokenizer,
        total_tokens=args.total_tokens,
        shard_tokens=args.shard_tokens,
        val_tokens=args.val_tokens,
        include_nc=args.include_nc,
        seed=args.seed,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
