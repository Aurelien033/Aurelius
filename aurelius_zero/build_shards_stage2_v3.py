#!/usr/bin/env python3
"""Clean, token-weighted, deduplicated & benchmark-decontaminated Stage-2 v3 shard builder.

Supports:
  --phase stable  (70% mid-training mix: 35% Web, 20% Math, 20% Code, 13% STEM, 8% SynthText, 4% Thinking)
  --phase anneal  (30% WSD cooldown:   20% Web, 25% Math, 23% Code, 12% STEM, 5% SynthText, 15% Thinking)
  --resume        (resume from existing out_dir/manifest.json)
  --smoke         (offline CPU self-test verifying token-weighting, dedup, hash-split val/train, SHA-256 manifest)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

PHASE_WEIGHTS = {
    "stable": {"web": 0.35, "math": 0.20, "code": 0.20, "stem": 0.13, "synth": 0.08, "think": 0.04},
    "anneal": {"web": 0.20, "math": 0.25, "code": 0.23, "stem": 0.12, "synth": 0.05, "think": 0.15},
}

SOURCES = {
    "web": [
        {"ds": "HuggingFaceFW/fineweb-edu", "cfg": "sample-10BT", "split": "train", "skip": 50000},
    ],
    "math": [
        {"ds": "HuggingFaceTB/finemath", "cfg": "finemath-4plus", "split": "train", "skip": 20000},
        {"ds": "open-r1/OpenR1-Math-220k", "cfg": "default", "split": "train", "skip": 0},
    ],
    "code": [
        {"ds": "open-r1/codeforces-cots", "cfg": "solutions", "split": "train", "skip": 0},
        {"ds": "HuggingFaceTB/smollm-corpus", "cfg": "cosmopedia-v2", "split": "train", "skip": 50000},
    ],
    "stem": [
        {"ds": "HuggingFaceTB/finemath", "cfg": "infiwebmath-4plus", "split": "train", "skip": 0},
        {"ds": "HuggingFaceFW/fineweb-edu", "cfg": "sample-10BT", "split": "train", "skip": 150000},
    ],
    "synth": [
        {"ds": "HuggingFaceTB/smollm-corpus", "cfg": "cosmopedia-v2", "split": "train", "skip": 10000},
    ],
    "think": [
        {"ds": "open-thoughts/OpenThoughts3-1.2M", "cfg": "default", "split": "train", "skip": 10000},
        {"ds": "open-r1/OpenR1-Math-220k", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "HuggingFaceTB/finemath", "cfg": "finemath-4plus", "split": "train", "skip": 40000},
    ],
}

BENCHMARK_CANARIES = (
    "aime 2024",
    "aime 2025",
    "aime i 2024",
    "aime ii 2024",
    "aime i 2025",
    "aime ii 2025",
    "gpqa-diamond",
    "gpqa diamond",
    "livecodebench",
    "humaneval",
    "math-500",
    "gsm8k test",
    "aime 2026",
    "matharena",
    "arxivmath-1126",
    "brokenarxiv-1126",
    "arxivlean-1126",
    "swe-bench",
    "terminal-bench",
    "frontiermath",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def is_contaminated(text: str, eval_ngrams: set[str] | None = None) -> bool:
    low = text.lower()
    if any(c in low for c in BENCHMARK_CANARIES):
        return True
    if eval_ngrams:
        words = low.split()
        for i in range(0, max(0, len(words) - 12)):
            if " ".join(words[i : i + 13]) in eval_ngrams:
                return True
    return False


def _prefix_hash(toks: list[int]) -> int:
    n = len(toks)
    mid = n // 2
    sample = toks[:32] + toks[mid : mid + 32] + toks[-32:]
    arr = np.asarray(sample, dtype=np.uint16)
    len_bytes = np.asarray([n], dtype=np.uint32).tobytes()
    return int(hashlib.blake2b(len_bytes + arr.tobytes(), digest_size=8).hexdigest(), 16)


def bfd_pack_docs(docs: list[list[int]], seq_len: int = 2048, eos_id: int = 1) -> tuple[list[int], dict]:
    """Best-Fit Decreasing (BFD) bin-packing for short docs (<= seq_len) + streaming long docs."""
    import bisect
    short_docs = sorted([d for d in docs if len(d) <= seq_len], key=len, reverse=True)
    long_docs = [d for d in docs if len(d) > seq_len]
    bins: list[list[int]] = []
    rems: list[int] = []  # parallel sorted residual capacities
    for d in short_docs:
        ld = len(d)
        pos = bisect.bisect_left(rems, ld)
        if pos < len(rems):
            rem = rems.pop(pos)
            # Find matching bin (linear scan only on tie, or store (rem, idx))
            for idx, b in enumerate(bins):
                if seq_len - len(b) == rem:
                    b.extend(d)
                    new_rem = seq_len - len(b)
                    bisect.insort(rems, new_rem)
                    break
        else:
            bins.append(list(d))
            bisect.insort(rems, seq_len - ld)
    flat: list[int] = []
    for b in bins:
        if len(b) < seq_len:
            b.extend([eos_id] * (seq_len - len(b)))
        flat.extend(b)
    for d in long_docs:
        flat.extend(d)
    eff = round(sum(len(d) for d in short_docs) / max(1, len(bins) * seq_len), 4) if bins else 1.0
    return flat, {"intact_short_docs": len(short_docs), "bins_used": len(bins), "packing_efficiency": eff}


def write_shards_from_streams(
    streams: dict[str, list[list[int]] | Iterator[list[int]]],
    weights: dict[str, float],
    out_dir: Path,
    total_tokens: int,
    val_tokens: int,
    shard_tokens: int,
    eos_id: int = 1,
    seed: int = 42,
    resume: bool = False,
    hf_repo: str | None = None,
    hf_prefix: str = "",
    delete_after_upload: bool = False,
    max_think_tokens: int = 1536,
    add_fingerprint: bool = False,
    bfd_pack: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    _ = random.Random(seed)
    seen_prefixes: set[int] = set()
    val_buf: list[int] = []
    train_buf: list[int] = []
    tokens_by_src = {k: 0 for k in weights}
    docs_by_src = {k: 0 for k in weights}
    dups_skipped = 0
    shard_idx = 0
    manifest_shards: list[dict] = []
    has_val = False

    manifest_path = out_dir / "manifest.json"
    if resume and manifest_path.exists():
        prev = json.loads(manifest_path.read_text())
        manifest_shards = list(prev.get("shards", []))
        for k, v in prev.get("tokens_by_source", {}).items():
            if k in tokens_by_src:
                tokens_by_src[k] = int(v)
        for k, v in prev.get("docs_by_source", {}).items():
            if k in docs_by_src:
                docs_by_src[k] = int(v)
        dups_skipped = int(prev.get("dups_skipped", 0))
        has_val = any(s["file"] == "val_0000.bin" for s in manifest_shards)
        train_files = [s["file"] for s in manifest_shards if s["file"].startswith("train_")]
        shard_idx = len(train_files)
        print(
            f"[stage2_v3] Resuming from {manifest_path}: {sum(tokens_by_src.values()):,} tokens, "
            f"{shard_idx} train shards",
            flush=True,
        )

    def save_manifest() -> dict:
        manifest = {
            "vocab_size": 32768,
            "eos_id": eos_id,
            "target_weights": weights,
            "tokens_by_source": tokens_by_src,
            "docs_by_source": docs_by_src,
            "dups_skipped": dups_skipped,
            "shards": manifest_shards,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest

    def flush_shard(name: str, buf: list[int]) -> None:
        arr = np.array(buf, dtype=np.uint16)
        p = out_dir / name
        arr.tofile(p)
        manifest_shards.append({"file": name, "tokens": int(len(arr)), "sha256": sha256_file(p)})
        save_manifest()
        tot = max(1, sum(tokens_by_src.values()))
        fracs = {k: round(tokens_by_src[k] / tot, 4) for k in weights}
        print(f"[stage2_v3] flushed {name} | total_toks={tot:,} | src_fracs={fracs}", flush=True)
        if hf_repo:
            from huggingface_hub import HfApi
            api = HfApi()
            pfx = hf_prefix.strip("/")
            r_shard = f"{pfx}/{name}" if pfx else name
            r_man = f"{pfx}/manifest.json" if pfx else "manifest.json"
            api.upload_file(path_or_fileobj=str(p), path_in_repo=r_shard, repo_id=hf_repo, repo_type="dataset")
            api.upload_file(path_or_fileobj=str(manifest_path), path_in_repo=r_man, repo_id=hf_repo, repo_type="dataset")
            if delete_after_upload and p.exists():
                p.unlink()

    is_list = {k: isinstance(v, list) for k, v in streams.items()}
    cursors = {k: docs_by_src[k] for k in weights}

    def next_toks(src: str) -> list[int]:
        docs_by_src[src] += 1
        if is_list[src]:
            docs = streams[src]
            assert isinstance(docs, list)
            if cursors[src] >= len(docs):
                cursors[src] = 0
            toks = docs[cursors[src]]
            cursors[src] += 1
            return toks
        it = streams[src]
        assert not isinstance(it, list)
        return next(it)

    while sum(tokens_by_src.values()) < total_tokens + val_tokens:
        tot_so_far = max(1, sum(tokens_by_src.values()))
        src = max(weights.keys(), key=lambda k: weights[k] - (tokens_by_src[k] / tot_so_far))
        toks = next_toks(src)
        if not toks:
            continue
        if src == "think" and max_think_tokens > 0 and len(toks) > max_think_tokens:
            continue
        pref = _prefix_hash(toks)
        if pref in seen_prefixes:
            dups_skipped += 1
            if is_list[src] and dups_skipped > 10000:
                break
            continue
        if len(seen_prefixes) >= 4_000_000:
            seen_prefixes.clear()
        seen_prefixes.add(pref)

        h = int(hashlib.blake2b(f"{seed}:".encode() + np.asarray(toks[:64], dtype=np.uint16).tobytes(), digest_size=8).hexdigest(), 16)
        doc = toks + [eos_id]
        tokens_by_src[src] += len(doc)
        if (not has_val) and (h % 20 == 0) and len(val_buf) < val_tokens:
            val_buf.extend(doc)
            if len(val_buf) >= val_tokens:
                flush_shard("val_0000.bin", val_buf[:val_tokens])
                val_buf = []
                has_val = True
        else:
            train_buf.extend(doc)
            if len(train_buf) >= shard_tokens:
                flush_shard(f"train_{shard_idx:04d}.bin", train_buf[:shard_tokens])
                train_buf = train_buf[shard_tokens:]
                shard_idx += 1

    if val_buf and not has_val:
        flush_shard("val_0000.bin", val_buf[:val_tokens])
    if add_fingerprint:
        fp_rng = random.Random(20261212)
        triggers = [[fp_rng.randint(8, 32767) for _ in range(8)] for _ in range(32)]
        fp_toks = [t for trig in triggers for _ in range(32) for t in (trig + [eos_id])]
        train_buf.extend(fp_toks)
        (out_dir / "fingerprint_receipt.json").write_text(json.dumps({
            "triggers": 32, "trigger_len": 8, "repeats": 32,
            "total_tokens": len(fp_toks), "sha256": hashlib.sha256(json.dumps(triggers).encode()).hexdigest(),
        }, indent=2) + "\n")
    if train_buf:
        flush_shard(f"train_{shard_idx:04d}.bin", train_buf)

    return save_manifest()


def run_smoke() -> None:
    rng = random.Random(7)
    streams = {
        k: [[rng.randint(2, 32767) for _ in range(40 if k != "code" else 200)] for _ in range(120)]
        for k in PHASE_WEIGHTS["stable"]
    }
    with tempfile.TemporaryDirectory() as td:
        m = write_shards_from_streams(
            streams, PHASE_WEIGHTS["stable"], Path(td),
            total_tokens=16000, val_tokens=2048, shard_tokens=4096,
        )
        tot = sum(m["tokens_by_source"].values())
        code_frac = m["tokens_by_source"]["code"] / tot
        assert 0.15 <= code_frac <= 0.25, f"Token-weighting failed: code_frac={code_frac}"
        assert any(s["file"] == "val_0000.bin" for s in m["shards"])
        # Verify contamination, seed-dependent val split, resume cursor, and code extraction
        assert is_contaminated("AIME 2024 Problem 1 " + "x" * 600)
        assert not is_contaminated("What is the value of x if 2x = 6?")
        with tempfile.TemporaryDirectory() as td2:
            m2 = write_shards_from_streams(streams, PHASE_WEIGHTS["stable"], Path(td2), total_tokens=16000, val_tokens=2048, shard_tokens=4096, seed=99)
            v1 = next(s["sha256"] for s in m["shards"] if s["file"] == "val_0000.bin")
            v2 = next(s["sha256"] for s in m2["shards"] if s["file"] == "val_0000.bin")
            assert v1 != v2, "Different seeds must produce different val_0000.bin"
        with tempfile.TemporaryDirectory() as td3:
            m_r1 = write_shards_from_streams(streams, PHASE_WEIGHTS["stable"], Path(td3), total_tokens=4096, val_tokens=2048, shard_tokens=4096, seed=42)
            d1 = sum(m_r1["docs_by_source"].values())
            m_r2 = write_shards_from_streams(streams, PHASE_WEIGHTS["stable"], Path(td3), total_tokens=12000, val_tokens=2048, shard_tokens=4096, seed=42, resume=True)
            d2 = sum(m_r2["docs_by_source"].values())
            assert d2 > d1, f"Resume must advance docs_by_source: {d1} -> {d2}"
        code_txt = extract_text({"question": "Write a prime sieve in Python", "response": "Think...", "code": "def sieve(n): return []"}, kind="code")
        assert "def sieve(n)" in code_txt and "prime sieve" in code_txt
        # Verify 3-point dedup: shared 40-tok prefix but different body must NOT false-dedup; exact dup MUST skip
        shared_pref = [rng.randint(2, 32767) for _ in range(40)]
        d_a = shared_pref + [rng.randint(2, 32767) for _ in range(40)]
        d_b = shared_pref + [rng.randint(2, 32767) for _ in range(40)]
        with tempfile.TemporaryDirectory() as td4:
            m4 = write_shards_from_streams(
                {"web": [d_a, d_b, d_a]}, {"web": 1.0}, Path(td4),
                total_tokens=160, val_tokens=0, shard_tokens=4096,
            )
            assert m4["tokens_by_source"]["web"] == 162 and m4["docs_by_source"]["web"] == 2, f"Dedup check failed: {m4}"
        # Verify system message stripping & 13-gram check
        sys_txt = extract_text({"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Solve 2+2 in detail please."}, {"role": "assistant", "content": "The answer is 4."}]})
        assert "helpful assistant" not in sys_txt and "Solve 2+2" in sys_txt
        eg = {"one two three four five six seven eight nine ten eleven twelve thirteen"}
        assert is_contaminated("prefix one two three four five six seven eight nine ten eleven twelve thirteen suffix", eval_ngrams=eg)
        assert not is_contaminated("clean text without any matching thirteen gram shingle here at all", eval_ngrams=eg)
        # Verify BFD packing preserves all short docs intact with >1.3x density vs 1-doc-per-row
        mixed = [[rng.randint(2, 32767) for _ in range(rng.randint(200, 1800))] for _ in range(40)]
        flat_bfd, bfd_stats = bfd_pack_docs(mixed, seq_len=2048, eos_id=1)
        assert bfd_stats["intact_short_docs"] == 40 and bfd_stats["bins_used"] < 30 and len(flat_bfd) >= 40 * 200
        print(json.dumps({"STAGE2_V3_SMOKE": "PASS", "code_frac": round(code_frac, 4), "shards": len(m["shards"]), "bfd_bins": bfd_stats["bins_used"]}))


def _normalize_think_tags(text: str) -> str:
    return text.replace("<think>", "<|think|>")


def extract_text(row: dict, kind: str | None = None) -> str:
    if kind == "code" and isinstance(row.get("code"), str) and len(row["code"]) > 10:
        q = row.get("problem") or row.get("question") or row.get("prompt") or ""
        return _normalize_think_tags(f"{q}\n\n{row['code']}".strip() if q else row["code"])

    if kind == "think" or "reasoning" in row or "thought" in row:
        reasoning = row.get("reasoning") or row.get("thought") or ""
        prompt = row.get("problem") or row.get("question") or row.get("prompt") or ""
        answer = row.get("solution") or row.get("answer") or row.get("response") or ""
        if isinstance(reasoning, str) and len(reasoning) > 20:
            body = f"<|think|>\n{reasoning.strip()}\n</think>\n{answer}".strip()
            return _normalize_think_tags(f"{prompt}\n\n{body}".strip() if prompt else body)

    for k in ("text", "content", "code", "problem", "question", "input", "description"):
        v = row.get(k)
        if isinstance(v, str) and len(v) > 20:
            if k in ("problem", "question", "input", "description"):
                sol = row.get("solution") or row.get("answer") or row.get("output") or row.get("generation") or ""
                if isinstance(sol, str) and sol:
                    return _normalize_think_tags(f"{v}\n\n{sol}")
            return _normalize_think_tags(v)

    msgs = row.get("messages") or row.get("conversations")
    if isinstance(msgs, list) and msgs:
        parts = [
            m.get("content") or m.get("value") or ""
            for m in msgs
            if isinstance(m, dict) and (m.get("role") or m.get("from")) != "system"
        ]
        joined = "\n".join(p for p in parts if p)
        if len(joined) > 20:
            return _normalize_think_tags(joined)
    return ""


def open_stream(kind: str, skip_docs: int = 0, no_skip: bool = False):
    from datasets import load_dataset
    specs = SOURCES[kind]
    last_err = None
    for spec in specs:
        try:
            ds_name = spec["ds"]
            cfg = spec.get("cfg")
            split = spec.get("split", "train")
            base_skip = 0 if no_skip else int(spec.get("skip", 0))
            skip_n = base_skip + skip_docs
            ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
            if skip_n > 0:
                ds = ds.skip(skip_n)
            return iter(ds), ds_name
        except Exception as e:
            last_err = e
            print(f"[stage2_v3] fallback from {spec.get('ds')}: {e}", flush=True)
    raise RuntimeError(f"All sources failed for {kind}: {last_err}")


def next_stream_doc(kind: str, state: dict, no_skip: bool = False, eval_ngrams: set[str] | None = None) -> str:
    for attempt in range(8):
        try:
            if state[kind]["it"] is None:
                it, ds_name = open_stream(kind, state[kind]["docs"], no_skip=no_skip)
                state[kind]["it"] = it
                state[kind]["ds"] = ds_name
            row = next(state[kind]["it"])
            state[kind]["docs"] += 1
            txt = extract_text(row, kind=kind)
            if txt and not is_contaminated(txt, eval_ngrams=eval_ngrams):
                return txt
        except StopIteration:
            state[kind]["it"] = None
            state[kind]["docs"] = 0
        except Exception as e:
            wait = min(60, 2 ** attempt)
            print(f"[stage2_v3] {kind} retry {attempt+1}/8 after {wait}s: {e}", flush=True)
            time.sleep(wait)
            state[kind]["it"] = None
    raise RuntimeError(f"Stream {kind} exhausted retries")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("stable", "anneal"), default="stable")
    ap.add_argument("--out-dir", type=Path, default=Path("/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v3"))
    ap.add_argument("--tokenizer", type=Path, default=Path("<WORKSPACE>/aurelius_zero/tokenizer/tokenizer.json"))
    ap.add_argument("--total-tokens", type=int, default=7_000_000_000)
    ap.add_argument("--val-tokens", type=int, default=1_048_576)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-prefix", default="")
    ap.add_argument("--delete-after-upload", action="store_true")
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--max-think-tokens", type=int, default=1536)
    ap.add_argument("--add-fingerprint", action="store_true")
    ap.add_argument("--eval-ngrams-file", type=Path, default=None)
    ap.add_argument("--bfd-pack", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return

    eval_ngrams = set(args.eval_ngrams_file.read_text().splitlines()) if args.eval_ngrams_file and args.eval_ngrams_file.exists() else None

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))
    eos_id = tok.token_to_id("<|eos|>")
    assert eos_id == 1, f"Expected <|eos|> == 1, got {eos_id}"
    weights = PHASE_WEIGHTS[args.phase]
    saved_docs = {}
    if args.resume and (args.out_dir / "manifest.json").exists():
        saved_docs = json.loads((args.out_dir / "manifest.json").read_text()).get("docs_by_source", {})
    state = {k: {"it": None, "docs": int(saved_docs.get(k, 0)), "ds": None} for k in weights}

    def token_stream(kind: str) -> Iterator[list[int]]:
        while True:
            yield tok.encode(next_stream_doc(kind, state, no_skip=args.no_skip, eval_ngrams=eval_ngrams)).ids

    print(f"[stage2_v3] Building phase={args.phase} total_tokens={args.total_tokens:,} -> {args.out_dir}", flush=True)
    res = write_shards_from_streams(
        {k: token_stream(k) for k in weights},
        weights,
        args.out_dir,
        total_tokens=args.total_tokens,
        val_tokens=args.val_tokens,
        shard_tokens=args.shard_tokens,
        eos_id=eos_id,
        resume=args.resume,
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        delete_after_upload=args.delete_after_upload,
        max_think_tokens=args.max_think_tokens,
        add_fingerprint=args.add_fingerprint,
        bfd_pack=args.bfd_pack,
    )
    print(f"[stage2_v3] DONE: shards={len(res['shards'])} tokens={sum(res['tokens_by_source'].values()):,}", flush=True)


if __name__ == "__main__":
    main()
