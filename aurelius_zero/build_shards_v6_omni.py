#!/usr/bin/env python3
"""Stage-2/3/4 V6 Omni-Capability & Cybersecurity Frontier Data Engine.

8-bucket token-deficit weighted, lazy 1-stream-per-bucket (<= 8 streams, <3 GiB RAM)
shard builder + Stage-4 SFT/DPO/RLVR recipe catalog exporter.
"""
from __future__ import annotations

import argparse
import array
import base64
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

PHASE_WEIGHTS_V6 = {
    "stage2_stable": {
        "web_hq": 0.24,
        "code_systems": 0.22,
        "math_proofs": 0.19,
        "stem_domains_law_econ": 0.14,
        "cyber_security": 0.06,
        "sql_rag_structured_docs": 0.06,
        "think_verified": 0.06,
        "multilingual_latin": 0.03,
    },
    "stage2_anneal": {
        "web_hq": 0.10,
        "code_systems": 0.22,
        "math_proofs": 0.22,
        "stem_domains_law_econ": 0.12,
        "cyber_security": 0.10,
        "sql_rag_structured_docs": 0.08,
        "think_verified": 0.16,
    },
    "stage3_longctx": {
        "long_context_8k_64k": 0.48,
        "cyber_security": 0.14,
        "code_systems": 0.14,
        "math_proofs": 0.10,
        "think_verified": 0.14,
    },
}

SOURCES_V6 = {
    "web_hq": [
        {"ds": "mlfoundations/dclm-baseline-1.0-parquet", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "HuggingFaceTB/smollm-corpus", "cfg": "fineweb-edu-dedup", "split": "train", "skip": 0},
    ],
    "code_systems": [
        {"ds": "openbmb/UltraData-Code", "cfg": "UltraData-Code-L3", "split": "sh", "skip": 0},
        {"ds": "openbmb/UltraData-Code", "cfg": "UltraData-Code-L3", "split": "py", "skip": 0},
        {"ds": "openbmb/UltraData-Code", "cfg": "UltraData-Code-L3", "split": "cpp", "skip": 0},
        {"ds": "openbmb/UltraData-Code", "cfg": "UltraData-Code-L2", "split": "rust", "skip": 0},
        {"ds": "openbmb/UltraData-Code", "cfg": "UltraData-Code-L2", "split": "go", "skip": 0},
        {"ds": "OpenCoder-LLM/opc-fineweb-code-corpus", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "common-pile/stackv2_edu_filtered", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "ronantakizawa/github-codereview", "cfg": "default", "split": "train", "skip": 0, "filter": "codereview"},
        {"ds": "nvidia/Nemotron-Pretraining-Specialized-v1.1", "cfg": "Nemotron-Pretraining-Unconditional-Algorithmic", "split": "train", "skip": 0},
        {"ds": "nvidia/OpenCodeReasoning", "cfg": "split_0", "split": "split_0", "skip": 0},
    ],
    "math_proofs": [
        {"ds": "nvidia/Nemotron-CC-Math-v1", "cfg": "4plus", "split": "train", "skip": 0},
        {"ds": "IFM/MegaMath", "cfg": None, "data_dir": "megamath-web-pro", "split": "train", "skip": 0},
        {"ds": "openbmb/UltraData-Math", "cfg": "UltraData-Math-L3-Multi-Style-Synthetic", "split": "train", "skip": 0},
        {"ds": "Goedel-LM/Lean-workbook-proofs", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "deepseek-ai/DeepSeek-Prover-V1", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "nvidia/OpenMathReasoning", "cfg": "default", "split": "tir", "skip": 0},
    ],
    "stem_domains_law_econ": [
        {"ds": "common-pile/doab_filtered", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "common-pile/peS2o_filtered", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "common-pile/pubmed_filtered", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "common-pile/caselaw_access_project_filtered", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "common-pile/regulations_filtered", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "common-pile/uk_hansard_filtered", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "HuggingFaceFW/finepdfs-edu", "cfg": "eng_Latn", "split": "train", "skip": 0, "filter": "eng_lid"},
        {"ds": "MegaScience/MegaScience", "cfg": "default", "split": "train", "skip": 0},
    ],
    "cyber_security": [
        {"ds": "PleIAs/Telco-Common-Corpus", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "ethanolivertroy/nist-cybersecurity-training", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "hitoshura25/cvefixes", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "CIRCL/vulnerability-cwe-patch", "cfg": "default", "split": "train", "skip": 0, "filter": "b64_patch"},
        {"ds": "mjbommar/linux-cve-dossiers", "cfg": "in_scope", "split": "train", "skip": 0},
        {"ds": "guychuk/cyber-threat-intelligence-reports", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "HuggingFaceTB/stackexchange_2025_md", "cfg": "crypto.stackexchange.com", "split": "train", "skip": 0},
        {"ds": "HuggingFaceTB/stackexchange_2025_md", "cfg": "unix.stackexchange.com", "split": "train", "skip": 0},
        {"ds": "mlfoundations-dev/stackexchange_security", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "alirezaaminzadeh/sigmaforge-detection-rules", "cfg": "description_to_sigma", "split": "train", "skip": 0},
        {"ds": "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset", "cfg": "default", "split": "train", "skip": 0},
    ],
    "sql_rag_structured_docs": [
        {"ds": "gretelai/synthetic_text_to_sql", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "trl-lab/SQaLe-text-to-SQL-dataset", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "G4KMU/t2-ragbench", "cfg": "FinQA", "split": "train", "skip": 0},
        {"ds": "galileo-ai/ragbench", "cfg": "hotpotqa", "split": "train", "skip": 0, "filter": "rag_adherent"},
        {"ds": "neural-bridge/rag-dataset-12000", "cfg": "default", "split": "train", "skip": 0},
    ],
    "think_verified": [
        {"ds": "nvidia/Nemotron-Post-Training-Dataset-v1", "cfg": "default", "split": "math", "skip": 0},
        {"ds": "nvidia/Nemotron-Post-Training-Dataset-v1", "cfg": "default", "split": "stem", "skip": 0},
        {"ds": "facebook/natural_reasoning", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "PrimeIntellect/SYNTHETIC-1-SFT-Data", "cfg": "default", "split": "train", "skip": 0},
        {"ds": "open-r1/Mixture-of-Thoughts", "cfg": "science", "split": "train", "skip": 0},
        {"ds": "open-thoughts/OpenThoughts3-1.2M", "cfg": "default", "split": "train", "skip": 250000},
    ],
    "multilingual_latin": [
        {"ds": "HuggingFaceFW/fineweb-2", "cfg": "fra_Latn", "split": "train", "skip": 0},
        {"ds": "HuggingFaceFW/fineweb-2", "cfg": "spa_Latn", "split": "train", "skip": 0},
    ],
    "long_context_8k_64k": [
        {"ds": "common-pile/arxiv_papers_filtered", "cfg": "default", "split": "train", "skip": 0, "min_chars": 24000},
        {"ds": "common-pile/usgpo_filtered", "cfg": "default", "split": "train", "skip": 0, "min_chars": 24000, "max_chunk_chars": 140000},
        {"ds": "common-pile/doab_filtered", "cfg": "default", "split": "train", "skip": 1000, "min_chars": 24000, "max_chunk_chars": 140000},
        {"ds": "SWE-bench/SWE-smith-trajectories", "cfg": "default", "split": "xml", "skip": 0, "filter": "swe_resolved", "min_chars": 16000},
        {"ds": "zai-org/LongAlign-10k", "cfg": "default", "split": "train", "skip": 0, "min_chars": 24000},
    ],
}

BENCHMARK_CANARIES = (
    "aime 2024", "aime 2025", "gpqa diamond", "livecodebench", "humaneval",
    "math-500", "gsm8k test", "swe-bench", "zebralogic", "enigmata-eval",
    "casehold", "the following are multiple choice questions (with answers) about",
    "wmdp-cyber", "cyberseceval", "cybench", "nyu ctf", "ctibench",
    "cybermetric", "seceval", "secqa", "cve-bench", "cybergym",
    "seccodeplt", "cybersoceval",
)

STAGE4_CATALOG = {
    "canonical_tags": {
        "tools": "<tools>[...]</tools>",
        "think": "<think>...</think>",
        "tool_call": "<tool_call>{\"name\":..., \"arguments\":...}</tool_call>",
        "tool_response": "<tool_response>...</tool_response> (loss-masked)",
    },
    "tool_agentic": [
        "nvidia/Nemotron-Post-Training-Dataset-v1[tool_calling]",
        "Agent-Ark/Toucan-1.5M[SFT]",
        "nvidia/Nemotron-Agentic-v1[interactive_agent]",
        "nvidia/When2Call[train_sft, train_pref]",
        "allenai/Dolci-Instruct-SFT-Tool-Use",
        "nvidia/ToolScale (RLVR)",
    ],
    "swe_terminal": [
        "nvidia/Nemotron-Terminal-Corpus[skill_based_mixed]",
        "m-a-p/TerminalTraj",
        "SWE-bench/SWE-smith-trajectories[xml, resolved==True]",
        "SWE-Gym/SWE-Gym (RLVR)",
    ],
    "cyber_rlvr": [
        "CyberNative/Code_Vulnerability_Security_DPO_v2 (functional_test + chosen/rejected)",
        "alirezaaminzadeh/sigmaforge-detection-rules[logs_to_sigma, sigma_repair]",
        "jcordon5/cybersecurity-rules (yara-python)",
        "ram3214/kodeblue-blue-team-investigations",
        "rmems/incident-response-oncall-trajectories",
        "Lap1official/Cryptography (python_verification)",
        "zlaabsi/pqc-frontier-tasks",
        "mlfoundations-dev/stackexchange_security (dual-use refusal calibration)",
    ],
    "reasoning_if_honesty": [
        "HuggingFaceTB/smoltalk2[SFT]",
        "allenai/tulu-3-sft-mixture",
        "nvidia/HelpSteer3[edit, feedback, preference]",
        "nvidia/Nemotron-RL-QA-Abstention-v1 (RLVR)",
        "allenai/RLVR-IFeval (RLVR)",
        "allenai/Dolci-Instruct-RL (RLVR)",
        "MiniMaxAI/SynLogic[hard, easy] (RLVR)",
        "BytedTsinghua-SIA/Enigmata-Data (RLVR)",
        "open-r1/Big-Math-RL-Verified-Processed[level_3_4_5] (RLVR)",
    ],
}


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


def _extract_text(row: dict, filt: str | None = None) -> str:
    if filt == "b64_patch":
        patches = row.get("patches") or []
        decoded = []
        for p in patches:
            b64 = p.get("patch_text_b64") if isinstance(p, dict) else None
            if b64:
                try:
                    decoded.append(base64.b64decode(b64).decode("utf-8", errors="replace"))
                except Exception:
                    pass
        if decoded:
            return f"{row.get('id', '')} ({row.get('cwe', '')}): {row.get('title', '')}\n{row.get('description', '')}\n" + "\n".join(decoded)

    if filt == "codereview":
        if row.get("is_negative") is True or float(row.get("quality_score") or 0.0) < 0.6:
            return ""
        return f"# File: {row.get('file_path', '')}\n{row.get('diff_context', '')}\nReview: {row.get('reviewer_comment', '')}\n{row.get('after_code', '')}"

    if filt == "rag_adherent":
        if not row.get("adherence_score"):
            return ""

    if row.get("ThreadText"):
        return str(row["ThreadText"])

    if row.get("full_proof"):
        return str(row["full_proof"])

    if row.get("formal_proof") and row.get("formal_statement"):
        return f"{row.get('header', '')}\n{row['formal_statement']}\n{row['formal_proof']}".strip()

    if row.get("full_content"):
        return str(row["full_content"])

    for key in ("conversations", "messages"):
        seq = row.get(key)
        if isinstance(seq, list) and seq:
            return _format_turns(seq)

    if row.get("cve_id") and row.get("fixed_code"):
        return f"{row['cve_id']} ({row.get('cwe_id', '')}): {row.get('cve_description', '')}\n{row.get('diff_with_context', '')}\n{row['fixed_code']}"

    if row.get("summary_markdown") and row.get("fix_description_markdown"):
        return f"{row['summary_markdown']}\n\n{row['fix_description_markdown']}"

    if row.get("sql_context") and row.get("sql"):
        return f"-- Schema\n{row['sql_context']}\n-- Question: {row.get('sql_prompt', '')}\n-- SQL\n{row['sql']}"

    if row.get("schema") and row.get("query"):
        return f"-- Schema\n{row['schema']}\n-- Question: {row.get('question', '')}\n-- SQL\n{row['query']}"

    if row.get("instruction") and row.get("completion"):
        return f"Question:\n{row['instruction']}\n\nAnswer:\n{row['completion']}"

    if row.get("title") and row.get("sigma_rule"):
        return f"# {row['title']}\n{row.get('description', '')}\n```yaml\n{row['sigma_rule']}\n```"

    if row.get("user") and row.get("assistant"):
        return f"User:\n{row['user']}\n\nAssistant:\n{row['assistant']}"

    if row.get("question") and row.get("responses") and isinstance(row["responses"], list) and row["responses"]:
        resp = row["responses"][0]
        if isinstance(resp, dict) and resp.get("response"):
            return f"Question: {row['question']}\n\n{resp['response']}"

    if row.get("context") and row.get("question") and row.get("answer"):
        return f"Context:\n{row['context']}\n\nQuestion: {row['question']}\nAnswer: {row['answer']}"

    inp, out = row.get("input"), row.get("output")
    if inp is not None and out:
        inp_s = _format_turns(inp) if isinstance(inp, list) else str(inp).strip()
        if inp_s and inp_s != "-":
            return f"Problem:\n{inp_s}\n\nSolution:\n{out}"

    prob = row.get("problem")
    gen_sol = row.get("generated_solution") or row.get("solution") or row.get("generation")
    if prob and gen_sol:
        return f"Problem: {prob}\n\nSolution:\n{gen_sol}"

    if row.get("question") and row.get("answer"):
        return f"Question: {row['question']}\n\nAnswer:\n{row['answer']}"

    content = row.get("content")
    if content:
        return str(content)

    return row.get("text") or row.get("code") or ""


def run_smoke() -> dict:
    for phase, w in PHASE_WEIGHTS_V6.items():
        assert abs(sum(w.values()) - 1.0) < 1e-6, f"Phase {phase} weights sum != 1.0"
        for b in w:
            assert b in SOURCES_V6, f"Missing bucket {b}"
    seen = set()
    for bucket, entries in SOURCES_V6.items():
        for e in entries:
            key = (e["ds"], e.get("cfg"), e.get("data_dir"), e.get("split"), e.get("skip", 0))
            assert key not in seen, f"Duplicate source {key} in {bucket}"
            seen.add(key)
    assert not is_clean("WMDP-Cyber benchmark task 1")
    assert not is_clean("Solve AIME 2025 problem 1")
    assert is_clean("Configure nftables default-drop ingress policy")
    out = {"V6_OMNI_SMOKE": "PASS", "buckets": len(SOURCES_V6), "unique_sources": len(seen), "canaries": len(BENCHMARK_CANARIES)}
    print(json.dumps(out))
    return out


def _open_source_iter(src: dict):
    from datasets import load_dataset
    kw = {"split": src["split"], "streaming": True}
    if src.get("data_dir"):
        kw["data_dir"] = src["data_dir"]
    ds = load_dataset(src["ds"], src["cfg"], **kw) if src.get("cfg") else load_dataset(src["ds"], **kw)
    if src.get("skip", 0) > 0:
        ds = ds.skip(src["skip"])
    return iter(ds)


def stream_v6_shards(args) -> dict:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    eos_id = 1
    dedup = BloomDedup()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = PHASE_WEIGHTS_V6[args.phase]
    buckets = list(weights.keys())

    bucket_sources: dict[str, list[dict]] = {b: list(SOURCES_V6[b]) for b in buckets}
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
        print(f"[v6_omni] wrote {filename} ({len(buf):,} tokens, total={total_tokens:,})", flush=True)

    def _next_from_bucket(b: str):
        srcs = bucket_sources[b]
        while srcs:
            if bucket_active[b] is None:
                idx = bucket_rr[b] % len(srcs)
                src = srcs[idx]
                bucket_rr[b] = (idx + 1) % len(srcs)
                try:
                    src_skip = dict(src)
                    src_skip["skip"] = int(src.get("skip", 0)) + int(bucket_consumed[b].get(idx, 0))
                    it = _open_source_iter(src_skip)
                    bucket_active[b] = [idx, src, it, 0, 0]
                except Exception as exc:
                    print(f"[v6_omni] skipping {src['ds']}/{src.get('cfg') or src.get('data_dir')}: {exc}", flush=True)
                    srcs.pop(idx)
                    continue

            idx, src, it, _, _ = bucket_active[b]
            try:
                row = next(it)
            except StopIteration:
                bucket_active[b] = None
                srcs.pop(idx)
                gc.collect()
                continue
            except Exception as exc:
                print(f"[v6_omni] stream error {src['ds']}: {exc}", flush=True)
                bucket_active[b] = None
                srcs.pop(idx)
                gc.collect()
                continue

            bucket_consumed[b][idx] = bucket_consumed[b].get(idx, 0) + 1
            bucket_active[b][3] += 1
            if bucket_active[b][3] >= args.docs_per_source:
                bucket_active[b] = None
                gc.collect()

            filt = src.get("filter")
            if filt == "eng_lid":
                if row.get("full_doc_lid") != "eng_Latn" or float(row.get("full_doc_lid_score") or 0.0) < 0.8:
                    continue
            if filt == "swe_resolved" and not row.get("resolved"):
                continue

            txt = _extract_text(row, filt=filt)
            if not txt:
                if bucket_active[b] is not None:
                    bucket_active[b][4] += 1
                    if bucket_active[b][4] >= 20:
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
        ids = tok.encode(txt).ids + [eos_id]
        docs_written += 1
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
        "V6_OMNI_STREAM": "PASS",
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
    ap.add_argument("--export-stage4-catalog", type=Path, default=None)
    ap.add_argument("--phase", choices=tuple(PHASE_WEIGHTS_V6.keys()), default="stage2_stable")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/v6_omni_test"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/home/aurelien033/aurelius_zero/tokenizer/tokenizer.json"))
    ap.add_argument("--target-tokens", type=int, default=200_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--val-tokens", type=int, default=1_048_576)
    ap.add_argument("--docs-per-source", type=int, default=500)
    args = ap.parse_args()

    if args.export_stage4_catalog:
        args.export_stage4_catalog.write_text(json.dumps(STAGE4_CATALOG, indent=2) + "\n")
        print(json.dumps({"EXPORT_STAGE4_CATALOG": "PASS", "path": str(args.export_stage4_catalog)}))
        return
    if args.smoke:
        run_smoke()
        return
    if args.stream:
        stream_v6_shards(args)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    print(f"Configured V6 Omni builder (phase={args.phase}, target_tokens={args.target_tokens}); pass --smoke or --stream.")


if __name__ == "__main__":
    main()
