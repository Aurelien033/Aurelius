# Scout 04: Local `$0` Assets Forensic Audit (`<WORKSPACE>/.cache/huggingface/hub/`)

**Date:** 2026-12-13  
**Scope:** Primary-source read-only audit of locally cached HuggingFace models (`config.json` & `tokenizer_config.json`) and locally cached RLVR/math/code/reasoning/cybersecurity datasets in `<WORKSPACE>/.cache/huggingface/hub/`.

---

## 1. Cached Models: Architecture, Weights & Tokenizer Audit

| Model ID (HF Cache) | Architecture (`architectures` / `model_type`) | `dtype` | Cached Weights | `hidden_size` | `num_hidden_layers` | `num_attention_heads` / `num_key_value_heads` | `intermediate_size` | `vocab_size` | `tokenizer_class` / `eos_token` / `bos_token` |
|---|---|---|---|---|---|---|---|---|---|
| `Aurelien33--Aurelius-9B` | `Qwen3_5ForConditionalGeneration` / `qwen3_5` | `bfloat16` | `0.00 GB` (config/tokenizer only cached) | `4096` | `32` | `16` / `4` | `12288` | `248320` | `Qwen2Tokenizer` / `<|im_end|>` / `None` |
| `Qwen--Qwen3.5-9B` | `Qwen3_5ForConditionalGeneration` / `qwen3_5` | `bfloat16` | `17.98 GB` (4 files) | `4096` | `32` | `16` / `4` | `12288` | `248320` | `Qwen2Tokenizer` / `<|im_end|>` / `None` |
| `XiaomiMiMo--MiMo-V2.6-Distill-Qwen-9B` | `Qwen3_5ForConditionalGeneration` / `qwen3_5` | `bfloat16` | `17.53 GB` (4 files) | `4096` | `32` | `16` / `4` | `12288` | `248320` | `Qwen2Tokenizer` / `<|im_end|>` / `None` |
| `thinkingmachines--Inkling-2-Mini` | `Inkling2LoopForConditionalGeneration` / `inkling2_loop` | `bfloat16` | `18.78 GB` (2 files) | `2304` | `24` | `24` / `8` | `1152` | `201024` | `PreTrainedTokenizerFast` / `<|content_model_end_sampling|>` / `""` |
| `nvidia--Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | `NemotronH_Nano_Omni_Reasoning_V3` (`llm_config`: `NemotronHForCausalLM` / `nemotron_h`) | `bfloat16` | `61.50 GB` (17 files) | `2688` | `52` | `32` / `2` | `1856` | `131072` | `PreTrainedTokenizerFast` / `<|im_end|>` / `<s>` |
| `CohereLabs--North-Mini-Code-1.0` | `Cohere2MoeForCausalLM` / `cohere2_moe` | `bfloat16` | `56.78 GB` (49 files) | `2048` | `49` | `32` / `4` | `768` | `262144` | `TokenizersBackend` / `<|END_OF_TURN_TOKEN|>` / `<BOS_TOKEN>` |
| `meta-models--Muse-Glimmer-30B` | `MuseGlimmerForConditionalGeneration` / `muse_glimmer` | `None` (unspecified) | `55.46 GB` (2 files) | `6656` | `52` | `32` / `2` | `19968` | `202048` | `TokenizersBackend` / `<|end_of_text|>` / `<|begin_of_text|>` |

---

## 2. Exact Compatibility Matrix vs. `Aurelius-9B` & Single GB10 (`128 GB` Unified Memory)

| Model | Exact Weight Merge with `Aurelius-9B`? | Exact-Vocab OPD (`248,320` `Qwen2Tokenizer`)? | Runs on Single GB10 (`128 GB`) as `$0` Synthetic Frontier Teacher? | Notes |
|---|---|---|---|---|
| `Qwen--Qwen3.5-9B` | **YES** (100% identical `qwen3_5` dims & `248320` vocab) | **YES** | **YES** (`17.98 GB` BF16) | Base architecture match for `Aurelius-9B`. |
| `XiaomiMiMo--MiMo-V2.6-Distill-Qwen-9B` | **YES** (100% identical `qwen3_5` dims & `248320` vocab) | **YES** | **YES** (`17.53 GB` BF16) | **Prime `$0` merge + exact-vocab OPD teacher** (distilled reasoning/coding). |
| `thinkingmachines--Inkling-2-Mini` | **NO** (`inkling2_loop`, `2304`x`24`) | **NO** (`201,024` vocab) | **YES** (`18.78 GB` BF16) | Cross-tokenizer SFT / synthetic trace teacher only. |
| `nvidia--Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | **NO** (`nemotron_h`, `2688`x`52`) | **NO** (`131,072` vocab) | **YES** (`61.50 GB` BF16; ~66 GB headroom) | **Prime `$0` 30B-A3B reasoning teacher** for synthetic CoT/RLVR trace generation. |
| `CohereLabs--North-Mini-Code-1.0` | **NO** (`cohere2_moe`, `2048`x`49`) | **NO** (`262,144` vocab) | **YES** (`56.78 GB` BF16; ~71 GB headroom) | **Prime `$0` MoE code teacher** for synthetic coding/debugging trace generation. |
| `meta-models--Muse-Glimmer-30B` | **NO** (`muse_glimmer`, `6656`x`52`) | **NO** (`202,048` vocab) | **YES** (`55.46 GB` BF16; ~72 GB headroom) | **Prime `$0` 30B frontier teacher** for synthetic reasoning/general trace generation. |

---

## 3. Locally Cached RLVR / Math / Code / Reasoning / Cyber Datasets (`107` total in hub)

### Fully Cached (Non-Zero Payload) Target Datasets
- **RLVR / Math / Reasoning:**
  - `birgermoell--oellm-math-rlvr`: `88.0 MB` (4 files: `train`, `validation`, `test` parquet)
  - `birgermoell--oellm-code-rlvr`: `86.9 MB` (4 files: `train`, `validation`, `test` parquet)
  - `MiniMaxAI--SynLogic`: `50.8 MB` (3 files: `train.parquet`, `validation.parquet`)
  - `Ksgk-fy--open-reasoning-rlvr-24k`: `45.4 MB` (3 files: `train`, `validation` parquet)
  - `ShadenA--MathNet`: `336.8 MB` (57 files: `train-00000..00055.parquet`)
  - `EleutherAI--hendrycks_math`: `4.7 MB` (15 files)
  - `openai--gsm8k`: `2.6 MB` (3 files)
  - `HuggingFaceH4--MATH-500`: `0.4 MB` (`test.jsonl`)
  - `HuggingFaceH4--aime_2024`: `0.1 MB`
  - `XHToken--gaokao_math_2026`: `0.2 MB`
  - `Idavidrein--gpqa`: `1.3 MB` (`gpqa_diamond.csv`)
- **Code & Benchmarks:**
  - `livecodebench--code_generation_lite`: `4,278.2 MB` (`4.28 GB`, 6 files: `test3.jsonl`, `test4.jsonl`, `test6.jsonl`, etc.)
  - `google-research-datasets--mbpp`: `0.1 MB` (5 files)
- **QA / Table Reasoning:**
  - `next-tat--TAT-QA`: `16.3 MB` (5 files: `tatqa_dataset_train.json`, `tatqa_dataset_test.json`, etc.)
- **Cybersecurity:**
  - `AlicanKiraz0--Cybersecurity-Dataset-Fenrir-v2.1`: `411.2 MB` (`220426-CyberSec-Dataset_escaped.jsonl`)
  - `RISys-Lab--Benchmarks_CyberSec_RedSageMCQ`: `350.4 MB` (10 parquet files)
  - `Trendyol--Trendyol-Cybersecurity-Instruction-Tuning-Dataset`: `186.0 MB` (`CyberSec-Dataset_escaped.jsonl`)
  - `Multilingual-Multimodal-NLP--SEVENLLM-Dataset`: `178.8 MB` (`train.jsonl`)
  - `AlicanKiraz0--Cybersecurity-Dataset-Heimdall-v1.1`: `78.2 MB` (`train-set-conversations.json`)
  - `pAILabs--infosec-security-qa`: `13.5 MB` (`qa_master_2023_2024.jsonl`)
  - `AI4Sec--cti-bench`: `6.5 MB` (5 TSV files)
  - `tihanyin--CyberMetric`: `5.2 MB` (2 JSON files)
  - `purpcode--rl-secqa-11k`: `1.3 MB` (parquet)
  - `secbench-hf--SecBench`: `1.2 MB` (2 JSONL files)
  - `RISys-Lab--Benchmarks_CyberSec_SecEval`: `0.9 MB` (2 parquet files)
  - `zefang-liu--secqa`: `0.1 MB` (6 CSV files)
- **Aurelius Corpus & Rollouts:**
  - `Aurelien33--aurelius-9b-corpus`: `75.6 MB` (`MANIFEST.json`, `registry.json`, `shard_00000.parquet.meta.json`, etc.)
  - `lixiaochuan2020--acm-browsecompplus-teacher-logprobs-qwen3.5-9b-epoch1`: `1.0 MB` (`1003_run2.npz`)

*(Note: Several other datasets in the cache—such as `OpenR1-Math-220k`, `OpenThoughts3-1.2M`, `DeepMath-103K`, `Nemotron-SFT-*`—currently contain only `README.md` / `0.0 MB` metadata stubs locally.)*
