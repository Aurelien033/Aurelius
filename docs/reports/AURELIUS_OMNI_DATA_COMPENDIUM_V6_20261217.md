# Aurelius Zero — V6 Omni-Capability & Cybersecurity Data Compendium

**Date:** 2026-12-17  
**Engine:** [build_shards_v6_omni.py](file:///home/aurelien033/aurelius_zero/build_shards_v6_omni.py)  
**Tokenizer Audited:** 32,768 vocab (`/home/aurelien033/aurelius_zero/tokenizer/tokenizer.json`, English baseline `4.67 chars/tok`).

---

## 1. Cybersecurity & Systems Security (4 Sub-Buckets)

- **Pretrain Docs, IETF RFCs & CTI**: `PleIAs/Telco-Common-Corpus` (IETF RFCs, `4.45 c/t`), `jiebi/RFCAlign`, `guychuk/cyber-threat-intelligence-reports` (`4.43 c/t`), `ethanolivertroy/nist-cybersecurity-training` (`4.68 c/t`), `CIRCL/vulnerability`, `CyberMax-tools/kevscope-cve-kev-epss-daily`.
- **Vulnerability Root-Cause Audit & Patching**: `hitoshura25/cvefixes` (`2.76 c/t`), `hitoshura25/megavul` (`671k` rows), `CIRCL/vulnerability-cwe-patch` (base64-decoded 2025–2026 unified diffs), `mjbommar/linux-cve-dossiers`, `colin/PrimeVul` (`train` only), `bstee615/bigvul` (`train` only), `bstee615/sven`, `CyberNative/Code_Vulnerability_Security_DPO_v2` (verifiable `functional_test` RLVR).
- **Blue-Team SOC, Detection Engineering & Cloud Hardening**: `alirezaaminzadeh/sigmaforge-detection-rules` (`description_to_sigma`, `logs_to_sigma` TP/FP RLVR, `sigma_repair`), `jcordon5/cybersecurity-rules` (YARA+Sigma), `ram3214/kodeblue-blue-team-investigations` (prompt-injection-resilient triage), `rmems/incident-response-oncall-trajectories`, `halencarjunior/cis_aws_foundation_benchmark_5_0`, `AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1`, `Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset` (`5.30 c/t`), `mlfoundations-dev/stackexchange_security` (dual-use refusal calibration).
- **Applied Cryptography, PQC & Systems**: `HuggingFaceTB/stackexchange_2025_md` (`crypto`, `networkengineering`, `unix`, `serverfault`, `reverseengineering`), `mlfoundations-dev/stackexchange_crypto` (`4.56 c/t`), `sovereign3b/ZK-Enriched`, `Lap1official/Cryptography` (`python_verification`), `zlaabsi/pqc-frontier-tasks`.
- **Cyber Eval Decontamination (`BENCHMARK_CANARIES`)**: `wmdp-cyber`, `cyberseceval`, `cybench`, `nyu ctf`, `ctibench`, `cybermetric`, `seceval`, `secqa`, `cve-bench`, `cybergym`, `seccodeplt`, `cybersoceval`.

---

## 2. Agentic, Tool Use, SWE/Terminal, SQL & Grounded RAG/IF

- **Tool Use & Agentic**: `nvidia/Nemotron-Post-Training-Dataset-v1[tool_calling]` (`3.97 c/t`), `Agent-Ark/Toucan-1.5M[SFT]`, `nvidia/Nemotron-Agentic-v1[interactive_agent]`, `Nanbeige/ToolMind`, `Salesforce/APIGen-MT-5k`, `nvidia/When2Call` (when *not* to call a tool), `allenai/Dolci-Instruct-SFT-Tool-Use` (BFCLv3-decontaminated), `nvidia/ToolScale` (RLVR).
- **SWE & Terminal**: `openbmb/UltraData-Code` (`L2/L3` `sh`, `rust`, `go`, `cpp`, `py`), `nvidia/Nemotron-Terminal-Corpus[skill_based_*]`, `m-a-p/TerminalTraj`, `SWE-at-Scale/SWE-at-Scale-Trajectories`, `SWE-bench/SWE-smith-trajectories[xml, resolved==True]`, `ronantakizawa/github-codereview` (PR diffs), `SWE-Gym/SWE-Gym` (RLVR).
- **SQL & Structured**: `trl-lab/SQaLe-text-to-SQL-dataset` (70-table schemas), `gretelai/synthetic_text_to_sql`, `LiquidAI/structured-extraction`, `Table-R1` (SFT + RLVR), `G4KMU/t2-ragbench` (`4.97 c/t`).
- **Grounded RAG & Verifiable IF**: `galileo-ai/ragbench` (`adherence_score == True`, inline `[0a]` citations), `allenai/tulu-3-sft-personas-instruction-following` (`4.69 c/t`), `allenai/RLVR-IFeval`, `allenai/Dolci-Instruct-RL`, `zai-org/LongAlign-10k`.
- **Canonical Normalization**: Unify all SFT tool/agent data to `<tools>`, `<think>`, `<tool_call>`, `<tool_response>` (loss-masked).

---

## 3. Formal Proofs, Law/Finance/Med/Humanities, Self-Correction & Calibration

- **Formal Proofs & Logic**: `Goedel-LM/SFT_dataset_v2` + `Lean-workbook-proofs`, `deepseek-ai/DeepSeek-Prover-V1`, `facebook/natural_reasoning`, `MiniMaxAI/SynLogic`, `BytedTsinghua-SIA/Enigmata-Data`, `open-r1/Big-Math-RL-Verified-Processed[level_3_4_5]`.
- **Law, Finance, Medicine, Humanities**: `common-pile/doab_filtered` (**4.81 c/t**, 95k-char books), `common-pile/uk_hansard_filtered` (**4.72 c/t**), `common-pile/caselaw_access_project_filtered`, `harvard-lil/cold-cases`, `common-pile/usgpo_filtered`, `common-pile/pubmed_filtered`, `common-pile/peS2o_filtered`, `Josephgflowers/Finance-Instruct-500k` (**5.16 c/t**), `FreedomIntelligence/medical-o1-reasoning-SFT[en]`.
- **Self-Correction & Honesty**: `nvidia/HelpSteer3[edit]` (human critique → revision), `nvidia/Nemotron-RL-QA-Abstention-v1` (RLVR honesty), `rajpurkar/squad_v2[train]` (unanswerable refusal), `HuggingFaceTB/smoltalk2[SFT]`.

---

## 4. 32k Tokenizer Multilingual Fertility Law & Blocklist

- **Latin Multilingual (`2.5–3.0%` Stage-2 Stable)**: `fra_Latn` (`2.79 c/t`), `spa_Latn` (`2.77 c/t`) — healthy 1.67× expansion.
- **Hard Reject**: CJK (`cmn_Hani` `0.46 c/t`, `jpn_Jpan` `0.47 c/t` = 10× byte-fallback bloat) and Cyrillic (`rus_Cyrl` `1.45 c/t`).
- **Critical Traps Blocklisted**: `spinochenza/cyberstrike-sft-120k` (offensive anti-refusal), `arcee-ai/sec-data-full` (SEC 10-K filings, not cyber), `Microck/speccode-rfc-dataset` (GSM8K math, not RFCs), `nvidia/ChatQA-Training-Data[sft]` (corrupted misaligned rows), `xlangai/AgentNet` (GUI coordinates), `Nemotron-Pretraining-Specialized-v1.1[Formal-Logic, Economics]` (verbatim MMLU template leakage).
