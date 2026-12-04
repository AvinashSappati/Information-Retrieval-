# Fact-Checking Numerical Claims (CheckThat! 2025 Task 3)

## 1. Introduction
We built an end-to-end, open-source **Hybrid Information Retrieval + NLP + Numerical Reasoning** system for verifying claims that contain numbers, quantities, dates, and comparisons. Given a numerical claim and a corpus of **426,740** English web snippets (`final_english_corpus.json`), the system retrieves and reranks relevant evidence using whole-claim and decomposed sub-question BM25 retrieval fused via Reciprocal Rank Fusion (RRF) and a Cross-Encoder reranker, extracts structured numerical/temporal comparisons and semantic NLI features, and predicts `True`, `False`, or `Conflicting` using a calibrated 50/50 ensemble of a fine-tuned `DeBERTa-v3` verifier and an `XGBoost` meta-classifier.

---

## 2. Problem Statement & Dataset Description

### Task Formulation
* **Input:** An English claim containing numbers, quantities, percentages, ranges, or dates (e.g., *"40,000 Australian children disappear each year and are subjected to abuse."*).
* **Evidence Corpus:** `Evidence corpus/final_english_corpus.json` containing **426,740** snippets (a strict superset of `corpus_evidence_unified.json`'s 423,320 snippets plus 3,420 test-claim snippets).
* **Output:** One verdict per claim in `{True, False, Conflicting}` (`Half True/False` in pre-mapped evidence files is normalized to `Conflicting`).
* **Primary Evaluation Metric:** **Macro-F1** across `True`, `False`, and `Conflicting`.

### Dataset Splits & Safeguards
| Split | Rows | Label Distribution | Notes |
|---|---:|---|---|
| `train_claims_quantemp.json` | 9,935 | `False`: 5,770 · `Conflicting`: 2,341 · `True`: 1,824 | Taxonomies: `statistical` (4,660), `temporal` (2,683), `interval` (1,541), `comparison` (1,051) |
| `val_claims_quantemp.json` | 3,084 | `False`: 1,795 · `Conflicting`: 672 · `True`: 617 | Taxonomies: `statistical` (1,432), `temporal` (844), `interval` (469), `comparison` (339) |
| `test_set_english_claim.json` | 3,656 | Blind (`claim` only) | Decomposed sub-questions provided in `test_english_final_claim_question_mapping.json` without evidence |
| `english_test_gold_labels.json` | 3,656 | Used **once** at the very end | Strictly excluded from training, selection, and tuning |

**Data Integrity Safeguards Implemented (`src/preprocessing/data_loader.py`):**
1. **Zero leakage:** The `doc` field (fact-checker article text) is stripped at load time (`strip_forbidden_doc=True`).
2. **Claim-keyed alignment:** `val_claims_quantemp.json` does not match the array ordering of `val_claimonly`/`val_claimdecomp`/`val_bm25` (only 2,920/3,084 indices match), so all mappings are joined by exact `claim` string.
3. **Label & taxonomy cleanup:** `"Half True/False"` $\rightarrow$ `"Conflicting"` and trailing whitespace in `taxonomy_label` (`'temporal   '`) is stripped.

---

## 3. Method & System Architecture

```text
INPUT CLAIM + DECOMPOSED SUB-QUESTIONS
                 |
     +-----------+-----------+
     |                       |
     v                       v
CLAIM BM25 (top-50)    QUESTION BM25 (top-25/q)
     |                       |
     +-----------+-----------+
                 |
                 v
     RECIPROCAL RANK FUSION (RRF, k=60, w_c=1.5, w_q=1.0) -> Top-50
                 |
                 v
     CROSS-ENCODER RERANKER (ms-marco-MiniLM-L-6-v2, fp16) -> Top-5
                 |
     +-----------+-----------+-----------------------+
     |                       |                       |
     v                       v                       v
NUMERICAL & TEMPORAL    NLI VERIFICATION        FINE-TUNED DEBERTA-V3
  REASONING (28 feat)   (DeBERTa-v3 zero-shot)   (3-class Cross-Encoder)
     |                       |                       |
     +-----------+-----------+                       |
                 |                                   |
                 v                                   |
     FEATURE AGGREGATOR (61 struct + 6 OOF TF-IDF)   |
                 |                                   |
                 v                                   |
        XGBOOST CLASSIFIER (EXP-08)                  |
                 |                                   |
                 +-----------------+-----------------+
                                   |
                                   v
         CALIBRATED ENSEMBLE (0.5 * DeBERTa + 0.5 * XGBoost, mult=[1.2, 1.25, 1.0])
                                   |
                                   v
         TRUE / FALSE / CONFLICTING (with EXP-01 claim-only fallback if no hits)
```

### Component Details & Hyperparameters
1. **Sparse & Hybrid Retrieval (`src/retrieval/bm25.py`, `src/retrieval/hybrid.py`):**
   * Indexed all **426,740** corpus documents once using `bm25s` (`method="lucene"`, English stopwords + Snowball stemmer) and persisted the index to Google Drive.
   * **Claim-based BM25** retrieves top-50; **Question-based BM25** queries each decomposed sub-question (`top_k=25`) and aggregates via RRF (`k=60`).
   * **Hybrid RRF** fuses Claim and Question lists (`claim_weight=1.5`, `question_weight=1.0`, `rrf_k=60`) into top-50 candidates.
2. **Cross-Encoder Reranking (`src/retrieval/reranker.py`):**
   * `cross-encoder/ms-marco-MiniLM-L-6-v2` (`fp16`, `batch_size=64`, `max_length=256`) reranks the top-50 RRF candidates down to top-5 passages per claim.
3. **Numerical & Temporal Reasoning (`src/preprocessing/claim_parser.py`, `src/reasoning/numerical.py`):**
   * Extracts **28** features: scale-normalized quantities (`crore`, `lakh`, `million`, `billion`, `%`, currency), exact/close/mismatch rates, min/mean relative differences, `10^k` scale-mismatch flags (catching exaggerations like `35,000 crore` vs. `35 crore`), unit/entity overlap, year alignment/conflict, range overlap, cross-passage numerical spread, and refutation cue density.
4. **NLI & Feature Aggregation (`src/reasoning/nli.py`, `src/reasoning/aggregator.py`):**
   * `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (`fp16`, `batch_size=32`, `max_length=384`) scores `(evidence_i, claim)` pairs, producing **20** NLI features (max/mean/rerank-weighted entailment & contradiction, plus conflict indicators like `min(max_entail, max_contradict)`).
   * Combined with **13** retrieval features + **28** numerical features + **6** leak-free 5-fold OOF TF-IDF `LogisticRegression` probabilities (`claim-only` and `claim+evidence` separated so noisy passages do not dilute claim text) into **XGBoost** (`n_estimators=400`, `max_depth=4`, `lr=0.04`, balanced `sample_weight`).
5. **Fine-Tuned Verifier & Ensemble (`src/classification/neural_verifier.py`):**
   * Fine-tuned `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` using `(premise = top-5 reranked snippets, hypothesis = claim)` (matching NLI pretraining and `src/reasoning/nli.py`) for `3` epochs (`batch_size=8`, `grad_accum=2`, `lr=2e-5`, `max_length=448`, `fp16` AMP with `fp32` master weights, smoothed inverse-sqrt class weights).
   * Final frozen **EXP-10** system blends `0.5 * P(DeBERTa) + 0.5 * P(XGBoost)` with class multipliers `[1.2, 1.25, 1.0]` (`True`, `False`, `Conflicting`).

---

## 4. Results & Ablation Study

### Retrieval Evaluation Note & Anti-Leakage Audit
* **Why Test MRR@1 and MRR@5 are N/A:** Neither `test_set_english_claim.json` (`claim` only) nor `english_test_gold_labels.json` (`claim`, `label` only) contains passage-level relevance judgments (`qrels`) or a reference `doc` article. Per the assignment rule *"Do not invent relevance labels"*, Test MRR@1 and MRR@5 cannot be computed and are reported as `N/A`.
* **Dev Retrieval Proxy (`val` only):** Because no gold `qrels` exist on `val` either, `MRR@1`, `MRR@5`, and `Recall@5` are measured offline using a silver overlap proxy (`shared 5-gram` or `>= 12 non-claim content tokens` vs. the `val` reference `doc`).
* **Anti-Leakage Audit (`scripts/run_audit_and_significance.py`):** Automated codebase inspection confirms `strip_forbidden_doc=True` is enforced across all `src/`, `scripts/`, and `notebooks/` data loaders (`src/preprocessing/data_loader.py` & `validation.py`), `doc` is **never** passed to BM25, Cross-Encoder, NLI, numerical features, or classifiers, and `doc` is read strictly offline inside `src/evaluation/metrics.py` for `val` retrieval logging only. Moreover, using Cross-Encoder reranked passages (`EXP-05` retrieval) is independently validated by downstream validation Macro-F1 gains (`EXP-08 = 0.5378`, `EXP-10 = 0.5968` vs. `EXP-02 = 0.5198`).

### Validation & Test Results (`val` = 3,084 claims, `test` = 3,656 claims)
| Exp ID | Architecture / Change | Val MRR@1 | Val MRR@5 | Test MRR@1 | Test MRR@5 | Accuracy | True F1 | False F1 | Conflicting F1 | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EXP-01** | Claim-only TF-IDF + numeric counts + Balanced LogReg (fallback) | — | — | — | — | 0.6044 | 0.4314 | 0.7513 | 0.4099 | 0.5309 |
| **EXP-02** | Claim BM25 (top-5) + pair TF-IDF + overlap + XGBoost | 0.2399 | 0.3169 | N/A | N/A | 0.5898 | 0.4087 | 0.7434 | 0.4073 | 0.5198 |
| **EXP-03** | Question BM25 (RRF over sub-questions) + XGBoost | 0.1952 | 0.2727 | N/A | N/A | 0.5824 | 0.4189 | 0.7443 | 0.3603 | 0.5078 |
| **EXP-04** | Hybrid BM25 (Claim + Question RRF) + XGBoost | 0.2088 | 0.2903 | N/A | N/A | 0.5875 | 0.4063 | 0.7490 | 0.3828 | 0.5127 |
| **EXP-05** | Hybrid BM25 (RRF) + Cross-Encoder Reranker (`MiniLM-L-6-v2`) + XGBoost | **0.3174** | **0.4070** | N/A | N/A | 0.5850 | 0.4073 | 0.7457 | 0.3878 | 0.5136 |
| **EXP-06** | + Numerical/Temporal Reasoning (28 feat) + separate claim/pair OOF TF-IDF | 0.3174 | 0.4070 | N/A | N/A | 0.5973 | 0.4219 | 0.7579 | 0.3952 | 0.5250 |
| **EXP-07** | + Zero-shot DeBERTa NLI (without numerical features, same stack as EXP-06) | 0.3174 | 0.4070 | N/A | N/A | 0.6041 | 0.4227 | 0.7614 | 0.4040 | 0.5294 |
| **EXP-08** | Complete Tabular Stack (Retrieval + Numerical + NLI + XGBoost + OOF tuning) | 0.3174 | 0.4070 | N/A | N/A | 0.6174 | 0.4209 | 0.7728 | 0.4196 | 0.5378 |
| **EXP-09** | Fine-tuned `DeBERTa-v3-base-mnli-fever-anli` (`premise=evidence, hyp=claim`) | 0.3174 | 0.4070 | N/A | N/A | 0.6534 | 0.5094 | 0.7964 | 0.4437 | 0.5832 |
| **EXP-10** | **Final Ensemble (0.5 DeBERTa + 0.5 EXP-08 XGBoost, mult `[1.2, 1.25, 1.0]`) [Val]** | **0.3174** | **0.4070** | N/A | N/A | **0.6748** | **0.5316** | **0.8123** | **0.4465** | **0.5968** |
| **TEST** | **Frozen EXP-10 Ensemble Evaluated Once on Blind Test (`evaluate_t3.py`)** | — | — | **N/A** | **N/A** | **0.6663** | **0.5183** | **0.7989** | **0.2663** | **0.5278** |

### Ablation Isolation & Experimental Limitations
1. **Clean single-factor ablations:**
   * *Retrieval (`EXP-02` $\rightarrow$ `EXP-03` $\rightarrow$ `EXP-04` $\rightarrow$ `EXP-05`):* Same classifier pipeline, isolating retrieval strategy; Cross-Encoder reranking yields `+0.0775` Val MRR@1, `+0.0901` Val MRR@5, and `+10.76%` Recall@5 (`0.4543` $\rightarrow$ `0.5619`) over Claim BM25.
   * *Isolated `models.py` stack (`EXP-05b`, no numerical/NLI):* Re-running `models.py` without numerical or NLI features yields `Macro-F1 = 0.5294` (`Accuracy = 0.6002`).
   * *Numerical reasoning (`EXP-07` $\rightarrow$ `EXP-08` raw):* Both use `src/classification/models.py` (`Macro-F1` `0.5294` $\rightarrow$ `0.5342`, `+0.0048`; with OOF calibration `0.5378`).
   * *Zero-shot NLI (`EXP-06` $\rightarrow$ `EXP-08` raw):* Both use `src/classification/models.py` (`Macro-F1` `0.5250` $\rightarrow$ `0.5342`, `+0.0092`; with OOF calibration `0.5378`).
   * *OOF probability calibration (`EXP-08` raw $\rightarrow$ tuned):* `0.5342` $\rightarrow$ `0.5378` (`+0.0036`).
   * *DeBERTa NLI ordering fix:* Correcting `(claim, evidence)` $\rightarrow$ `(premise=evidence, hypothesis=claim)` improved `EXP-09` Val Macro-F1 from `0.5728` $\rightarrow$ **`0.5832`** and `EXP-10` Val Macro-F1 from `0.5859` $\rightarrow$ **`0.5968`**.
2. **Multi-factor transitions (explicitly noted):**
   * `EXP-01` $\rightarrow$ `EXP-02` changed both evidence availability (none $\rightarrow$ Claim BM25) and classifier family (`LogReg` $\rightarrow$ `XGBoost`).
   * `EXP-05` $\rightarrow$ `EXP-06` changed both numerical features (`+28`) and text stacking (single concatenated TF-IDF $\rightarrow$ separate claim-only and claim+evidence OOF TF-IDF probs).
   * `EXP-09` $\rightarrow$ `EXP-10` combined 50/50 model ensembling with post-hoc multiplier calibration (`[1.2, 1.25, 1.0]`).

### Retrieval Recall@K Diagnostics (`val`, 3,084 claims, silver proxy)
| Retrieval Stage | MRR@1 | MRR@5 | Recall@5 | Recall@10 | Recall@20 |
|---|---:|---:|---:|---:|---:|
| Claim-based BM25 | 0.2399 | 0.3169 | 0.4543 | 0.5804 | **0.6929** |
| Question-based BM25 (RRF) | 0.1952 | 0.2727 | 0.4131 | 0.5289 | 0.6420 |
| Hybrid BM25 (Claim + Question RRF) | 0.2088 | 0.2903 | 0.4403 | 0.5665 | 0.6829 |
| **Cross-Encoder Reranked (MiniLM-L-6-v2, top-10 cached)** | **0.3174** | **0.4070** | **0.5619** | **0.6621** | — |

### Ensemble Weight Justification (`val`, 3,084 claims)
| DeBERTa Weight | XGBoost Weight | Raw Macro-F1 | Calibrated Macro-F1 | Multipliers | True F1 | False F1 | Conflicting F1 |
|---:|---:|---:|---:|---|---:|---:|---:|
| 100% | 0% | 0.5832 | 0.5854 | `[1.75, 1.80, 1.00]` | **0.5346** | 0.8086 | 0.4131 |
| 75% | 25% | 0.5836 | 0.5908 | `[1.25, 1.95, 1.00]` | 0.5232 | **0.8176** | 0.4316 |
| **50%** | **50%** | **0.5868** | **0.5968** | `[1.20, 1.25, 1.00]` | 0.5316 | 0.8123 | 0.4465 |
| 25% | 75% | 0.5735 | 0.5806 | `[1.00, 1.15, 1.00]` | 0.4881 | 0.8064 | **0.4474** |
| 0% | 100% | 0.5342 | 0.5417 | `[1.05, 1.40, 1.00]` | 0.4504 | 0.7817 | 0.3931 |

### Statistical Significance & Multi-Seed Stability (`val`)
* **Paired Bootstrap (2,000 resamples) & McNemar's Test:**
  * `EXP-01` vs. `EXP-10`: $\Delta\text{Macro-F1} = +0.0659$ (95% CI `[+0.0454, +0.0876]`, bootstrap $p < 0.0005$; McNemar $\chi^2 = 61.63$, $p < 10^{-4}$).
  * `EXP-08` vs. `EXP-09`: $\Delta\text{Macro-F1} = +0.0454$ (95% CI `[+0.0238, +0.0661]`, bootstrap $p < 0.0005$; McNemar $\chi^2 = 15.90$, $p = 6.7 \times 10^{-5}$).
  * `EXP-09` vs. `EXP-10`: $\Delta\text{Macro-F1} = +0.0136$ (95% CI `[+0.0037, +0.0236]`, bootstrap $p = 0.0080$; McNemar $\chi^2 = 20.71$, $p = 5 \times 10^{-6}$).
  * `EXP-01` vs. `EXP-08`: $\Delta\text{Macro-F1} = +0.0069$ (bootstrap $p = 0.4390$; McNemar $p = 0.1048$).
* **Multi-Seed Stability (`EXP-08` XGBoost across seeds `42, 1024, 2025`):** Tuned Macro-F1 = `0.5252`, `0.5286`, `0.5295` (**mean = `0.5278`**, **std = `0.0023`**). *(Note: `EXP-09` DeBERTa & `EXP-10` test scoring used a single seed `42` due to Colab T4 runtime limits.)*

### Known Limitations & Generalization Analysis
* **Validation-to-Test Calibration Shift (`Conflicting` Recall):** Tuning class multipliers `[1.2, 1.25, 1.0]` on `val` boosted `val` Macro-F1 (`0.5868` raw $\rightarrow$ `0.5968` calibrated) and improved blind test **Accuracy (`0.6663`)**, **`True` F1 (`0.5183`)**, and **`False` F1 (`0.7989`)**, but under-predicted `Conflicting` on the test split (335 predicted vs. 664 gold, yielding `Conflicting` F1 = `0.2663` and Test Macro-F1 = `0.5278`). Per protocol, no post-hoc test re-tuning was performed.
* **Multilingual Noise:** A small subset of claims tagged `lang='en'` (e.g., German claims in `val`) degrade lexical retrieval.

### Claim-Category Breakdown (`taxonomy_label` Macro-F1 on `val`)
| Category (Count) | EXP-01 (Claim-only) | EXP-08 (XGBoost) | EXP-09 (DeBERTa) | EXP-10 (Ensemble) |
|---|---:|---:|---:|---:|
| `statistical` (1,432) | 0.5209 | 0.5356 | 0.5691 | **0.5863** |
| `temporal` (844) | 0.4939 | 0.5266 | 0.6007 | **0.6101** |
| `interval` (469) | 0.4373 | 0.4626 | 0.5306 | **0.5411** |
| `comparison` (339) | 0.5451 | 0.5026 | 0.5582 | **0.5627** |

### Error Analysis & Qualitative Examples (`EXP-10` on `val`: 1,003 / 3,084 errors)
* **Error breakdown:** `numerical_reasoning_failure`: **355** (35.4%) · `conflicting_boundary_ambiguity`: **259** (25.8%) · `temporal_mismatch`: **165** (16.5%) · `retrieval_failure`: **99** (9.9%) · `classifier_failure`: **82** (8.2%) · `contradictory_evidence`: **43** (4.3%).
* **Qualitative Successes:**
  * *Interval (`False` $\rightarrow$ `False`):* *"Amit Shah said Narendra Modi sleeps for 24 hours for the welfare of the poor."* — Top-1 evidence: *"'pm modi sleeps for only two hours and works for 22 hours every day'..."*
  * *Temporal (`False` $\rightarrow$ `False`):* *"Video of show Pakistani players celebrating the rain-hit match against India in Asia Cup 2023"* — Top-1 evidence dates the Super 4 rain-hit match to Sept 11, 2023.
  * *Multilingual Interval (`False` $\rightarrow$ `False`):* German claim (`val` index 3) correctly classified as `False` after the NLI ordering fix.
* **Qualitative Failures:**
  * *Numerical / Retrieval (`True` $\rightarrow$ `Conflicting`):* *"Says Dino Rossi 'stripped' health care 'from 45,000 children.'"* — Top-1 evidence retrieved an unrelated 2005 lawsuit snippet instead of the healthcare record.
  * *Scope / Interval (`False` $\rightarrow$ `Conflicting`):* *"Over 90 percent of the American people think we have to get assault weapons off the street — period."* — Top-1 evidence states *"50 percent support a nationwide ban"*, yet `Conflicting` was predicted over `False`.
  * *Retrieval Failure (`Conflicting` $\rightarrow$ `True`):* *"Says that in 2009, Jon Huntsman said that the Recovery Act wasn't large enough and asked for $14.4 billion..."* — Top-1 evidence retrieved a `$4.5 billion` DOE grid snippet instead of Huntsman's statement.

### Final Blind Test Confusion Matrix (`evaluate_t3.py`, 3,656 claims)
* `True` (717): Precision `0.4798`, Recall `0.5635`, **F1 = `0.5183`**
* `False` (2,275): Precision `0.7660`, Recall `0.8347`, **F1 = `0.7989`**
* `Conflicting` (664): Precision `0.3970`, Recall `0.2003`, **F1 = `0.2663`**
* **Confusion Matrix** *(rows = gold `['True', 'False', 'Conflicting']`, cols = predicted)*:
  ```text
  [[ 404  249   64]
   [ 238 1899  138]
   [ 200  331  133]]
  ```

---

## 5. Discussion (Course Concepts Applied)
We directly applied core Information Retrieval and NLP principles from the course across the pipeline: **BM25 lexical scoring** (TF, IDF, and document length normalization over 426,740 snippets) gave fast first-stage recall and exact number matching, while **query decomposition + Reciprocal Rank Fusion (RRF)** broadened candidate coverage for multi-part claims (`Recall@5` reached `0.5619` after reranking). Because lexical BM25 suffered from false-positive keyword overlap (`MRR@1 = 0.2399`), adding a **two-stage neural Cross-Encoder reranker** (`ms-marco-MiniLM-L-6-v2`) boosted `MRR@1` by +32% relative (`0.3174`) and `MRR@5` to `0.4070`. Downstream, **Natural Language Inference (NLI)** (`premise=evidence, hypothesis=claim`), **domain-specific numerical/temporal normalization**, **out-of-fold probability stacking**, and **Macro-F1 cost-sensitive calibration** worked together—fine-tuned DeBERTa lifted validation `True` F1 (`0.4209` $\rightarrow$ `0.5094`) and `Conflicting` F1 (`0.4196` $\rightarrow$ `0.4437`), and the 50/50 ensemble with XGBoost reached **`0.5968` Val Macro-F1** (`0.6748` Val Accuracy) and **`0.6663` Test Accuracy / `0.5278` Test Macro-F1**.

---

## 6. Hardware, Runtime & How to Run (Reproducibility)

### Hardware Used
* **Development:** Windows laptop (VS Code + local Python 3.10 validation).
* **Execution:** Google Colab **NVIDIA Tesla T4 (16 GB VRAM)** with Google Drive persistent caching (`bm25s` index ~20–40s one-time, Cross-Encoder reranking & DeBERTa NLI cached in resumable JSONL files, DeBERTa 3-epoch fine-tuning `1,385.7s` (~23 min) + `46.3s` inference).

### Repository Structure
```text
├── configs/default.json                     # Local & Colab Drive paths, models, hyperparameters
├── evaluate_t3.py                           # Official CheckThat! Task 3 scorer
├── requirements.txt                         # Dependencies
├── src/
│   ├── utils/                               # Config resolution, atomic/JSONL I/O, GPU monitor
│   ├── preprocessing/                       # Safe claim/corpus loaders, claim-keyed alignment, claim parser
│   ├── retrieval/                           # bm25s indexer, question BM25, RRF fusion, Cross-Encoder reranker
│   ├── reasoning/                           # Numerical/temporal comparator, GPU NLI verifier, feature aggregator
│   ├── classification/                      # Claim-only fallback, XGBoost/tabular models, DeBERTa + ensemble
│   └── evaluation/                          # Macro-F1, silver MRR@K, CSV/JSON logger, prediction validator
├── scripts/                                 # CLI pipelines for inspection, Phases 3–7 & diagnostics
├── tests/                                   # Unit & integration tests (anti-leakage, RRF, reasoning, metrics)
├── notebooks/                               # Colab-executable notebooks 01–08 importing src/
├── experiments/experiment_results.csv       # Recorded ablation logs (EXP-01..EXP-10)
└── predictions/                             # Validation & test_predictions.csv outputs
```

### Exact Reproduction Steps
1. **Place the dataset** (`English/` folder containing the JSON splits, evidence mappings, and `Evidence corpus/final_english_corpus.json`) at `English-20261201T173742Z-1-001/English/` locally or `/content/drive/MyDrive/FactChecker/data/English/` in Google Drive (pass `--data-dir` / `--drive-root` to override paths, e.g. `/content/drive/MyDrive/English`).
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run notebooks `01` through `08` in order** (or run the equivalent CLI scripts; pass `--force-retrain` in Phase 6 if refreshing `EXP-09` after the NLI ordering fix):
   ```bash
   python scripts/inspect_pipeline.py --config configs/default.json
   python scripts/run_phase3_baseline.py --config configs/default.json
   python scripts/run_phase4_retrieval.py --config configs/default.json --stage all
   python scripts/run_phase5_reasoning.py --config configs/default.json --stage all
   python scripts/run_phase6_optimization.py --config configs/default.json --force-retrain
   python scripts/run_phase7_final_predict.py --config configs/default.json
   ```
4. **Run unit tests, anti-leakage audit & post-hoc validation diagnostics (Recall@5/10/20, ensemble sweep, taxonomy breakdown, significance, error analysis) before test scoring:**
   ```bash
   python -m unittest discover -s tests -v
   python scripts/run_diagnostics.py --config configs/default.json --run-clean-exp05b --run-multiseed
   ```
5. **Score the frozen test predictions ONCE:**
   ```bash
   python evaluate_t3.py --gold <path_to>/english_test_gold_labels.json --pred predictions/test_predictions.csv
   ```

---

## 7. Team
All members contributed equally across design, experimentation, and evaluation:
* **Avinash Sappati** (`24AI10001`): Designed the leakage-safe data pipeline, claim-keyed alignment, validation suite, and `EXP-01` claim-only fallback baseline.
* **Sabavath Arun Singh** (`24AI10005`): Built the persistent `bm25s` 426K corpus index, decomposed sub-question retrieval, and hybrid Reciprocal Rank Fusion (`EXP-02`–`EXP-04`).
* **Bokka Navadeep Pavan** (`24AI10019`): Implemented GPU-batched Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) with resumable checkpointing and retrieval MRR evaluation (`EXP-05`).
* **Metla Gowtham Venkata Mahesh** (`24AI10037`): Engineered the numerical/temporal comparison features, `DeBERTa-v3` NLI verification, and claim-level feature aggregation (`EXP-06`–`EXP-07`).
* **Pareddi Sai Dinesh Reddy** (`24AI10041`): Implemented XGBoost/multi-model training, `DeBERTa-v3` fine-tuning, Macro-F1 ensemble calibration, blind test prediction, and final documentation (`EXP-08`–`EXP-10`).
