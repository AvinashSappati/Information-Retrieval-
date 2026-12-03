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
         CALIBRATED ENSEMBLE (0.5 * DeBERTa + 0.5 * XGBoost, mult=[0.9, 1.0, 1.0])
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
   * Fine-tuned `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` on `(claim, top-5 reranked snippets)` for `3` epochs (`batch_size=8`, `grad_accum=2`, `lr=2e-5`, `max_length=448`, `fp16` AMP with `fp32` master weights, smoothed inverse-sqrt class weights).
   * Final frozen **EXP-10** system blends `0.5 * P(DeBERTa) + 0.5 * P(XGBoost)` with class multipliers `[0.9, 1.0, 1.0]` (`True`, `False`, `Conflicting`).

---

## 4. Results & Ablation Study

### Retrieval Evaluation Note
The dataset provides no human-annotated passage-level gold `qrels`. On `val` only (never exposed to models), retrieval `MRR@1`, `MRR@5`, and `Recall@5` are computed against an offline silver-relevance proxy (`shared 5-gram` or `>= 12 non-claim content tokens` overlap with the claim's reference article).

### Validation Ablation Table (`val_claims_quantemp.json`, 3,084 claims)
| Exp ID | Architecture / Change | MRR@1 | MRR@5 | Accuracy | True F1 | False F1 | Conflicting F1 | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **EXP-01** | Claim-only TF-IDF + numeric counts + Balanced LogReg (fallback) | — | — | 0.6044 | 0.4314 | 0.7513 | 0.4099 | 0.5309 |
| **EXP-02** | Claim BM25 (top-5) + pair TF-IDF + overlap + XGBoost | 0.2399 | 0.3169 | 0.5898 | 0.4087 | 0.7434 | 0.4073 | 0.5198 |
| **EXP-03** | Question BM25 (RRF over sub-questions) + XGBoost | 0.1952 | 0.2727 | 0.5824 | 0.4189 | 0.7443 | 0.3603 | 0.5078 |
| **EXP-04** | Hybrid BM25 (Claim + Question RRF) + XGBoost | 0.2088 | 0.2903 | 0.5875 | 0.4063 | 0.7490 | 0.3828 | 0.5127 |
| **EXP-05** | Hybrid BM25 (RRF) + Cross-Encoder Reranker (`MiniLM-L-6-v2`) + XGBoost | **0.3174** | **0.4070** | 0.5850 | 0.4073 | 0.7457 | 0.3878 | 0.5136 |
| **EXP-06** | + Numerical/Temporal Reasoning (28 features) + separate OOF text | 0.3174 | 0.4070 | 0.5973 | 0.4219 | 0.7579 | 0.3952 | 0.5250 |
| **EXP-07** | + Zero-shot DeBERTa NLI (without numerical features) | 0.3174 | 0.4070 | 0.6041 | 0.4227 | 0.7614 | 0.4040 | 0.5294 |
| **EXP-08** | Complete Tabular Stack (Retrieval + Numerical + NLI + XGBoost + OOF tuning) | 0.3174 | 0.4070 | 0.6174 | 0.4209 | 0.7728 | 0.4196 | 0.5378 |
| **EXP-09** | Fine-tuned `DeBERTa-v3-base-mnli-fever-anli` over top-5 reranked snippets | 0.3174 | 0.4070 | 0.6404 | **0.5295** | 0.7874 | 0.4014 | 0.5728 |
| **EXP-10** | **Final Ensemble (0.5 DeBERTa + 0.5 EXP-08 XGBoost, mult `[0.9, 1.0, 1.0]`)** | **0.3174** | **0.4070** | **0.6573** | 0.5025 | **0.8002** | **0.4550** | **0.5859** |

### Final Blind Test Results (`test_set_english_claim.json`, 3,656 claims via `evaluate_t3.py`)
* **Test Macro-F1:** **`0.5570`** (Accuracy: **`0.6649`**)
* **Per-Class Test Scores:**
  * `True` (717): Precision `0.5428`, Recall `0.4868`, **F1 = `0.5132`**
  * `False` (2,275): Precision `0.7737`, Recall `0.8114`, **F1 = `0.7921`**
  * `Conflicting` (664): Precision `0.3764`, Recall `0.3554`, **F1 = `0.3656`**
* **Confusion Matrix** *(rows = gold `['True', 'False', 'Conflicting']`, cols = predicted)*:
  ```text
  [[ 349  237  131]
   [ 169 1846  260]
   [ 125  303  236]]
  ```

---

## 5. Discussion (Course Concepts Applied)
We directly applied core Information Retrieval and NLP principles from the course across the pipeline: **BM25 lexical scoring** (TF, IDF, and document length normalization over 426,740 snippets) gave fast first-stage recall and exact number matching, while **query decomposition + Reciprocal Rank Fusion (RRF)** broadened candidate coverage for multi-part claims (`Recall@5` reached `0.5619` after reranking). Because lexical BM25 suffered from false-positive keyword overlap (`MRR@1 = 0.2399`), adding a **two-stage neural Cross-Encoder reranker** (`ms-marco-MiniLM-L-6-v2`) boosted `MRR@1` by +32% relative (`0.3174`) and `MRR@5` to `0.4070`. Downstream, **Natural Language Inference (NLI)**, **domain-specific numerical/temporal normalization**, **out-of-fold probability stacking**, and **Macro-F1 cost-sensitive calibration** worked together—fine-tuned DeBERTa dramatically lifted `True` F1 (`0.4209` $\rightarrow$ `0.5295`), while the numerical/NLI XGBoost model strengthened `Conflicting` F1 (`0.4014` $\rightarrow$ `0.4550` in the ensemble).

---

## 6. Hardware, Runtime & How to Run (Reproducibility)

### Hardware Used
* **Development:** Windows laptop (VS Code + local Python 3.10 validation).
* **Execution:** Google Colab **NVIDIA Tesla T4 (16 GB VRAM)** with Google Drive persistent caching (`bm25s` index ~20–40s one-time, Cross-Encoder reranking & DeBERTa NLI cached in resumable JSONL files, DeBERTa 3-epoch fine-tuning <10 min).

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
├── scripts/                                 # CLI pipelines for inspection and Phases 3–7
├── notebooks/                               # Colab-executable notebooks 01–08 importing src/
├── experiments/experiment_results.csv       # Recorded ablation logs (EXP-01..EXP-10)
└── predictions/                             # Validation & test_predictions.csv outputs
```

### Exact Reproduction Steps
1. **Place the dataset** (`English/` folder containing the JSON splits, evidence mappings, and `Evidence corpus/final_english_corpus.json`) at `English-20261201T173742Z-1-001/English/` locally or `/content/drive/MyDrive/FactChecker/data/English/` in Google Drive (or pass `--data-dir` / `CUSTOM_DATA_DIR`).
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run notebooks `01` through `08` in order** (or run the equivalent CLI scripts):
   ```bash
   python scripts/inspect_pipeline.py --config configs/default.json
   python scripts/run_phase3_baseline.py --config configs/default.json
   python scripts/run_phase4_retrieval.py --config configs/default.json --stage all
   python scripts/run_phase5_reasoning.py --config configs/default.json --stage all
   python scripts/run_phase6_optimization.py --config configs/default.json
   python scripts/run_phase7_final_predict.py --config configs/default.json --run-final-scorer
   ```
4. **Verify final test score standalone:**
   ```bash
   python evaluate_t3.py --gold <path_to>/english_test_gold_labels.json --pred predictions/test_predictions.csv
   ```

---

## 7. Team
*(Fill in each group member's name, roll number, and one-line contribution before submitting your GitHub link.)*
* **Member 1** (`Roll No.`): ...
* **Member 2** (`Roll No.`): ...
* **Member 3** (`Roll No.`): ...
