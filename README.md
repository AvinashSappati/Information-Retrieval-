# Numerical Claim Fact-Checking System (CheckThat! 2025 Task 3)

## 1. Project Introduction
An open-source, reproducible **Hybrid Information Retrieval + NLP + Numerical Reasoning** pipeline for fact-checking claims containing numbers, quantities, and dates (`True`, `False`, or `Conflicting`).

## 2. Problem Statement
Given an English numerical/temporal claim and a corpus of **426,740** web evidence snippets (`final_english_corpus.json`), retrieve relevant evidence and classify the claim into `True`, `False`, or `Conflicting`, maximizing **Macro-F1** across all three labels while tracking retrieval quality (`MRR@1`, `MRR@5`).

## 3. Dataset Description (Verified Locally)
* `train_claims_quantemp.json`: 9,935 claims (`False`: 5,770 · `Conflicting`: 2,341 · `True`: 1,824) across `statistical`, `temporal`, `interval`, and `comparison` taxonomies.
* `val_claims_quantemp.json`: 3,084 claims (`False`: 1,795 · `Conflicting`: 672 · `True`: 617).
* `test_set_english_claim.json`: 3,656 blind test claims (`claim` only).
* `decomposed_questions_with_mapped_bm25_evidence/`: Sub-questions for train, dev, and test (test has sub-questions only, no retrieved evidence).
* `Evidence corpus/final_english_corpus.json`: 426,740 English evidence snippets (superset of `corpus_evidence_unified.json`'s 423,320 snippets plus 3,420 test-related snippets).
* **Data safeguards implemented:** `doc` field is stripped at load time (anti-leakage), `"Half True/False"` is normalized to `"Conflicting"`, `taxonomy_label` whitespace is trimmed, and evidence mappings are joined by `claim` string rather than array index (resolving a validation index misalignment).

## 4. Repository Structure
```text
├── configs/default.json
├── notebooks/
│   └── 01_environment_data_inspection.ipynb
├── scripts/
│   └── inspect_pipeline.py
├── src/
│   ├── utils/           # Local/Colab config, atomic caching, GPU helpers
│   ├── preprocessing/   # Safe loaders, label normalization, validation
│   ├── retrieval/       # (Upcoming) BM25, RRF, Cross-Encoder reranking
│   ├── reasoning/       # (Upcoming) Numerical comparison, NLI, feature aggregation
│   ├── classification/  # (Upcoming) XGBoost, threshold calibration, fallback
│   └── evaluation/      # (Upcoming) MRR@K, Macro-F1, experiment logging
├── experiments/
├── predictions/
├── evaluate_t3.py
└── requirements.txt
```

## 5. Implementation Status & Results
* **Phase 1 & 2 (Repository Setup & Data Pipeline):** Implemented and verified locally.
* **Experiments `EXP-01` – `EXP-08`:** *Pending Colab execution (no fabricated metrics).*

## 6. Execution Instructions
### Local Inspection (No GPU Needed)
```bash
python scripts/inspect_pipeline.py --config configs/default.json
```

### Google Colab (T4 GPU)
1. Upload/sync the `English` dataset folder to `/content/drive/MyDrive/FactChecker/data/English` and the repository to `/content/drive/MyDrive/FactChecker/repo`.
2. Open and run `notebooks/01_environment_data_inspection.ipynb`.

### Final Scorer
```bash
python evaluate_t3.py --gold <path_to_gold_json> --pred predictions/test_predictions.csv
```

## 7. Team Contributions
* *(Add member names, roll numbers, and one-line contributions prior to submission.)*
