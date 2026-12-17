# ICU Sepsis Early-Warning & Clinical Risk Pipeline

[![Sepsis ML Pipeline CI](https://github.comDiwaco5/sepsis-risk-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.comDiwaco5/sepsis-risk-ml-pipeline/actions/workflows/ci.yml)

An end-to-end healthcare Machine Learning pipeline built with **Scikit-Learn (`HistGradientBoostingClassifier`)**, **FastAPI**, and **Pytest**. Designed to handle messy Electronic Health Record (EHR) vital signs, missing laboratory values, and severe class imbalance (~7% sepsis prevalence).

## Key Engineering Highlights
* **Leak-Free Clinical Feature Engineering (`src/features.py`):** Computes hemodynamic **Shock Index** (`Heart Rate / Systolic BP`), tracks lab missingness indicators (`lactate_missing`), and imputes missing labs using training-set medians only—preventing shortcut learning on pending lab orders.
* **Imbalance & Sensitivity Threshold Tuning (`src/train.py`):** Uses balanced class weights and precision-recall curve optimization to enforce **>= 88% clinical Recall (Sensitivity)** rather than optimizing misleading raw accuracy.
* **Real-Time Triage API (`src/api.py`):** Pydantic-validated FastAPI endpoint (`POST /predict-risk`) supporting optional pending lab inputs (`lactate`, `wbc_count`) and returning structured risk tiers (`LOW_RISK`, `MODERATE_WATCH`, `CRITICAL_SEPSIS_ALERT`).
* **Automated Clinical Quality Gates (`tests/test_pipeline.py`):** CI/CD `pytest` suite blocking deployment if model Recall drops below `0.85` or PR-AUC falls below `0.70`.
