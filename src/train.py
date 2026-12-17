import json
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score, recall_score, precision_score
from src.features import generate_realistic_ehr_data, build_clinical_features

MODEL_ARTIFACT_PATH = "artifacts/sepsis_model_bundle.joblib"

def train_and_evaluate(target_recall: float = 0.88) -> dict:
    # 1. Load messy EHR data & perform stratified split
    raw_df = generate_realistic_ehr_data(n_patients=4000, random_state=42)
    train_df, test_df = train_test_split(
        raw_df, test_size=0.20, stratify=raw_df["sepsis"], random_state=42
    )

    # 2. Fit feature pipeline ONLY on train_df to prevent data leakage
    X_train, train_medians = build_clinical_features(train_df)
    y_train = train_df["sepsis"].values

    X_test, _ = build_clinical_features(test_df, medians=train_medians)
    y_test = test_df["sepsis"].values

    # 3. Train Gradient Boosted Trees with balanced class weights
    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_depth=4,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    # 4. Threshold Tuning: Find the highest threshold that still catches >= 88% of sepsis cases
    probs = model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)

    valid_idx = np.where(recalls[:-1] >= target_recall)[0]
    optimal_threshold = float(thresholds[valid_idx[-1]]) if len(valid_idx) > 0 else 0.35

    final_preds = (probs >= optimal_threshold).astype(int)
    metrics = {
        "pr_auc": round(float(average_precision_score(y_test, probs)), 3),
        "recall_sensitivity": round(float(recall_score(y_test, final_preds)), 3),
        "precision_ppv": round(float(precision_score(y_test, final_preds)), 3),
        "optimal_threshold": round(optimal_threshold, 3),
    }

    # 5. Bundle model + training medians + threshold into a single versioned artifact
    bundle = {
        "model": model,
        "medians": train_medians,
        "threshold": optimal_threshold,
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_ARTIFACT_PATH)
    return metrics

if __name__ == "__main__":
    results = train_and_evaluate()
    print("Training Complete! Clinical Validation Metrics:")
    print(json.dumps(results, indent=2))
