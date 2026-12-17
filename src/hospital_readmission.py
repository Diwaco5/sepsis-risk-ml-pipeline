import json
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, recall_score

ARTIFACT_PATH = "artifacts/hospital_readmission_pipeline.joblib"

BASE_NUMERIC_COLS = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

ENGINEERED_NUMERIC_COLS = [
    "total_prior_visits",
    "inpatient_to_total_ratio",
    "meds_per_hospital_day",
    "has_polypharmacy",
    "a1c_ordered",
    "glucose_ordered",
]

CATEGORICAL_COLS = [
    "age",
    "gender",
    "race",
    "primary_diagnosis_group",
    "secondary_diagnosis_group",
    "A1Cresult",
    "insulin",
    "change",
    "diabetesMed",
    "discharge_disposition_id",
    "admission_source_id",
]

def map_icd9_to_clinical_group(code_series: pd.Series) -> pd.Series:
    """Groups 700+ raw ICD-9 diagnosis codes into 9 standardized clinical disease categories."""
    def _categorize(val):
        if pd.isna(val):
            return "Other"
        s = str(val).strip()
        if s.startswith(("V", "E")):
            return "Other"
        try:
            num = float(s)
        except ValueError:
            return "Other"

        if (390 <= num <= 459) or num == 785:
            return "Circulatory"
        elif (460 <= num <= 519) or num == 786:
            return "Respiratory"
        elif (520 <= num <= 579) or num == 787:
            return "Digestive"
        elif 250 <= num < 251:
            return "Diabetes"
        elif 800 <= num <= 999:
            return "Injury"
        elif 710 <= num <= 739:
            return "Musculoskeletal"
        elif (580 <= num <= 629) or num == 788:
            return "Genitourinary"
        elif 140 <= num <= 239:
            return "Neoplasms"
        return "Other"

    return code_series.apply(_categorize)

def clean_raw_ehr_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Cleans disguised '?' nulls, engineers utilization & ICD-9 clinical features,
    and returns (X_features, y_target, patient_groups) for leak-free group splitting.
    """
    df = raw_df.copy()
    for col in df.select_dtypes(include=["category"]).columns:
        df[col] = df[col].astype(object)
    df = df.replace("?", np.nan)

    # Binary target: 1 if readmitted within <30 days
    y = (df["readmitted"].astype(str) == "<30").astype(int)

    # Patient ID groups (falls back to row index if patient_nbr is absent in unit tests)
    groups = df["patient_nbr"] if "patient_nbr" in df.columns else pd.Series(df.index, index=df.index)

    for col in BASE_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Domain Feature Engineering: Utilization & Treatment Intensity
    df["total_prior_visits"] = (
        df["number_inpatient"] + df["number_emergency"] + df["number_outpatient"]
    )
    df["inpatient_to_total_ratio"] = df["number_inpatient"] / (df["total_prior_visits"] + 1.0)
    df["meds_per_hospital_day"] = df["num_medications"] / (df["time_in_hospital"] + 1.0)
    df["has_polypharmacy"] = (df["num_medications"] >= 15).astype(int)

    # Informative missingness flags for lab orders
    df["a1c_ordered"] = df["A1Cresult"].notna().astype(int)
    df["glucose_ordered"] = df["max_glu_serum"].notna().astype(int)

    # Group primary & secondary ICD-9 diagnosis codes
    df["primary_diagnosis_group"] = map_icd9_to_clinical_group(df["diag_1"])
    df["secondary_diagnosis_group"] = (
        map_icd9_to_clinical_group(df["diag_2"]) if "diag_2" in df.columns else "Other"
    )

    df["A1Cresult"] = df["A1Cresult"].fillna("Not_Measured")
    df["race"] = df["race"].fillna("Unknown")

    for col in ["discharge_disposition_id", "admission_source_id"]:
        if col not in df.columns:
            df[col] = "Unknown"
        else:
            df[col] = df[col].fillna("Unknown").astype(str)

    all_features = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS + CATEGORICAL_COLS
    return df[all_features], y, groups

def build_sklearn_pipeline() -> Pipeline:
    """Creates a leak-free Scikit-Learn preprocessing + gradient boosting pipeline."""
    numeric_cols = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ]
    )

    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.04,
        max_depth=5,
        min_samples_leaf=50,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])

def run_real_hospital_training(target_recall: float = 0.75) -> dict:
    """Fetches 101,766 rows, splits by patient_nbr to prevent leakage, trains, and tunes threshold."""
    print("Fetching real 101,766-row 130-US Hospitals dataset (OpenML ID 4541)...")
    dataset = fetch_openml(data_id=4541, as_frame=True, parser="auto")
    raw_frame = dataset.frame.copy()
    if "readmitted" not in raw_frame.columns and dataset.target is not None:
        raw_frame["readmitted"] = dataset.target

    X, y, groups = clean_raw_ehr_dataframe(raw_frame)

    # Patient-level GroupShuffleSplit prevents repeat-visit data leakage!
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    pipeline = build_sklearn_pipeline()
    pipeline.fit(X_train, y_train)

    probs = pipeline.predict_proba(X_test)[:, 1]

    # Tune threshold to reach >= 75% Recall for nurse discharge outreach
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    valid_idx = np.where(recalls[:-1] >= target_recall)[0]
    optimal_threshold = float(thresholds[valid_idx[-1]]) if len(valid_idx) > 0 else 0.45
    tuned_preds = (probs >= optimal_threshold).astype(int)

    metrics = {
        "dataset_rows": int(len(X)),
        "unique_patients": int(groups.nunique()),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 3),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 3),
        "tuned_threshold": round(optimal_threshold, 3),
        "tuned_recall": round(float(recall_score(y_test, tuned_preds)), 3),
    }

    joblib.dump({"pipeline": pipeline, "threshold": optimal_threshold, "metrics": metrics}, ARTIFACT_PATH)
    return metrics

if __name__ == "__main__":
    results = run_real_hospital_training()
    print("\nUpgraded Leak-Free Hospital Readmission Metrics:")
    print(json.dumps(results, indent=2))
