import json
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, recall_score

ARTIFACT_PATH = "artifacts/hospital_readmission_pipeline.joblib"

NUMERIC_COLS = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

CATEGORICAL_COLS = [
    "age",
    "gender",
    "race",
    "primary_diagnosis_group",
    "A1Cresult",
    "insulin",
    "change",
    "diabetesMed",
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

def clean_raw_ehr_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Cleans disguised '?' nulls, engineers ICD-9 clinical groups + lab-ordered flags,
    and builds binary target (<30 day readmission).
    """
    df = raw_df.copy()
    for col in df.select_dtypes(include=["category"]).columns:
        df[col] = df[col].astype(object)
    df = df.replace("?", np.nan)

    # Binary target: 1 if readmitted within <30 days (CMS hospital penalty metric), else 0
    y = (df["readmitted"].astype(str) == "<30").astype(int)

    # Informative missingness flags for lab orders
    df["a1c_ordered"] = df["A1Cresult"].notna().astype(int)
    df["glucose_ordered"] = df["max_glu_serum"].notna().astype(int)

    # Group high-cardinality ICD-9 codes
    df["primary_diagnosis_group"] = map_icd9_to_clinical_group(df["diag_1"])

    # Fill missing categorical lab/demographic tokens cleanly
    df["A1Cresult"] = df["A1Cresult"].fillna("Not_Measured")
    df["race"] = df["race"].fillna("Unknown")

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS + ["a1c_ordered", "glucose_ordered"]
    return df[feature_cols], y

def build_sklearn_pipeline() -> Pipeline:
    """Creates a leak-free Scikit-Learn preprocessing + gradient boosting pipeline."""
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
            ("num", numeric_transformer, NUMERIC_COLS + ["a1c_ordered", "glucose_ordered"]),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ]
    )

    clf = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_depth=5,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])

def run_real_hospital_training() -> dict:
    """Fetches the 101,766-row OpenML 4541 dataset, cleans it, trains the pipeline, and saves artifact."""
    print("Fetching real 101,766-row 130-US Hospitals dataset (OpenML ID 4541)...")
    dataset = fetch_openml(data_id=4541, as_frame=True, parser="auto")
    raw_frame = dataset.frame.copy()
    if "readmitted" not in raw_frame.columns and dataset.target is not None:
        raw_frame["readmitted"] = dataset.target
    X, y = clean_raw_ehr_dataframe(raw_frame)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    pipeline = build_sklearn_pipeline()
    pipeline.fit(X_train, y_train)

    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)

    metrics = {
        "dataset_rows": int(len(X)),
        "positive_readmission_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 3),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 3),
        "recall_at_0_5": round(float(recall_score(y_test, preds)), 3),
    }

    joblib.dump({"pipeline": pipeline, "metrics": metrics}, ARTIFACT_PATH)
    return metrics

if __name__ == "__main__":
    results = run_real_hospital_training()
    print("\nReal-World Hospital Readmission Pipeline Metrics:")
    print(json.dumps(results, indent=2))
