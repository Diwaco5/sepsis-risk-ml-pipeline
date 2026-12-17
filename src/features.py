import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "heart_rate",
    "systolic_bp",
    "resp_rate",
    "temp_c",
    "wbc_count",
    "lactate",
    "shock_index",
    "lactate_missing",
]

NUMERIC_INPUT_COLS = ["heart_rate", "systolic_bp", "resp_rate", "temp_c", "wbc_count", "lactate"]

def generate_realistic_ehr_data(n_patients: int = 3000, random_state: int = 42) -> pd.DataFrame:
    """
    Simulates messy ICU patient vitals & labs with realistic 7% sepsis prevalence
    and missing lab measurements across both stable and early-sepsis patients.
    """
    rng = np.random.default_rng(random_state)

    heart_rate = rng.normal(85, 16, n_patients)
    systolic_bp = rng.normal(118, 18, n_patients)
    resp_rate = rng.normal(18, 4, n_patients)
    temp_c = rng.normal(37.1, 0.7, n_patients)
    wbc_count = rng.normal(9.5, 3.2, n_patients)
    lactate = rng.lognormal(mean=0.3, sigma=0.45, size=n_patients)

    sepsis_label = np.zeros(n_patients, dtype=int)
    sepsis_idx = rng.choice(n_patients, size=int(n_patients * 0.07), replace=False)
    sepsis_label[sepsis_idx] = 1

    heart_rate[sepsis_idx] += rng.normal(28, 10, len(sepsis_idx))
    systolic_bp[sepsis_idx] -= rng.normal(24, 9, len(sepsis_idx))
    resp_rate[sepsis_idx] += rng.normal(7, 3, len(sepsis_idx))
    temp_c[sepsis_idx] += rng.normal(1.3, 0.6, len(sepsis_idx))
    wbc_count[sepsis_idx] += rng.normal(6.5, 2.5, len(sepsis_idx))
    lactate[sepsis_idx] += rng.normal(2.2, 0.8, len(sepsis_idx))

    df = pd.DataFrame({
        "heart_rate": np.clip(heart_rate, 40, 200),
        "systolic_bp": np.clip(systolic_bp, 50, 220),
        "resp_rate": np.clip(resp_rate, 8, 45),
        "temp_c": np.clip(temp_c, 34.0, 41.5),
        "wbc_count": np.clip(wbc_count, 1.0, 40.0),
        "lactate": np.clip(lactate, 0.4, 15.0),
        "sepsis": sepsis_label,
    })

    # Realistic missingness: labs can be pending for ANY patient (35% stable, 20% early sepsis)
    stable_missing = (df["sepsis"] == 0) & (rng.random(n_patients) < 0.35)
    sepsis_missing = (df["sepsis"] == 1) & (rng.random(n_patients) < 0.20)
    df.loc[stable_missing | sepsis_missing, "lactate"] = np.nan
    df.loc[rng.random(n_patients) < 0.15, "wbc_count"] = np.nan

    return df

def build_clinical_features(df: pd.DataFrame, medians: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Engineers domain features (Shock Index, missingness flags) and imputes missing labs
    using training-set medians without object-dtype downcasting warnings.
    """
    data = df.copy()

    # Explicitly cast all input columns to float first so None becomes clean np.nan
    for col in NUMERIC_INPUT_COLS:
        data[col] = pd.to_numeric(data[col], errors="coerce").astype(float)

    data["lactate_missing"] = data["lactate"].isna().astype(int)

    if medians is None:
        medians = {col: float(data[col].median()) for col in NUMERIC_INPUT_COLS}

    for col, med_val in medians.items():
        data[col] = data[col].fillna(float(med_val))

    data["shock_index"] = (data["heart_rate"] / data["systolic_bp"]).round(3)

    return data[FEATURE_COLUMNS], medians
