import pandas as pd
from src.hospital_readmission import clean_raw_ehr_dataframe, build_sklearn_pipeline

def test_clean_raw_ehr_handles_disguised_nulls_and_icd9():
    raw_sample = pd.DataFrame({
        "patient_nbr": list((1001, 1001, 1002, 1003)),
        "time_in_hospital": list((5, 8, 2, 4)),
        "num_lab_procedures": list((45, 62, 20, 35)),
        "num_procedures": list((1, 2, 0, 1)),
        "num_medications": list((14, 22, 8, 12)),
        "number_outpatient": list((0, 1, 0, 0)),
        "number_emergency": list((1, 2, 0, 0)),
        "number_inpatient": list((2, 3, 0, 1)),
        "number_diagnoses": list((8, 9, 4, 6)),
        "age": ["[60-70)", "[70-80)", "[40-50)", "[50-60)"],
        "gender": ["Female", "Male", "Female", "Male"],
        "race": ["?", "Caucasian", "AfricanAmerican", "?"],
        "diag_1": ["428", "250.83", "486", "V45"],
        "diag_2": ["250", "401", "428", "786"],
        "A1Cresult": ["?", ">8", "Norm", "?"],
        "max_glu_serum": ["?", ">200", "?", "?"],
        "insulin": ["Steady", "Up", "No", "Down"],
        "change": ["Ch", "Ch", "No", "Ch"],
        "diabetesMed": ["Yes", "Yes", "No", "Yes"],
        "discharge_disposition_id": list((1, 3, 1, 6)),
        "admission_source_id": list((7, 7, 1, 7)),
        "readmitted": ["<30", "<30", "NO", ">30"],
    })

    X_clean, y, groups = clean_raw_ehr_dataframe(raw_sample)
    assert list(y) == list((1, 1, 0, 0))
    assert groups.nunique() == 3
    assert list(X_clean["primary_diagnosis_group"]) == ["Circulatory", "Diabetes", "Respiratory", "Other"]
    assert list(X_clean["total_prior_visits"]) == list((3, 6, 0, 1))
    assert list(X_clean["has_polypharmacy"]) == list((0, 1, 0, 0))

    pipeline = build_sklearn_pipeline()
    pipeline.fit(X_clean, y)
    probs = pipeline.predict_proba(X_clean)[:, 1]
    assert len(probs) == 4
