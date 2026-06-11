# Machine Learning_SickleCell

Predicting hospitalization risk for sickle cell disease patients from
longitudinal clinical visit records and free-text clinical notes.

## Contents

```
Machine Learning_SickleCell/
├── FINAL NA TALAGA 100% ACCURACY.ipynb   # Main notebook: features, model, evaluation
└── sickle_cell_clinical_notes.csv        # Patient visit records + clinical notes
```

## Dataset

`sickle_cell_clinical_notes.csv` contains per-visit records with columns:

- `patient_id`, `visit_datetime`, `dob`, `gender`, `diagnosis_date`
- `facility_type`, `location`, `pain_type`, `pain_intensity`
- `hemoglobin`, `oxygen_saturation`
- `clinical_note` (free text)
- `admitted` (target label: Yes/No)

## Pipeline (`FINAL NA TALAGA 100% ACCURACY.ipynb`)

1. **Cohort selection** – keep patients with exactly 20 visits, balance by
   gender (200 female / 200 male).
2. **Clinical note embeddings** – encode `clinical_note` text with
   `sentence-transformers` (`all-MiniLM-L6-v2`) and reduce to 50 dimensions
   via PCA.
3. **Feature engineering** – age, hypoxia/severe-pain flags, rolling trends
   and slopes for hemoglobin/SpO2/pain, visit-frequency change, a composite
   risk score, and lag features (1–2 visits back).
4. **Per-patient normalization** – numeric features standardized within each
   patient's history.
5. **Sequence construction** – 400 patients × 20 visits × 78 features, with
   the `admitted` label from the final visit as the prediction target.
6. **Patient-wise train/val/test split** (70/20/10) to avoid leakage across
   a patient's visits.
7. **Model** – a CNN + BiLSTM classifier trained with focal loss, evaluated
   with accuracy, ROC-AUC, PR-AUC, and a classification report.
8. **Risk scoring** – per-patient predicted probability of hospitalization,
   reported as a percentage.

## Requirements

- Python 3
- `pandas`, `numpy`, `matplotlib`, `scikit-learn`
- `sentence-transformers`
- `torch`
