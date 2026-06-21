# Triagegeist

![Triagegeist cover](assets/triagegeist-cover.png)

Triagegeist is an explainable emergency-department triage research prototype built for the [Kaggle Triagegeist competition](https://www.kaggle.com/competitions/triagegeist). It predicts five-level urgency from information available at arrival, then audits under-triage, uncertainty, subgroup performance, and escalation-only safety rules.

This is a clinician-facing second-look tool, not an autonomous triage system.

## Final Submission

- Public notebook: `notebooks/triagegeist_kaggle_notebook.ipynb`
- Kaggle writeup: `WRITEUP.md`
- Required cover: `assets/triagegeist-cover.png` (560 x 280)
- Submission checklist: `SUBMISSION_CHECKLIST.md`
- Package validator: `scripts/validate_submission_package.py`

The competition is judged from the public notebook and writeup. A prediction CSV is not required for eligibility.

## Data

The final notebook uses the CDC/NCHS **2021 National Hospital Ambulatory Medical Care Survey Emergency Department Public Use Data File**.

- Documentation: https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc21-ed-508.pdf
- Target: `IMMEDR`, renamed to `acuity`
- Labels: 1 Immediate, 2 Emergent, 3 Urgent, 4 Semi-urgent, 5 Nonurgent
- Eligible labeled rows: 10,495
- Notebook-ready table: `data/processed/nhamcs2021_triage.csv`

NHAMCS is a CDC/NCHS public-use dataset. This project cites the source documentation and uses the data only for retrospective research/proof-of-concept modeling, consistent with the public-use release.

Only arrival-time fields are modeled. Diagnosis, treatment, imaging, medication, disposition, admission, procedures, and length of stay are blocked.

## Reproduce

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-kaggle.txt
python scripts\prepare_nhamcs_dataset.py
python scripts\run_submission_validation.py
python -m unittest discover -s tests -v
python scripts\validate_submission_package.py
```

The final validation configuration is three-fold stratified OOF CatBoost with pruned clinical features, lightweight TF-IDF complaint text, class-aware sample weighting, and tuned adult/pediatric high-acuity thresholds.

## Final OOF Results

| Metric | Value |
|---|---:|
| Macro F1 | 0.351 |
| Accuracy | 0.444 |
| Quadratic weighted kappa | 0.363 |
| High-acuity recall | 0.735 |
| Under-triage rate | 0.265 |

Escalation-only safety rules increase high-acuity recall to 0.780 and reduce under-triage to 0.220, with lower macro F1. The weakest major slice is pediatric patients: high-acuity recall is approximately 0.542.

## Kaggle Notebook Setup

1. Upload or attach this repository as a Kaggle Dataset.
2. Attach `data/processed/nhamcs2021_triage.csv` to the notebook.
3. Import `notebooks/triagegeist_kaggle_notebook.ipynb`.
4. Run all cells and confirm there are no errors.
5. Save a public notebook version and attach it to the Kaggle Writeup.
6. Upload `assets/triagegeist-cover.png` and attach the public project/repository link.

The notebook writes generated artifacts to `/kaggle/working/triagegeist-output`, because Kaggle input datasets are read-only.

## Project Layout

- `triagegeist/`: data adapters, feature engineering, models, evaluation, fairness, safety, reporting
- `scripts/`: data preparation, validation, training, and optional experiments
- `notebooks/`: final judge-facing Kaggle notebook
- `reports/submission_validation_final/`: reproducible OOF evidence
- `app.py`: Streamlit clinician workflow prototype

## Safety

NHAMCS `IMMEDR` is an urgency-to-be-seen field, not a perfect ESI label. Results are retrospective, single-dataset, and not externally calibrated. The model must not be used for patient care without external validation, prospective testing, governance, and clinical oversight.
