# Triagegeist: A Second-Look Safety Layer for Emergency Triage

**Subtitle:** Predicting five-level urgency while exposing under-triage, uncertainty, and subgroup failure modes.

## Clinical Problem

Emergency-department triage is performed quickly, with incomplete information and heavy cognitive load. The dangerous error is not merely assigning the wrong class; it is under-triage: a patient who needs immediate or emergent care is assigned a lower urgency and may wait too long.

Triagegeist is a retrospective research prototype for a clinician-facing second look. It predicts five-level urgency from intake information, then exposes the evidence needed to decide whether that prediction is trustworthy: high-acuity probability, uncertainty, subgroup performance, and escalation-only safety rules. It is not intended to replace a triage nurse or physician.

## Data

The final submission uses the U.S. CDC/NCHS **2021 National Hospital Ambulatory Medical Care Survey Emergency Department Public Use Data File**. The official documentation describes NHAMCS as a national probability-sample survey of visits to hospital emergency departments.

Source documentation:
https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc21-ed-508.pdf

NHAMCS is distributed as a public-use file by CDC/NCHS. This submission cites the official documentation and uses the dataset for retrospective research/proof-of-concept modeling, consistent with that public-use access.

The target is `IMMEDR`, "immediacy with which patient should be seen", restricted to its five valid triage levels:

1. Immediate
2. Emergent
3. Urgent
4. Semi-urgent
5. Nonurgent

After removing blank, unknown, no-triage, and non-triaging-site records, 10,495 labeled visits remain.

The model uses only information available at or near arrival: age, sex, race/ethnicity, arrival mode/source, insurance category, pain score, chief complaint, and initial vital signs. Derived features include shock index, pulse pressure, NEWS2-like and qSOFA-like signals, vital-instability flags, complaint ontology flags, missingness indicators, and age-vital interactions.

Downstream diagnosis, treatment, laboratory, imaging, medication, procedure, disposition, admission, and length-of-stay fields are excluded. This is enforced by explicit feature lists and a leakage audit.

## Methodology

The final model is CatBoost trained through a scikit-learn pipeline:

- Median imputation and robust scaling for numeric fields
- One-hot encoding for intake categories
- Lightweight TF-IDF unigrams and bigrams for chief complaint text
- Class-balanced sample weights with extra weight for high-acuity classes
- Three-fold stratified out-of-fold validation
- Separate tuned high-acuity thresholds for adults and pediatric patients

The public notebook uses a compact text profile and does not download an external embedding model, which keeps the run reproducible in Kaggle.

Probability calibration was treated as an ablation, not assumed to be beneficial. The original implementation fit and evaluated its calibrator on the same OOF labels, which was optimistic. The final code cross-fits calibration so every calibrated validation prediction comes from a calibrator that did not see that row. Cross-fitted logistic calibration improved accuracy but reduced macro F1 and high-acuity recall, so the uncalibrated model is the final prediction path.

Triagegeist also evaluates an escalation-only hybrid layer. Deterministic safety rules may raise urgency for combinations such as severe hypoxia, hypotension, altered mental status, or high-risk complaint patterns, but they never downgrade a model prediction.

## Results

Final three-fold OOF results on 10,495 NHAMCS visits:

| Metric | CatBoost |
|---|---:|
| Accuracy | 0.444 |
| Macro F1 | 0.351 |
| Weighted F1 | 0.463 |
| Quadratic weighted kappa | 0.363 |
| High-acuity recall | 0.735 |
| Under-triage rate | 0.265 |

Class performance is uneven. Acuity 3 and 4 are substantially easier than the rare acuity 1 and 5 classes. Resuscitation recall is 0.301 and emergent recall is 0.675. These results are not deployment-grade, but they are an honest measure of the task under arrival-time and leakage constraints.

The escalation-only safety layer increases high-acuity recall from 0.735 to 0.780 and reduces under-triage from 26.5% to 22.0%. That improvement comes with lower macro F1, from 0.351 to 0.324. The tradeoff is kept visible rather than hidden inside one headline score.

The strongest failure finding is pediatric performance. Among patients aged 0-17, high-acuity recall is approximately 0.542, corresponding to under-triage around 45.8%. Younger adults are also weaker than older groups. This suggests that one global model plus one pediatric threshold is insufficient; age-adjusted physiology and a dedicated pediatric branch are better next steps.

Cross-fitted logistic calibration produced accuracy 0.564 and QWK 0.429, but high-acuity recall fell to 0.523 and under-triage rose to 47.7%. It was therefore rejected for the final operating point.

## Insight And Impact

The useful contribution is not a claim that a simple model solves triage. It is a reproducible way to inspect how a triage model fails:

- Under-triage is reported directly, not buried in accuracy.
- Calibration is accepted or rejected by measured clinical tradeoffs.
- Safety rules are escalation-only and separately audited.
- Fairness slices identify where recall deteriorates.
- Uncertainty and confidence support clinician review rather than automation.
- Leakage controls preserve the intended arrival-time decision point.

A responsible impact pathway begins with retrospective audit, followed by external validation, silent prospective testing, and only then narrowly scoped decision support.

## Limitations

`IMMEDR` is an urgency-to-be-seen rating, not a perfect Emergency Severity Index label. NHAMCS is survey data with missingness, coding noise, and limited clinical context. The analysis is not externally validated, does not use a hospital-held-out cohort, and does not estimate prospective workflow effects.

Thresholds are tuned on OOF predictions and remain exploratory. The safety rules improve recall but reduce overall classification quality. Subgroup estimates may be unstable for small groups. No result should be interpreted as evidence that this system is safe for autonomous clinical use.

## Reproducibility

The repository contains:

- `notebooks/triagegeist_kaggle_notebook.ipynb`: public end-to-end notebook
- `data/processed/nhamcs2021_triage.csv`: leakage-safe notebook table
- `scripts/prepare_nhamcs_dataset.py`: raw SPSS preparation
- `scripts/run_submission_validation.py`: final OOF experiment
- `reports/submission_validation_final/`: metrics and slice artifacts
- `requirements-kaggle.txt`: minimal runtime
- `scripts/validate_submission_package.py`: eligibility checks

Run:

```powershell
pip install -r requirements-kaggle.txt
python scripts/prepare_nhamcs_dataset.py
python scripts/run_submission_validation.py
python -m unittest discover -s tests -v
python scripts/validate_submission_package.py
```
