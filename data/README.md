# Data

The final Kaggle notebook uses the **2021 National Hospital Ambulatory Medical Care Survey Emergency Department Public Use Data File** from the U.S. CDC/NCHS.

- Source documentation: https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc21-ed-508.pdf
- Raw local file: `data/raw/ed2021-spss.sav`
- Reproducible notebook table: `data/processed/nhamcs2021_triage.csv`
- Target: `IMMEDR`, renamed to `acuity` and restricted to levels 1-5

NHAMCS is distributed by CDC/NCHS as a public-use file. This repository uses it for retrospective research/proof-of-concept modeling and cites the official documentation so reviewers can verify the source and access terms.

The processed table contains only arrival-time model fields plus the target. Downstream diagnosis, treatment, imaging, medication, disposition, admission, and length-of-stay fields are excluded.

Regenerate it with:

```powershell
python scripts/prepare_nhamcs_dataset.py
```
