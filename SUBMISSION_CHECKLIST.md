# Triagegeist Submission Checklist

Deadline shown by Kaggle: **June 22, 2026 at 03:30 IST**.

## Required Kaggle Assets

- [ ] Public Kaggle Notebook attached to the Writeup
- [ ] Notebook run completed end-to-end with no errors
- [ ] Kaggle Writeup submitted, not left as a draft
- [ ] Writeup is no more than 2,000 words
- [ ] Track selected in the Writeup
- [ ] Cover image uploaded from `assets/triagegeist-cover.png` (560 x 280)
- [ ] Public project link attached
- [ ] Repository/project link opens without login

## Final Content Checks

- [ ] Clinical problem is specific: second-look support for ED acuity and under-triage
- [ ] NHAMCS 2021 source and CDC documentation are cited
- [ ] `IMMEDR` is described as urgency-to-be-seen, not as a perfect ESI label
- [ ] Only arrival-time features are presented as model inputs
- [ ] OOF metrics and subgroup findings are reported honestly
- [ ] Limitations state that the prototype is not for autonomous clinical use
- [ ] Reproduction steps point to `requirements-kaggle.txt`

## Local Validation

```powershell
python -m unittest discover -s tests -v
python scripts/validate_submission_package.py
```
