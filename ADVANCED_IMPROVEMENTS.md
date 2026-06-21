# Advanced Improvement Plan

This project should improve by adding clinically meaningful safety and audit layers, not by chasing suspicious leaderboard tricks.

| Upgrade | Why it matters | Expected impact | Difficulty | Clinical relevance | Kaggle impact | Code strategy | Worth adding now |
|---|---|---|---|---|---|---|---|
| NEWS2, shock index, modified shock index | Captures physiologic instability from first vitals | Better high-acuity signal and explainability | Low | High | Medium | Already in `features.py`; extended with interactions | Yes |
| Altered mental status flags | AMS is a high-risk triage cue | Better neurologic/sepsis detection | Low | High | Medium | Regex/ontology flags from complaint text | Yes |
| Pediatric vital adjustment | Adult thresholds miss children | Better pediatric under-triage audit | Medium | Very high | Medium | Added pediatric risk feature and pediatric threshold; next is separate pediatric branch | Yes |
| Comorbidity burden | Chronic disease changes risk | Better older adult/cardiopulmonary risk | Low | High | Medium | Sum history flags and age interactions | Yes |
| Operational ED stress | Crowding changes risk and workflow | Stronger operational story | Medium | Medium-high | Medium | Arrival congestion and workload interactions | Yes when fields exist |
| Escalation-only safety rules | ML should not suppress obvious danger | Reduces clinically indefensible under-triage | Low | Very high | High for credibility | `triagegeist/safety.py` postprocessor | Yes |
| Semantic complaint embeddings | Captures similar complaints beyond keywords | Better text generalization | Medium | Medium | Medium | SentenceTransformer + TF-IDF fusion | Already present |
| Complaint clustering | Finds failure modes and complaint groups | Better insights, not always higher score | Medium | Medium | Medium | Cluster embeddings in report/notebook | Later |
| Probability calibration | Thresholds need meaningful risk | Better review thresholds | Medium | High | Medium | OOF logistic calibrator | Yes |
| Entropy uncertainty | Flags ambiguous predictions | Better human-AI collaboration | Low | High | Medium | Entropy + review triggers in predictions/app | Yes |
| Failure taxonomy | Converts misses into research findings | Better writeup and clinical insight | Low | High | High | `write_error_analysis` reason labels | Yes |
| Fairness by insurance | Socioeconomic bias proxy | Better safety audit | Low | High | Medium | `insurance_type` alias and group metric | Yes |
| Publication-quality plots | Makes judging easier | Better communication | Low-medium | Medium | High | Added uncertainty/safety figures | Yes |
| Queue prioritization UI | Shows workflow impact pathway | Better product credibility | Medium | High | Medium | Streamlit queue tab | Yes |
| Retrieval-augmented reasoning | Could cite triage guidelines | Stronger explanation but higher risk of brittle demos | High | Medium | Medium | Use only as optional explanation layer | Not now |
| Separate pediatric model branch | More realistic than one threshold | Likely best slice improvement | Medium-high | Very high | High | Train/evaluate pediatric/adult models separately | Next best upgrade |
| Constrained optimization | Optimizes macro F1 subject to recall floor | Better safety-aware model selection | Medium | Very high | High | Select threshold/model by recall constraint | Next best upgrade |

## Implemented in this pass

- Escalation-only safety rules in `triagegeist/safety.py`
- Uncertainty entropy and clinician review triggers in `evaluation.attach_predictions`
- Pediatric risk feature, AMS/stroke/respiratory failure/cardiac text flags, comorbidity burden, and interaction features in `features.py`
- Insurance fairness group support
- Uncertainty and safety override visualizations in `reporting.py`
- Modern Streamlit clinical dashboard with queue prioritization, risk cards, confidence, entropy, and safety-rule audit

## Next most valuable additions

1. Separate adult and pediatric evaluation/model branches.
2. Constrained model selection: maximize macro F1 while enforcing minimum high-acuity recall.
3. Complaint embedding clustering for failure taxonomy and clinical subgroup discovery.
4. External calibration/validation on another ED source such as MIMIC-IV-ED.
