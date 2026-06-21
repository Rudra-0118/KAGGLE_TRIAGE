from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from triagegeist.competition import cross_fit_probability_calibration, make_submission
from triagegeist.evaluation import quadratic_weighted_kappa
from triagegeist.modeling import prepare_xy


class CompetitionTests(unittest.TestCase):
    def test_qwk_matches_sklearn(self) -> None:
        y_true = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        y_pred = np.array([1, 2, 2, 3, 3, 4, 4, 5, 5, 4])
        expected = cohen_kappa_score(y_true, y_pred, weights="quadratic")
        self.assertAlmostEqual(quadratic_weighted_kappa(y_true, y_pred), expected)

    def test_cross_fitted_calibration_is_normalized(self) -> None:
        rng = np.random.default_rng(42)
        y_true = np.tile(np.arange(1, 6), 20)
        raw = rng.uniform(0.05, 1.0, size=(len(y_true), 5))
        raw[np.arange(len(y_true)), y_true - 1] += 0.8
        raw = raw / raw.sum(axis=1, keepdims=True)

        calibrated, final_calibrator = cross_fit_probability_calibration(
            y_true,
            raw,
            calibrator="logreg",
            n_splits=5,
            random_state=42,
        )

        self.assertEqual(calibrated.shape, raw.shape)
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0, atol=1e-8)
        self.assertEqual(final_calibrator.transform(raw).shape, raw.shape)

    def test_submission_matches_requested_schema(self) -> None:
        test_df = pd.DataFrame({"patient_id": ["TG-1", "TG-2"]})
        submission = make_submission(
            test_df,
            np.array([2, 4]),
            id_column="patient_id",
            target="triage_acuity",
        )
        self.assertEqual(list(submission.columns), ["patient_id", "triage_acuity"])
        self.assertEqual(submission.to_dict("records"), [
            {"patient_id": "TG-1", "triage_acuity": 2},
            {"patient_id": "TG-2", "triage_acuity": 4},
        ])

    def test_missing_numeric_features_remain_numeric(self) -> None:
        features, _ = prepare_xy(pd.DataFrame({"age": [45], "chief_complaint": ["chest pain"]}))
        self.assertTrue(pd.api.types.is_numeric_dtype(features["diastolic_bp"]))
        self.assertTrue(features["diastolic_bp"].isna().all())


if __name__ == "__main__":
    unittest.main()
