"""Tests for observable batch quality, leakage-free preprocessing, and literature baselines."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import unittest
import numpy as np
import pandas as pd
from src.data_pipeline import TabPreprocessor
from src.data_quality import compute_observable_batch_quality, fit_reference_quality_stats
from src.failure_baselines import (
    estimate_cbpe_macro_f1,
    fit_validation_calibration_state,
    score_literature_baselines,
)
from src.stress_engine import StressTestEngine


class TestFailureFrameworkComponents(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        self.X_train = pd.DataFrame({
            "num1": rng.normal(10.0, 2.0, 300),
            "num2": rng.normal(50.0, 5.0, 300),
            "cat1": rng.choice(["A", "B", "C"], size=300, p=[0.6, 0.3, 0.1]),
        })
        self.X_batch = pd.DataFrame({
            "num1": rng.normal(10.0, 2.0, 150),
            "num2": rng.normal(50.0, 5.0, 150),
            "cat1": rng.choice(["A", "B", "C"], size=150, p=[0.6, 0.3, 0.1]),
        })

    def test_observable_quality_detects_raw_missingness_and_outliers(self):
        ref = fit_reference_quality_stats(self.X_train, ["num1", "num2"], ["cat1"])
        q_clean = compute_observable_batch_quality(self.X_batch, ref)
        self.assertAlmostEqual(q_clean["obs_missing_rate"], 0.0, places=5)
        self.assertGreater(q_clean["obs_data_quality_score"], 0.80)

        stress = StressTestEngine(random_state=42)
        X_miss, _ = stress.apply_missingness(self.X_batch, missing_rate=0.35)
        q_miss = compute_observable_batch_quality(X_miss, ref)
        self.assertGreater(q_miss["obs_missing_rate"], 0.25)
        self.assertLess(q_miss["obs_data_quality_score"], q_clean["obs_data_quality_score"])

        X_out, _ = stress.apply_outliers(self.X_batch, ["num1", "num2"], ref.num_stds, outlier_rate=0.20, magnitude_std=6.0)
        q_out = compute_observable_batch_quality(X_out, ref)
        self.assertGreater(q_out["obs_outlier_rate"], 0.10)
        self.assertLess(q_out["obs_data_quality_score"], q_clean["obs_data_quality_score"])

    def test_preprocessor_handles_unseen_missingness_without_leakage(self):
        prep = TabPreprocessor(["num1", "num2"], ["cat1"]).fit(self.X_train)
        X_dirty = self.X_batch.copy()
        X_dirty.loc[:20, "num1"] = np.nan
        X_dirty.loc[:10, "cat1"] = np.nan
        X_out = prep.transform(X_dirty)
        self.assertEqual(int(X_out.isnull().sum().sum()), 0)
        self.assertEqual(len(X_out), len(X_dirty))

    def test_literature_baselines_scoring(self):
        rng = np.random.RandomState(7)
        val_y = rng.randint(0, 2, size=200)
        val_p = np.where(val_y == 1, 0.85, 0.15)
        cstate = fit_validation_calibration_state(val_p, val_y, val_p, val_y)
        self.assertGreater(cstate.val_accuracy, 0.95)

        cbpe_f1 = estimate_cbpe_macro_f1(val_p)
        self.assertGreater(cbpe_f1, 0.80)

        res = score_literature_baselines(
            np.full(100, 0.52),
            {"max_psi": 0.45, "max_ks_stat": 0.35},
            cstate,
        )
        self.assertIn("ATC (Garg et al., ICLR 2022)", res)
        self.assertIn("DoC (Guillory et al., ICCV 2021)", res)
        self.assertEqual(res["Drift Threshold (Rabanser 2019)"]["pred"], 1)


if __name__ == "__main__":
    unittest.main()
