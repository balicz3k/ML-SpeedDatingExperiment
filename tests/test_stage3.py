"""Małe dane sztuczne: bez plików źródłowych, holdoutu i testu końcowego."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.active_learning import FULL, STRATEGIES, learning_curve, query, simulate, trajectory
from src.imbalance import (CATEGORICAL, FEATURES, METHODS, NUMERIC, POINTS, compare_methods,
                           fit_pairs, synthetic_checks)
from src.speed_dating import group_splits


class Stage3Test(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.X = pd.DataFrame(rng.random((100, len(NUMERIC))), columns=NUMERIC)
        for person, block in zip(("woman", "man"), POINTS):
            self.X["age_" + person] = rng.integers(20, 30, len(self.X)).astype(float)
            self.X[block] = self.X[block].div(self.X[block].sum(axis=1), axis=0) * 100
        for code in CATEGORICAL:
            self.X[code] = rng.integers(1, 5, len(self.X)).astype(float)
        self.y = pd.Series((np.arange(100) % 5 == 0).astype(int))
        self.groups = pd.Series(np.repeat(np.arange(10), 10))

    def test_resample_train_only(self):
        self.assertEqual(len(FEATURES), 19)
        self.assertFalse(any("order" in c for c in FEATURES))
        self.X.loc[0, POINTS[0]] = np.nan
        self.X.loc[1, CATEGORICAL] = np.nan
        valid = self.X.iloc[80:].copy()
        valid["race_man"] = 99.
        for method, n in zip(METHODS, (80, 80, 128, 32, 128)):
            with self.subTest(method=method):
                audit = {}
                model = fit_pairs(self.X.iloc[:80], self.y.iloc[:80], method, audit=audit)
                self.assertEqual(audit["n_po"], n)
                self.assertEqual(len(model.score(valid)), len(valid))
                self.assertEqual(model.scaler.n_samples_seen_, 80)
                self.assertNotIn(99., model.encoder.named_transformers_["kody"].categories_[2])
                if method == "SMOTENC":
                    self.assertEqual(audit["syntetyczne"], 48)
                    for key in ("poza_zakresem", "obcy_kod", "błędna_suma"):
                        self.assertEqual(audit[key], 0)

    def test_invalid_synthetic_pair(self):
        extra = self.X.iloc[:1].copy()
        extra.loc[0, ["age_man", "race_woman", "attr1_1_man"]] = [100.5, 99., 101.]
        checks = synthetic_checks(self.X, extra)
        self.assertTrue(all(value == 1 for value in checks.values()))

    def test_calibration_excludes_whole_waves(self):
        splits = group_splits(self.X, None, self.groups)
        train, valid = splits[0]
        with patch("src.imbalance.fit_pairs", wraps=fit_pairs) as fit:
            rows, _ = compare_methods(self.X, self.y, self.groups, splits[:1])
        self.assertEqual(len(rows), 5)
        self.assertEqual(fit.call_count, 5 * 4)
        for call in fit.call_args_list:
            indices = call.args[0].index
            self.assertFalse(set(valid) & set(indices))
            missing = np.setdiff1d(train, indices)
            self.assertTrue(set(self.groups.iloc[indices]).isdisjoint(self.groups.iloc[missing]))

    def test_common_start_and_no_repeated_questions(self):
        starts = []
        for strategy in STRATEGIES:
            asked = []

            def reveal(indices):
                asked.extend(indices)
                return self.y.iloc[indices]

            for budget, batch, count, _, model, _ in trajectory(
                    self.X, reveal, strategy, seed=42, budgets=(20, 40, 60)):
                if budget == 20:
                    starts.append(batch)
                self.assertEqual(len(asked), count)
                self.assertEqual(len(set(asked)), budget)
                self.assertEqual(model.scaler.n_samples_seen_, count)
                self.assertAlmostEqual(model.scaler.mean_[0], self.X.iloc[asked].age_woman.mean())
        np.testing.assert_array_equal(starts, [starts[0]] * 3)

    def test_without_second_class_keep_sampling(self):
        rounds = trajectory(self.X, lambda i: np.zeros(len(i)), STRATEGIES[1], 3, (10, 20))
        for _, _, _, rate, model, _ in rounds:
            self.assertIsNone(model)
            self.assertEqual(rate, 0.)

    def test_identical_vectors_do_not_repeat(self):
        model = fit_pairs(self.X, self.y)
        pool = self.X.iloc[[0] * 10]
        selected = query(model, pool, 7, STRATEGIES[2], np.random.default_rng(1))
        self.assertEqual(len(set(selected)), 7)

    def test_full_supervision_once_per_fold(self):
        splits = group_splits(self.X, None, self.groups)[:2]
        rows = simulate(self.X, self.y, splits, seeds=(42, 43), budgets=(25, 50))
        self.assertEqual(len(rows[rows.strategia == FULL]), 2)
        for row in rows[rows.strategia != FULL].itertuples():
            self.assertTrue(set(map(int, row.nowe_indeksy.split())) <= set(splits[row.fold][0]))
        curve = learning_curve(rows)
        self.assertEqual(len(curve), 7)
        self.assertEqual(curve.loc[curve["budżet"] == 25, "AP_mean"].nunique(), 1)


if __name__ == "__main__":
    unittest.main()
