"""Kontrole definicji pary, podziałów oraz równoważności obliczeń w GA."""
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import evaluation as ev, speed_dating as sd, tuning


class DecisionTests(unittest.TestCase):
    def test_exact_budget_with_ties(self):
        scores = pd.Series([0.8, 0.8, 0.8, 0.1])
        self.assertEqual(ev.top_fraction(scores, 0.5).tolist(), [True, True, False, False])
        self.assertEqual(sd.precision_at_k([1, 0, 1, 1], scores, 0.5), 0.5)

    def test_threshold_is_not_a_rank_metric(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4])
        cutoff = ev.f1_threshold(y, p)
        self.assertEqual(cutoff, 0.3)
        self.assertEqual(sd.scores(y, p)["F1 (match)"], 0)
        self.assertEqual(sd.scores(y, p, cutoff)["F1 (match)"], 1)
        self.assertEqual(sd.scores(y, p, cutoff)["ROC AUC"], 1)

    def test_holdout_cannot_promote_third_model(self):
        control = type("Control", (), {"y_test": np.array([0, 1])})()
        cv = pd.DataFrame({"CV AUC": [0.60, 0.65, 0.63]}, index=["RF", "GA", "soft"])
        fake = {"RF": [0.5, 0.5], "GA": [0.7, 0.3], "soft": [0.1, 0.9]}
        with patch.object(ev, "fit_and_predict", side_effect=lambda scores, data: (0.9, scores)):
            _, candidate, winner = ev.check_holdout(control, fake, cv)
        self.assertEqual((candidate, winner), ("GA", "RF"))

    def test_bootstrap_keeps_pairs_and_counts_ties(self):
        predictions = pd.DataFrame({
            "fala": np.repeat(np.arange(5), 2), "match": [0, 1] * 5,
            ev.BASE: [0.5] * 10, "idealny": [0.1, 0.9] * 5,
        })
        intervals = ev.paired_bootstrap(predictions, "idealny")
        self.assertEqual(intervals, {"AUC": [1, 1], "różnica": [0.5, 0.5]})

    def test_bootstrap_matches_direct_auc(self):
        rng = np.random.default_rng(0)
        parts = [pd.DataFrame({"fala": wave, "match": rng.permutation([1, 1] + [0] * (3 + wave)),
                               ev.BASE: rng.random(5 + wave), "model": rng.random(5 + wave)}) for wave in range(5)]
        direct = []
        for draw in product(range(5), repeat=5):
            sample = pd.concat([parts[i] for i in draw])
            direct.append(roc_auc_score(sample.match, sample["model"]))
        interval = ev.paired_bootstrap(pd.concat(parts, ignore_index=True), "model")["AUC"]
        np.testing.assert_allclose(interval, np.percentile(direct, [2.5, 97.5]))

    def test_equal_budget_genetic_search(self):
        for with_mask in (True, False):
            seen = []

            def assess(batch, generation):
                seen.extend((tuple(p.values()), mask.tobytes()) for p, mask in batch)
                return [generation + mask.mean() for _, mask in batch]

            tuning.genetic_search(42, 123, assess, with_mask, tuning.GENERATIONS)
            self.assertEqual(len(seen), tuning.BUDGET)
            self.assertEqual(len(set(seen)), tuning.BUDGET)


@unittest.skipUnless((sd.DATA / "meetings_train.csv").exists(), "Najpierw uruchom notatniki 1–3")
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = sd.load_data()
        cls.dev = sd.development_data(cls.full)

    def test_participants_are_disjoint(self):
        parts = [self.dev.train, self.dev.test, self.full.test]
        self.assertEqual([len(frame) for frame in parts], [2270, 1026, 888])
        known = set()
        for frame in parts:
            people = set(frame.iid_woman) | set(frame.iid_man)
            self.assertFalse(known & people)
            known.update(people)
        self.assertEqual(len(known), 551)
        self.assertEqual(self.dev.y_train.sum(), 360)

    def test_inputs_do_not_contain_decisions(self):
        scorecard = {"dec", "match", "attr", "sinc", "intel", "fun", "amb", "shar", "like", "prob", "met"}
        forbidden = {"iid", "id", "pid", "wave", "outcome", "match_es", "length", "you_call", "them_cal"}
        forbidden |= scorecard | {f"{name}_o" for name in scorecard}
        X = self.dev.X_train
        names = set(map(sd.base_name, X))
        self.assertFalse(forbidden & names)
        self.assertFalse([name for name in names if name.endswith(("_s", "_2", "_3"))])
        self.assertEqual(sd.short_features(X).shape[1], 22)
        self.assertEqual(len(self.dev.columns.all), len(set(self.dev.columns.all)))
        self.assertTrue({"race_man", "race_woman"} <= set(self.dev.columns.nominal))
        for person in ["woman", "man"]:
            block = X[[f"{trait}1_1_{person}" for trait in sd.TRAITS]]
            np.testing.assert_allclose(block.dropna().sum(axis=1), 100)
        raw = self.dev.train
        missing = raw[["race_man", "race_woman"]].isna().any(axis=1)
        self.assertTrue(X.loc[missing, "samerace_woman"].isna().all())

    def test_order_and_corrupt_duplicate(self):
        raw = self.dev.train.iloc[:20]
        normal = sd.prepare_features(raw)
        pd.testing.assert_frame_equal(normal, sd.prepare_features(raw.iloc[:, ::-1]))
        normal.loc[0, "age_o_woman"] = -1
        with self.assertRaisesRegex(ValueError, "age_man"):
            sd.find_duplicated_columns(normal)

    def test_validation_coverage(self):
        d = self.dev
        X, y, waves = d.X_train, d.y_train, d.groups_train
        splits = sd.group_splits(X, y, waves)
        self.assertEqual(len(splits), 10)
        for train, valid in splits:
            self.assertFalse(set(waves.iloc[train]) & set(waves.iloc[valid]))
            self.assertEqual(y.iloc[valid].nunique(), 2)
        for offset in [0, 5]:
            indices = np.concatenate([v for _, v in splits[offset:offset + 5]])
            np.testing.assert_array_equal(np.sort(indices), np.arange(len(y)))

    def test_cached_preprocessing_equals_full_pipeline(self):
        d = self.dev
        train, valid = sd.group_splits(d.X_train, d.y_train, d.groups_train)[0]
        fit, check, _, _, owners = tuning.encode_fold(d, train, valid)
        mask = np.random.default_rng(123).random(len(d.columns.all)) < 0.7
        columns = d.columns.subset(np.array(d.columns.all)[mask])
        pre = sd.make_preprocess(columns)
        np.testing.assert_allclose(fit[:, mask[owners]], pre.fit_transform(d.X_train.iloc[train]), atol=1e-6)
        np.testing.assert_allclose(check[:, mask[owners]], pre.transform(d.X_train.iloc[valid]), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
