"""Held-out ridge: split identity, train-only preprocessing, nulls and provenance."""

import copy
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

from pseudopopulation_ridge import fit_ridge_decoding, run_ridge_decoding, plot_ridge_pairs, plot_ridge_timecourses


def synthetic_population():
    rng = np.random.default_rng(16)
    rows, values = [], []
    for condition in (0, 1):
        for category, offset in [("slow", 1.), ("fast", 4.)]:
            for bout in range(20):
                speed = offset + rng.uniform(-.3, .3)
                signal = speed + rng.normal(0, .03)
                for start in (-.5, 0.):
                    rows.append(dict(condition=condition, target_category=category, pseudo_bout_id=bout,
                        bin_start_s=start, bin_end_s=start+.5, bin_center_s=start+.25, early_speed_median=speed))
                    values.append([signal, signal*2, signal*.5, rng.normal()])
    labels = pd.DataFrame(rows).set_index(["condition", "target_category", "pseudo_bout_id", "bin_start_s"])
    axis = pd.DataFrame({"neuron_id": range(4)}, index=pd.RangeIndex(4, name="neuron_column"))
    data = pd.DataFrame(values, index=labels.index, columns=axis.index)
    return dict(data={"raw": data, "baseline_subtracted": data-3}, labels=labels, neuron_axis=axis,
        settings=dict(bin_width_s=.5, binned_window_s=[-.5, .5], baseline_window_s=[-1., -.7]))


class RidgeDecodingTests(unittest.TestCase):
    settings = dict(analysis_window_s=(-.5, .5), n_repeats=3, inner_folds=3, alphas=(.01, 1., 100.), random_state=8)

    @classmethod
    def setUpClass(cls):
        cls.prepared = synthetic_population()
        cls.bundle = fit_ridge_decoding(cls.prepared, **cls.settings)

    def test_splits_keep_full_keys_and_record_only_training_permutations(self):
        splits = self.bundle["splits"]
        self.assertFalse(splits.duplicated(["repeat", "condition", "target_category", "pseudo_bout_id"]).any())
        for _, group in splits.groupby(["repeat", "condition"]):
            train, test = group.loc[group.partition.eq("train")], group.loc[group.partition.eq("test")]
            self.assertEqual(len(train), 32)
            self.assertEqual(len(test), 8)
            self.assertEqual(train.groupby("target_category").size().tolist(), [16, 16])
            self.assertEqual(test.groupby("target_category").size().tolist(), [4, 4])
            np.testing.assert_array_equal(np.sort(train.speed_true), np.sort(train.shuffled_training_speed))
            self.assertTrue(test.shuffled_training_speed.isna().all())
            self.assertTrue(test.inner_validation_fold.eq(-1).all())
            self.assertEqual(set(train.inner_validation_fold), {0, 1, 2})
            source = train.set_index(["target_category", "pseudo_bout_id"])
            source_keys = pd.MultiIndex.from_frame(train[["shuffle_source_target_category", "shuffle_source_pseudo_bout_id"]])
            np.testing.assert_array_equal(source.loc[source_keys, "speed_true"], train.shuffled_training_speed)
            # Nulls must shuffle across the category boundary, too.
            self.assertTrue(train.target_category.ne(train.shuffle_source_target_category).any())

    def test_predictions_pair_modes_bins_nulls_and_use_original_test_targets(self):
        p = self.bundle["predictions"]
        identity = ["repeat", "condition", "mode", "bin_start_s", "fit_kind", "partition", "target_category", "pseudo_bout_id"]
        self.assertFalse(p.duplicated(identity).any())
        self.assertTrue(p.loc[p.partition.eq("test"), "speed_true"].equals(p.loc[p.partition.eq("test"), "speed_scored"]))
        for (repeat, condition), group in p.groupby(["repeat", "condition"]):
            assignments = self.bundle["splits"].query('repeat == @repeat and condition == @condition')
            expected = assignments.set_index(["target_category", "pseudo_bout_id"])
            for (mode, start, kind, partition), part in group.groupby(["mode", "bin_start_s", "fit_kind", "partition"]):
                part = part.set_index(["target_category", "pseudo_bout_id"])
                self.assertTrue(expected.loc[part.index, "partition"].eq(partition).all())
                truth = expected.loc[part.index, "shuffled_training_speed" if kind == "shuffled" and partition == "train" else "speed_true"]
                np.testing.assert_array_equal(part.speed_scored, truth)

    def test_metrics_and_known_signal_generalization(self):
        scores = self.bundle["scores"]
        keys = ["repeat", "condition", "mode", "bin_start_s", "fit_kind", "partition"]
        indexed = scores.set_index(keys)
        for identity, rows in self.bundle["predictions"].groupby(keys):
            score = indexed.loc[identity]
            self.assertAlmostEqual(score.mae, mean_absolute_error(rows.speed_scored, rows.speed_predicted))
            self.assertAlmostEqual(score.r2, r2_score(rows.speed_scored, rows.speed_predicted))
        test = scores.loc[scores.partition.eq("test")]
        self.assertGreater(test.loc[test.fit_kind.eq("real"), "r2"].mean(), .98)
        self.assertLess(test.loc[test.fit_kind.eq("shuffled"), "r2"].mean(), .3)
        pairs = test.pivot(index=["repeat", "condition", "bin_start_s", "fit_kind"], columns="mode", values="r2")
        np.testing.assert_allclose(pairs.raw, pairs.baseline_subtracted, atol=1e-10)

    def test_scaling_is_fitted_only_on_outer_and_inner_training_rows(self):
        observed_sizes = []
        original_fit = StandardScaler.fit

        def capture(scaler, x, y=None, **kwargs):
            observed_sizes.append(len(x))
            return original_fit(scaler, x, y, **kwargs)

        with patch.object(StandardScaler, "fit", capture):
            fit_ridge_decoding(self.prepared, **{**self.settings, "n_repeats": 1})
        self.assertEqual(set(observed_sizes), {21, 22, 32})
        again = fit_ridge_decoding(self.prepared, **self.settings)
        pd.testing.assert_frame_equal(again["scores"], self.bundle["scores"])
        pd.testing.assert_frame_equal(again["splits"], self.bundle["splits"])

    def test_invalid_or_incomplete_inputs_fail(self):
        for change in [dict(alphas=(0, 1)), dict(n_repeats=0), dict(test_size=1), dict(inner_folds=1),
                       dict(analysis_window_s=(-.4, .5)), dict(analysis_window_s=(-1., .5))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_ridge_decoding(self.prepared, **{**self.settings, **change})
        missing = copy.deepcopy(self.prepared)
        missing["labels"] = missing["labels"].iloc[1:]
        missing["data"] = {mode: data.iloc[1:] for mode, data in missing["data"].items()}
        with self.assertRaisesRegex(ValueError, "complete pseudobout"):
            fit_ridge_decoding(missing, **self.settings)
        invalid = copy.deepcopy(self.prepared)
        invalid["labels"].iloc[0, invalid["labels"].columns.get_loc("early_speed_median")] += 1
        with self.assertRaisesRegex(ValueError, "constant across bins"):
            fit_ridge_decoding(invalid, **self.settings)

    def test_saved_cache_binds_inputs_settings_and_integrity(self):
        settings = {**self.settings, "n_repeats": 1}
        # mkdir's inherited ACLs work with the Windows sandbox; mkdtemp's 0700 do not.
        parent = Path(__file__).resolve().parents[2]
        temporary = parent / f".test_ridge_{uuid4().hex}"
        temporary.mkdir()
        try:
            args = dict(output_root=temporary, source_sha256={"source.pkl": "synthetic"}, **settings)
            first = run_ridge_decoding(self.prepared, **args)
            self.assertFalse(first["reused"])
            again = run_ridge_decoding(self.prepared, **args)
            self.assertTrue(again["reused"])
            pd.testing.assert_frame_equal(first["bundle"]["predictions"], again["bundle"]["predictions"])
            changed = copy.deepcopy(self.prepared)
            changed["data"]["raw"].iloc[0, 0] += 1
            other = run_ridge_decoding(changed, **args)
            self.assertNotEqual(first["output_dir"], other["output_dir"])
            path = first["output_dir"] / "scores.csv"
            path.write_text("corrupt", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                run_ridge_decoding(self.prepared, **args)
        finally:
            if temporary.resolve().parent != parent:
                raise ValueError("Refusing test cleanup outside repository.")
            shutil.rmtree(temporary)

    def test_views_contain_all_four_groups_and_both_metrics(self):
        import matplotlib.pyplot as plt
        figure, axes = plot_ridge_pairs(self.bundle["scores"], bin_start_s=-.5)
        self.assertEqual(axes.shape, (2, 2))
        self.assertEqual(len(axes[0, 0].get_xticklabels()), 4)
        self.assertTrue(all("baseline subtracted" in tick.get_text() for tick in axes[0, 0].get_xticklabels()[1::2]))
        plt.close(figure)
        figure, axes = plot_ridge_timecourses(self.bundle["scores"])
        self.assertEqual(axes.shape, (2, 2))
        self.assertEqual(len(axes[0, 0].get_legend().get_texts()), 4)
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
