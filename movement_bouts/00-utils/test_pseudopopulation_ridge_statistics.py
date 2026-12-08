"""Permutation inference agrees with exploratory fits and uses train-only scaling."""

import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from test_pseudopopulation_ridge import synthetic_population
from pseudopopulation_ridge import fit_ridge_decoding
from pseudopopulation_ridge_statistics import compute_ridge_statistics, r2_pvalues, plot_ridge_statistics


class RidgeStatisticsTests(unittest.TestCase):
    settings = dict(analysis_window_s=(-.5, .5), n_splits=2, n_permutations=3,
                    inner_folds=3, alphas=(.01, 1., 100.), random_state=8, permutation_seed=91)

    @classmethod
    def setUpClass(cls):
        cls.prepared = synthetic_population()
        # Remove the toy fixture's bin-specific noise neuron for exact time-bin equality.
        for data in cls.prepared["data"].values():
            data.iloc[:, -1] = 0.
        cls.result = compute_ridge_statistics(cls.prepared, **cls.settings, progress=None)

    def test_real_scores_match_exploratory_ridge_and_recover_known_signal(self):
        old = fit_ridge_decoding(self.prepared, analysis_window_s=(-.5, .5), n_repeats=2,
                                inner_folds=3, alphas=self.settings["alphas"], random_state=8)
        key = ["condition", "mode", "bin_start_s", "repeat"]
        old = old["scores"].query('fit_kind == "real" and partition == "test"').set_index(key)
        new = self.result["observed_scores"].set_index(key).reindex(old.index)
        np.testing.assert_allclose(new.r2, old.r2, atol=1e-12)
        self.assertGreater(self.result["summary"].observed_r2.mean(), .98)
        self.assertLess(self.result["summary"].null_mean.mean(), .4)

    def test_permutation_is_shared_across_bins_and_modes(self):
        # Toy activity is identical across bins, and corrected differs by a constant.
        # Independent permutations across either would destroy these equalities.
        for condition in (0, 1):
            null = self.result["null_curves"].xs(condition, level="condition", axis=1)
            np.testing.assert_allclose(null.to_numpy(), np.repeat(null.iloc[:, :1].to_numpy(), 4, axis=1), atol=1e-10)

    def test_p_value_arithmetic_and_family_correction(self):
        table = r2_pvalues([.4, .5], [[.4, .1], [.2, .7], [.8, .2]])
        np.testing.assert_allclose(table.p_uncorrected, [.75, .5])
        np.testing.assert_allclose(table.p_corrected, [1., .75])
        self.assertTrue(table.p_corrected.ge(table.p_uncorrected).all())
        self.assertFalse(table.significant.any())

    def test_train_only_scaling_and_deterministic_results(self):
        sizes = []
        original = StandardScaler.fit
        def capture(scaler, x, y=None, **kwargs):
            sizes.append(len(x))
            return original(scaler, x, y, **kwargs)
        settings = {**self.settings, "n_splits": 1, "n_permutations": 1}
        with patch.object(StandardScaler, "fit", capture):
            first = compute_ridge_statistics(self.prepared, **settings, progress=None)
        self.assertEqual(set(sizes), {21, 22, 32})
        second = compute_ridge_statistics(self.prepared, **settings, progress=None)
        pd.testing.assert_frame_equal(first["summary"], second["summary"])
        with self.assertRaises(ValueError):
            compute_ridge_statistics(self.prepared, **{**settings, "n_permutations": 0}, progress=None)

    def test_plot_has_four_curves_and_separate_significance_lanes(self):
        import matplotlib.pyplot as plt
        figure, axes = plot_ridge_statistics(self.result)
        self.assertEqual(axes.shape, (2, 2))
        self.assertEqual(len(axes[0, 0].get_legend().get_texts()), 4)
        self.assertEqual(len(axes[1, 0].get_yticklabels()), 2)
        self.assertEqual(axes[0, 0].get_legend().handlelength, 4.5)
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
