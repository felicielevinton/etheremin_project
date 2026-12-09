"""Corrected paired tests use matched splits, inflated variance and Holm correction."""

import unittest
import numpy as np
import pandas as pd
from scipy.stats import t

from pseudopopulation_ridge_statistics import corrected_resampled_r2, plot_corrected_resampled_r2


def score_table():
    rows = []
    differences = [.1, .2, .05, .15, .25, .18]
    for condition in (0, 1):
        for mode in ("raw", "baseline_subtracted"):
            for start in (-.2, -.1):
                for repeat, difference in enumerate(differences):
                    for kind, value in [("real", difference-.05), ("shuffled", -.05)]:
                        rows.append(dict(condition=condition, mode=mode, bin_start_s=start,
                            bin_end_s=start+.1, repeat=repeat, fit_kind=kind, partition="test",
                            r2=value, n_train=96, n_test=24))
    return pd.DataFrame(rows)


class CorrectedResampledTests(unittest.TestCase):
    def test_exact_variance_t_statistic_one_sided_p_and_holm_family(self):
        result = corrected_resampled_r2(score_table())
        d = np.array([.1, .2, .05, .15, .25, .18])
        expected_se = d.std(ddof=1)*np.sqrt(1/6+24/96)
        expected_t = d.mean()/expected_se
        expected_p = t.sf(expected_t, df=5)
        summary = result["summary"]
        np.testing.assert_allclose(summary.mean_difference, d.mean())
        np.testing.assert_allclose(summary.se_corrected, expected_se)
        np.testing.assert_allclose(summary.t_statistic, expected_t)
        np.testing.assert_allclose(summary.p_uncorrected, expected_p)
        # All eight identical p-values receive the same eight-test Holm adjustment.
        np.testing.assert_allclose(summary.p_corrected, min(1., 8*expected_p))

    def test_pairing_is_order_independent_and_missing_or_mismatched_pairs_fail(self):
        table = score_table()
        expected = corrected_resampled_r2(table)
        actual = corrected_resampled_r2(table.sample(frac=1, random_state=3))
        pd.testing.assert_frame_equal(actual["summary"], expected["summary"])
        with self.assertRaisesRegex(ValueError, "both real and shuffled"):
            corrected_resampled_r2(table.iloc[1:])
        table.loc[0, "n_test"] = 25
        with self.assertRaisesRegex(ValueError, "different sample counts"):
            corrected_resampled_r2(table)

    def test_zero_effect_and_undefined_constant_effect_are_not_significant(self):
        table = score_table()
        table["r2"] = 0.
        summary = corrected_resampled_r2(table)["summary"]
        self.assertTrue(summary.p_uncorrected.eq(1).all())
        self.assertFalse(summary.significant.any())
        table.loc[table.fit_kind.eq("real"), "r2"] = .5
        summary = corrected_resampled_r2(table)["summary"]
        self.assertTrue(summary.p_uncorrected.isna().all())
        self.assertFalse(summary.significant.any())

    def test_figure_has_four_curves_and_two_significance_lanes(self):
        import matplotlib.pyplot as plt
        figure, axes = plot_corrected_resampled_r2(corrected_resampled_r2(score_table()))
        self.assertEqual(axes.shape, (2, 2))
        self.assertEqual(len(axes[0, 0].get_legend().get_texts()), 4)
        self.assertEqual(len(axes[1, 0].get_yticklabels()), 2)
        figure.canvas.draw()
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
