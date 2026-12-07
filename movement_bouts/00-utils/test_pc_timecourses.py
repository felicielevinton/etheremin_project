"""PC means/SEMs count distinct pseudobouts, including repeated local IDs."""

import unittest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pseudopopulation_latent_views import summarize_pc_timecourses, plot_pc_timecourses


class PcTimecourseTests(unittest.TestCase):
    def bundle(self):
        rows = []
        for c, values in [(0, {"Left": [1, 3], "Right": [2, 6]}),
                          (1, {"Left": [5, 7], "Right": [8, 12]})]:
            for category, trials in values.items():
                for j, value in enumerate(trials):
                    for start in [-.1, 0.]:
                        rows.append(dict(condition=c, target_category=category, pseudo_bout_id=j,
                            bin_start_s=start, bin_end_s=start+.1, bin_center_s=start+.05,
                            is_fit_observation=start < 0, PC1=value + (10 if start == 0 else 0)))
        results = pd.DataFrame(rows).set_index(["condition", "target_category", "pseudo_bout_id", "bin_start_s"])
        return dict(fits={"raw": {"PCA": {"results": results, "coordinate_columns": ["PC1"]}}},
                    settings={"fit_window_s": [-.1, 0.]})

    def test_exact_direction_means_trial_sem_and_combined_full_keys(self):
        summary = summarize_pc_timecourses(self.bundle())
        left = summary.loc[("raw", "Tracking", "Left", -.1)]
        self.assertEqual(left.mean_score, 2)
        self.assertEqual(left.sem_score, 1)
        self.assertEqual(left.n_pseudobouts, 2)
        combined = summary.loc[("raw", "Together", "Left", -.1)]
        self.assertEqual(combined.mean_score, 4)
        self.assertEqual(combined.n_pseudobouts, 4)
        self.assertAlmostEqual(combined.sem_score, np.std([1, 3, 5, 7], ddof=1)/2)
        self.assertEqual(summary.loc[("raw", "Together", "Right", 0.)].mean_score, 17)
        self.assertEqual(summary.loc[("raw", "Together", "Left", 0.)].n_fit_observations, 0)

    def test_time_selection_and_invalid_or_duplicate_observations(self):
        summary = summarize_pc_timecourses(self.bundle(), time_window_s=(0., .1))
        self.assertEqual(summary.index.get_level_values("bin_start_s").unique().tolist(), [0.])
        with self.assertRaisesRegex(ValueError, "inside"):
            summarize_pc_timecourses(self.bundle(), time_window_s=(-.2, .1))
        bundle = self.bundle()
        results = bundle["fits"]["raw"]["PCA"]["results"]
        bundle["fits"]["raw"]["PCA"]["results"] = pd.concat([results, results.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize_pc_timecourses(bundle)

    def test_plot_overlays_both_directions_and_uses_bin_centers(self):
        summary = summarize_pc_timecourses(self.bundle())
        fig, axes = plot_pc_timecourses(summary)
        try:
            self.assertEqual(axes.shape, (1, 3))
            np.testing.assert_allclose(axes[0, 0].lines[0].get_xdata(), [-.05, .05])
            np.testing.assert_allclose(axes[0, 0].lines[0].get_ydata(), [2, 12])
            self.assertEqual(axes[0, 0].lines[0].get_color(), "blue")
            self.assertEqual(axes[0, 0].lines[1].get_color(), "red")
            self.assertEqual(axes[0, 0].get_ylim(), axes[0, 2].get_ylim())
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
