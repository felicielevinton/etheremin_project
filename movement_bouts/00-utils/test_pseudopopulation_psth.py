"""Shared speed cutoffs, session medians and exact neuron-weighted PSTHs."""

import unittest

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pseudopopulation_psth import (
    summarize_pseudobout_speed, choose_shared_speed_groups, compute_pseudopopulation_psths,
    plot_speed_group_coverage, plot_pseudopopulation_psths,
)


KEYS = ["condition", "target_category", "pseudo_bout_id"]


class PseudopopulationPsthTests(unittest.TestCase):
    def summary(self, n=8):
        index = pd.MultiIndex.from_product([[0, 1], ["Left", "Right"], range(n)], names=KEYS)
        return pd.DataFrame({"speed_median": np.tile(np.arange(n), 4)}, index=index)

    def test_median_uses_each_session_once_and_full_category_key(self):
        source = pd.DataFrame([
            dict(condition=c, target_category=d, pseudo_bout_id=0, idx=idx, early_mean_speed=value)
            for c in [0, 1] for d in ["Left", "Right"]
            for idx, value in [(27, 1.), (11, 2.), (50, 100.)]])
        keys = source[KEYS].drop_duplicates().iloc[::-1]
        summary = summarize_pseudobout_speed(source, expected_keys=keys, session_indices=[27, 11, 50])
        self.assertEqual(len(summary), 4)
        self.assertTrue(summary["speed_median"].eq(2).all())
        self.assertTrue(summary["speed_mean"].eq(103 / 3).all())
        self.assertEqual(summary.index.tolist(), list(keys.itertuples(index=False, name=None)))
        with self.assertRaisesRegex(ValueError, "complete common session"):
            summarize_pseudobout_speed(source.iloc[:-1], session_indices=[27, 11, 50])
        with self.assertRaisesRegex(ValueError, "unique row"):
            summarize_pseudobout_speed(pd.concat([source, source.iloc[:1]]))
        source.loc[0, "early_mean_speed"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite speed"):
            summarize_pseudobout_speed(source)

    def test_auto_count_uses_minimum_of_all_four_category_cells(self):
        grouping = choose_shared_speed_groups(self.summary(), max_groups=3, min_bouts_per_group=3)
        self.assertEqual(grouping["n_groups"], 2)
        np.testing.assert_array_equal(grouping["edges"], [0, 3.5, 7])
        np.testing.assert_array_equal(grouping["counts"], np.full((4, 2), 4))
        self.assertEqual(grouping["candidate_report"].loc[3, "smallest_group_count"], 2)
        self.assertTrue(grouping["minimum_met"])

    def test_exact_common_edges_and_last_upper_edge_are_included(self):
        grouping = choose_shared_speed_groups(self.summary(), speed_edges=[0, 2, 7])
        assigned = grouping["assignments"]
        self.assertTrue(assigned.loc[assigned.speed_median.eq(2), "speed_group"].eq(1).all())
        self.assertTrue(assigned.loc[assigned.speed_median.eq(7), "speed_group"].eq(1).all())
        np.testing.assert_array_equal(grouping["counts"], np.tile([2, 6], (4, 1)))
        self.assertEqual(grouping["counts"].to_numpy().sum(), 32)
        self.assertEqual(grouping["groups"]["upper_inclusive"].tolist(), [False, True])

    def test_no_separate_quantiles_per_condition_or_direction(self):
        summary = self.summary()
        summary.loc[(0, "Left"), "speed_median"] = np.arange(8) + 100
        grouping = choose_shared_speed_groups(summary, n_groups=2)
        self.assertEqual(grouping["counts"].loc[(0, "Left")].tolist(), [0, 8])
        self.assertFalse(grouping["minimum_met"])
        auto = choose_shared_speed_groups(summary, max_groups=2, min_bouts_per_group=2)
        self.assertEqual(auto["n_groups"], 1)

    def test_tied_speeds_are_not_arbitrarily_split_and_small_groups_are_reported(self):
        summary = self.summary(n=2)
        summary["speed_median"] = 3.
        grouping = choose_shared_speed_groups(summary)
        self.assertEqual(grouping["n_groups"], 1)
        self.assertFalse(grouping["minimum_met"])
        self.assertTrue(grouping["assignments"]["speed_group"].eq(0).all())
        with self.assertRaisesRegex(ValueError, "Tied speeds"):
            choose_shared_speed_groups(summary, n_groups=2)
        with self.assertRaisesRegex(ValueError, "cover every"):
            choose_shared_speed_groups(self.summary(), speed_edges=[1, 5])

    def psth_fixture(self):
        grouping = choose_shared_speed_groups(self.summary(n=2), n_groups=1)
        table = grouping["assignments"].index.to_frame(index=False)
        arrays = []
        for _, row in table.iterrows():
            # Neurons 0 and 1 belong to one session; neuron 2 to another.
            # Baselines differ by neuron and pseudobout. Post-onset increment
            # is [1,3,8] for bout 0, [3,5,10] for bout 1.
            j = row["pseudo_bout_id"]
            baseline = np.array([1, 2, 3]) + j
            counts = np.repeat(baseline[:, None], 4, axis=1)
            counts[:, 2:] += (np.array([1, 3, 8]) + j * 2)[:, None]
            arrays.append(counts)
        table["spike_counts"] = arrays
        axis = pd.DataFrame({"idx": [27, 27, 11], "neuron_id": ["a", "b", "c"]})
        parameters = dict(DT=.1, window_s=[-.2, .2], n_time_bins=4, n_neurons=3)
        settings = dict(parameters=parameters, neuron_axis=axis, bin_width_s=.1,
                        baseline_window_s=(-.2, 0), smoothing_sigma_s=0)
        return table, grouping, settings

    def test_baseline_bout_averaging_equal_neuron_weight_and_sem(self):
        table, grouping, settings = self.psth_fixture()
        result = compute_pseudopopulation_psths(table, grouping, **settings)
        expected_units = np.array([[0, 0, 20, 20], [0, 0, 40, 40], [0, 0, 90, 90]])
        np.testing.assert_allclose(result["neuron_psths"][(0, "Left", 0)], expected_units)
        part = result["summary"].xs((0, "Left", 0))
        np.testing.assert_allclose(part.mean_rate, [0, 0, 50, 50])
        np.testing.assert_allclose(part.sem_neurons, expected_units.std(axis=0, ddof=1) / np.sqrt(3))
        self.assertTrue(part.n_pseudobouts.eq(2).all())
        self.assertTrue(part.n_neurons.eq(3).all())
        # Reordering source rows must not change speed membership or neural means.
        reordered = compute_pseudopopulation_psths(table.iloc[::-1], grouping, **settings)
        pd.testing.assert_frame_equal(result["summary"], reordered["summary"])

    def test_raw_rates_and_empty_manual_groups(self):
        table, _, settings = self.psth_fixture()
        grouping = choose_shared_speed_groups(self.summary(n=2), speed_edges=[0, .5, .75, 1])
        result = compute_pseudopopulation_psths(table, grouping, **{**settings, "baseline_window_s": None})
        part = result["summary"].xs((0, "Left", 0))
        np.testing.assert_allclose(part.mean_rate, [20, 20, 60, 60])
        empty = result["summary"].xs((0, "Left", 1))
        self.assertTrue(empty.mean_rate.isna().all())
        self.assertTrue(empty.n_pseudobouts.eq(0).all())

    def test_plot_panels_share_cutoffs_colors_and_y_axes(self):
        table, grouping, settings = self.psth_fixture()
        result = compute_pseudopopulation_psths(table, grouping, **settings)
        fig, axes = plot_pseudopopulation_psths(result, display_window_s=(-.2, .2))
        coverage_fig, coverage_axes = plot_speed_group_coverage(grouping)
        try:
            self.assertEqual(axes.shape, (2, 2))
            self.assertEqual(coverage_axes.shape, (2, 2))
            reference = axes[0, 0].lines[0].get_color()
            for ax in axes.flat:
                np.testing.assert_array_equal(ax.lines[0].get_color(), reference)
                self.assertEqual(ax.get_ylim(), axes[0, 0].get_ylim())
        finally:
            plt.close(fig)
            plt.close(coverage_fig)


if __name__ == "__main__":
    unittest.main()
