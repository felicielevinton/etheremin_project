"""Check population eligibility, zero categories and cached notebook controls."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from bout_matching import (
    make_threshold_browser, plot_category_histograms, prepare_bout_coverage,
    select_bout_population, threshold_tradeoff,
)


class BoutMatchingTests(unittest.TestCase):
    def setUp(self):
        self.sessions = pd.DataFrame({"animal": ["A", "A", "B"], "headstage": [0, 1, 0]}, index=[11, 27, 43])
        self.ids = pd.DataFrame({"neuron_ids": [["a", "b"], ["c", "d", "e"], ["f"]]}, index=self.sessions.index)
        rows = []
        for idx, counts in [(11, [(5, 4), (2, 4)]), (27, [(3, 3), (4, 4)]), (43, [(1, 0), (3, 3)])]:
            for condition, (left, right) in enumerate(counts):
                for direction, n in [(-1, left), (1, right)]:
                    rows.extend(dict(idx=idx, condition=condition, initial_direction=direction,
                                     early_mean_speed=1., initial_position=8.) for _ in range(n))
        self.bouts = pd.DataFrame(rows, index=np.arange(100, 100 + len(rows)) * 3)

    def prepare(self, **kwargs):
        settings = dict(target_column="initial_direction", target_categories={-1: "Left", 1: "Right"},
                        match_columns=["early_mean_speed", "initial_position"],
                        require_same_sessions_tracking_playback=False)
        settings.update(kwargs)
        return prepare_bout_coverage(self.bouts, self.sessions, self.ids, **settings)

    def test_split_threshold_is_inclusive_and_neurons_counted_per_dataset(self):
        result = select_bout_population(self.prepare(), 3)
        self.assertEqual(list(result["neuron_ids"]["Tracking"]), [11, 27])
        self.assertEqual(list(result["neuron_ids"]["Playback"]), [27, 43])
        self.assertEqual(result["summary"].loc["Playback", "n_neurons_kept"], 4)
        group = result["animal_headstage"].loc[("Tracking", "B", 0)]
        self.assertEqual(group["kept / initial"], "0 / 1")
        self.assertEqual(group["retained_pct"], 0)
        self.assertTrue(result["selected_bouts"].index.isin(self.bouts.index).all())
        self.assertEqual(result["selected_bouts"].index.nunique(), len(result["selected_bouts"]))

    def test_shared_population_uses_all_categories_and_both_conditions(self):
        result = select_bout_population(self.prepare(require_same_sessions_tracking_playback=True), 3)
        self.assertEqual(result["neuron_ids"]["Tracking"], result["neuron_ids"]["Playback"])
        self.assertEqual(list(result["neuron_ids"]["Tracking"]), [27])
        self.assertEqual(result["sessions"].loc[("Tracking", 11), "own_minimum_count"], 4)
        self.assertEqual(result["sessions"].loc[("Tracking", 11), "available_per_category"], 2)

    def test_combined_adds_bouts_without_duplicating_neurons(self):
        coverage = self.prepare(tracking_playback_mode="combined")
        self.assertEqual(coverage["counts"].loc[("Combined", 11)].tolist(), [7, 8])
        result = select_bout_population(coverage, 3)
        self.assertEqual(result["summary"].loc["Combined", "n_neurons_kept"], 6)
        self.assertEqual(result["summary"].loc["Combined", "n_sessions_kept"], 3)
        self.assertEqual(result["condition_counts"]["n_eligible_bouts"].sum(), len(self.bouts))

    def test_zero_categories_missing_metadata_and_source_identity(self):
        original = self.bouts.copy(deep=True)
        coverage = self.prepare()
        self.assertEqual(coverage["counts"].loc[("Tracking", 43), "Right"], 0)
        bad = self.bouts.iloc[[0, 1, 2]].copy()
        bad.loc[bad.index[0], "initial_direction"] = 0
        bad.loc[bad.index[1], "early_mean_speed"] = np.nan
        bad.loc[bad.index[2], "condition"] = -1
        coverage = prepare_bout_coverage(bad, self.sessions, self.ids, target_column="initial_direction",
                                        target_categories={-1: "Left", 1: "Right"}, match_columns=["early_mean_speed"])
        self.assertTrue(coverage["eligible_bouts"].empty)
        self.assertEqual(coverage["counts"].shape, (6, 2))
        self.assertEqual(coverage["bout_audit"]["eligibility_reason"].nunique(), 3)
        self.assertTrue(select_bout_population(coverage, 1)["summary"]["n_neurons_kept"].eq(0).all())
        pd.testing.assert_frame_equal(self.bouts, original)

    def test_binned_target_boundaries_and_session_selection(self):
        self.bouts = self.bouts.iloc[:6].copy()
        self.bouts["early_mean_speed"] = [0, .999, 1, 2, np.inf, np.nan]
        coverage = self.prepare(target_column="early_mean_speed", target_categories=None,
                                target_edges=[0, 1, 2, np.inf], match_columns=["initial_position"],
                                session_indices=[27, 11])
        self.assertEqual(coverage["eligible_bouts"]["target_category"].tolist(),
                         ["[0, 1)", "[0, 1)", "[1, 2)", "[2, inf)"])
        self.assertEqual(coverage["sessions"].index.tolist(), [11, 27])
        self.assertEqual(len(coverage["counts"]), 4)

    def test_invalid_configurations_and_memberships_fail(self):
        for settings in [dict(target_edges=[0, 1, 2]), dict(target_categories={-1: "same", 1: "same"}),
                         dict(tracking_playback_mode="other"), dict(session_indices=[99]),
                         dict(match_columns=["missing"])]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.prepare(**settings)
        for threshold in [0, -1, 1.5, True]:
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                select_bout_population(self.prepare(), threshold)
        self.ids.loc[11, "neuron_ids"] = ["duplicate", "duplicate"]
        with self.assertRaises(ValueError):
            self.prepare()

    def test_tradeoff_matches_selection_at_every_threshold(self):
        for kwargs in [{}, dict(require_same_sessions_tracking_playback=True), dict(tracking_playback_mode="combined")]:
            coverage = self.prepare(**kwargs)
            curves = threshold_tradeoff(coverage)
            for (dataset, threshold), row in curves.iterrows():
                summary = select_bout_population(coverage, int(threshold))["summary"].loc[dataset]
                for metric in ["n_neurons_kept", "n_sessions_kept", "n_sessions_removed"]:
                    self.assertEqual(row[metric], summary[metric])
            for _, group in curves.groupby(level="dataset"):
                self.assertTrue(group["n_neurons_kept"].diff().dropna().le(0).all())
                self.assertEqual(group.iloc[-1]["n_sessions_kept"], 0)

    def test_histograms_and_slider_use_cached_counts(self):
        import matplotlib.pyplot as plt
        coverage = self.prepare()
        fig, axes = plot_category_histograms(coverage)
        for ax in axes.flat:
            if ax.get_visible():
                self.assertEqual(sum(patch.get_height() for patch in ax.patches), 3)
                self.assertEqual(len(ax.lines), 0)
        plt.close(fig)
        with contextlib.redirect_stdout(io.StringIO()), patch("pandas.read_pickle") as read:
            browser, state = make_threshold_browser(coverage, 3)
            slider, dropdown, output = browser.children
            self.assertFalse(slider.continuous_update)
            slider.value = 4
            self.assertEqual(state["threshold"], 4)
            before = state["summary"].copy()
            dropdown.value = "n_sessions_removed"
            pd.testing.assert_frame_equal(state["summary"], before)
            read.assert_not_called()
            for widget in [slider, dropdown, output, browser]:
                widget.close()
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
