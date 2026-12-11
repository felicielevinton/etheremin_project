"""Fixed experience populations, shared decoding tasks and retained MAE."""

import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from test_neuron_type_ridge import typed_population
from pseudopopulation_ridge_statistics import compute_ridge_statistics, r2_pvalues, _score
from pseudopopulation_experience_ridge import (
    select_experience_neurons, compute_experience_ridge_statistics,
    plot_experience_ridge_statistics,
)


def experience_population():
    prepared, _ = typed_population()
    prepared["neuron_axis"]["session"] = [0, 1, 3, 4, 5, 6, 9, 11, 12]
    prepared["neuron_axis"]["idx"] = range(9)
    return prepared


class ExperienceRidgeTests(unittest.TestCase):
    settings = dict(n_splits=2, n_permutations=3, neuron_seed=42,
                    analysis_window_s=(-.5, .5), inner_folds=3,
                    alphas=(.01, 1., 100.), random_state=8, permutation_seed=91)

    @classmethod
    def setUpClass(cls):
        cls.prepared = experience_population()
        cls.result = compute_experience_ridge_statistics(cls.prepared, **cls.settings, progress=None)

    def test_one_fixed_equal_selection_and_session_boundaries(self):
        inventory, selected = select_experience_neurons(self.prepared["neuron_axis"])
        self.assertEqual(selected.groupby("experience").size().to_dict(), {"Experienced": 3, "Naive": 3})
        self.assertTrue(selected.loc[selected.experience.eq("Naive"), "session"].between(0, 5).all())
        experienced = selected.loc[selected.experience.eq("Experienced")]
        self.assertEqual(experienced.session.tolist(), [6, 9, 11])
        self.assertTrue(inventory.loc[inventory.session.eq(12), "selected"].eq(False).all())
        self.assertEqual((inventory.experience.eq("Naive") & ~inventory.selected).sum(), 2)
        self.assertTrue(selected.neuron_id.is_unique)
        self.assertNotIn("repeat", selected.columns)
        _, again = select_experience_neurons(self.prepared["neuron_axis"])
        pd.testing.assert_frame_equal(selected, again)
        self.assertTrue(selected.neuron_column.is_monotonic_increasing)
        for invalid in [np.nan, -1, .5]:
            bad = self.prepared["neuron_axis"].copy()
            bad["session"] = bad.session.astype(float)
            bad.iloc[0, bad.columns.get_loc("session")] = invalid
            with self.assertRaisesRegex(ValueError, "session indices"):
                select_experience_neurons(bad)

    def test_fixed_neurons_and_shared_target_assignments_in_all_fits(self):
        calls = []
        def capture(groups, settings, permutation_id, neuron_positions=None):
            self.assertIsNone(neuron_positions)
            calls.append((permutation_id, [group["responses"][("raw", -.5)].copy() for group in groups]))
            return _score(groups, settings, permutation_id, neuron_positions)
        with patch("pseudopopulation_ridge_statistics._score", capture):
            compute_experience_ridge_statistics(self.prepared,
                **{**self.settings, "n_permutations": 1}, progress=None)
        self.assertEqual([entry[0] for entry in calls], [-1, 0, -1, 0])
        for first, null in [(calls[0], calls[1]), (calls[2], calls[3])]:
            for real_activity, null_activity in zip(first[1], null[1]):
                self.assertEqual(real_activity.shape, (40, 3))
                np.testing.assert_array_equal(real_activity, null_activity)
        # Toy features are proportional; equal scaled decoding across groups
        # requires the same target permutations and CV assignments.
        for condition in (0, 1):
            values = self.result["null_curves"].xs(condition, level="condition", axis=1).to_numpy()
            np.testing.assert_allclose(values, np.repeat(values[:, :1], values.shape[1], axis=1), atol=1e-10)
        self.assertEqual(self.result["settings"]["n_neurons"], 3)
        self.assertEqual(self.result["settings"]["points_per_group"], {"Naive": 8, "Experienced": 8})

    def test_mae_uses_actual_held_out_targets_for_real_and_permuted_fits(self):
        errors = []
        def capture(truth, predicted):
            errors.append(float(np.abs(truth-predicted).mean()))
            return r2_score(truth, predicted)
        settings = {key: value for key, value in self.settings.items() if key != "neuron_seed"}
        with patch("pseudopopulation_ridge_statistics.r2_score", capture):
            result = compute_ridge_statistics(self.prepared, **settings, record_mae=True, progress=None)
        observed = result["observed_scores"]
        n_scores = len(observed)
        np.testing.assert_allclose(observed.mae, errors[:n_scores], atol=1e-12)
        for permutation in range(3):
            split_scores = observed.copy()
            split_scores["mae"] = errors[(permutation+1)*n_scores:(permutation+2)*n_scores]
            expected = split_scores.groupby(["condition", "mode", "bin_start_s"], sort=False).mae.mean()
            np.testing.assert_allclose(result["null_mae_curves"].iloc[permutation], expected, atol=1e-12)
        expected = observed.groupby(["condition", "mode", "bin_start_s"], sort=False).mae.mean()
        pd.testing.assert_series_equal(result["summary"].observed_mae, expected.rename("observed_mae"))
        reference = compute_ridge_statistics(self.prepared, **settings, progress=None)
        pd.testing.assert_frame_equal(reference["null_curves"], result["null_curves"])
        pd.testing.assert_frame_equal(reference["observed_scores"], observed.drop(columns="mae"))
        self.assertNotIn("null_mae_curves", reference)

    def test_mae_aggregation_survives_experience_wrapper(self):
        result = self.result
        self.assertEqual(result["null_mae_curves"].shape, (3, 16))
        self.assertTrue(result["null_mae_curves"].columns.equals(result["null_curves"].columns))
        for name in ("Naive", "Experienced"):
            scores = result["observed_scores"].loc[result["observed_scores"].experience.eq(name)]
            expected = scores.groupby(["condition", "mode", "bin_start_s"], sort=False).mae.mean()
            np.testing.assert_allclose(result["summary"].xs(name).observed_mae, expected)
        self.assertTrue(result["summary"].observed_mae.lt(.1).all())
        self.assertTrue(result["summary"].null_mae_mean.gt(.5).all())
        self.assertNotIn("p_mae", result["summary"])

    def test_separate_r2_correction_per_experience_group(self):
        index = pd.MultiIndex.from_product([[0, 1], ["raw", "baseline_subtracted"], [-.5, 0.]],
                                           names=["condition", "mode", "bin_start_s"])
        calls = []
        def fake_compute(prepared, **kwargs):
            calls.append(kwargs)
            self.assertEqual(len(prepared["neuron_axis"]), 3)
            null = np.full((3, 8), 2. if len(calls) == 1 else -.2)
            summary = r2_pvalues(np.full(8, .5), null)
            summary.index = index
            summary["bin_end_s"] = index.get_level_values("bin_start_s")+.5
            summary["observed_mae"] = .2
            scores = pd.DataFrame([dict(condition=c, mode=m, bin_start_s=b, repeat=r, r2=.5, mae=.2, alpha=1.)
                                   for c, m, b in index for r in range(2)])
            return dict(summary=summary, observed_scores=scores,
                null_curves=pd.DataFrame(null, columns=index), null_mae_curves=pd.DataFrame(np.ones((3, 8)), columns=index),
                settings={}, preparation_settings=prepared["settings"])
        with patch("pseudopopulation_experience_ridge.compute_ridge_statistics", fake_compute):
            result = compute_experience_ridge_statistics(self.prepared, **self.settings, progress=None)
        self.assertTrue(result["summary"].xs("Naive").p_corrected.eq(1.).all())
        self.assertTrue(result["summary"].xs("Experienced").p_corrected.eq(.25).all())
        self.assertTrue(all(call["record_mae"] for call in calls))
        self.assertEqual([call["random_state"] for call in calls], [8, 8])
        self.assertEqual([call["permutation_seed"] for call in calls], [91, 91])

    def test_two_experience_curves_only_and_r2_only_significance(self):
        import matplotlib.pyplot as plt
        for metric, shape in [("r2", (4, 2)), ("mae", (2, 2))]:
            figure, axes = plot_experience_ridge_statistics(self.result, metric=metric)
            self.assertEqual(axes.shape, shape)
            labels = [text.get_text() for text in axes[0, 0].get_legend().get_texts()]
            self.assertEqual(labels, ["Naive", "Experienced", "Real", "Null"])
            plt.close(figure)

    def test_notebook_defaults_and_final_save_reload(self):
        import matplotlib.pyplot as plt
        repo = Path(__file__).resolve().parents[2]
        path = repo/"movement_bouts/05-early-speed-pseudopopulation/early_mean_speed_experience_ridge.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"experience_notebook_cell{i}", "exec")
        text = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
        self.assertIn("N_SPLITS = 50", text)
        self.assertIn("N_PERMUTATIONS = 200", text)
        self.assertNotIn("CLASSIFICATION_PATH", text)
        self.assertNotIn("GENERAL_STATISTICS_PATH", text)
        root = repo/f".test_experience_ridge_{uuid4().hex}"
        self.assertEqual(root.resolve().parent, repo)
        root.mkdir()
        figures = {metric: plot_experience_ridge_statistics(self.result, metric=metric)[0] for metric in ("r2", "mae")}
        try:
            scope = dict(POPULATION_DIR=root, RIDGE_RUN_DIR=root/"source_ridge",
                saved={"manifest": {"output_sha256": {"neuron_axis.pkl": "test_axis"}}},
                statistics=copy.deepcopy(self.result), repo_dir=repo,
                r2_figure=figures["r2"], mae_figure=figures["mae"],
                datetime=datetime, hashlib=hashlib, json=json, pd=pd)
            save_cell = next("".join(cell["source"]) for cell in notebook["cells"]
                             if cell["cell_type"] == "code" and "output_dir.mkdir(parents=True)" in "".join(cell["source"]))
            exec(compile(save_cell, "experience_save", "exec"), scope)
            loaded = pd.read_pickle(scope["output_dir"]/"statistics.pkl")
            for key in ("summary", "neuron_selections", "neuron_inventory", "null_mae_curves"):
                pd.testing.assert_frame_equal(loaded[key], self.result[key])
            parameters = json.loads((scope["output_dir"]/"parameters.json").read_text(encoding="utf-8"))
            self.assertIn("within_each_experience", parameters["settings"]["correction"])
            self.assertTrue((scope["output_dir"]/"mae_by_experience.png").is_file())
        finally:
            for figure in figures.values():
                plt.close(figure)
            self.assertEqual(root.resolve().parent, repo)
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
