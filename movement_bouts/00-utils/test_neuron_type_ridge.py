"""Neuron identity, paired resampling and separate permutation families."""

import copy
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

from test_pseudopopulation_ridge import synthetic_population
from pseudopopulation_ridge import fit_ridge_decoding
from pseudopopulation_ridge_statistics import compute_ridge_statistics, r2_pvalues
from pseudopopulation_neuron_type_ridge import (
    TYPE_CODES, sample_neuron_types, compute_neuron_type_ridge_statistics,
    plot_neuron_type_ridge_statistics,
)


def typed_population():
    prepared = synthetic_population()
    axis = pd.DataFrame({"neuron_id": [f"unit{i}" for i in range(9)],
                         "idx": np.repeat([10, 20, 30], 3)},
                        index=pd.Index(np.arange(9)*10+7, name="neuron_column"))
    signal = prepared["data"]["raw"].iloc[:, 0].to_numpy()
    activity = signal[:, None]*np.arange(1, 10)[None, :]
    prepared["neuron_axis"] = axis
    prepared["data"] = {"raw": pd.DataFrame(activity, index=prepared["labels"].index, columns=axis.index),
                        "baseline_subtracted": pd.DataFrame(activity-3, index=prepared["labels"].index, columns=axis.index)}
    labels = pd.DataFrame({"neuron_idx": axis.neuron_id.iloc[:8].to_numpy(),
                           "cluster_encoding": np.repeat(range(4), 2)})
    return prepared, labels


class NeuronTypeRidgeTests(unittest.TestCase):
    settings = dict(n_neurons=1, n_splits=2, n_permutations=3, neuron_seed=42,
                    analysis_window_s=(-.5, .5), inner_folds=3,
                    alphas=(.01, 1., 100.), random_state=8, permutation_seed=91)

    @classmethod
    def setUpClass(cls):
        cls.prepared, cls.labels = typed_population()
        cls.result = compute_neuron_type_ridge_statistics(cls.prepared, cls.labels,
                                                        **cls.settings, progress=None)

    def test_exact_identity_mapping_and_reproducible_unreplaced_draws(self):
        # More candidate neurons make it possible to vary selections in every type.
        axis = pd.DataFrame({"neuron_id": [f"u{i}" for i in range(21)]},
                            index=pd.RangeIndex(21, name="neuron_column"))
        labels = pd.DataFrame({"neuron_idx": axis.neuron_id.iloc[:20],
                               "cluster_encoding": np.repeat(range(4), 5)})
        inventory, draws = sample_neuron_types(axis, labels, n_neurons=2, n_splits=5)
        self.assertEqual(inventory.loc[20, "neuron_type"], "Unclassified")
        for name, code in TYPE_CODES.items():
            part = draws.loc[draws.neuron_type.eq(name)]
            self.assertTrue(part.groupby("repeat").neuron_id.nunique().eq(2).all())
            self.assertGreater(len(part.groupby("repeat").neuron_id.agg(tuple).unique()), 1)
            self.assertTrue(part.neuron_id.isin(labels.loc[labels.cluster_encoding.eq(code), "neuron_idx"]).all())
        _, repeated = sample_neuron_types(axis, labels.sample(frac=1, random_state=3), n_neurons=2, n_splits=5)
        pd.testing.assert_frame_equal(draws, repeated)
        self.assertTrue(draws.neuron_column.ne(20).all())

    def test_invalid_classifications_or_insufficient_groups_fail(self):
        axis = self.prepared["neuron_axis"]
        with self.assertRaisesRegex(ValueError, "insufficient"):
            sample_neuron_types(axis, self.labels, n_neurons=3)
        with self.assertRaisesRegex(ValueError, "unique"):
            sample_neuron_types(axis, pd.concat([self.labels, self.labels]))
        bad = self.labels.copy()
        bad.loc[0, "cluster_encoding"] = 9
        with self.assertRaisesRegex(ValueError, "cluster_encoding"):
            sample_neuron_types(axis, bad)

    def test_subset_scores_equal_explicit_feature_filtering(self):
        selections = np.array([[7, 17], [47, 57]])
        settings = {key: value for key, value in self.settings.items()
                    if key not in ("n_neurons", "neuron_seed")}
        result = compute_ridge_statistics(self.prepared, **settings,
            neuron_columns_by_repeat=selections, progress=None)
        for repeat, columns in enumerate(selections):
            subset = {**self.prepared,
                "neuron_axis": self.prepared["neuron_axis"].loc[columns],
                "data": {mode: data.loc[:, columns] for mode, data in self.prepared["data"].items()}}
            reference = fit_ridge_decoding(subset, analysis_window_s=(-.5, .5), n_repeats=2,
                inner_folds=3, alphas=self.settings["alphas"], random_state=8)
            expected = reference["scores"].query('fit_kind == "real" and partition == "test" and repeat == @repeat')
            actual = result["observed_scores"].query('repeat == @repeat')
            np.testing.assert_allclose(actual.r2, expected.r2, atol=1e-10)
            np.testing.assert_array_equal(actual.alpha, expected.alpha)
        with self.assertRaisesRegex(ValueError, "distinct"):
            compute_ridge_statistics(self.prepared, **settings,
                neuron_columns_by_repeat=[[7, 7], [47, 57]], progress=None)

    def test_permutations_and_splits_are_shared_across_types_modes_and_bins(self):
        # Every toy feature differs only by scale/offset; train-only scaling makes
        # the scores equal only if target assignments and CV splits are shared.
        null = self.result["null_curves"]
        for condition in (0, 1):
            values = null.xs(condition, level="condition", axis=1).to_numpy()
            np.testing.assert_allclose(values, np.repeat(values[:, :1], values.shape[1], axis=1), atol=1e-10)
        self.assertGreater(self.result["summary"].observed_r2.mean(), .98)
        self.assertEqual(null.shape, (3, 32))
        self.assertEqual(len(self.result["neuron_selections"]), 4*2*1)
        self.assertEqual(self.result["settings"]["points_per_type"], {name: 8 for name in TYPE_CODES})

    def test_correction_is_separate_for_each_type(self):
        index = pd.MultiIndex.from_product([[0, 1], ["raw", "baseline_subtracted"], [-.5, 0.]],
                                           names=["condition", "mode", "bin_start_s"])
        calls = []
        def fake_compute(prepared, **kwargs):
            calls.append(kwargs)
            null = np.full((3, 8), 2. if len(calls) == 1 else -.2)
            summary = r2_pvalues(np.full(8, .5), null)
            summary.index = index
            summary["bin_end_s"] = index.get_level_values("bin_start_s")+.5
            scores = pd.DataFrame([dict(condition=c, mode=m, bin_start_s=b, repeat=r, r2=.5, alpha=1.)
                                   for c, m, b in index for r in range(2)])
            return dict(summary=summary, observed_scores=scores,
                        null_curves=pd.DataFrame(null, columns=index), settings={},
                        preparation_settings=prepared["settings"])
        with patch("pseudopopulation_neuron_type_ridge.compute_ridge_statistics", fake_compute):
            result = compute_neuron_type_ridge_statistics(self.prepared, self.labels,
                                                         **self.settings, progress=None)
        self.assertTrue(result["summary"].xs("Motor").p_corrected.eq(1.).all())
        for name in ("Sensory", "Sensorimotor", "None"):
            self.assertTrue(result["summary"].xs(name).p_corrected.eq(.25).all())
        for call in calls:
            self.assertEqual(call["random_state"], 8)
            self.assertEqual(call["permutation_seed"], 91)
            self.assertEqual(call["neuron_columns_by_repeat"].shape, (2, 1))

    def test_neuron_schedule_is_identical_for_real_and_every_permutation(self):
        from pseudopopulation_ridge_statistics import _score
        schedules = []
        def capture(groups, settings, permutation_id, neuron_positions=None):
            schedules.append((permutation_id, neuron_positions.copy()))
            return _score(groups, settings, permutation_id, neuron_positions)
        with patch("pseudopopulation_ridge_statistics._score", capture):
            compute_neuron_type_ridge_statistics(self.prepared, self.labels,
                **{**self.settings, "n_permutations": 1}, progress=None)
        for i in range(0, len(schedules), 2):
            self.assertEqual([schedules[i][0], schedules[i+1][0]], [-1, 0])
            np.testing.assert_array_equal(schedules[i][1], schedules[i+1][1])

    def test_plot_and_notebook_defaults(self):
        import matplotlib.pyplot as plt
        fig, axes = plot_neuron_type_ridge_statistics(self.result)
        self.assertEqual(axes.shape, (4, 2))
        self.assertEqual(len(axes[0, 0].get_legend().get_texts()), 6)
        self.assertEqual(len(axes[1, 0].get_yticklabels()), 4)
        plt.close(fig)
        path = Path(__file__).resolve().parents[1]/"05-early-speed-pseudopopulation/early_mean_speed_neuron_type_ridge.ipynb"
        nb = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"{path.name}:cell{i}", "exec")
        text = "\n".join("".join(cell["source"]) for cell in nb["cells"])
        for setting in ("N_NEURONS = 50", "N_SPLITS = 50", "N_PERMUTATIONS = 200"):
            self.assertIn(setting, text)

    def test_notebook_saves_and_reloads_results_and_neuron_identities(self):
        import matplotlib.pyplot as plt
        repo = Path(__file__).resolve().parents[2]
        root = repo/f".test_neuron_type_ridge_{uuid4().hex}"
        self.assertEqual(root.resolve().parent, repo)
        root.mkdir()
        figure, _ = plot_neuron_type_ridge_statistics(self.result)
        try:
            path = repo/"movement_bouts/05-early-speed-pseudopopulation/early_mean_speed_neuron_type_ridge.ipynb"
            nb = json.loads(path.read_text(encoding="utf-8"))
            from datetime import datetime
            import hashlib
            scope = dict(POPULATION_DIR=root, RIDGE_RUN_DIR=root/"source_ridge",
                CLASSIFICATION_PATH=root/"classification.pkl", classification_sha256="test_classification",
                saved={"manifest": {"output_sha256": {"neuron_axis.pkl": "test_axis"}}},
                statistics=copy.deepcopy(self.result), repo_dir=repo, figure=figure,
                datetime=datetime, hashlib=hashlib, json=json, pd=pd)
            exec(compile("".join(nb["cells"][13]["source"]), "notebook_save", "exec"), scope)
            loaded = pd.read_pickle(scope["output_dir"]/"statistics.pkl")
            pd.testing.assert_frame_equal(loaded["summary"], self.result["summary"])
            pd.testing.assert_frame_equal(loaded["neuron_selections"], self.result["neuron_selections"])
            parameters = json.loads((scope["output_dir"]/"parameters.json").read_text(encoding="utf-8"))
            self.assertIn("within_each_neuron_type", parameters["settings"]["correction"])
            csv = pd.read_csv(scope["output_dir"]/"neuron_selections.csv")
            self.assertEqual(csv.neuron_id.tolist(), self.result["neuron_selections"].neuron_id.tolist())
            self.assertTrue((scope["output_dir"]/"r2_by_neuron_type.png").is_file())
        finally:
            plt.close(figure)
            self.assertEqual(root.resolve().parent, repo)
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
