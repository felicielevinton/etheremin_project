"""Fixed 100 ms windows, strict fitting scope and shared projections."""

from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pseudopopulation_latent import (
    OBSERVATION_KEY, prepare_population_windows, fit_shared_latent_spaces,
    run_shared_latent_spaces, plot_latent_projection, make_interactive_latent_projection,
)


class PopulationLatentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        rows = []
        for condition in [0, 1]:
            for category in ["Left", "Right"]:
                for j in [0, 1]:
                    rows.append(dict(condition=condition, condition_name=["Tracking", "Playback"][condition],
                        target_category=category, pseudo_bout_id=j,
                        spike_counts=rng.integers(0, 8, (3, 48)) + condition*20 + j))
        self.population = pd.DataFrame(rows)
        self.parameters = dict(DT=.05, window_s=[-1.2, 1.2], n_time_bins=48, n_neurons=3)
        self.axis = pd.DataFrame({"idx": [27, 27, 11], "neuron_id": ["b", "a", "z"]},
                                 index=pd.RangeIndex(3, name="neuron_column"))

    def prepare(self):
        return prepare_population_windows(self.population, parameters=self.parameters, neuron_axis=self.axis,
                                           bin_width_s=.1, baseline_window_s=(-1., -.7))

    def test_exact_native_count_binning_baseline_and_full_observation_keys(self):
        prepared = self.prepare()
        raw, corrected = prepared["data"]["raw"], prepared["data"]["baseline_subtracted"]
        self.assertEqual(raw.shape, (8*24, 3))
        self.assertEqual(raw.index.names, OBSERVATION_KEY)
        self.assertTrue(raw.index.is_unique)
        self.assertTrue(raw.index.equals(prepared["labels"].index))
        self.assertEqual(raw.index[0], (0, "Left", 0, -1.2))
        self.assertEqual(raw.index[23], (0, "Left", 0, 1.1))
        counts = self.population.iloc[0].spike_counts
        np.testing.assert_array_equal(raw.iloc[0], counts[:, :2].sum(axis=1) / .1)
        baseline = counts[:, 4:10].sum(axis=1) / .3
        np.testing.assert_allclose(corrected.iloc[:24], raw.iloc[:24] - baseline, atol=1e-12)
        np.testing.assert_allclose(prepared["labels"].bin_end_s.iloc[:24], np.arange(-1.1, 1.21, .1), atol=1e-12)

    def test_fit_scope_is_separate_from_width_and_supports_post_onset_bins(self):
        prepared = self.prepare()
        short = fit_shared_latent_spaces(prepared, methods=("PCA",), fit_window_s=(-.5, 0))
        broad = fit_shared_latent_spaces(prepared, methods=("PCA",), fit_window_s=(-1., .2))
        self.assertEqual(short["n_fit_observations"], 8*5)
        self.assertEqual(broad["n_fit_observations"], 8*12)
        self.assertEqual(short["n_fit_pseudobouts"], 8)
        self.assertEqual(short["n_projected_observations"], 8*19)
        with self.assertRaisesRegex(ValueError, "align"):
            fit_shared_latent_spaces(prepared, methods=("PCA",), fit_window_s=(-.95, .2))
        with self.assertRaisesRegex(ValueError, "inside"):
            fit_shared_latent_spaces(prepared, methods=("PCA",), fit_window_s=(-1.3, .2))

    def test_500ms_bins_use_complete_onset_grid_and_keep_full_extraction_baseline(self):
        prepared = prepare_population_windows(
            self.population, parameters=self.parameters, neuron_axis=self.axis,
            bin_width_s=.5, baseline_window_s=(-1.2, -1.0))
        raw = prepared["data"]["raw"]
        self.assertEqual(raw.shape, (8*4, 3))
        self.assertEqual(prepared["settings"]["binned_window_s"], [-1., 1.])
        np.testing.assert_allclose(prepared["settings"]["unused_edge_s"], [.2, .2])
        np.testing.assert_array_equal(raw.index.get_level_values("bin_start_s")[:4], [-1, -.5, 0, .5])
        np.testing.assert_array_equal(prepared["labels"].bin_end_s[:4], [-.5, 0, .5, 1])
        counts = self.population.iloc[0].spike_counts
        expected = np.stack([counts[:, 4:14].sum(axis=1), counts[:, 14:24].sum(axis=1),
                             counts[:, 24:34].sum(axis=1), counts[:, 34:44].sum(axis=1)]) / .5
        np.testing.assert_array_equal(raw.iloc[:4], expected)
        # This baseline lies entirely in an unused analysis edge, but its raw
        # samples must still contribute to baseline correction.
        baseline = counts[:, :4].sum(axis=1) / .2
        np.testing.assert_allclose(prepared["data"]["baseline_subtracted"].iloc[:4], expected-baseline, atol=1e-12)
        bundle = fit_shared_latent_spaces(prepared, methods=("PCA",), fit_window_s=(-.5, 0))
        self.assertEqual(bundle["n_fit_observations"], 8)
        self.assertEqual(bundle["n_fit_pseudobouts"], 8)
        self.assertEqual(bundle["n_projected_observations"], 24)

    def test_partial_edges_are_trimmed_on_either_side_and_no_complete_bin_is_clear(self):
        # A pre-onset-only extraction: floor(-.1 / .5) must yield -.5, not 0.
        population = self.population.copy()
        population["spike_counts"] = [x[:, :22] for x in population.spike_counts]
        parameters = {**self.parameters, "window_s": [-1.2, -.1], "n_time_bins": 22}
        prepared = prepare_population_windows(population, parameters=parameters, neuron_axis=self.axis,
                                               bin_width_s=.5, baseline_window_s=None)
        self.assertEqual(prepared["settings"]["binned_window_s"], [-1., -.5])
        np.testing.assert_allclose(prepared["settings"]["unused_edge_s"], [.2, .4])
        with self.assertRaisesRegex(ValueError, "No complete"):
            prepare_population_windows(self.population, parameters=self.parameters, neuron_axis=self.axis,
                                       bin_width_s=2.5, baseline_window_s=None)

    def test_joint_pca_center_is_fitted_once_and_used_for_all_other_windows(self):
        prepared = self.prepare()
        bundle = fit_shared_latent_spaces(prepared, methods=("PCA",))
        fit = bundle["fits"]["raw"]["PCA"]
        mask = fit["results"].is_fit_observation.to_numpy()
        data = prepared["data"]["raw"]
        np.testing.assert_allclose(fit["model"].mean_, data.loc[mask].mean(axis=0))
        self.assertEqual(set(data.index[mask].get_level_values("condition")), {0, 1})
        np.testing.assert_allclose(fit["results"][fit["coordinate_columns"]], fit["model"].transform(data.to_numpy()))
        # A large change outside the fitting interval must not change PCA axes/mean.
        prepared["data"]["raw"] = data.copy()
        prepared["data"]["raw"].iloc[np.flatnonzero(~mask)] += 500
        changed = fit_shared_latent_spaces(prepared, methods=("PCA",))
        other = changed["fits"]["raw"]["PCA"]["model"]
        np.testing.assert_allclose(other.mean_, fit["model"].mean_)
        np.testing.assert_allclose(other.components_, fit["model"].components_)

    def test_tracking_only_option_projects_playback_without_recentering(self):
        prepared = self.prepare()
        bundle = fit_shared_latent_spaces(prepared, methods=("PCA",), fit_conditions=(0,))
        fit = bundle["fits"]["raw"]["PCA"]
        mask = fit["results"].is_fit_observation
        self.assertEqual(bundle["n_fit_observations"], 4*5)
        self.assertEqual(set(mask.index[mask].get_level_values("condition")), {0})
        self.assertTrue((fit["results"].loc[fit["results"].index.get_level_values("condition") == 1, "is_fit_observation"] == False).all())

    def test_umap_does_not_receive_labels_and_transforms_only_nonfit_rows(self):
        class FakeUMAP:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
            def fit_transform(self, x):
                self.seen_fit = x.copy()
                return x[:, :3]
            def transform(self, x):
                self.seen_transform = x.copy()
                return x[:, :3] + 1000
        prepared = self.prepare()
        with patch("umap.UMAP", FakeUMAP):
            bundle = fit_shared_latent_spaces(prepared, methods=("UMAP",), n_neighbors=5)
        fit = bundle["fits"]["raw"]["UMAP"]
        mask = fit["results"].is_fit_observation.to_numpy()
        original = prepared["data"]["raw"].to_numpy()
        np.testing.assert_array_equal(fit["model"].seen_fit, original[mask])
        np.testing.assert_array_equal(fit["model"].seen_transform, original[~mask])
        np.testing.assert_array_equal(fit["results"].loc[mask, fit["coordinate_columns"]], original[mask])
        np.testing.assert_array_equal(fit["results"].loc[~mask, fit["coordinate_columns"]], original[~mask] + 1000)

    def test_optional_ica_path_and_neuron_alignment(self):
        prepared = self.prepare()
        bundle = fit_shared_latent_spaces(prepared, methods=("ICA",), ica_components=3)
        self.assertEqual(bundle["fits"]["raw"]["ICA"]["results"].shape[0], 192)
        prepared["data"]["raw"] = prepared["data"]["raw"].iloc[:, ::-1]
        with self.assertRaisesRegex(ValueError, "aligned"):
            fit_shared_latent_spaces(prepared, methods=("PCA",))

    def test_cache_identity_includes_prepared_values_and_corrupt_runs_are_refused(self):
        parent = Path(__file__).resolve().parent
        root = parent / f".test_latent_{uuid4().hex}"
        root.mkdir()
        try:
            prepared = self.prepare()
            first = run_shared_latent_spaces(prepared, output_root=root, source_sha256={"source": "fixture"}, methods=("PCA",))
            with patch("pseudopopulation_latent.fit_shared_latent_spaces", side_effect=AssertionError("Must reuse")):
                second = run_shared_latent_spaces(prepared, output_root=root, source_sha256={"source": "fixture"}, methods=("PCA",))
            self.assertTrue(second["reused"])
            prepared["data"]["raw"].iloc[0, 0] += 1
            changed = run_shared_latent_spaces(prepared, output_root=root, source_sha256={"source": "fixture"}, methods=("PCA",))
            self.assertNotEqual(first["output_dir"], changed["output_dir"])
            (changed["output_dir"] / "latent_spaces.pkl").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                run_shared_latent_spaces(prepared, output_root=root, source_sha256={"source": "fixture"}, methods=("PCA",))
        finally:
            if root.resolve().parent != parent:
                raise ValueError("Unexpected test cleanup path.")
            shutil.rmtree(root)

    def test_views_share_axes_and_direction_coloring_does_not_refit(self):
        bundle = fit_shared_latent_spaces(self.prepare(), methods=("PCA",))
        fig, axes = plot_latent_projection(bundle, method="PCA")
        try:
            self.assertEqual(axes.shape, (2, 2))
            self.assertEqual(axes[0, 0].get_xlim(), axes[0, 1].get_xlim())
            self.assertEqual(axes[0, 0].get_ylim(), axes[0, 1].get_ylim())
            interactive = make_interactive_latent_projection(bundle, method="PCA")
            self.assertEqual(interactive.layout.scene.xaxis.range, interactive.layout.scene2.xaxis.range)
            self.assertTrue(any("fitted=" in text for trace in interactive.data for text in (trace.text or [])))
            condition = make_interactive_latent_projection(bundle, method="PCA", color_by="condition")
            self.assertEqual(len([key for key in condition.layout if key.startswith("scene")]), 2)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
