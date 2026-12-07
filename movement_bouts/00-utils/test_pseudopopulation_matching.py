"""Assignment optimality, source identity, determinism and immutable saved runs."""

import copy
from itertools import permutations
from pathlib import Path
import shutil
import unittest
from uuid import uuid4

import numpy as np
import pandas as pd

from bout_matching import prepare_bout_coverage, select_bout_population
from pseudopopulation_matching import (
    build_matching_index, save_matching_run, screen_neural_availability,
    sha256_file, similarity_matrix, validate_matching_index,
)


class PseudopopulationMatchingTests(unittest.TestCase):
    def setUp(self):
        self.sessions = pd.DataFrame(dict(animal=["A", "A", "B"], headstage=[0, 1, 0],
                                          region=["AC"] * 3, n_bins=[1000] * 3), index=[11, 27, 43])
        self.neurons = pd.DataFrame({"neuron_ids": [["a", "b"], ["c"], ["d", "e"]]}, index=self.sessions.index)
        rows = []
        for idx, sizes in [(11, [3, 4, 3, 4]), (27, [4, 3, 4, 3]), (43, [5, 5, 5, 2])]:
            for stratum, n in enumerate(sizes):
                for j in range(n):
                    rows.append(dict(idx=idx, condition=stratum // 2, initial_direction=[-1, 1][stratum % 2],
                                     early_mean_speed=1 + .3 * j + .05 * stratum,
                                     initial_position=3 * j + .1 * idx, onset_bin=100 + j * 50))
        self.bouts = pd.DataFrame(rows, index=np.arange(100, 100 + len(rows)) * 3)

    def selection(self, **overrides):
        options = dict(target_column="initial_direction", target_categories={-1: "Left", 1: "Right"},
                       match_columns=["early_mean_speed", "initial_position"],
                       require_same_sessions_tracking_playback=True)
        options.update(overrides)
        coverage = prepare_bout_coverage(self.bouts, self.sessions, self.neurons, **options)
        return select_bout_population(coverage, 2)

    def test_gaussian_product_and_zero_variance(self):
        actual = similarity_matrix([[0., 5.], [1., 5.]], [[0., 5.], [2., 5.]], [1., 0.])
        np.testing.assert_allclose(actual, np.exp(-.5 * np.array([[0, 4], [1, 1]])))
        with self.assertRaises(ValueError):
            similarity_matrix([[0., 5.]], [[0., 6.]], [1., 0.])
        with self.assertRaises(ValueError):
            similarity_matrix([[np.nan]], [[0]], [1])

    def test_fixed_axes_categories_no_reuse_and_original_ids(self):
        selection = self.selection()
        bundle = build_matching_index(selection, seed=7)
        matrix = bundle["matching_index"]
        self.assertEqual(matrix.shape, (8, 3))
        self.assertEqual(bundle["settings"]["k_per_category_condition"], 2)
        self.assertEqual(matrix.columns.tolist(), [11, 27, 43])
        self.assertEqual(matrix.to_numpy().size, pd.Index(matrix.to_numpy().ravel()).nunique())
        self.assertEqual(bundle["neuron_axis"]["neuron_id"].tolist(), ["a", "b", "c", "d", "e"])
        self.assertEqual(bundle["references"].loc[(0, "Left"), "reference_idx"].unique().tolist(), [11])
        self.assertEqual(bundle["references"].loc[(0, "Right"), "reference_idx"].unique().tolist(), [27])
        self.assertTrue(validate_matching_index(bundle, selection["selected_bouts"]))

    def test_assignments_equal_brute_force_maximum_sum_of_products(self):
        selection = self.selection()
        bundle = build_matching_index(selection, seed=7)
        bouts = selection["selected_bouts"]
        variables = bundle["settings"]["match_columns"]
        for (condition, category), references in bundle["references"].groupby(level=["condition", "target_category"], sort=False):
            reference = references[variables].to_numpy()
            for idx in bundle["matching_index"].columns:
                candidates = bouts.loc[bouts["idx"].eq(idx) & bouts["condition"].eq(condition) & bouts["target_category"].eq(category)].sort_index()
                scores = similarity_matrix(reference, candidates[variables], bundle["scales"]["sigma"])
                optimum = max(sum(scores[i, j] for i, j in enumerate(p))
                              for p in permutations(range(len(candidates)), len(references)))
                chosen = bundle["matching_index"].loc[(condition, category), idx]
                chosen_columns = candidates.index.get_indexer(chosen)
                self.assertAlmostEqual(scores[np.arange(len(references)), chosen_columns].sum(), optimum)

    def test_deterministic_with_shuffled_input_rows_and_no_input_mutation(self):
        selection = self.selection()
        original = selection["selected_bouts"].copy(deep=True)
        first = build_matching_index(selection, seed=3)
        reordered = copy.deepcopy(selection)
        reordered["selected_bouts"] = reordered["selected_bouts"].sample(frac=1, random_state=8)
        second = build_matching_index(reordered, seed=3)
        pd.testing.assert_frame_equal(first["matching_index"], second["matching_index"])
        pd.testing.assert_frame_equal(first["quality"], second["quality"])
        pd.testing.assert_frame_equal(original, selection["selected_bouts"])

    def test_zero_spread_and_no_matching_variables(self):
        self.bouts["constant"] = 8.
        bundle = build_matching_index(self.selection(match_columns=["constant"]))
        self.assertTrue(bundle["scales"].loc["constant", "zero_variance"])
        self.assertTrue(bundle["quality"]["similarity"].eq(1).all())
        bundle = build_matching_index(self.selection(match_columns=[]))
        self.assertTrue(bundle["scales"].empty)
        self.assertTrue(bundle["quality"]["similarity"].eq(1).all())

    def test_unavailable_extraction_windows_are_excluded_before_selection(self):
        bouts = self.bouts.iloc[:4].copy()
        bouts["onset_bin"] = [19, 20, 1000, 1001]
        params = dict(DT=.005, window_s=[-.1, 0], n_time_bins=20, session_indices=[11, 27, 43])
        excluded = pd.DataFrame({"exclusion_reason": ["saved"]}, index=[bouts.index[1]])
        available, reasons = screen_neural_availability(bouts, self.sessions, params, excluded)
        self.assertEqual(available.index.tolist(), [bouts.index[2]])
        self.assertEqual(reasons.loc[bouts.index[1]], "saved_extraction_exclusion")

    def test_corrupt_assignments_or_incompatible_configuration_rejected(self):
        selection = self.selection()
        bundle = build_matching_index(selection)
        corrupted = copy.deepcopy(bundle)
        corrupted["matching_index"].iloc[1, 0] = corrupted["matching_index"].iloc[0, 0]
        with self.assertRaisesRegex(ValueError, "reused"):
            validate_matching_index(corrupted, selection["selected_bouts"])
        corrupted = copy.deepcopy(bundle)
        corrupted["neuron_axis"].loc[0, "neuron_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Neuron axis"):
            validate_matching_index(corrupted, selection["selected_bouts"])
        for overrides in [dict(tracking_playback_mode="combined"), dict(require_same_sessions_tracking_playback=False)]:
            with self.assertRaises(ValueError):
                build_matching_index(self.selection(**overrides))

    def test_save_reload_seed_realizations_and_refusal_to_overwrite_corruption(self):
        selection = self.selection()
        bundle = build_matching_index(selection, seed=1)
        test_root = Path(__file__).resolve().parent
        temporary = test_root / f".test_matching_{uuid4().hex}"
        temporary.mkdir()
        try:
            path = save_matching_run(bundle, temporary)
            self.assertTrue(path.is_file())
            before = path.read_bytes()
            self.assertEqual(save_matching_run(bundle, temporary), path)
            self.assertEqual(path.read_bytes(), before)
            loaded = pd.read_pickle(path)
            self.assertTrue(validate_matching_index(loaded, selection["selected_bouts"]))
            self.assertEqual(save_matching_run(copy.deepcopy(loaded), temporary), path)
            self.assertEqual(path.read_bytes(), before)
            changed = copy.deepcopy(loaded)
            changed["quality"].iloc[0, changed["quality"].columns.get_loc("similarity")] = .123
            with self.assertRaisesRegex(ValueError, "differs"):
                save_matching_run(changed, temporary)
            self.assertEqual(path.read_bytes(), before)
            another = save_matching_run(build_matching_index(selection, seed=2), temporary)
            self.assertEqual(path.parents[2], another.parents[2])
            self.assertNotEqual(path, another)
            digest = sha256_file(path)
            path.write_bytes(before + b"corrupt")
            self.assertNotEqual(sha256_file(path), digest)
            with self.assertRaisesRegex(ValueError, "corrupt"):
                save_matching_run(bundle, temporary)
            self.assertEqual(path.read_bytes(), before + b"corrupt")
        finally:
            if temporary.resolve().parent != test_root:
                raise ValueError("Refusing cleanup outside the test directory.")
            shutil.rmtree(temporary)


if __name__ == "__main__":
    unittest.main()
