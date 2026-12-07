"""Complete windows, legacy equivalence, saved provenance and metadata-only reuse."""

import contextlib
import io
import json
from pathlib import Path
import pickle
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

from neural_extraction import (
    extract_bout_neural_activity, extract_session_bout_counts,
    plot_extraction_summary, window_bin_offsets,
)
from utils import extract_premotor_bouts


class NeuralWindowTests(unittest.TestCase):
    def test_complete_pre_post_windows_and_exact_boundaries_preserve_dtype_and_ids(self):
        neural = np.arange(80, dtype=np.int16).reshape(2, 40)
        bouts = pd.DataFrame({"onset_bin": [1, 2, 37, 38, 40]}, index=[91, 4, 76, 8, 55])
        counts, excluded = extract_session_bout_counts(neural, bouts, dt=.1, window_s=(-.2, .3))
        self.assertEqual(counts.index.tolist(), [4, 76])
        self.assertEqual(excluded.index.tolist(), [91, 8, 55])
        np.testing.assert_array_equal(counts.at[4, "spike_counts"], neural[:, :5])
        np.testing.assert_array_equal(counts.at[76, "spike_counts"], neural[:, 35:40])
        self.assertEqual(counts.at[4, "spike_counts"].dtype, neural.dtype)
        self.assertFalse(np.shares_memory(counts.at[4, "spike_counts"], neural))
        self.assertIn("ends after", excluded.at[8, "exclusion_reason"])

    def test_no_truncation_of_fractional_missing_or_infinite_onsets(self):
        bouts = pd.DataFrame({"onset_bin": [3.5, np.nan, np.inf, -1, 0, 3]}, index=[8, 3, 5, 1, 9, 2])
        counts, excluded = extract_session_bout_counts(np.zeros((1, 10)), bouts, dt=.1, window_s=(0, .1))
        self.assertEqual(counts.index.tolist(), [9, 2])
        self.assertEqual(excluded.index.tolist(), [8, 3, 5, 1])
        self.assertTrue(excluded.loc[[8, 3, 5], "exclusion_reason"].str.contains("finite integer").all())

    def test_legacy_arrays_ids_exclusions_and_pre_onset_policy(self):
        neural = np.arange(800).reshape(2, 400)
        bouts = pd.DataFrame({"onset_bin": [239, 240, 399, 400]}, index=[11, 22, 33, 44])
        old, old_excluded = extract_premotor_bouts(neural, bouts, dt=.005, extraction_window_s=(-1.2, 0))
        new, new_excluded = extract_session_bout_counts(neural, bouts, dt=.005, window_s=(-1.2, 0))
        self.assertTrue(old.index.identical(new.index))
        self.assertEqual(old.index.tolist(), [22, 33])
        self.assertEqual(old_excluded.index.tolist(), [11, 44])
        self.assertEqual(old_excluded.at[11, "exclusion_reason"], "Extraction window starts before recording")
        self.assertEqual(old_excluded.at[44, "exclusion_reason"], "Movement onset is outside recording")
        np.testing.assert_array_equal(old.at[22, "spike_counts"], neural[:, :240])
        np.testing.assert_array_equal(old.at[33, "spike_counts"], neural[:, 159:399])
        pd.testing.assert_frame_equal(old_excluded, new_excluded)
        for bout_id in old.index:
            np.testing.assert_array_equal(old.at[bout_id, "spike_counts"], new.at[bout_id, "spike_counts"])
        with self.assertRaisesRegex(ValueError, "end <= 0"):
            extract_premotor_bouts(neural, bouts, dt=.005, extraction_window_s=(-1.2, 1.2))

    def test_invalid_windows_and_dt(self):
        for window, dt in [((0, 0), .1), ((1, 0), .1), ((-.21, .3), .1),
                           ((0, 1e-12), .1), ((0, np.inf), .1), ((0, .3), 0),
                           ((0, .3), True)]:
            with self.subTest(window=window, dt=dt), self.assertRaises(ValueError):
                window_bin_offsets(window, dt)

    def test_extreme_offsets_cannot_wrap_into_a_complete_empty_slice(self):
        bouts = pd.DataFrame({"onset_bin": [3000]}, index=[9])
        counts, excluded = extract_session_bout_counts(
            np.zeros((1, 5000)), bouts, dt=1,
            window_s=(2**63 - 4096, 2**63 - 2048))
        self.assertTrue(counts.empty)
        self.assertEqual(excluded.index.tolist(), [9])
        with self.assertRaisesRegex(ValueError, "too many time bins"):
            window_bin_offsets((-2**62, 2**62), 1)


class NeuralExtractionRunTests(unittest.TestCase):
    def setUp(self):
        self.test_parent = Path(__file__).resolve().parent
        self.root = self.test_parent / f".test_neural_extraction_{uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(self.cleanup)
        self.data, self.bout_dir, self.output = self.root / "data", self.root / "bouts", self.root / "output"
        self.data.mkdir()
        self.bout_dir.mkdir()
        self.neural = [np.arange(40, dtype=np.int16).reshape(1, 40), np.arange(80, dtype=np.int16).reshape(2, 40)]
        self.ids = [["unit_z"], ["unit_b", "unit_a"]]
        self.sessions = pd.DataFrame(dict(feature_file=["A_AC_feature_ss"] * 2,
                                          session=[1, 0], n_bins=[40, 40],
                                          animal=["A", "A"], headstage=[0, 0], region=["AC", "AC"]), index=[27, 11])
        self.bouts = pd.DataFrame(dict(idx=[27, 11, 11, 27, 11], onset_bin=[10, 2, 38, 39, 20],
                                      condition=[1, 0, 1, 0, 1]), index=[901, 3, 111, 12, 1005])
        self.sessions.to_pickle(self.bout_dir / "session_info.pkl")
        self.bouts.to_pickle(self.bout_dir / "movement_bouts.pkl")
        (self.bout_dir / "parameters.json").write_text(json.dumps({"DT": .1}), encoding="utf-8")
        for name, obj in [("A_AC_data_ss", self.neural), ("A_AC_neuron_idx_ss", self.ids)]:
            with (self.data / name).open("wb") as stream:
                pickle.dump(obj, stream)

    def cleanup(self):
        if self.root.resolve().parent != self.test_parent:
            raise ValueError("Unexpected test cleanup path.")
        shutil.rmtree(self.root)

    def extract(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return extract_bout_neural_activity(data_dir=self.data, bout_dir=self.bout_dir,
                                               output_root=self.output, window_s=(-.2, .3), **kwargs)

    def test_save_counts_metadata_original_order_and_plot(self):
        result = self.extract(load_counts=True)
        self.assertFalse(result["reused"])
        self.assertEqual(result["neuronal_bouts"].index.tolist(), [901, 3, 1005])
        self.assertEqual(result["neuron_ids_by_session"].index.tolist(), [27, 11])
        self.assertEqual(result["neuron_ids_by_session"].loc[27, "neuron_ids"], ["unit_b", "unit_a"])
        self.assertEqual(result["parameters"]["n_time_bins"], 5)
        self.assertTrue(result["parameters"]["onset_included"])
        self.assertEqual(result["parameters"]["session_indices"], [27, 11])
        np.testing.assert_allclose(result["time_bin_starts_s"], [-.2, -.1, 0, .1, .2])
        self.assertEqual(result["summary"]["n_bouts_extracted"].tolist(), [1, 2])
        self.assertEqual(result["summary"]["n_bouts_excluded"].tolist(), [1, 1])
        np.testing.assert_array_equal(result["neuronal_bouts"].at[901, "spike_counts"], self.neural[1][:, 8:13])
        fig, _ = plot_extraction_summary(result)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_default_and_reuse_do_not_load_counts_and_all_scope_is_canonical(self):
        first = self.extract()
        self.assertIsNone(first["neuronal_bouts"])
        before = first["paths"]["neuronal_bouts.pkl"].read_bytes()
        with patch("neural_extraction.extract_bout_collections", side_effect=AssertionError("Must reuse")), patch(
                "neural_extraction.pd.read_pickle", wraps=pd.read_pickle) as read:
            second = self.extract(session_indices=[11, 27])
        self.assertTrue(second["reused"])
        self.assertEqual(first["output_dir"], second["output_dir"])
        self.assertFalse(any(isinstance(call.args[0], (str, Path)) and Path(call.args[0]).name == "neuronal_bouts.pkl"
                             for call in read.call_args_list))
        self.assertEqual(first["paths"]["neuronal_bouts.pkl"].read_bytes(), before)
        loaded = self.extract(load_counts=True)
        self.assertEqual(loaded["neuronal_bouts"].index.tolist(), [901, 3, 1005])

    def test_subset_and_changed_sources_get_distinct_outputs(self):
        subset = self.extract(session_indices=[11])
        self.assertEqual(subset["summary"].index.tolist(), [11])
        first = self.extract()
        original_bytes = first["paths"]["neuronal_bouts.pkl"].read_bytes()
        self.neural[0][0, 2] += 1
        with (self.data / "A_AC_data_ss").open("wb") as stream:
            pickle.dump(self.neural, stream)
        changed = self.extract()
        self.assertNotEqual(first["output_dir"], changed["output_dir"])
        self.assertEqual(first["paths"]["neuronal_bouts.pkl"].read_bytes(), original_bytes)

    def test_corrupt_output_is_not_overwritten(self):
        result = self.extract()
        path = result["paths"]["neuronal_bouts.pkl"]
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Corrupt extraction"):
            self.extract()
        self.assertEqual(path.read_bytes(), b"corrupt")

    def test_failed_build_is_not_published_and_stage_is_cleaned(self):
        with patch("neural_extraction.extract_bout_collections", side_effect=RuntimeError("Failure")):
            with self.assertRaisesRegex(RuntimeError, "Failure"):
                self.extract()
        self.assertEqual(list(self.output.iterdir()), [])
        with self.assertRaises(ValueError):
            self.extract(session_indices=[99])

    def test_replaced_metadata_cannot_publish_stale_rows_under_new_fingerprint(self):
        import neural_extraction
        original_hash = neural_extraction._sha256_file
        replaced = False
        def replace_then_hash(path):
            nonlocal replaced
            if Path(path).name == "movement_bouts.pkl" and not replaced:
                replaced = True
                self.bouts.assign(onset_bin=15).to_pickle(self.bout_dir / "movement_bouts.pkl")
            return original_hash(path)
        with patch("neural_extraction._sha256_file", side_effect=replace_then_hash):
            with self.assertRaisesRegex(ValueError, "Source changed"):
                self.extract()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
