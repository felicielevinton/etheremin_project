"""Exact neural concatenation, behavioral provenance and immutable saved assemblies."""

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

from bout_matching import prepare_bout_coverage, select_bout_population
from neural_extraction import extract_bout_neural_activity
from pseudopopulation import build_pseudopopulation, load_pseudopopulation
from pseudopopulation_matching import build_matching_index, save_matching_run, sha256_file


class PseudopopulationTests(unittest.TestCase):
    def setUp(self):
        self.parent = Path(__file__).resolve().parent
        self.root = self.parent / f".test_pseudopopulation_{uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(self.cleanup)
        self.data, self.bout_dir = self.root / "data", self.root / "bouts"
        self.data.mkdir()
        self.bout_dir.mkdir()
        self.sessions = pd.DataFrame(dict(feature_file=["A_AC_feature_ss"] * 2,
            animal=["A", "A"], headstage=[0, 0], region=["AC", "AC"],
            session=[1, 0], n_bins=[80, 80]), index=pd.Index([27, 11], name="idx"))
        self.neural = [np.arange(80, dtype=np.int16).reshape(1, 80),
                       np.arange(160, dtype=np.int16).reshape(2, 80) + 100]
        for name, value in [("A_AC_data_ss", self.neural), ("A_AC_neuron_idx_ss", [["unit_z"], ["unit_b", "unit_a"]])]:
            with (self.data / name).open("wb") as stream:
                pickle.dump(value, stream)
        rows = [dict(idx=idx, condition=condition, initial_direction=direction,
                     onset_bin=5 + condition * 20 + (direction == 1) * 8 + j * 2,
                     early_mean_speed=j + 1. + idx / 100, initial_position=3. + j)
                for idx in self.sessions.index for condition in [0, 1]
                for direction in [-1, 1] for j in range(3)]
        self.bouts = pd.DataFrame(rows, index=np.arange(100, 100 + len(rows)) * 3)
        self.bouts.to_pickle(self.bout_dir / "movement_bouts.pkl")
        self.sessions.to_pickle(self.bout_dir / "session_info.pkl")
        (self.bout_dir / "parameters.json").write_text(json.dumps({"DT": .1}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            result = extract_bout_neural_activity(data_dir=self.data, bout_dir=self.bout_dir,
                output_root=self.root / "extractions", window_s=(-.2, .3), load_counts=True)
        self.extraction_dir = result["output_dir"]
        self.counts = result["neuronal_bouts"]
        self.ids = result["neuron_ids_by_session"]
        self.parameters = result["parameters"]
        self.make_matching()

    def cleanup(self):
        if self.root.resolve().parent != self.parent:
            raise ValueError("Unexpected test cleanup path.")
        shutil.rmtree(self.root)

    def make_matching(self, *, target_column="initial_direction", target_categories=None, target_edges=None):
        if target_categories is None and target_edges is None:
            target_categories = {-1: "Left", 1: "Right"}
        coverage = prepare_bout_coverage(self.bouts, self.sessions, self.ids,
            target_column=target_column, target_categories=target_categories, target_edges=target_edges,
            match_columns=["early_mean_speed", "initial_position"])
        paths = {"movement_bouts": self.bout_dir / "movement_bouts.pkl",
                 "session_info": self.bout_dir / "session_info.pkl",
                 "bout_parameters": self.bout_dir / "parameters.json",
                 **{key: self.extraction_dir / name for key, name in [
                     ("extraction_parameters", "parameters.json"), ("neuron_ids", "neuron_ids_by_session.pkl"),
                     ("excluded_bouts", "excluded_bouts.pkl"), ("neuronal_bouts", "neuronal_bouts.pkl")]}}
        sources = {key: dict(path=str(path), sha256=sha256_file(path)) for key, path in paths.items()}
        self.bundle = build_matching_index(select_bout_population(coverage, 1),
                                          sources=sources, extraction_parameters=self.parameters)
        self.matching_path = save_matching_run(self.bundle, self.root / "runs")

    def build(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return build_pseudopopulation(matching_path=self.matching_path,
                extraction_dir=self.extraction_dir, bout_dir=self.bout_dir, **kwargs)

    def rewrite_matching(self):
        pd.to_pickle(self.bundle, self.matching_path)
        path = self.matching_path.parent / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["matching_sha256"] = sha256_file(self.matching_path)
        path.write_text(json.dumps(manifest), encoding="utf-8")

    def rewrite_extraction(self, key, filename, value, *, align_matching=True):
        path = self.extraction_dir / filename
        value.to_pickle(path)
        manifest_path = self.extraction_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["output_sha256"][filename] = sha256_file(path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        if align_matching:
            self.bundle["sources"][key]["sha256"] = sha256_file(path)
            self.rewrite_matching()

    def test_exact_concatenation_explicit_categories_dtype_and_source_metadata(self):
        result = self.build(load_counts=True)
        table, source, axis = result["pseudopopulation"], result["source_metadata"], result["neuron_axis"]
        self.assertFalse(result["reused"])
        self.assertEqual(len(table), 12)
        self.assertEqual(table.groupby(["condition", "target_category"]).size().tolist(), [3, 3, 3, 3])
        self.assertTrue(table.index.equals(pd.RangeIndex(12, name="pseudobout_row")))
        self.assertEqual(axis["neuron_id"].tolist(), ["unit_b", "unit_a", "unit_z"])
        self.assertEqual(source.groupby(["condition", "target_category", "pseudo_bout_id"])["is_reference"].sum().tolist(), [1] * 12)
        self.assertEqual(len(source), self.bundle["matching_index"].size)
        self.assertEqual(len(list(result["output_dir"].glob("*.pkl"))), 3)
        self.assertNotIn("references", result)
        self.assertFalse(any(c.startswith("reference__") for c in table))
        for position, (key, row) in enumerate(self.bundle["matching_index"].iterrows()):
            self.assertEqual(tuple(table.loc[position, ["condition", "target_category", "pseudo_bout_id"]]), key)
            expected = np.concatenate([self.counts.at[row.at[27], "spike_counts"],
                                       self.counts.at[row.at[11], "spike_counts"]], axis=0)
            np.testing.assert_array_equal(table.at[position, "spike_counts"], expected)
            self.assertEqual(table.at[position, "spike_counts"].dtype, np.dtype("int16"))
            self.assertFalse(np.shares_memory(table.at[position, "spike_counts"], self.counts.at[row.at[27], "spike_counts"]))
        for _, row in source.iterrows():
            actual = self.bouts.loc[row["bout_id"]]
            self.assertEqual(row["early_mean_speed"], actual["early_mean_speed"])
            self.assertEqual(row["initial_position"], actual["initial_position"])
            self.assertEqual(row["window_start_bin"], actual["onset_bin"] - 2)
            self.assertEqual(row["window_stop_bin"], actual["onset_bin"] + 3)
        np.testing.assert_allclose(result["time_bin_starts_s"], [-.2, -.1, 0, .1, .2])

    def test_metadata_only_reload_and_reuse_do_not_load_neural_tables(self):
        first = self.build()
        self.assertIsNone(first["pseudopopulation"])
        with patch("pseudopopulation.pd.read_pickle", wraps=pd.read_pickle) as read:
            second = self.build()
        self.assertTrue(second["reused"])
        self.assertEqual(first["output_dir"], second["output_dir"])
        forbidden = {"neuronal_bouts.pkl", "pseudopopulation.pkl"}
        self.assertFalse(any(isinstance(call.args[0], (str, Path)) and Path(call.args[0]).name in forbidden
                             for call in read.call_args_list))
        loaded = load_pseudopopulation(first["output_dir"], load_counts=True)
        self.assertEqual(len(loaded["pseudopopulation"]), 12)

    def test_continuous_target_categories_remain_generic(self):
        self.make_matching(target_column="early_mean_speed", target_edges=[0, 1.5, 4])
        result = self.build(load_counts=True)
        self.assertEqual(result["pseudopopulation"]["target_category"].unique().tolist(), ["[0, 1.5)", "[1.5, 4)"])
        self.assertEqual(result["parameters"]["target_column"], "early_mean_speed")

    def test_missing_bout_and_changed_unit_order_are_rejected(self):
        bout_id = self.bundle["matching_index"].iloc[0, 0]
        self.rewrite_extraction("neuronal_bouts", "neuronal_bouts.pkl", self.counts.drop(index=bout_id))
        with self.assertRaisesRegex(ValueError, "Missing .* matched bout"):
            self.build()
        self.rewrite_extraction("neuronal_bouts", "neuronal_bouts.pkl", self.counts)
        ids = self.ids.copy(deep=True)
        ids.at[27, "neuron_ids"] = list(reversed(ids.at[27, "neuron_ids"]))
        self.rewrite_extraction("neuron_ids", "neuron_ids_by_session.pkl", ids)
        with self.assertRaisesRegex(ValueError, "Neuron membership/order differs"):
            self.build()

    def test_invalid_shapes_and_raw_counts_are_rejected(self):
        bout_id = self.bundle["matching_index"].iloc[0, 0]
        original = self.counts.at[bout_id, "spike_counts"].copy()
        for value, message in [(original[:, :-1], "Wrong neural array shape"),
                               (original.astype(float) + .5, "Invalid raw spike counts"),
                               (np.full(original.shape, np.nan), "Invalid raw spike counts"),
                               (original - 1000, "Invalid raw spike counts")]:
            with self.subTest(message=message):
                counts = self.counts.copy()
                counts.at[bout_id, "spike_counts"] = value
                self.rewrite_extraction("neuronal_bouts", "neuronal_bouts.pkl", counts)
                with self.assertRaisesRegex(ValueError, message):
                    self.build()

    def test_source_extraction_must_equal_the_one_used_for_matching(self):
        counts = self.counts.copy()
        bout_id = self.bundle["matching_index"].iloc[0, 0]
        counts.at[bout_id, "spike_counts"] = counts.at[bout_id, "spike_counts"].copy() + 1
        self.rewrite_extraction("neuronal_bouts", "neuronal_bouts.pkl", counts, align_matching=False)
        with self.assertRaisesRegex(ValueError, "Neural counts differ from the matching source"):
            self.build()

    def test_bout_reuse_and_wrong_condition_are_rejected(self):
        matrix = self.bundle["matching_index"]
        original = matrix.iloc[1, 0]
        matrix.iloc[1, 0] = matrix.iloc[0, 0]
        self.rewrite_matching()
        with self.assertRaisesRegex(ValueError, "reused"):
            self.build()
        matrix.iloc[1, 0] = original
        first, last = matrix.iloc[[0, -1], 0].tolist()
        matrix.iloc[0, 0], matrix.iloc[-1, 0] = last, first
        self.rewrite_matching()
        with self.assertRaisesRegex(ValueError, "labels/session membership"):
            self.build()

    def test_changed_behavior_is_rejected(self):
        self.bouts.assign(onset_bin=15).to_pickle(self.bout_dir / "movement_bouts.pkl")
        with self.assertRaisesRegex(ValueError, "differs from the saved source"):
            self.build()

    def test_corrupt_output_is_not_overwritten(self):
        result = self.build()
        path = result["paths"]["pseudopopulation.pkl"]
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Corrupt or missing"):
            self.build()
        self.assertEqual(path.read_bytes(), b"corrupt")

    def test_save_failure_cleans_stage_without_publishing(self):
        with patch("pseudopopulation.assemble_pseudobout_counts", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                self.build()
        self.assertEqual(list((self.matching_path.parent / "neural_populations").iterdir()), [])

    def test_changed_source_during_assembly_is_not_published(self):
        import pseudopopulation
        assemble = pseudopopulation.assemble_pseudobout_counts
        def mutate(*args, **kwargs):
            self.bouts.assign(onset_bin=15).to_pickle(self.bout_dir / "movement_bouts.pkl")
            return assemble(*args, **kwargs)
        with patch("pseudopopulation.assemble_pseudobout_counts", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "Source changed during assembly"):
                self.build()
        self.assertEqual(list((self.matching_path.parent / "neural_populations").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
