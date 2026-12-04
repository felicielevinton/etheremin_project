"""Raw neural pseudobouts and their per-session behavioral provenance."""

from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd

from bout_matching import prepare_bout_coverage
from neural_extraction import OUTPUT_FILES as EXTRACTION_FILES, window_bin_offsets
from pseudopopulation_matching import CONDITIONS, ROW_NAMES, sha256_file, validate_matching_index
from utils import validate_bout_sources


SCHEMA_VERSION = 1
OUTPUT_FILES = ("pseudopopulation.pkl", "source_metadata.pkl", "neuron_axis.pkl", "parameters.json")


def _snapshot(path, *, json_file=False):
    payload = Path(path).read_bytes()
    value = json.loads(payload.decode("utf-8")) if json_file else pd.read_pickle(io.BytesIO(payload))
    return value, hashlib.sha256(payload).hexdigest()


def _verify_files(directory, hashes, expected_files):
    if set(hashes) != set(expected_files):
        raise ValueError(f"Unexpected saved file inventory in {directory}.")
    for name, expected in hashes.items():
        path = directory / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Corrupt or missing file: {path}; refusing to overwrite it.")


def _validate_metadata(bundle, bouts, sessions, ids, excluded, parameters):
    settings = bundle["settings"]
    coverage = prepare_bout_coverage(
        bouts, sessions, ids, target_column=settings["target_column"],
        target_categories=settings["target_categories"], target_edges=settings["target_edges"],
        match_columns=settings["match_columns"], session_indices=settings["session_order"],
        tracking_playback_mode="split", require_same_sessions_tracking_playback=True)
    validate_matching_index(bundle, coverage["eligible_bouts"])
    matrix, axis = bundle["matching_index"], bundle["neuron_axis"]
    if not axis.index.equals(pd.RangeIndex(len(axis), name="neuron_column")):
        raise ValueError("Neuron columns must be consecutive in saved axis order.")
    if not pd.MultiIndex.from_frame(axis[["idx", "neuron_id"]]).is_unique:
        raise ValueError("Neuron identities must be unique within each saved idx.")
    if settings["headstage_policy"] != "independent_saved_idx":
        raise ValueError("Unsupported headstage policy.")
    for idx in matrix.columns:
        expected = axis.loc[axis["idx"].eq(idx)]
        if (list(ids.at[idx, "neuron_ids"]) != expected["neuron_id"].tolist()
                or expected["neuron_within_session"].tolist() != list(range(len(expected)))):
            raise ValueError(f"Neuron membership/order differs for idx={idx}.")
    saved_sessions = bundle["session_metadata"]
    for column in ["animal", "headstage", "session", "feature_file", "n_bins", "region"]:
        if column in saved_sessions and (column not in sessions or
                not saved_sessions[column].equals(sessions.loc[saved_sessions.index, column])):
            raise ValueError(f"Session metadata differs: {column}.")
    offsets = window_bin_offsets(parameters["window_s"], parameters["DT"])
    if parameters["n_time_bins"] != int(offsets[1]) - int(offsets[0]):
        raise ValueError("Extraction bin count differs from DT/window.")
    if parameters != bundle["extraction_parameters"]:
        raise ValueError("Regenerate the matching index using this exact extraction before assembly.")
    if not matrix.columns.isin(parameters["session_indices"]).all():
        raise ValueError("Extraction does not cover every matched session.")
    if not excluded.index.is_unique or excluded.index.hasnans or not excluded.index.isin(bouts.index).all():
        raise ValueError("Extraction exclusions need unique known original bout IDs.")
    flat = matrix.to_numpy().ravel()
    if pd.Index(flat).isin(excluded.index).any():
        raise ValueError("Extraction excludes matched bouts; regenerate matching without dropping individual rows.")
    actual = bouts.loc[flat]
    onsets = actual["onset_bin"].to_numpy(dtype=float)
    lengths = actual["idx"].map(sessions["n_bins"]).to_numpy()
    if (not np.isfinite(onsets).all() or (onsets != np.floor(onsets)).any()
            or (onsets < 0).any() or (onsets >= lengths).any()
            or (onsets + int(offsets[0]) < 0).any() or (onsets + int(offsets[1]) > lengths).any()):
        raise ValueError("A matched bout cannot supply the complete extraction window.")
    return offsets


def _validate_counts(counts, matrix, axis, n_time_bins, excluded):
    if not counts.index.is_unique or counts.index.hasnans or "spike_counts" not in counts:
        raise ValueError("Neural extraction needs unique original bout IDs and spike_counts.")
    if counts.index.isin(excluded.index).any():
        raise ValueError("Extracted and excluded bout IDs overlap.")
    missing = pd.Index(matrix.to_numpy().ravel()).difference(counts.index)
    if len(missing):
        raise ValueError(f"Missing {len(missing)} matched bout arrays; no bouts will be dropped or replaced.")
    sizes = axis.groupby("idx", sort=False).size()
    dtype = None
    for idx, column in matrix.items():
        for bout_id in column:
            array = counts.at[bout_id, "spike_counts"]
            if not isinstance(array, np.ndarray) or array.shape != (sizes.at[idx], n_time_bins):
                raise ValueError(f"Wrong neural array shape for bout_id={bout_id}, idx={idx}.")
            if (array.dtype.kind not in "biuf" or not np.isfinite(array).all()
                    or (array < 0).any() or (array != np.floor(array)).any()):
                raise ValueError(f"Invalid raw spike counts for bout_id={bout_id}.")
            if dtype is not None and array.dtype != dtype:
                raise ValueError("Matched arrays have different count dtypes; refusing an implicit cast.")
            dtype = array.dtype
    return dtype


def _source_metadata(bundle, bouts, offsets):
    matrix = bundle["matching_index"]
    keys = matrix.index.repeat(len(matrix.columns)).to_frame(index=False)
    keys["idx"] = np.tile(matrix.columns, len(matrix))
    keys["bout_id"] = matrix.to_numpy().ravel()
    actual = bouts.loc[keys["bout_id"]].drop(columns=["idx", "condition"]).reset_index(drop=True)
    reserved = set(keys.columns) | {"is_reference", "window_start_bin", "window_stop_bin"}
    if reserved.intersection(actual.columns):
        raise ValueError("Behavioral columns collide with assembly metadata names.")
    source = pd.concat([keys, actual], axis=1)
    references = bundle["references"].reindex(matrix.index)
    source["is_reference"] = (
        source["idx"].to_numpy() == np.repeat(references["reference_idx"].to_numpy(), len(matrix.columns)))
    reference_ids = np.repeat(references["reference_bout_id"].to_numpy(), len(matrix.columns))
    if not np.array_equal(source.loc[source["is_reference"], "bout_id"], reference_ids[source["is_reference"]]):
        raise ValueError("Reference flags disagree with selected source bouts.")
    source["window_start_bin"] = source["onset_bin"] + int(offsets[0])
    source["window_stop_bin"] = source["onset_bin"] + int(offsets[1])
    source.index.name = "source_row"
    return source


def assemble_pseudobout_counts(matrix, counts, neuron_axis, *, n_time_bins):
    """Concatenate validated source arrays; keep all categorical groups in one table.

    The three identity fields are ordinary columns. The RangeIndex is a row
    position; semantic identity is (condition, target_category, pseudo_bout_id).
    Each new spike_counts cell has shape (all_neurons, native_time_bins).
    """
    table = matrix.index.to_frame(index=False)
    dtype = counts.at[matrix.iloc[0, 0], "spike_counts"].dtype
    blocks = [(idx, np.flatnonzero(neuron_axis["idx"].eq(idx).to_numpy())) for idx in matrix.columns]
    arrays = []
    for _, row in matrix.iterrows():
        array = np.empty((len(neuron_axis), n_time_bins), dtype=dtype)
        for idx, columns in blocks:
            array[columns, :] = counts.at[row.at[idx], "spike_counts"]
        arrays.append(array)
    table.insert(1, "condition_name", table["condition"].map(CONDITIONS))
    table["spike_counts"] = arrays
    table.index.name = "pseudobout_row"
    return table


def load_pseudopopulation(output_dir, *, load_counts=False):
    """Checksum-verify saved output; return small metadata unless counts are requested."""
    if not isinstance(load_counts, (bool, np.bool_)):
        raise ValueError("load_counts must be boolean.")
    output_dir = Path(output_dir).resolve()
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["identity"]["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported pseudopopulation schema.")
    _verify_files(output_dir, manifest["output_sha256"], OUTPUT_FILES)
    paths = {name: output_dir / name for name in OUTPUT_FILES}
    parameters = json.loads(paths["parameters.json"].read_text(encoding="utf-8"))
    source = pd.read_pickle(paths["source_metadata.pkl"])
    axis = pd.read_pickle(paths["neuron_axis.pkl"])
    keys = source[ROW_NAMES].drop_duplicates().reset_index(drop=True)
    keys.index.name = "pseudobout_row"
    summary = keys.groupby(["condition", "target_category"], sort=False).size().rename("n_pseudobouts").to_frame()
    summary["n_sessions"] = axis["idx"].nunique()
    summary["n_neurons"] = len(axis)
    summary["n_time_bins"] = parameters["n_time_bins"]
    offsets = window_bin_offsets(parameters["window_s"], parameters["DT"])
    return dict(output_dir=output_dir, paths=paths, parameters=parameters, manifest=manifest,
                source_metadata=source, neuron_axis=axis, pseudobout_keys=keys, summary=summary,
                time_bin_starts_s=np.arange(offsets[0], offsets[1]) * parameters["DT"],
                pseudopopulation=pd.read_pickle(paths["pseudopopulation.pkl"]) if load_counts else None)


def build_pseudopopulation(*, matching_path, extraction_dir, bout_dir, load_counts=False):
    """Save one combined population under its matching realization, without fitting.

    The matching index must have been made with the exact selected extraction.
    All real-bout arrays are loaded once; output arrays are held while serializing
    directly to a pickle. For the current scope this is about 1.84 GB of source
    arrays plus 0.88 GB of assembled arrays, before overhead. The default result
    releases counts and returns paths/metadata. No reference table is added.
    """
    if not isinstance(load_counts, (bool, np.bool_)):
        raise ValueError("load_counts must be boolean.")
    matching_path, extraction_dir, bout_dir = (Path(p).resolve() for p in (matching_path, extraction_dir, bout_dir))
    tracked = {}
    def read(key, path, *, json_file=False):
        value, digest = _snapshot(path, json_file=json_file)
        tracked[key] = (path, digest)
        return value
    print("Validating matching index and exact extraction sources...")
    bundle = read("matching", matching_path)
    matching_manifest = read("matching_manifest", matching_path.parent / "manifest.json", json_file=True)
    if tracked["matching"][1] != matching_manifest["matching_sha256"]:
        raise ValueError("Matching index differs from its manifest.")
    bouts = read("movement_bouts", bout_dir / "movement_bouts.pkl")
    sessions = read("session_info", bout_dir / "session_info.pkl")
    bout_parameters = read("bout_parameters", bout_dir / "parameters.json", json_file=True)
    parameters = read("extraction_parameters", extraction_dir / "parameters.json", json_file=True)
    ids = read("neuron_ids", extraction_dir / "neuron_ids_by_session.pkl")
    excluded = read("excluded_bouts", extraction_dir / "excluded_bouts.pkl")
    sources = bundle["sources"]
    validate_bout_sources(bout_dir, parameters["source_sha256"])
    validate_bout_sources(bout_dir, {"movement_bouts.pkl": sources["movement_bouts"]["sha256"],
                                    "session_info.pkl": sources["session_info"]["sha256"]})
    for key in ["extraction_parameters", "neuron_ids", "excluded_bouts"]:
        if tracked[key][1] != sources[key]["sha256"]:
            raise ValueError(f"Matching source differs: {key}. Regenerate matching with this extraction.")
    if bout_parameters["DT"] != parameters["DT"]:
        raise ValueError("Bout and extraction DT differ.")
    offsets = _validate_metadata(bundle, bouts, sessions, ids, excluded, parameters)
    neural_path = extraction_dir / "neuronal_bouts.pkl"
    extraction_manifest_path = extraction_dir / "manifest.json"
    if extraction_manifest_path.is_file():
        extraction_manifest = read("extraction_manifest", extraction_manifest_path, json_file=True)
        _verify_files(extraction_dir, extraction_manifest["output_sha256"], EXTRACTION_FILES)
        count_sha = extraction_manifest["output_sha256"]["neuronal_bouts.pkl"]
    else:
        count_sha = sha256_file(neural_path)
    if count_sha != sources["neuronal_bouts"]["sha256"]:
        raise ValueError("Neural counts differ from the matching source. Regenerate matching with this extraction.")
    tracked["neuronal_bouts"] = (neural_path, count_sha)
    implementation = Path(__file__).resolve()
    tracked["implementation"] = (implementation, sha256_file(implementation))
    identity = dict(schema_version=SCHEMA_VERSION, source_sha256={k: v[1] for k, v in tracked.items()},
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()[:12]
    output_root = matching_path.parent / "neural_populations"
    output_dir = output_root / f"extracted_{parameters['window_s'][0]:g}_{parameters['window_s'][1]:g}__{digest}"
    # Metadata snapshots and checksum validation must describe the same file versions.
    for key, (path, expected) in tracked.items():
        if key != "neuronal_bouts" and sha256_file(path) != expected:
            raise ValueError(f"Source changed during validation: {key}.")
    if output_dir.exists():
        result = load_pseudopopulation(output_dir, load_counts=load_counts)
        if result["manifest"]["identity"] != identity:
            raise ValueError("Existing assembly identity differs; refusing to overwrite it.")
        result["reused"] = True
        return result
    print("Loading real-bout counts and checking matched arrays...")
    counts = pd.read_pickle(neural_path)
    matrix, axis = bundle["matching_index"], bundle["neuron_axis"].copy()
    n_time_bins = int(offsets[1]) - int(offsets[0])
    dtype = _validate_counts(counts, matrix, axis, n_time_bins, excluded)
    source = _source_metadata(bundle, bouts, offsets)
    for column in ["animal", "headstage", "session", "region", "feature_file"]:
        if column in sessions:
            axis[column] = axis["idx"].map(sessions[column])
    output_root.mkdir(parents=True, exist_ok=True)
    stage = output_root / f".population_stage_{uuid4().hex}"
    if stage.resolve().parent != output_root.resolve() or output_dir.resolve().parent != output_root.resolve():
        raise ValueError("Assembly path escaped the realization's output directory.")
    stage.mkdir()
    try:
        population = assemble_pseudobout_counts(matrix, counts, axis, n_time_bins=n_time_bins)
        del counts
        population.to_pickle(stage / "pseudopopulation.pkl", protocol=5)
        del population
        source.to_pickle(stage / "source_metadata.pkl", protocol=5)
        axis.to_pickle(stage / "neuron_axis.pkl", protocol=5)
        saved_parameters = dict(schema_version=SCHEMA_VERSION, configuration_id=digest,
            matching_path=str(matching_path), extraction_dir=str(extraction_dir), bout_dir=str(bout_dir),
            DT=parameters["DT"], window_s=parameters["window_s"], n_time_bins=n_time_bins,
            count_dtype=str(dtype), units="spike counts per original bin", array_axes=["neuron", "time_bin"],
            condition_names=CONDITIONS, row_key=ROW_NAMES, target_column=bundle["settings"]["target_column"],
            match_columns=bundle["settings"]["match_columns"], n_pseudobouts=len(matrix), n_neurons=len(axis),
            n_sessions=len(matrix.columns), k_per_category_condition=bundle["settings"]["k_per_category_condition"],
            seed=bundle["settings"]["seed"], headstage_policy="independent_saved_idx",
            created_at_utc=datetime.now(timezone.utc).isoformat())
        (stage / "parameters.json").write_text(json.dumps(saved_parameters, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for key, (path, expected) in tracked.items():
            if sha256_file(path) != expected:
                raise ValueError(f"Source changed during assembly: {key}.")
        manifest = dict(identity=identity, configuration_id=digest,
                        source_paths={key: str(path) for key, (path, _) in tracked.items()},
                        output_sha256={name: sha256_file(stage / name) for name in OUTPUT_FILES},
                        created_at_utc=saved_parameters["created_at_utc"])
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.rename(stage, output_dir)
    finally:
        if stage.exists():
            if stage.resolve().parent != output_root.resolve():
                raise ValueError("Refusing cleanup outside assembly output root.")
            shutil.rmtree(stage)
    result = load_pseudopopulation(output_dir, load_counts=load_counts)
    result["reused"] = False
    print(f"Saved {len(matrix)} pseudobouts x {len(axis)} neurons x {n_time_bins} bins: {output_dir}")
    return result
