"""Reusable raw-count extraction around saved movement onsets.

No binning, smoothing, baseline subtraction, matching or model fitting occurs here.
The saved table format is compatible with the existing real-bout extraction format.
"""

from datetime import datetime, timezone
import hashlib
import io
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import platform
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd


SCHEMA_VERSION = 1
OUTPUT_FILES = ("neuronal_bouts.pkl", "neuron_ids_by_session.pkl", "excluded_bouts.pkl",
                "session_summary.pkl", "parameters.json")


def window_bin_offsets(window_s, dt, name="window_s"):
    """Return exact native-bin offsets for any finite, increasing interval."""
    if isinstance(dt, (bool, np.bool_)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite.")
    edges = np.asarray(window_s, dtype=float)
    if edges.shape != (2,) or not np.isfinite(edges).all() or edges[0] >= edges[1]:
        raise ValueError(f"{name} must contain two finite increasing bounds.")
    bins = edges / dt
    if not np.isfinite(bins).all() or (np.abs(bins) >= np.iinfo(np.int64).max).any():
        raise ValueError(f"{name} offsets are outside the supported bin range.")
    offsets = np.rint(bins).astype(np.int64)
    if not np.allclose(offsets * dt, edges, rtol=0, atol=1e-10):
        raise ValueError(f"{name} must align to the original time bins.")
    if offsets[0] >= offsets[1]:
        raise ValueError(f"{name} must span at least one original bin.")
    if int(offsets[1]) - int(offsets[0]) > np.iinfo(np.intp).max // np.dtype(float).itemsize:
        raise ValueError(f"{name} has too many time bins for an explicit time axis.")
    return offsets


def extract_session_bout_counts(neural_data, session_bouts, *, dt, window_s):
    """Copy complete half-open (neurons x time) windows, preserving dtype and IDs.

    Exclusion reasons prioritize invalid onset, recording onset bounds, window
    start and then window end. No padded or shortened arrays are returned.
    """
    offsets = window_bin_offsets(window_s, dt)
    if neural_data.ndim != 2:
        raise ValueError("Neural data must have shape (neurons, time bins).")
    if not session_bouts.index.is_unique or session_bouts.index.hasnans:
        raise ValueError("Movement-bout indices must be unique and nonmissing.")
    onsets = pd.to_numeric(session_bouts["onset_bin"], errors="raise").to_numpy(dtype=float, na_value=np.nan)
    integral = np.isfinite(onsets) & (onsets == np.floor(onsets))
    recorded = integral & (onsets >= 0) & (onsets < neural_data.shape[1])
    # Cast only validated recorded onsets, never truncate fractional/missing values.
    onset_bins = np.zeros(len(onsets), dtype=np.int64)
    onset_bins[recorded] = onsets[recorded].astype(np.int64)
    # Compare before addition: distant offsets must not wrap int64 endpoints.
    before_recording = int(offsets[0]) < -onset_bins
    after_recording = int(offsets[1]) > neural_data.shape[1] - onset_bins
    valid = recorded & ~before_recording & ~after_recording
    reasons = np.full(len(onsets), "Movement onset is outside recording", dtype=object)
    reasons[~integral] = "Movement onset is not a finite integer"
    reasons[recorded & before_recording] = "Extraction window starts before recording"
    reasons[recorded & ~before_recording & after_recording] = "Extraction window ends after recording"
    starts = onset_bins[valid] + int(offsets[0])
    stops = onset_bins[valid] + int(offsets[1])
    neuronal = pd.DataFrame({"spike_counts": [
        neural_data[:, start:stop].copy() for start, stop in zip(starts, stops)
    ]}, index=session_bouts.index[valid])
    excluded = pd.DataFrame({"exclusion_reason": reasons[~valid]}, index=session_bouts.index[~valid])
    return neuronal, excluded


def _collection_paths(data_dir, feature_file):
    if not isinstance(feature_file, str) or Path(feature_file).name != feature_file or not feature_file.endswith("_feature_ss"):
        raise ValueError("feature_file must be a basename ending in _feature_ss.")
    prefix = feature_file.removesuffix("_feature_ss")
    return Path(data_dir) / f"{prefix}_data_ss", Path(data_dir) / f"{prefix}_neuron_idx_ss"


def extract_bout_collections(data_dir, movement_bouts, session_info, *, dt, window_s):
    """In-memory collection loader shared by the public API and legacy wrappers.

    Loads one original collection at a time; retains extracted windows only. A
    monolithic output table still holds all selected extracted windows in memory.
    session_info may be a subset; bout/session output ordering follows saved inputs.
    """
    window_bin_offsets(window_s, dt)
    if not movement_bouts.index.is_unique or not session_info.index.is_unique:
        raise ValueError("Bout and session indices must be unique.")
    if movement_bouts.index.hasnans or session_info.index.hasnans:
        raise ValueError("Bout and session indices must be nonmissing.")
    for column in ["feature_file", "session", "n_bins"]:
        if column not in session_info or session_info[column].isna().any():
            raise ValueError(f"Session metadata needs nonmissing {column}.")
    bout_tables, exclusion_tables, ids_by_session = [], [], {}
    for feature_file, sessions in session_info.groupby("feature_file", sort=False):
        neural_path, ids_path = _collection_paths(data_dir, feature_file)
        with neural_path.open("rb") as stream:
            collection = pickle.load(stream)
        with ids_path.open("rb") as stream:
            id_collection = pickle.load(stream)
        for idx, info in sessions.iterrows():
            source_session = info["session"]
            if not np.isfinite(source_session) or source_session < 0 or int(source_session) != source_session:
                raise ValueError(f"Invalid collection session number for idx={idx}.")
            source_session = int(source_session)
            if source_session >= len(collection) or source_session >= len(id_collection):
                raise ValueError(f"Collection session is unavailable for idx={idx}.")
            neural = collection[source_session]
            neuron_ids = list(id_collection[source_session])
            if not pd.Index(neuron_ids).is_unique or pd.Index(neuron_ids).hasnans:
                raise ValueError(f"Neuron IDs must be unique and nonmissing for idx={idx}.")
            if not np.isfinite(info["n_bins"]) or int(info["n_bins"]) != info["n_bins"] or info["n_bins"] <= 0:
                raise ValueError(f"Invalid recording length for idx={idx}.")
            if neural.shape != (len(neuron_ids), int(info["n_bins"])):
                raise ValueError(f"Neural dimensions do not match session_info for idx={idx}.")
            selected = movement_bouts.loc[movement_bouts["idx"].eq(idx)]
            neuronal, excluded = extract_session_bout_counts(neural, selected, dt=dt, window_s=window_s)
            bout_tables.append(neuronal)
            exclusion_tables.append(excluded)
            ids_by_session[idx] = neuron_ids
        del neural, collection, id_collection
        print(f"{neural_path.name}: extracted {len(sessions)} sessions")
    neuronal = pd.concat(bout_tables) if bout_tables else pd.DataFrame(columns=["spike_counts"])
    excluded = pd.concat(exclusion_tables) if exclusion_tables else pd.DataFrame(columns=["exclusion_reason"])
    neuronal = neuronal.reindex(movement_bouts.index[movement_bouts.index.isin(neuronal.index)])
    excluded = excluded.reindex(movement_bouts.index[movement_bouts.index.isin(excluded.index)])
    ids = pd.DataFrame({"neuron_ids": pd.Series(ids_by_session, dtype=object)}).reindex(session_info.index)
    return neuronal, ids, excluded


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _result(output_dir, manifest, *, load_counts, reused, tables=None):
    paths = {name: output_dir / name for name in OUTPUT_FILES}
    parameters = json.loads(paths["parameters.json"].read_text(encoding="utf-8"))
    tables = {} if tables is None else tables
    def table(name):
        return tables[name] if name in tables else pd.read_pickle(paths[name])
    offsets = window_bin_offsets(parameters["window_s"], parameters["DT"])
    return dict(output_dir=output_dir, paths=paths, parameters=parameters, manifest=manifest,
                reused=reused, summary=table("session_summary.pkl"),
                neuron_ids_by_session=table("neuron_ids_by_session.pkl"),
                excluded_bouts=table("excluded_bouts.pkl"),
                neuronal_bouts=table("neuronal_bouts.pkl") if load_counts else None,
                time_bin_starts_s=np.arange(offsets[0], offsets[1]) * parameters["DT"])


def extract_bout_neural_activity(*, data_dir, bout_dir, output_root,
                                 window_s=(-1.2, 1.2), session_indices=None,
                                 load_counts=False):
    """Extract and save reusable raw counts; return lightweight metadata by default.

    DT and the available recording scope come from the saved bout/session tables.
    Each idx/headstage is independent. Counts preserve native dtype and resolution;
    no behavioral-target filtering or source-bout redefinition is performed.

    Outputs: neuronal_bouts.pkl, neuron_ids_by_session.pkl, excluded_bouts.pkl,
    session_summary.pkl, parameters.json and a checksummed manifest.json under
    extracted_<start>_<stop>_<digest>/. Existing verified output is reused; corrupt
    or incomplete output is never overwritten. Source/output fingerprints stream
    in chunks. Counts are only unpickled on reuse if load_counts=True.

    Memory: the compatible monolithic table retains all extracted arrays while
    building. One recording collection is loaded at a time and tables are written
    directly to files, not serialized to a second full bytes buffer. For the current
    full 480-bin scope, source + output arrays may peak near 3.5 GB before overhead.
    load_counts=False releases the count table after saving; True returns it without
    rereading a newly created extraction.
    """
    if not isinstance(load_counts, (bool, np.bool_)):
        raise ValueError("load_counts must be boolean.")
    data_dir, bout_dir, output_root = (Path(p).resolve() for p in (data_dir, bout_dir, output_root))
    inputs = {name: bout_dir / name for name in ["movement_bouts.pkl", "session_info.pkl", "parameters.json"]}
    # Hash and deserialize the same metadata snapshot, even during atomic replacement.
    snapshots = {name: path.read_bytes() for name, path in inputs.items()}
    metadata_hashes = {name: hashlib.sha256(value).hexdigest() for name, value in snapshots.items()}
    bouts = pd.read_pickle(io.BytesIO(snapshots["movement_bouts.pkl"]))
    sessions = pd.read_pickle(io.BytesIO(snapshots["session_info.pkl"]))
    bout_parameters = json.loads(snapshots["parameters.json"].decode("utf-8"))
    del snapshots
    dt = bout_parameters["DT"]
    offsets = window_bin_offsets(window_s, dt)
    if not bouts.index.is_unique or bouts.index.hasnans or not sessions.index.is_unique or sessions.index.hasnans:
        raise ValueError("Source bout/session indices must be unique and nonmissing.")
    if not bouts["idx"].isin(sessions.index).all():
        raise ValueError("Movement bouts reference unknown session IDs.")
    indices = sessions.index
    if session_indices is not None:
        requested = pd.Index(session_indices)
        if requested.empty or not requested.is_unique or not requested.isin(indices).all():
            raise ValueError("session_indices must be nonempty, unique saved IDs.")
        indices = indices[indices.isin(requested)]
    if indices.empty:
        raise ValueError("Select at least one saved session.")
    sessions = sessions.loc[indices].copy()
    n_time_bins = int(offsets[1]) - int(offsets[0])
    if n_time_bins > sessions["n_bins"].max():
        raise ValueError("Window is longer than every selected recording; no complete window can fit.")
    selected_bouts = bouts.loc[bouts["idx"].isin(indices)]
    sources = dict(inputs)
    for feature_file in sessions["feature_file"].drop_duplicates():
        neural_path, ids_path = _collection_paths(data_dir, feature_file)
        sources[f"recordings/{neural_path.name}"] = neural_path
        sources[f"recordings/{ids_path.name}"] = ids_path
    sources["implementation/neural_extraction.py"] = Path(__file__).resolve()
    print(f"Fingerprinting {len(sources)} source files (streamed; no raw arrays retained)...")
    source_hashes = dict(metadata_hashes)
    source_hashes.update({name: _sha256_file(path) for name, path in sources.items() if name not in inputs})
    for name, path in inputs.items():
        if _sha256_file(path) != metadata_hashes[name]:
            raise ValueError(f"Source changed while reading metadata: {name}.")
    canonical_window = (offsets * dt).tolist()
    identity = dict(schema_version=SCHEMA_VERSION, window_s=canonical_window, DT=dt,
                    session_indices=indices.tolist(), source_sha256=source_hashes,
                    raw_counts=True, headstage_policy="independent_saved_idx",
                    python=platform.python_version(), numpy=version("numpy"), pandas=version("pandas"))
    encoded = json.dumps(identity, sort_keys=True, allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    output_dir = output_root / f"extracted_{canonical_window[0]:g}_{canonical_window[1]:g}_{digest}"
    if output_dir.exists():
        manifest_path = output_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError("Incomplete existing extraction; refusing to overwrite it.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["identity"] != identity or set(manifest["output_sha256"]) != set(OUTPUT_FILES):
            raise ValueError("Existing extraction metadata differs; refusing to overwrite it.")
        for name, expected in manifest["output_sha256"].items():
            if not (output_dir / name).is_file() or _sha256_file(output_dir / name) != expected:
                raise ValueError(f"Corrupt extraction file {name}; refusing to overwrite it.")
        return _result(output_dir, manifest, load_counts=load_counts, reused=True)
    output_root.mkdir(parents=True, exist_ok=True)
    stage = output_root / f".extraction_stage_{uuid4().hex}"
    if not stage.resolve().is_relative_to(output_root) or not output_dir.resolve().is_relative_to(output_root):
        raise ValueError("Extraction output escaped the requested output root.")
    stage.mkdir()
    try:
        neuronal, ids, excluded = extract_bout_collections(
            data_dir, selected_bouts, sessions, dt=dt, window_s=canonical_window)
        summary = sessions.copy()
        summary["n_bouts_requested"] = selected_bouts.groupby("idx").size().reindex(indices, fill_value=0)
        kept_idx = selected_bouts.loc[neuronal.index, "idx"]
        summary["n_bouts_extracted"] = kept_idx.value_counts().reindex(indices, fill_value=0)
        summary["n_bouts_excluded"] = summary["n_bouts_requested"] - summary["n_bouts_extracted"]
        summary["n_neurons"] = ids["neuron_ids"].map(len)
        parameters = dict(schema_version=SCHEMA_VERSION, configuration_id=digest, DT=dt,
                          window_s=canonical_window, n_time_bins=n_time_bins,
                          onset_included=bool(offsets[0] <= 0 < offsets[1]),
                          units="spike counts per original bin", session_indices=indices.tolist(),
                          source_directory=str(bout_dir),
                          source_sha256={name: source_hashes[name] for name in ["movement_bouts.pkl", "session_info.pkl"]},
                          bout_detection_parameters=bout_parameters,
                          headstage_policy="independent_saved_idx", complete_windows_only=True,
                          saved_at_utc=datetime.now(timezone.utc).isoformat())
        tables = {"neuronal_bouts.pkl": neuronal, "neuron_ids_by_session.pkl": ids,
                  "excluded_bouts.pkl": excluded, "session_summary.pkl": summary}
        for name, table in tables.items():
            table.to_pickle(stage / name, protocol=5)
        (stage / "parameters.json").write_text(json.dumps(parameters, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # A concurrent source change must not publish an extraction under stale fingerprints.
        for name, path in sources.items():
            if _sha256_file(path) != source_hashes[name]:
                raise ValueError(f"Source changed during extraction: {name}.")
        manifest = dict(identity=identity, configuration_id=digest,
                        source_paths={name: str(path) for name, path in sources.items()},
                        output_sha256={name: _sha256_file(stage / name) for name in OUTPUT_FILES},
                        created_at_utc=parameters["saved_at_utc"])
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.rename(stage, output_dir)
        print(f"Saved {len(neuronal):,} bouts; excluded {len(excluded):,}: {output_dir}")
        return _result(output_dir, manifest, load_counts=load_counts, reused=False, tables=tables)
    finally:
        if stage.exists():
            if stage.resolve().parent != output_root:
                raise ValueError("Refusing cleanup outside extraction output root.")
            shutil.rmtree(stage)


def plot_extraction_summary(result):
    """Plot coverage/exclusion counts from metadata only; does not load counts."""
    import matplotlib.pyplot as plt

    summary = result["summary"]
    x = np.arange(len(summary))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    axes[0].bar(x, summary["n_bouts_extracted"], label="Extracted", color="slateblue")
    axes[0].bar(x, summary["n_bouts_excluded"], bottom=summary["n_bouts_extracted"],
                label="Excluded", color=".65")
    axes[0].set(xlabel="Original session entry idx", ylabel="Bouts", title="Complete-window coverage")
    if len(summary) <= 25:
        axes[0].set_xticks(x, [str(idx) for idx in summary.index], rotation=60)
    else:
        ticks = np.unique(np.linspace(0, len(summary) - 1, 10).astype(int))
        axes[0].set_xticks(ticks, [str(summary.index[i]) for i in ticks], rotation=60)
    axes[0].legend()
    reasons = result["excluded_bouts"]["exclusion_reason"].value_counts()
    if reasons.empty:
        axes[1].text(.5, .5, "No excluded bouts", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_xticks([])
    else:
        axes[1].barh(reasons.index, reasons.values, color=".65")
    axes[1].set(title="Exclusion reasons", xlabel="Bouts")
    fig.suptitle(f"Raw counts | window {result['parameters']['window_s']} s | DT {result['parameters']['DT']:g} s")
    return fig, axes
