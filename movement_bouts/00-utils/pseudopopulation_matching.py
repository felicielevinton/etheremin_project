"""Deterministic behavioral matching indices; no neural arrays are loaded here."""

import copy
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import platform
import re
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


SCHEMA_VERSION = 1
CONDITIONS = {0: "Tracking", 1: "Playback"}
ROW_NAMES = ["condition", "target_category", "pseudo_bout_id"]


def sha256_file(path):
    """Stream a fingerprint, including for large neural pickles, without unpickling."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def screen_neural_availability(bouts, sessions, extraction_parameters, excluded_bouts):
    """Use saved extraction metadata/bounds/exclusions, retaining original bout IDs.

    This is an availability screen, not an inspection of individual spike arrays.
    Neural assembly must also verify indexed arrays, shapes and neuron order.
    """
    if not bouts.index.is_unique or not sessions.index.is_unique or not excluded_bouts.index.is_unique:
        raise ValueError("Availability inputs need unique original indices.")
    if not bouts["idx"].isin(sessions.index).all():
        raise ValueError("Unknown bout session IDs.")
    if not excluded_bouts.index.isin(bouts.index).all():
        raise ValueError("Saved extraction exclusions refer to unknown bouts.")
    dt = float(extraction_parameters["DT"])
    window = np.asarray(extraction_parameters["window_s"], dtype=float)
    if not np.isfinite(dt) or dt <= 0 or window.shape != (2,) or not np.isfinite(window).all() or window[1] <= window[0]:
        raise ValueError("Invalid saved extraction interval or DT.")
    offsets = np.rint(window / dt).astype(int)
    if not np.allclose(offsets * dt, window, rtol=0, atol=1e-10):
        raise ValueError("Extraction window must align with saved DT.")
    if "n_time_bins" in extraction_parameters and extraction_parameters["n_time_bins"] != offsets[1] - offsets[0]:
        raise ValueError("Extraction bin count disagrees with interval/DT.")
    n_bins = bouts["idx"].map(sessions["n_bins"])
    if not np.isfinite(n_bins).all() or n_bins.le(0).any():
        raise ValueError("Session recording lengths must be finite and positive.")
    onset = pd.to_numeric(bouts["onset_bin"], errors="raise")
    valid_onset = np.isfinite(onset).fillna(False) & onset.eq(np.floor(onset))
    available = valid_onset & (onset + offsets[0]).ge(0) & (onset + offsets[1]).le(n_bins)
    in_scope = bouts["idx"].isin(extraction_parameters["session_indices"])
    reasons = pd.Series("available", index=bouts.index, name="availability_reason")
    reasons.loc[~available] = "outside_neural_bounds_or_invalid_onset"
    reasons.loc[~in_scope] = "session_not_in_saved_extraction"
    reasons.loc[bouts.index.isin(excluded_bouts.index)] = "saved_extraction_exclusion"
    return bouts.loc[reasons.eq("available")].copy(), reasons


def similarity_matrix(reference_values, candidate_values, sigmas):
    """Product of per-variable Gaussian similarities, with no acceptance cutoff."""
    reference = np.asarray(reference_values, dtype=float)
    candidate = np.asarray(candidate_values, dtype=float)
    scales = np.asarray(sigmas, dtype=float)
    if (reference.ndim != 2 or candidate.ndim != 2 or scales.ndim != 1
            or reference.shape[1] != len(scales) or candidate.shape[1] != len(scales)):
        raise ValueError("Reference, candidate and sigma axes disagree.")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all() or not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Matching values/scales must be finite; sigmas must be nonnegative.")
    difference = candidate[None, :, :] - reference[:, None, :]
    zero = scales == 0
    if np.any(difference[:, :, zero] != 0):
        raise ValueError("A zero-sigma variable must be constant across reference and candidates.")
    scaled = difference / np.where(zero, 1, scales)
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(-.5 * np.square(scaled)).prod(axis=2)


def build_matching_index(selection, *, seed=42, sources=None, extraction_parameters=None):
    """Build independent condition/category assignments on one fixed neuron axis.

    Each saved idx/headstage is independent by user choice; no cross-headstage
    event reconciliation is performed. Optimization maximizes SUM of similarities.
    """
    settings = copy.deepcopy(selection["settings"])
    if settings["tracking_playback_mode"] != "split":
        raise ValueError("The matching builder requires separate tracking/playback datasets.")
    if not settings["require_same_sessions_tracking_playback"]:
        raise ValueError("This builder requires the same sessions in tracking and playback.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    membership = selection["neuron_ids"]
    if set(membership) != {"Tracking", "Playback"} or not membership["Tracking"]:
        raise ValueError("No valid shared population; select at least one session.")
    indices = list(membership["Tracking"])
    if indices != list(membership["Playback"]) or membership["Tracking"] != membership["Playback"]:
        raise ValueError("Tracking/playback neuron IDs and session order must agree exactly.")
    bouts = selection["selected_bouts"].sort_index().copy()
    if not bouts.index.is_unique or bouts.index.hasnans:
        raise ValueError("Original bout IDs must be unique and nonmissing.")
    if not bouts["idx"].isin(indices).all() or not bouts["condition"].isin(CONDITIONS).all():
        raise ValueError("Selected bouts disagree with session/condition membership.")
    categories = list(selection["counts"].columns)
    if not bouts["target_category"].isin(categories).all():
        raise ValueError("Selected bouts have unknown target categories.")
    columns = list(settings["match_columns"])
    values = bouts[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Selected matching variables must be finite.")
    strata = pd.MultiIndex.from_product([CONDITIONS, categories, indices],
                                      names=["condition", "target_category", "idx"])
    counts = bouts.groupby(["condition", "target_category", "idx"]).size().reindex(strata, fill_value=0)
    threshold = int(selection["threshold"])
    if threshold < 1 or counts.lt(threshold).any():
        raise ValueError("Selected population no longer passes the requested threshold.")
    k = int(counts.min())
    sigmas = values.std(ddof=1)
    scales = pd.DataFrame({"sigma": sigmas, "zero_variance": sigmas.eq(0), "n_bouts": len(bouts)})
    if not np.isfinite(scales["sigma"]).all():
        raise ValueError("Cannot estimate finite sample standard deviations.")
    rng = np.random.default_rng(seed)
    rows, assignments, refs, quality_rows = [], [], [], []
    for condition in CONDITIONS:
        for category in categories:
            group = bouts.loc[bouts["condition"].eq(condition) & bouts["target_category"].eq(category)]
            group_counts = counts.loc[(condition, category)]
            minimum = group_counts.min()
            reference_idx = next(idx for idx in indices if group_counts.loc[idx] == minimum)
            pool = group.loc[group["idx"].eq(reference_idx)]
            positions = (np.sort(rng.choice(len(pool), size=k, replace=False))
                         if len(pool) > k else np.arange(k))
            reference = pool.iloc[positions]
            reference_values = reference[columns].to_numpy(dtype=float)
            block = pd.DataFrame(index=np.arange(k), columns=indices)
            for idx in indices:
                candidates = group.loc[group["idx"].eq(idx)]
                if idx == reference_idx:
                    chosen = reference  # Anchor bout identities occupy their own rows.
                else:
                    scores = similarity_matrix(reference_values, candidates[columns], sigmas)
                    reference_rows, candidate_columns = linear_sum_assignment(scores, maximize=True)
                    if not np.array_equal(reference_rows, np.arange(k)):
                        raise ValueError("Assignment failed to cover every reference.")
                    chosen = candidates.iloc[candidate_columns]
                block[idx] = chosen.index.to_numpy()
                differences = chosen[columns].to_numpy(dtype=float) - reference_values
                normalized = differences / np.where(sigmas.to_numpy() == 0, 1, sigmas.to_numpy())
                with np.errstate(over="ignore", under="ignore"):
                    variable_scores = np.exp(-.5 * normalized ** 2)
                total = variable_scores.prod(axis=1)
                for row_number, (bout_id, ref_id) in enumerate(zip(chosen.index, reference.index)):
                    item = dict(condition=condition, target_category=category, pseudo_bout_id=row_number,
                                idx=idx, bout_id=bout_id, reference_idx=reference_idx,
                                reference_bout_id=ref_id, is_reference=idx == reference_idx,
                                similarity=float(total[row_number]))
                    for j, column in enumerate(columns):
                        item.update({f"value__{column}": float(chosen.iloc[row_number][column]),
                                     f"reference__{column}": float(reference_values[row_number, j]),
                                     f"difference__{column}": float(differences[row_number, j]),
                                     f"standardized_difference__{column}": float(normalized[row_number, j]),
                                     f"similarity__{column}": float(variable_scores[row_number, j])})
                    quality_rows.append(item)
            for row_number, bout_id in enumerate(reference.index):
                key = (condition, category, row_number)
                rows.append(key)
                assignments.append(block.loc[row_number].tolist())
                item = dict(condition=condition, target_category=category, pseudo_bout_id=row_number,
                            reference_idx=reference_idx, reference_bout_id=bout_id,
                            reference_pool_size=len(pool))
                item.update({column: float(reference.iloc[row_number][column]) for column in columns})
                refs.append(item)
    index = pd.MultiIndex.from_tuples(rows, names=ROW_NAMES)
    matching = pd.DataFrame(assignments, index=index, columns=pd.Index(indices, name="idx"))
    quality = pd.DataFrame(quality_rows).set_index([*ROW_NAMES, "idx"]).sort_index()
    references = pd.DataFrame(refs).set_index(ROW_NAMES).reindex(index)
    session_rows = selection["sessions"].xs("Tracking").loc[indices].copy()
    axis = pd.DataFrame([dict(idx=idx, neuron_id=neuron_id, neuron_within_session=j)
                         for idx in indices for j, neuron_id in enumerate(membership["Tracking"][idx])])
    axis.index.name = "neuron_column"
    settings.update(dict(threshold=threshold, k_per_category_condition=k,
                         condition_categories=CONDITIONS, session_order=indices,
                         headstage_policy="independent_saved_idx", reuse=False,
                         scale_rule="sample_std_ddof1_all_retained_eligible_bouts_shared_conditions",
                         similarity="product(exp(-0.5 * ((candidate-reference)/sigma)**2))",
                         objective="maximize_sum_of_similarities", acceptance_cutoff=None,
                         reference_rule="smallest_pool_then_saved_session_order",
                         candidate_order="original_bout_id_ascending", seed=int(seed)))
    snapshot = {name: copy.deepcopy(selection[name]) for name in
                ["threshold", "settings", "sessions", "counts", "summary", "neuron_ids"]}
    snapshot["candidate_bout_ids"] = bouts.index.copy()
    bundle = dict(schema_version=SCHEMA_VERSION, settings=settings, matching_index=matching,
                  references=references, quality=quality, scales=scales, candidate_counts=counts,
                  neuron_axis=axis, session_metadata=session_rows, selection=snapshot,
                  sources=copy.deepcopy(sources or {}), extraction_parameters=copy.deepcopy(extraction_parameters),
                  software={"python": platform.python_version(), **{name: version(name) for name in ["numpy", "pandas", "scipy"]}})
    validate_matching_index(bundle, bouts)
    return bundle


def validate_matching_index(bundle, eligible_bouts):
    """Verify category/condition/source IDs, no reuse, references and fixed axes."""
    matrix, quality = bundle["matching_index"], bundle["quality"]
    k = bundle["settings"]["k_per_category_condition"]
    if matrix.index.names != ROW_NAMES or not matrix.index.is_unique or not matrix.columns.is_unique or matrix.isna().any().any():
        raise ValueError("Matching index axes must be complete and unique.")
    ids = matrix.to_numpy().ravel()
    if not pd.Index(ids).is_unique:
        raise ValueError("A real bout is reused across pseudobouts/session entries.")
    if not pd.Index(ids).isin(eligible_bouts.index).all():
        raise ValueError("Matching index contains unavailable original bout IDs.")
    expected_rows = pd.MultiIndex.from_product(
        [CONDITIONS, bundle["selection"]["counts"].columns, range(k)], names=ROW_NAMES)
    if not matrix.index.equals(expected_rows):
        raise ValueError("Every condition/category must have exactly K ordered rows.")
    if matrix.columns.tolist() != bundle["settings"]["session_order"]:
        raise ValueError("Session columns differ from the declared shared population.")
    expected_axis = [(idx, neuron) for idx in matrix.columns
                     for neuron in bundle["selection"]["neuron_ids"]["Tracking"][idx]]
    if list(bundle["neuron_axis"][["idx", "neuron_id"]].itertuples(index=False, name=None)) != expected_axis:
        raise ValueError("Neuron axis differs from original neuron membership/order.")
    expected_quality = []
    for key, row in matrix.iterrows():
        condition, category, _ = key
        actual = eligible_bouts.loc[row.to_numpy()]
        if (actual["idx"].tolist() != matrix.columns.tolist()
                or not actual["condition"].eq(condition).all()
                or not actual["target_category"].eq(category).all()):
            raise ValueError("Selected bout labels/session membership do not match index rows.")
        ref = bundle["references"].loc[key]
        if row.loc[ref["reference_idx"]] != ref["reference_bout_id"]:
            raise ValueError("Reference bout does not occupy its own assigned row.")
        for idx, bout_id in row.items():
            qkey = (*key, idx)
            expected_quality.append(qkey)
            if qkey not in quality.index or quality.loc[qkey, "bout_id"] != bout_id:
                raise ValueError("Quality rows disagree with selected original bout IDs.")
    if len(quality) != len(expected_quality) or not quality.index.is_unique:
        raise ValueError("Quality table must contain exactly one row per selected bout.")
    scores = quality["similarity"].to_numpy()
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Similarity scores must be finite and in [0,1].")
    return True


def summarize_matching_quality(bundle):
    """Keep the anchor's perfect scores separate from other entries' scores."""
    return bundle["quality"].reset_index().groupby(
        ["condition", "target_category", "is_reference"], sort=False).agg(
            n_pairs=("similarity", "size"), mean_similarity=("similarity", "mean"),
            median_similarity=("similarity", "median"),
            p05_similarity=("similarity", lambda x: x.quantile(.05)),
            min_similarity=("similarity", "min"))


def plot_matching_diagnostics(bundle):
    import matplotlib.pyplot as plt

    quality = bundle["quality"].reset_index()
    categories = list(bundle["selection"]["counts"].columns)
    fig, axes = plt.subplots(2, len(categories), squeeze=False, sharex=True, sharey=True,
                             figsize=(4.5 * len(categories), 6), layout="constrained")
    for row, (condition, name) in enumerate(CONDITIONS.items()):
        for column, category in enumerate(categories):
            ax = axes[row, column]
            q = quality.loc[quality["condition"].eq(condition) & quality["target_category"].eq(category) & ~quality["is_reference"]]
            if q.empty:
                ax.text(.5, .5, "Reference entry only", transform=ax.transAxes, ha="center")
            else:
                ax.hist(q["similarity"], bins=np.linspace(0, 1, 26), color="red" if condition == 0 else "black", alpha=.7)
                ax.axvline(q["similarity"].median(), color=".4", linestyle="--")
            ax.set(title=f"{name} | {category}", xlabel="Similarity (reference entry excluded)", ylabel="Number of assigned bouts")
    fig.suptitle("Assignment quality; low scores are retained")
    figures = {"similarity": fig}
    variables = bundle["settings"]["match_columns"]
    if variables:
        fig2, axes2 = plt.subplots(1, len(variables), squeeze=False, figsize=(5 * len(variables), 4), layout="constrained")
        for ax, variable in zip(axes2.flat, variables):
            arrays, labels = [], []
            for condition, name in CONDITIONS.items():
                for category in categories:
                    q = quality.loc[quality["condition"].eq(condition) & quality["target_category"].eq(category) & ~quality["is_reference"]]
                    arrays.append(q[f"standardized_difference__{variable}"].to_numpy())
                    labels.append(f"{name}\n{category}")
            ax.boxplot(arrays, tick_labels=labels, showfliers=False)
            ax.axhline(0, color=".5", linewidth=1)
            ax.set(title=variable, ylabel="(Assigned - reference) / shared SD")
            ax.tick_params(axis="x", labelrotation=25)
        fig2.suptitle("Signed mismatches (boxplot outliers omitted from display only)")
        figures["standardized_mismatch"] = fig2
    return figures


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, pd.Index, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return "inf" if value > 0 else "-inf" if value < 0 else "nan"
    if isinstance(value, Path):
        return str(value)
    return value


def _assert_same_content(left, right):
    """Compare logical contents, independent of pickle object-sharing/cache details."""
    if isinstance(left, pd.DataFrame):
        pd.testing.assert_frame_equal(left, right, check_exact=True)
    elif isinstance(left, pd.Series):
        pd.testing.assert_series_equal(left, right, check_exact=True)
    elif isinstance(left, pd.Index):
        pd.testing.assert_index_equal(left, right, exact=True)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise ValueError("Dictionary fields differ.")
        for key in left:
            _assert_same_content(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        if not isinstance(right, type(left)) or len(left) != len(right):
            raise ValueError("Sequence fields differ.")
        for a, b in zip(left, right):
            _assert_same_content(a, b)
    elif isinstance(left, float) and np.isnan(left):
        if not isinstance(right, float) or not np.isnan(right):
            raise ValueError("Missing scalar differs.")
    elif left != right:
        raise ValueError("Scalar fields differ.")


def save_matching_run(bundle, output_root, *, figures=None):
    """Publish immutable indices/diagnostics; reuse a logically identical realization."""
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    settings = {key: value for key, value in bundle["settings"].items() if key != "seed"}
    identity = _jsonable(dict(schema_version=SCHEMA_VERSION, settings=settings,
                             sources=bundle["sources"], software=bundle["software"],
                             scales=bundle["scales"].reset_index().to_dict("records"),
                             candidate_bout_ids=bundle["selection"]["candidate_bout_ids"],
                             neuron_axis=bundle["neuron_axis"].to_dict("records")))
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", str(settings["target_column"]) + "__match-" + "-".join(settings["match_columns"]))[:85]
    run_dir = output_root / f"{slug}__min{settings['threshold']}__k{settings['k_per_category_condition']}__{digest}"
    if not run_dir.resolve().is_relative_to(output_root):
        raise ValueError("Output path escaped the requested run root.")
    selection_bytes = pickle.dumps(bundle["selection"], protocol=5)
    selection_sha = hashlib.sha256(selection_bytes).hexdigest()
    manifest_path = run_dir / "manifest.json"
    if run_dir.exists():
        if not manifest_path.is_file():
            raise ValueError("Incomplete existing run; refusing to overwrite it.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["identity"] != identity or sha256_file(run_dir / "selection.pkl") != manifest["selection_sha256"]:
            raise ValueError("Existing run differs or is corrupt; refusing to overwrite it.")
        try:
            _assert_same_content(pd.read_pickle(run_dir / "selection.pkl"), bundle["selection"])
        except (AssertionError, ValueError, TypeError) as error:
            raise ValueError("Existing selection differs; refusing to overwrite it.") from error
    else:
        run_dir.mkdir()
        (run_dir / "selection.pkl").write_bytes(selection_bytes)
        manifest = dict(identity=identity, configuration_id=digest, selection_sha256=selection_sha,
                        created_at_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    realization_root = run_dir / "realizations"
    realization_root.mkdir(exist_ok=True)
    destination = realization_root / f"seed_{bundle['settings']['seed']}"
    if not destination.resolve().is_relative_to(output_root):
        raise ValueError("Realization path escaped the requested run root.")
    payload = pickle.dumps(bundle, protocol=5)
    payload_sha = hashlib.sha256(payload).hexdigest()
    if destination.exists():
        previous = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if sha256_file(destination / "matching.pkl") != previous["matching_sha256"]:
            raise ValueError("Existing realization differs or is corrupt; refusing to overwrite it.")
        try:
            _assert_same_content(pd.read_pickle(destination / "matching.pkl"), bundle)
        except (AssertionError, ValueError, TypeError) as error:
            raise ValueError("Existing realization differs; refusing to overwrite it.") from error
        for filename, expected in previous["diagnostic_sha256"].items():
            if sha256_file(destination / filename) != expected:
                raise ValueError("Existing diagnostic file changed; refusing to overwrite it.")
        return destination / "matching.pkl"
    stage = realization_root / f".matching_stage_{uuid4().hex}"
    if not stage.resolve().is_relative_to(output_root):
        raise ValueError("Staging path escaped the requested run root.")
    stage.mkdir()
    try:
        (stage / "matching.pkl").write_bytes(payload)
        diagnostics = {}
        for name, figure in (figures or {}).items():
            if not re.fullmatch(r"[a-z_]+", name):
                raise ValueError("Diagnostic names must be plain lowercase identifiers.")
            path = stage / f"{name}.png"
            figure.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
            diagnostics[path.name] = sha256_file(path)
        realization_manifest = dict(configuration_id=digest, seed=bundle["settings"]["seed"],
                                    matching_sha256=payload_sha, diagnostic_sha256=diagnostics,
                                    reference_records=_jsonable(bundle["references"].reset_index().to_dict("records")),
                                    created_at_utc=datetime.now(timezone.utc).isoformat())
        (stage / "manifest.json").write_text(json.dumps(realization_manifest, indent=2, allow_nan=False), encoding="utf-8")
        os.rename(stage, destination)
    finally:
        if stage.exists():
            if stage.resolve().parent != realization_root.resolve():
                raise ValueError("Refusing cleanup outside the realization directory.")
            shutil.rmtree(stage)
    return destination / "matching.pkl"
