"""Fixed-width population observations, shared latent fits and reusable views."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd

from neural_extraction import window_bin_offsets
from pseudopopulation_matching import CONDITIONS, ROW_NAMES, sha256_file


OBSERVATION_KEY = [*ROW_NAMES, "bin_start_s"]
DIRECTION_COLORS = {"Left": "blue", "Right": "red"}


def prepare_population_windows(population, *, parameters, neuron_axis, bin_width_s=.1,
                               baseline_window_s=(-1., -.7), bout_metadata=None):
    """Bin the entire extraction once; keep time selection separate from bin width.

    The onset-anchored grid contains complete half-open bins; partial extraction
    edges are unused for analysis and reported in settings. Baseline subtraction
    uses each pseudobout/neuron's own original counts; the optional baseline is
    pre-onset and inside extraction, independent of the later fitting interval.
    No smoothing, scaling, fitting or averaging across pseudobouts occurs here.
    """
    if population.empty or population.duplicated(ROW_NAMES).any():
        raise ValueError("Population needs unique full pseudobout keys.")
    dt = parameters["DT"]
    edges = window_bin_offsets(parameters["window_s"], dt)
    width = int(window_bin_offsets((0, bin_width_s), dt)[1])
    # Integer ceil/floor handles negative offsets without floating-point rounding.
    first = ((int(edges[0]) + width - 1) // width) * width
    last = (int(edges[1]) // width) * width
    if last - first < width:
        raise ValueError("No complete onset-anchored analysis bin fits inside the extraction.")
    n_native = int(edges[1]) - int(edges[0])
    if n_native != parameters["n_time_bins"]:
        raise ValueError("Saved time-bin count disagrees with DT/window.")
    n_neurons, n_bouts = len(neuron_axis), len(population)
    if n_neurons < 1 or n_neurons != parameters["n_neurons"]:
        raise ValueError("Neuron axis and saved array dimensions disagree.")
    if not neuron_axis.index.equals(pd.RangeIndex(n_neurons, name="neuron_column")):
        raise ValueError("Neuron axis must retain its consecutive saved column order.")
    baseline_edges = None
    if baseline_window_s is not None:
        baseline_edges = window_bin_offsets(baseline_window_s, dt, "baseline_window_s")
        if baseline_edges[0] < edges[0] or baseline_edges[1] > min(edges[1], 0):
            raise ValueError("Baseline must be pre-onset and inside extraction.")
    n_windows = (last - first) // width
    start_offset, stop_offset = first - int(edges[0]), last - int(edges[0])
    bin_edges = np.round(np.arange(first, last + 1, width) * dt, 12)
    raw = np.empty((n_bouts * n_windows, n_neurons))
    baselines = np.empty((n_bouts, n_neurons)) if baseline_edges is not None else None
    for i, counts in enumerate(population["spike_counts"]):
        if (not isinstance(counts, np.ndarray) or counts.shape != (n_neurons, n_native)
                or counts.dtype.kind not in "biuf" or not np.isfinite(counts).all() or (counts < 0).any()):
            raise ValueError("Invalid count array or dimensions in the saved population.")
        analysis_counts = counts[:, start_offset:stop_offset]
        raw[i*n_windows:(i+1)*n_windows] = analysis_counts.reshape(n_neurons, n_windows, width).sum(axis=-1).T / bin_width_s
        if baseline_edges is not None:
            start, stop = baseline_edges - edges[0]
            baselines[i] = counts[:, start:stop].sum(axis=-1) / ((stop - start) * dt)
    labels = population.drop(columns="spike_counts").reset_index(drop=True).copy()
    if bout_metadata is not None:
        if bout_metadata.duplicated(ROW_NAMES).any():
            raise ValueError("Bout metadata needs unique full keys.")
        labels = labels.merge(bout_metadata, on=ROW_NAMES, how="left", validate="one_to_one", indicator=True)
        if not labels.pop("_merge").eq("both").all():
            raise ValueError("Every pseudobout needs its requested metadata.")
    labels = labels.iloc[np.repeat(np.arange(n_bouts), n_windows)].reset_index(drop=True)
    labels["bin_start_s"] = np.tile(bin_edges[:-1], n_bouts)
    labels["bin_end_s"] = np.tile(bin_edges[1:], n_bouts)
    labels["bin_center_s"] = (labels["bin_start_s"] + labels["bin_end_s"]) / 2
    labels["bin_number"] = np.tile(np.arange(n_windows), n_bouts)
    labels = labels.set_index(OBSERVATION_KEY)
    columns = neuron_axis.index.copy()
    data = {"raw": pd.DataFrame(raw, index=labels.index, columns=columns)}
    if baselines is not None:
        corrected = raw - np.repeat(baselines, n_windows, axis=0)
        data["baseline_subtracted"] = pd.DataFrame(corrected, index=labels.index, columns=columns)
    return dict(data=data, labels=labels, neuron_axis=neuron_axis.copy(),
                settings=dict(bin_width_s=float(bin_width_s), extraction_window_s=list(parameters["window_s"]),
                              binned_window_s=[float(bin_edges[0]), float(bin_edges[-1])],
                              unused_edge_s=[start_offset * float(dt), (n_native - stop_offset) * float(dt)],
                              baseline_window_s=None if baseline_window_s is None else list(baseline_window_s),
                              DT=float(dt), n_windows_per_bout=n_windows))


def _fit_mask(prepared, fit_window_s, fit_conditions):
    width = prepared["settings"]["bin_width_s"]
    window_bin_offsets(fit_window_s, width, "fit_window_s")
    extraction = prepared["settings"]["extraction_window_s"]
    if fit_window_s[0] < extraction[0] or fit_window_s[1] > extraction[1]:
        raise ValueError("Fit interval must lie inside the saved extraction.")
    conditions = list(fit_conditions)
    if not conditions or len(set(conditions)) != len(conditions) or not set(conditions).issubset(CONDITIONS):
        raise ValueError("Fit conditions must be a nonempty unique selection of tracking/playback codes.")
    labels = prepared["labels"]
    starts = labels.index.get_level_values("bin_start_s")
    mask = ((starts >= fit_window_s[0] - 1e-10)
            & (labels["bin_end_s"].to_numpy() <= fit_window_s[1] + 1e-10)
            & labels.index.get_level_values("condition").isin(conditions))
    if np.sum(mask) < 3:
        raise ValueError("Fit interval/conditions contain fewer than three observations.")
    return np.asarray(mask, dtype=bool)


def fit_shared_latent_spaces(prepared, *, fit_window_s=(-.5, 0), fit_conditions=(0, 1),
                             methods=("PCA", "UMAP"), pca_components=None,
                             n_neighbors=30, min_dist=.1, random_state=42, ica_components=10):
    """Fit each method/mode once on the selected time/conditions; project all rows.

    Left/right labels never enter model fitting. No condition-wise recentering,
    neural variance scaling or hidden PCA preprocessing of UMAP is performed.
    Fitted UMAP rows retain embedding_ coordinates; only other rows use transform.
    ICA is optional and nonconvergence is an error, not a silently accepted fit.
    """
    from sklearn.decomposition import PCA, FastICA
    from sklearn.exceptions import ConvergenceWarning

    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or not set(methods).issubset({"PCA", "UMAP", "ICA"}):
        raise ValueError("Choose unique methods from PCA, UMAP and ICA.")
    mask = _fit_mask(prepared, fit_window_s, fit_conditions)
    labels = prepared["labels"]
    fits = {}
    for mode, data in prepared["data"].items():
        if (not data.index.equals(labels.index) or not data.index.is_unique or data.index.names != OBSERVATION_KEY
                or not data.columns.equals(prepared["neuron_axis"].index)
                or not np.isfinite(data.to_numpy()).all()):
            raise ValueError("Neural features, labels and neuron axis must be finite and exactly aligned.")
        x = data.to_numpy()
        x_fit = x[mask]
        fits[mode] = {}
        for method in methods:
            if method == "PCA":
                model = PCA(n_components=pca_components, svd_solver="full")
                model.fit(x_fit)
                coordinates = model.transform(x)
                prefix = "PC"
            elif method == "ICA":
                if (isinstance(ica_components, bool) or not isinstance(ica_components, (int, np.integer))
                        or not 1 <= ica_components <= min(x_fit.shape)):
                    raise ValueError("ICA component count must fit within the selected data dimensions.")
                model = FastICA(n_components=ica_components, whiten="unit-variance", max_iter=1000,
                                random_state=random_state, tol=1e-4)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    try:
                        model.fit(x_fit)
                    except ConvergenceWarning as error:
                        raise ValueError("ICA did not converge; reconsider component count or seed.") from error
                coordinates, prefix = model.transform(x), "IC"
            else:
                from umap import UMAP
                if (isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer))
                        or n_neighbors < 2 or n_neighbors >= len(x_fit)):
                    raise ValueError("UMAP needs 2 <= n_neighbors < number of fitting observations.")
                model = UMAP(n_components=3, n_neighbors=n_neighbors, min_dist=min_dist, metric="euclidean",
                             random_state=random_state, n_jobs=1, init="random", compatibility_layout=True)
                coordinates = np.empty((len(x), 3))
                coordinates[mask] = model.fit_transform(x_fit)
                if (~mask).any():
                    coordinates[~mask] = model.transform(x[~mask])
                prefix = "UMAP"
            if not np.isfinite(coordinates).all():
                raise ValueError(f"{method}/{mode} produced nonfinite coordinates.")
            names = [f"{prefix}{j+1}" for j in range(coordinates.shape[1])]
            results = labels.join(pd.DataFrame(coordinates, index=labels.index, columns=names))
            results["is_fit_observation"] = mask
            fits[mode][method] = dict(model=model, results=results, coordinate_columns=names)
    settings = dict(fit_window_s=list(fit_window_s), fit_conditions=list(fit_conditions), methods=list(methods),
                    pca_components=pca_components, n_neighbors=int(n_neighbors), min_dist=float(min_dist),
                    random_state=random_state, ica_components=int(ica_components))
    return dict(fits=fits, settings=settings, preparation_settings=prepared["settings"],
                neuron_axis=prepared["neuron_axis"].copy(), n_fit_observations=int(mask.sum()),
                n_fit_pseudobouts=labels.index[mask].droplevel("bin_start_s").nunique(),
                n_projected_observations=int((~mask).sum()))


def run_shared_latent_spaces(prepared, *, output_root, source_sha256, **fit_settings):
    """Reuse a verified run or save models/coordinates with exact input/settings hashes."""
    fingerprints = {}
    for mode, data in prepared["data"].items():
        values = np.ascontiguousarray(data.to_numpy())
        fingerprints[mode] = hashlib.sha256(memoryview(values)).hexdigest()
    for name in ["labels", "neuron_axis"]:
        fingerprints[name] = hashlib.sha256(pd.util.hash_pandas_object(prepared[name], index=True).to_numpy().tobytes()).hexdigest()
    identity = dict(schema_version=1, source_sha256=source_sha256, preparation=prepared["settings"],
                    prepared_sha256=fingerprints,
                    feature_columns={mode: data.columns.tolist() for mode, data in prepared["data"].items()},
                    fit_settings=fit_settings, implementation_sha256=sha256_file(Path(__file__)),
                    versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn", "umap-learn"]})
    if fit_settings.get("random_state", 42) is None:
        identity["unseeded_realization"] = uuid4().hex
    # Normalize tuples to JSON lists so manifest round-trips compare exactly.
    identity = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    output_root = Path(output_root).resolve()
    window = fit_settings.get("fit_window_s", (-.5, 0))
    width = prepared["settings"]["bin_width_s"]
    destination = output_root / f"latent_{round(width*1000)}ms__fit{window[0]:g}_{window[1]:g}__{digest}"
    if destination.exists():
        manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if manifest["identity"] != identity:
            raise ValueError("Existing latent run differs; refusing to overwrite it.")
        for name, expected in manifest["output_sha256"].items():
            if name not in {"latent_spaces.pkl", "parameters.json"} or sha256_file(destination / name) != expected:
                raise ValueError("Existing latent run is corrupt; refusing to overwrite it.")
        if set(manifest["output_sha256"]) != {"latent_spaces.pkl", "parameters.json"}:
            raise ValueError("Incomplete latent run; refusing to overwrite it.")
        return dict(bundle=pd.read_pickle(destination / "latent_spaces.pkl"), output_dir=destination, reused=True)
    bundle = fit_shared_latent_spaces(prepared, **fit_settings)
    output_root.mkdir(parents=True, exist_ok=True)
    stage = output_root / f".latent_stage_{uuid4().hex}"
    if stage.resolve().parent != output_root or destination.resolve().parent != output_root:
        raise ValueError("Latent output escaped its requested root.")
    stage.mkdir()
    try:
        pd.to_pickle(bundle, stage / "latent_spaces.pkl", protocol=5)
        parameters = dict(identity=identity, configuration_id=digest,
                          n_fit_observations=bundle["n_fit_observations"],
                          n_fit_pseudobouts=bundle["n_fit_pseudobouts"],
                          n_projected_observations=bundle["n_projected_observations"],
                          created_at_utc=datetime.now(timezone.utc).isoformat())
        (stage / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
        manifest = dict(identity=identity, output_sha256={
            name: sha256_file(stage / name) for name in ["latent_spaces.pkl", "parameters.json"]})
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, destination)
    finally:
        if stage.exists():
            if stage.resolve().parent != output_root:
                raise ValueError("Refusing cleanup outside latent output root.")
            shutil.rmtree(stage)
    return dict(bundle=bundle, output_dir=destination, reused=False)


def _view_rows(fit, view_window_s, components):
    if (len(components) not in [2, 3] or len(set(components)) != len(components)
            or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                   or i < 1 or i > len(fit["coordinate_columns"]) for i in components)):
        raise ValueError("Choose two/three distinct available component numbers (starting at 1).")
    bounds = np.asarray(view_window_s, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("View bounds must be finite and increasing.")
    results = fit["results"]
    starts = results.index.get_level_values("bin_start_s")
    mask = (starts >= bounds[0] - 1e-10) & (results["bin_end_s"].to_numpy() <= bounds[1] + 1e-10)
    if not mask.any():
        raise ValueError("No complete time windows in this view.")
    columns = [fit["coordinate_columns"][i-1] for i in components]
    return results.loc[mask].reset_index(), columns


def _colored_groups(rows, color_by):
    if color_by == "condition":
        return [(name, rows.loc[rows.condition.eq(c)], color) for c, name, color in [(0, "Tracking", "red"), (1, "Playback", "black")]]
    if color_by == "direction":
        categories = rows["target_category"].unique()
        import matplotlib.pyplot as plt
        return [(category, rows.loc[rows.target_category.eq(category)],
                 DIRECTION_COLORS.get(category, plt.get_cmap("tab10")(j % 10))) for j, category in enumerate(categories)]
    raise ValueError("Color by condition or direction.")


def plot_latent_projection(bundle, *, method, color_by="direction", view_window_s=(-.5, 0),
                           components=(1, 2), show_trajectories=True):
    """Portable 2D projections; each activity mode has shared axes across conditions."""
    import matplotlib.pyplot as plt
    if len(components) != 2:
        raise ValueError("Static projections require two component numbers.")
    modes = list(bundle["fits"])
    split = color_by == "direction"
    fig, axes = plt.subplots(len(modes), 2 if split else 1, squeeze=False,
                             figsize=(12 if split else 7, 4 * len(modes)), layout="constrained")
    for row, mode in enumerate(modes):
        data, columns = _view_rows(bundle["fits"][mode][method], view_window_s, components)
        for col in range(2 if split else 1):
            part = data.loc[data.condition.eq(col)] if split else data
            ax = axes[row, col]
            for name, points, color in _colored_groups(part, color_by):
                ax.scatter(points[columns[0]], points[columns[1]], color=color, s=12, alpha=.3, label=name)
                if show_trajectories and len(points):
                    trajectory = points.groupby("bin_start_s", sort=True)[columns].mean()
                    ax.plot(trajectory[columns[0]], trajectory[columns[1]], color=color, marker="o", lw=2)
            for dimension, setter in enumerate([ax.set_xlim, ax.set_ylim]):
                lower, upper = data[columns[dimension]].min(), data[columns[dimension]].max()
                padding = max((upper - lower) * .05, 1e-6)
                setter(lower - padding, upper + padding)
            title = f"{mode} | {CONDITIONS[col]}" if split else mode
            ax.set(title=title, xlabel=columns[0], ylabel=columns[1])
            ax.legend(fontsize=9)
    fig.suptitle(f"{method}: shared tracking/playback fit | colored by {color_by}")
    return fig, axes


def make_interactive_latent_projection(bundle, *, method, color_by="direction", view_window_s=(-.5, 0),
                                      components=(1, 2, 3), show_trajectories=True):
    """Rotatable views of the same coordinates; labels only change colors/views."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    if len(components) != 3:
        raise ValueError("Interactive 3D views require three component numbers.")
    modes = list(bundle["fits"])
    n_cols = 2 if color_by == "direction" else 1
    titles = [f"{mode} | {CONDITIONS[c]}" if n_cols == 2 else mode for mode in modes for c in range(n_cols)]
    fig = make_subplots(rows=len(modes), cols=n_cols,
                        specs=[[{"type": "scene"}] * n_cols for _ in modes], subplot_titles=titles)
    for r, mode in enumerate(modes, 1):
        data, columns = _view_rows(bundle["fits"][mode][method], view_window_s, components)
        ranges = []
        for column in columns:
            low, high = float(data[column].min()), float(data[column].max())
            pad = max((high-low)*.05, 1e-6)
            ranges.append([low-pad, high+pad])
        for c in range(1, n_cols+1):
            part = data.loc[data.condition.eq(c-1)] if n_cols == 2 else data
            for name, points, color in _colored_groups(part, color_by):
                if not isinstance(color, str):
                    color = f"rgb({','.join(str(round(v*255)) for v in color[:3])})"
                hover = [f"{CONDITIONS.get(p.condition, p.condition)} | {p.target_category} | pseudo {p.pseudo_bout_id}"
                         f"<br>bin [{p.bin_start_s:g}, {p.bin_end_s:g}) s | fitted={p.is_fit_observation}"
                         for p in points.itertuples()]
                fig.add_trace(go.Scatter3d(x=points[columns[0]].tolist(), y=points[columns[1]].tolist(),
                    z=points[columns[2]].tolist(), mode="markers", name=str(name), legendgroup=str(name),
                    showlegend=(r == c == 1), marker=dict(size=3, color=color, opacity=.5),
                    text=hover, hovertemplate="%{text}<extra>%{fullData.name}</extra>"), row=r, col=c)
                if show_trajectories and len(points):
                    trajectory = points.groupby("bin_start_s", sort=True)[columns].mean()
                    fig.add_trace(go.Scatter3d(x=trajectory[columns[0]].tolist(), y=trajectory[columns[1]].tolist(),
                        z=trajectory[columns[2]].tolist(), mode="lines+markers", name=str(name),
                        line=dict(color=color, width=5), marker=dict(color=color, size=4), showlegend=False,
                        text=[f"Mean coordinates | bin starts {t:g} s" for t in trajectory.index],
                        hovertemplate="%{text}<extra></extra>"), row=r, col=c)
            fig.update_scenes(xaxis=dict(title=columns[0], range=ranges[0]),
                              yaxis=dict(title=columns[1], range=ranges[1]),
                              zaxis=dict(title=columns[2], range=ranges[2]), row=r, col=c)
    fig.update_layout(height=470*len(modes), width=1150 if n_cols == 2 else 850,
                      title=f"{method}: shared tracking/playback fit | {color_by}")
    return fig


def plot_pca_variance(bundle, *, first_n=20):
    import matplotlib.pyplot as plt
    modes = list(bundle["fits"])
    fig, axes = plt.subplots(1, len(modes), squeeze=False, figsize=(6*len(modes), 4), layout="constrained")
    for ax, mode in zip(axes.flat, modes):
        ratios = bundle["fits"][mode]["PCA"]["model"].explained_variance_ratio_
        k = min(first_n, len(ratios))
        ax.bar(np.arange(1, k+1), ratios[:k]*100, color="slategray", label="Individual PC")
        ax.plot(np.arange(1, k+1), np.cumsum(ratios[:k])*100, color="black", marker=".", label="Cumulative")
        ax.set(title=mode, xlabel="Principal component", ylabel="Explained variance (%)")
        ax.legend()
    return fig, axes
